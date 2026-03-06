import SwiftUI
import Metal
import AVFoundation
import os

/// Camera session state.
enum CameraPhase: Equatable, Sendable {
    case initializing
    case ready
    case capturing
    case previewing
}

/// Main view model for the camera flow — wires QualityEngine into the pipeline.
///
/// After each frame is captured and quantized, the QualityEngine measures
/// CIEDE2000, SSIM, and Oklab color difference metrics. When the user finishes
/// capture, a QualityReport is attached to the GIFProject for the dashboard.
@Observable
@MainActor
final class CameraViewModel {

    // MARK: - Phase State

    var phase: CameraPhase = .initializing
    var initializationError: String?
    var showingReadyTransition: Bool = true
    var showingPreview: Bool = false

    // MARK: - Camera State

    var selectedLens: LensOption
    var availableLenses: [LensOption] = [.wide]
    var capturedFrames: [CapturedFrame] = []
    var isProcessingFrame = false
    var currentProject: GIFProject?
    var errorMessage: String?

    var frameCount: Int { capturedFrames.count }
    var canCapture: Bool { phase == .capturing && !isProcessingFrame && frameCount < maxFrames }

    // MARK: - Services

    private var cameraService: CameraService?
    private(set) var metalRenderer: MetalRenderer?
    private(set) var frameProcessor: FrameProcessor?
    private var qualityEngine: QualityEngine?
    private var videoHandler: VideoDataOutputHandler?

    // MARK: - Settings

    var settings: GIFSettings?

    var superpixelLevel: SuperpixelLevel { settings?.superpixelLevel ?? .quarter }
    var ditherMode: DitherMode { settings?.ditherMode ?? .ordered }
    var maxFrames: Int { settings?.maxFrames ?? 15 }

    // MARK: - Init

    init(initialLens: LensOption) {
        self.selectedLens = initialLens
    }

    // MARK: - Lifecycle

    func initializeCamera() async {
        phase = .initializing
        initializationError = nil

        let authStatus = AVCaptureDevice.authorizationStatus(for: .video)
        if authStatus == .notDetermined {
            let granted = await AVCaptureDevice.requestAccess(for: .video)
            if !granted {
                initializationError = "Camera access denied. Open Settings to allow camera access."
                return
            }
        } else if authStatus == .denied || authStatus == .restricted {
            initializationError = "Camera access denied. Open Settings to allow camera access."
            return
        }

        guard let device = MTLCreateSystemDefaultDevice() else {
            initializationError = "Metal is not supported on this device"
            return
        }

        guard let renderer = MetalRenderer(device: device) else {
            initializationError = "Failed to initialize Metal renderer"
            return
        }
        metalRenderer = renderer

        guard let processor = FrameProcessor(device: device) else {
            initializationError = "Failed to initialize frame processor"
            return
        }
        frameProcessor = processor

        // Initialize quality engine and wire to processor
        let engine = QualityEngine(device: device)
        qualityEngine = engine
        processor.qualityEngine = engine

        let handler = VideoDataOutputHandler()
        videoHandler = handler
        renderer.videoHandler = handler

        let service = CameraService()
        cameraService = service
        service.setVideoHandler(handler)

        do {
            let lenses = try await service.configureSession()
            availableLenses = lenses

            if !lenses.contains(selectedLens) {
                selectedLens = lenses.first(where: { $0 == .wide }) ?? lenses.first ?? .wide
            }

            service.switchLens(to: selectedLens)
            service.startRunning()
            phase = .ready
        } catch {
            initializationError = error.localizedDescription
        }
    }

    func confirmReady() {
        phase = .capturing
        showingReadyTransition = false
    }

    func stopSession() {
        cameraService?.stopRunning()
    }

    // MARK: - Lens Switching

    func selectLens(_ lens: LensOption) {
        guard phase == .capturing else { return }
        selectedLens = lens
        cameraService?.switchLens(to: lens)
    }

    // MARK: - Capture

    func captureFrame() async {
        guard canCapture else { return }

        isProcessingFrame = true
        defer { isProcessingFrame = false }

        do {
            guard let service = cameraService else { return }

            let rawData = try await service.captureRAWPhoto()
            let frame = CapturedFrame(rawData: rawData, lens: selectedLens)

            guard let processor = frameProcessor else {
                errorMessage = "Frame processor not initialized"
                return
            }

            let level = superpixelLevel
            let dither = ditherMode
            let exposure = metalRenderer?.currentExposureAdjustment ?? 0.0
            let index = capturedFrames.count
            let processed = await Task.detached(priority: .userInitiated) {
                processor.processFrame(
                    frame,
                    superpixelLevel: level,
                    ditherMode: dither,
                    exposureAdjustment: exposure,
                    frameIndex: index
                )
            }.value

            guard let processed else {
                errorMessage = "Frame processing failed"
                return
            }

            if let metrics = processed.qualityMetrics {
                Logger.quality.info("Frame \(index) quality: dE=\(metrics.deltaE_mean, format: .fixed(precision: 2)) SSIM=\(metrics.ssim_mean, format: .fixed(precision: 3))")
            }

            capturedFrames.append(processed)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    /// Finishes capture and builds the QualityReport from per-frame metrics.
    func finishCapture() {
        guard !capturedFrames.isEmpty else { return }

        var project = GIFProject(frames: capturedFrames)
        project.superpixelLevel = superpixelLevel
        project.ditherMode = ditherMode

        // Build quality report from all per-frame metrics
        let perFrameMetrics = capturedFrames.compactMap { $0.qualityMetrics }
        if !perFrameMetrics.isEmpty {
            project.qualityReport = QualityReport(perFrameMetrics: perFrameMetrics)
        }

        currentProject = project
        phase = .previewing
        showingPreview = true
    }

    func resetCapture() {
        capturedFrames.removeAll()
        currentProject = nil
        errorMessage = nil
        phase = .capturing
        showingPreview = false
        frameProcessor?.resetAnalysis()
    }
}
