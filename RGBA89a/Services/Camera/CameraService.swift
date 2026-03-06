import AVFoundation
import CoreMedia
import os

enum CameraError: Error, LocalizedError, DomainError {
    case noCameraAvailable
    case cannotAddInput
    case cannotAddPhotoOutput
    case cannotAddVideoOutput
    case rawNotSupported
    case configurationFailed(String)
    case captureFailed(String)

    var domain: String { "Camera" }

    var errorDescription: String? {
        switch self {
        case .noCameraAvailable:       return "No back camera available"
        case .cannotAddInput:          return "Cannot add camera input to session"
        case .cannotAddPhotoOutput:    return "Cannot add photo output to session"
        case .cannotAddVideoOutput:    return "Cannot add video output to session"
        case .rawNotSupported:         return "RAW capture not supported on this device"
        case .configurationFailed(let msg): return "Configuration failed: \(msg)"
        case .captureFailed(let msg):       return "Capture failed: \(msg)"
        }
    }
}

/// Orchestrates the AVCaptureSession: device discovery, lens switching,
/// fixed 1/125s exposure, Bayer RAW photo capture, and live viewfinder output.
///
/// NOT @Observable — the ViewModel reads values and publishes them on @MainActor.
/// This avoids thread-safety issues with @Observable on a non-isolated class.
final class CameraService: NSObject, CameraSessionProviding, @unchecked Sendable {
    typealias Lens = LensOption

    // MARK: - AVFoundation Objects

    let captureSession = AVCaptureSession()
    private var videoDevice: AVCaptureDevice?
    private var deviceInput: AVCaptureDeviceInput?
    private let photoOutput = AVCapturePhotoOutput()
    let videoDataOutput = AVCaptureVideoDataOutput()

    // MARK: - Queues

    private let sessionQueue = DispatchQueue(label: "com.giftok.session", qos: .userInitiated)
    private let videoOutputQueue = DispatchQueue(label: "com.giftok.videoOutput", qos: .userInitiated)

    // MARK: - Delegate for viewfinder frames

    private var videoHandler: VideoDataOutputHandler?

    // MARK: - Active capture continuation

    private var photoCaptureDelegate: PhotoCaptureDelegate?

    // MARK: - Discovered lenses (populated after configureSession)

    private(set) var discoveredLenses: [LensOption] = [.wide]

    // MARK: - Setup

    /// Configures the entire capture session on the session queue.
    /// Returns the discovered available lenses.
    func configureSession() async throws -> [LensOption] {
        Logger.camera.info("Configuring capture session...")
        return try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<[LensOption], Error>) in
            sessionQueue.async { [self] in
                do {
                    let lenses = try self.setupSession()
                    self.discoveredLenses = lenses
                    continuation.resume(returning: lenses)
                } catch {
                    Logger.camera.error("Session configuration failed: \(error.localizedDescription)")
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private func setupSession() throws -> [LensOption] {
        captureSession.beginConfiguration()
        defer { captureSession.commitConfiguration() }

        captureSession.sessionPreset = .photo

        // 1. Discover the best back camera (prefer triple camera for full lens range)
        guard let device = discoverBackCamera() else {
            throw CameraError.noCameraAvailable
        }
        videoDevice = device

        // 2. Add device input
        let input = try AVCaptureDeviceInput(device: device)
        guard captureSession.canAddInput(input) else {
            throw CameraError.cannotAddInput
        }
        captureSession.addInput(input)
        deviceInput = input

        // 3. Configure photo output for RAW
        guard captureSession.canAddOutput(photoOutput) else {
            throw CameraError.cannotAddPhotoOutput
        }
        captureSession.addOutput(photoOutput)

        if photoOutput.isAppleProRAWSupported {
            photoOutput.isAppleProRAWEnabled = true
        }
        photoOutput.maxPhotoQualityPrioritization = .speed

        // 4. Configure video data output for viewfinder
        guard captureSession.canAddOutput(videoDataOutput) else {
            throw CameraError.cannotAddVideoOutput
        }
        videoDataOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        videoDataOutput.alwaysDiscardsLateVideoFrames = true
        captureSession.addOutput(videoDataOutput)

        // 4b. Rotate video output to portrait (sensor is physically landscape)
        if let videoConnection = videoDataOutput.connection(with: .video) {
            videoConnection.videoRotationAngle = 90
            Logger.camera.info("Set video output rotation to portrait (90°)")
        }

        // 5. Configure fixed exposure: 1/125s, auto ISO
        try device.lockForConfiguration()
        configureExposure(device: device)
        device.unlockForConfiguration()

        // 6. Enumerate available lenses and return them
        let lenses = discoverAvailableLenses(for: device)
        Logger.camera.info("Discovered \(lenses.count) lenses: \(lenses.map(\.displayName))")
        return lenses
    }

    // MARK: - Device Discovery

    private func discoverBackCamera() -> AVCaptureDevice? {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [
                .builtInTripleCamera,
                .builtInDualWideCamera,
                .builtInWideAngleCamera
            ],
            mediaType: .video,
            position: .back
        )
        return discovery.devices.first
    }

    private func discoverAvailableLenses(for device: AVCaptureDevice) -> [LensOption] {
        var lenses: [LensOption] = [.wide]

        if device.minAvailableVideoZoomFactor <= 0.6 {
            lenses.insert(.ultraWide, at: 0)
        }

        let switchOvers = device.virtualDeviceSwitchOverVideoZoomFactors
        if switchOvers.contains(where: { $0.doubleValue >= 3.5 && $0.doubleValue <= 5.0 }) {
            lenses.append(.telephoto4x)
        }

        // Check for 8x sensor crop via secondary native resolution zoom factors
        let secondaryZooms = device.activeFormat.secondaryNativeResolutionZoomFactors
        if secondaryZooms.contains(where: { $0 >= 7.5 }) {
            lenses.append(.telephoto8x)
        }

        return lenses
    }

    // MARK: - Exposure

    /// Configures fixed 1/125s exposure if the device supports custom exposure mode.
    /// Falls back to continuous auto exposure otherwise.
    ///
    /// IMPORTANT: Caller MUST hold `device.lockForConfiguration()` before calling.
    /// This method does NOT lock/unlock — prevents double-lock when called from `switchLens`.
    private func configureExposure(device: AVCaptureDevice) {
        guard device.isExposureModeSupported(.custom) else {
            Logger.camera.info("Custom exposure not supported on \(device.localizedName), falling back to auto")
            if device.isExposureModeSupported(.continuousAutoExposure) {
                device.exposureMode = .continuousAutoExposure
            }
            return
        }

        let duration = CMTimeMake(value: 1, timescale: 125)

        let minDuration = device.activeFormat.minExposureDuration
        let maxDuration = device.activeFormat.maxExposureDuration
        let clampedDuration = CMTimeClampToRange(duration, range: CMTimeRange(start: minDuration, duration: maxDuration - minDuration))

        device.setExposureModeCustom(
            duration: clampedDuration,
            iso: AVCaptureDevice.currentISO,
            completionHandler: nil
        )
        Logger.camera.info("Set custom exposure: 1/125s, auto ISO")
    }

    // MARK: - Lens Switching

    func switchLens(to lens: LensOption) {
        sessionQueue.async { [self] in
            guard let device = videoDevice else { return }

            do {
                try device.lockForConfiguration()
                defer { device.unlockForConfiguration() }

                let factor = max(device.minAvailableVideoZoomFactor,
                                 min(lens.zoomFactor, device.maxAvailableVideoZoomFactor))
                device.videoZoomFactor = factor
                Logger.camera.info("Switched to \(lens.displayName) (zoom: \(factor))")

                configureExposure(device: device)
            } catch {
                Logger.camera.error("Lens switch to \(lens.displayName) failed: \(error.localizedDescription)")
            }
        }
    }

    // MARK: - Video Output Delegate

    func setVideoHandler(_ handler: VideoDataOutputHandler) {
        videoHandler = handler
        videoDataOutput.setSampleBufferDelegate(handler, queue: videoOutputQueue)
    }

    // MARK: - Session Control

    func startRunning() {
        sessionQueue.async { [self] in
            captureSession.startRunning()
            Logger.camera.info("Capture session started")
        }
    }

    func stopRunning() {
        sessionQueue.async { [self] in
            captureSession.stopRunning()
            Logger.camera.info("Capture session stopped")
        }
    }

    // MARK: - RAW Photo Capture

    func captureRAWPhoto() async throws -> Data {
        Logger.camera.info("Capturing RAW photo...")
        return try await withCheckedThrowingContinuation { continuation in
            sessionQueue.async { [self] in
                let rawFormats = photoOutput.availableRawPhotoPixelFormatTypes
                guard let bayerFormat = rawFormats.first(where: {
                    AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
                }) ?? rawFormats.first else {
                    Logger.camera.error("No RAW formats available")
                    continuation.resume(throwing: CameraError.rawNotSupported)
                    return
                }

                let settings = AVCapturePhotoSettings(
                    rawPixelFormatType: bayerFormat,
                    processedFormat: [AVVideoCodecKey: AVVideoCodecType.hevc]
                )
                settings.photoQualityPrioritization = .speed

                let delegate = PhotoCaptureDelegate(continuation: continuation)
                self.photoCaptureDelegate = delegate

                photoOutput.capturePhoto(with: settings, delegate: delegate)
            }
        }
    }
}
