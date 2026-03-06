import Metal
import MetalKit
import CoreMedia
import CoreVideo
import simd
import os

/// Drives the live viewfinder via MTKViewDelegate.
///
/// Each frame:
/// 1. Converts latest CMSampleBuffer → MTLTexture (zero-copy via CVMetalTextureCache)
/// 2. Runs histogram compute pass to analyze exposure
/// 3. Calculates exposure EV offset targeting 18% gray
/// 4. Renders viewfinder fragment shader with exposure/WB/tonemap/9:16 crop
final class MetalRenderer: NSObject, ViewfinderRendering, @unchecked Sendable {

    // MARK: - Metal Core Objects

    let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let textureCache: CVMetalTextureCache

    // MARK: - Pipeline States

    private let renderPipelineState: MTLRenderPipelineState
    private let histogramComputeState: MTLComputePipelineState
    private let histogramClearState: MTLComputePipelineState

    // MARK: - Buffers

    private let histogramBufferR: MTLBuffer    // 256 × UInt32
    private let histogramBufferG: MTLBuffer
    private let histogramBufferB: MTLBuffer
    private let pixelCounterBuffer: MTLBuffer  // 1 × UInt32
    private var uniformBuffer: MTLBuffer

    // MARK: - State

    private var uniforms = ViewfinderUniforms(
        exposureAdjustment: 0.0,
        whiteBalanceR: 1.0,
        whiteBalanceG: 1.0,
        whiteBalanceB: 1.0,
        cropOrigin: SIMD2<Float>(0.0, 0.0),
        cropSize: SIMD2<Float>(1.0, 1.0),
        toneCurveStrength: 1.0,
        gamma: 2.2
    )

    /// The current auto-exposure EV offset, smoothed over recent frames.
    /// Used by the export pipeline to match viewfinder brightness.
    var currentExposureAdjustment: Float {
        uniforms.exposureAdjustment
    }

    /// Reference to the video handler to pull latest camera frames.
    var videoHandler: (any VideoFrameProviding)?

    // MARK: - Initialization

    init?(device: MTLDevice) {
        self.device = device

        guard let queue = device.makeCommandQueue() else {
            Logger.metal.error("Failed to create command queue")
            return nil
        }
        self.commandQueue = queue

        // Create CVMetalTextureCache
        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
        guard let textureCache = cache else {
            Logger.metal.error("Failed to create CVMetalTextureCache")
            return nil
        }
        self.textureCache = textureCache

        // Load shader library
        guard let library = device.makeDefaultLibrary() else {
            Logger.metal.error("Failed to load default Metal shader library")
            return nil
        }

        // Render pipeline (viewfinder)
        let renderDesc = MTLRenderPipelineDescriptor()
        renderDesc.vertexFunction = library.makeFunction(name: "viewfinderVertex")
        renderDesc.fragmentFunction = library.makeFunction(name: "viewfinderFragment")
        renderDesc.colorAttachments[0].pixelFormat = .bgra8Unorm

        guard let renderPipeline = try? device.makeRenderPipelineState(descriptor: renderDesc) else {
            return nil
        }
        self.renderPipelineState = renderPipeline

        // Histogram compute pipeline
        guard let histogramFunc = library.makeFunction(name: "computeHistogram"),
              let histogramPipeline = try? device.makeComputePipelineState(function: histogramFunc) else {
            return nil
        }
        self.histogramComputeState = histogramPipeline

        guard let clearFunc = library.makeFunction(name: "clearHistogram"),
              let clearPipeline = try? device.makeComputePipelineState(function: clearFunc) else {
            return nil
        }
        self.histogramClearState = clearPipeline

        // Allocate histogram buffers
        let histSize = 256 * MemoryLayout<UInt32>.size
        guard let bufR = device.makeBuffer(length: histSize, options: .storageModeShared),
              let bufG = device.makeBuffer(length: histSize, options: .storageModeShared),
              let bufB = device.makeBuffer(length: histSize, options: .storageModeShared),
              let counterBuf = device.makeBuffer(length: MemoryLayout<UInt32>.size, options: .storageModeShared) else {
            return nil
        }
        self.histogramBufferR = bufR
        self.histogramBufferG = bufG
        self.histogramBufferB = bufB
        self.pixelCounterBuffer = counterBuf

        // Uniform buffer
        guard let uBuf = device.makeBuffer(length: MemoryLayout<ViewfinderUniforms>.size, options: .storageModeShared) else {
            return nil
        }
        self.uniformBuffer = uBuf

        super.init()
    }

    // MARK: - MTKViewDelegate

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        // No action needed — crop is computed per frame
    }

    func draw(in view: MTKView) {
        // 1. Get latest camera frame
        guard let sampleBuffer = videoHandler?.consumeLatestBuffer(),
              let textureResult = sampleBuffer.toMTLTexture(textureCache: textureCache) else {
            return
        }
        let texture = textureResult.mtlTexture
        let cvTexture = textureResult.cvTexture  // Retain alongside sampleBuffer

        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let drawable = view.currentDrawable else {
            return
        }

        // 2. Clear histogram
        if let clearEncoder = commandBuffer.makeComputeCommandEncoder() {
            clearEncoder.setComputePipelineState(histogramClearState)
            clearEncoder.setBuffer(histogramBufferR, offset: 0, index: 0)
            clearEncoder.setBuffer(histogramBufferG, offset: 0, index: 1)
            clearEncoder.setBuffer(histogramBufferB, offset: 0, index: 2)
            clearEncoder.setBuffer(pixelCounterBuffer, offset: 0, index: 3)
            clearEncoder.dispatchThreads(
                MTLSize(width: 256, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            clearEncoder.endEncoding()
        }

        // 3. Compute histogram
        if let histEncoder = commandBuffer.makeComputeCommandEncoder() {
            histEncoder.setComputePipelineState(histogramComputeState)
            histEncoder.setTexture(texture, index: 0)
            histEncoder.setBuffer(histogramBufferR, offset: 0, index: 0)
            histEncoder.setBuffer(histogramBufferG, offset: 0, index: 1)
            histEncoder.setBuffer(histogramBufferB, offset: 0, index: 2)
            histEncoder.setBuffer(pixelCounterBuffer, offset: 0, index: 3)

            let w = histogramComputeState.threadExecutionWidth
            let h = histogramComputeState.maxTotalThreadsPerThreadgroup / w
            let threadsPerGroup = MTLSize(width: w, height: h, depth: 1)
            let gridSize = MTLSize(width: texture.width, height: texture.height, depth: 1)
            histEncoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadsPerGroup)
            histEncoder.endEncoding()
        }

        // 4. Read back histogram and compute exposure (from previous frame's data)
        updateExposureFromHistogram()

        // 5. Compute 9:16 crop region
        updateCropRegion(textureWidth: texture.width, textureHeight: texture.height)

        // 6. Update uniform buffer
        let uniformPtr = uniformBuffer.contents().bindMemory(to: ViewfinderUniforms.self, capacity: 1)
        uniformPtr.pointee = uniforms

        // 7. Render viewfinder
        if let renderDesc = view.currentRenderPassDescriptor,
           let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderDesc) {
            renderEncoder.setRenderPipelineState(renderPipelineState)
            renderEncoder.setFragmentTexture(texture, index: 0)
            renderEncoder.setFragmentBuffer(uniformBuffer, offset: 0, index: 0)
            renderEncoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
            renderEncoder.endEncoding()
        }

        commandBuffer.present(drawable)

        // Keep sampleBuffer and cvTexture alive until the GPU finishes reading.
        // The MTLTexture is backed by the CVPixelBuffer's IOSurface — releasing
        // either the sampleBuffer or cvTexture early would invalidate the backing.
        commandBuffer.addCompletedHandler { _ in
            _ = sampleBuffer
            _ = cvTexture
        }

        commandBuffer.commit()
    }

    // MARK: - Exposure Calculation

    /// Reads the histogram buffers (from the previous frame) and calculates
    /// an exposure EV offset that targets 18% gray (log2(0.18) ≈ -2.47).
    private func updateExposureFromHistogram() {
        let binsR = histogramBufferR.contents().bindMemory(to: UInt32.self, capacity: 256)
        let binsG = histogramBufferG.contents().bindMemory(to: UInt32.self, capacity: 256)
        let binsB = histogramBufferB.contents().bindMemory(to: UInt32.self, capacity: 256)
        let pixelCount = pixelCounterBuffer.contents().load(as: UInt32.self)

        guard pixelCount > 0 else { return }

        // Compute mean luminance using Rec. 709 coefficients
        var weightedSum: Double = 0.0
        let totalPixels = Double(pixelCount)

        for i in 0..<256 {
            let val = Double(i) / 255.0
            let count = Double(binsR[i]) * 0.2126 + Double(binsG[i]) * 0.7152 + Double(binsB[i]) * 0.0722
            weightedSum += val * count
        }

        let meanLuminance = weightedSum / totalPixels
        let targetGray: Double = 0.18

        // Calculate EV offset to reach target
        if meanLuminance > 0.001 {
            let evOffset = log2(targetGray / meanLuminance)
            // Smooth the adjustment to avoid flickering (exponential moving average)
            let smoothing: Float = 0.1
            uniforms.exposureAdjustment += smoothing * (Float(evOffset) - uniforms.exposureAdjustment)
            // Clamp to reasonable range
            uniforms.exposureAdjustment = max(-4.0, min(4.0, uniforms.exposureAdjustment))
        }
    }

    // MARK: - Crop Region

    /// Computes the center 9:16 crop from the camera's ~4:3 output.
    private func updateCropRegion(textureWidth: Int, textureHeight: Int) {
        let textureAspect = Float(textureWidth) / Float(textureHeight)
        let targetAspect: Float = 9.0 / 16.0

        if textureAspect > targetAspect {
            // Wider than 9:16 — crop horizontally
            let cropWidth = targetAspect / textureAspect
            uniforms.cropOrigin = SIMD2<Float>((1.0 - cropWidth) / 2.0, 0.0)
            uniforms.cropSize = SIMD2<Float>(cropWidth, 1.0)
        } else {
            // Taller than 9:16 — crop vertically
            let cropHeight = textureAspect / targetAspect
            uniforms.cropOrigin = SIMD2<Float>(0.0, (1.0 - cropHeight) / 2.0)
            uniforms.cropSize = SIMD2<Float>(1.0, cropHeight)
        }
    }
}
