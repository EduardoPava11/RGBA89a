import Foundation
import Metal
import os

/// GPU-accelerated perceptual quality measurement engine.
/// Computes CIEDE2000, SSIM, and Oklab ΔE between original and quantized frames.
final class QualityEngine: QualityMeasuring, @unchecked Sendable {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue

    // Pipeline states for quality kernels
    private let ciede2000Pipeline: MTLComputePipelineState
    private let ssimPipeline: MTLComputePipelineState
    private let oklabPipeline: MTLComputePipelineState
    private let reducePipeline: MTLComputePipelineState

    // Pre-allocated buffers (sized for max resolution: 1152×2048)
    private let maxPixels = 1152 * 2048
    private let deltaEBuffer: MTLBuffer
    private let ssimBuffer: MTLBuffer
    private let oklabBuffer: MTLBuffer
    private let paletteGPUBuffer: MTLBuffer      // 256 * 3 floats
    private let indexedGPUBuffer: MTLBuffer       // maxPixels bytes
    private let paramsBuffer: MTLBuffer
    private let atomicSumBuffer: MTLBuffer
    private let atomicMaxBuffer: MTLBuffer
    private let histogramBuffer: MTLBuffer
    private let pixelCountBuffer: MTLBuffer

    init?(device: MTLDevice) {
        self.device = device
        guard let queue = device.makeCommandQueue() else { return nil }
        self.commandQueue = queue

        guard let library = device.makeDefaultLibrary() else {
            Logger.quality.error("Failed to load Metal library")
            return nil
        }

        // Compile pipeline states
        guard let ciede2000Fn = library.makeFunction(name: "computeCIEDE2000"),
              let ssimFn = library.makeFunction(name: "computeSSIM"),
              let oklabFn = library.makeFunction(name: "computeOklabDeltaE"),
              let reduceFn = library.makeFunction(name: "reduceQualityStats")
        else {
            Logger.quality.error("Failed to find quality kernel functions")
            return nil
        }

        do {
            ciede2000Pipeline = try device.makeComputePipelineState(function: ciede2000Fn)
            ssimPipeline = try device.makeComputePipelineState(function: ssimFn)
            oklabPipeline = try device.makeComputePipelineState(function: oklabFn)
            reducePipeline = try device.makeComputePipelineState(function: reduceFn)
        } catch {
            Logger.quality.error("Failed to compile quality pipelines: \(error)")
            return nil
        }

        // Pre-allocate buffers
        guard let dE = device.makeBuffer(length: maxPixels * MemoryLayout<Float>.size, options: .storageModeShared),
              let ss = device.makeBuffer(length: maxPixels * MemoryLayout<Float>.size, options: .storageModeShared),
              let ok = device.makeBuffer(length: maxPixels * MemoryLayout<Float>.size, options: .storageModeShared),
              let pal = device.makeBuffer(length: 256 * 3 * MemoryLayout<Float>.size, options: .storageModeShared),
              let idx = device.makeBuffer(length: maxPixels, options: .storageModeShared),
              let prm = device.makeBuffer(length: MemoryLayout<QualityParams>.size, options: .storageModeShared),
              let aSum = device.makeBuffer(length: MemoryLayout<Float>.size, options: .storageModeShared),
              let aMax = device.makeBuffer(length: MemoryLayout<Float>.size, options: .storageModeShared),
              let hist = device.makeBuffer(length: 1000 * MemoryLayout<UInt32>.size, options: .storageModeShared),
              let pxc = device.makeBuffer(length: MemoryLayout<UInt32>.size, options: .storageModeShared)
        else {
            Logger.quality.error("Failed to allocate quality buffers")
            return nil
        }

        self.deltaEBuffer = dE
        self.ssimBuffer = ss
        self.oklabBuffer = ok
        self.paletteGPUBuffer = pal
        self.indexedGPUBuffer = idx
        self.paramsBuffer = prm
        self.atomicSumBuffer = aSum
        self.atomicMaxBuffer = aMax
        self.histogramBuffer = hist
        self.pixelCountBuffer = pxc

        Logger.quality.info("QualityEngine initialized — CIEDE2000 + SSIM + Oklab")
    }

    func measureQuality(
        originalTexture: MTLTexture,
        palette: [UInt8],
        indexedPixels: [UInt8],
        width: Int,
        height: Int
    ) -> QualityMetrics {
        let startTime = CFAbsoluteTimeGetCurrent()
        let pixelCount = width * height

        // Upload palette as normalized floats (0-1)
        let palPtr = paletteGPUBuffer.contents().bindMemory(to: Float.self, capacity: 256 * 3)
        for i in 0..<min(palette.count, 256 * 3) {
            palPtr[i] = Float(palette[i]) / 255.0
        }

        // Upload indexed pixels
        memcpy(indexedGPUBuffer.contents(), indexedPixels, min(indexedPixels.count, maxPixels))

        // Set quality params
        var params = QualityParams(
            imageWidth: UInt32(width),
            imageHeight: UInt32(height),
            windowSize: 8,
            pixelCount: UInt32(pixelCount)
        )
        memcpy(paramsBuffer.contents(), &params, MemoryLayout<QualityParams>.size)

        // === Pass 1: Dispatch all 3 quality kernels in one command buffer ===
        guard let cmdBuf = commandQueue.makeCommandBuffer() else {
            return fallbackMetrics(quantTimeMs: 0)
        }

        let gridSize = MTLSize(width: width, height: height, depth: 1)
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)

        // CIEDE2000
        if let enc = cmdBuf.makeComputeCommandEncoder() {
            enc.setComputePipelineState(ciede2000Pipeline)
            enc.setTexture(originalTexture, index: 0)
            enc.setBuffer(paletteGPUBuffer, offset: 0, index: 0)
            enc.setBuffer(indexedGPUBuffer, offset: 0, index: 1)
            enc.setBuffer(deltaEBuffer, offset: 0, index: 2)
            enc.setBuffer(paramsBuffer, offset: 0, index: 3)
            enc.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
            enc.endEncoding()
        }

        // SSIM
        if let enc = cmdBuf.makeComputeCommandEncoder() {
            enc.setComputePipelineState(ssimPipeline)
            enc.setTexture(originalTexture, index: 0)
            enc.setBuffer(paletteGPUBuffer, offset: 0, index: 0)
            enc.setBuffer(indexedGPUBuffer, offset: 0, index: 1)
            enc.setBuffer(ssimBuffer, offset: 0, index: 2)
            enc.setBuffer(paramsBuffer, offset: 0, index: 3)
            enc.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
            enc.endEncoding()
        }

        // Oklab
        if let enc = cmdBuf.makeComputeCommandEncoder() {
            enc.setComputePipelineState(oklabPipeline)
            enc.setTexture(originalTexture, index: 0)
            enc.setBuffer(paletteGPUBuffer, offset: 0, index: 0)
            enc.setBuffer(indexedGPUBuffer, offset: 0, index: 1)
            enc.setBuffer(oklabBuffer, offset: 0, index: 2)
            enc.setBuffer(paramsBuffer, offset: 0, index: 3)
            enc.dispatchThreads(gridSize, threadsPerThreadgroup: tgSize)
            enc.endEncoding()
        }

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()

        // === Pass 2: CPU reduction (simpler than GPU for these sizes) ===
        let deltaEPtr = deltaEBuffer.contents().bindMemory(to: Float.self, capacity: pixelCount)
        let ssimPtr = ssimBuffer.contents().bindMemory(to: Float.self, capacity: pixelCount)
        let oklabPtr = oklabBuffer.contents().bindMemory(to: Float.self, capacity: pixelCount)

        let deltaEStats = computeStats(ptr: deltaEPtr, count: pixelCount)
        let ssimStats = computeStats(ptr: ssimPtr, count: pixelCount)
        let oklabStats = computeStats(ptr: oklabPtr, count: pixelCount)

        // Palette utilization
        var usedEntries = Set<UInt8>()
        for i in 0..<pixelCount {
            usedEntries.insert(indexedPixels[i])
        }

        let qualityTimeMs = Float((CFAbsoluteTimeGetCurrent() - startTime) * 1000.0)

        let metrics = QualityMetrics(
            deltaE_mean: deltaEStats.mean,
            deltaE_p95: deltaEStats.p95,
            deltaE_max: deltaEStats.max,
            deltaE_map: Array(UnsafeBufferPointer(start: deltaEPtr, count: pixelCount)),
            ssim_mean: ssimStats.mean,
            ssim_map: nil,
            oklab_deltaE_mean: oklabStats.mean,
            oklab_deltaE_p95: oklabStats.p95,
            paletteEntriesUsed: usedEntries.count,
            paletteUtilization: Float(usedEntries.count) / 256.0,
            quantizationTimeMs: 0,
            qualityComputeTimeMs: qualityTimeMs
        )

        Logger.quality.info("Quality: ΔE₀₀=\(metrics.deltaE_mean, format: .fixed(precision: 2)) SSIM=\(metrics.ssim_mean, format: .fixed(precision: 3)) Oklab=\(metrics.oklab_deltaE_mean, format: .fixed(precision: 2)) Palette=\(usedEntries.count)/256 [\(qualityTimeMs, format: .fixed(precision: 1))ms]")

        return metrics
    }

    private struct Stats {
        let mean: Float
        let max: Float
        let p95: Float
    }

    private func computeStats(ptr: UnsafePointer<Float>, count: Int) -> Stats {
        var sum: Float = 0
        var maximum: Float = 0
        var histogram = [Int](repeating: 0, count: 1000)

        for i in 0..<count {
            let v = ptr[i]
            sum += v
            if v > maximum { maximum = v }
            let bin = min(Int(v * 10.0), 999)
            histogram[bin] += 1
        }

        let mean = sum / Float(count)

        // P95 from histogram
        let target = Int(Float(count) * 0.95)
        var cumulative = 0
        var p95: Float = maximum
        for bin in 0..<1000 {
            cumulative += histogram[bin]
            if cumulative >= target {
                p95 = Float(bin) / 10.0
                break
            }
        }

        return Stats(mean: mean, max: maximum, p95: p95)
    }

    private func fallbackMetrics(quantTimeMs: Float) -> QualityMetrics {
        QualityMetrics(
            deltaE_mean: 0, deltaE_p95: 0, deltaE_max: 0, deltaE_map: nil,
            ssim_mean: 0, ssim_map: nil,
            oklab_deltaE_mean: 0, oklab_deltaE_p95: 0,
            paletteEntriesUsed: 0, paletteUtilization: 0,
            quantizationTimeMs: quantTimeMs, qualityComputeTimeMs: 0
        )
    }
}
