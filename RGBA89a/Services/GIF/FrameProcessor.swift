import Metal
import CoreGraphics
import CoreImage
import simd
import os

/// Orchestrates the serial per-frame GPU-resident processing pipeline:
///
/// DNG -> CIRAWFilter (sRGB, exposure) -> MTLTexture
///   -> BinStatistics (64x64 stats)
///   -> HaarTransform (sparse wavelet coefficients)
///   -> Inter-frame analysis (noise, similarity, duplicates)
///   -> ColorComplexity (per-tile variance)
///   -> NeuQuant (palette generation)
///   -> Dither + PaletteMap (indexed output)
///   -> **QualityEngine** (CIEDE2000, SSIM, Oklab measurement)
///
/// The quality measurement pass is the key RGBA89a addition over GIFtok.
final class FrameProcessor: FrameProcessing, @unchecked Sendable {
    typealias Frame = CapturedFrame
    typealias Level = SuperpixelLevel
    typealias Dither = DitherMode

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let rawProcessor: RAWProcessor

    // Compute pipeline states
    private let complexityPipeline: MTLComputePipelineState
    private let neuquantPipeline: MTLComputePipelineState
    private let paletteMapPipeline: MTLComputePipelineState
    private let ditherOrderedPipeline: MTLComputePipelineState
    private let ditherErrorDiffusionPipeline: MTLComputePipelineState
    private let binStatsPipeline: MTLComputePipelineState
    private let binVariancePipeline: MTLComputePipelineState
    private let haarRowPipeline: MTLComputePipelineState
    private let haarColumnPipeline: MTLComputePipelineState

    private let ciContext: CIContext
    private let analysisService = FrameAnalysisService(capacity: 60)

    /// Quality engine for perceptual metrics — the RGBA89a addition.
    /// Set externally after init; used during processFrame to measure CIEDE2000/SSIM/Oklab.
    var qualityEngine: QualityEngine?

    // MARK: - Buffer Pool

    private struct BufferPool {
        let complexityBuffer: MTLBuffer
        let paletteBuffer: MTLBuffer
        let frequencyBuffer: MTLBuffer
        let biasBuffer: MTLBuffer
        let indexedBuffer: MTLBuffer
        let errorBufferA: MTLBuffer
        let errorBufferB: MTLBuffer
        let widthBuffer: MTLBuffer
        let heightBuffer: MTLBuffer
        let paramsBuffer: MTLBuffer
        let tilesPerRowBuffer: MTLBuffer
        let binStatsBuffer: MTLBuffer
        let binStatsParamsBuffer: MTLBuffer
        let haarGridBuffer: MTLBuffer
        let haarTempBuffer: MTLBuffer
        let haarGridSizeBuffer: MTLBuffer
        let haarCurrentSizeBuffer: MTLBuffer
    }

    private let bufferPool: BufferPool

    // MARK: - Init

    init?(device: MTLDevice) {
        self.device = device
        guard let queue = device.makeCommandQueue() else { return nil }
        self.commandQueue = queue
        self.rawProcessor = RAWProcessor(metalDevice: device)
        self.ciContext = CIContext(mtlDevice: device)

        guard let library = device.makeDefaultLibrary() else { return nil }

        guard let complexityFunc = library.makeFunction(name: "computeColorComplexity"),
              let neuquantFunc = library.makeFunction(name: "neuquantTrain"),
              let paletteMapFunc = library.makeFunction(name: "paletteMap"),
              let ditherOrderedFunc = library.makeFunction(name: "ditherOrderedAndMap"),
              let ditherEDFunc = library.makeFunction(name: "ditherErrorDiffusionRow"),
              let binStatsFunc = library.makeFunction(name: "computeBinStatistics"),
              let binVarianceFunc = library.makeFunction(name: "computeBinVariance"),
              let haarRowFunc = library.makeFunction(name: "haarRowPass"),
              let haarColFunc = library.makeFunction(name: "haarColumnPass") else {
            return nil
        }

        do {
            complexityPipeline = try device.makeComputePipelineState(function: complexityFunc)
            neuquantPipeline = try device.makeComputePipelineState(function: neuquantFunc)
            paletteMapPipeline = try device.makeComputePipelineState(function: paletteMapFunc)
            ditherOrderedPipeline = try device.makeComputePipelineState(function: ditherOrderedFunc)
            ditherErrorDiffusionPipeline = try device.makeComputePipelineState(function: ditherEDFunc)
            binStatsPipeline = try device.makeComputePipelineState(function: binStatsFunc)
            binVariancePipeline = try device.makeComputePipelineState(function: binVarianceFunc)
            haarRowPipeline = try device.makeComputePipelineState(function: haarRowFunc)
            haarColumnPipeline = try device.makeComputePipelineState(function: haarColFunc)
        } catch {
            return nil
        }

        let maxSize = SuperpixelLevel.full.size
        let maxW = Int(maxSize.width)
        let maxH = Int(maxSize.height)
        let tileSize: UInt32 = 8
        let maxTilesX = (UInt32(maxW) + tileSize - 1) / tileSize
        let maxTilesY = (UInt32(maxH) + tileSize - 1) / tileSize
        let maxTileCount = Int(maxTilesX * maxTilesY)
        let maxPixels = maxW * maxH

        let binCount = 64 * 64
        let haarGridElements = 64 * 64

        guard let complexityBuf = device.makeBuffer(length: maxTileCount * MemoryLayout<TileComplexity>.stride, options: .storageModeShared),
              let paletteBuf = device.makeBuffer(length: 256 * 3 * MemoryLayout<Float>.size, options: .storageModeShared),
              let frequencyBuf = device.makeBuffer(length: 256 * MemoryLayout<Float>.size, options: .storageModeShared),
              let biasBuf = device.makeBuffer(length: 256 * MemoryLayout<Float>.size, options: .storageModeShared),
              let indexedBuf = device.makeBuffer(length: maxPixels, options: .storageModeShared),
              let errA = device.makeBuffer(length: maxW * 3 * MemoryLayout<Float>.size, options: .storageModeShared),
              let errB = device.makeBuffer(length: maxW * 3 * MemoryLayout<Float>.size, options: .storageModeShared),
              let wBuf = device.makeBuffer(length: 4, options: .storageModeShared),
              let hBuf = device.makeBuffer(length: 4, options: .storageModeShared),
              let paramsBuf = device.makeBuffer(length: MemoryLayout<NeuQuantParams>.size, options: .storageModeShared),
              let tprBuf = device.makeBuffer(length: 4, options: .storageModeShared),
              let binStatsBuf = device.makeBuffer(length: binCount * MemoryLayout<BinStats>.stride, options: .storageModeShared),
              let binStatsParamsBuf = device.makeBuffer(length: MemoryLayout<BinStatsParams>.size, options: .storageModeShared),
              let haarGridBuf = device.makeBuffer(length: haarGridElements * MemoryLayout<SIMD4<Float>>.size, options: .storageModeShared),
              let haarTempBuf = device.makeBuffer(length: haarGridElements * MemoryLayout<SIMD4<Float>>.size, options: .storageModeShared),
              let haarGridSizeBuf = device.makeBuffer(length: MemoryLayout<UInt32>.size, options: .storageModeShared),
              let haarCurrentSizeBuf = device.makeBuffer(length: MemoryLayout<UInt32>.size, options: .storageModeShared)
        else {
            return nil
        }

        self.bufferPool = BufferPool(
            complexityBuffer: complexityBuf,
            paletteBuffer: paletteBuf,
            frequencyBuffer: frequencyBuf,
            biasBuffer: biasBuf,
            indexedBuffer: indexedBuf,
            errorBufferA: errA,
            errorBufferB: errB,
            widthBuffer: wBuf,
            heightBuffer: hBuf,
            paramsBuffer: paramsBuf,
            tilesPerRowBuffer: tprBuf,
            binStatsBuffer: binStatsBuf,
            binStatsParamsBuffer: binStatsParamsBuf,
            haarGridBuffer: haarGridBuf,
            haarTempBuffer: haarTempBuf,
            haarGridSizeBuffer: haarGridSizeBuf,
            haarCurrentSizeBuffer: haarCurrentSizeBuf
        )
    }

    // MARK: - Frame Processing

    /// Process a single captured frame through the full GPU pipeline.
    /// The `qualityEngine` parameter is the RGBA89a addition — measures perceptual quality after quantization.
    func processFrame(
        _ frame: CapturedFrame,
        superpixelLevel: SuperpixelLevel,
        ditherMode: DitherMode,
        exposureAdjustment: Float = 0.0,
        frameIndex: Int = 0
    ) -> CapturedFrame? {
        var result = frame
        let targetSize = superpixelLevel.size
        Logger.processing.info("Processing frame \(frameIndex): \(Int(targetSize.width))x\(Int(targetSize.height)), dither=\(String(describing: ditherMode))")

        // Step 1: RAW -> cropped CGImage
        guard let rawData = frame.rawData,
              let cgImage = rawProcessor.processRAW(dngData: rawData, targetSize: targetSize, exposureAdjustment: exposureAdjustment) else {
            Logger.processing.error("RAW processing failed for frame \(frameIndex)")
            return nil
        }

        let width = Int(targetSize.width)
        let height = Int(targetSize.height)

        // Step 2: CGImage -> MTLTexture
        guard let inputTexture = cgImageToTexture(cgImage, width: width, height: height) else {
            return nil
        }

        // Step 3: Write per-frame parameters
        let tileSize: UInt32 = 8
        let tilesX = (UInt32(width) + tileSize - 1) / tileSize
        let tilesY = (UInt32(height) + tileSize - 1) / tileSize

        bufferPool.widthBuffer.contents().storeBytes(of: UInt32(width), as: UInt32.self)
        bufferPool.heightBuffer.contents().storeBytes(of: UInt32(height), as: UInt32.self)

        var neuquantParams = NeuQuantParams(
            networkSize: 256,
            samplingFactor: 1,
            pixelCount: UInt32(width * height),
            width: UInt32(width),
            height: UInt32(height),
            cycles: 1
        )
        bufferPool.paramsBuffer.contents().copyMemory(from: &neuquantParams, byteCount: MemoryLayout<NeuQuantParams>.size)
        bufferPool.tilesPerRowBuffer.contents().storeBytes(of: tilesX, as: UInt32.self)

        var binParams = BinStatsParams(imageWidth: UInt32(width), imageHeight: UInt32(height), gridSize: 64, _padding: 0)
        bufferPool.binStatsParamsBuffer.contents().copyMemory(from: &binParams, byteCount: MemoryLayout<BinStatsParams>.size)

        let rowErrorSize = width * 3 * MemoryLayout<Float>.size
        memset(bufferPool.errorBufferA.contents(), 0, rowErrorSize)
        memset(bufferPool.errorBufferB.contents(), 0, rowErrorSize)

        // Step 4: Execute GPU pipeline
        guard let commandBuffer = commandQueue.makeCommandBuffer() else { return nil }

        // Bin Statistics pass 1
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(binStatsPipeline)
            encoder.setTexture(inputTexture, index: 0)
            encoder.setBuffer(bufferPool.binStatsBuffer, offset: 0, index: 0)
            encoder.setBuffer(bufferPool.binStatsParamsBuffer, offset: 0, index: 1)
            encoder.dispatchThreadgroups(
                MTLSize(width: 64, height: 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            encoder.endEncoding()
        }

        // Bin Statistics pass 2
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(binVariancePipeline)
            encoder.setTexture(inputTexture, index: 0)
            encoder.setBuffer(bufferPool.binStatsBuffer, offset: 0, index: 0)
            encoder.setBuffer(bufferPool.binStatsParamsBuffer, offset: 0, index: 1)
            encoder.dispatchThreadgroups(
                MTLSize(width: 64, height: 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            encoder.endEncoding()
        }

        // Complexity compute
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(complexityPipeline)
            encoder.setTexture(inputTexture, index: 0)
            encoder.setBuffer(bufferPool.complexityBuffer, offset: 0, index: 0)
            encoder.setBuffer(bufferPool.widthBuffer, offset: 0, index: 1)
            encoder.setBuffer(bufferPool.heightBuffer, offset: 0, index: 2)

            let threadgroupSize = MTLSize(width: 8, height: 8, depth: 1)
            let gridSize = MTLSize(width: Int(tilesX), height: Int(tilesY), depth: 1)
            encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadgroupSize)
            encoder.endEncoding()
        }

        // NeuQuant training
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(neuquantPipeline)
            encoder.setTexture(inputTexture, index: 0)
            encoder.setBuffer(bufferPool.paletteBuffer, offset: 0, index: 0)
            encoder.setBuffer(bufferPool.frequencyBuffer, offset: 0, index: 1)
            encoder.setBuffer(bufferPool.biasBuffer, offset: 0, index: 2)
            encoder.setBuffer(bufferPool.complexityBuffer, offset: 0, index: 3)
            encoder.setBuffer(bufferPool.paramsBuffer, offset: 0, index: 4)
            encoder.setBuffer(bufferPool.tilesPerRowBuffer, offset: 0, index: 5)
            encoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            encoder.endEncoding()
        }

        // Dithering + palette mapping
        if ditherMode == .ordered {
            if let encoder = commandBuffer.makeComputeCommandEncoder() {
                encoder.setComputePipelineState(ditherOrderedPipeline)
                encoder.setTexture(inputTexture, index: 0)
                encoder.setBuffer(bufferPool.indexedBuffer, offset: 0, index: 0)
                encoder.setBuffer(bufferPool.paletteBuffer, offset: 0, index: 1)
                encoder.setBuffer(bufferPool.widthBuffer, offset: 0, index: 2)

                let w = ditherOrderedPipeline.threadExecutionWidth
                let h = ditherOrderedPipeline.maxTotalThreadsPerThreadgroup / w
                encoder.dispatchThreads(
                    MTLSize(width: width, height: height, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1)
                )
                encoder.endEncoding()
            }
        } else {
            for row in 0..<height {
                if let encoder = commandBuffer.makeComputeCommandEncoder() {
                    encoder.setComputePipelineState(ditherErrorDiffusionPipeline)
                    encoder.setTexture(inputTexture, index: 0)
                    encoder.setBuffer(bufferPool.indexedBuffer, offset: 0, index: 0)
                    encoder.setBuffer(bufferPool.paletteBuffer, offset: 0, index: 1)
                    encoder.setBuffer(bufferPool.widthBuffer, offset: 0, index: 2)

                    let currentErrorBuf = (row % 2 == 0) ? bufferPool.errorBufferA : bufferPool.errorBufferB
                    let nextErrorBuf = (row % 2 == 0) ? bufferPool.errorBufferB : bufferPool.errorBufferA
                    encoder.setBuffer(currentErrorBuf, offset: 0, index: 3)
                    encoder.setBuffer(nextErrorBuf, offset: 0, index: 4)

                    var currentRow = UInt32(row)
                    encoder.setBytes(&currentRow, length: 4, index: 5)

                    encoder.dispatchThreads(
                        MTLSize(width: 1, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
                    )
                    encoder.endEncoding()
                }
            }
        }

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        // Step 5: Read back palette + indexed pixels
        let palettePtr = bufferPool.paletteBuffer.contents().bindMemory(to: Float.self, capacity: 256 * 3)
        var paletteBytes = [UInt8](repeating: 0, count: 256 * 3)
        for i in 0..<(256 * 3) {
            paletteBytes[i] = UInt8(max(0, min(255, palettePtr[i] * 255.0)))
        }

        let indexedPtr = bufferPool.indexedBuffer.contents().bindMemory(to: UInt8.self, capacity: width * height)
        let indexedPixels = Array(UnsafeBufferPointer(start: indexedPtr, count: width * height))

        // *** RGBA89a ADDITION: Quality measurement pass ***
        if let engine = self.qualityEngine {
            let metrics = engine.measureQuality(
                originalTexture: inputTexture,
                palette: paletteBytes,
                indexedPixels: indexedPixels,
                width: width,
                height: height
            )
            result.qualityMetrics = metrics
        }

        // Step 6: Read back bin statistics
        let binStatsPtr = bufferPool.binStatsBuffer.contents().bindMemory(to: BinStats.self, capacity: 64 * 64)
        var binMeans = [SIMD4<Float>](repeating: .zero, count: 64 * 64)
        var binVariances = [SIMD4<Float>](repeating: .zero, count: 64 * 64)
        var binMins = [SIMD4<Float>](repeating: .zero, count: 64 * 64)
        var binMaxs = [SIMD4<Float>](repeating: .zero, count: 64 * 64)

        var totalLuminance: Float = 0.0
        for i in 0..<(64 * 64) {
            let stat = binStatsPtr[i]
            binMeans[i] = SIMD4<Float>(stat.mean.x, stat.mean.y, stat.mean.z, stat.mean.w)
            binVariances[i] = SIMD4<Float>(stat.variance.x, stat.variance.y, stat.variance.z, stat.variance.w)
            binMins[i] = SIMD4<Float>(stat.minVal.x, stat.minVal.y, stat.minVal.z, stat.minVal.w)
            binMaxs[i] = SIMD4<Float>(stat.maxVal.x, stat.maxVal.y, stat.maxVal.z, stat.maxVal.w)
            totalLuminance += stat.mean.x * 0.2126 + stat.mean.y * 0.7152 + stat.mean.z * 0.0722
        }

        // Step 7: Haar wavelet decomposition
        let haarGridPtr = bufferPool.haarGridBuffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: 64 * 64)
        for i in 0..<(64 * 64) {
            haarGridPtr[i] = binMeans[i]
        }

        bufferPool.haarGridSizeBuffer.contents().storeBytes(of: UInt32(64), as: UInt32.self)

        for level in 0..<6 {
            let currentSize = UInt32(64 >> level)
            bufferPool.haarCurrentSizeBuffer.contents().storeBytes(of: currentSize, as: UInt32.self)

            guard let haarCmdBuf = commandQueue.makeCommandBuffer() else { break }
            let half = Int(currentSize / 2)

            if let encoder = haarCmdBuf.makeComputeCommandEncoder() {
                encoder.setComputePipelineState(haarRowPipeline)
                encoder.setBuffer(bufferPool.haarGridBuffer, offset: 0, index: 0)
                encoder.setBuffer(bufferPool.haarTempBuffer, offset: 0, index: 1)
                encoder.setBuffer(bufferPool.haarGridSizeBuffer, offset: 0, index: 2)
                encoder.setBuffer(bufferPool.haarCurrentSizeBuffer, offset: 0, index: 3)
                encoder.dispatchThreads(
                    MTLSize(width: half, height: Int(currentSize), depth: 1),
                    threadsPerThreadgroup: MTLSize(width: min(half, 32), height: min(Int(currentSize), 8), depth: 1)
                )
                encoder.endEncoding()
            }

            if let encoder = haarCmdBuf.makeComputeCommandEncoder() {
                encoder.setComputePipelineState(haarColumnPipeline)
                encoder.setBuffer(bufferPool.haarTempBuffer, offset: 0, index: 0)
                encoder.setBuffer(bufferPool.haarGridBuffer, offset: 0, index: 1)
                encoder.setBuffer(bufferPool.haarGridSizeBuffer, offset: 0, index: 2)
                encoder.setBuffer(bufferPool.haarCurrentSizeBuffer, offset: 0, index: 3)
                encoder.dispatchThreads(
                    MTLSize(width: Int(currentSize), height: half, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: min(Int(currentSize), 32), height: min(half, 8), depth: 1)
                )
                encoder.endEncoding()
            }

            haarCmdBuf.commit()
            haarCmdBuf.waitUntilCompleted()
        }

        // Step 8: Sparse thresholding
        let haarCoeffs = Array(UnsafeBufferPointer(start: haarGridPtr, count: 64 * 64))
        let sparseData = applyHaarThresholding(coefficients: haarCoeffs)

        // Step 9: Construct FrameAnalytics
        var analytics = FrameAnalytics(
            binMeans: binMeans,
            binVariances: binVariances,
            binMins: binMins,
            binMaxs: binMaxs,
            haarCoefficients: sparseData,
            meanLuminance: totalLuminance / Float(64 * 64),
            frameIndex: frameIndex
        )

        // Step 10: Inter-frame analysis
        let interFrameResult = analysisService.addFrame(analytics)
        analytics.noiseEstimate = interFrameResult.noiseEstimate

        Logger.analytics.info("Frame \(frameIndex): luminance=\(analytics.meanLuminance), noise=\(interFrameResult.noiseEstimate), haar=\(sparseData.indices.count) coeffs")

        // Populate result
        result.palette = paletteBytes
        result.indexedPixels = indexedPixels
        result.width = width
        result.height = height
        result.rawData = nil
        result.analytics = analytics
        result.interFrameResult = interFrameResult

        Logger.processing.info("Frame \(frameIndex) processed: \(paletteBytes.count / 3) palette colors, \(indexedPixels.count) pixels")

        result.thumbnail = generateThumbnail(palette: paletteBytes, indexed: indexedPixels, width: width, height: height)

        return result
    }

    func resetAnalysis() {
        analysisService.reset()
    }

    // MARK: - Haar Thresholding

    private func applyHaarThresholding(coefficients: [SIMD4<Float>]) -> SparseWaveletData {
        var indices: [UInt16] = [0]
        var values: [SIMD4<Float>] = [coefficients[0]]

        var magnitudes: [(index: Int, magnitude: Float)] = []
        for i in 1..<coefficients.count {
            let c = coefficients[i]
            let mag = sqrt(c.x * c.x + c.y * c.y + c.z * c.z)
            magnitudes.append((i, mag))
        }

        magnitudes.sort { $0.magnitude > $1.magnitude }
        let keepCount = max(1, magnitudes.count / 5)

        for j in 0..<keepCount {
            indices.append(UInt16(magnitudes[j].index))
            values.append(coefficients[magnitudes[j].index])
        }

        return SparseWaveletData(
            indices: indices,
            values: values,
            levels: 6,
            gridSize: 64
        )
    }

    // MARK: - Helpers

    private func cgImageToTexture(_ cgImage: CGImage, width: Int, height: Int) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared

        guard let texture = device.makeTexture(descriptor: desc) else { return nil }

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        let bytesPerRow = width * 4
        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }

        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        guard let data = context.data else { return nil }

        texture.replace(
            region: MTLRegionMake2D(0, 0, width, height),
            mipmapLevel: 0,
            withBytes: data,
            bytesPerRow: bytesPerRow
        )

        return texture
    }

    private func generateThumbnail(palette: [UInt8], indexed: [UInt8], width: Int, height: Int) -> CGImage? {
        let thumbW = min(72, width)
        let thumbH = min(128, height)
        let scaleX = width / thumbW
        let scaleY = height / thumbH

        var rgbaData = [UInt8](repeating: 0, count: thumbW * thumbH * 4)

        for y in 0..<thumbH {
            for x in 0..<thumbW {
                let srcX = x * scaleX
                let srcY = y * scaleY
                let idx = Int(indexed[srcY * width + srcX])
                let dstOffset = (y * thumbW + x) * 4
                rgbaData[dstOffset + 0] = palette[idx * 3 + 0]
                rgbaData[dstOffset + 1] = palette[idx * 3 + 1]
                rgbaData[dstOffset + 2] = palette[idx * 3 + 2]
                rgbaData[dstOffset + 3] = 255
            }
        }

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let context = CGContext(
            data: &rgbaData,
            width: thumbW,
            height: thumbH,
            bitsPerComponent: 8,
            bytesPerRow: thumbW * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }

        return context.makeImage()
    }
}
