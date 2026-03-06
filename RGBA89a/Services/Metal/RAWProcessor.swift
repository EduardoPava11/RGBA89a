import CoreImage
import Metal
import CoreGraphics
import os

/// Wraps CIRAWFilter for processing captured DNG files.
///
/// Key design choices:
/// - `draftModeEnabled = true` for speed
/// - Noise reduction and sharpening DISABLED — motion blur is intentional
/// - Uses Core Image's lazy evaluation: only the requested 9:16 crop region is demosaiced
final class RAWProcessor: RAWProcessing, Sendable {

    /// The Metal-backed CIContext for rendering CIImages to CGImages/MTLTextures.
    let ciContext: CIContext

    init(metalDevice: MTLDevice) {
        self.ciContext = CIContext(
            mtlDevice: metalDevice,
            options: [
                .cacheIntermediates: false,
                .priorityRequestLow: false
            ]
        )
    }

    /// Processes a DNG data blob into a cropped 9:16 CGImage at the specified superpixel level.
    ///
    /// Core Image is lazy: `createCGImage(from: cropRect)` only demosaics the pixels
    /// within `cropRect`, skipping ~44% of the 4:3 sensor data.
    ///
    /// - Parameters:
    ///   - dngData: Raw DNG file data from AVCapturePhoto
    ///   - targetSize: Output dimensions (e.g., 288×512 for quarter superpixel)
    /// - Returns: A CGImage at exactly `targetSize` in 9:16 ratio
    func processRAW(dngData: Data, targetSize: CGSize, exposureAdjustment: Float = 0.0) -> CGImage? {
        Logger.processing.info("Processing RAW: target \(Int(targetSize.width))×\(Int(targetSize.height)), data \(dngData.count) bytes")
        guard let rawFilter = CIRAWFilter(imageData: dngData, identifierHint: nil) else {
            Logger.processing.error("CIRAWFilter returned nil for DNG data (\(dngData.count) bytes)")
            return nil
        }

        // Speed: enable draft mode for faster demosaicing
        rawFilter.isDraftModeEnabled = true

        // DISABLE noise reduction — 1/125s motion blur is the aesthetic
        rawFilter.luminanceNoiseReductionAmount = 0
        rawFilter.colorNoiseReductionAmount = 0
        rawFilter.moireReductionAmount = 0

        // DISABLE sharpening — preserve the natural softness of motion blur
        rawFilter.sharpnessAmount = 0

        // Apply exposure compensation matching the viewfinder's auto-exposure
        rawFilter.exposure = exposureAdjustment

        // Set a reasonable white balance (daylight default)
        rawFilter.neutralTemperature = 5500
        rawFilter.neutralTint = 0

        // Scale factor: reduce the output to save GPU work
        if let fullImage = rawFilter.outputImage {
            let fullWidth = fullImage.extent.width
            let scale = min(1.0, (targetSize.width * 2.0) / fullWidth)
            rawFilter.scaleFactor = Float(scale)
        }

        guard let outputImage = rawFilter.outputImage else {
            Logger.processing.error("CIRAWFilter produced no output image")
            return nil
        }

        // Compute 9:16 center crop from the (likely ~4:3) output
        let extent = outputImage.extent
        let targetRatio = targetSize.width / targetSize.height  // 9/16 = 0.5625
        let sourceRatio = extent.width / extent.height

        let cropRect: CGRect
        if sourceRatio > targetRatio {
            // Source is wider than 9:16 — crop horizontally
            let newWidth = extent.height * targetRatio
            let xOffset = (extent.width - newWidth) / 2.0
            cropRect = CGRect(x: extent.minX + xOffset, y: extent.minY, width: newWidth, height: extent.height)
        } else {
            // Source is taller than 9:16 — crop vertically
            let newHeight = extent.width / targetRatio
            let yOffset = (extent.height - newHeight) / 2.0
            cropRect = CGRect(x: extent.minX, y: extent.minY + yOffset, width: extent.width, height: newHeight)
        }

        // Crop (lazy — CI only computes pixels in cropRect)
        let cropped = outputImage.cropped(to: cropRect)

        // Scale to exact target size
        let scaleX = targetSize.width / cropped.extent.width
        let scaleY = targetSize.height / cropped.extent.height
        let scaled = cropped.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))

        // Render into sRGB — this bakes the sRGB transfer function (~gamma 2.2)
        // into the output pixels, matching what the viewfinder displays.
        // GIF viewers universally assume sRGB, so this is the correct output space.
        let sRGBColorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let result = ciContext.createCGImage(scaled, from: scaled.extent, format: .RGBA8, colorSpace: sRGBColorSpace) else {
            Logger.processing.error("Failed to create CGImage from processed CIImage")
            return nil
        }
        return result
    }
}
