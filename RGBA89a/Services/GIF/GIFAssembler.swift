import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import os

enum GIFError: Error, LocalizedError, DomainError {
    case destinationCreationFailed
    case finalizationFailed
    case noFrames
    case invalidPalette

    var domain: String { "GIF" }

    var errorDescription: String? {
        switch self {
        case .destinationCreationFailed: return "Failed to create GIF destination"
        case .finalizationFailed:        return "Failed to finalize GIF"
        case .noFrames:                  return "No frames to assemble"
        case .invalidPalette:            return "Invalid color palette"
        }
    }
}

/// Assembles processed frames into an animated GIF using ImageIO.
///
/// Each frame is reconstructed from its indexed pixel buffer + NeuQuant palette
/// into a CGImage, then added to a CGImageDestination with the configured delay.
///
/// GIF89a format: max 256 colors per frame, LZW compressed.
struct GIFAssembler: GIFAssembling {
    typealias Frame = CapturedFrame

    /// Creates an animated GIF Data blob from processed frames.
    ///
    /// - Parameters:
    ///   - frames: Array of processed CapturedFrames with palette + indexed pixels
    ///   - frameDelay: Delay between frames in seconds (e.g., 0.1 for 10fps)
    ///   - loopCount: Number of loops (0 = infinite)
    /// - Returns: The animated GIF file data
    static func assemble(
        frames: [CapturedFrame],
        frameDelay: Double,
        loopCount: Int
    ) throws -> Data {
        guard !frames.isEmpty else { throw GIFError.noFrames }

        let data = NSMutableData()

        guard let destination = CGImageDestinationCreateWithData(
            data as CFMutableData,
            UTType.gif.identifier as CFString,
            frames.count,
            nil
        ) else {
            throw GIFError.destinationCreationFailed
        }

        // GIF-level properties: loop count
        let gifProperties: [String: Any] = [
            kCGImagePropertyGIFDictionary as String: [
                kCGImagePropertyGIFLoopCount as String: loopCount
            ]
        ]
        CGImageDestinationSetProperties(destination, gifProperties as CFDictionary)

        // Add each frame, merging duplicates by extending the previous frame's delay
        var addedCount = 0
        var pendingImage: CGImage? = nil
        var pendingDelay: Double = frameDelay

        for (index, frame) in frames.enumerated() {
            let isDuplicate = frame.interFrameResult?.isDuplicate ?? false

            if isDuplicate && pendingImage != nil {
                // Extend the pending frame's delay instead of adding a new frame
                pendingDelay += frameDelay
                Logger.gif.debug("Frame \(index) merged as duplicate (delay now \(pendingDelay)s)")
                continue
            }

            // Flush the pending frame before starting a new one
            if let pending = pendingImage {
                let props: [String: Any] = [
                    kCGImagePropertyGIFDictionary as String: [
                        kCGImagePropertyGIFDelayTime as String: pendingDelay
                    ]
                ]
                CGImageDestinationAddImage(destination, pending, props as CFDictionary)
                addedCount += 1
            }

            // Reconstruct this frame as the new pending image
            guard let cgImage = reconstructCGImage(from: frame) else {
                Logger.gif.warning("Frame \(index) skipped: failed to reconstruct CGImage (palette=\(frame.palette != nil), pixels=\(frame.indexedPixels != nil))")
                pendingImage = nil
                pendingDelay = frameDelay
                continue
            }

            pendingImage = cgImage
            pendingDelay = frameDelay
        }

        // Flush the last pending frame
        if let pending = pendingImage {
            let props: [String: Any] = [
                kCGImagePropertyGIFDictionary as String: [
                    kCGImagePropertyGIFDelayTime as String: pendingDelay
                ]
            ]
            CGImageDestinationAddImage(destination, pending, props as CFDictionary)
            addedCount += 1
        }

        guard CGImageDestinationFinalize(destination) else {
            Logger.gif.error("GIF finalization failed after adding \(addedCount) frames")
            throw GIFError.finalizationFailed
        }

        let duplicatesMerged = frames.count - addedCount
        Logger.gif.info("Assembled GIF: \(addedCount)/\(frames.count) frames (\(duplicatesMerged) duplicates merged), \(data.length) bytes")
        return data as Data
    }

    /// Reconstructs a CGImage from indexed pixels + palette.
    ///
    /// Creates an indexed-color CGImage using the 256-entry palette.
    /// This is the most memory-efficient representation for GIF frames.
    private static func reconstructCGImage(from frame: CapturedFrame) -> CGImage? {
        guard let palette = frame.palette,
              let indexed = frame.indexedPixels,
              frame.width > 0, frame.height > 0 else {
            return nil
        }

        let width = frame.width
        let height = frame.height

        // Convert indexed pixels to RGBA for CGImage creation
        var rgbaData = [UInt8](repeating: 0, count: width * height * 4)

        for i in 0..<(width * height) {
            let paletteIdx = Int(indexed[i])
            let dstOffset = i * 4
            rgbaData[dstOffset + 0] = palette[paletteIdx * 3 + 0]  // R
            rgbaData[dstOffset + 1] = palette[paletteIdx * 3 + 1]  // G
            rgbaData[dstOffset + 2] = palette[paletteIdx * 3 + 2]  // B
            rgbaData[dstOffset + 3] = 255                           // A
        }

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let context = CGContext(
            data: &rgbaData,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return nil
        }

        return context.makeImage()
    }
}
