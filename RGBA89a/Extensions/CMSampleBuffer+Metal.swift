import CoreMedia
import CoreVideo
import Metal

/// Extension to convert CMSampleBuffer → MTLTexture via CVMetalTextureCache.
/// This avoids copying pixel data between CPU and GPU memory.
extension CMSampleBuffer {

    /// Creates a Metal texture from this sample buffer's pixel data.
    /// The texture shares memory with the CVPixelBuffer — zero-copy.
    ///
    /// Returns both the CVMetalTexture and the MTLTexture. The caller MUST retain
    /// the CVMetalTexture for as long as the MTLTexture is in use — Apple docs state
    /// the MTLTexture is only valid for the lifetime of the CVMetalTexture.
    ///
    /// - Parameters:
    ///   - textureCache: A CVMetalTextureCache created for the Metal device.
    ///   - pixelFormat: The Metal pixel format (must match the CVPixelBuffer format).
    /// - Returns: A tuple of (CVMetalTexture, MTLTexture), or nil on failure.
    func toMTLTexture(
        textureCache: CVMetalTextureCache,
        pixelFormat: MTLPixelFormat = .bgra8Unorm
    ) -> (cvTexture: CVMetalTexture, mtlTexture: MTLTexture)? {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(self) else {
            return nil
        }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)

        var cvTexture: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            textureCache,
            pixelBuffer,
            nil,
            pixelFormat,
            width,
            height,
            0,  // plane index
            &cvTexture
        )

        guard status == kCVReturnSuccess,
              let cvTexture,
              let mtlTexture = CVMetalTextureGetTexture(cvTexture) else {
            return nil
        }

        return (cvTexture, mtlTexture)
    }
}
