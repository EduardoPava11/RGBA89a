import AVFoundation
import CoreMedia

/// Receives live BGRA frames from AVCaptureVideoDataOutput and forwards
/// the latest CMSampleBuffer to the MetalRenderer for viewfinder display.
///
/// This runs on a dedicated serial queue. The MetalRenderer pulls the latest
/// buffer on each draw call, so we only keep the most recent frame.
final class VideoDataOutputHandler: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, VideoFrameProviding, @unchecked Sendable {

    /// The most recent sample buffer from the camera.
    /// Read by MetalRenderer on its render thread.
    private(set) var latestSampleBuffer: CMSampleBuffer?

    /// Lock-free atomic flag for buffer swap
    private let lock = NSLock()

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        lock.lock()
        latestSampleBuffer = sampleBuffer
        lock.unlock()
    }

    /// Called by MetalRenderer to consume the latest frame.
    /// Returns nil if no new frame is available.
    func consumeLatestBuffer() -> CMSampleBuffer? {
        lock.lock()
        let buffer = latestSampleBuffer
        latestSampleBuffer = nil
        lock.unlock()
        return buffer
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didDrop sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        // Frames dropped due to processing backpressure — expected, no action needed
    }
}
