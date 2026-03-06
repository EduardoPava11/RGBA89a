import Foundation
import CoreGraphics
import Metal
import MetalKit
import AVFoundation
import CoreMedia

// MARK: - Camera Session Typeclass

protocol CameraSessionProviding: AnyObject, Sendable {
    associatedtype Lens: Hashable & CaseIterable & Sendable

    func configureSession() async throws -> [Lens]
    func switchLens(to lens: Lens)
    func captureRAWPhoto() async throws -> Data
    func startRunning()
    func stopRunning()
}

// MARK: - Frame Processing Typeclass

protocol FrameProcessing: Sendable {
    associatedtype Frame
    associatedtype Level
    associatedtype Dither

    func processFrame(_ frame: Frame, superpixelLevel: Level, ditherMode: Dither, exposureAdjustment: Float, frameIndex: Int) -> Frame?
    func resetAnalysis()
}

// MARK: - RAW Processing Typeclass

protocol RAWProcessing: Sendable {
    func processRAW(dngData: Data, targetSize: CGSize, exposureAdjustment: Float) -> CGImage?
}

// MARK: - GIF Assembly Typeclass

protocol GIFAssembling {
    associatedtype Frame

    static func assemble(frames: [Frame], frameDelay: Double, loopCount: Int) throws -> Data
}

// MARK: - Viewfinder Rendering Typeclass

protocol ViewfinderRendering: NSObjectProtocol, MTKViewDelegate, Sendable {
    var device: MTLDevice { get }
    var videoHandler: (any VideoFrameProviding)? { get set }
}

// MARK: - Video Frame Providing Typeclass

protocol VideoFrameProviding: AnyObject, Sendable {
    func consumeLatestBuffer() -> CMSampleBuffer?
}

// MARK: - Quality Measuring Typeclass

protocol QualityMeasuring: Sendable {
    func measureQuality(
        originalTexture: MTLTexture,
        palette: [UInt8],
        indexedPixels: [UInt8],
        width: Int,
        height: Int
    ) -> QualityMetrics
}

// MARK: - Domain Error Protocol

protocol DomainError: LocalizedError, Sendable {
    var domain: String { get }
}
