import Foundation
import CoreGraphics

/// A single captured and processed frame ready for GIF assembly.
struct CapturedFrame: Identifiable, Sendable {
    let id: UUID
    let timestamp: Date
    let lens: LensOption

    var rawData: Data?
    var palette: [UInt8]?
    var indexedPixels: [UInt8]?
    var width: Int = 0
    var height: Int = 0
    var thumbnail: CGImage?
    var analytics: FrameAnalytics?
    var interFrameResult: InterFrameResult?
    var qualityMetrics: QualityMetrics?

    init(rawData: Data, lens: LensOption) {
        self.id = UUID()
        self.timestamp = Date()
        self.lens = lens
        self.rawData = rawData
    }
}
