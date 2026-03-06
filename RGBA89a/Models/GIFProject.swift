import Foundation
import CoreGraphics

enum DitherMode: String, CaseIterable, Identifiable, Sendable {
    case ordered
    case errorDiffusion

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .ordered:        return "Ordered (Retro)"
        case .errorDiffusion: return "Error Diffusion"
        }
    }
}

enum SuperpixelLevel: Int, CaseIterable, Identifiable, Sendable {
    case full    = 0
    case half    = 1
    case quarter = 2
    case eighth  = 3
    case tiny    = 4

    var id: Int { rawValue }

    var size: CGSize {
        switch self {
        case .full:    return CGSize(width: 1152, height: 2048)
        case .half:    return CGSize(width: 576, height: 1024)
        case .quarter: return CGSize(width: 288, height: 512)
        case .eighth:  return CGSize(width: 144, height: 256)
        case .tiny:    return CGSize(width: 72, height: 128)
        }
    }

    var displayName: String {
        let s = size
        return "\(Int(s.width))×\(Int(s.height))"
    }
}

struct GIFProject: Identifiable, Sendable {
    let id: UUID
    var frames: [CapturedFrame]
    var frameDelaySeconds: Double = 0.1
    var loopCount: Int = 0
    var superpixelLevel: SuperpixelLevel = .quarter
    var ditherMode: DitherMode = .ordered
    var createdAt: Date
    var qualityReport: QualityReport?

    var outputSize: CGSize { superpixelLevel.size }

    init(frames: [CapturedFrame] = []) {
        self.id = UUID()
        self.frames = frames
        self.createdAt = Date()
    }
}
