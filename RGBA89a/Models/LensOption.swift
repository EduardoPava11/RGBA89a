import Foundation

/// Available camera lens options on iPhone 17 Pro's virtual triple camera.
/// Lens switching is controlled via `AVCaptureDevice.videoZoomFactor`.
enum LensOption: String, CaseIterable, Identifiable, Sendable {
    case ultraWide
    case wide
    case telephoto4x
    case telephoto8x

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .ultraWide:   return "0.5×"
        case .wide:        return "1×"
        case .telephoto4x: return "4×"
        case .telephoto8x: return "8×"
        }
    }

    /// The zoom factor to set on the virtual triple camera device.
    /// The hardware automatically engages the correct constituent camera
    /// at each switchover point.
    var zoomFactor: CGFloat {
        switch self {
        case .ultraWide:   return 0.5
        case .wide:        return 1.0
        case .telephoto4x: return 4.0
        case .telephoto8x: return 8.0
        }
    }
}
