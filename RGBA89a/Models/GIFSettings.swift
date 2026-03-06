import SwiftUI

/// Persisted user settings for GIF creation.
///
/// Uses `@Observable` with manual UserDefaults access because
/// `@Observable` and `@AppStorage` property wrappers don't compose.
/// Each getter calls `access(keyPath:)` and each setter wraps in
/// `withMutation(keyPath:)` so SwiftUI views observe changes correctly.
@Observable
final class GIFSettings {

    // MARK: - Resolution

    var superpixelLevel: SuperpixelLevel {
        get {
            access(keyPath: \.superpixelLevel)
            let raw = UserDefaults.standard.integer(forKey: "superpixelLevel")
            return SuperpixelLevel(rawValue: raw) ?? .quarter
        }
        set {
            withMutation(keyPath: \.superpixelLevel) {
                UserDefaults.standard.set(newValue.rawValue, forKey: "superpixelLevel")
            }
        }
    }

    // MARK: - Dither

    var ditherMode: DitherMode {
        get {
            access(keyPath: \.ditherMode)
            let raw = UserDefaults.standard.string(forKey: "ditherMode") ?? DitherMode.ordered.rawValue
            return DitherMode(rawValue: raw) ?? .ordered
        }
        set {
            withMutation(keyPath: \.ditherMode) {
                UserDefaults.standard.set(newValue.rawValue, forKey: "ditherMode")
            }
        }
    }

    // MARK: - Timing

    var frameDelay: Double {
        get {
            access(keyPath: \.frameDelay)
            let val = UserDefaults.standard.double(forKey: "frameDelay")
            return val > 0 ? val : 0.1
        }
        set {
            withMutation(keyPath: \.frameDelay) {
                UserDefaults.standard.set(newValue, forKey: "frameDelay")
            }
        }
    }

    var loopCount: Int {
        get {
            access(keyPath: \.loopCount)
            return UserDefaults.standard.integer(forKey: "loopCount")
        }
        set {
            withMutation(keyPath: \.loopCount) {
                UserDefaults.standard.set(newValue, forKey: "loopCount")
            }
        }
    }

    // MARK: - Advanced

    var maxFrames: Int {
        get {
            access(keyPath: \.maxFrames)
            let val = UserDefaults.standard.integer(forKey: "maxFrames")
            return val > 0 ? val : 15
        }
        set {
            withMutation(keyPath: \.maxFrames) {
                UserDefaults.standard.set(newValue, forKey: "maxFrames")
            }
        }
    }
}
