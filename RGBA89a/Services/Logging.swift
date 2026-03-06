import Foundation
import os

extension Logger {
    private static let subsystem = Bundle.main.bundleIdentifier ?? "com.rgba89a"

    static let camera = Logger(subsystem: subsystem, category: "Camera")
    static let metal = Logger(subsystem: subsystem, category: "Metal")
    static let processing = Logger(subsystem: subsystem, category: "Processing")
    static let gif = Logger(subsystem: subsystem, category: "GIF")
    static let ui = Logger(subsystem: subsystem, category: "UI")
    static let analytics = Logger(subsystem: subsystem, category: "Analytics")
    static let quality = Logger(subsystem: subsystem, category: "Quality")
}
