import SwiftUI
import Photos

/// View model for GIF preview, creation, and sharing.
@Observable
@MainActor
final class GIFCreationViewModel {

    var gifData: Data?
    var isAssembling = false
    var isSaving = false
    var errorMessage: String?
    var saveSuccess = false

    var settings: GIFSettings?

    var frameDelay: Double {
        get { settings?.frameDelay ?? 0.1 }
        set { settings?.frameDelay = newValue }
    }
    var loopCount: Int {
        get { settings?.loopCount ?? 0 }
        set { settings?.loopCount = newValue }
    }
    var ditherMode: DitherMode {
        get { settings?.ditherMode ?? .ordered }
        set { settings?.ditherMode = newValue }
    }
    var superpixelLevel: SuperpixelLevel {
        get { settings?.superpixelLevel ?? .quarter }
        set { settings?.superpixelLevel = newValue }
    }

    var fileSizeString: String {
        guard let data = gifData else { return "--" }
        let bytes = data.count
        if bytes < 1024 {
            return "\(bytes) B"
        } else if bytes < 1024 * 1024 {
            return String(format: "%.1f KB", Double(bytes) / 1024.0)
        } else {
            return String(format: "%.1f MB", Double(bytes) / (1024.0 * 1024.0))
        }
    }

    func assembleGIF(from project: GIFProject) async {
        isAssembling = true
        defer { isAssembling = false }

        do {
            let data = try await Task.detached(priority: .userInitiated) {
                try GIFAssembler.assemble(
                    frames: project.frames,
                    frameDelay: project.frameDelaySeconds,
                    loopCount: project.loopCount
                )
            }.value

            gifData = data
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func reassemble(frames: [CapturedFrame]) async {
        isAssembling = true
        defer { isAssembling = false }

        do {
            let delay = frameDelay
            let loops = loopCount
            let data = try await Task.detached(priority: .userInitiated) {
                try GIFAssembler.assemble(
                    frames: frames,
                    frameDelay: delay,
                    loopCount: loops
                )
            }.value

            gifData = data
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func saveToPhotos() async {
        guard let data = gifData else { return }

        isSaving = true
        defer { isSaving = false }

        do {
            try await PHPhotoLibrary.shared().performChanges {
                let request = PHAssetCreationRequest.forAsset()
                request.addResource(with: .photo, data: data, options: nil)
            }
            saveSuccess = true
        } catch {
            errorMessage = "Failed to save: \(error.localizedDescription)"
        }
    }
}
