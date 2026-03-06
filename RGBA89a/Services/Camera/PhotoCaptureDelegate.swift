import AVFoundation

/// Handles the AVCapturePhotoCaptureDelegate callbacks and bridges them
/// to Swift concurrency via CheckedContinuation.
///
/// Each capture creates a new delegate instance holding the continuation.
/// The delegate extracts the RAW DNG file data and resumes the continuation.
final class PhotoCaptureDelegate: NSObject, AVCapturePhotoCaptureDelegate, @unchecked Sendable {

    private var continuation: CheckedContinuation<Data, Error>?

    init(continuation: CheckedContinuation<Data, Error>) {
        self.continuation = continuation
        super.init()
    }

    func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishProcessingPhoto photo: AVCapturePhoto,
        error: Error?
    ) {
        guard let continuation = continuation else { return }
        self.continuation = nil

        if let error {
            continuation.resume(throwing: CameraError.captureFailed(error.localizedDescription))
            return
        }

        // Extract RAW DNG file data
        guard let rawData = photo.fileDataRepresentation() else {
            continuation.resume(throwing: CameraError.captureFailed("No file data in RAW photo"))
            return
        }

        continuation.resume(returning: rawData)
    }
}
