import SwiftUI

/// The camera shutter button with processing indicator.
///
/// Shows a white ring normally, and a spinning progress indicator
/// while a frame is being processed through the GPU pipeline.
struct ShutterButton: View {
    let isProcessing: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle()
                    .strokeBorder(.white, lineWidth: 4)
                    .frame(width: 72, height: 72)

                if isProcessing {
                    ProgressView()
                        .tint(.white)
                        .scaleEffect(1.2)
                } else {
                    Circle()
                        .fill(.white)
                        .frame(width: 60, height: 60)
                }
            }
        }
        .disabled(isProcessing)
        .animation(.easeInOut(duration: 0.15), value: isProcessing)
    }
}
