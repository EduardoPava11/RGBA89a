import SwiftUI

/// Camera readiness transition screen — shown while camera initializes.
///
/// Shows initialization progress, then a "Start Capturing" button when ready.
/// onReady() callback dismisses modal and viewfinder becomes visible.
struct CameraReadyView: View {
    let selectedLens: LensOption
    let phase: CameraPhase
    let initializationError: String?
    let onReady: () -> Void
    let onRetry: () -> Void
    let onBack: () -> Void

    var body: some View {
        VStack(spacing: 40) {
            Spacer()

            ZStack {
                Circle()
                    .fill(initializationError != nil ? .red : (phase == .ready ? .green : .blue))
                    .frame(width: 80, height: 80)
                    .shadow(color: (initializationError != nil ? Color.red : (phase == .ready ? Color.green : Color.blue)).opacity(0.5), radius: 20)

                if initializationError != nil {
                    Image(systemName: "exclamationmark.triangle")
                        .font(.largeTitle.weight(.bold))
                        .foregroundStyle(.white)
                } else if phase == .initializing {
                    ProgressView()
                        .tint(.white)
                        .scaleEffect(1.5)
                } else {
                    Image(systemName: "checkmark")
                        .font(.largeTitle.weight(.bold))
                        .foregroundStyle(.white)
                }
            }

            VStack(spacing: 16) {
                if phase == .initializing {
                    Text("Initializing Camera")
                        .font(.largeTitle.weight(.bold))

                    Text("Setting up \(selectedLens.displayName) lens with RAW capture...")
                        .font(.headline)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                } else if let error = initializationError {
                    Text("Camera Error")
                        .font(.largeTitle.weight(.bold))
                        .foregroundStyle(.red)

                    Text(error)
                        .font(.headline)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)

                    HStack(spacing: 16) {
                        Button("Go Back") { onBack() }
                            .buttonStyle(.bordered)
                        Button("Retry") { onRetry() }
                            .buttonStyle(.borderedProminent)
                    }
                    .padding(.top, 8)
                } else {
                    Text("Camera Ready")
                        .font(.largeTitle.weight(.bold))

                    Text("\(selectedLens.displayName) lens • RAW capture")
                        .font(.headline)
                        .foregroundStyle(.secondary)
                }
            }

            Spacer()

            if phase == .ready {
                Button {
                    onReady()
                } label: {
                    Text("Start Capturing")
                        .font(.title2.weight(.semibold))
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity)
                        .frame(height: 56)
                        .background(.blue)
                        .clipShape(RoundedRectangle(cornerRadius: 16))
                }
                .padding(.horizontal, 40)
            }

            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(.systemBackground))
    }
}
