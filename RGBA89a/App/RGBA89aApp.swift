import SwiftUI

@main
struct RGBA89aApp: App {
    @State private var settings = GIFSettings()

    var body: some Scene {
        WindowGroup {
            LensSelectionView()
                .environment(settings)
        }
    }
}

/// Lens selection screen — entry point for the camera flow.
/// User picks a lens, then navigates to CameraView.
struct LensSelectionView: View {
    @State private var path = NavigationPath()

    var body: some View {
        NavigationStack(path: $path) {
            VStack(spacing: 40) {
                Spacer()

                VStack(spacing: 12) {
                    Text("RGBA89a")
                        .font(.system(size: 40, weight: .bold, design: .monospaced))

                    Text("RAW to GIF with Perceptual Quality")
                        .font(.headline)
                        .foregroundStyle(.secondary)
                }

                VStack(spacing: 16) {
                    Text("Select Lens")
                        .font(.title3.weight(.semibold))

                    ForEach(LensOption.allCases) { lens in
                        Button {
                            path.append(lens)
                        } label: {
                            HStack {
                                Text(lens.displayName)
                                    .font(.title2.weight(.medium))
                                Spacer()
                                Image(systemName: "camera")
                                    .foregroundStyle(.secondary)
                            }
                            .padding()
                            .frame(maxWidth: .infinity)
                            .background(
                                RoundedRectangle(cornerRadius: 12)
                                    .fill(.ultraThinMaterial)
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 32)

                Spacer()

                Text("CIEDE2000 + SSIM + Oklab Quality Measurement")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
                    .padding(.bottom)
            }
            .navigationDestination(for: LensOption.self) { lens in
                CameraView(initialLens: lens, path: $path)
            }
        }
    }
}
