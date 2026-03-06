import SwiftUI

/// Preview screen after capture: shows the animated GIF with quality metrics dashboard.
///
/// The key RGBA89a differentiator: after GIF creation, the Quality Dashboard displays
/// CIEDE2000 ΔE₀₀, SSIM, Oklab ΔE, and palette utilization metrics — proving
/// measurable understanding of the perceptual impact of color quantization.
struct GIFPreviewView: View {
    let project: GIFProject
    let onDismiss: () -> Void

    @State private var gifVM = GIFCreationViewModel()
    @State private var showShareSheet = false
    @State private var showQualityDashboard = true
    @Environment(GIFSettings.self) private var settings

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 20) {
                    // GIF Preview
                    gifPreview
                        .frame(maxWidth: .infinity)
                        .aspectRatio(9.0/16.0, contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: 16))
                        .padding(.horizontal)

                    if gifVM.gifData != nil {
                        Text("Size: \(gifVM.fileSizeString)")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }

                    // Quality Dashboard — the RGBA89a differentiator
                    if let report = project.qualityReport {
                        QualityDashboardView(report: report, frames: project.frames)
                            .padding(.horizontal)
                    }

                    // Frame thumbnails
                    frameStrip

                    // Controls
                    controlsSection

                    // Actions
                    actionsSection
                }
                .padding(.vertical)
            }
            .navigationTitle("Preview")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Discard") { onDismiss() }
                }
            }
        }
        .task {
            gifVM.settings = settings
            await gifVM.assembleGIF(from: project)
        }
    }

    // MARK: - Subviews

    @ViewBuilder
    private var gifPreview: some View {
        if gifVM.isAssembling {
            RoundedRectangle(cornerRadius: 16)
                .fill(.black.opacity(0.3))
                .overlay {
                    ProgressView("Creating GIF...")
                        .tint(.white)
                        .foregroundStyle(.white)
                }
        } else if let data = gifVM.gifData {
            AnimatedGIFView(data: data)
        } else {
            RoundedRectangle(cornerRadius: 16)
                .fill(.black.opacity(0.3))
                .overlay {
                    Text("No preview available")
                        .foregroundStyle(.secondary)
                }
        }
    }

    private var frameStrip: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(Array(project.frames.enumerated()), id: \.offset) { index, frame in
                    if let thumbnail = frame.thumbnail {
                        Image(decorative: thumbnail, scale: 1.0)
                            .resizable()
                            .aspectRatio(9.0/16.0, contentMode: .fit)
                            .frame(width: 45, height: 80)
                            .clipShape(RoundedRectangle(cornerRadius: 6))
                    } else {
                        RoundedRectangle(cornerRadius: 6)
                            .fill(.gray.opacity(0.3))
                            .frame(width: 45, height: 80)
                            .overlay {
                                Text("\(index + 1)")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                    }
                }
            }
            .padding(.horizontal)
        }
    }

    private var controlsSection: some View {
        VStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Speed: \(String(format: "%.0f", 1.0/gifVM.frameDelay)) fps")
                    .font(.subheadline.weight(.medium))

                Slider(value: $gifVM.frameDelay, in: 0.04...0.5, step: 0.01)
                    .onChange(of: gifVM.frameDelay) {
                        Task { await gifVM.reassemble(frames: project.frames) }
                    }
            }

            Picker("Dither", selection: $gifVM.ditherMode) {
                ForEach(DitherMode.allCases) { mode in
                    Text(mode.displayName).tag(mode)
                }
            }
            .pickerStyle(.segmented)

            Picker("Resolution", selection: $gifVM.superpixelLevel) {
                ForEach(SuperpixelLevel.allCases) { level in
                    Text(level.displayName).tag(level)
                }
            }
            .pickerStyle(.segmented)
        }
        .padding(.horizontal)
    }

    private var actionsSection: some View {
        VStack(spacing: 12) {
            Button {
                Task { await gifVM.saveToPhotos() }
            } label: {
                Label("Save to Photos", systemImage: "square.and.arrow.down")
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 12)
            }
            .buttonStyle(.borderedProminent)
            .disabled(gifVM.gifData == nil || gifVM.isSaving)

            if gifVM.saveSuccess {
                Label("Saved!", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
                    .font(.subheadline)
            }

            Button {
                showShareSheet = true
            } label: {
                Label("Share", systemImage: "square.and.arrow.up")
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 12)
            }
            .buttonStyle(.bordered)
            .disabled(gifVM.gifData == nil)
        }
        .padding(.horizontal)
        .sheet(isPresented: $showShareSheet) {
            if let data = gifVM.gifData {
                ShareSheet(items: [data])
            }
        }
    }
}

// MARK: - Animated GIF View

struct AnimatedGIFView: UIViewRepresentable {
    let data: Data

    func makeUIView(context: Context) -> UIImageView {
        let imageView = UIImageView()
        imageView.contentMode = .scaleAspectFit
        imageView.clipsToBounds = true
        imageView.backgroundColor = .black
        return imageView
    }

    func updateUIView(_ uiView: UIImageView, context: Context) {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return }
        let frameCount = CGImageSourceGetCount(source)

        var images: [UIImage] = []
        var totalDuration: Double = 0

        for i in 0..<frameCount {
            guard let cgImage = CGImageSourceCreateImageAtIndex(source, i, nil) else { continue }
            images.append(UIImage(cgImage: cgImage))

            if let properties = CGImageSourceCopyPropertiesAtIndex(source, i, nil) as? [String: Any],
               let gifDict = properties[kCGImagePropertyGIFDictionary as String] as? [String: Any],
               let delay = gifDict[kCGImagePropertyGIFDelayTime as String] as? Double {
                totalDuration += delay
            } else {
                totalDuration += 0.1
            }
        }

        uiView.animationImages = images
        uiView.animationDuration = totalDuration
        uiView.animationRepeatCount = 0
        uiView.startAnimating()
    }
}

// MARK: - Share Sheet

struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
