import SwiftUI
import UIKit

/// Camera capture screen with quality measurement integration.
///
/// After capture, the preview sheet includes a Quality Dashboard showing
/// CIEDE2000, SSIM, and Oklab metrics for the quantized GIF frames.
struct CameraView: View {
    let initialLens: LensOption
    @Binding var path: NavigationPath
    @State private var viewModel: CameraViewModel
    @State private var showingResetConfirmation = false
    @Environment(GIFSettings.self) private var settings

    init(initialLens: LensOption, path: Binding<NavigationPath>) {
        self.initialLens = initialLens
        self._path = path
        self._viewModel = State(initialValue: CameraViewModel(initialLens: initialLens))
    }

    var body: some View {
        @Bindable var viewModel = viewModel

        ZStack {
            if viewModel.phase == .capturing || viewModel.phase == .previewing {
                viewfinderContent
            } else {
                Color.black.ignoresSafeArea()
            }
        }
        .navigationBarBackButtonHidden(viewModel.phase == .capturing)
        .task {
            viewModel.settings = settings
            await viewModel.initializeCamera()
        }
        .onDisappear {
            viewModel.stopSession()
        }
        .sheet(isPresented: $viewModel.showingReadyTransition) {
            CameraReadyView(
                selectedLens: viewModel.selectedLens,
                phase: viewModel.phase,
                initializationError: viewModel.initializationError,
                onReady: {
                    viewModel.confirmReady()
                },
                onRetry: {
                    Task { await viewModel.initializeCamera() }
                },
                onBack: {
                    viewModel.showingReadyTransition = false
                    path.removeLast()
                }
            )
            .interactiveDismissDisabled()
        }
        .sheet(isPresented: $viewModel.showingPreview) {
            if let project = viewModel.currentProject {
                GIFPreviewView(
                    project: project,
                    onDismiss: { viewModel.resetCapture() }
                )
            }
        }
        .alert("Discard Frames?", isPresented: $showingResetConfirmation) {
            Button("Discard", role: .destructive) { viewModel.resetCapture() }
            Button("Cancel", role: .cancel) { }
        } message: {
            Text("This will discard all \(viewModel.frameCount) captured frames.")
        }
        .alert("Error", isPresented: Binding(
            get: { viewModel.errorMessage != nil },
            set: { if !$0 { viewModel.errorMessage = nil } }
        )) {
            Button("OK") { viewModel.errorMessage = nil }
        } message: {
            Text(viewModel.errorMessage ?? "")
        }
    }

    // MARK: - Viewfinder Content

    @ViewBuilder
    private var viewfinderContent: some View {
        ZStack {
            if let renderer = viewModel.metalRenderer {
                MetalViewfinder(renderer: renderer)
                    .ignoresSafeArea()
            }

            VStack {
                Spacer()

                frameCounter
                    .padding(.bottom, 8)

                LensPicker(
                    lenses: viewModel.availableLenses,
                    selectedLens: viewModel.selectedLens,
                    onSelect: { viewModel.selectLens($0) }
                )
                .padding(.bottom, 16)

                HStack(spacing: 40) {
                    if viewModel.frameCount > 0 {
                        Button {
                            UIImpactFeedbackGenerator(style: .light).impactOccurred()
                            showingResetConfirmation = true
                        } label: {
                            Image(systemName: "xmark")
                                .font(.title2)
                                .foregroundStyle(.white)
                                .frame(width: 50, height: 50)
                        }
                        .glassEffect(.regular, in: .circle)
                    } else {
                        Spacer().frame(width: 50)
                    }

                    ShutterButton(
                        isProcessing: viewModel.isProcessingFrame,
                        action: {
                            UIImpactFeedbackGenerator(style: .medium).impactOccurred()
                            Task { await viewModel.captureFrame() }
                        }
                    )
                    .disabled(!viewModel.canCapture)

                    if viewModel.frameCount > 0 {
                        Button {
                            UINotificationFeedbackGenerator().notificationOccurred(.success)
                            viewModel.finishCapture()
                        } label: {
                            Image(systemName: "checkmark")
                                .font(.title2)
                                .foregroundStyle(.white)
                                .frame(width: 50, height: 50)
                        }
                        .glassEffect(.regular, in: .circle)
                    } else {
                        Spacer().frame(width: 50)
                    }
                }
                .padding(.bottom, 30)
            }
        }
    }

    private var frameCounter: some View {
        Text("\(viewModel.frameCount)/\(viewModel.maxFrames)")
            .font(.headline.monospacedDigit())
            .foregroundStyle(.white)
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
            .glassEffect(.regular, in: .capsule)
    }
}
