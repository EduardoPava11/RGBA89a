import SwiftUI
import MetalKit

/// UIViewRepresentable wrapper for MTKView that displays the Metal-processed viewfinder.
///
/// The MTKView is driven by MetalRenderer (MTKViewDelegate) at 30fps.
/// Content is displayed in aspect-fill mode to fill the screen in 9:16 portrait.
struct MetalViewfinder: UIViewRepresentable {
    let renderer: MetalRenderer

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        view.device = renderer.device
        view.delegate = renderer
        view.framebufferOnly = false
        view.colorPixelFormat = .bgra8Unorm
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.preferredFramesPerSecond = 30
        view.contentMode = .scaleAspectFill
        view.clipsToBounds = true
        view.backgroundColor = .black
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        // Renderer is connected via delegate — no dynamic updates needed
    }
}
