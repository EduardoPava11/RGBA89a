import SwiftUI

/// Renders a per-pixel CIEDE2000 heatmap as a SwiftUI Image.
///
/// Maps ΔE₀₀ values to a blue→green→yellow→red color ramp:
/// - 0.0 (identical): deep blue
/// - 1.0 (barely noticeable): cyan
/// - 3.0 (noticeable): green
/// - 5.0 (obvious): yellow
/// - 10.0+ (very different): red
struct DeltaEHeatmapView: View {
    let deltaEMap: [Float]
    let width: Int
    let height: Int

    var body: some View {
        if let image = renderHeatmap() {
            Image(decorative: image, scale: 1.0)
                .resizable()
                .aspectRatio(CGFloat(width) / CGFloat(height), contentMode: .fit)
        } else {
            RoundedRectangle(cornerRadius: 8)
                .fill(.gray.opacity(0.2))
                .overlay {
                    Text("Heatmap unavailable")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
        }
    }

    private func renderHeatmap() -> CGImage? {
        guard deltaEMap.count == width * height else { return nil }

        var rgba = [UInt8](repeating: 0, count: width * height * 4)

        for i in 0..<(width * height) {
            let dE = deltaEMap[i]
            let (r, g, b) = deltaEToColor(dE)
            rgba[i * 4 + 0] = r
            rgba[i * 4 + 1] = g
            rgba[i * 4 + 2] = b
            rgba[i * 4 + 3] = 255
        }

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let context = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }

        return context.makeImage()
    }

    /// Maps a ΔE₀₀ value to an RGB color using a perceptual heat ramp.
    private func deltaEToColor(_ dE: Float) -> (UInt8, UInt8, UInt8) {
        let t = min(dE / 10.0, 1.0)

        let r: Float
        let g: Float
        let b: Float

        if t < 0.25 {
            // Blue → Cyan
            let s = t / 0.25
            r = 0.0
            g = s
            b = 1.0
        } else if t < 0.5 {
            // Cyan → Green
            let s = (t - 0.25) / 0.25
            r = 0.0
            g = 1.0
            b = 1.0 - s
        } else if t < 0.75 {
            // Green → Yellow
            let s = (t - 0.5) / 0.25
            r = s
            g = 1.0
            b = 0.0
        } else {
            // Yellow → Red
            let s = (t - 0.75) / 0.25
            r = 1.0
            g = 1.0 - s
            b = 0.0
        }

        return (UInt8(r * 255), UInt8(g * 255), UInt8(b * 255))
    }
}
