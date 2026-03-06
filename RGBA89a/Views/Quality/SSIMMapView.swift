import SwiftUI

/// Renders a per-pixel SSIM map as a SwiftUI Image.
///
/// Maps SSIM values (0.0 = completely different, 1.0 = identical) to a
/// red→yellow→green color ramp. Most pixels should be green (SSIM > 0.9).
struct SSIMMapView: View {
    let ssimMap: [Float]
    let width: Int
    let height: Int

    var body: some View {
        if let image = renderSSIMMap() {
            Image(decorative: image, scale: 1.0)
                .resizable()
                .aspectRatio(CGFloat(width) / CGFloat(height), contentMode: .fit)
        } else {
            RoundedRectangle(cornerRadius: 8)
                .fill(.gray.opacity(0.2))
                .overlay {
                    Text("SSIM map unavailable")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
        }
    }

    private func renderSSIMMap() -> CGImage? {
        guard ssimMap.count == width * height else { return nil }

        var rgba = [UInt8](repeating: 0, count: width * height * 4)

        for i in 0..<(width * height) {
            let ssim = max(0.0, min(1.0, ssimMap[i]))
            let (r, g, b) = ssimToColor(ssim)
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

    private func ssimToColor(_ ssim: Float) -> (UInt8, UInt8, UInt8) {
        // 0.0 = red, 0.5 = yellow, 1.0 = green
        let r: Float
        let g: Float

        if ssim < 0.5 {
            r = 1.0
            g = ssim * 2.0
        } else {
            r = (1.0 - ssim) * 2.0
            g = 1.0
        }

        return (UInt8(r * 255), UInt8(g * 255), 0)
    }
}
