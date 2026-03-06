import SwiftUI

/// Simple line chart showing CIEDE2000 and SSIM across captured frames.
///
/// Uses basic SwiftUI Path drawing — no Charts framework dependency.
/// CIEDE2000 is shown in orange (lower is better), SSIM in blue (higher is better).
struct PerFrameChartView: View {
    let metrics: [QualityMetrics]

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Per-Frame Quality")
                .font(.caption.weight(.medium))

            GeometryReader { geo in
                let w = geo.size.width
                let h = geo.size.height

                ZStack {
                    // Grid lines
                    ForEach(0..<4, id: \.self) { i in
                        let y = h * CGFloat(i) / 3.0
                        Path { path in
                            path.move(to: CGPoint(x: 0, y: y))
                            path.addLine(to: CGPoint(x: w, y: y))
                        }
                        .stroke(.gray.opacity(0.2), lineWidth: 0.5)
                    }

                    // CIEDE2000 line (orange, normalized to 0-10 range)
                    if metrics.count > 1 {
                        Path { path in
                            for (i, m) in metrics.enumerated() {
                                let x = w * CGFloat(i) / CGFloat(metrics.count - 1)
                                let y = h * (1.0 - CGFloat(min(m.deltaE_mean / 10.0, 1.0)))
                                if i == 0 {
                                    path.move(to: CGPoint(x: x, y: y))
                                } else {
                                    path.addLine(to: CGPoint(x: x, y: y))
                                }
                            }
                        }
                        .stroke(.orange, lineWidth: 2)

                        // SSIM line (blue, 0-1 range)
                        Path { path in
                            for (i, m) in metrics.enumerated() {
                                let x = w * CGFloat(i) / CGFloat(metrics.count - 1)
                                let y = h * (1.0 - CGFloat(m.ssim_mean))
                                if i == 0 {
                                    path.move(to: CGPoint(x: x, y: y))
                                } else {
                                    path.addLine(to: CGPoint(x: x, y: y))
                                }
                            }
                        }
                        .stroke(.blue, lineWidth: 2)
                    }
                }
            }

            // Legend
            HStack(spacing: 16) {
                HStack(spacing: 4) {
                    Circle().fill(.orange).frame(width: 6, height: 6)
                    Text("CIEDE2000").font(.caption2)
                }
                HStack(spacing: 4) {
                    Circle().fill(.blue).frame(width: 6, height: 6)
                    Text("SSIM").font(.caption2)
                }
            }
            .foregroundStyle(.secondary)
        }
    }
}
