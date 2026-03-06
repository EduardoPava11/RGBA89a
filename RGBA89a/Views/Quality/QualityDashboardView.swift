import SwiftUI

/// Quality metrics dashboard — the key RGBA89a differentiator.
///
/// Displays CIEDE2000, SSIM, and Oklab quality metrics after GIF quantization,
/// proving measurable understanding of perceptual color science. Shows:
/// - Grade badge (A/B/C/D based on ΔE₀₀ + SSIM thresholds)
/// - 3 metric cards (ΔE₀₀, SSIM, palette utilization)
/// - Expandable heatmaps and per-frame charts
struct QualityDashboardView: View {
    let report: QualityReport
    let frames: [CapturedFrame]

    @State private var showHeatmap = false
    @State private var selectedFrameIndex = 0

    var body: some View {
        VStack(spacing: 16) {
            // Grade badge header
            gradeHeader

            // Metric cards
            metricsGrid

            // Expandable details
            detailsSection
        }
        .padding()
        .background(
            RoundedRectangle(cornerRadius: 16)
                .fill(.ultraThinMaterial)
        )
    }

    // MARK: - Grade Header

    private var gradeHeader: some View {
        HStack {
            VStack(alignment: .leading, spacing: 4) {
                Text("Quality Report")
                    .font(.headline)
                Text("\(report.perFrameMetrics.count) frames analyzed")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Spacer()

            // Grade badge
            Text(report.grade)
                .font(.system(size: 28, weight: .bold, design: .rounded))
                .foregroundStyle(gradeColor(report.grade))
                .frame(width: 56, height: 56)
                .background(
                    Circle()
                        .fill(gradeColor(report.grade).opacity(0.15))
                )
        }
    }

    // MARK: - Metrics Grid

    private var metricsGrid: some View {
        HStack(spacing: 12) {
            metricCard(
                title: "CIEDE2000",
                value: String(format: "%.2f", report.meanDeltaE),
                subtitle: "Mean",
                target: "< 3.0",
                isGood: report.meanDeltaE < 3.0
            )

            metricCard(
                title: "SSIM",
                value: String(format: "%.3f", report.meanSSIM),
                subtitle: "Mean",
                target: "> 0.85",
                isGood: report.meanSSIM > 0.85
            )

            metricCard(
                title: "Palette",
                value: String(format: "%.0f%%", report.meanPaletteUtilization * 100),
                subtitle: "Used",
                target: "> 80%",
                isGood: report.meanPaletteUtilization > 0.8
            )
        }
    }

    private func metricCard(title: String, value: String, subtitle: String, target: String, isGood: Bool) -> some View {
        VStack(spacing: 6) {
            Text(title)
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)

            Text(value)
                .font(.system(size: 20, weight: .bold, design: .monospaced))
                .foregroundColor(isGood ? .primary : .orange)

            Text(subtitle)
                .font(.caption2)
                .foregroundStyle(.secondary)

            Text(target)
                .font(.caption2)
                .foregroundColor(isGood ? .green : .orange)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 12)
        .background(
            RoundedRectangle(cornerRadius: 12)
                .fill(.background.opacity(0.6))
        )
    }

    // MARK: - Details Section

    private var detailsSection: some View {
        DisclosureGroup("Per-Frame Details") {
            VStack(spacing: 12) {
                // Oklab metric
                HStack {
                    Text("Oklab Mean")
                        .font(.subheadline)
                    Spacer()
                    Text(String(format: "%.3f", report.meanOklabDeltaE))
                        .font(.subheadline.monospaced())
                }

                // Per-frame chart
                if report.perFrameMetrics.count > 1 {
                    PerFrameChartView(metrics: report.perFrameMetrics)
                        .frame(height: 120)
                }

                // Heatmap toggle
                if let firstMetrics = report.perFrameMetrics.first,
                   let heatmap = firstMetrics.deltaE_map {
                    DeltaEHeatmapView(
                        deltaEMap: heatmap,
                        width: frames.first?.width ?? 288,
                        height: frames.first?.height ?? 512
                    )
                    .frame(height: 200)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                }

                // Palette utilization bar
                if let firstMetrics = report.perFrameMetrics.first {
                    PaletteUtilizationView(
                        entriesUsed: firstMetrics.paletteEntriesUsed,
                        totalEntries: 256
                    )
                }
            }
            .padding(.top, 8)
        }
        .font(.subheadline)
    }

    // MARK: - Helpers

    private func gradeColor(_ grade: String) -> Color {
        switch grade {
        case "A": return .green
        case "B": return .blue
        case "C": return .orange
        default:  return .red
        }
    }
}
