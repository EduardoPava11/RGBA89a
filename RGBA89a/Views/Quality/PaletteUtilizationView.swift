import SwiftUI

/// Visual bar showing how many of the 256 palette entries are actually used.
///
/// A well-optimized NeuQuant palette should use 90%+ of its entries.
/// Low utilization suggests the image has less color complexity than 256 colors.
struct PaletteUtilizationView: View {
    let entriesUsed: Int
    let totalEntries: Int

    private var fraction: Double {
        guard totalEntries > 0 else { return 0 }
        return Double(entriesUsed) / Double(totalEntries)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Palette Utilization")
                    .font(.caption.weight(.medium))
                Spacer()
                Text("\(entriesUsed)/\(totalEntries)")
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
            }

            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 4)
                        .fill(.gray.opacity(0.2))
                        .frame(height: 12)

                    RoundedRectangle(cornerRadius: 4)
                        .fill(barColor)
                        .frame(width: geo.size.width * fraction, height: 12)
                }
            }
            .frame(height: 12)
        }
    }

    private var barColor: Color {
        if fraction > 0.9 { return .green }
        if fraction > 0.7 { return .blue }
        if fraction > 0.5 { return .orange }
        return .red
    }
}
