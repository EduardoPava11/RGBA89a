import SwiftUI
import UIKit

/// Horizontal row of Liquid Glass capsule buttons for lens selection.
///
/// Displays available lens options (0.5x, 1x, 4x, 8x) and highlights the currently selected lens.
/// Touch targets are 44pt minimum per Apple HIG.
struct LensPicker: View {
    let lenses: [LensOption]
    let selectedLens: LensOption
    let onSelect: (LensOption) -> Void

    var body: some View {
        HStack(spacing: 8) {
            ForEach(lenses) { lens in
                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    onSelect(lens)
                } label: {
                    Text(lens.displayName)
                        .font(.system(size: 14, weight: lens == selectedLens ? .bold : .medium))
                        .foregroundStyle(lens == selectedLens ? .yellow : .white)
                        .frame(minWidth: 44, minHeight: 44)
                        .padding(.horizontal, 8)
                }
                .glassEffect(.regular, in: .capsule)
            }
        }
    }
}
