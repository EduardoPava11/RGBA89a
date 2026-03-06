import Foundation

/// Perceptual quality metrics comparing original vs quantized output.
struct QualityMetrics: Sendable {
    // CIEDE2000 (Lab-based perceptual color difference)
    let deltaE_mean: Float
    let deltaE_p95: Float
    let deltaE_max: Float
    let deltaE_map: [Float]?

    // SSIM (structural similarity)
    let ssim_mean: Float
    let ssim_map: [Float]?

    // Oklab metrics
    let oklab_deltaE_mean: Float
    let oklab_deltaE_p95: Float

    // Palette utilization
    let paletteEntriesUsed: Int
    let paletteUtilization: Float

    // Timing
    let quantizationTimeMs: Float
    let qualityComputeTimeMs: Float

    var grade: String {
        if deltaE_mean < 2.0 && ssim_mean > 0.90 { return "A" }
        if deltaE_mean < 3.0 && ssim_mean > 0.85 { return "B" }
        if deltaE_mean < 5.0 && ssim_mean > 0.75 { return "C" }
        return "D"
    }
}

/// Aggregated quality across all frames in a GIF.
struct QualityReport: Sendable {
    let perFrameMetrics: [QualityMetrics]

    var meanDeltaE: Float {
        guard !perFrameMetrics.isEmpty else { return 0 }
        return perFrameMetrics.map(\.deltaE_mean).reduce(0, +) / Float(perFrameMetrics.count)
    }

    var meanSSIM: Float {
        guard !perFrameMetrics.isEmpty else { return 0 }
        return perFrameMetrics.map(\.ssim_mean).reduce(0, +) / Float(perFrameMetrics.count)
    }

    var meanPaletteUtilization: Float {
        guard !perFrameMetrics.isEmpty else { return 0 }
        return perFrameMetrics.map(\.paletteUtilization).reduce(0, +) / Float(perFrameMetrics.count)
    }

    var meanOklabDeltaE: Float {
        guard !perFrameMetrics.isEmpty else { return 0 }
        return perFrameMetrics.map(\.oklab_deltaE_mean).reduce(0, +) / Float(perFrameMetrics.count)
    }

    var grade: String {
        if meanDeltaE < 2.0 && meanSSIM > 0.90 { return "A" }
        if meanDeltaE < 3.0 && meanSSIM > 0.85 { return "B" }
        if meanDeltaE < 5.0 && meanSSIM > 0.75 { return "C" }
        return "D"
    }
}
