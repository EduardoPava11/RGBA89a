import simd

/// Compact holistic representation of a full-resolution frame.
///
/// Replaces the need to retain 12-25 MB DNG RAW data for later analysis.
/// Total size: ~128 KB per frame (4096 bins × 4 stats × 16 bytes).
struct FrameAnalytics: Sendable {
    /// 64x64 grid of per-bin mean colors (4096 entries).
    let binMeans: [SIMD4<Float>]

    /// 64x64 grid of per-bin color variance (4096 entries).
    let binVariances: [SIMD4<Float>]

    /// 64x64 grid of per-bin min colors (4096 entries).
    let binMins: [SIMD4<Float>]

    /// 64x64 grid of per-bin max colors (4096 entries).
    let binMaxs: [SIMD4<Float>]

    /// Haar wavelet coefficients (sparse, after thresholding).
    var haarCoefficients: SparseWaveletData?

    /// Estimated noise variance (Donoho-Johnstone estimator from HH subband).
    var noiseEstimate: Float = 0.0

    /// Mean luminance of the full frame (Rec. 709 weighted).
    let meanLuminance: Float

    /// Index of this frame in the capture sequence.
    let frameIndex: Int

    static let gridSize = 64
}

/// Sparse wavelet coefficient storage.
///
/// Stores only the significant coefficients after hard thresholding,
/// achieving ~1000x compression vs. raw DNG data.
struct SparseWaveletData: Sendable {
    /// Indices of significant coefficients in the 64x64 wavelet grid.
    let indices: [UInt16]
    /// Coefficient values at those indices (RGBA).
    let values: [SIMD4<Float>]
    /// Number of decomposition levels performed.
    let levels: Int
    /// Grid dimensions (always 64 for our use case).
    let gridSize: Int
}

/// Results from inter-frame analysis.
struct InterFrameResult: Sendable {
    /// Estimated noise standard deviation from HH subband MAD.
    var noiseEstimate: Float = 0.0
    /// L2 distance between this frame and the previous frame's mean grids.
    var similarityToPrevious: Float = Float.infinity
    /// Whether this frame is a near-duplicate of the previous frame.
    var isDuplicate: Bool = false
    /// Running mean luminance across all frames in the ring buffer.
    var temporalMeanLuminance: Float = 0.0
}
