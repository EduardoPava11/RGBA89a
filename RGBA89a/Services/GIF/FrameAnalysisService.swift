import simd
import os

/// Ring buffer of recent frame analytics for inter-frame analysis.
///
/// Provides:
/// - Noise estimation via Donoho-Johnstone (HH subband MAD / 0.6745)
/// - Frame similarity metric (L2 distance between mean grids)
/// - Temporal averaging for SNR improvement
/// - Duplicate frame detection
final class FrameAnalysisService: @unchecked Sendable {

    /// Maximum number of frames retained in the ring buffer.
    private let capacity: Int

    /// Ring buffer of frame analytics.
    private var buffer: [FrameAnalytics] = []

    /// Index for ring buffer insertion.
    private var writeIndex: Int = 0

    init(capacity: Int = 15) {
        self.capacity = capacity
    }

    // MARK: - Ring Buffer

    /// Adds a new frame's analytics to the ring buffer.
    /// Returns analysis results comparing this frame to previous frames.
    func addFrame(_ analytics: FrameAnalytics) -> InterFrameResult {
        let previousFrame = buffer.last

        if buffer.count < capacity {
            buffer.append(analytics)
        } else {
            buffer[writeIndex % capacity] = analytics
        }
        writeIndex += 1

        // Compute inter-frame metrics
        var result = InterFrameResult()

        // Noise estimation from HH subband
        result.noiseEstimate = estimateNoise(from: analytics)

        // Frame similarity with previous frame
        if let prev = previousFrame {
            result.similarityToPrevious = computeSimilarity(analytics, prev)
            result.isDuplicate = result.similarityToPrevious < 0.001
        }

        // Temporal mean luminance
        result.temporalMeanLuminance = buffer.map(\.meanLuminance).reduce(0, +) / Float(buffer.count)

        Logger.analytics.info("Inter-frame: noise=\(result.noiseEstimate), similarity=\(result.similarityToPrevious), duplicate=\(result.isDuplicate)")

        return result
    }

    // MARK: - Noise Estimation

    /// Donoho-Johnstone noise estimator: sigma = MAD(HH) / 0.6745
    ///
    /// The HH (diagonal detail) subband at the finest Haar level captures
    /// mostly noise. The Median Absolute Deviation is robust to outliers
    /// from actual image content.
    private func estimateNoise(from analytics: FrameAnalytics) -> Float {
        guard let haar = analytics.haarCoefficients else { return 0.0 }

        // HH subband at level 1 occupies the bottom-right quadrant:
        // rows 32..63, cols 32..63 of the 64x64 grid
        var hhMagnitudes: [Float] = []

        for i in 0..<haar.indices.count {
            let idx = Int(haar.indices[i])
            let row = idx / 64
            let col = idx % 64
            if row >= 32 && col >= 32 {
                let v = haar.values[i]
                let mag = sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
                hhMagnitudes.append(mag)
            }
        }

        guard !hhMagnitudes.isEmpty else { return 0.0 }

        // MAD (Median Absolute Deviation)
        hhMagnitudes.sort()
        let median = hhMagnitudes[hhMagnitudes.count / 2]
        var absoluteDeviations = hhMagnitudes.map { abs($0 - median) }
        absoluteDeviations.sort()
        let mad = absoluteDeviations[absoluteDeviations.count / 2]

        return mad / 0.6745
    }

    // MARK: - Frame Similarity

    /// Computes L2 distance between two frames' mean grids.
    /// Low distance = similar frames (potential duplicates).
    private func computeSimilarity(_ a: FrameAnalytics, _ b: FrameAnalytics) -> Float {
        guard a.binMeans.count == b.binMeans.count else { return Float.infinity }

        var sumSqDiff: Float = 0.0
        for i in 0..<a.binMeans.count {
            let diff = a.binMeans[i] - b.binMeans[i]
            sumSqDiff += (diff.x * diff.x + diff.y * diff.y + diff.z * diff.z)
        }

        return sqrt(sumSqDiff / Float(a.binMeans.count))
    }

    /// Returns the current ring buffer contents for batch analysis.
    var allFrames: [FrameAnalytics] {
        return buffer
    }

    func reset() {
        buffer.removeAll()
        writeIndex = 0
    }
}
