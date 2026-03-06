#ifndef ShaderTypes_h
#define ShaderTypes_h

#include <simd/simd.h>

// MARK: - Viewfinder Uniforms

struct ViewfinderUniforms {
    float exposureAdjustment;
    float whiteBalanceR;
    float whiteBalanceG;
    float whiteBalanceB;
    simd_float2 cropOrigin;
    simd_float2 cropSize;
    float toneCurveStrength;
    float gamma;
};

// MARK: - Histogram

struct HistogramResult {
    unsigned int binsR[256];
    unsigned int binsG[256];
    unsigned int binsB[256];
    unsigned int pixelCount;
};

// MARK: - NeuQuant

struct NeuQuantParams {
    unsigned int networkSize;
    unsigned int samplingFactor;
    unsigned int pixelCount;
    unsigned int width;
    unsigned int height;
    unsigned int cycles;
};

// MARK: - Color Complexity

struct TileComplexity {
    float variance;
    float weight;
};

// MARK: - Bin Statistics (64x64 grid)

struct BinStats {
    simd_float4 mean;
    simd_float4 variance;
    simd_float4 minVal;
    simd_float4 maxVal;
};

struct BinStatsParams {
    unsigned int imageWidth;
    unsigned int imageHeight;
    unsigned int gridSize;
    unsigned int _padding;
};

// MARK: - Quality Metrics

struct QualityParams {
    unsigned int imageWidth;
    unsigned int imageHeight;
    unsigned int windowSize;
    unsigned int pixelCount;
};

struct QualityReduceResult {
    float sum;
    float maximum;
    unsigned int count;
    unsigned int histogram[1000];
};

#endif /* ShaderTypes_h */
