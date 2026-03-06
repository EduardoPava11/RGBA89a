#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

static float srgbToLinear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : pow((c + 0.055f) / 1.055f, 2.4f);
}

/// sRGB → Oklab (Bjorn Ottosson, 2020)
static float3 srgbToOklab(float3 c) {
    float r = srgbToLinear(c.r);
    float g = srgbToLinear(c.g);
    float b = srgbToLinear(c.b);

    // Linear sRGB → LMS (cone response)
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;

    // Cube root
    float l_ = pow(max(l, 0.0f), 1.0f / 3.0f);
    float m_ = pow(max(m, 0.0f), 1.0f / 3.0f);
    float s_ = pow(max(s, 0.0f), 1.0f / 3.0f);

    // LMS^(1/3) → Oklab
    return float3(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_
    );
}

/// Per-pixel Oklab Euclidean distance between original and quantized.
kernel void computeOklabDeltaE(
    texture2d<float, access::read> original [[texture(0)]],
    device const float *palette [[buffer(0)]],
    device const uchar *indexed [[buffer(1)]],
    device float *oklabOutput [[buffer(2)]],
    constant QualityParams &params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.imageWidth || gid.y >= params.imageHeight) return;

    uint pixelIdx = gid.y * params.imageWidth + gid.x;

    float4 orig = original.read(gid);
    float3 origOklab = srgbToOklab(orig.rgb);

    uint palIdx = indexed[pixelIdx];
    float3 quantSRGB = float3(
        palette[palIdx * 3 + 0],
        palette[palIdx * 3 + 1],
        palette[palIdx * 3 + 2]
    );
    float3 quantOklab = srgbToOklab(quantSRGB);

    float3 d = origOklab - quantOklab;
    oklabOutput[pixelIdx] = sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
}
