#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

/// 8×8 Bayer dithering matrix (normalized to 0..1 range).
/// Applied before palette mapping to add ordered noise that breaks up banding.
/// Trivially parallelizable — each pixel's threshold depends only on its position.
///
/// The retro aesthetic comes from the regular grid pattern of the Bayer matrix,
/// which creates a pleasing screen-door effect on gradients.
constant float bayerMatrix8x8[64] = {
     0.0f/64.0f, 48.0f/64.0f, 12.0f/64.0f, 60.0f/64.0f,  3.0f/64.0f, 51.0f/64.0f, 15.0f/64.0f, 63.0f/64.0f,
    32.0f/64.0f, 16.0f/64.0f, 44.0f/64.0f, 28.0f/64.0f, 35.0f/64.0f, 19.0f/64.0f, 47.0f/64.0f, 31.0f/64.0f,
     8.0f/64.0f, 56.0f/64.0f,  4.0f/64.0f, 52.0f/64.0f, 11.0f/64.0f, 59.0f/64.0f,  7.0f/64.0f, 55.0f/64.0f,
    40.0f/64.0f, 24.0f/64.0f, 36.0f/64.0f, 20.0f/64.0f, 43.0f/64.0f, 27.0f/64.0f, 39.0f/64.0f, 23.0f/64.0f,
     2.0f/64.0f, 50.0f/64.0f, 14.0f/64.0f, 62.0f/64.0f,  1.0f/64.0f, 49.0f/64.0f, 13.0f/64.0f, 61.0f/64.0f,
    34.0f/64.0f, 18.0f/64.0f, 46.0f/64.0f, 30.0f/64.0f, 33.0f/64.0f, 17.0f/64.0f, 45.0f/64.0f, 29.0f/64.0f,
    10.0f/64.0f, 58.0f/64.0f,  6.0f/64.0f, 54.0f/64.0f,  9.0f/64.0f, 57.0f/64.0f,  5.0f/64.0f, 53.0f/64.0f,
    42.0f/64.0f, 26.0f/64.0f, 38.0f/64.0f, 22.0f/64.0f, 41.0f/64.0f, 25.0f/64.0f, 37.0f/64.0f, 21.0f/64.0f
};

/// Applies ordered (Bayer) dithering and palette mapping in a single pass.
/// The dither noise is added to pixel color before finding nearest palette entry.
/// Dither strength is scaled to ~1/256 (one palette step) for subtle effect.
kernel void ditherOrderedAndMap(
    texture2d<float, access::read> input [[texture(0)]],
    device uchar *indexedOutput [[buffer(0)]],
    device float *palette [[buffer(1)]],
    constant uint &imageWidth [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint width = imageWidth;
    uint height = input.get_height();

    if (gid.x >= width || gid.y >= height) return;

    float4 pixel = input.read(gid);

    // Look up Bayer threshold for this pixel's position
    uint bx = gid.x % 8;
    uint by = gid.y % 8;
    float threshold = bayerMatrix8x8[by * 8 + bx];

    // Scale dither amount: spread is ~2 palette steps (2/256 ≈ 0.0078)
    float ditherAmount = (threshold - 0.5f) * 0.0156f;

    // Apply dither noise to each channel
    float r = clamp(pixel.r + ditherAmount, 0.0f, 1.0f);
    float g = clamp(pixel.g + ditherAmount, 0.0f, 1.0f);
    float b = clamp(pixel.b + ditherAmount, 0.0f, 1.0f);

    // Find nearest palette color
    float bestDist = 1e10f;
    uchar bestIdx = 0;

    for (int i = 0; i < 256; i++) {
        float dr = r - palette[i * 3 + 0];
        float dg = g - palette[i * 3 + 1];
        float db = b - palette[i * 3 + 2];
        float dist = dr * dr + dg * dg + db * db;
        if (dist < bestDist) {
            bestDist = dist;
            bestIdx = uchar(i);
        }
    }

    uint pixelIndex = gid.y * width + gid.x;
    indexedOutput[pixelIndex] = bestIdx;
}
