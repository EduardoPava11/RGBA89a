#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

/// Maps each pixel to its nearest palette entry by Euclidean distance in RGB space.
/// Runs one thread per pixel — trivially parallel.
///
/// Output: an indexed pixel buffer where each byte is a palette index (0–255).
kernel void paletteMap(
    texture2d<float, access::read> input [[texture(0)]],
    device uchar *indexedOutput [[buffer(0)]],
    device float *palette [[buffer(1)]],           // 256 * 3 floats (NeuQuant output)
    constant uint &imageWidth [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint width = imageWidth;
    uint height = input.get_height();

    if (gid.x >= width || gid.y >= height) return;

    float4 pixel = input.read(gid);
    float r = pixel.r;
    float g = pixel.g;
    float b = pixel.b;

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
