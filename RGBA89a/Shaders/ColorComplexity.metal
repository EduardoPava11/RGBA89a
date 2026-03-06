#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

/// Tile size for color complexity analysis.
/// Each tile computes its color variance to determine how much
/// of the 256-color palette budget it deserves.
constant uint TILE_SIZE = 8;

/// Compute kernel: analyzes color variance per tile.
///
/// For each tile, compute the mean color and then the sum of squared
/// differences from the mean. High-variance tiles (color transitions,
/// detail areas) get higher weights for NeuQuant palette training.
/// Low-variance tiles (motion blur, flat areas) need fewer colors.
kernel void computeColorComplexity(
    texture2d<float, access::read> input [[texture(0)]],
    device TileComplexity *tileOutput [[buffer(0)]],
    constant uint &imageWidth [[buffer(1)]],
    constant uint &imageHeight [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint tilesPerRow = (imageWidth + TILE_SIZE - 1) / TILE_SIZE;
    uint tileX = gid.x;
    uint tileY = gid.y;

    if (tileX >= tilesPerRow || tileY >= (imageHeight + TILE_SIZE - 1) / TILE_SIZE) return;

    uint startX = tileX * TILE_SIZE;
    uint startY = tileY * TILE_SIZE;
    uint endX = min(startX + TILE_SIZE, imageWidth);
    uint endY = min(startY + TILE_SIZE, imageHeight);

    // Pass 1: compute mean color
    float3 sum = float3(0.0f);
    float count = 0.0f;

    for (uint y = startY; y < endY; y++) {
        for (uint x = startX; x < endX; x++) {
            float4 pixel = input.read(uint2(x, y));
            sum += pixel.rgb;
            count += 1.0f;
        }
    }

    float3 mean = sum / max(count, 1.0f);

    // Pass 2: compute variance (sum of squared differences)
    float variance = 0.0f;

    for (uint y = startY; y < endY; y++) {
        for (uint x = startX; x < endX; x++) {
            float4 pixel = input.read(uint2(x, y));
            float3 diff = pixel.rgb - mean;
            variance += dot(diff, diff);
        }
    }

    variance /= max(count, 1.0f);

    uint tileIndex = tileY * tilesPerRow + tileX;
    tileOutput[tileIndex].variance = variance;
    // Weight is sqrt(variance) clamped to [0.1, 10.0]
    // This ensures even low-complexity tiles get some representation
    tileOutput[tileIndex].weight = clamp(sqrt(variance) * 10.0f, 0.1f, 10.0f);
}
