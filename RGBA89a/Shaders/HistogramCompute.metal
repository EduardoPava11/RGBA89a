#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

/// Compute kernel that builds an RGB histogram from the camera texture.
/// Each channel gets 256 bins. Atomic operations ensure thread safety.
///
/// The histogram is used to derive:
/// - Mean luminance → exposure EV offset (targeting 18% gray)
/// - Percentile 5/95 → highlight/shadow clipping detection
kernel void computeHistogram(
    texture2d<float, access::read> input [[texture(0)]],
    device atomic_uint *histogramR [[buffer(0)]],
    device atomic_uint *histogramG [[buffer(1)]],
    device atomic_uint *histogramB [[buffer(2)]],
    device atomic_uint *pixelCounter [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= input.get_width() || gid.y >= input.get_height()) return;

    float4 color = input.read(gid);

    uint binR = clamp(uint(color.r * 255.0f), 0u, 255u);
    uint binG = clamp(uint(color.g * 255.0f), 0u, 255u);
    uint binB = clamp(uint(color.b * 255.0f), 0u, 255u);

    atomic_fetch_add_explicit(&histogramR[binR], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&histogramG[binG], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&histogramB[binB], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(pixelCounter, 1u, memory_order_relaxed);
}

/// Clears the histogram buffers before a new frame's computation.
kernel void clearHistogram(
    device atomic_uint *histogramR [[buffer(0)]],
    device atomic_uint *histogramG [[buffer(1)]],
    device atomic_uint *histogramB [[buffer(2)]],
    device atomic_uint *pixelCounter [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < 256) {
        atomic_store_explicit(&histogramR[gid], 0u, memory_order_relaxed);
        atomic_store_explicit(&histogramG[gid], 0u, memory_order_relaxed);
        atomic_store_explicit(&histogramB[gid], 0u, memory_order_relaxed);
    }
    if (gid == 0) {
        atomic_store_explicit(pixelCounter, 0u, memory_order_relaxed);
    }
}
