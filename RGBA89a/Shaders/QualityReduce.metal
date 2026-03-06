#include <metal_stdlib>
using namespace metal;

/// Parallel reduction: compute sum, max, and histogram for P95.
/// Dispatched with one thread per pixel; uses atomic operations.
kernel void reduceQualityStats(
    device const float *input [[buffer(0)]],
    device atomic_float *atomicSum [[buffer(1)]],
    device atomic_float *atomicMax [[buffer(2)]],
    device atomic_uint *histogram [[buffer(3)]],
    constant uint &pixelCount [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= pixelCount) return;

    float val = input[gid];

    // Atomic sum
    atomic_fetch_add_explicit(atomicSum, val, memory_order_relaxed);

    // Atomic max (compare-exchange loop)
    float currentMax = atomic_load_explicit(atomicMax, memory_order_relaxed);
    while (val > currentMax) {
        if (atomic_compare_exchange_weak_explicit(atomicMax, &currentMax, val,
                memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }

    // Histogram: bucket into 1000 bins from 0-100 (bin width 0.1)
    uint bin = min(uint(val * 10.0f), 999u);
    atomic_fetch_add_explicit(&histogram[bin], 1u, memory_order_relaxed);
}
