#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

/// Haar wavelet horizontal pass (row transform).
///
/// Transforms rows of the input grid at the given decomposition level.
/// Reads pairs of adjacent elements, writes approximation (left half)
/// and detail coefficients (right half).
kernel void haarRowPass(
    device float4 *grid [[buffer(0)]],
    device float4 *temp [[buffer(1)]],
    constant uint &gridSize [[buffer(2)]],
    constant uint &currentSize [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;
    uint halfSize = currentSize / 2;

    if (row >= currentSize || col >= halfSize) return;

    uint idx0 = row * gridSize + col * 2;
    uint idx1 = row * gridSize + col * 2 + 1;

    float4 a = grid[idx0];
    float4 b = grid[idx1];

    // Approximation coefficient (low-pass average)
    float4 ll = (a + b) * 0.5f;
    // Detail coefficient (high-pass difference)
    float4 hh = (a - b) * 0.5f;

    // Store: first half = approximation, second half = detail
    temp[row * gridSize + col] = ll;
    temp[row * gridSize + halfSize + col] = hh;
}

/// Haar wavelet vertical pass (column transform).
///
/// Transforms columns of the temp grid at the given decomposition level.
/// Reads pairs of adjacent rows, writes approximation (top half)
/// and detail coefficients (bottom half).
kernel void haarColumnPass(
    device float4 *temp [[buffer(0)]],
    device float4 *grid [[buffer(1)]],
    constant uint &gridSize [[buffer(2)]],
    constant uint &currentSize [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;
    uint halfSize = currentSize / 2;

    if (row >= halfSize || col >= currentSize) return;

    uint idx0 = (row * 2) * gridSize + col;
    uint idx1 = (row * 2 + 1) * gridSize + col;

    float4 a = temp[idx0];
    float4 b = temp[idx1];

    // Approximation coefficient (low-pass average)
    float4 ll = (a + b) * 0.5f;
    // Detail coefficient (high-pass difference)
    float4 hh = (a - b) * 0.5f;

    grid[row * gridSize + col] = ll;
    grid[(halfSize + row) * gridSize + col] = hh;
}
