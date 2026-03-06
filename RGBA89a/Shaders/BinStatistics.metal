#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

/// Computes per-bin statistics (mean, min, max) for a 64x64 grid.
///
/// Each threadgroup handles one bin (one tile of the source image).
/// Uses simd_sum/simd_min/simd_max for efficient parallel reduction.
///
/// Output: 64x64 = 4096 BinStats structs.
kernel void computeBinStatistics(
    texture2d<float, access::read> input [[texture(0)]],
    device BinStats *binOutput [[buffer(0)]],
    constant BinStatsParams &params [[buffer(1)]],
    uint2 groupId [[threadgroup_position_in_grid]],
    uint threadIdx [[thread_index_in_threadgroup]],
    uint simdIdx [[thread_index_in_simdgroup]],
    uint simdGroupIdx [[simdgroup_index_in_threadgroup]]
) {
    uint gridSize = params.gridSize;
    uint binX = groupId.x;
    uint binY = groupId.y;

    if (binX >= gridSize || binY >= gridSize) return;

    // Compute tile bounds for this bin
    uint tileW = (params.imageWidth + gridSize - 1) / gridSize;
    uint tileH = (params.imageHeight + gridSize - 1) / gridSize;
    uint startX = binX * tileW;
    uint startY = binY * tileH;
    uint endX = min(startX + tileW, params.imageWidth);
    uint endY = min(startY + tileH, params.imageHeight);

    uint totalPixels = (endX - startX) * (endY - startY);

    // Each of 256 threads processes a subset of pixels
    float4 localSum = float4(0.0f);
    float4 localMin = float4(1e10f);
    float4 localMax = float4(-1e10f);
    float localCount = 0.0f;

    uint pixelsPerThread = (totalPixels + 255) / 256;
    uint myStart = threadIdx * pixelsPerThread;
    uint myEnd = min(myStart + pixelsPerThread, totalPixels);

    uint tileWidth = endX - startX;

    for (uint i = myStart; i < myEnd; i++) {
        uint localX = i % tileWidth;
        uint localY = i / tileWidth;
        uint px = startX + localX;
        uint py = startY + localY;

        if (px < endX && py < endY) {
            float4 pixel = input.read(uint2(px, py));
            localSum += pixel;
            localMin = min(localMin, pixel);
            localMax = max(localMax, pixel);
            localCount += 1.0f;
        }
    }

    // SIMD reduction within each simdgroup
    float4 simdSum = simd_sum(localSum);
    float4 simdMin2 = simd_min(localMin);
    float4 simdMax2 = simd_max(localMax);
    float simdCount = simd_sum(localCount);

    // Use threadgroup memory to reduce across simdgroups
    threadgroup float4 tgSum[8];
    threadgroup float4 tgMin[8];
    threadgroup float4 tgMax[8];
    threadgroup float tgCount[8];

    if (simdIdx == 0) {
        tgSum[simdGroupIdx] = simdSum;
        tgMin[simdGroupIdx] = simdMin2;
        tgMax[simdGroupIdx] = simdMax2;
        tgCount[simdGroupIdx] = simdCount;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 finalizes the reduction
    if (threadIdx == 0) {
        float4 totalSum = float4(0.0f);
        float4 totalMin = float4(1e10f);
        float4 totalMax = float4(-1e10f);
        float totalCount = 0.0f;
        uint numSimdgroups = (256 + 31) / 32;

        for (uint s = 0; s < numSimdgroups; s++) {
            totalSum += tgSum[s];
            totalMin = min(totalMin, tgMin[s]);
            totalMax = max(totalMax, tgMax[s]);
            totalCount += tgCount[s];
        }

        float4 mean = totalSum / max(totalCount, 1.0f);

        uint binIndex = binY * gridSize + binX;
        binOutput[binIndex].mean = mean;
        binOutput[binIndex].minVal = totalMin;
        binOutput[binIndex].maxVal = totalMax;
        binOutput[binIndex].variance = float4(0.0f); // Computed in second pass
    }
}

/// Second pass: computes variance using the previously computed means.
kernel void computeBinVariance(
    texture2d<float, access::read> input [[texture(0)]],
    device BinStats *binOutput [[buffer(0)]],
    constant BinStatsParams &params [[buffer(1)]],
    uint2 groupId [[threadgroup_position_in_grid]],
    uint threadIdx [[thread_index_in_threadgroup]],
    uint simdIdx [[thread_index_in_simdgroup]],
    uint simdGroupIdx [[simdgroup_index_in_threadgroup]]
) {
    uint gridSize = params.gridSize;
    uint binX = groupId.x;
    uint binY = groupId.y;

    if (binX >= gridSize || binY >= gridSize) return;

    uint binIndex = binY * gridSize + binX;
    float4 mean = binOutput[binIndex].mean;

    uint tileW = (params.imageWidth + gridSize - 1) / gridSize;
    uint tileH = (params.imageHeight + gridSize - 1) / gridSize;
    uint startX = binX * tileW;
    uint startY = binY * tileH;
    uint endX = min(startX + tileW, params.imageWidth);
    uint endY = min(startY + tileH, params.imageHeight);

    uint totalPixels = (endX - startX) * (endY - startY);
    uint tileWidth = endX - startX;
    uint pixelsPerThread = (totalPixels + 255) / 256;
    uint myStart = threadIdx * pixelsPerThread;
    uint myEnd = min(myStart + pixelsPerThread, totalPixels);

    float4 localVariance = float4(0.0f);
    float localCount = 0.0f;

    for (uint i = myStart; i < myEnd; i++) {
        uint localX = i % tileWidth;
        uint localY = i / tileWidth;
        uint px = startX + localX;
        uint py = startY + localY;

        if (px < endX && py < endY) {
            float4 pixel = input.read(uint2(px, py));
            float4 diff = pixel - mean;
            localVariance += diff * diff;
            localCount += 1.0f;
        }
    }

    float4 simdVar = simd_sum(localVariance);
    float simdCount = simd_sum(localCount);

    threadgroup float4 tgVar[8];
    threadgroup float tgCount[8];

    if (simdIdx == 0) {
        tgVar[simdGroupIdx] = simdVar;
        tgCount[simdGroupIdx] = simdCount;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (threadIdx == 0) {
        float4 totalVar = float4(0.0f);
        float totalCount = 0.0f;
        uint numSimdgroups = (256 + 31) / 32;

        for (uint s = 0; s < numSimdgroups; s++) {
            totalVar += tgVar[s];
            totalCount += tgCount[s];
        }

        binOutput[binIndex].variance = totalVar / max(totalCount, 1.0f);
    }
}
