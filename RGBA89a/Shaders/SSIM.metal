#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

/// Rec.709 luminance from sRGB
static float luminance(float3 rgb) {
    return 0.2126f * rgb.r + 0.7152f * rgb.g + 0.0722f * rgb.b;
}

/// Per-pixel windowed SSIM between original and quantized.
/// Uses 8×8 window for each pixel. SSIM constants for [0,1] range.
kernel void computeSSIM(
    texture2d<float, access::read> original [[texture(0)]],
    device const float *palette [[buffer(0)]],
    device const uchar *indexed [[buffer(1)]],
    device float *ssimOutput [[buffer(2)]],
    constant QualityParams &params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.imageWidth || gid.y >= params.imageHeight) return;

    const int halfWin = int(params.windowSize) / 2;
    const float C1 = 0.0001f;  // (0.01 * 1.0)^2
    const float C2 = 0.0009f;  // (0.03 * 1.0)^2

    float sum_x = 0.0f, sum_y = 0.0f;
    float sum_x2 = 0.0f, sum_y2 = 0.0f, sum_xy = 0.0f;
    int count = 0;

    int xMin = max(0, int(gid.x) - halfWin);
    int xMax = min(int(params.imageWidth) - 1, int(gid.x) + halfWin);
    int yMin = max(0, int(gid.y) - halfWin);
    int yMax = min(int(params.imageHeight) - 1, int(gid.y) + halfWin);

    for (int y = yMin; y <= yMax; y++) {
        for (int x = xMin; x <= xMax; x++) {
            float4 orig = original.read(uint2(x, y));
            float lx = luminance(orig.rgb);

            uint pIdx = indexed[y * int(params.imageWidth) + x];
            float3 qrgb = float3(
                palette[pIdx * 3 + 0],
                palette[pIdx * 3 + 1],
                palette[pIdx * 3 + 2]
            );
            float ly = luminance(qrgb);

            sum_x += lx;
            sum_y += ly;
            sum_x2 += lx * lx;
            sum_y2 += ly * ly;
            sum_xy += lx * ly;
            count++;
        }
    }

    float n = float(count);
    float mu_x = sum_x / n;
    float mu_y = sum_y / n;
    float sigma_x2 = sum_x2 / n - mu_x * mu_x;
    float sigma_y2 = sum_y2 / n - mu_y * mu_y;
    float sigma_xy = sum_xy / n - mu_x * mu_y;

    float numerator = (2.0f * mu_x * mu_y + C1) * (2.0f * sigma_xy + C2);
    float denominator = (mu_x * mu_x + mu_y * mu_y + C1) * (sigma_x2 + sigma_y2 + C2);

    uint pixelIdx = gid.y * params.imageWidth + gid.x;
    ssimOutput[pixelIdx] = numerator / denominator;
}
