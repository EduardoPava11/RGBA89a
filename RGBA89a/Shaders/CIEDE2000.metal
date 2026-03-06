#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

// sRGB linearization
static float srgbToLinear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : pow((c + 0.055f) / 1.055f, 2.4f);
}

// CIE L*a*b* f(t) function
static float labF(float t) {
    const float delta = 6.0f / 29.0f;
    const float delta3 = delta * delta * delta;
    return (t > delta3) ? pow(t, 1.0f / 3.0f) : (t / (3.0f * delta * delta) + 4.0f / 29.0f);
}

// sRGB → CIE XYZ (D65) → CIE L*a*b*
static float3 srgbToLab(float3 srgb) {
    float r = srgbToLinear(srgb.r);
    float g = srgbToLinear(srgb.g);
    float b = srgbToLinear(srgb.b);

    // sRGB → XYZ (D65 illuminant)
    float X = 0.4124564f * r + 0.3575761f * g + 0.1804375f * b;
    float Y = 0.2126729f * r + 0.7151522f * g + 0.0721750f * b;
    float Z = 0.0193339f * r + 0.1191920f * g + 0.9503041f * b;

    // D65 reference white
    const float Xn = 0.95047f, Yn = 1.0f, Zn = 1.08883f;
    float fx = labF(X / Xn);
    float fy = labF(Y / Yn);
    float fz = labF(Z / Zn);

    float L = 116.0f * fy - 16.0f;
    float a = 500.0f * (fx - fy);
    float bStar = 200.0f * (fy - fz);
    return float3(L, a, bStar);
}

// Full CIEDE2000 per Sharma, Wu & Dalal (2005)
static float ciede2000(float3 lab1, float3 lab2) {
    float L1 = lab1.x, a1 = lab1.y, b1 = lab1.z;
    float L2 = lab2.x, a2 = lab2.y, b2 = lab2.z;

    float C1ab = sqrt(a1 * a1 + b1 * b1);
    float C2ab = sqrt(a2 * a2 + b2 * b2);
    float Cab_mean = (C1ab + C2ab) / 2.0f;

    float Cab_mean_pow7 = pow(Cab_mean, 7.0f);
    const float twentyFive_pow7 = 6103515625.0f;
    float G = 0.5f * (1.0f - sqrt(Cab_mean_pow7 / (Cab_mean_pow7 + twentyFive_pow7)));

    float a1p = a1 * (1.0f + G);
    float a2p = a2 * (1.0f + G);

    float C1p = sqrt(a1p * a1p + b1 * b1);
    float C2p = sqrt(a2p * a2p + b2 * b2);

    float h1p = atan2(b1, a1p);
    if (h1p < 0) h1p += 2.0f * M_PI_F;
    float h2p = atan2(b2, a2p);
    if (h2p < 0) h2p += 2.0f * M_PI_F;

    float h1pd = h1p * 180.0f / M_PI_F;
    float h2pd = h2p * 180.0f / M_PI_F;

    float dLp = L2 - L1;
    float dCp = C2p - C1p;

    float dhp;
    if (C1p * C2p == 0.0f) {
        dhp = 0.0f;
    } else if (abs(h2pd - h1pd) <= 180.0f) {
        dhp = h2pd - h1pd;
    } else if (h2pd - h1pd > 180.0f) {
        dhp = h2pd - h1pd - 360.0f;
    } else {
        dhp = h2pd - h1pd + 360.0f;
    }

    float dHp = 2.0f * sqrt(C1p * C2p) * sin(dhp * M_PI_F / 360.0f);

    float Lp_mean = (L1 + L2) / 2.0f;
    float Cp_mean = (C1p + C2p) / 2.0f;

    float hp_mean;
    if (C1p * C2p == 0.0f) {
        hp_mean = h1pd + h2pd;
    } else if (abs(h1pd - h2pd) <= 180.0f) {
        hp_mean = (h1pd + h2pd) / 2.0f;
    } else if (h1pd + h2pd < 360.0f) {
        hp_mean = (h1pd + h2pd + 360.0f) / 2.0f;
    } else {
        hp_mean = (h1pd + h2pd - 360.0f) / 2.0f;
    }

    float T = 1.0f
        - 0.17f * cos((hp_mean - 30.0f) * M_PI_F / 180.0f)
        + 0.24f * cos((2.0f * hp_mean) * M_PI_F / 180.0f)
        + 0.32f * cos((3.0f * hp_mean + 6.0f) * M_PI_F / 180.0f)
        - 0.20f * cos((4.0f * hp_mean - 63.0f) * M_PI_F / 180.0f);

    float Lp50sq = (Lp_mean - 50.0f) * (Lp_mean - 50.0f);
    float SL = 1.0f + 0.015f * Lp50sq / sqrt(20.0f + Lp50sq);
    float SC = 1.0f + 0.045f * Cp_mean;
    float SH = 1.0f + 0.015f * Cp_mean * T;

    float exp_term = (hp_mean - 275.0f) / 25.0f;
    float delta_theta = 30.0f * exp(-exp_term * exp_term);

    float Cp_mean_pow7 = pow(Cp_mean, 7.0f);
    float RC = 2.0f * sqrt(Cp_mean_pow7 / (Cp_mean_pow7 + twentyFive_pow7));
    float RT = -sin(2.0f * delta_theta * M_PI_F / 180.0f) * RC;

    float term_L = dLp / SL;
    float term_C = dCp / SC;
    float term_H = dHp / SH;

    return sqrt(term_L * term_L + term_C * term_C + term_H * term_H + RT * term_C * term_H);
}

/// Per-pixel CIEDE2000 between original texture and quantized reconstruction.
kernel void computeCIEDE2000(
    texture2d<float, access::read> original [[texture(0)]],
    device const float *palette [[buffer(0)]],
    device const uchar *indexed [[buffer(1)]],
    device float *deltaEOutput [[buffer(2)]],
    constant QualityParams &params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.imageWidth || gid.y >= params.imageHeight) return;

    uint pixelIdx = gid.y * params.imageWidth + gid.x;

    // Original pixel (sRGB 0-1)
    float4 orig = original.read(gid);
    float3 origSRGB = float3(orig.rgb);

    // Quantized pixel from palette lookup
    uint palIdx = indexed[pixelIdx];
    float3 quantSRGB = float3(
        palette[palIdx * 3 + 0],
        palette[palIdx * 3 + 1],
        palette[palIdx * 3 + 2]
    );

    // Convert both to Lab and compute CIEDE2000
    float3 lab1 = srgbToLab(origSRGB);
    float3 lab2 = srgbToLab(quantSRGB);
    float dE = ciede2000(lab1, lab2);

    deltaEOutput[pixelIdx] = dE;
}
