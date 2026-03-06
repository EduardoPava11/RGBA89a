#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

// Vertex output — must be declared in Metal to use [[position]] attribute.
struct VertexOut {
    float4 position [[position]];
    float2 texCoord;
};

// MARK: - Vertex Shader

/// Full-screen quad via triangle strip (4 vertices).
/// No vertex buffer needed — positions generated from vertex ID.
vertex VertexOut viewfinderVertex(uint vertexID [[vertex_id]]) {
    constexpr float2 positions[4] = {
        {-1.0, -1.0},  // bottom-left
        { 1.0, -1.0},  // bottom-right
        {-1.0,  1.0},  // top-left
        { 1.0,  1.0}   // top-right
    };
    constexpr float2 texCoords[4] = {
        {0.0, 1.0},    // bottom-left  (flipped Y for Metal texture coords)
        {1.0, 1.0},    // bottom-right
        {0.0, 0.0},    // top-left
        {1.0, 0.0}     // top-right
    };

    VertexOut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    out.texCoord = texCoords[vertexID];
    return out;
}

// MARK: - ACES Filmic Tone Mapping

/// Attempt to approximate the RRT + ODT of the ACES pipeline.
/// This S-curve compresses highlights while preserving midtones.
static float3 acesFilmic(float3 x) {
    // Narkowicz 2015 ACES fit
    float3 a = x * (2.51f * x + 0.03f);
    float3 b = x * (2.43f * x + 0.59f) + 0.14f;
    return clamp(a / b, 0.0f, 1.0f);
}

// MARK: - Fragment Shader

/// Processes each pixel of the viewfinder display:
/// 1. Sample camera texture at 9:16 crop region
/// 2. Apply white balance
/// 3. Apply exposure compensation
/// 4. ACES filmic tone mapping
/// 5. Gamma correction
fragment float4 viewfinderFragment(
    VertexOut in [[stage_in]],
    texture2d<float> cameraTexture [[texture(0)]],
    constant ViewfinderUniforms &uniforms [[buffer(0)]]
) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);

    // Map fragment UV to the 9:16 crop region within the full camera texture
    float2 uv = uniforms.cropOrigin + in.texCoord * uniforms.cropSize;
    float4 color = cameraTexture.sample(s, uv);

    // White balance — per-channel multipliers
    color.r *= uniforms.whiteBalanceR;
    color.g *= uniforms.whiteBalanceG;
    color.b *= uniforms.whiteBalanceB;

    // Exposure compensation in EV stops
    float exposureMultiplier = pow(2.0f, uniforms.exposureAdjustment);
    color.rgb *= exposureMultiplier;

    // Tone mapping — blend between linear and ACES based on strength
    float3 mapped = acesFilmic(color.rgb);
    color.rgb = mix(color.rgb, mapped, uniforms.toneCurveStrength);

    // Gamma correction for display
    color.rgb = pow(color.rgb, float3(1.0f / uniforms.gamma));

    return color;
}
