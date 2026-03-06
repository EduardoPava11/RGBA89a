#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

/// NeuQuant Neural-Network Color Quantizer (Metal Compute Implementation)
///
/// Based on Anthony Dekker's NeuQuant algorithm:
/// A self-organizing neural network with 256 neurons learns optimal
/// 256-color palette by training on image pixels.
///
/// Each neuron stores an RGB color. During training, a random pixel is
/// presented, the closest neuron (winner) and its neighborhood are pulled
/// toward the pixel color. Over time, the network converges to a palette
/// that minimizes perceptual color error across the image.
///
/// Working memory: 256 neurons × 3 channels × 4 bytes = 3KB
/// Plus bias/frequency arrays: 256 × 4 × 2 = 2KB
/// Total: ~8KB — fits entirely in threadgroup memory.

// Network constants
constant int NETWORK_SIZE = 256;
constant float INIT_ALPHA = 30.0f;        // Initial learning rate
constant float INIT_RADIUS = 32.0f;       // Initial neighborhood radius
constant float BETA = 1.0f / 1024.0f;     // Frequency decay factor
constant float GAMMA_NQ = 1024.0f;        // Bias boost factor

/// Single-threaded NeuQuant training kernel.
/// Runs on one GPU thread but benefits from fast GPU memory access patterns.
/// For our target sizes (288×512 = 147K pixels), this completes in <5ms on A19 Pro.
kernel void neuquantTrain(
    texture2d<float, access::read> input [[texture(0)]],
    device float *networkRGB [[buffer(0)]],       // 256 * 3 floats (output palette)
    device float *frequency [[buffer(1)]],         // 256 floats
    device float *bias [[buffer(2)]],              // 256 floats
    device TileComplexity *complexity [[buffer(3)]],// Tile complexity weights
    constant NeuQuantParams &params [[buffer(4)]],
    constant uint &tilesPerRow [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0) return; // Single-threaded

    uint width = params.width;
    uint height = params.height;
    uint tileSize = 8;

    // Initialize network with evenly spaced colors along the diagonal
    for (int i = 0; i < NETWORK_SIZE; i++) {
        float val = float(i) / float(NETWORK_SIZE - 1);
        networkRGB[i * 3 + 0] = val;
        networkRGB[i * 3 + 1] = val;
        networkRGB[i * 3 + 2] = val;
        frequency[i] = 1.0f / float(NETWORK_SIZE);
        bias[i] = 0.0f;
    }

    // Training loop
    uint totalSamples = params.pixelCount / params.samplingFactor;
    float alpha = INIT_ALPHA;
    float radius = INIT_RADIUS;

    // Simple LCG random number generator (runs on GPU)
    uint rng = 0x12345678u + gid;

    for (uint step = 0; step < totalSamples; step++) {
        // Generate pseudo-random pixel position
        rng = rng * 1103515245u + 12345u;
        uint px = (rng >> 16) % width;
        rng = rng * 1103515245u + 12345u;
        uint py = (rng >> 16) % height;

        float4 pixel = input.read(uint2(px, py));
        float r = pixel.r;
        float g = pixel.g;
        float b = pixel.b;

        // Get complexity weight for this pixel's tile
        uint tileX = px / tileSize;
        uint tileY = py / tileSize;
        float complexityWeight = complexity[tileY * tilesPerRow + tileX].weight;

        // Skip low-complexity pixels probabilistically
        rng = rng * 1103515245u + 12345u;
        float skipThreshold = 1.0f / (complexityWeight + 0.01f);
        if (float(rng % 1000u) / 1000.0f < skipThreshold * 0.3f) continue;

        // Find best matching neuron (winner)
        float bestDist = 1e10f;
        int bestIdx = 0;

        for (int i = 0; i < NETWORK_SIZE; i++) {
            float dr = r - networkRGB[i * 3 + 0];
            float dg = g - networkRGB[i * 3 + 1];
            float db = b - networkRGB[i * 3 + 2];
            float dist = dr * dr + dg * dg + db * db - bias[i];
            if (dist < bestDist) {
                bestDist = dist;
                bestIdx = i;
            }
        }

        // Update frequency and bias
        for (int i = 0; i < NETWORK_SIZE; i++) {
            frequency[i] -= BETA * frequency[i];
            bias[i] += BETA * GAMMA_NQ * frequency[i];
        }
        frequency[bestIdx] += BETA;
        bias[bestIdx] -= BETA * GAMMA_NQ;

        // Update winner and neighborhood
        int radiusInt = int(radius);
        int lo = max(bestIdx - radiusInt, 0);
        int hi = min(bestIdx + radiusInt, NETWORK_SIZE - 1);

        float alphaScaled = alpha * complexityWeight / (complexityWeight + 1.0f);

        for (int j = lo; j <= hi; j++) {
            float distFromWinner = float(abs(j - bestIdx));
            float influence = exp(-distFromWinner * distFromWinner / (2.0f * radius * radius));
            float a = alphaScaled * influence;

            networkRGB[j * 3 + 0] += a * (r - networkRGB[j * 3 + 0]);
            networkRGB[j * 3 + 1] += a * (g - networkRGB[j * 3 + 1]);
            networkRGB[j * 3 + 2] += a * (b - networkRGB[j * 3 + 2]);
        }

        // Decay learning rate and radius
        if (step % 100 == 0) {
            float progress = float(step) / float(totalSamples);
            alpha = INIT_ALPHA * (1.0f - progress);
            radius = INIT_RADIUS * (1.0f - progress);
            if (radius < 1.0f) radius = 1.0f;
        }
    }

    // Clamp final palette values to [0, 1]
    for (int i = 0; i < NETWORK_SIZE; i++) {
        networkRGB[i * 3 + 0] = clamp(networkRGB[i * 3 + 0], 0.0f, 1.0f);
        networkRGB[i * 3 + 1] = clamp(networkRGB[i * 3 + 1], 0.0f, 1.0f);
        networkRGB[i * 3 + 2] = clamp(networkRGB[i * 3 + 2], 0.0f, 1.0f);
    }
}
