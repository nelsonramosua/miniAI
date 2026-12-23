#include "../../../headers/core/models/Sequential.h"
#include <math.h>
#include <stdio.h>

#define KERNEL 3

// Appends convolution + ReLU + 2x2 pooling, and updates the image shape to its output
static int addConvBlock(LayerSpec *specs, int n, int *channels, int *side, int filters) {
    int out = *side - KERNEL + 1;
    specs[n++] = (LayerSpec){ LAYER_CONV2D,  { *channels, *side, *side, filters, KERNEL } };
    specs[n++] = (LayerSpec){ LAYER_RELU,    { filters * out * out } };
    specs[n++] = (LayerSpec){ LAYER_MAXPOOL, { filters, out, out } };
    *channels = filters;
    *side = poolOutput(out);
    return n;
}

// Up to 8x8:   conv(8)  -> dense(64)  -> classes
// Larger:      conv(16) -> conv(32)   -> dense(128) -> classes
BaseModel* createCNNModel(Arena *arena, int inputSize, int outputSize) {
    int side = (int)lroundf(sqrtf((float)inputSize));
    if (side * side != inputSize || side < KERNEL) {
        fprintf(stderr, "Error: CNN needs a square input of at least %dx%d\n", KERNEL, KERNEL);
        return NULL;
    }

    LayerSpec specs[SEQ_MAX_LAYERS];
    int n = 0, channels = 1, hidden;
    if (side <= 8) {
        n = addConvBlock(specs, n, &channels, &side, 8);
        hidden = 64;
    } else {
        n = addConvBlock(specs, n, &channels, &side, 16);
        n = addConvBlock(specs, n, &channels, &side, 32);
        hidden = 128;
    }
    specs[n++] = (LayerSpec){ LAYER_DENSE, { channels * side * side, hidden } };
    specs[n++] = (LayerSpec){ LAYER_RELU,  { hidden } };
    specs[n++] = (LayerSpec){ LAYER_DENSE, { hidden, outputSize } };
    return sequentialCreate(arena, MODEL_CNN, specs, n);
}
