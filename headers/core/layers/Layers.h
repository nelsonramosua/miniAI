#ifndef LAYERS_H
#define LAYERS_H

#include "../Layer.h"

// Per-kind constructors, called by layerInit() with checked arguments
int denseInit(Layer *layer, Arena *arena);
int conv2dInit(Layer *layer, Arena *arena);
int maxPoolInit(Layer *layer, Arena *arena);
int reluInit(Layer *layer, Arena *arena);
int dropoutInit(Layer *layer, Arena *arena);
int lineConvInit(Layer *layer, Arena *arena);
int linePoolInit(Layer *layer, Arena *arena);
int residualInit(Layer *layer, Arena *arena);

// Adds a trainable tensor to the layer. Returns 0 on success.
int layerAddParam(Layer *layer, Arena *arena, int rows, int cols, int decay);

// y += a * x
static inline void vecAxpy(float *restrict y, float a, const float *restrict x, int n) {
    #pragma omp simd
    for (int i = 0; i < n; i++) y[i] += a * x[i];
}

static inline float vecDot(const float *a, const float *b, int n) {
    float sum = 0.0f;
    #pragma omp simd reduction(+:sum)
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

// Below this many multiply-adds, starting threads costs more than it saves
#define PARALLEL_MIN_WORK 100000

#endif // LAYERS_H
