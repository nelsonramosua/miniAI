/**
 * @file
 * @brief Constructors of each kind of layer, and small loops they share.
 *
 * layerInit() calls the constructors, with arguments it has checked. They fill in the operations, the sizes
 * and the weights, and return 0 on success or -1 on failure.
 */
#ifndef LAYERS_H
#define LAYERS_H

#include "../Layer.h"

/**
 * Fully connected layer.
 * @return 0 on success, -1 if the arena is full.
 */
int denseInit(Layer *layer, Arena *arena);
/**
 * Convolution over images of a fixed size.
 * @return 0 on success, -1 if the kernel does not fit the image, the layer is too large or the arena is full.
 */
int conv2dInit(Layer *layer, Arena *arena);
/** 2x2 max pooling. Takes no memory, so it always returns 0. */
int maxPoolInit(Layer *layer, Arena *arena);
/** ReLU. Takes no memory, so it always returns 0. */
int reluInit(Layer *layer, Arena *arena);
/** Dropout. Takes no memory, so it always returns 0. */
int dropoutInit(Layer *layer, Arena *arena);
/**
 * Convolution over a text line of any width.
 * @return 0 on success, -1 if the kernel is too high, or even and so without a centre, or the arena is full.
 */
int lineConvInit(Layer *layer, Arena *arena);
/** Max pooling over a text line of any width. Takes no memory, so it always returns 0. */
int linePoolInit(Layer *layer, Arena *arena);
/**
 * Residual block along a text line: out = in + conv(relu(in)).
 * @return 0 on success, -1 if the kernel is even or the arena is full.
 */
int residualInit(Layer *layer, Arena *arena);
/**
 * Gradient histograms (HOG) of square images. Has no gradient, so it can only be the first layer.
 * @return 0 on success, -1 if the cells and blocks do not fit the image.
 */
int hogInit(Layer *layer, Arena *arena);

/**
 * Adds a trainable tensor to the layer, set to zero.
 * @param layer  Layer.
 * @param arena  Keeps the tensor and its gradient.
 * @param rows,cols  Shape.
 * @param decay  1 to apply weight decay to it.
 * @return 0 on success, -1 if the arena is full.
 */
int layerAddParam(Layer *layer, Arena *arena, int rows, int cols, int decay);

/** y += a * x, for n values. x and y must not overlap. */
static inline void vecAxpy(float *restrict y, float a, const float *restrict x, int n) {
    #pragma omp simd
    for (int i = 0; i < n; i++) y[i] += a * x[i];
}

/** Dot product of n values. */
static inline float vecDot(const float *a, const float *b, int n) {
    float sum = 0.0f;
    #pragma omp simd reduction(+:sum)
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

/** Below this many multiply-adds, starting threads costs more than it saves. */
#define PARALLEL_MIN_WORK 100000

#endif // LAYERS_H
