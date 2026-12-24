/**
 * @file
 * @brief Layers that work value by value: ReLU, and Dropout, which zeroes random units while training and
 * scales up the rest, so prediction needs no correction.
 */
#include "../../../headers/core/layers/Layers.h"
#include <stdlib.h>

// ---- ReLU ----

/** ReLU: keeps positive values and makes the others 0. See LayerVTable::forward. */
static Tensor* reluForward(Layer *self, Tensor *in, Arena *scratch, int training) {
    (void)training;
    Tensor *out = tensorAlloc(scratch, in->rows, in->cols);
    if (!out) return NULL;
    tensorReLU(out, in);
    self->output = out;
    return out;
}

/** Passes on the gradient where the output was positive. See LayerVTable::backward. */
static Tensor* reluBackward(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad) {
    if (!needInputGrad) return dOut;
    Tensor *dIn = tensorAlloc(scratch, dOut->rows, dOut->cols);
    if (!dIn) return NULL;
    for (int i = 0; i < dOut->rows * dOut->cols; i++)
        dIn->data[i] = self->output->data[i] > 0.0f ? dOut->data[i] : 0.0f;
    return dIn;
}

/** Operations of a ReLU layer. */
static const LayerVTable reluVTable = { "ReLU", reluForward, reluBackward };

int reluInit(Layer *layer, Arena *arena) {
    (void)arena;
    layer->vtable = &reluVTable;
    layer->inputSize = layer->outputSize = layer->spec.args[0];
    return 0;
}

// ---- Dropout ----
// Zeroes random units while training and scales up the rest, so prediction needs no correction.

/**
 * Zeroes random units and keeps the mask in `workspace`. When not training, or with a rate of 0, returns the
 * input itself. See LayerVTable::forward.
 */
static Tensor* dropoutForward(Layer *self, Tensor *in, Arena *scratch, int training) {
    self->workspace = NULL;
    if (!training || self->spec.args[1] == 0) return in;

    int n = in->rows * in->cols;
    float rate = (float)self->spec.args[1] / 1000.0f;
    Tensor *out = tensorAlloc(scratch, in->rows, in->cols);
    self->workspace = arenaAlloc(scratch, (size_t)n * sizeof(float));
    if (!out || !self->workspace) return NULL;
    for (int i = 0; i < n; i++) {
        self->workspace[i] = (float)rand() / ((float)RAND_MAX + 1.0f) < rate ? 0.0f : 1.0f / (1.0f - rate);
        out->data[i] = in->data[i] * self->workspace[i];
    }
    return out;
}

/** Applies the mask of the forward pass to the gradient. See LayerVTable::backward. */
static Tensor* dropoutBackward(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad) {
    if (!needInputGrad || !self->workspace) return dOut;
    Tensor *dIn = tensorAlloc(scratch, dOut->rows, dOut->cols);
    if (!dIn) return NULL;
    for (int i = 0; i < dOut->rows * dOut->cols; i++) dIn->data[i] = dOut->data[i] * self->workspace[i];
    return dIn;
}

/** Operations of a dropout layer. */
static const LayerVTable dropoutVTable = { "Dropout", dropoutForward, dropoutBackward };

int dropoutInit(Layer *layer, Arena *arena) {
    (void)arena;
    layer->vtable = &dropoutVTable;
    layer->inputSize = layer->outputSize = layer->spec.args[0];
    return 0;
}
