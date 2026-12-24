/**
 * @file
 * @brief 2x2 max pooling over images of a fixed size.
 */
#include "../../../headers/core/layers/Layers.h"
#include <stddef.h>

/** Takes the largest value of each window and keeps its place in `indices`. See LayerVTable::forward. */
static Tensor* poolForward(Layer *self, Tensor *in, Arena *scratch, int training) {
    (void)training;
    int channels = self->spec.args[0], h = self->spec.args[1], w = self->spec.args[2];
    int outH = poolOutput(h), outW = poolOutput(w);
    Tensor *out = tensorAlloc(scratch, in->rows, self->outputSize);
    self->indices = arenaAlloc(scratch, (size_t)in->rows * (size_t)self->outputSize * sizeof(int));
    if (!out || !self->indices) return NULL;

    for (int n = 0; n < in->rows; n++) {
        const float *x = in->data + (ptrdiff_t)n * in->cols;
        ptrdiff_t o = (ptrdiff_t)n * out->cols;
        for (int c = 0; c < channels; c++)
            for (int y = 0; y < outH; y++)
                for (int col = 0; col < outW; col++, o++) {
                    int best = (c * h + 2 * y) * w + 2 * col;
                    int right = 2 * col + 1 < w, below = 2 * y + 1 < h;
                    int corner = best;
                    if (right && x[corner + 1] > x[best]) best = corner + 1;
                    if (below && x[corner + w] > x[best]) best = corner + w;
                    if (right && below && x[corner + w + 1] > x[best]) best = corner + w + 1;
                    out->data[o] = x[best];
                    self->indices[o] = best;
                }
    }
    return out;
}

/** Sends each gradient to the pixel that was the largest. See LayerVTable::backward. */
static Tensor* poolBackward(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad) {
    if (!needInputGrad) return dOut;
    Tensor *dIn = tensorAlloc(scratch, dOut->rows, self->inputSize);
    if (!dIn) return NULL;
    for (int n = 0; n < dOut->rows; n++)
        for (int o = 0; o < dOut->cols; o++) {
            ptrdiff_t at = (ptrdiff_t)n * dOut->cols + o;
            dIn->data[(ptrdiff_t)n * dIn->cols + self->indices[at]] += dOut->data[at];
        }
    return dIn;
}

/** Operations of a MaxPool layer. */
static const LayerVTable poolVTable = { "MaxPool", poolForward, poolBackward };

int maxPoolInit(Layer *layer, Arena *arena) {
    (void)arena;
    const int32_t *a = layer->spec.args;
    layer->vtable = &poolVTable;
    layer->inputSize = a[0] * a[1] * a[2];
    layer->outputSize = a[0] * poolOutput(a[1]) * poolOutput(a[2]);
    return 0;
}
