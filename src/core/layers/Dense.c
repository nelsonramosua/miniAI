/**
 * @file
 * @brief Fully connected layer: out = in * W + b, with W [inputs x outputs] and b [1 x outputs].
 */
#include "../../../headers/core/layers/Layers.h"
#include <stddef.h>

/** Multiplies the batch by the weights and keeps it for the backward pass. See LayerVTable::forward. */
static Tensor* denseForward(Layer *self, Tensor *in, Arena *scratch, int training) {
    (void)training;
    Tensor *w = self->params[0].value, *b = self->params[1].value;
    Tensor *out = tensorAlloc(scratch, in->rows, w->cols);
    if (!out) return NULL;

    #pragma omp parallel for schedule(static) if ((long)in->rows * w->rows * w->cols > PARALLEL_MIN_WORK)
    for (int s = 0; s < in->rows; s++) {
        const float *x = in->data + (ptrdiff_t)s * in->cols;
        float *y = out->data + (ptrdiff_t)s * out->cols;
        for (int o = 0; o < w->cols; o++) y[o] = b->data[o];
        for (int i = 0; i < w->rows; i++)
            if (x[i] != 0.0f) vecAxpy(y, x[i], w->data + (ptrdiff_t)i * w->cols, w->cols);
    }
    self->input = in;
    return out;
}

/** Gradients of a fully connected layer. See LayerVTable::backward. */
static Tensor* denseBackward(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad) {
    Tensor *w = self->params[0].value;
    Tensor *gw = self->params[0].grad, *gb = self->params[1].grad;
    Tensor *in = self->input;
    int batch = in->rows;
    long work = (long)batch * w->rows * w->cols;
    (void)work;   // only the OpenMP pragmas use it

    // dW = in^T * dOut. Each thread owns some rows of W, so the result does not depend on thread count.
    #pragma omp parallel for schedule(static) if (work > PARALLEL_MIN_WORK)
    for (int i = 0; i < w->rows; i++)
        for (int s = 0; s < batch; s++) {
            float x = in->data[(ptrdiff_t)s * in->cols + i];
            if (x != 0.0f) vecAxpy(gw->data + (ptrdiff_t)i * w->cols, x, dOut->data + (ptrdiff_t)s * w->cols, w->cols);
        }
    for (int s = 0; s < batch; s++) vecAxpy(gb->data, 1.0f, dOut->data + (ptrdiff_t)s * w->cols, w->cols);
    if (!needInputGrad) return dOut;

    Tensor *dIn = tensorAlloc(scratch, batch, w->rows);
    if (!dIn) return NULL;
    #pragma omp parallel for schedule(static) if (work > PARALLEL_MIN_WORK)
    for (int s = 0; s < batch; s++)
        for (int i = 0; i < w->rows; i++)
            dIn->data[(ptrdiff_t)s * w->rows + i] =
                vecDot(w->data + (ptrdiff_t)i * w->cols, dOut->data + (ptrdiff_t)s * w->cols, w->cols);
    return dIn;
}

/** Operations of a dense layer. */
static const LayerVTable denseVTable = { "Dense", denseForward, denseBackward };

int denseInit(Layer *layer, Arena *arena) {
    layer->vtable = &denseVTable;
    layer->inputSize = layer->spec.args[0];
    layer->outputSize = layer->spec.args[1];
    if (layerAddParam(layer, arena, layer->inputSize, layer->outputSize, 1) != 0 ||
        layerAddParam(layer, arena, 1, layer->outputSize, 0) != 0) return -1;
    tensorFillXavier(layer->params[0].value, layer->inputSize);
    return 0;
}
