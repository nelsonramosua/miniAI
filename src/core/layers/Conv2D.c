/**
 * @file
 * @brief Convolution over images of a fixed size.
 *
 * Convolution as matrix products. Each sample's image is unrolled into `patches` [channels * kernel * kernel
 * x outH * outW]: row (c, ky, kx) holds that weight's input for every output position. Then out = W *
 * patches, with W [filters x channels * kernel * kernel].
 */
#include "../../../headers/core/layers/Layers.h"
#include <stddef.h>
#include <string.h>

/** Sizes of a convolution, from the arguments of its layer. */
typedef struct {
    int channels, /**< Of the input */ height, /**< Of the input */ width, /**< Of the input */ filters, /**< Channels of the output */ kernel;  ///< Side of the square kernel
    int outH, /**< Height of the output */ outW;  ///< Width of the output
    int rows;        ///< Weights per filter
    int positions;   ///< Outputs per filter
} ConvShape;

/**
 * Works out the sizes of a Conv2D layer. They may be senseless if the arguments are; conv2dInit() checks
 * them.
 */
static ConvShape shapeOf(const Layer *self) {
    const int32_t *a = self->spec.args;
    ConvShape s = { a[0], a[1], a[2], a[3], a[4], a[1] - a[4] + 1, a[2] - a[4] + 1, 0, 0 };
    s.rows = s.channels * s.kernel * s.kernel;
    s.positions = s.outH * s.outW;
    return s;
}

/**
 * Unrolls one image into patches, as explained at the top of the file.
 * @param s  Sizes.
 * @param image  Image [channels x height x width].
 * @param[out] patches  Patches [rows x positions].
 */
static void imageToPatches(const ConvShape *s, const float *image, float *patches) {
    for (int c = 0; c < s->channels; c++)
        for (int ky = 0; ky < s->kernel; ky++)
            for (int kx = 0; kx < s->kernel; kx++)
                for (int y = 0; y < s->outH; y++, patches += s->outW)
                    memcpy(patches, image + (ptrdiff_t)(c * s->height + y + ky) * s->width + kx,
                           (size_t)s->outW * sizeof(float));
}

/** Convolves each sample; keeps the patches in `workspace`. See LayerVTable::forward. */
static Tensor* convForward(Layer *self, Tensor *in, Arena *scratch, int training) {
    (void)training;
    ConvShape s = shapeOf(self);
    const float *w = self->params[0].value->data, *b = self->params[1].value->data;
    size_t patchSize = (size_t)s.rows * (size_t)s.positions;
    Tensor *out = tensorAlloc(scratch, in->rows, self->outputSize);
    self->workspace = arenaAlloc(scratch, (size_t)in->rows * patchSize * sizeof(float));
    if (!out || !self->workspace) return NULL;

    #pragma omp parallel for schedule(static) if ((long)in->rows * s.filters * (long)patchSize > PARALLEL_MIN_WORK)
    for (int n = 0; n < in->rows; n++) {
        float *patches = self->workspace + (size_t)n * patchSize;
        imageToPatches(&s, in->data + (ptrdiff_t)n * in->cols, patches);
        for (int f = 0; f < s.filters; f++) {
            float *y = out->data + (ptrdiff_t)n * out->cols + (ptrdiff_t)f * s.positions;
            for (int p = 0; p < s.positions; p++) y[p] = b[f];
            for (int r = 0; r < s.rows; r++) vecAxpy(y, w[f * s.rows + r], patches + (ptrdiff_t)r * s.positions, s.positions);
        }
    }
    return out;
}

/** Gradients of a convolution. See LayerVTable::backward. */
static Tensor* convBackward(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad) {
    ConvShape s = shapeOf(self);
    const float *w = self->params[0].value->data;
    float *gw = self->params[0].grad->data, *gb = self->params[1].grad->data;
    int batch = dOut->rows;
    size_t patchSize = (size_t)s.rows * (size_t)s.positions;
    long work = (long)batch * s.filters * (long)patchSize;
    (void)work;   // only the OpenMP pragmas use it

    // dW = dOut * patches^T. Threads split the filters, so the result does not depend on thread count.
    #pragma omp parallel for schedule(static) if (work > PARALLEL_MIN_WORK)
    for (int f = 0; f < s.filters; f++)
        for (int n = 0; n < batch; n++) {
            const float *d = dOut->data + (ptrdiff_t)n * dOut->cols + (ptrdiff_t)f * s.positions;
            const float *patches = self->workspace + (size_t)n * patchSize;
            for (int r = 0; r < s.rows; r++) gw[f * s.rows + r] += vecDot(d, patches + (ptrdiff_t)r * s.positions, s.positions);
            for (int p = 0; p < s.positions; p++) gb[f] += d[p];
        }
    if (!needInputGrad) return dOut;

    Tensor *dIn = tensorAlloc(scratch, batch, self->inputSize);
    Tensor *rowGrads = tensorAlloc(scratch, batch, s.positions);
    if (!dIn || !rowGrads) return NULL;

    // dPatches = W^T * dOut, one row at a time, added back to the pixels each row came from
    #pragma omp parallel for schedule(static) if (work > PARALLEL_MIN_WORK)
    for (int n = 0; n < batch; n++) {
        const float *d = dOut->data + (ptrdiff_t)n * dOut->cols;
        float *image = dIn->data + (ptrdiff_t)n * dIn->cols;
        float *row = rowGrads->data + (ptrdiff_t)n * s.positions;
        for (int r = 0; r < s.rows; r++) {
            memset(row, 0, (size_t)s.positions * sizeof(float));
            for (int f = 0; f < s.filters; f++) vecAxpy(row, w[f * s.rows + r], d + (ptrdiff_t)f * s.positions, s.positions);

            int c = r / (s.kernel * s.kernel), ky = r / s.kernel % s.kernel, kx = r % s.kernel;
            for (int y = 0; y < s.outH; y++)
                vecAxpy(image + (ptrdiff_t)(c * s.height + y + ky) * s.width + kx, 1.0f, row + (ptrdiff_t)y * s.outW, s.outW);
        }
    }
    return dIn;
}

/** Operations of a Conv2D layer. */
static const LayerVTable convVTable = { "Conv2D", convForward, convBackward };

int conv2dInit(Layer *layer, Arena *arena) {
    ConvShape s = shapeOf(layer);
    if (s.outH < 1 || s.outW < 1 || s.kernel > 64) return -1;
    int64_t weights = (int64_t)s.filters * s.rows, outputs = (int64_t)s.filters * s.positions;
    if (weights > INT32_MAX || outputs > INT32_MAX) return -1;

    layer->vtable = &convVTable;
    layer->inputSize = s.channels * s.height * s.width;
    layer->outputSize = (int)outputs;
    if (layerAddParam(layer, arena, s.filters, s.rows, 1) != 0 ||
        layerAddParam(layer, arena, 1, s.filters, 0) != 0) return -1;
    tensorFillXavier(layer->params[0].value, s.rows);
    return 0;
}
