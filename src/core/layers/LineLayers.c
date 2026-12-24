/**
 * @file
 * @brief Layers for text lines of any width.
 *
 * A sample is [channels x height x width] with the width taken from the tensor, so sizes in the spec count
 * values per column. One line at a time: rows must be 1.
 */
#include "../../../headers/core/layers/Layers.h"
#include <stddef.h>
#include <string.h>

/** Rows added per loop in addScaled(). */
#define UNROLL 8

/** Sizes of a convolution along a line. */
typedef struct {
    int channels, /**< Of the input */ height, /**< Of the input */ filters, /**< Channels of the output */ kernelH, /**< Rows of the kernel */ kernelW, /**< Columns of the kernel */ dilation;  ///< Columns from one weight to the next
    int padH, /**< Rows of zeros above and below the image; none when the kernel spans the height */ padW;  ///< Columns of zeros on each side
    int outH;            ///< Height of the output; its width is that of the input
    int weights;         ///< Weights per filter
} ConvShape;

/**
 * Works out the padding and the output height. A kernel as high as the image gives one row; any other keeps
 * the height.
 */
static ConvShape makeShape(int channels, int height, int filters, int kernelH, int kernelW, int dilation) {
    ConvShape s = { channels, height, filters, kernelH, kernelW, dilation, 0, dilation * (kernelW - 1) / 2, 1,
                    channels * kernelH * kernelW };
    if (kernelH != height) { s.padH = (kernelH - 1) / 2; s.outH = height; }
    return s;
}

/** Height of the image with its padding. */
static int paddedH(const ConvShape *s) { return s->height + 2 * s->padH; }

/**
 * y += sum of w[i * stride] * x[i].
 * @param[in,out] y  Row of n values.
 * @param x  `count` rows of n values.
 * @param w  Weights.
 * @param stride  Distance from one weight to the next.
 * @param count  Number of rows.
 * @param n  Values per row.
 */
static void addScaled(float *restrict y, float *const *x, const float *w, int stride, int count, int n) {
    int i = 0;
    for (; i + UNROLL <= count; i += UNROLL) {
        const float *a = x[i], *b = x[i + 1], *c = x[i + 2], *d = x[i + 3];
        const float *e = x[i + 4], *f = x[i + 5], *g = x[i + 6], *h = x[i + 7];
        const float *v = w + (ptrdiff_t)i * stride;
        float va = v[0], vb = v[stride], vc = v[2 * stride], vd = v[3 * stride];
        float ve = v[4 * stride], vf = v[5 * stride], vg = v[6 * stride], vh = v[7 * stride];
        #pragma omp simd
        for (int k = 0; k < n; k++)
            y[k] += va * a[k] + vb * b[k] + vc * c[k] + vd * d[k] + ve * e[k] + vf * f[k] + vg * g[k] + vh * h[k];
    }
    for (; i < count; i++) vecAxpy(y, w[(ptrdiff_t)i * stride], x[i], n);
}

/**
 * Where weight r of a filter reads its inputs for output row y.
 * @param s  Sizes.
 * @param padded  Image with its padding.
 * @param rowSize  Width of a padded row.
 * @param y  Output row.
 * @param[out] rows  One pointer into `padded` per weight.
 */
static void inputRows(const ConvShape *s, float *padded, int rowSize, int y, float **rows) {
    for (int c = 0; c < s->channels; c++)
        for (int ky = 0; ky < s->kernelH; ky++)
            for (int kx = 0; kx < s->kernelW; kx++)
                *rows++ = padded + (ptrdiff_t)(c * paddedH(s) + y + ky) * rowSize + kx * s->dilation;
}

/**
 * Adds the convolution of `in` to `out`.
 * @param s  Sizes.
 * @param w  Weights [filters x weights].
 * @param b  One bias per filter.
 * @param in  Input [channels x height x width].
 * @param width  Columns of the line.
 * @param[in,out] out  Output [filters x outH x width].
 * @param[out] padded  Keeps the input for the backward pass; lives in scratch.
 * @param scratch  Working memory.
 * @return 0 on success, -1 if scratch is full.
 */
static int convolve(const ConvShape *s, const float *w, const float *b, const float *in, int width,
                    float *out, float **padded, Arena *scratch) {
    int rowSize = width + 2 * s->padW;
    *padded = arenaAlloc(scratch, (size_t)s->channels * (size_t)paddedH(s) * (size_t)rowSize * sizeof(float));
    float **rows = arenaAlloc(scratch, (size_t)s->weights * sizeof(float*));
    if (!*padded || !rows) return -1;
    for (int c = 0; c < s->channels; c++)
        for (int y = 0; y < s->height; y++)
            memcpy(*padded + (ptrdiff_t)(c * paddedH(s) + y + s->padH) * rowSize + s->padW,
                   in + (ptrdiff_t)(c * s->height + y) * width, (size_t)width * sizeof(float));

    for (int y = 0; y < s->outH; y++) {
        inputRows(s, *padded, rowSize, y, rows);
        for (int f = 0; f < s->filters; f++) {
            float *row = out + (ptrdiff_t)(f * s->outH + y) * width;
            for (int x = 0; x < width; x++) row[x] += b[f];
            addScaled(row, rows, w + (ptrdiff_t)f * s->weights, 1, s->weights, width);
        }
    }
    return 0;
}

/**
 * Adds to the weight gradients and, unless dIn is NULL, to the input gradient.
 * @param s  Sizes.
 * @param w  Weights [filters x weights].
 * @param[in,out] gw  Gradient of the weights.
 * @param[in,out] gb  Gradient of the biases.
 * @param dOut  Gradient of the output [filters x outH x width].
 * @param width  Columns of the line.
 * @param[in,out] dIn  Gradient of the input [channels x height x width], or NULL.
 * @param padded  Input kept by convolve().
 * @param scratch  Working memory.
 * @return 0 on success, -1 if scratch is full.
 */
static int convolveBack(const ConvShape *s, const float *w, float *gw, float *gb, float *dOut, int width,
                        float *dIn, float *padded, Arena *scratch) {
    int rowSize = width + 2 * s->padW;
    size_t paddedSize = (size_t)s->channels * (size_t)paddedH(s) * (size_t)rowSize;
    float **rows = arenaAlloc(scratch, (size_t)s->weights * sizeof(float*));
    float **dRows = arenaAlloc(scratch, (size_t)s->filters * sizeof(float*));
    float *dPadded = dIn ? arenaAlloc(scratch, paddedSize * sizeof(float)) : NULL;
    if (!rows || !dRows || (dIn && !dPadded)) return -1;

    for (int y = 0; y < s->outH; y++) {
        for (int f = 0; f < s->filters; f++) dRows[f] = dOut + (ptrdiff_t)(f * s->outH + y) * width;
        inputRows(s, padded, rowSize, y, rows);
        for (int f = 0; f < s->filters; f++) {
            const float *d = dRows[f];
            float *g = gw + (ptrdiff_t)f * s->weights;
            for (int x = 0; x < width; x++) gb[f] += d[x];
            int r = 0;
            for (; r + 4 <= s->weights; r += 4) {
                const float *p = rows[r], *q = rows[r + 1], *t = rows[r + 2], *u = rows[r + 3];
                float sp = 0, sq = 0, st = 0, su = 0;
                #pragma omp simd reduction(+:sp, sq, st, su)
                for (int x = 0; x < width; x++) { sp += d[x] * p[x]; sq += d[x] * q[x]; st += d[x] * t[x]; su += d[x] * u[x]; }
                g[r] += sp; g[r + 1] += sq; g[r + 2] += st; g[r + 3] += su;
            }
            for (; r < s->weights; r++) g[r] += vecDot(d, rows[r], width);
        }
        if (!dIn) continue;
        inputRows(s, dPadded, rowSize, y, rows);
        for (int r = 0; r < s->weights; r++) addScaled(rows[r], dRows, w + r, s->weights, s->filters, width);
    }
    if (dIn)
        for (int c = 0; c < s->channels; c++)
            for (int y = 0; y < s->height; y++)
                vecAxpy(dIn + (ptrdiff_t)(c * s->height + y) * width, 1.0f,
                        dPadded + (ptrdiff_t)(c * paddedH(s) + y + s->padH) * rowSize + s->padW, width);
    return 0;
}

/**
 * Width of the line in a tensor, or 0 if it does not fit the layer.
 * @param t  Tensor [1 x perColumn * width].
 * @param perColumn  Values per column.
 */
static int widthOf(const Tensor *t, int perColumn) {
    return t->rows == 1 && t->cols % perColumn == 0 ? t->cols / perColumn : 0;
}

/** Zeroed tensor [1 x perColumn * width] for a line, or NULL if that is too large or scratch is full. */
static Tensor* lineTensor(Arena *scratch, int perColumn, int width) {
    int64_t size = (int64_t)perColumn * width;
    return size > 0 && size <= INT32_MAX / (int64_t)sizeof(float) ? tensorAlloc(scratch, 1, (int)size) : NULL;
}

// ---- Convolution: args channels, height, filters, kernel height, kernel width ----

/** Sizes of a LAYER_LINE_CONV layer. */
static ConvShape convShape(const Layer *self) {
    const int32_t *a = self->spec.args;
    return makeShape(a[0], a[1], a[2], a[3], a[4], 1);
}

/** Convolves one line. Also returns NULL if the input does not fit the layer. See LayerVTable::forward. */
static Tensor* lineConvForward(Layer *self, Tensor *in, Arena *scratch, int training) {
    (void)training;
    ConvShape s = convShape(self);
    int width = widthOf(in, self->inputSize);
    Tensor *out = lineTensor(scratch, self->outputSize, width);
    if (!out || convolve(&s, self->params[0].value->data, self->params[1].value->data, in->data, width,
                         out->data, &self->workspace, scratch) != 0) return NULL;
    return out;
}

/** Gradients of a line convolution. See LayerVTable::backward. */
static Tensor* lineConvBackward(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad) {
    ConvShape s = convShape(self);
    int width = widthOf(dOut, self->outputSize);
    Tensor *dIn = needInputGrad ? lineTensor(scratch, self->inputSize, width) : dOut;
    if (!dIn || convolveBack(&s, self->params[0].value->data, self->params[0].grad->data, self->params[1].grad->data,
                             dOut->data, width, needInputGrad ? dIn->data : NULL, self->workspace, scratch) != 0) return NULL;
    return dIn;
}

// ---- Residual block along the line: out = in + conv(relu(in)). args channels, kernel, dilation ----

/** Sizes of a LAYER_RESIDUAL layer: one row, as many filters as channels. */
static ConvShape residualShape(const Layer *self) {
    const int32_t *a = self->spec.args;
    return makeShape(a[0], 1, a[0], 1, a[1], a[2]);
}

/**
 * Adds conv(relu(in)) to the input. Also returns NULL if the input does not fit the layer. See
 * LayerVTable::forward.
 */
static Tensor* residualForward(Layer *self, Tensor *in, Arena *scratch, int training) {
    (void)training;
    ConvShape s = residualShape(self);
    int width = widthOf(in, self->inputSize);
    Tensor *active = tensorAlloc(scratch, 1, in->cols);
    Tensor *out = width ? tensorAlloc(scratch, 1, in->cols) : NULL;
    if (!active || !out) return NULL;
    tensorReLU(active, in);
    memcpy(out->data, in->data, (size_t)in->cols * sizeof(float));
    self->input = in;
    if (convolve(&s, self->params[0].value->data, self->params[1].value->data, active->data, width,
                 out->data, &self->workspace, scratch) != 0) return NULL;
    return out;
}

/** Gradients of a residual block. See LayerVTable::backward. */
static Tensor* residualBackward(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad) {
    ConvShape s = residualShape(self);
    Tensor *dIn = needInputGrad ? tensorAlloc(scratch, 1, dOut->cols) : dOut;
    if (!dIn || convolveBack(&s, self->params[0].value->data, self->params[0].grad->data, self->params[1].grad->data,
                             dOut->data, widthOf(dOut, self->outputSize), needInputGrad ? dIn->data : NULL,
                             self->workspace, scratch) != 0) return NULL;
    if (needInputGrad)
        for (int i = 0; i < dIn->cols; i++)
            dIn->data[i] = dOut->data[i] + (self->input->data[i] > 0.0f ? dIn->data[i] : 0.0f);
    return dIn;
}

// ---- Max pooling: args channels, height, window height, window width (partial windows kept) ----

/** a / b, rounded up. */
static int ceilDiv(int a, int b) { return (a + b - 1) / b; }

/**
 * Takes the largest value of each window and keeps its place in `indices`. Also returns NULL if the input
 * does not fit the layer. See LayerVTable::forward.
 */
static Tensor* linePoolForward(Layer *self, Tensor *in, Arena *scratch, int training) {
    (void)training;
    const int32_t *a = self->spec.args;
    int width = widthOf(in, self->inputSize), outW = ceilDiv(width, a[3]), outH = ceilDiv(a[1], a[2]);
    Tensor *out = lineTensor(scratch, self->outputSize, outW);
    self->indices = arenaAlloc(scratch, (size_t)self->outputSize * (size_t)outW * sizeof(int));
    if (!out || !self->indices) return NULL;
    self->input = in;
    for (int c = 0, o = 0; c < a[0]; c++)
        for (int y = 0; y < outH; y++)
            for (int x = 0; x < outW; x++, o++) {
                int best = (c * a[1] + y * a[2]) * width + x * a[3];
                for (int ky = y * a[2]; ky < (y + 1) * a[2] && ky < a[1]; ky++)
                    for (int kx = x * a[3]; kx < (x + 1) * a[3] && kx < width; kx++) {
                        int at = (c * a[1] + ky) * width + kx;
                        if (in->data[at] > in->data[best]) best = at;
                    }
                out->data[o] = in->data[best];
                self->indices[o] = best;
            }
    return out;
}

/** Sends each gradient to the value that was the largest. See LayerVTable::backward. */
static Tensor* linePoolBackward(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad) {
    if (!needInputGrad) return dOut;
    Tensor *dIn = tensorAlloc(scratch, 1, self->input->cols);
    if (!dIn) return NULL;
    for (int o = 0; o < dOut->cols; o++) dIn->data[self->indices[o]] += dOut->data[o];
    return dIn;
}

// ---- Construction ----

/** Operations of a line convolution. */
static const LayerVTable lineConvVTable = { "LineConv", lineConvForward, lineConvBackward };
/** Operations of a residual block. */
static const LayerVTable residualVTable = { "Residual", residualForward, residualBackward };
/** Operations of max pooling along a line. */
static const LayerVTable linePoolVTable = { "LinePool", linePoolForward, linePoolBackward };

/**
 * Adds the weights, at random, and the biases, 0, of a convolution.
 * @return 0 on success, -1 if there are too many weights or the arena is full.
 */
static int addWeights(Layer *layer, Arena *arena, const ConvShape *s) {
    if ((int64_t)s->filters * s->weights > INT32_MAX) return -1;
    if (layerAddParam(layer, arena, s->filters, s->weights, 1) != 0 ||
        layerAddParam(layer, arena, 1, s->filters, 0) != 0) return -1;
    tensorFillXavier(layer->params[0].value, s->weights);
    return 0;
}

int lineConvInit(Layer *layer, Arena *arena) {
    ConvShape s = convShape(layer);
    // Even kernels cannot be centred, except one that covers the whole height
    if (s.kernelW % 2 == 0 || s.kernelH > s.height || (s.kernelH != s.height && s.kernelH % 2 == 0)) return -1;
    layer->vtable = &lineConvVTable;
    layer->inputSize = s.channels * s.height;
    layer->outputSize = s.filters * s.outH;
    return addWeights(layer, arena, &s);
}

int residualInit(Layer *layer, Arena *arena) {
    ConvShape s = residualShape(layer);
    if (s.kernelW % 2 == 0) return -1;
    layer->vtable = &residualVTable;
    layer->inputSize = layer->outputSize = s.channels;
    if (addWeights(layer, arena, &s) != 0) return -1;
    Tensor *w = layer->params[0].value;   // start close to the identity
    for (int i = 0; i < w->rows * w->cols; i++) w->data[i] *= 0.5f;
    return 0;
}

int linePoolInit(Layer *layer, Arena *arena) {
    (void)arena;
    const int32_t *a = layer->spec.args;
    layer->vtable = &linePoolVTable;
    layer->inputSize = a[0] * a[1];
    layer->outputSize = a[0] * ceilDiv(a[1], a[2]);
    return 0;
}
