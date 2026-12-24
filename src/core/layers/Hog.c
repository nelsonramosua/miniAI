/**
 * @file
 * @brief Gradient histograms (HOG) as the first layer of a network. It has no weights.
 */
#include "../../../headers/core/layers/Layers.h"
#include "../../../headers/image/HOG.h"
#include <stddef.h>
#include <stdio.h>
#include <string.h>

/** The configuration that the arguments of a layer stand for. */
static HOGConfig configOf(const LayerSpec *spec) {
    HOGConfig cfg = defaultHOGConfig();
    cfg.cellSize = spec->args[1];
    cfg.blockSize = spec->args[2];
    cfg.numBins = spec->args[3];
    return cfg;
}

/** Turns the pixels of each sample into histograms. See LayerVTable::forward. */
static Tensor* hogForward(Layer *self, Tensor *in, Arena *scratch, int training) {
    (void)training;
    int side = self->spec.args[0], failed = 0;
    Tensor *out = tensorAlloc(scratch, in->rows, self->outputSize);
    if (!out) return NULL;
    #pragma omp parallel for reduction(|:failed) if (in->rows > 1)
    for (int n = 0; n < in->rows; n++) {
        HOGDescriptor hog = hogCompute(in->data + (ptrdiff_t)n * in->cols, side, side, configOf(&self->spec));
        if (hog.features) memcpy(out->data + (ptrdiff_t)n * out->cols, hog.features, (size_t)out->cols * sizeof(float));
        else failed = 1;
        hogFree(&hog);
    }
    return failed ? NULL : out;
}

/** Nothing to learn, and nothing before it. See LayerVTable::backward. */
static Tensor* hogBackward(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad) {
    (void)self;
    (void)scratch;
    return needInputGrad ? NULL : dOut;
}

/** Operations of a HOG layer. */
static const LayerVTable hogVTable = { "HOG", hogForward, hogBackward };

int hogInit(Layer *layer, Arena *arena) {
    (void)arena;
    const int32_t *a = layer->spec.args;
    if (a[0] < 2 || a[0] > 256 || a[1] > a[0] || a[2] > a[0] / a[1] || a[2] > 8 || a[3] > 36) {
        fprintf(stderr, "Error: HOG cells or blocks do not fit an image of %dx%d\n", (int)a[0], (int)a[0]);
        return -1;
    }
    layer->vtable = &hogVTable;
    layer->inputSize = a[0] * a[0];
    layer->outputSize = hogFeatureSize(a[0], a[0], configOf(&layer->spec));
    return 0;
}
