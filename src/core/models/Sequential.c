/**
 * @file
 * @brief Models made of a chain of layers: running, training, and their files.
 *
 * A model file is a ModelHeader, then one LayerSpec per layer, then every parameter as raw floats.
 */
#include "../../../headers/core/models/Sequential.h"
#include "../../../headers/core/layers/Layers.h"
#include "../../../headers/image/LineImage.h"
#include "../../../AIHeader.h"
#include <fcntl.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// ============================================================================
// Forward and backward
// ============================================================================

Tensor* sequentialForward(SequentialModel *m, Tensor *in, Arena *scratch, int training) {
    for (int i = 0; in && i < m->numLayers; i++)
        in = m->layers[i].vtable->forward(&m->layers[i], in, scratch, training);
    return in;
}

int sequentialBackward(SequentialModel *m, Tensor *dOut, Arena *scratch) {
    for (int i = m->numLayers - 1; i >= 0; i--) {
        dOut = m->layers[i].vtable->backward(&m->layers[i], dOut, scratch, i > 0);
        if (!dOut) return -1;
    }
    return 0;
}

/** Softmax of one row of n scores. */
static void softmaxRow(const float *scores, float *probs, int n) {
    Tensor in = { .rows = n, .cols = 1, .data = (float*)scores };
    Tensor out = { .rows = n, .cols = 1, .data = probs };
    tensorSoftmax(&out, &in);
}

/**
 * Scores of one sample: column vector in, column vector out, as ModelInterface.h defines it. See
 * modelForward().
 */
static Tensor* seqForward(BaseModel *self, Tensor *input, Arena *scratch) {
    Tensor *row = arenaAlloc(scratch, sizeof(Tensor));
    if (!row) return NULL;
    *row = (Tensor){ .rows = 1, .cols = self->inputSize, .data = input->data };
    Tensor *scores = sequentialForward((SequentialModel*)self, row, scratch, 0);
    if (!scores) return NULL;
    scores->rows = self->outputSize;
    scores->cols = 1;
    return scores;
}

/**
 * Runs a batch forward and backward, with softmax and cross-entropy at the end. See modelAccumulateBatch().
 */
static int seqAccumulateBatch(BaseModel *self, float **samples, const int *labels, int batchSize,
                              float noiseLevel, Arena *scratch) {
    SequentialModel *m = (SequentialModel*)self;
    Tensor *in = tensorAlloc(scratch, batchSize, self->inputSize);
    if (!in) return -1;
    for (int s = 0; s < batchSize; s++) {
        float *row = in->data + (ptrdiff_t)s * in->cols;
        memcpy(row, samples[s], (size_t)in->cols * sizeof(float));
        if (noiseLevel <= 0.0f) continue;
        for (int i = 0; i < in->cols; i++)
            if ((float)rand() / (float)RAND_MAX < noiseLevel) row[i] = 1.0f - row[i];
    }

    Tensor *scores = sequentialForward(m, in, scratch, 1);
    Tensor *d = scores ? tensorAlloc(scratch, batchSize, self->outputSize) : NULL;
    if (!d) return -1;

    // Softmax with cross-entropy: d loss / d scores = probabilities - target
    for (int s = 0; s < batchSize; s++) {
        float *row = d->data + (ptrdiff_t)s * d->cols;
        softmaxRow(scores->data + (ptrdiff_t)s * d->cols, row, d->cols);
        row[labels[s]] -= 1.0f;
    }

    return sequentialBackward(m, d, scratch);
}

/** One step of the model's optimizer. See modelUpdateWeights(). */
static void seqUpdateWeights(BaseModel *self, float lr, int batchSize) {
    optimizerStep(&((SequentialModel*)self)->optimizer, lr, batchSize);
}

/** Most likely class of one sample. See modelPredict(). */
static int seqPredict(BaseModel *self, Tensor *input, Arena *scratch, float *outConfidence) {
    size_t start = scratch->used;
    int guess = -1;
    Tensor *scores = seqForward(self, input, scratch);
    Tensor *probs = scores ? tensorAlloc(scratch, scores->rows, 1) : NULL;
    if (probs) {
        tensorSoftmax(probs, scores);
        guess = 0;
        for (int i = 1; i < probs->rows; i++)
            if (probs->data[i] > probs->data[guess]) guess = i;
        if (outConfidence) *outConfidence = probs->data[guess];
    }
    scratch->used = start;
    return guess;
}

/** Cross-entropy of one output. See modelComputeLoss(). */
static float seqComputeLoss(BaseModel *self, Tensor *scores, int label, Arena *scratch) {
    (void)self;
    Tensor *probs = tensorAlloc(scratch, scores->rows, 1);
    if (!probs) return 0.0f;
    tensorSoftmax(probs, scores);
    return -logf(fmaxf(probs->data[label], 1e-7f));
}

// ============================================================================
// Model files
// ============================================================================
//
// ModelHeader, then one LayerSpec per layer, then every parameter as raw floats.

/** Writes the model file. See modelSaveBase(). */
static int seqSave(BaseModel *self, const char *filename) {
    SequentialModel *m = (SequentialModel*)self;
    // Written beside the old one, which stays until the new one is whole
    size_t room = strlen(filename) + 5;
    char *part = malloc(room);
    if (!part) return -1;
    snprintf(part, room, "%s.tmp", filename);
    int fd = open(part, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    FILE *f = fd >= 0 ? fdopen(fd, "wb") : NULL;
    if (!f) {
        if (fd >= 0) close(fd);
        fprintf(stderr, "Error: Could not open %s for writing\n", part);
        free(part);
        return -1;
    }

    ModelHeader header = {
        .magic = MODEL_MAGIC, .version = MODEL_FILE_VERSION, .type = self->type,
        .preprocess = self->preprocess, .numLayers = m->numLayers
    };
    memcpy(header.charMap, self->charMap, sizeof(header.charMap));

    int ok = fwrite(&header, sizeof(header), 1, f) == 1;
    for (int i = 0; ok && i < m->numLayers; i++) ok = fwrite(&m->layers[i].spec, sizeof(LayerSpec), 1, f) == 1;
    for (int i = 0; ok && i < m->numParams; i++) {
        size_t n = (size_t)m->params[i].value->rows * (size_t)m->params[i].value->cols;
        ok = fwrite(m->params[i].value->data, sizeof(float), n, f) == n;
    }
    if (fclose(f) != 0) ok = 0;
    if (ok && rename(part, filename) != 0) ok = 0;
    if (!ok) {
        fprintf(stderr, "Error: Could not write %s (disk full?)\n", filename);
        remove(part);
    }
    free(part);
    return ok ? 0 : -1;
}

/**
 * Reads and checks everything before the weights.
 * @param filename  Model file.
 * @param[out] header  Its header.
 * @param[out] specs  Its layers; needs room for SEQ_MAX_LAYERS.
 * @return The open file, at the first weight and to be closed by the caller, or NULL with a message.
 */
static FILE* openModelFile(const char *filename, ModelHeader *header, LayerSpec *specs) {
    FILE *f = fopen(filename, "rb");
    if (!f) { fprintf(stderr, "Error: Could not open %s\n", filename); return NULL; }

    if (fread(header, sizeof(*header), 1, f) != 1 || header->magic != MODEL_MAGIC ||
        (header->version != MODEL_FILE_VERSION && header->version != MODEL_FILE_SMALL)) {
        fprintf(stderr, "Error: %s is not a model of this miniAI version; train it again\n", filename);
    } else if (header->numLayers < 1 || header->numLayers > SEQ_MAX_LAYERS ||
               header->charMap[sizeof(header->charMap) - 1] != '\0' ||
               fread(specs, sizeof(LayerSpec), (size_t)header->numLayers, f) != (size_t)header->numLayers) {
        fprintf(stderr, "Error: %s is damaged\n", filename);
    } else {
        return f;
    }
    fclose(f);
    return NULL;
}

/**
 * Reads a matrix of 8 bit weights: the scale of each row, then the values.
 * @param[out] t  The matrix.
 * @param f  File, at the first scale.
 * @return Whether all could be read.
 */
static int readSmall(Tensor *t, FILE *f) {
    size_t rows = (size_t)t->rows, cols = (size_t)t->cols;
    float *scale = malloc(rows * sizeof(float));
    int8_t *row = malloc(cols);
    int ok = scale && row && fread(scale, sizeof(float), rows, f) == rows;
    for (size_t r = 0; ok && r < rows; r++) {
        ok = fread(row, 1, cols, f) == cols;
        for (size_t c = 0; ok && c < cols; c++) t->data[r * cols + c] = scale[r] * (float)row[c];
    }
    free(scale);
    free(row);
    return ok;
}

/**
 * Reads all the weights, checks that nothing follows them, and closes the file.
 * @param m  Model with the layers of the file.
 * @param f  File from openModelFile(). Closed in any case.
 * @param small  1 if its matrices have 8 bit weights.
 * @param filename  For the message.
 * @return 0 on success, -1 with a message if the file is damaged.
 */
static int readWeights(SequentialModel *m, FILE *f, int small, const char *filename) {
    int ok = 1;
    for (int i = 0; ok && i < m->numParams; i++) {
        Tensor *t = m->params[i].value;
        size_t n = (size_t)t->rows * (size_t)t->cols;
        ok = small && t->rows > 1 && t->cols > 1 ? readSmall(t, f) : fread(t->data, sizeof(float), n, f) == n;
    }
    ok = ok && fgetc(f) == EOF;
    fclose(f);
    if (!ok) fprintf(stderr, "Error: %s is damaged\n", filename);
    return ok ? 0 : -1;
}

/** Reads the weights of a file with the same layers. See modelLoadBase(). */
static int seqLoad(BaseModel *self, const char *filename) {
    SequentialModel *m = (SequentialModel*)self;
    ModelHeader header;
    LayerSpec specs[SEQ_MAX_LAYERS];
    FILE *f = openModelFile(filename, &header, specs);
    if (!f) return -1;

    int same = header.numLayers == m->numLayers;
    for (int i = 0; same && i < m->numLayers; i++) same = memcmp(&specs[i], &m->layers[i].spec, sizeof(LayerSpec)) == 0;
    if (!same) {
        fprintf(stderr, "Error: %s has a different architecture\n", filename);
        fclose(f);
        return -1;
    }
    return readWeights(m, f, header.version == MODEL_FILE_SMALL, filename);
}

/**
 * Whether a model has the shape its kind needs. A file can hold any layers, and what reads the scores counts on
 * one class for each character.
 */
static int fitsItsKind(const SequentialModel *m, const ModelHeader *header) {
    int isLine = header->type == MODEL_LINE;
    for (int i = 0; i < m->numLayers; i++) {
        int32_t kind = m->layers[i].spec.kind;
        int forLines = kind == LAYER_LINE_CONV || kind == LAYER_LINE_POOL || kind == LAYER_RESIDUAL;
        if (isLine ? !forLines && kind != LAYER_RELU && kind != LAYER_DROPOUT : forLines) return 0;
    }
    if (isLine) return m->base.inputSize == LINE_HEIGHT && (int)strlen(header->charMap) == m->base.outputSize - 1;
    return m->base.outputSize < (int)sizeof(header->charMap);
}

BaseModel* modelOpen(Arena *arena, const char *filename) {
    ModelHeader header;
    LayerSpec specs[SEQ_MAX_LAYERS];
    FILE *f = openModelFile(filename, &header, specs);
    if (!f) return NULL;

    BaseModel *model = sequentialCreate(arena, header.type, specs, header.numLayers);
    if (!model) { fclose(f); return NULL; }
    if (!fitsItsKind((SequentialModel*)model, &header)) {
        fprintf(stderr, "Error: %s has layers that miniAI cannot use\n", filename);
        fclose(f);
        return NULL;
    }
    model->preprocess = header.preprocess;
    memcpy(model->charMap, header.charMap, sizeof(model->charMap));
    return readWeights((SequentialModel*)model, f, header.version == MODEL_FILE_SMALL, filename) == 0 ? model : NULL;
}

// ============================================================================
// Info
// ============================================================================

/** Prints the layers and their parameters. See modelPrintSummary(). */
static void seqPrintSummary(BaseModel *self) {
    SequentialModel *m = (SequentialModel*)self;
    int total = 0;
    printf("%s: %d inputs, %d classes\n", modelTypeName(self->type), self->inputSize, self->outputSize);
    for (int i = 0; i < m->numLayers; i++) {
        Layer *layer = &m->layers[i];
        int count = 0;
        for (int p = 0; p < layer->numParams; p++) count += layer->params[p].value->rows * layer->params[p].value->cols;
        total += count;
        printf("  %-8s %5d -> %-5d", layer->vtable->name, layer->inputSize, layer->outputSize);
        if (count) printf("  %d parameters", count);
        printf("\n");
    }
    printf("  Total: %d parameters\n", total);
}

/** Name of the kind of model. See modelGetName(). */
static const char* seqGetName(BaseModel *self) { return modelTypeName(self->type); }
/** Kind of model. See modelGetType(). */
static ModelType seqGetType(BaseModel *self)   { return self->type; }

// ============================================================================
// Construction
// ============================================================================

/** Operations of every model. */
static const ModelVTable sequentialVTable = {
    .forward = seqForward,
    .accumulateBatch = seqAccumulateBatch,
    .updateWeights = seqUpdateWeights,
    .predict = seqPredict,
    .computeLoss = seqComputeLoss,
    .save = seqSave,
    .load = seqLoad,
    .printSummary = seqPrintSummary,
    .getName = seqGetName,
    .getType = seqGetType
};

BaseModel* sequentialCreate(Arena *arena, ModelType type, const LayerSpec *specs, int count) {
    SequentialModel *m = arenaAlloc(arena, sizeof(SequentialModel));
    if (!m || count < 1 || count > SEQ_MAX_LAYERS) return NULL;

    for (int i = 0; i < count; i++) {
        Layer *layer = &m->layers[i];
        if (layerInit(layer, specs[i], arena) != 0) {
            fprintf(stderr, "Error: Could not create layer %d\n", i + 1);
            return NULL;
        }
        if (i > 0 && layer->inputSize != m->layers[i - 1].outputSize) {
            fprintf(stderr, "Error: Layer %d takes %d inputs but layer %d gives %d\n",
                    i + 1, layer->inputSize, i, m->layers[i - 1].outputSize);
            return NULL;
        }
        if (i > 0 && layer->spec.kind == LAYER_HOG) {
            fprintf(stderr, "Error: HOG can only be the first layer\n");
            return NULL;
        }
        for (int p = 0; p < layer->numParams; p++) m->params[m->numParams++] = layer->params[p];
    }
    m->numLayers = count;
    m->base.vtable = &sequentialVTable;
    m->base.type = type;
    m->base.inputSize = m->layers[0].inputSize;
    m->base.outputSize = m->layers[count - 1].outputSize;

    if (optimizerInit(&m->optimizer, (OptimizerType)g_trainConfig.optimizer, m->params, m->numParams, arena) != 0) return NULL;
    return &m->base;
}
