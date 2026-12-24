/**
 * @file
 * @brief Files of labelled lines, and the training of the line reader.
 */
#include "../../headers/dataset/LineDataset.h"
#include "../../headers/dataset/Metrics.h"
#include "../../headers/core/Ctc.h"
#include "../../headers/image/LineImage.h"
#include "../../headers/utils/Utils.h"
#include "../../AIHeader.h"
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_SIDE 8192              ///< Largest width or height of a line in a file
#define WORKERS 16                 ///< Parts of a batch; fixed, so results do not depend on the thread count
#define MAX_TRAIN_WIDTH 1000       ///< Widest line trained on; wider ones add little and need much memory
/** Working memory of each worker. */
#define WORKER_SCRATCH ((size_t)224 * 1024 * 1024)

LineDataset* lineDatasetLoad(const char *filename) {
    FILE *f = fopen(filename, "rb");
    if (!f) { fprintf(stderr, "Error: Could not open %s (see tools/generateLines.py)\n", filename); return NULL; }
    char magic[4];
    int32_t count = 0;
    LineDataset *ds = calloc(1, sizeof(LineDataset));
    int ok = ds && fread(magic, 4, 1, f) == 1 && memcmp(magic, "LINE", 4) == 0 &&
             fread(&count, sizeof(count), 1, f) == 1 && count > 0 && count < 100000000;
    if (ok) ok = (ds->samples = calloc((size_t)count, sizeof(LineSample))) != NULL;

    // Read in blocks, then prepare each block in parallel
    enum { BLOCK = 4096 };
    uint8_t **raw = calloc(BLOCK, sizeof(uint8_t*));
    uint16_t (*sizes)[3] = calloc(BLOCK, sizeof(*sizes));
    ok = ok && raw && sizes;
    while (ok && ds->count < count) {
        int n = count - ds->count < BLOCK ? count - ds->count : BLOCK;
        LineSample *block = ds->samples + ds->count;
        for (int i = 0; ok && i < n; i++) {
            ok = fread(sizes[i], sizeof(sizes[i]), 1, f) == 1 && sizes[i][0] > 0 && sizes[i][1] > 0 &&
                 sizes[i][0] <= MAX_SIDE && sizes[i][1] <= MAX_SIDE;
            size_t pixels = (size_t)sizes[i][0] * sizes[i][1];
            if (ok) ok = (raw[i] = malloc(pixels)) && (block[i].text = calloc((size_t)sizes[i][2] + 1, 1));
            if (ok) ok = fread(block[i].text, 1, sizes[i][2], f) == sizes[i][2] && fread(raw[i], 1, pixels, f) == pixels;
        }
        ds->count += n;
        #pragma omp parallel for schedule(dynamic, 16) if (ok)
        for (int i = 0; i < n; i++) {
            if (ok) block[i].pixels = lineNormalize(raw[i], sizes[i][0], sizes[i][1], &block[i].width);
            free(raw[i]);
            raw[i] = NULL;
        }
    }
    free(raw);
    free(sizes);
    fclose(f);
    if (!ok) {
        fprintf(stderr, "Error: %s is damaged or does not fit in memory\n", filename);
        lineDatasetFree(ds);
        return NULL;
    }
    return ds;
}

void lineDatasetFree(LineDataset *ds) {
    if (!ds) return;
    for (int i = 0; ds->samples && i < ds->count; i++) {
        free(ds->samples[i].pixels);
        free(ds->samples[i].text);
    }
    free(ds->samples);
    free(ds);
}

// ---- Training ----

/**
 * A part of the training that runs on its own thread. Shares the weights of the model but has its own
 * gradients.
 */
typedef struct {
    Arena *memory, /**< Keeps the model */ *scratch;  ///< Reset for each line
    SequentialModel *model;  ///< Copy that points to the shared weights
    double loss;             ///< Sum over its lines, per character
    int lines, /**< Lines learned from */ failed;  ///< 1 if memory ran out
} Worker;

/**
 * Builds the copy of the model a worker uses.
 * @param[out] w  Worker; its arenas must be freed even after a failure.
 * @param master  Model whose weights are shared.
 * @return 0 on success, -1 on failure.
 */
static int workerInit(Worker *w, SequentialModel *master) {
    *w = (Worker){ .memory = arenaInit(MODEL_ARENA), .scratch = arenaInit(WORKER_SCRATCH) };
    if (!w->memory || !w->scratch) return -1;
    LayerSpec specs[SEQ_MAX_LAYERS];   // a model made larger with tools/growModel.py has other layers
    for (int i = 0; i < master->numLayers; i++) specs[i] = master->layers[i].spec;
    w->model = (SequentialModel*)sequentialCreate(w->memory, MODEL_LINE, specs, master->numLayers);
    if (!w->model || w->model->numParams != master->numParams) return -1;
    memcpy(w->model->base.charMap, master->base.charMap, sizeof(w->model->base.charMap));
    w->model->base.preprocess = master->base.preprocess;
    for (int i = 0; i < master->numLayers; i++)
        for (int p = 0; p < master->layers[i].numParams; p++)
            w->model->layers[i].params[p].value = master->layers[i].params[p].value;
    return 0;
}

/**
 * Finds the class of every character of a text.
 * @param text  Text, one byte per character.
 * @param charMap  Character of each class.
 * @param[out] classes  One entry per character.
 * @return The number of characters, or -1 if one is not in the map.
 */
static int textToClasses(const char *text, const char *charMap, int *classes) {
    int n = 0;
    for (; text[n]; n++) {
        const char *at = strchr(charMap, text[n]);
        if (!at) return -1;
        classes[n] = (int)(at - charMap);
    }
    return n;
}

/**
 * Adds the gradients and the loss of one line to a worker. Skips lines without ink, too wide, with unknown
 * characters or with more text than columns.
 */
static void learnLine(Worker *w, const LineSample *line) {
    int columns = 0, length = (int)strlen(line->text);
    if (!line->pixels || line->width > MAX_TRAIN_WIDTH) return;
    arenaReset(w->scratch);
    int *classes = arenaAlloc(w->scratch, ((size_t)length + 1) * sizeof(int));   // none for a picture without text
    if (!classes) { w->failed = 1; return; }
    if (textToClasses(line->text, w->model->base.charMap, classes) < 0) return;
    Tensor *scores = lineReaderForward(w->model, line->pixels, line->width, w->scratch, 1, &columns);
    Tensor *grad = scores ? tensorAlloc(w->scratch, 1, scores->cols) : NULL;
    if (!grad) { w->failed = 1; return; }
    float loss = ctcLoss(scores->data, w->model->base.outputSize, columns, classes, length, grad->data, w->scratch);
    if (loss < -1.0f) { w->failed = 1; return; }
    if (loss < 0.0f) return;   // more text than columns
    if (sequentialBackward(w->model, grad, w->scratch) != 0) { w->failed = 1; return; }
    w->loss += loss / (float)(length ? length : 1);
    w->lines++;
}

/**
 * Character error rate of the current weights over a set of lines.
 * @param workers  WORKERS workers; their scratch memory is used.
 * @param ds  Lines.
 * @return The rate in percent, or -1 on failure or if there is no text.
 */
static float errorRate(Worker *workers, const LineDataset *ds) {
    long edits = 0, chars = 0;
    int failed = 0;
    #pragma omp parallel for schedule(dynamic, 8) reduction(+:edits, chars, failed) num_threads(omp_get_max_threads() < WORKERS ? omp_get_max_threads() : WORKERS)
    for (int i = 0; i < ds->count; i++) {
        const LineSample *line = &ds->samples[i];
        Worker *w = &workers[omp_get_thread_num()];
        chars += (long)strlen(line->text);
        char *read = line->pixels ? lineReaderRead(&w->model->base, line->pixels, line->width, w->scratch, NULL) : NULL;
        if (!read && line->pixels) failed++;
        edits += read ? editDistance(line->text, read, 0) : (long)strlen(line->text);
        free(read);
    }
    return failed || !chars ? -1.0f : 100.0f * (float)edits / (float)chars;
}

float trainLineReader(BaseModel *base, const char *folder, int passes, const char *modelFile, int resumed) {
    SequentialModel *m = (SequentialModel*)base;
    char path[1024];
    float best = -1.0f;
    snprintf(path, sizeof(path), "%s/train.lines", folder);
    LineDataset *train = lineDatasetLoad(path);
    snprintf(path, sizeof(path), "%s/val.lines", folder);
    LineDataset *val = train ? lineDatasetLoad(path) : NULL;
    Worker workers[WORKERS] = {0};
    int *order = train ? malloc((size_t)train->count * sizeof(int)) : NULL, ok = val && order;
    for (int i = 0; ok && i < WORKERS; i++) ok = workerInit(&workers[i], m) == 0;
    if (!ok) goto cleanup;

    int batches = train->count / LINE_BATCH, check = batches < LINE_CHECK_STEPS ? batches : LINE_CHECK_STEPS;
    long steps = (long)batches * passes, step = 0;
    if (batches < 1) { fprintf(stderr, "Error: at least %d training lines are needed\n", LINE_BATCH); goto cleanup; }
    printf("Training on %d lines, watching %d; %ld steps of %d lines\n", train->count, val->count, steps, LINE_BATCH);
    int wide = 0;
    for (int i = 0; i < train->count; i++) { order[i] = i; wide += train->samples[i].width > MAX_TRAIN_WIDTH; }
    if (wide) printf("%d lines are too wide to learn from\n", wide);
    if (resumed) {   // the file holds these weights: only better ones may replace them
        best = errorRate(workers, val);
        if (best < 0.0f) { fprintf(stderr, "Error: Could not measure the model\n"); goto cleanup; }
        printf("Validation CER before training: %.2f%%\n", best);
    }

    double started = omp_get_wtime(), loss = 0.0;
    long lines = 0;
    for (int pass = 0; pass < passes; pass++) {
        shuffle(order, train->count);
        for (int b = 0; b < batches; b++) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int w = 0; w < WORKERS; w++)
                for (int i = w; i < LINE_BATCH; i += WORKERS)
                    learnLine(&workers[w], &train->samples[order[b * LINE_BATCH + i]]);

            int used = 0;
            for (int w = 0; w < WORKERS; w++) {
                if (workers[w].failed) { fprintf(stderr, "Error: a line needs more memory than there is\n"); goto cleanup; }
                loss += workers[w].loss;
                used += workers[w].lines;
                workers[w].loss = 0.0;
                workers[w].lines = 0;
            }
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < m->numParams; p++)
                for (int w = 0; w < WORKERS; w++) {
                    Tensor *sum = m->params[p].grad, *part = workers[w].model->params[p].grad;
                    size_t n = (size_t)sum->rows * (size_t)sum->cols;
                    for (size_t j = 0; j < n; j++) sum->data[j] += part->data[j];
                    memset(part->data, 0, n * sizeof(float));
                }
            lines += used;
            step++;
            // Warm up, then slow down along a half cosine
            float warm = step < LINE_WARMUP_STEPS ? (float)step / LINE_WARMUP_STEPS : 1.0f;
            float lr = LINE_LR * warm * (0.01f + 0.99f * 0.5f * (1.0f + cosf(3.14159265f * (float)step / (float)steps)));
            if (used) optimizerStep(&m->optimizer, lr, used);

            if (step % check && step != steps) continue;
            float cer = errorRate(workers, val);
            if (cer < 0.0f) { fprintf(stderr, "Error: Could not measure the model\n"); best = -1.0f; goto cleanup; }
            int improved = best < 0.0f || cer < best;
            printf("  Step %6ld/%ld | Loss: %.4f per character | Validation CER: %.2f%% | %.0f s%s\n", step, steps,
                   lines ? loss / (double)lines : 0.0, cer, omp_get_wtime() - started, improved ? "  (saved)" : "");
            fflush(stdout);
            loss = 0.0;
            lines = 0;
            if (improved) {
                best = cer;
                if (modelSaveBase(base, modelFile) != 0) { best = -1.0f; goto cleanup; }
            }
        }
    }

cleanup:
    for (int i = 0; i < WORKERS; i++) { arenaFree(workers[i].memory); arenaFree(workers[i].scratch); }
    free(order);
    lineDatasetFree(train);
    lineDatasetFree(val);
    return best;
}
