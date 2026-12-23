#include "../../../headers/core/models/LineReader.h"
#include "../../../headers/core/Ctc.h"
#include "../../../headers/image/ImagePreprocess.h"
#include "../../../headers/image/LineImage.h"
#include "../../../headers/image/Page.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Two columns of the image become one column of scores. The three residual blocks see
// about 60 columns, some five letters, on either side.
BaseModel* createLineReader(Arena *arena) {
    enum { A = 24, B = 48, C = 64, WIDE = 192, H = LINE_HEIGHT, CLASSES = sizeof(CHARMAP_LINES) };
    const LayerSpec specs[] = {
        { LAYER_LINE_CONV, { 1, H, A, 3, 3 } },        { LAYER_RELU, { A * H } },
        { LAYER_LINE_POOL, { A, H, 2, 2 } },
        { LAYER_LINE_CONV, { A, H / 2, B, 3, 3 } },    { LAYER_RELU, { B * H / 2 } },
        { LAYER_LINE_POOL, { B, H / 2, 2, 1 } },
        { LAYER_LINE_CONV, { B, H / 4, C, 3, 3 } },    { LAYER_RELU, { C * H / 4 } },
        { LAYER_LINE_CONV, { C, H / 4, WIDE, H / 4, 1 } },
        { LAYER_RESIDUAL,  { WIDE, 5, 1 } },
        { LAYER_RESIDUAL,  { WIDE, 5, 2 } },
        { LAYER_RESIDUAL,  { WIDE, 5, 4 } },
        { LAYER_RELU, { WIDE } },
        { LAYER_LINE_CONV, { WIDE, 1, CLASSES, 1, 1 } },
    };
    BaseModel *m = sequentialCreate(arena, MODEL_LINE, specs, sizeof(specs) / sizeof(specs[0]));
    if (!m) return NULL;
    m->preprocess = LINE_PREPROCESS_VERSION;
    snprintf(m->charMap, sizeof(m->charMap), "%s", CHARMAP_LINES);
    return m;
}

Tensor* lineReaderForward(SequentialModel *m, const uint8_t *line, int width, Arena *scratch,
                          int training, int *columns) {
    Tensor *in = tensorAlloc(scratch, 1, LINE_HEIGHT * width);
    if (!in) return NULL;
    for (int i = 0; i < in->cols; i++) in->data[i] = line[i] / 255.0f;
    Tensor *scores = sequentialForward(m, in, scratch, training);
    if (scores) *columns = scores->cols / m->base.outputSize;
    return scores;
}

char* lineReaderRead(BaseModel *model, const uint8_t *line, int width, Arena *scratch, float **confidences) {
    int columns = 0;
    arenaReset(scratch);
    Tensor *scores = lineReaderForward((SequentialModel*)model, line, width, scratch, 0, &columns);
    if (!scores) return NULL;
    int *classes = malloc((size_t)columns * sizeof(int));
    char *text = malloc((size_t)columns + 1);
    float *sure = confidences ? malloc((size_t)columns * sizeof(float)) : NULL;
    if (!classes || !text || (confidences && !sure)) {
        free(classes); free(text); free(sure);
        return NULL;
    }
    int length = ctcRead(scores->data, model->outputSize, columns, classes, sure);
    for (int i = 0; i < length; i++) text[i] = model->charMap[classes[i]];
    text[length] = '\0';
    free(classes);
    if (confidences) *confidences = sure;
    return text;
}

char* lineReaderReadImage(BaseModel *model, RawImage *img, Arena *scratch, float **confidences) {
    int count = 0, length = 0, failed = 0;
    uint8_t *gray = convertToGrayscale(img);
    GlyphBox *lines = gray ? findTextLines(gray, img->width, img->height, &count) : NULL;
    char *all = calloc(1, 1);
    if (confidences) *confidences = NULL;

    for (int i = 0; lines && all && i < count; i++) {
        int rows = lines[i].y1 - lines[i].y0 + 1, width = 0;
        uint8_t *part = malloc((size_t)rows * (size_t)img->width);
        if (!part) { failed = 1; break; }
        memcpy(part, gray + (size_t)lines[i].y0 * img->width, (size_t)rows * (size_t)img->width);
        uint8_t *line = lineNormalize(part, img->width, rows, &width);
        free(part);
        if (!line) continue;   // nothing but paper

        float *sure = NULL;
        char *text = lineReaderRead(model, line, width, scratch, confidences ? &sure : NULL);
        free(line);
        if (!text) { failed = 1; break; }
        int added = (int)strlen(text), gap = length > 0;
        char *grown = added ? realloc(all, (size_t)(length + gap + added) + 1) : NULL;
        float *sureAll = added && confidences ? realloc(*confidences, (size_t)(length + gap + added) * sizeof(float)) : NULL;
        if (grown) all = grown;
        if (sureAll) *confidences = sureAll;
        if (added && (!grown || (confidences && !sureAll))) failed = 1;
        else if (added) {
            if (gap) all[length] = '\n';
            memcpy(all + length + gap, text, (size_t)added + 1);
            if (confidences) {
                if (gap) (*confidences)[length] = 0.0f;
                memcpy(*confidences + length + gap, sure, (size_t)added * sizeof(float));
            }
            length += gap + added;
        }
        free(text);
        free(sure);
        if (failed) break;
    }
    if (!gray || !lines || failed) { free(all); all = NULL; }
    free(gray);
    free(lines);
    return all;
}

char* lineReaderReadPhoto(BaseModel *model, const RawImage *img, Arena *scratch) {
    Page page;
    if (pageFromPhoto(img, &page) != 0) return NULL;
    int count = 0, failed = 0, row = -1;
    PageText *texts = pageFindText(&page, &count);
    pageFree(&page);
    size_t length = 0;
    char *all = texts ? calloc(1, 1) : NULL;
    for (int i = 0; all && !failed && i < count; i++) {
        int width = 0;
        uint8_t *line = lineNormalize(texts[i].gray, texts[i].width, texts[i].height, &width);
        if (!line) continue;
        char *text = lineReaderRead(model, line, width, scratch, NULL);
        free(line);
        size_t added = text ? strlen(text) : 0;
        char *grown = text ? realloc(all, length + added + 2) : NULL;
        if (!grown) failed = 1;
        else {
            all = grown;
            if (added) {
                if (length) all[length++] = texts[i].row == row ? ' ' : '\n';
                memcpy(all + length, text, added + 1);
                length += added;
                row = texts[i].row;
            }
        }
        free(text);
    }
    pageTextFree(texts, count);
    if (failed) { free(all); return NULL; }
    return all;
}
