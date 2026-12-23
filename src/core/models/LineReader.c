#include "../../../headers/core/models/LineReader.h"
#include "../../../headers/core/Ctc.h"
#include "../../../headers/image/ImagePreprocess.h"
#include "../../../headers/image/LineImage.h"
#include "../../../headers/image/ScreenText.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PIECE_MIN_CONFIDENCE 0.8f   // on average, for a piece of a page to be text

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

// Text being put together, with the confidence of each character if wanted
typedef struct {
    char *text;
    float *sure;
    int length, wantSure;
} Reading;

static int append(Reading *r, char separator, const char *text, const float *sure) {
    int added = (int)strlen(text), gap = r->length > 0;
    if (added == 0) return 0;
    char *grown = realloc(r->text, (size_t)(r->length + gap + added) + 1);
    if (!grown) return -1;
    r->text = grown;
    if (r->wantSure) {
        float *more = realloc(r->sure, (size_t)(r->length + gap + added) * sizeof(float));
        if (!more) return -1;
        r->sure = more;
        if (gap) more[r->length] = 0.0f;
        memcpy(more + r->length + gap, sure, (size_t)added * sizeof(float));
    }
    if (gap) grown[r->length] = separator;
    memcpy(grown + r->length + gap, text, (size_t)added + 1);
    r->length += gap + added;
    return 0;
}

// Pieces of a screenshot in reading order, or whole lines of an image without plain backgrounds
static TextPiece* findPieces(uint8_t *gray, int width, int height, int *count) {
    if (flattenBackgrounds(gray, width, height) == 0) return findTextPieces(gray, width, height, count);
    GlyphBox *lines = findTextLines(gray, width, height, count);
    TextPiece *pieces = lines ? malloc(((size_t)*count + 1) * sizeof(TextPiece)) : NULL;
    for (int i = 0; pieces && i < *count; i++) pieces[i] = (TextPiece){ lines[i], i };
    free(lines);
    return pieces;
}

char* lineReaderReadImage(BaseModel *model, RawImage *img, Arena *scratch, float **confidences) {
    int count = 0, last = -1, failed = 0;
    uint8_t *gray = convertToGrayscale(img);
    TextPiece *pieces = gray ? findPieces(gray, img->width, img->height, &count) : NULL;
    Reading all = { .text = calloc(1, 1), .wantSure = confidences != NULL };
    if (!pieces || !all.text) failed = 1;

    for (int i = 0; !failed && i < count; i++) {
        // Some paper around the letters
        GlyphBox b = pieces[i].box;
        b.x0 = b.x0 > 2 ? b.x0 - 2 : 0;
        b.y0 = b.y0 > 1 ? b.y0 - 1 : 0;
        b.x1 = b.x1 + 2 < img->width ? b.x1 + 2 : img->width - 1;
        b.y1 = b.y1 + 1 < img->height ? b.y1 + 1 : img->height - 1;
        int rows = b.y1 - b.y0 + 1, cols = b.x1 - b.x0 + 1, width = 0;
        uint8_t *part = malloc((size_t)rows * (size_t)cols);
        if (!part) { failed = 1; break; }
        for (int y = 0; y < rows; y++)
            memcpy(part + (size_t)y * cols, gray + (size_t)(b.y0 + y) * img->width + b.x0, (size_t)cols);
        uint8_t *line = lineNormalize(part, cols, rows, &width);
        free(part);
        if (!line) continue;   // nothing but paper

        float *sure = NULL, mean = 0.0f;
        char *text = lineReaderRead(model, line, width, scratch, &sure);
        free(line);
        if (!text) { failed = 1; break; }
        int length = (int)strlen(text);
        for (int k = 0; k < length; k++) mean += sure[k] / (float)length;
        // Bits of pictures look like no letter in particular
        if (count == 1 || mean >= PIECE_MIN_CONFIDENCE) {
            failed = append(&all, pieces[i].line == last ? ' ' : '\n', text, sure) != 0;
            last = pieces[i].line;
        }
        free(text);
        free(sure);
    }
    free(gray);
    free(pieces);
    if (failed) { free(all.text); free(all.sure); all.text = NULL; all.sure = NULL; }
    if (confidences) *confidences = all.sure;
    return all.text;
}
