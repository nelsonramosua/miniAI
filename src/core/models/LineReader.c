#include "../../../headers/core/models/LineReader.h"
#include "../../../headers/core/Ctc.h"
#include "../../../headers/image/ImagePreprocess.h"
#include "../../../headers/image/LineImage.h"
#include "../../../headers/image/ScreenText.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PIECE_MIN_CONFIDENCE 0.88f   // on average, for a piece of a page to be text
#define MARK_MIN_CONFIDENCE 0.95f    // the same on photographs, which are full of marks
#define TRUSTED_LENGTH 40            // characters
#define SPACE_ADVANTAGE 2.0f          // added to its score: narrow spaces are missed more often than invented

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
    const char *space = strchr(model->charMap, ' ');
    for (int c = 0; space && c < columns; c++) scores->data[(space - model->charMap) * columns + c] += SPACE_ADVANTAGE;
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

// A piece of text as read
typedef struct {
    GlyphBox box;
    char *text;
    float *sure, mean;
    int kept;
} Candidate;

typedef struct {
    Candidate *items;
    int count, failed;
} Candidates;

static int areaOf(GlyphBox b) { return b.x1 < b.x0 || b.y1 < b.y0 ? 0 : (b.x1 - b.x0 + 1) * (b.y1 - b.y0 + 1); }

static int sharedArea(GlyphBox a, GlyphBox b) {
    GlyphBox both = { a.x0 > b.x0 ? a.x0 : b.x0, a.y0 > b.y0 ? a.y0 : b.y0, a.x1 < b.x1 ? a.x1 : b.x1, a.y1 < b.y1 ? a.y1 : b.y1 };
    return areaOf(both);
}

// Whether two boxes share most of the smaller one
static int cover(GlyphBox a, GlyphBox b) {
    return sharedArea(a, b) * 2 > (areaOf(a) < areaOf(b) ? areaOf(a) : areaOf(b));
}

// Long pieces that look like text are more to be trusted than a letter or two, or half the line
static float trust(const Candidate *c) {
    int length = (int)strlen(c->text);
    return c->mean * (float)(length < TRUSTED_LENGTH ? length + 2 : TRUSTED_LENGTH + 2);
}

// Reads one piece of a page that is dark on light
static void readPiece(BaseModel *model, const uint8_t *page, int width, int height, GlyphBox box, Arena *scratch, Candidates *all) {
    // Some paper around the letters
    GlyphBox b = { box.x0 > 2 ? box.x0 - 2 : 0, box.y0 > 1 ? box.y0 - 1 : 0,
                   box.x1 + 2 < width ? box.x1 + 2 : width - 1, box.y1 + 1 < height ? box.y1 + 1 : height - 1 };
    int rows = b.y1 - b.y0 + 1, cols = b.x1 - b.x0 + 1, lineWidth = 0;
    uint8_t *part = malloc((size_t)rows * (size_t)cols);
    Candidate *grown = realloc(all->items, (size_t)(all->count + 1) * sizeof(Candidate));
    if (grown) all->items = grown;
    if (!part || !grown) { free(part); all->failed = 1; return; }
    for (int y = 0; y < rows; y++)
        memcpy(part + (size_t)y * cols, page + (size_t)(b.y0 + y) * width + b.x0, (size_t)cols);
    uint8_t *line = lineNormalize(part, cols, rows, &lineWidth);
    free(part);
    if (!line) return;   // nothing but paper

    Candidate c = { .box = box };
    c.text = lineReaderRead(model, line, lineWidth, scratch, &c.sure);
    free(line);
    if (!c.text) { all->failed = 1; return; }
    int length = (int)strlen(c.text);
    for (int k = 0; k < length; k++) c.mean += c.sure[k] / (float)length;
    all->items[all->count++] = c;
}

// Text on plain backgrounds, or the lines of an image that has none
static void readPlain(BaseModel *model, uint8_t *gray, int width, int height, Arena *scratch, Candidates *all) {
    int count = 0;
    if (flattenBackgrounds(gray, width, height) == 0) {
        TextPiece *pieces = findTextPieces(gray, width, height, &count);
        if (!pieces) all->failed = 1;
        for (int i = 0; i < count && !all->failed; i++) readPiece(model, gray, width, height, pieces[i].box, scratch, all);
        free(pieces);
    } else {
        GlyphBox *lines = findTextLines(gray, width, height, &count);
        if (!lines) all->failed = 1;
        for (int i = 0; i < count && !all->failed; i++) readPiece(model, gray, width, height, lines[i], scratch, all);
        free(lines);
    }
}

// Light or dark text on photographs, where nothing was read with confidence before
static void readMarks(BaseModel *model, const uint8_t *gray, int width, int height, int light, Arena *scratch, Candidates *all) {
    int count = 0, before = all->count;
    uint8_t *marks = malloc((size_t)width * (size_t)height);
    TextPiece *pieces = marks && isolateMarks(gray, width, height, light, marks) == 0 ? findTextPieces(marks, width, height, &count) : NULL;
    if (!pieces) all->failed = 1;
    for (int i = 0; i < count && !all->failed; i++) {
        GlyphBox b = pieces[i].box;
        int known = b.x1 - b.x0 < 2 * (b.y1 - b.y0);   // a letter or two: too little to go by
        for (int k = 0; k < before && !known; k++)
            known = all->items[k].mean >= MARK_MIN_CONFIDENCE && sharedArea(b, all->items[k].box) * 5 > areaOf(b) * 4;
        if (known) continue;
        int n = all->count;
        readPiece(model, marks, width, height, b, scratch, all);
        if (all->count > n && all->items[n].mean < MARK_MIN_CONFIDENCE) all->items[n].mean = 0.0f;
    }
    free(pieces);
    free(marks);
}

// Keeps text, and where readings overlap the most trusted
static int choose(Candidates *all) {
    int kept = 0;
    for (;;) {
        int best = -1;
        for (int i = 0; i < all->count; i++) {
            Candidate *c = &all->items[i];
            if (c->kept || c->mean < PIECE_MIN_CONFIDENCE || (best >= 0 && trust(c) <= trust(&all->items[best]))) continue;
            best = i;
        }
        if (best < 0) return kept;
        all->items[best].kept = 1;
        kept++;
        for (int i = 0; i < all->count; i++)
            if (!all->items[i].kept && cover(all->items[i].box, all->items[best].box)) all->items[i].mean = 0.0f;
    }
}

char* lineReaderReadImage(BaseModel *model, RawImage *img, Arena *scratch, float **confidences) {
    int width = img->width, height = img->height, plain = 0, n = 0, last = -1;
    size_t total = (size_t)width * (size_t)height;
    Candidates all = {0};
    Reading page = { .text = calloc(1, 1), .wantSure = confidences != NULL };
    uint8_t *gray = convertToGrayscale(img), *flat = malloc(total);
    TextPiece *order = NULL;
    if (!gray || !flat || !page.text) all.failed = 1;
    if (!all.failed) {
        memcpy(flat, gray, total);
        readPlain(model, flat, width, height, scratch, &all);
        plain = all.count;
    }
    for (int light = 0; light < 2 && !all.failed; light++) readMarks(model, gray, width, height, light, scratch, &all);
    if (!all.failed && choose(&all) == 0 && plain == 1) all.items[0].kept = 1;   // an image of one line, hard to read

    if (!all.failed) order = malloc(((size_t)all.count + 1) * sizeof(TextPiece));
    if (!order) all.failed = 1;
    for (int i = 0; i < all.count && !all.failed; i++) if (all.items[i].kept) order[n++] = (TextPiece){ .box = all.items[i].box, .id = i };
    if (!all.failed && n > 0) all.failed = orderPieces(order, n, width, height) != 0;
    for (int i = 0; i < n && !all.failed; i++) {
        const Candidate *c = &all.items[order[i].id];
        all.failed = append(&page, order[i].line == last ? ' ' : '\n', c->text, c->sure) != 0;
        last = order[i].line;
    }

    for (int i = 0; i < all.count; i++) { free(all.items[i].text); free(all.items[i].sure); }
    free(all.items);
    free(order);
    free(gray);
    free(flat);
    if (all.failed) { free(page.text); free(page.sure); page.text = NULL; page.sure = NULL; }
    if (confidences) *confidences = page.sure;
    return page.text;
}
