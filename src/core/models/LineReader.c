/**
 * @file
 * @brief The line reader: its network, how a line is read, and how the text of a whole image or photograph is
 * found, read and put in order.
 */
#include "../../../headers/core/models/LineReader.h"
#include "../../../headers/core/Ctc.h"
#include "../../../headers/core/Language.h"
#include "../../../headers/core/Words.h"
#include "../../../headers/image/ImagePreprocess.h"
#include "../../../headers/image/LineImage.h"
#include "../../../headers/image/ScreenText.h"
#include "../../../headers/image/WordContext.h"
#include "../../../headers/utils/TextEncoding.h"
#include "../../../headers/image/Page.h"
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define PIECE_MIN_CONFIDENCE 0.88f   ///< Least mean confidence for a piece of a page to be text
#define MARK_MIN_CONFIDENCE 0.95f    ///< The same for light or dark marks on photographs, which are full of them
#define TRUSTED_LENGTH 40            ///< Characters beyond which longer pieces are trusted little more
#define LONGER 0.2f                  ///< What each character beyond them counts
#define PHOTO_MIN_CONFIDENCE 0.80f   ///< Least mean confidence on paper, for text followed along its line
#define PHOTO_FLAT_CONFIDENCE 0.9f   ///< The same for pieces found as on a screen
#define MOST_READERS 16               ///< threads that read lines at the same time
#define SURE_OF_SCREEN 0.993f        ///< mean confidence above which an image is not tried as a photograph
#define ENOUGH_TEXT 20.0f            ///< characters, to be sure that it is a screen
#define PHOTO_ADVANTAGE 1.0f         ///< how much more a photograph must give; tuned on receipts, books and web pages
#define SURE_OF_PHOTO 0.9f            ///< mean confidence below which a photograph is tried again as a faded one
#define SECOND_ADVANTAGE 1.2f         ///< how much more the second reading must give
#define WORDS_ON_SIDE 2.0f           ///< Fewer letters per word than this: the page may lie on its side
#define UPSIDE_DOWN 0.92f            ///< Letters less sure than this on average: the page may be upside down
#define TURN_ADVANTAGE 1.5f          ///< How much surer a page must be read turned than as it came
#define LONE_INK 60                   ///< of 255; fainter columns separate shapes
#define LONE_WIDTH 4                  ///< narrower ones may be specks
#define LONE_DOUBT 5.0f               ///< how far behind "nothing new" its character may score
#define SPACE_ADVANTAGE 2.0f          ///< added to its score: narrow spaces are missed more often than invented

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

void nameLoneShapes(float *scores, const BaseModel *model, const uint8_t *line, int width, int columns) {
    int blank = model->outputSize - 1;
    for (int x = 0, start = -1; x <= width; x++) {
        int ink = 0;
        for (int y = 0; x < width && y < LINE_HEIGHT && !ink; y++) ink = line[y * width + x] > LONE_INK;
        if (ink) { if (start < 0) start = x; continue; }
        if (start < 0) continue;
        int first = start / 2, last = (x - 1) / 2, wide = x - start, named = 0, at = -1;
        start = -1;
        if (wide < LONE_WIDTH) continue;
        float least = -LONE_DOUBT;
        for (int c = first > 0 ? first - 1 : 0; c <= last + 1 && c < columns && !named; c++)
            for (int k = 0; k < blank && !named; k++) named = model->charMap[k] != ' ' && scores[k * columns + c] > scores[blank * columns + c];
        for (int c = first; c <= last && c < columns && !named; c++)
            for (int k = 0; k < blank; k++) {
                float lead = scores[k * columns + c] - scores[blank * columns + c];
                if (model->charMap[k] != ' ' && lead > least) { least = lead; at = k * columns + c; }
            }
        if (at >= 0) {
            float top = scores[at];
            for (int k = 0; k <= blank; k++) top = scores[k * columns + at % columns] > top ? scores[k * columns + at % columns] : top;
            scores[at] = top + 0.01f;
        }
    }
}

char* lineReaderRead(BaseModel *model, const uint8_t *line, int width, Arena *scratch, float **confidences) {
    int columns = 0;
    arenaReset(scratch);
    Tensor *scores = lineReaderForward((SequentialModel*)model, line, width, scratch, 0, &columns);
    if (!scores) return NULL;
    int *classes = malloc((size_t)columns * sizeof(int));
    char *text = malloc((size_t)columns + 1);
    float *sure = malloc((size_t)columns * sizeof(float));
    int *start = malloc((size_t)columns * sizeof(int)), byLanguage = languageReady();
    if (!classes || !text || !sure || !start) {
        free(classes); free(text); free(sure); free(start);
        return NULL;
    }
    const char *space = strchr(model->charMap, ' ');
    for (int c = 0; space && c < columns; c++) scores->data[(space - model->charMap) * columns + c] += SPACE_ADVANTAGE;
    nameLoneShapes(scores->data, model, line, width, columns);
    int length = byLanguage ? languageRead(scores->data, model, columns, classes, sure, start) : -1;
    if (length < 0) {
        byLanguage = 0;
        length = ctcRead(scores->data, model->outputSize, columns, classes, sure);
    }
    for (int i = 0; i < length; i++) text[i] = model->charMap[classes[i]];
    text[length] = '\0';
    free(classes);
    fixLookalikes(text);
    int failed = wordsRepair(scores->data, model, columns, &text, &sure, byLanguage ? start : NULL);
    free(start);
    if (failed) { free(text); free(sure); return NULL; }
    if (confidences) *confidences = sure;
    else free(sure);
    return text;
}

/**
 * Adds text and its confidences to the end of a line.
 * @param[in,out] line  Line; its text and confidences may move.
 * @param separator  Put before the text, with confidence 0, unless the line is empty.
 * @param text  Text to add.
 * @param sure  One confidence per character.
 * @return 0 on success, -1 if out of memory; the line can still be freed.
 */
static int append(TextLine *line, char separator, const char *text, const float *sure) {
    size_t length = line->text ? strlen(line->text) : 0, added = strlen(text), gap = length > 0;
    char *grown = realloc(line->text, length + gap + added + 1);
    if (!grown) return -1;
    line->text = grown;
    float *more = realloc(line->confidence, (length + gap + added + 1) * sizeof(float));
    if (!more) return -1;
    line->confidence = more;
    if (gap) { grown[length] = separator; more[length] = 0.0f; }
    memcpy(grown + length + gap, text, added + 1);
    memcpy(more + length + gap, sure, added * sizeof(float));
    return 0;
}

/** A piece of text as read. */
typedef struct {
    GlyphBox box;  ///< Where it is on the page
    char *text;    ///< One byte per character, malloc'd
    float *sure, /**< One confidence per character, malloc'd */ mean;  ///< Mean confidence; 0 once it is given up
    int kept;      ///< 1 when choose() has taken it
} Candidate;

/** All the pieces read on a page. */
typedef struct {
    Candidate *items;  ///< The pieces, malloc'd
    int count, /**< How many there are */ failed;  ///< 1 if memory ran out
} Candidates;

/** Pixels in a box, 0 if it is empty. */
static int areaOf(GlyphBox b) { return b.x1 < b.x0 || b.y1 < b.y0 ? 0 : (b.x1 - b.x0 + 1) * (b.y1 - b.y0 + 1); }

/** Pixels that two boxes have in common. */
static int sharedArea(GlyphBox a, GlyphBox b) {
    GlyphBox both = { a.x0 > b.x0 ? a.x0 : b.x0, a.y0 > b.y0 ? a.y0 : b.y0, a.x1 < b.x1 ? a.x1 : b.x1, a.y1 < b.y1 ? a.y1 : b.y1 };
    return areaOf(both);
}

/** Whether two boxes share most of the smaller one. */
static int cover(GlyphBox a, GlyphBox b) {
    return sharedArea(a, b) * 2 > (areaOf(a) < areaOf(b) ? areaOf(a) : areaOf(b));
}

/**
 * How much a reading is to be trusted. Long pieces that look like text are more to be trusted than a letter
 * or two, or half the line.
 */
static float trust(const Candidate *c) {
    int length = (int)strlen(c->text);
    float more = length > TRUSTED_LENGTH ? LONGER * (float)(length - TRUSTED_LENGTH) : 0.0f;
    return powf(c->mean, 4.0f) * ((float)(length < TRUSTED_LENGTH ? length : TRUSTED_LENGTH) + 2.0f + more);
}

/** Pieces of text to read: places on a page, or images of their own. */
typedef struct {
    const uint8_t *page;      ///< Page, dark on light, or NULL to use `texts`
    int width;                ///< Of the page, in pixels
    int height;               ///< Of the page, in pixels
    const GlyphBox *boxes;    ///< The pieces on the page
    PageText *texts;          ///< Images of one piece each. Changed by reading
    int sloping;              ///< 1 if the lines on the page may slope a little
} Pieces;

/**
 * Reads an image of one line.
 * @param model  Line reader.
 * @param gray  Image [rows x cols], dark on light. Changed.
 * @param cols,rows  Its size.
 * @param scratch  Working memory.
 * @param[in,out] c  Its box is set; gets the text and how sure it is.
 * @return 1, 0 if there is nothing to read, or -1 on failure.
 */
static int readCrop(BaseModel *model, uint8_t *gray, int cols, int rows, Arena *scratch, Candidate *c) {
    int lineWidth = 0;
    uint8_t *line = lineNormalize(gray, cols, rows, &lineWidth);
    if (!line) return 0;   // nothing but paper
    c->text = lineReaderRead(model, line, lineWidth, scratch, &c->sure);
    free(line);
    if (!c->text) return -1;
    int length = (int)strlen(c->text);
    if ((int)strspn(c->text, " ") == length) {   // no letters
        free(c->text);
        free(c->sure);
        return 0;
    }
    for (int k = 0; k < length; k++) c->mean += c->sure[k] / (float)length;
    return 1;
}

/** Reads piece `i`, with some paper around it. Takes and returns the same as readCrop(). */
static int readPiece(BaseModel *model, const Pieces *p, int i, Arena *scratch, Candidate *c) {
    if (!p->page) {
        c->box = p->texts[i].box;
        return readCrop(model, p->texts[i].gray, p->texts[i].width, p->texts[i].height, scratch, c);
    }
    GlyphBox box = c->box = p->boxes[i];
    GlyphBox b = { box.x0 > 2 ? box.x0 - 2 : 0, box.y0 > 1 ? box.y0 - 1 : 0,
                   box.x1 + 2 < p->width ? box.x1 + 2 : p->width - 1, box.y1 + 1 < p->height ? box.y1 + 1 : p->height - 1 };
    int rows = b.y1 - b.y0 + 1, cols = b.x1 - b.x0 + 1;
    uint8_t *part = malloc((size_t)rows * (size_t)cols);
    if (!part) return -1;
    for (int y = 0; y < rows; y++)
        memcpy(part + (ptrdiff_t)y * cols, p->page + (ptrdiff_t)(b.y0 + y) * p->width + b.x0, (size_t)cols);
    int found = p->sloping && levelLine(part, cols, rows) != 0 ? -1 : readCrop(model, part, cols, rows, scratch, c);
    free(part);
    return found;
}

/**
 * Reads pieces, several at the same time, and adds them in their order. Each thread has its own copy of the
 * layers, since they keep what they last saw; the copies share the weights.
 * @param model  Line reader.
 * @param p  The pieces.
 * @param count  How many there are.
 * @param scratch  Working memory of the first thread; the others get as much of their own.
 * @param[in,out] all  Gets the readings. Sets `failed` on failure.
 */
static void readPieces(BaseModel *model, const Pieces *p, int count, Arena *scratch, Candidates *all) {
    if (count < 1 || all->failed) return;
    Candidate *grown = realloc(all->items, (size_t)(all->count + count) * sizeof(Candidate));
    if (grown) all->items = grown;
    Candidate *read = calloc((size_t)count, sizeof(Candidate));
    signed char *found = calloc((size_t)count, 1);
    if (!grown || !read || !found) { free(read); free(found); all->failed = 1; return; }
    int next = 0;
#ifdef _OPENMP
    int threads = omp_get_max_threads() < count ? omp_get_max_threads() : count;
    #pragma omp parallel num_threads(threads < MOST_READERS ? threads : MOST_READERS)
#endif
    {
        SequentialModel own = *(SequentialModel*)model;
        Arena *memory = scratch;
#ifdef _OPENMP
        if (omp_get_thread_num() > 0) memory = arenaInit(scratch->capacity);
#endif
        while (memory) {   // without memory the others read the more
            int i;
#ifdef _OPENMP
            #pragma omp atomic capture
#endif
            i = next++;
            if (i >= count) break;
            found[i] = (signed char)readPiece(&own.base, p, i, memory, &read[i]);
        }
        if (memory != scratch) arenaFree(memory);
    }
    for (int i = 0; i < count; i++) {
        if (found[i] < 0) all->failed = 1;
        if (found[i] > 0) all->items[all->count++] = read[i];
    }
    free(read);
    free(found);
}

/** The places of pieces, malloc'd, or NULL if out of memory. */
static GlyphBox* boxesOf(const TextPiece *pieces, int count) {
    GlyphBox *boxes = malloc(((size_t)count + 1) * sizeof(GlyphBox));
    for (int i = 0; boxes && i < count; i++) boxes[i] = pieces[i].box;
    return boxes;
}

/**
 * Reads text on plain backgrounds, or the lines of an image that has none.
 * @param model  Line reader.
 * @param gray  Image [height x width]. Changed: its backgrounds are flattened.
 * @param width,height  Its size.
 * @param scratch  Working memory.
 * @param[in,out] all  Pieces; `failed` is set if memory runs out.
 */
static void readPlain(BaseModel *model, uint8_t *gray, int width, int height, Arena *scratch, Candidates *all) {
    int count = 0;
    if (flattenBackgrounds(gray, width, height) == 0) {
        TextPiece *pieces = findTextPieces(gray, width, height, &count);
        GlyphBox *boxes = pieces ? boxesOf(pieces, count) : NULL;
        if (!boxes) all->failed = 1;
        readPieces(model, &(Pieces){ .page = gray, .width = width, .height = height, .boxes = boxes }, count, scratch, all);
        free(boxes);
        free(pieces);
    } else {
        GlyphBox *lines = findTextLines(gray, width, height, &count);
        if (!lines) all->failed = 1;
        readPieces(model, &(Pieces){ .page = gray, .width = width, .height = height, .boxes = lines }, count, scratch, all);
        free(lines);
    }
}

/**
 * Reads light or dark text on photographs, where nothing was read with confidence before.
 * @param model  Line reader.
 * @param gray  Image [height x width]; not changed.
 * @param width,height  Its size.
 * @param light  1 for light text, 0 for dark.
 * @param scratch  Working memory.
 * @param[in,out] all  Pieces; `failed` is set if memory runs out.
 */
static void readMarks(BaseModel *model, const uint8_t *gray, int width, int height, int light, Arena *scratch, Candidates *all) {
    int count = 0, before = all->count;
    uint8_t *marks = malloc((size_t)width * (size_t)height);
    TextPiece *pieces = marks && isolateMarks(gray, width, height, light, marks) == 0 ? findTextPieces(marks, width, height, &count) : NULL;
    GlyphBox *boxes = pieces ? boxesOf(pieces, count) : NULL;   // those to read are moved to the front
    int news = 0;
    if (!boxes) all->failed = 1;
    for (int i = 0; i < count && !all->failed; i++) {
        GlyphBox b = pieces[i].box;
        int known = b.x1 - b.x0 < 2 * (b.y1 - b.y0);   // a letter or two: too little to go by
        for (int k = 0; k < before && !known; k++)
            known = all->items[k].mean >= MARK_MIN_CONFIDENCE && sharedArea(b, all->items[k].box) * 5 > areaOf(b) * 4;
        if (!known) boxes[news++] = b;
    }
    readPieces(model, &(Pieces){ .page = marks, .width = width, .height = height, .boxes = boxes }, news, scratch, all);
    for (int i = before; i < all->count; i++)
        if (all->items[i].mean < MARK_MIN_CONFIDENCE) all->items[i].mean = 0.0f;
    free(boxes);
    free(pieces);
    free(marks);
}

/**
 * Keeps text, and where readings overlap the most trusted.
 * @param[in,out] all  Pieces; those taken are marked as kept.
 * @param least  Least mean confidence of text.
 * @return How many were kept.
 */
static int choose(Candidates *all, float least) {
    int kept = 0;
    for (;;) {
        int best = -1;
        for (int i = 0; i < all->count; i++) {
            Candidate *c = &all->items[i];
            if (c->kept || c->mean < least || (best >= 0 && trust(c) <= trust(&all->items[best]))) continue;
            best = i;
        }
        if (best < 0) return kept;
        all->items[best].kept = 1;
        kept++;
        for (int i = 0; i < all->count; i++)
            if (!all->items[i].kept && cover(all->items[i].box, all->items[best].box)) all->items[i].mean = 0.0f;
    }
}

/**
 * Turns the readings of a page into lines in reading order, and frees them.
 * @param all  Pieces; the kept ones are used, all are freed.
 * @param width,height  Size of the page.
 * @param[out] count  Number of lines.
 * @return A malloc'd array, to free with textLinesFree(), or NULL on failure.
 */
static TextLine* composeLines(Candidates *all, int width, int height, int *count) {
    int n = 0;
    TextPiece *order = NULL;
    TextLine *lines = NULL;
    *count = 0;
    if (!all->failed) {
        order = malloc(((size_t)all->count + 1) * sizeof(TextPiece));
        lines = calloc((size_t)all->count + 1, sizeof(TextLine));
    }
    if (!order || !lines) all->failed = 1;
    for (int i = 0; i < all->count && !all->failed; i++)
        if (all->items[i].kept && all->items[i].text[0]) order[n++] = (TextPiece){ .box = all->items[i].box, .id = i };
    if (!all->failed && n > 0) all->failed = orderPieces(order, n, width, height) != 0;
    for (int i = 0; i < n && !all->failed; i++) {
        const Candidate *c = &all->items[order[i].id];
        if (i == 0 || order[i].line != order[i - 1].line) lines[(*count)++].box = c->box;
        TextLine *line = &lines[*count - 1];
        if (c->box.x0 < line->box.x0) line->box.x0 = c->box.x0;
        if (c->box.y0 < line->box.y0) line->box.y0 = c->box.y0;
        if (c->box.x1 > line->box.x1) line->box.x1 = c->box.x1;
        if (c->box.y1 > line->box.y1) line->box.y1 = c->box.y1;
        GlyphBox *parts = realloc(line->parts, (size_t)(line->partCount + 1) * sizeof(GlyphBox));
        if (!parts) { all->failed = 1; break; }
        line->parts = parts;
        int *starts = realloc(line->starts, (size_t)(line->partCount + 1) * sizeof(int));
        if (!starts) { all->failed = 1; break; }
        line->starts = starts;
        line->parts[line->partCount] = c->box;
        all->failed = append(line, ' ', c->text, c->sure) != 0;
        if (!all->failed) line->starts[line->partCount++] = (int)(strlen(line->text) - strlen(c->text));
    }
    for (int i = 0; i < all->count; i++) { free(all->items[i].text); free(all->items[i].sure); }
    free(all->items);
    free(order);
    if (all->failed) { textLinesFree(lines, *count); *count = 0; return NULL; }
    return lines;
}

TextLine* lineReaderReadLines(BaseModel *model, const RawImage *img, Arena *scratch, int *count) {
    int width = img->width, height = img->height, plain = 0;
    size_t total = (size_t)width * (size_t)height;
    Candidates all = {0};
    uint8_t *gray = convertToGrayscale(img), *flat = malloc(total);
    if (!gray || !flat) all.failed = 1;
    if (!all.failed) {
        memcpy(flat, gray, total);
        readPlain(model, flat, width, height, scratch, &all);
        plain = all.count;
    }
    for (int light = 0; light < 2 && !all.failed; light++) readMarks(model, gray, width, height, light, scratch, &all);
    if (!all.failed && choose(&all, PIECE_MIN_CONFIDENCE) == 0 && plain == 1) all.items[0].kept = 1;   // an image of one line, hard to read
    free(gray);
    free(flat);
    return composeLines(&all, width, height, count);
}

void textLinesFree(TextLine *lines, int count) {
    for (int i = 0; lines && i < count; i++) { free(lines[i].text); free(lines[i].confidence); free(lines[i].parts); free(lines[i].starts); free(lines[i].edges); }
    free(lines);
}

/**
 * @var Writer::text
 * malloc'd
 * @var Writer::used
 * Bytes written, without the zero
 * @var Writer::size
 * Bytes allocated
 * @var Writer::failed
 * 1 if memory ran out
 */
/** Text that grows as it is written; after a failure nothing more is added. */
typedef struct { char *text; size_t used, size; int failed; } Writer;

/** Adds text to a Writer, formatted as by printf(). */
static void add(Writer *w, const char *format, ...) {
    va_list args;
    va_start(args, format);
    int length = w->failed ? -1 : vsnprintf(NULL, 0, format, args);
    va_end(args);
    if (length < 0) { w->failed = 1; return; }
    size_t needed = w->used + (size_t)length + 1;
    if (needed > w->size) {
        char *grown = realloc(w->text, needed * 2);
        if (!grown) { w->failed = 1; return; }
        w->text = grown;
        w->size = needed * 2;
    }
    va_start(args, format);
    vsnprintf(w->text + w->used, w->size - w->used, format, args);
    va_end(args);
    w->used = needed - 1;
}

char* textLinesToJson(const TextLine *lines, int count, int width, int height) {
    Writer w = {0};
    add(&w, "{\"width\": %d, \"height\": %d, \"lines\": [", width, height);
    for (int i = 0; i < count && !w.failed; i++) {
        GlyphBox b = lines[i].box;
        int letters = 0;
        float sum = 0.0f;
        for (int k = 0; lines[i].text[k]; k++) if (lines[i].text[k] != ' ') { sum += lines[i].confidence[k]; letters++; }
        char *text = textToJson(lines[i].text);
        if (!text) { w.failed = 1; break; }
        add(&w, "%s\n  {\"text\": %s, \"x\": %d, \"y\": %d, \"width\": %d, \"height\": %d, \"confidence\": %.3f, \"parts\": [",
            i ? "," : "", text, b.x0, b.y0, b.x1 - b.x0 + 1, b.y1 - b.y0 + 1, letters ? sum / (float)letters : 0.0f);
        free(text);
        for (int k = 0; k < lines[i].partCount; k++) {
            GlyphBox p = lines[i].parts[k];
            add(&w, "%s[%d, %d, %d, %d]", k ? ", " : "", p.x0, p.y0, p.x1 - p.x0 + 1, p.y1 - p.y0 + 1);
        }
        add(&w, "]");
        for (int k = 0; lines[i].edges && k < lines[i].partCount; k++) {
            const TextEdges *e = &lines[i].edges[k];
            add(&w, "%s", k ? "], [" : ", \"edges\": [[");
            for (int n = 0; n < EDGE_POINTS; n++)
                add(&w, "%s[%.0f, %.0f, %.0f, %.0f]", n ? ", " : "",
                    (double)e->x[n], (double)e->top[n], (double)e->lowerX[n], (double)e->bottom[n]);
        }
        add(&w, "%s", lines[i].edges ? "]]}" : "}");
    }
    add(&w, "%s]}", count ? "\n" : "");
    if (w.failed) { free(w.text); return NULL; }
    return w.text;
}

char* textLinesToText(const TextLine *lines, int count, float **confidences) {
    int failed = 0;
    TextLine page = { .text = calloc(1, 1) };
    if (!page.text) return NULL;
    for (int i = 0; i < count && !failed; i++) failed = append(&page, '\n', lines[i].text, lines[i].confidence) != 0;
    if (failed) { free(page.text); free(page.confidence); page.text = NULL; page.confidence = NULL; }
    if (confidences) *confidences = page.confidence;
    else free(page.confidence);
    return page.text;
}

char* lineReaderReadImage(BaseModel *model, RawImage *img, Arena *scratch, float **confidences) {
    int count = 0;
    if (confidences) *confidences = NULL;
    TextLine *lines = lineReaderReadLines(model, img, scratch, &count);
    char *text = lines ? textLinesToText(lines, count, confidences) : NULL;
    textLinesFree(lines, count);
    return text;
}

/**
 * Finds the edges of each part on the photograph, and turns its places from page to photograph.
 * @param[in,out] line  Line with places on the page.
 * @param page  The page.
 * @param texts,count  Texts found on it, which know how they bend.
 * @param width,height  Size of the photograph.
 * @return 0 on success, -1 if out of memory.
 */
static int placeOnPhoto(TextLine *line, const Page *page, const PageText *texts, int count, int width, int height) {
    line->edges = calloc((size_t)line->partCount, sizeof(TextEdges));
    if (!line->edges) return -1;
    GlyphBox whole = { width - 1, height - 1, 0, 0 };
    for (int p = 0; p < line->partCount; p++) {
        GlyphBox *part = &line->parts[p], box = { width - 1, height - 1, 0, 0 };
        TextEdges *e = &line->edges[p];
        PageText flat = { .box = *part, .top = (float)part->y0, .bottom = (float)part->y1 };
        for (int i = 0; i < count; i++)   // followed as it bends, if it was read that way
            if (memcmp(&texts[i].box, part, sizeof(GlyphBox)) == 0) flat = texts[i];
        for (int k = 0; k < EDGE_POINTS; k++) {
            float u = 2.0f * (float)k / (EDGE_POINTS - 1) - 1.0f, shift = flat.slope * u + flat.bend * u * u;
            float x = ((float)(part->x0 + part->x1) + u * (float)(part->x1 - part->x0)) / 2.0f;
            pageToPhoto(page, x, flat.top + shift, &e->x[k], &e->top[k]);
            pageToPhoto(page, x, flat.bottom + shift, &e->lowerX[k], &e->bottom[k]);
            box.x0 = (int)fmaxf(0.0f, fminf((float)box.x0, fminf(e->x[k], e->lowerX[k])));
            box.y0 = (int)fmaxf(0.0f, fminf((float)box.y0, fminf(e->top[k], e->bottom[k])));
            box.x1 = (int)fminf((float)width - 1, fmaxf((float)box.x1, fmaxf(e->x[k], e->lowerX[k])));
            box.y1 = (int)fminf((float)height - 1, fmaxf((float)box.y1, fmaxf(e->top[k], e->bottom[k])));
        }
        *part = box;
        if (box.x0 < whole.x0) whole.x0 = box.x0;
        if (box.y0 < whole.y0) whole.y0 = box.y0;
        if (box.x1 > whole.x1) whole.x1 = box.x1;
        if (box.y1 > whole.y1) whole.y1 = box.y1;
    }
    line->box = whole;
    return 0;
}

/**
 * How much was read, counting doubtful lines for less. Also gives the mean confidence.
 * @param lines,count  Lines.
 * @param[out] mean  Mean confidence of all characters, gaps between pieces as 0; 0 if there are none.
 * @return Characters, each line weighted by the 8th power of its mean confidence.
 */
static float surelyRead(const TextLine *lines, int count, float *mean) {
    float total = 0.0f, sure = 0.0f;
    int letters = 0;
    for (int i = 0; i < count; i++) {
        float sum = 0.0f;
        int length = 0;
        for (; lines[i].text[length]; length++) sum += lines[i].confidence[length];
        total += sum;
        letters += length;
        if (length) sure += (float)length * powf(sum / (float)length, 8.0f);
    }
    *mean = letters ? total / (float)letters : 0.0f;
    return sure;
}

/**
 * Reads a photographed sheet once.
 * @param model  Line reader.
 * @param img  Photograph.
 * @param faded  1 to treat it as hard to read, see pageFromPhoto().
 * @param scratch  Working memory.
 * @param[out] count  Number of lines.
 * @return Lines with places on the photograph, to free with textLinesFree(), or NULL on failure.
 */
static TextLine* readSheet(BaseModel *model, const RawImage *img, int faded, Arena *scratch, int *count) {
    Page page;
    *count = 0;
    if (pageFromPhoto(img, faded, &page) != 0) return NULL;
    int found = 0, pieces = 0, width = page.width, height = page.height;
    Candidates all = {0};
    // Lines followed as they bend, and pieces of text as on a screen: each finds what the other misses
    TextPiece *flat = findTextPieces(page.gray, width, height, &pieces);
    GlyphBox *boxes = flat ? boxesOf(flat, pieces) : NULL;
    if (!boxes) all.failed = 1;
    readPieces(model, &(Pieces){ .page = page.gray, .width = width, .height = height, .boxes = boxes, .sloping = 1 }, pieces, scratch, &all);
    free(boxes);
    free(flat);
    for (int i = 0; i < all.count; i++) if (all.items[i].mean < PHOTO_FLAT_CONFIDENCE) all.items[i].mean = 0.0f;
    PageText *texts = pageFindText(&page, &found);
    if (!texts) all.failed = 1;
    readPieces(model, &(Pieces){ .texts = texts }, found, scratch, &all);

    if (!all.failed) choose(&all, PHOTO_MIN_CONFIDENCE);
    TextLine *lines = composeLines(&all, width, height, count);
    int failed = 0;
    for (int i = 0; lines && i < *count && !failed; i++) failed = placeOnPhoto(&lines[i], &page, texts, found, img->width, img->height) != 0;
    if (failed) { textLinesFree(lines, *count); lines = NULL; *count = 0; }
    pageTextFree(texts, found);
    pageFree(&page);
    return lines;
}

/** As lineReaderReadPhoto(), but only in the direction the image has. */
static TextLine* readPhoto(BaseModel *model, const RawImage *img, Arena *scratch, int *count) {
    float mean, ignored;
    TextLine *lines = readSheet(model, img, 0, scratch, count);
    if (!lines) return NULL;
    float read = surelyRead(lines, *count, &mean);
    if (mean >= SURE_OF_PHOTO && read >= ENOUGH_TEXT) return lines;
    int found = 0;
    TextLine *second = readSheet(model, img, 1, scratch, &found);
    if (!second) return lines;
    int better = surelyRead(second, found, &ignored) > fmaxf(read, 0.5f) * SECOND_ADVANTAGE;
    textLinesFree(better ? lines : second, better ? *count : found);
    if (better) *count = found;
    return better ? second : lines;
}

/**
 * Mean confidence of the letters. Unlike in surelyRead(), the gaps between pieces do not count: a table has many
 * of them, but that makes it no photograph.
 */
static float meanOfLetters(const TextLine *lines, int count) {
    float sum = 0.0f;
    int letters = 0;
    for (int i = 0; i < count; i++)
        for (int k = 0; lines[i].text[k]; k++)
            if (lines[i].text[k] != ' ') { sum += lines[i].confidence[k]; letters++; }
    return letters ? sum / (float)letters : 0.0f;
}

/** As lineReaderReadAny(), but only in the direction the image has. */
static TextLine* readAny(BaseModel *model, const RawImage *img, Arena *scratch, int *count) {
    float ignored;
    TextLine *lines = lineReaderReadLines(model, img, scratch, count);
    if (!lines) return NULL;
    float screen = surelyRead(lines, *count, &ignored);
    if (meanOfLetters(lines, *count) >= SURE_OF_SCREEN && screen >= ENOUGH_TEXT) return lines;
    int found = 0;
    TextLine *photo = readPhoto(model, img, scratch, &found);
    if (!photo) return lines;   // still a reading
    int better = surelyRead(photo, found, &ignored) > screen * PHOTO_ADVANTAGE;
    textLinesFree(better ? lines : photo, better ? *count : found);
    if (better) *count = found;
    return better ? photo : lines;
}

/** Letters per word. Pages that lie on their side fall apart into single letters. */
static float lettersPerWord(const TextLine *lines, int count) {
    int letters = 0, words = 0;
    for (int i = 0; i < count; i++)
        for (const char *c = lines[i].text; *c; c++)
            if (*c != ' ') { letters++; words += c == lines[i].text || c[-1] == ' '; }
    return words ? (float)letters / (float)words : 0.0f;
}

/** Where a point of a turned image is on the image as it came, of width x height. See imageOriented(). */
static void turnBack(float *x, float *y, int orientation, int width, int height) {
    float u = *x, v = *y;
    if (orientation == 3) { *x = (float)(width - 1) - u; *y = (float)(height - 1) - v; }
    else if (orientation == 6) { *x = v; *y = (float)(height - 1) - u; }
    else { *x = (float)(width - 1) - v; *y = u; }
}

/** As turnBack(), for a box. */
static GlyphBox boxBack(GlyphBox b, int orientation, int width, int height) {
    float x0 = (float)b.x0, y0 = (float)b.y0, x1 = (float)b.x1, y1 = (float)b.y1;
    turnBack(&x0, &y0, orientation, width, height);
    turnBack(&x1, &y1, orientation, width, height);
    return (GlyphBox){ .x0 = (int)fminf(x0, x1), .y0 = (int)fminf(y0, y1), .x1 = (int)fmaxf(x0, x1), .y1 = (int)fmaxf(y0, y1) };
}

/** Reads an image one way, such as readAny(). */
typedef TextLine* (*Reading)(BaseModel *model, const RawImage *img, Arena *scratch, int *count);

/**
 * Reads an image and, if the result looks like that of a page upside down or on its side, turns it and keeps the
 * surest reading.
 * @param read  How to read it.
 * @param model  Line reader.
 * @param img  Image; stays with the caller.
 * @param scratch  Working memory.
 * @param[out] count  Number of lines.
 * @return Lines with places on the image as it came, to free with textLinesFree(), or NULL on failure.
 */
static TextLine* readUpright(Reading read, BaseModel *model, const RawImage *img, Arena *scratch, int *count) {
    float ignored;
    TextLine *lines = read(model, img, scratch, count);
    if (!lines) return NULL;
    int side = lettersPerWord(lines, *count) < WORDS_ON_SIDE, over = meanOfLetters(lines, *count) < UPSIDE_DOWN;
    float least = fmaxf(surelyRead(lines, *count, &ignored) * TURN_ADVANTAGE, ENOUGH_TEXT);
    for (int k = 0; k < 3; k++) {
        int orientation = (int[]){ 6, 8, 3 }[k], found = 0;
        if (!(orientation == 3 ? over : side)) continue;
        RawImage *turned = imageOriented(img, orientation);
        TextLine *other = turned ? read(model, turned, scratch, &found) : NULL;
        imageFree(turned);
        if (!other) continue;   // the first reading remains
        float sure = surelyRead(other, found, &ignored);
        if (sure < least) { textLinesFree(other, found); continue; }
        for (int i = 0; i < found; i++) {
            other[i].box = boxBack(other[i].box, orientation, img->width, img->height);
            for (int p = 0; p < other[i].partCount; p++) {
                other[i].parts[p] = boxBack(other[i].parts[p], orientation, img->width, img->height);
                for (int e = 0; other[i].edges && e < EDGE_POINTS; e++) {
                    turnBack(&other[i].edges[p].x[e], &other[i].edges[p].top[e], orientation, img->width, img->height);
                    turnBack(&other[i].edges[p].lowerX[e], &other[i].edges[p].bottom[e], orientation, img->width, img->height);
                }
            }
        }
        textLinesFree(lines, *count);
        lines = other;
        *count = found;
        least = sure;
        if (meanOfLetters(lines, *count) >= UPSIDE_DOWN) break;   // no need to try the other ways
    }
    return lines;
}

TextLine* lineReaderReadPhoto(BaseModel *model, const RawImage *img, Arena *scratch, int *count) {
    return readUpright(readPhoto, model, img, scratch, count);
}

TextLine* lineReaderReadAny(BaseModel *model, const RawImage *img, Arena *scratch, int *count) {
    return readUpright(readAny, model, img, scratch, count);
}
