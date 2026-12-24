// Reading whole lines: CTC, layers, line images, places on the image and training

#include "../../headers/tests/Tests.h"
#include "../../headers/tests/TestFramework.h"
#include "../../headers/core/Arena.h"
#include "../../headers/core/Tensor.h"
#include "../../headers/core/ModelInterface.h"
#include "../../headers/core/models/Sequential.h"
#include "../../headers/image/WordContext.h"
#include "../../headers/image/LineImage.h"
#include "../../headers/core/Ctc.h"
#include "../../headers/core/models/LineReader.h"
#include "../../headers/utils/TextEncoding.h"
#include "../../headers/image/Glyph.h"
#include "../../headers/image/ImageLoader.h"
#include "../../headers/dataset/Metrics.h"
#include "../../headers/dataset/LineDataset.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <unistd.h>

// Probability of a text by trying every path of classes through the columns
static double bruteForceCtc(const float *scores, int classes, int columns, const int *text, int length) {
    int paths = 1;
    for (int t = 0; t < columns; t++) paths *= classes;
    double total = 0.0;
    for (int path = 0; path < paths; path++) {
        int n = 0, previous = -1, matches = 1;
        double p = 1.0;
        for (int t = 0, rest = path; t < columns; t++, rest /= classes) {
            int c = rest % classes;
            double sum = 0.0;
            for (int k = 0; k < classes; k++) sum += exp(scores[k * columns + t]);
            p *= exp(scores[c * columns + t]) / sum;
            if (c != previous && c != classes - 1) {
                if (n >= length || text[n] != c) matches = 0;
                n++;
            }
            previous = c;
        }
        if (matches && n == length) total += p;
    }
    return total;
}

int testCtc(void) {
    suiteBegin("CTC");
    enum { K = 4, T = 6 };
    Arena *scratch = arenaInit(1 << 20);
    float scores[K * T], grad[K * T], ignored[K * T];
    srand(5);
    for (int i = 0; i < K * T; i++) scores[i] = (float)rand() / (float)RAND_MAX * 4 - 2;

    const int texts[][3] = { {0, 1, 2}, {1, 1, 0}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0} };
    const int lengths[] = { 3, 3, 3, 1, 0 };
    for (int i = 0; i < 5; i++) {
        float loss = ctcLoss(scores, K, T, texts[i], lengths[i], grad, scratch);
        double exact = -log(bruteForceCtc(scores, K, T, texts[i], lengths[i]));
        EXPECT(fabs(loss - exact) < 1e-4, "loss equals the sum over every path");
        float worst = 0.0f;
        for (int k = 0; k < K * T; k++) {
            float keep = scores[k], h = 1e-2f;
            scores[k] = keep + h;
            float up = ctcLoss(scores, K, T, texts[i], lengths[i], ignored, scratch);
            scores[k] = keep - h;
            float down = ctcLoss(scores, K, T, texts[i], lengths[i], ignored, scratch);
            scores[k] = keep;
            worst = fmaxf(worst, fabsf((up - down) / (2 * h) - grad[k]));
        }
        EXPECT(worst < 1e-3f, "gradient equals the slope of the loss");
    }
    EXPECT(ctcLoss(scores, K, 4, texts[2], 3, grad, scratch) < 0.0f, "text longer than the columns allow: refused");

    // Columns: 0 0 blank 0 1 blank  ->  0 0 1
    const int path[T] = { 0, 0, 3, 0, 1, 3 };
    int read[T];
    memset(scores, 0, sizeof(scores));
    for (int t = 0; t < T; t++) scores[path[t] * T + t] = 5.0f;
    int n = ctcRead(scores, K, T, read, NULL);
    EXPECT(n == 3 && read[0] == 0 && read[1] == 0 && read[2] == 1, "reading merges repeats unless a blank separates them");
    arenaFree(scratch);
    return g_failed;
}

// Largest difference between analytic and numeric gradients of sum(output * weights)
static float lineGradientError(SequentialModel *m, Tensor *x, Arena *scratch) {
    static float want[4096];
    float worst = 0.0f;
    arenaReset(scratch);
    Tensor *out = sequentialForward(m, x, scratch, 1);
    if (!out || out->cols > 4096) return 1e9f;
    Tensor *d = tensorAlloc(scratch, 1, out->cols);
    if (!d) return 1e9f;
    for (int i = 0; i < d->cols; i++) want[i] = d->data[i] = (float)(i * 7 % 11) / 11.0f - 0.4f;
    if (sequentialBackward(m, d, scratch) != 0) return 1e9f;

    for (int p = 0; p < m->numParams; p++) {
        Tensor *w = m->params[p].value;
        int count = w->rows * w->cols, step = count > 25 ? count / 25 : 1;
        for (int i = 0; i < count; i += step) {
            float keep = w->data[i], h = 1e-2f;
            double side[2];
            for (int s = 0; s < 2; s++) {
                w->data[i] = s ? keep - h : keep + h;
                arenaReset(scratch);
                out = sequentialForward(m, x, scratch, 1);
                if (!out) return 1e9f;
                side[s] = 0.0;
                for (int k = 0; k < out->cols; k++) side[s] += (double)out->data[k] * want[k];
            }
            w->data[i] = keep;
            float numeric = (float)((side[0] - side[1]) / (2 * h)), analytic = m->params[p].grad->data[i];
            worst = fmaxf(worst, fabsf(numeric - analytic) / fmaxf(1.0f, fabsf(numeric)));
        }
    }
    return worst;
}

int testLineLayers(void) {
    suiteBegin("Line layers");
    srand(11);
    // No ReLU after the first convolution: it has kinks that spoil numeric gradients
    const LayerSpec specs[] = {
        { LAYER_LINE_CONV, { 2, 6, 3, 3, 3 } }, { LAYER_LINE_CONV, { 3, 6, 9, 6, 1 } },
        { LAYER_RESIDUAL, { 9, 3, 2 } },        { LAYER_LINE_CONV, { 9, 1, 4, 1, 1 } },
    };
    Arena *perm = arenaInit(4 << 20), *scratch = arenaInit(4 << 20);
    SequentialModel *m = (SequentialModel*)sequentialCreate(perm, MODEL_LINE, specs, 4);
    EXPECT(m != NULL, "a line model can be built");
    if (m) {
        for (int width = 1; width <= 13; width += 6) {
            Tensor *x = tensorAlloc(perm, 1, 2 * 6 * width);
            for (int i = 0; i < x->cols; i++) x->data[i] = (float)rand() / (float)RAND_MAX;
            for (int p = 0; p < m->numParams; p++)
                memset(m->params[p].grad->data, 0, (size_t)m->params[p].grad->rows * m->params[p].grad->cols * sizeof(float));
            EXPECT(lineGradientError(m, x, scratch) < 2e-2f, "gradients match at any width");
        }
        Tensor bad = { 1, 2 * 6 * 3 + 1, NULL };
        EXPECT(sequentialForward(m, &bad, scratch, 0) == NULL, "an input that is not whole columns is refused");
    }

    Layer pool;
    EXPECT(layerInit(&pool, (LayerSpec){ LAYER_LINE_POOL, { 1, 3, 2, 2 } }, perm) == 0 && pool.outputSize == 2, "pooling keeps partial windows");
    Tensor *x = tensorAlloc(perm, 1, 9);
    for (int i = 0; i < 9; i++) x->data[i] = (float)i;
    Tensor *y = pool.vtable->forward(&pool, x, scratch, 1);
    EXPECT(y && y->cols == 4 && y->data[0] == 4 && y->data[1] == 5 && y->data[3] == 8, "pooling takes the largest value");
    Layer even;
    EXPECT(layerInit(&even, (LayerSpec){ LAYER_LINE_CONV, { 1, 8, 4, 3, 2 } }, perm) != 0, "kernels that cannot be centred are refused");
    arenaFree(perm);
    arenaFree(scratch);
    return g_failed;
}

int testTextEncoding(void) {
    suiteBegin("Text encoding");
    char *text = textFromUtf8("Ação — 5 €"), *back = text ? textToUtf8(text) : NULL;
    EXPECT(text && strlen(text) == 10, "one byte per character");
    EXPECT(back && strcmp(back, "Ação — 5 €") == 0, "UTF-8 survives the round trip");
    char *json = textToJson("a\"\\\n\347");
    EXPECT(json && strcmp(json, "\"a\\\"\\\\\\u000aç\"") == 0, "quotes, backslashes and line ends are escaped in JSON");
    free(json);
    EXPECT(text && editDistance(text, "A\307\303O \227 5 \200", 1) == 0, "case is ignored for accented letters too");
    free(text);
    free(back);
    text = textFromUtf8("“It’s” 1–2…");
    EXPECT(text && strcmp(text, "\"It's\" 1-2...") == 0, "marks that look alike become one");
    free(text);
    text = textFromUtf8("a\xE2\x82");
    EXPECT(text && text[0] == 'a' && text[1] == TEXT_UNKNOWN, "a cut sequence is not read past its end");
    free(text);
    text = textFromUtf8("日b");
    EXPECT(text && text[0] == TEXT_UNKNOWN && strcmp(text + 1, "b") == 0, "characters it cannot hold are marked");
    free(text);
    int known = 1;
    for (const char *c = CHARMAP_LINES; *c; c++) known &= strchr(c + 1, *c) == NULL;
    EXPECT(known && strlen(CHARMAP_LINES) == 133 && strlen(CHARMAP_LINES) < MODEL_CHARMAP_MAX, "every character has one class");
    return g_failed;
}

int testLookalikes(void) {
    suiteBegin("Lookalikes in text");
    static const char *cases[][2] = {
        { "Artemis lll Short", "Artemis III Short" }, { "AP| Reference", "API Reference" }, { "Il", "II" },
        { "CONTROlS", "CONTROIS" }, { "he|lo", "hello" },
        { "we'll I'll", "we'll I'll" }, { "a | b || c", "a | b || c" }, { "getItem Illinois all", "getItem Illinois all" },
        { "ls -l", "ls -l" }, { "DECEMBER l, 2026", "DECEMBER 1, 2026" }, { "l'eau", "l'eau" }, { "Al", "Al" }, { "", "" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char text[64];
        snprintf(text, sizeof(text), "%s", cases[i][0]);
        fixLookalikes(text);
        EXPECT(strcmp(text, cases[i][1]) == 0, cases[i][1]);
    }
    return g_failed;
}

int testLoneShapes(void) {
    suiteBegin("Shapes that stand alone");
    enum { WIDTH = 24, COLUMNS = 12, CLASSES = 3 };   // 'O', ' ' and nothing new
    BaseModel model = { .charMap = "O ", .outputSize = CLASSES };
    uint8_t line[LINE_HEIGHT * WIDTH] = {0};
    for (int x = 4; x < 14; x++) line[10 * WIDTH + x] = 255;   // columns 2 to 6
    int text[COLUMNS];
    float unsure[CLASSES * COLUMNS] = {0}, unlikely[CLASSES * COLUMNS] = {0}, named[CLASSES * COLUMNS] = {0};
    for (int c = 0; c < COLUMNS; c++) unsure[2 * COLUMNS + c] = named[2 * COLUMNS + c] = 7.0f, unlikely[2 * COLUMNS + c] = 20.0f;
    unsure[4] = 3.0f;
    named[7] = 9.0f;   // named one column late
    nameLoneShapes(unsure, &model, line, WIDTH, COLUMNS);
    EXPECT(ctcRead(unsure, CLASSES, COLUMNS, text, NULL) == 1 && text[0] == 0, "A clear shape gets its likeliest character");
    nameLoneShapes(unlikely, &model, line, WIDTH, COLUMNS);
    EXPECT(ctcRead(unlikely, CLASSES, COLUMNS, text, NULL) == 0, "A shape like no character stays unread");
    nameLoneShapes(named, &model, line, WIDTH, COLUMNS);
    EXPECT(ctcRead(named, CLASSES, COLUMNS, text, NULL) == 1, "A shape already named is not named twice");
    return g_failed;
}

int testLineImages(void) {
    suiteBegin("Line images");
    enum { W = 60, H = 70 };
    unsigned char gray[W * H], inverted[W * H];
    memset(gray, 230, sizeof(gray));
    // Two lines; the first has a dot above it and an underline
    for (int y = 0; y < H; y++)
        for (int x = 10; x < 50; x++)
            if ((y >= 5 && y < 8 && x < 14) || (y >= 10 && y < 26 && x % 8 < 4) || y == 29 || (y >= 45 && y < 61 && x % 8 < 4))
                gray[y * W + x] = 20;
    for (int i = 0; i < W * H; i++) inverted[i] = 255 - gray[i];

    for (int dark = 0; dark < 2; dark++) {
        int count = 0;
        GlyphBox *lines = findTextLines(dark ? inverted : gray, W, H, &count);
        EXPECT(lines && count == 2, dark ? "dark mode: two lines" : "two lines; dots and underlines are not lines");
        if (lines && count == 2) EXPECT(lines[0].y0 <= 5 && lines[0].y1 >= 29 && lines[1].y0 > 30, "each line keeps its dots and underline");
        free(lines);
    }

    // A picture far taller than the text
    enum { TALL = 300 };
    unsigned char *page = malloc(W * TALL);
    if (page) {
        memset(page, 230, W * TALL);
        for (int y = 0; y < TALL; y++)
            for (int x = 10; x < 50; x++)
                if ((y < 160 && y % 40 >= 10 && y % 40 < 24 && x % 8 < 4) || (y >= 180 && y < 290)) page[y * W + x] = 20;
        int count = 0;
        GlyphBox *lines = findTextLines(page, W, TALL, &count);
        EXPECT(lines && count == 5, "a picture does not swallow the lines of text");
        free(lines);
        free(page);
    }

    // A menu on the left whose items stand between the lines on the right, then the same as a table
    enum { WIDE = 200, HIGH = 160 };
    for (int table = 0; table < 2; table++) {
        unsigned char *sheet = malloc(WIDE * HIGH);
        if (!sheet) break;
        memset(sheet, 230, WIDE * HIGH);
        for (int y = 0; y < HIGH; y++)
            for (int x = 0; x < WIDE; x++) {
                int item = x >= 5 && x < 45 && (table ? y % 40 >= 10 && y % 40 < 22 : (y + 8) % 40 >= 10 && (y + 8) % 40 < 22);
                int text = x >= 100 && x < 190 && y % 40 >= 10 && y % 40 < 22;
                if ((item || text) && x % 8 < 4) sheet[y * WIDE + x] = 20;
            }
        int count = 0;
        GlyphBox *lines = findTextLines(sheet, WIDE, HIGH, &count);
        EXPECT(lines && count == (table ? 4 : 8), table ? "the cells of a table are one line" : "a menu beside text is a column of its own");
        if (lines && !table && count == 8) EXPECT(lines[3].x1 < 60 && lines[4].x0 > 90, "columns are read one after the other");
        free(lines);
        free(sheet);
    }

    int a = 0, b = 0;
    unsigned char *light = lineNormalize(gray, W, H, &a), *dark = lineNormalize(inverted, W, H, &b);
    int worst = 0;
    for (int i = 0; light && dark && a == b && i < a * LINE_HEIGHT; i++) worst = worst > abs(light[i] - dark[i]) ? worst : abs(light[i] - dark[i]);
    EXPECT(light && dark && a == b && worst < 26, "light and dark mode look the same to the reader");
    free(light);
    free(dark);
    unsigned char blank[64];
    memset(blank, 255, sizeof(blank));
    EXPECT(lineNormalize(blank, 8, 8, &a) == NULL, "an empty image has no line");
    return g_failed;
}

// A reader that sees an 'A' everywhere, so what is tested is where the lines are
int testReadLines(void) {
    suiteBegin("Lines and their places");
    enum { W = 300, H = 120 };
    static unsigned char gray[W * H], rgb[3 * W * H];
    memset(gray, 255, sizeof(gray));
    drawWord(gray, W, 20, 20, 8, 0);
    drawWord(gray, W, 20, 70, 6, 0);
    for (int i = 0; i < W * H; i++) rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = gray[i];
    RawImage img = { .width = W, .height = H, .channels = 3, .data = rgb };
    Arena *perm = arenaInit(64 << 20), *scratch = arenaInit(64 << 20);
    BaseModel *model = createLineReader(perm);
    SequentialModel *m = (SequentialModel*)model;
    int count = 0;
    EXPECT(model != NULL, "a line reader can be built");
    if (model) {
        for (int p = 0; p < m->numParams; p++)
            memset(m->params[p].value->data, 0, (size_t)m->params[p].value->rows * m->params[p].value->cols * sizeof(float));
        m->params[m->numParams - 1].value->data[0] = 20.0f;   // the last bias: class 0 is 'A'
        TextLine *lines = lineReaderReadLines(model, &img, scratch, &count);
        EXPECT(lines && count == 2, "two lines are found");
        if (lines && count == 2) {
            GlyphBox a = lines[0].box, b = lines[1].box;
            EXPECT(strcmp(lines[0].text, "A") == 0 && lines[0].confidence[0] > 0.99f, "each has its text and confidence");
            EXPECT(a.x0 == 20 && a.y0 == 20 && a.x1 == 96 && a.y1 == 31 && b.x0 == 20 && b.y0 == 70 && b.x1 == 76, "and its place on the image");
        }
        char *json = lines ? textLinesToJson(lines, count, W, H) : NULL;
        EXPECT(json && strstr(json, "{\"width\": 300, \"height\": 120, \"lines\": [") == json &&
               strstr(json, "{\"text\": \"A\", \"x\": 20, \"y\": 70, \"width\": 57, \"height\": 12, \"confidence\": 1.000, \"parts\": [[20, 70, 57, 12]]}\n]}"), "and as JSON");
        free(json);
        textLinesFree(lines, count);
        char *text = lineReaderReadImage(model, &img, scratch, NULL);
        EXPECT(text && strcmp(text, "A\nA") == 0, "as text there is one line per line");
        free(text);
    }
    arenaFree(perm);
    arenaFree(scratch);
    return g_failed;
}

static int writeTrainingLines(const char *path, int count) {
    enum { W = 40, H = 24 };
    unsigned char pixels[W * H];
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite("LINE", 4, 1, f);
    fwrite(&count, sizeof(count), 1, f);
    for (int i = 0; i < count; i++) {
        unsigned short sizes[3] = { W, H, 2 };
        memset(pixels, 255, sizeof(pixels));
        drawWord(pixels, W, 4 + i % 5, 6, 2, 0);
        fwrite(sizes, sizeof(sizes), 1, f);
        fwrite("LL", 2, 1, f);
        fwrite(pixels, sizeof(pixels), 1, f);
    }
    return fclose(f);
}

// Any layers that suit a line can be trained, not only those of createLineReader
int testTrainLines(void) {
    suiteBegin("Training a line reader with other layers");
    enum { H = LINE_HEIGHT, CLASSES = sizeof(CHARMAP_LINES) };
    const LayerSpec specs[] = {
        { LAYER_LINE_CONV, { 1, H, 4, H, 3 } }, { LAYER_RELU, { 4 } },
        { LAYER_LINE_CONV, { 4, 1, CLASSES, 1, 1 } }
    };
    char folder[] = "/tmp/miniai-lines-XXXXXX", train[64], val[64], file[64];
    if (!mkdtemp(folder)) return g_failed;
    snprintf(train, sizeof(train), "%s/train.lines", folder);
    snprintf(val, sizeof(val), "%s/val.lines", folder);
    snprintf(file, sizeof(file), "%s/model.bin", folder);
    Arena *perm = arenaInit(64 << 20);
    BaseModel *model = perm ? sequentialCreate(perm, MODEL_LINE, specs, 3) : NULL;
    if (model && writeTrainingLines(train, 64) == 0 && writeTrainingLines(val, 4) == 0) {
        snprintf(model->charMap, sizeof(model->charMap), "%s", CHARMAP_LINES);
        model->preprocess = LINE_PREPROCESS_VERSION;
        EXPECT(trainLineReader(model, folder, 1, file, 0) >= 0.0f, "it trains and is measured");
        BaseModel *saved = modelOpen(perm, file);
        EXPECT(saved && ((SequentialModel*)saved)->numLayers == 3, "and its file has the same layers");

        // One small step makes this network no better, so what is in the file must stay
        FILE *f = fopen(file, "w");
        if (f) { fputs("kept", f); fclose(f); }
        char kept[8] = "";
        EXPECT(trainLineReader(model, folder, 1, file, 1) >= 0.0f, "it can be trained further");
        f = fopen(file, "r");
        if (f) { if (!fgets(kept, sizeof(kept), f)) kept[0] = '\0'; fclose(f); }
        EXPECT(strcmp(kept, "kept") == 0, "but a model that is no better does not replace the file");
    }
    unlink(train);
    unlink(val);
    unlink(file);
    rmdir(folder);
    arenaFree(perm);
    return g_failed;
}

// A page on its side or upside down gives the same text, with places on the image as it came
int testTurnedPages(void) {
    suiteBegin("Pages on their side and upside down");
    #define DEMO ".github/workflows/website/demo/"
    Arena *perm = arenaInit(64 << 20), *scratch = arenaInit(256 << 20);
    BaseModel *model = perm ? modelOpen(perm, DEMO "models/ctc.bin") : NULL;
    RawImage *img = imageLoad(DEMO "examples/phrase.png");
    int count = 0;
    TextLine *upright = model && scratch && img ? lineReaderReadAny(model, img, scratch, &count) : NULL;
    char *text = upright ? textLinesToText(upright, count, NULL) : NULL;
    EXPECT(text && strstr(text, "quick brown"), "the example is read upright");
    // How the page lies, and the turn that brings a turned page back
    const int lies[] = { 3, 6, 8 }, back[] = { 3, 8, 6 };
    for (int k = 0; k < 3 && text; k++) {
        RawImage *turned = imageOriented(img, lies[k]), *again = turned ? imageOriented(turned, back[k]) : NULL;
        EXPECT(again && memcmp(again->data, img->data, (size_t)img->width * img->height * img->channels) == 0, "turning and turning back changes nothing");
        int found = 0;
        TextLine *lines = turned ? lineReaderReadAny(model, turned, scratch, &found) : NULL;
        char *read = lines ? textLinesToText(lines, found, NULL) : NULL;
        EXPECT(read && strcmp(read, text) == 0, "a turned page gives the same text");
        GlyphBox a = upright[0].box, b = lines && found ? lines[0].box : (GlyphBox){0}, want;
        int w = img->width - 1, h = img->height - 1;
        if (lies[k] == 3) want = (GlyphBox){ w - a.x1, h - a.y1, w - a.x0, h - a.y0 };
        else if (lies[k] == 6) want = (GlyphBox){ h - a.y1, a.x0, h - a.y0, a.x1 };
        else want = (GlyphBox){ a.y0, w - a.x1, a.y1, w - a.x0 };
        EXPECT(b.x0 == want.x0 && b.y0 == want.y0 && b.x1 == want.x1 && b.y1 == want.y1, "with its lines where they are on the turned page");
        free(read);
        textLinesFree(lines, found);
        imageFree(again);
        imageFree(turned);
    }
    free(text);
    textLinesFree(upright, count);
    imageFree(img);
    arenaFree(perm);
    arenaFree(scratch);
    return g_failed;
}
