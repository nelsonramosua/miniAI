// From an image to separate letters

#include "../../headers/tests/Tests.h"
#include "../../headers/tests/TestFramework.h"
#include "../../headers/image/ImageLoader.h"
#include <unistd.h>
#include "../../headers/core/ModelInterface.h"
#include "../../headers/image/LineLayout.h"
#include "../../headers/image/WordContext.h"
#include "../../headers/image/ImagePreprocess.h"
#include "../../headers/image/Segmenter.h"
#include "../../headers/image/Glyph.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

int testImagePreprocess(void) {
    suiteBegin("ImagePreprocess");

    // --- rgbToGray ---
    EXPECT(rgbToGray(255, 255, 255) == 255,         "rgbToGray: white -> 255");
    EXPECT(rgbToGray(0, 0, 0) == 0,                 "rgbToGray: black -> 0");

    // ITU-R 601 coefficients: 0.299 R + 0.587 G + 0.114 B
    uint8_t gR = rgbToGray(255, 0, 0);
    uint8_t gG = rgbToGray(0, 255, 0);
    uint8_t gB = rgbToGray(0, 0, 255);
    EXPECT(gR >= 75 && gR <= 77,                    "rgbToGray: pure red ~= 76");
    EXPECT(gG >= 148 && gG <= 150,                  "rgbToGray: pure green ~= 149");
    EXPECT(gB >= 28 && gB <= 30,                    "rgbToGray: pure blue ~= 29");
    // Green channel contributes most (highest luminance coefficient)
    EXPECT(gG > gR && gR > gB,                      "rgbToGray: green > red > blue (per coefficients)");
    // Monotonic with uniform brightness
    EXPECT(rgbToGray(100,100,100) <= rgbToGray(200,200,200),
                                                    "rgbToGray: monotonic with brightness");

    // --- calculateOtsuThreshold ---
    // Perfectly bimodal [0, 255]: threshold must be between the two clusters
    int totalPixels = 512;
    uint8_t *bimodal = (uint8_t*)malloc((size_t)totalPixels);
    for (int i = 0; i < totalPixels / 2; i++) bimodal[i] = 0;
    for (int i = totalPixels / 2; i < totalPixels; i++) bimodal[i] = 255;
    uint8_t t1 = calculateOtsuThreshold(bimodal, totalPixels);
    EXPECT(t1 > 0 && t1 < 255,                      "Otsu: [0,255] bimodal -> threshold between clusters");
    free(bimodal);

    // Uniform image: all same value — must not crash, threshold within [0,254]
    uint8_t *uniform = (uint8_t*)malloc(256);
    for (int i = 0; i < 256; i++) uniform[i] = 128;
    uint8_t t2 = calculateOtsuThreshold(uniform, 256);
    EXPECT((int)t2 < 255,                               "Otsu: uniform image -> threshold < 255, no crash");
    free(uniform);

    // Two well-separated clusters [50, 200]: threshold must fall between them
    uint8_t *known = (uint8_t*)malloc(200);
    for (int i = 0; i < 100; i++) known[i] = 50;
    for (int i = 100; i < 200; i++) known[i] = 200;
    uint8_t t3 = calculateOtsuThreshold(known, 200);
    EXPECT(t3 > 50 && t3 < 200,                     "Otsu: clusters at 50/200 -> threshold between them");
    free(known);

    // Binary image [0, 255]: the +1 correction in the implementation
    // should push threshold above 0 so foreground (dark) pixels are classified correctly
    uint8_t *binary = (uint8_t*)malloc(100);
    for (int i = 0; i < 50; i++) binary[i] = 0;
    for (int i = 50; i < 100; i++) binary[i] = 255;
    uint8_t t4 = calculateOtsuThreshold(binary, 100);
    EXPECT(t4 > 0,                                  "Otsu: binary image threshold corrected above 0");
    EXPECT((int)t4 < 255,                           "Otsu: binary image threshold below max value");
    free(binary);

    // --- Polarity: training (imagePreprocess) and recognition (segmentPhrase)
    // must both output ink = 1, for dark-on-light and light-on-dark sources ---
    for (int lightText = 0; lightText <= 1; lightText++) {
        uint8_t pixels[40 * 40];
        for (int y = 0; y < 40; y++)
            for (int x = 0; x < 40; x++) {
                int ink = x >= 14 && x < 26 && y >= 8 && y < 32;
                pixels[y * 40 + x] = (ink != lightText) ? 0 : 255;
            }
        RawImage img = { .width = 40, .height = 40, .channels = 1, .data = pixels };

        PreprocessConfig cfg = { .targetSize = 16, .threshold = 0.5f, .invertColors = -1 };
        float *trained = imagePreprocess(&img, cfg);
        EXPECT(trained && trained[0] < 0.1f && trained[8 * 16 + 8] > 0.9f,
               lightText ? "imagePreprocess: light-on-dark -> ink = 1" : "imagePreprocess: dark-on-light -> ink = 1");

        CharSequence *seq = segmentPhrase(&img, defaultSegmenterConfig(16));
        EXPECT(seq && seq->count == 1 && seq->chars[0][0] < 0.1f && seq->chars[0][8 * 16 + 8] > 0.9f,
               lightText ? "segmentPhrase: light-on-dark -> ink = 1" : "segmentPhrase: dark-on-light -> ink = 1");

        float worst = 1.0f;
        if (trained && seq && seq->count == 1) {
            worst = 0.0f;
            for (int i = 0; i < 256; i++) worst = fmaxf(worst, fabsf(trained[i] - seq->chars[0][i]));
        }
        EXPECT(worst < 1e-5f, "training and recognition produce the same input for the same glyph");

        free(trained);
        if (seq) freeCharSequence(seq);
    }

    // --- glyphNormalize: an L shape drawn at 12 px and at 96 px gives nearly the same input ---
    float *small = NULL, *large = NULL;
    for (int scale = 1; scale <= 8; scale += 7) {
        int side = 16 * scale;
        uint8_t *g = malloc((size_t)(side * side));
        for (int y = 0; y < side; y++)
            for (int x = 0; x < side; x++) {
                int sx = x / scale, sy = y / scale;
                int ink = sy >= 2 && sy < 14 && ((sx >= 3 && sx < 5) || (sy >= 12 && sx >= 3 && sx < 11));
                g[y * side + x] = ink ? 0 : 255;
            }
        GlyphBox box = { 3 * scale, 2 * scale, 11 * scale - 1, 14 * scale - 1 };
        float *out = glyphNormalize(g, side, box, 128, 16);
        if (scale == 1) small = out; else large = out;
        free(g);
    }
    float scaleDiff = 0.0f;
    for (int i = 0; i < 256; i++) scaleDiff = fmaxf(scaleDiff, fabsf(small[i] - large[i]));
    EXPECT(scaleDiff < 1e-3f,                       "glyphNormalize: independent of glyph size");
    free(small);
    free(large);

    // --- a 2 px stroke in a 90 px glyph falls between point samples; averaging must keep it ---
    uint8_t *thin = malloc(100 * 100);
    memset(thin, 255, 100 * 100);
    for (int i = 5; i < 95; i++) { thin[i * 100 + 5] = 0; thin[i * 100 + 6] = 0; thin[i * 100 + 94] = 0; thin[i * 100 + 93] = 0; }
    float *kept = glyphNormalize(thin, 100, (GlyphBox){ 5, 5, 94, 94 }, 128, 16);
    float leftInk = 0.0f, rightInk = 0.0f;
    for (int x = 0; x < 16; x++) { if (x < 8) leftInk += kept[8 * 16 + x]; else rightInk += kept[8 * 16 + x]; }
    EXPECT(leftInk > 0.02f && rightInk > 0.02f,     "glyphNormalize: thin strokes survive shrinking");
    free(kept);
    free(thin);

    return g_failed;
}

// Rescores `text` as if the network gave its case only `share` of the probability, for letters whose
// height tells the case. b/B, l/L and the like are equally tall: there the network is right.
// Capitals are 20 px tall, on a baseline at y = 40.
static void rescoreText(const char *text, float share, char *out) {
    static const char map[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    int n = (int)strlen(text), classes = (int)strlen(map);
    float probs[16 * 52] = {0};
    GlyphBox boxes[16] = {{0}};
    for (int i = 0; i < n; i++) {
        char c = text[i];
        int lower = c >= 'a', index = (int)(strchr(map, c) - map);
        int isShort = strchr("acegmnopqrsuvwxyz", c) != NULL, descends = strchr("gjpqy", c) != NULL;
        float p = strchr("acegmnopqrsuvwxyz", lower ? c : c + 32) ? share : 0.9f;
        probs[i * classes + index] = p;
        probs[i * classes + index + (lower ? -26 : 26)] = 1.0f - p;
        boxes[i] = (GlyphBox){ i * 20, isShort ? 25 : 20, i * 20 + 12, descends ? 45 : 39 };
    }
    lineLayoutRescore(probs, boxes, n, map);
    for (int i = 0; i < n; i++) {
        int best = 0;
        for (int c = 1; c < classes; c++) if (probs[i * classes + c] > probs[i * classes + best]) best = c;
        out[i] = map[best];
    }
    out[n] = '\0';
}

int testLineLayout(void) {
    suiteBegin("Line layout");
    char out[17];
    // The network leans towards the wrong case for every letter; heights have to correct it
    rescoreText("Lisbow", 0.3f, out);
    EXPECT(strcmp(out, "Lisbow") == 0, "mixed line: heights correct o, s and w");
    rescoreText("windowsXp", 0.3f, out);
    EXPECT(strcmp(out, "windowsXp") == 0, "a capital inside a word is kept");
    rescoreText("PORTO", 0.6f, out);
    EXPECT(strcmp(out, "PORTO") == 0, "all-capital line stays capital");
    rescoreText("sox", 0.6f, out);
    EXPECT(strcmp(out, "sox") == 0, "line of equal heights follows the network");

    float digits[10] = { 0.6f, 0.4f };
    GlyphBox box = { 0, 0, 10, 10 };
    lineLayoutRescore(digits, &box, 1, "0123456789");
    EXPECT(feq(digits[0], 0.6f) && feq(digits[1], 0.4f), "digit models are left alone");

    float row[4] = { 0.7f, 0.1f, 0.1f, 0.1f };
    lineLayoutRescore(row, &box, 1, "oO0x");
    EXPECT(feq(row[0] + row[1] + row[2] + row[3], 1.0f), "probabilities still sum to 1");
    return g_failed;
}

// Draws a 6x12 bar in a 24x24 image and preprocesses it
static float* barOnPaper(unsigned char ink, unsigned char paper) {
    unsigned char data[24 * 24];
    for (int i = 0; i < 24 * 24; i++) {
        int x = i % 24, y = i / 24;
        data[i] = x >= 9 && x < 15 && y >= 6 && y < 18 ? ink : paper;
    }
    RawImage img = { .width = 24, .height = 24, .channels = 1, .data = data };
    return imagePreprocess(&img, (PreprocessConfig){ .targetSize = 16, .threshold = 0.5f, .invertColors = -1 });
}

int testContrast(void) {
    suiteBegin("Contrast");
    float *black = barOnPaper(0, 255);
    const unsigned char cases[][2] = { { 119, 255 }, { 100, 200 }, { 232, 32 }, { 150, 20 } };
    const char *names[] = { "grey on white", "grey on grey", "dark mode", "faint dark mode" };
    for (int k = 0; k < 4; k++) {
        float *other = barOnPaper(cases[k][0], cases[k][1]);
        float worst = 1.0f;
        if (black && other) {
            worst = 0.0f;
            for (int i = 0; i < 256; i++) worst = fmaxf(worst, fabsf(black[i] - other[i]));
        }
        EXPECT(worst < 0.03f, names[k]);
        free(other);
    }
    free(black);
    return g_failed;
}

static void fillBox(unsigned char *rgb, int width, int x0, int y0, int x1, int y1, const unsigned char *colour) {
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) memcpy(rgb + 3 * (y * width + x), colour, 3);
}

// Segments five bars, 4 px wide and `tall` px high, with an underline if thickness > 0
static CharSequence* segmentBars(const unsigned char *ink, const unsigned char *paper, int tall, int thickness) {
    enum { W = 80, H = 48 };
    static unsigned char rgb[3 * W * H];
    fillBox(rgb, W, 0, 0, W, H, paper);
    for (int i = 0; i < 5; i++) fillBox(rgb, W, 10 + i * 12, 8, 14 + i * 12, 8 + tall, ink);
    if (thickness) fillBox(rgb, W, 8, 10 + tall, 66, 10 + tall + thickness, ink);
    RawImage img = { .width = W, .height = H, .channels = 3, .data = rgb };
    return segmentPhrase(&img, defaultSegmenterConfig(16));
}

int testScreenText(void) {
    suiteBegin("Text on screens");
    // 300,000 pixels: products of the pixel counts do not fit an int
    unsigned char *large = malloc(300000);
    if (large) {
        for (int i = 0; i < 300000; i++) large[i] = i % 3 == 0 ? (i % 2 ? 60 : 50) : (i % 2 ? 200 : 190);
        int t = calculateOtsuThreshold(large, 300000);
        EXPECT(t >= 60 && t < 190, "Otsu: separates ink from paper in a large image");
        free(large);
    }
    const unsigned char black[] = { 0, 0, 0 }, white[] = { 255, 255, 255 }, cyan[] = { 48, 200, 220 };
    CharSequence *seq = segmentBars(white, cyan, 28, 0);
    EXPECT(seq && seq->count == 5, "white on cyan: finds the letters, not the gaps");
    if (seq) freeCharSequence(seq);
    seq = segmentBars(black, white, 28, 2);
    EXPECT(seq && seq->count == 5, "underlined: the underline is not a letter");
    if (seq) {
        float *plain = NULL;
        CharSequence *other = segmentBars(black, white, 28, 0);
        if (other) plain = other->chars[2];
        EXPECT(plain && memcmp(plain, seq->chars[2], 256 * sizeof(float)) == 0, "underlined: letters come out unchanged");
        if (other) freeCharSequence(other);
        freeCharSequence(seq);
    }
    seq = segmentBars(black, white, 10, 0);
    EXPECT(seq && seq->count == 5, "small letters: enlarged and still separate");
    if (seq) freeCharSequence(seq);
    return g_failed;
}

int testWordContext(void) {
    suiteBegin("Word context");
    // Rows: P u b ? i c, where ? is I or l
    static const char map[] = "PubiclI120O";
    const char *word = "Pub?ic";
    enum { N = 6, C = 11 };
    float probs[N * C] = {0};
    unsigned char starts[N] = { 1 };
    for (int i = 0; i < N; i++) if (word[i] != '?') probs[i * C + (int)(strchr(map, word[i]) - map)] = 1.0f;
    probs[3 * C + 6] = 0.6f;   // I
    probs[3 * C + 5] = 0.4f;   // l
    wordContextRescore(probs, starts, N, map);
    EXPECT(probs[3 * C + 5] > 0.99f, "I between small letters becomes l");
    EXPECT(probs[0] > 0.99f, "a capital at the start stays");

    float year[4 * C] = {0};   // 2 O 2 1
    unsigned char yearStarts[4] = { 1 };
    year[0 * C + 8] = year[2 * C + 8] = year[3 * C + 7] = 1.0f;
    year[1 * C + 10] = 0.7f;
    year[1 * C + 9] = 0.3f;
    wordContextRescore(year, yearStarts, 4, map);
    EXPECT(year[1 * C + 9] > 0.99f, "O between digits becomes 0");
    return g_failed;
}

// Writes a small image as a TGA, which needs no compression
static int writeTga(const char *path, int width, int height, int channels, const unsigned char *pixels) {
    unsigned char head[18] = { 0, 0, channels < 3 ? 3 : 2, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                               (unsigned char)width, 0, (unsigned char)height, 0, (unsigned char)(channels * 8), 0x28 };
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t size = (size_t)width * (size_t)height * (size_t)channels;
    int ok = fwrite(head, 1, 18, f) == 18 && fwrite(pixels, 1, size, f) == size;
    return fclose(f) == 0 && ok ? 0 : -1;
}

int testImageLoading(void) {
    suiteBegin("Image loading");
    const char *path = "miniAI_test_image.tga";

    // Black letters on nothing, as in many logos: the file calls the empty part black as well
    unsigned char dark[] = { 0,0,0,255, 0,0,0,0, 0,0,0,0, 0,0,0,255 };
    EXPECT(writeTga(path, 2, 2, 4, dark) == 0, "a transparent image is written");
    RawImage *img = imageLoad(path);
    uint8_t *gray = img ? convertToGrayscale(img) : NULL;
    EXPECT(gray && gray[0] < 10 && gray[1] > 245 && gray[2] > 245 && gray[3] < 10, "dark letters on nothing get white paper");
    free(gray);
    imageFree(img);

    unsigned char light[] = { 255,255,255,255, 255,255,255,0, 255,255,255,0, 255,255,255,255 };
    writeTga(path, 2, 2, 4, light);
    img = imageLoad(path);
    gray = img ? convertToGrayscale(img) : NULL;
    EXPECT(gray && gray[0] > 245 && gray[1] < 10 && gray[2] < 10 && gray[3] > 245, "light letters on nothing get black paper");
    free(gray);
    imageFree(img);

    unsigned char two[] = { 10,255, 200,255, 90,255, 30,255 };
    RawImage pair = { .data = two, .width = 2, .height = 2, .channels = 2 };
    gray = convertToGrayscale(&pair);
    EXPECT(gray && gray[0] == 10 && gray[1] == 200 && gray[2] == 90 && gray[3] == 30, "gray with transparency keeps its gray");
    free(gray);
    unlink(path);
    return g_failed;
}
