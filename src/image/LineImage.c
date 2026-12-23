#include "../../headers/image/LineImage.h"
#include "../../headers/image/ImagePreprocess.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Scales one axis with a triangle filter: interpolates when enlarging, averages when shrinking.
// Handles `lines` rows (or columns): element i of line l is at l * lineStep + i * step.
static void resample(const float *in, int inSize, int inStep, int inLine, float from, float scale,
                     float *out, int outSize, int outStep, int outLine, int lines) {
    float reach = scale > 1.0f ? scale : 1.0f;   // in source pixels
    for (int o = 0; o < outSize; o++) {
        float centre = from + ((float)o + 0.5f) * scale;
        int first = (int)floorf(centre - reach), last = (int)ceilf(centre + reach);
        if (first < 0) first = 0;
        if (last > inSize - 1) last = inSize - 1;
        // Outside the image there is no ink, so weights are not renormalised
        for (int i = first; i <= last; i++) {
            float w = 1.0f - fabsf((float)i + 0.5f - centre) / reach;
            if (w <= 0.0f) continue;
            w /= reach;
            for (int l = 0; l < lines; l++) out[l * outLine + o * outStep] += w * in[l * inLine + i * inStep];
        }
    }
}

uint8_t* lineNormalize(uint8_t *gray, int imageWidth, int imageHeight, int *width) {
    int total = imageWidth * imageHeight;
    if (!isDarkOnLight(gray, imageWidth, imageHeight)) invertGray(gray, total);
    int threshold = calculateOtsuThreshold(gray, total);
    stretchPaper(gray, total, (uint8_t)threshold);
    threshold = calculateOtsuThreshold(gray, total);

    GlyphBox box = { imageWidth, imageHeight, -1, -1 };
    long histogram[256] = {0}, count = 0, seen = 0;
    for (int y = 0; y < imageHeight; y++)
        for (int x = 0; x < imageWidth; x++) {
            int v = gray[y * imageWidth + x];
            if (v > threshold || v > 250) continue;
            if (x < box.x0) box.x0 = x;
            if (x > box.x1) box.x1 = x;
            if (y < box.y0) box.y0 = y;
            if (y > box.y1) box.y1 = y;
            histogram[v]++;
            count++;
        }
    if (count == 0) return NULL;
    int darkest = 0;   // of all but a tenth of the ink
    while ((seen += histogram[darkest]) * 10 < count) darkest++;
    float full = (float)(255 - darkest);

    int w = box.x1 - box.x0 + 1, h = box.y1 - box.y0 + 1;
    float scaleY = (float)h / (LINE_HEIGHT - 2), scaleX = scaleY;   // one empty row above and below
    int outW = (int)lroundf((float)w / scaleX) + 4;
    if (outW > LINE_MAX_WIDTH) { outW = LINE_MAX_WIDTH; scaleX = (float)w / (float)(outW - 4); }

    float *ink = malloc((size_t)w * (size_t)h * sizeof(float));
    float *wide = calloc((size_t)w * LINE_HEIGHT, sizeof(float));
    float *line = calloc((size_t)outW * LINE_HEIGHT, sizeof(float));
    uint8_t *out = malloc((size_t)outW * LINE_HEIGHT);
    if (ink && wide && line && out) {
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                float v = (float)(255 - gray[(box.y0 + y) * imageWidth + box.x0 + x]) / full;
                ink[y * w + x] = v > 1.0f ? 1.0f : v;
            }
        resample(ink, h, w, 1, -scaleY, scaleY, wide, LINE_HEIGHT, w, 1, w);
        resample(wide, w, 1, w, -2.0f * scaleX, scaleX, line, outW, 1, outW, LINE_HEIGHT);
        for (int i = 0; i < outW * LINE_HEIGHT; i++) out[i] = (uint8_t)(fminf(line[i], 1.0f) * 255.0f + 0.5f);
        *width = outW;
    } else {
        free(out);
        out = NULL;
    }
    free(ink);
    free(wide);
    free(line);
    return out;
}

GlyphBox* findTextLines(const uint8_t *gray, int width, int height, int *count) {
    int total = width * height, n = 0, usual = 0;
    int darkOnLight = isDarkOnLight(gray, width, height), threshold = calculateOtsuThreshold(gray, total);
    GlyphBox *bands = malloc(((size_t)height / 2 + 1) * sizeof(GlyphBox));
    *count = 0;
    if (!bands) return NULL;

    for (int y = 0, inside = 0; y < height; y++) {
        int inked = 0;
        for (int x = 0; x < width && !inked; x++) inked = (gray[y * width + x] <= threshold) == darkOnLight;
        if (inked && !inside) bands[n++] = (GlyphBox){ 0, y, width - 1, y };
        if (inked) bands[n - 1].y1 = y;
        inside = inked;
    }
    // Usual height of a line: three quarters are lower, so neither dots nor a picture set it
    for (int i = 0; i < n; i++) {
        int size = bands[i].y1 - bands[i].y0 + 1, lower = 0, same = 0;
        for (int k = 0; k < n; k++) {
            int other = bands[k].y1 - bands[k].y0 + 1;
            lower += other < size;
            same += other == size;
        }
        if (lower <= n * 3 / 4 && lower + same > n * 3 / 4) usual = size;
    }

    // Low bands are dots, accents or underlines: they join the nearest line
    for (int i = 0; i < n && n > 1; ) {
        int size = bands[i].y1 - bands[i].y0 + 1;
        if (size * 5 >= usual * 2) { i++; continue; }
        int above = i > 0 ? bands[i].y0 - bands[i - 1].y1 : height, below = i + 1 < n ? bands[i + 1].y0 - bands[i].y1 : height;
        int into = above < below ? i - 1 : i + 1;
        if (bands[i].y0 < bands[into].y0) bands[into].y0 = bands[i].y0;
        if (bands[i].y1 > bands[into].y1) bands[into].y1 = bands[i].y1;
        memmove(&bands[i], &bands[i + 1], (size_t)(n - i - 1) * sizeof(GlyphBox));
        n--;
        if (into == i - 1) continue;
    }
    // Leave some paper around each line, up to the middle of the gap
    for (int i = 0; i < n; i++) {
        int before = i > 0 ? (bands[i - 1].y1 + bands[i].y0 + 1) / 2 : 0;
        int after = i + 1 < n ? (bands[i].y1 + bands[i + 1].y0) / 2 : height - 1;
        bands[i].y0 = bands[i].y0 - 2 > before ? bands[i].y0 - 2 : before;
        bands[i].y1 = bands[i].y1 + 2 < after ? bands[i].y1 + 2 : after;
    }
    *count = n;
    return bands;
}
