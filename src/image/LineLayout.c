/**
 * @file
 * @brief Fits the baseline and letter heights of a line of text.
 *
 * Heights are in units of the capital height. Measured on 80 fonts, none of them held out.
 */
#include "../../headers/image/LineLayout.h"
#include <math.h>
#include <string.h>

/** Height of 'x' in a usual font. */
#define XHEIGHT_MEAN  0.73f
#define XHEIGHT_SD    0.035f   ///< Its spread between fonts
#define FONT_SD       0.04f    ///< Spread of a character's position between fonts
#define PIXEL_SD      0.7f     ///< Uncertainty of a box edge, in pixels
#define MISFIT        0.02f    ///< least weight of a character: some fonts break the rules
#define TEMPERATURE   2.0f     ///< the network is too sure of upper/lowercase
#define MIN_PROB      1e-4f    ///< less likely characters do not take part in fitting the line

/** The heights of a line of text. */
typedef struct {
    float baseline, /**< y of the baseline, in pixels */ capital;  ///< Height of a capital, in pixels
    float xHeight;             ///< Height of 'x' as a share of the capital height
} LineFit;

/**
 * Where a character's top and bottom should be, relative to the baseline.
 * @param c  Character.
 * @param xHeight  Height of 'x' as a share of the capital height.
 * @param[out] top,bottom  In capital heights, up from the baseline.
 */
static void expectedExtent(char c, float xHeight, float *top, float *bottom) {
    if (strchr("acegmnopqrsuvwxyz", c)) *top = xHeight + 0.01f;
    else if (strchr("bdfhijkl", c))     *top = 1.04f;
    else if (c == 't')                  *top = 0.94f;
    else                                *top = 1.01f;

    if (strchr("gjpqy", c)) *bottom = -0.28f;
    else if (c == 'Q')      *bottom = -0.20f;
    else                    *bottom = -0.01f;
}

/** How well a character fits its box on a line, from MISFIT to a little over 1. */
static float fitOf(char c, GlyphBox box, LineFit line) {
    float top, bottom;
    expectedExtent(c, line.xHeight, &top, &bottom);
    float dTop = (line.baseline - (float)box.y0) / line.capital - top;
    float dBottom = (line.baseline - (float)(box.y1 + 1)) / line.capital - bottom;
    float pixel = PIXEL_SD / line.capital;
    return MISFIT + expf(-0.5f * (dTop * dTop + dBottom * dBottom) / (FONT_SD * FONT_SD + pixel * pixel));
}

/**
 * How well a line explains all the glyphs on it.
 * @param probs  Probabilities, one row per glyph.
 * @param boxes  Where the glyphs are.
 * @param n  Number of glyphs.
 * @param charMap  Character of each class.
 * @param classes  Its length.
 * @param line  Heights to try.
 * @return A log likelihood; higher is better.
 */
static float lineScore(const float *probs, const GlyphBox *boxes, int n, const char *charMap, int classes, LineFit line) {
    float prior = (line.xHeight - XHEIGHT_MEAN) / XHEIGHT_SD;
    float score = -0.5f * prior * prior;
    for (int i = 0; i < n; i++) {
        float sum = 1e-12f;
        for (int c = 0; c < classes; c++) {
            float p = probs[i * classes + c];
            if (p > MIN_PROB) sum += p * fitOf(charMap[c], boxes[i], line);
        }
        score += logf(sum);
    }
    return score;
}

/** Scales a row of probabilities to sum to 1, unless they are all 0. */
static void normalizeRow(float *row, int classes) {
    float sum = 0.0f;
    for (int c = 0; c < classes; c++) sum += row[c];
    if (sum > 0.0f) for (int c = 0; c < classes; c++) row[c] /= sum;
}

void lineLayoutRescore(float *probs, const GlyphBox *boxes, int n, const char *charMap) {
    int classes = (int)strlen(charMap);
    if (n < 1 || !strpbrk(charMap, "abcdefghijklmnopqrstuvwxyz")) return;

    for (int i = 0; i < n; i++) {
        float *row = probs + i * classes;
        for (int c = 0; c < classes; c++) row[c] = powf(row[c], 1.0f / TEMPERATURE);
        normalizeRow(row, classes);
    }

    // Some glyph stands on the baseline, and some glyph is as tall as a capital or as an 'x'
    LineFit best = { 0 };
    float bestScore = -INFINITY;
    int found = 0;
    for (int b = 0; b < n; b++) {
        int seen = 0;
        for (int k = 0; k < b && !seen; k++) seen = boxes[k].y1 == boxes[b].y1;
        if (seen) continue;
        for (int t = 0; t < n; t++) {
            seen = 0;
            for (int k = 0; k < t && !seen; k++) seen = boxes[k].y0 == boxes[t].y0;
            float height = (float)(boxes[b].y1 + 1 - boxes[t].y0);
            if (seen || height < 2.0f) continue;
            for (float x = XHEIGHT_MEAN - 3 * XHEIGHT_SD; x < XHEIGHT_MEAN + 3.5f * XHEIGHT_SD; x += XHEIGHT_SD) {
                LineFit fits[2] = { { (float)(boxes[b].y1 + 1), height, x }, { (float)(boxes[b].y1 + 1), height / x, x } };
                for (int f = 0; f < 2; f++) {
                    float score = lineScore(probs, boxes, n, charMap, classes, fits[f]);
                    if (score > bestScore) { bestScore = score; best = fits[f]; found = 1; }
                }
            }
        }
    }
    if (!found) return;

    for (int i = 0; i < n; i++) {
        float *row = probs + i * classes;
        for (int c = 0; c < classes; c++) row[c] *= fitOf(charMap[c], boxes[i], best);
        normalizeRow(row, classes);
    }
}
