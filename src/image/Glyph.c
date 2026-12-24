/**
 * @file
 * @brief Scales glyphs to the input of a network.
 */
#include "../../headers/image/Glyph.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define GLYPH_FILL (2.0f / 3.0f)   ///< Share of the grid taken by the glyph's longer side

/** Length of the overlap between [a0, a1] and pixel [p, p + 1]. */
static float overlap(float a0, float a1, int p) {
    float lo = a0 > (float)p ? a0 : (float)p;
    float hi = a1 < (float)(p + 1) ? a1 : (float)(p + 1);
    return hi > lo ? hi - lo : 0.0f;
}

/**
 * Mean ink in the source rectangle, weighting partly covered pixels. Outside the box there is no ink.
 * @param gray  Image, dark on light.
 * @param width  Pixels per row.
 * @param box  The glyph.
 * @param x0,y0,x1,y1  Rectangle, in pixel edges: pixel p spans [p, p + 1].
 * @return Ink from 0 (white) to 1 (black).
 */
static float averageInk(const uint8_t *gray, int width, GlyphBox box, float x0, float y0, float x1, float y1) {
    int px0 = (int)floorf(x0), px1 = (int)ceilf(x1) - 1;
    int py0 = (int)floorf(y0), py1 = (int)ceilf(y1) - 1;
    if (px0 < box.x0) px0 = box.x0;
    if (py0 < box.y0) py0 = box.y0;
    if (px1 > box.x1) px1 = box.x1;
    if (py1 > box.y1) py1 = box.y1;

    float ink = 0.0f;
    for (int y = py0; y <= py1; y++) {
        float wy = overlap(y0, y1, y);
        for (int x = px0; x <= px1; x++)
            ink += wy * overlap(x0, x1, x) * (float)(255 - gray[y * width + x]);
    }
    return ink / (255.0f * (x1 - x0) * (y1 - y0));
}

void stretchPaper(uint8_t *gray, int count, uint8_t threshold) {
    long histogram[256] = {0}, light = 0, below = 0;
    for (int i = 0; i < count; i++) if (gray[i] >= threshold) { histogram[gray[i]]++; light++; }
    if (light == 0) return;
    int paper = 0;   // median of the light pixels
    while ((below += histogram[paper]) * 2 < light) paper++;
    if (paper == 0) return;
    for (int i = 0; i < count; i++) {
        int v = gray[i] * 255 / paper;
        gray[i] = (uint8_t)(v > 255 ? 255 : v);
    }
}

/**
 * Darkness of the glyph's core, from 0 to 1: the 90th percentile of its ink pixels, so specks do not count. 1
 * if there is no ink.
 */
static float fullInk(const uint8_t *gray, int width, GlyphBox box, uint8_t threshold) {
    long histogram[256] = {0}, count = 0, seen = 0;
    for (int y = box.y0; y <= box.y1; y++)
        for (int x = box.x0; x <= box.x1; x++)
            if (gray[y * width + x] < threshold) { histogram[gray[y * width + x]]++; count++; }
    if (count == 0) return 1.0f;
    int v = 0;
    while ((seen += histogram[v]) * 10 < count) v++;
    return (float)(255 - v) / 255.0f;
}

float* glyphNormalize(const uint8_t *gray, int imageWidth, GlyphBox box, uint8_t threshold, int size) {
    float *out = malloc((size_t)size * (size_t)size * sizeof(float));
    if (!out) { fprintf(stderr, "Error: failed to allocate glyph buffer\n"); return NULL; }

    // Centre of mass, in pixel-edge coordinates (pixel p spans [p, p + 1])
    double sumX = 0, sumY = 0;
    long count = 0;
    for (int y = box.y0; y <= box.y1; y++)
        for (int x = box.x0; x <= box.x1; x++)
            if (gray[y * imageWidth + x] < threshold) {
                sumX += x + 0.5;
                sumY += y + 0.5;
                count++;
            }
    float centreX = count ? (float)(sumX / (double)count) : (float)(box.x0 + box.x1 + 1) / 2.0f;
    float centreY = count ? (float)(sumY / (double)count) : (float)(box.y0 + box.y1 + 1) / 2.0f;

    float ink = fullInk(gray, imageWidth, box, threshold);
    if (ink < 0.05f) ink = 0.05f;
    int w = box.x1 - box.x0 + 1, h = box.y1 - box.y0 + 1;
    float side = (float)(w > h ? w : h) / GLYPH_FILL;
    float step = side / (float)size;
    float left = centreX - side / 2.0f, top = centreY - side / 2.0f;

    for (int y = 0; y < size; y++)
        for (int x = 0; x < size; x++) {
            float v = averageInk(gray, imageWidth, box, left + (float)x * step, top + (float)y * step,
                                 left + (float)(x + 1) * step, top + (float)(y + 1) * step) / ink;
            // Mild contrast stretch, then a gamma curve for firmer stroke edges
            v = (v - 0.15f) / 0.75f;
            v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
            out[y * size + x] = powf(v, 0.85f);
        }
    return out;
}
