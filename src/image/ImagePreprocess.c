/**
 * @file
 * @brief From an image to the input of a network, and the steps in between.
 */
#include "../../headers/image/ImagePreprocess.h"
#include "../../headers/image/Glyph.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

uint8_t rgbToGray(uint8_t r, uint8_t g, uint8_t b) {
    return (uint8_t)(0.299f * r + 0.587f * g + 0.114f * b);
}

uint8_t* convertToGrayscale(const RawImage *img) {
    int totalPixels = img->width * img->height;
    uint8_t *gray = (uint8_t*)malloc((size_t)totalPixels);
    if (!gray) { fprintf(stderr, "Error: failed to allocate grayscale buffer\n"); return NULL; }

    if (img->channels == 1) {
        // already grayscale
        memcpy(gray, img->data, (size_t)totalPixels);
    } else if (img->channels >= 3) {
        // convert RGB(A) to grayscale
        for (int i = 0; i < totalPixels; i++) {
            int idx = i * img->channels;
            gray[i] = rgbToGray( img->data[idx], img->data[idx + 1], img->data[idx + 2]);
        }
    } else {
        for (int i = 0; i < totalPixels; i++) gray[i] = img->data[(ptrdiff_t)i * img->channels];   // gray and alpha
    }

    return gray;
}

uint8_t calculateOtsuThreshold(const uint8_t *gray, int totalPixels) {
    int histogram[256] = {0};

    // build histogram
    for (int i = 0; i < totalPixels; i++) histogram[gray[i]]++;

    // total weighted sum
    float sum = 0;
    for (int i = 0; i < 256; i++) sum += (float)(i * histogram[i]);

    float sumB = 0;
    int wB = 0;
    float maxVariance = 0;
    uint8_t threshold = 128;  // default fallback

    // find threshold that maximizes between-class variance
    for (int i = 0; i < 256; i++) {
        wB += histogram[i];
        if (wB == 0) continue;

        int wF = totalPixels - wB;
        if (wF == 0) break;

        sumB += (float)(i * histogram[i]);
        float mB = sumB / (float)wB;
        float mF = (sum - sumB) / (float)wF;

        float variance = (float)wB * (float)wF * (mB - mF) * (mB - mF);

        if (variance > maxVariance) {
            maxVariance = variance;
            threshold = (uint8_t)i;
        }
    }

    // for binary images (only 2 values), threshold needs adjustment
    // if threshold equals the min value, we need to use threshold+1
    // to ensure pixels AT!! the threshold are classified as foreground
    // this handles the edge case where Otsu returns 0 for black/white images
    if (threshold < 255 && histogram[threshold] > 0) {
        // check if this is effectively a binary image
        int nonZeroLevels = 0;
        for (int i = 0; i < 256; i++) if (histogram[i] > 0) nonZeroLevels++;
        if (nonZeroLevels <= 2) 
            threshold++;  // shift threshold to include the lower value as foreground
    }

    return threshold;
}

/** Bounds of all ink (pixels below threshold), or the full image if there is none. */
static GlyphBox findInkBox(const uint8_t *gray, int width, int height, uint8_t threshold) {
    GlyphBox box = { width, height, -1, -1 };
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            if (gray[y * width + x] >= threshold) continue;
            if (x < box.x0) box.x0 = x;
            if (x > box.x1) box.x1 = x;
            if (y < box.y0) box.y0 = y;
            if (y > box.y1) box.y1 = y;
        }
    if (box.x1 < 0) box = (GlyphBox){ 0, 0, width - 1, height - 1 };
    return box;
}

int isDarkOnLight(const uint8_t *gray, int width, int height) {
    // the image border is background
    float borderSum = 0.0f;
    int borderCount = 0;
    for (int x = 0; x < width; x++) {
        borderSum += gray[x];
        borderSum += gray[(height - 1) * width + x];
        borderCount += 2;
    }
    for (int y = 1; y < height - 1; y++) {
        borderSum += gray[y * width];
        borderSum += gray[y * width + (width - 1)];
        borderCount += 2;
    }
    // Compare with the image's own light and dark, not with mid-grey: white text on cyan is light on dark
    return borderSum / (float)borderCount > (float)calculateOtsuThreshold(gray, width * height);
}

void invertGray(uint8_t *gray, int totalPixels) {
    for (int i = 0; i < totalPixels; i++) gray[i] = 255 - gray[i];
}

float* imagePreprocess(RawImage *img, PreprocessConfig cfg) {
    uint8_t *gray = convertToGrayscale(img);
    if (!gray) return NULL;

    // glyphNormalize() wants dark ink on a light background
    int darkOnLight = cfg.invertColors >= 0 ? cfg.invertColors : isDarkOnLight(gray, img->width, img->height);
    if (!darkOnLight) invertGray(gray, img->width * img->height);

    int total = img->width * img->height;
    stretchPaper(gray, total, calculateOtsuThreshold(gray, total));
    uint8_t threshold = calculateOtsuThreshold(gray, total);
    GlyphBox box = findInkBox(gray, img->width, img->height, threshold);
    float *normalized = glyphNormalize(gray, img->width, box, threshold, cfg.targetSize);
    free(gray);
    return normalized;
}
