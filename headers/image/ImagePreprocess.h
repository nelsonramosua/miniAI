#ifndef IMAGE_PREPROCESS_H
#define IMAGE_PREPROCESS_H

#include "ImageLoader.h"

// Config of preprocessing
typedef struct {
    int targetSize;      // Target size (pex, 8 for 8x8, 5 for 5x5)
    float threshold;     // UNUSED: Otsu is computed internally. Kept for ABI compatibility.
    int invertColors;    // -1 = auto-detect, 1 = source is dark-on-light, 0 = source is light-on-dark
} PreprocessConfig;

// Converts RawImage to array of floats normalized to ink = 1, background = 0,
// the same convention segmentPhrase() produces
float* imagePreprocess(RawImage *img, PreprocessConfig cfg);

// Convert RGB pixel to grayscale using luminance formula
uint8_t rgbToGray(uint8_t r, uint8_t g, uint8_t b);

// Convert image to grayscale (caller must free result)
uint8_t* convertToGrayscale(RawImage *img);

// Calculate Otsu's threshold for binarization
uint8_t calculateOtsuThreshold(const uint8_t *gray, int totalPixels);

#endif