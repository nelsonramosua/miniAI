/**
 * @file
 * @brief From an image to the input of a network, and the steps in between: gray, threshold, polarity.
 */
#ifndef IMAGE_PREPROCESS_H
#define IMAGE_PREPROCESS_H

#include "ImageLoader.h"

/** Config of preprocessing. */
typedef struct {
    int targetSize;      ///< Target size (pex, 8 for 8x8, 5 for 5x5)
    float threshold;     ///< UNUSED: Otsu is computed internally. Kept for ABI compatibility.
    int invertColors;    ///< -1 = auto-detect, 1 = source is dark-on-light, 0 = source is light-on-dark
} PreprocessConfig;

/**
 * Converts a RawImage to an array of floats normalized to ink = 1, background = 0, the same convention
 * segmentPhrase() produces. All the ink of the image is taken as one glyph, see glyphNormalize().
 * @return targetSize x targetSize floats, to free(), or NULL if out of memory.
 */
float* imagePreprocess(RawImage *img, PreprocessConfig cfg);

/** Converts an RGB pixel to grayscale using the luminance formula. */
uint8_t rgbToGray(uint8_t r, uint8_t g, uint8_t b);

/**
 * Converts an image to grayscale, if needed. Images with 2 channels are not converted: the result has the
 * right size but its content is undefined.
 * @return One byte per pixel (caller must free result), or NULL with a message if out of memory.
 */
uint8_t* convertToGrayscale(RawImage *img);

/**
 * Whether the text is dark on a light background: compares the border of the image, which is background, with
 * its Otsu threshold.
 * @return 1 if the image border is light, 0 otherwise.
 */
int isDarkOnLight(const uint8_t *gray, int width, int height);

/** Swaps dark and light in place. */
void invertGray(uint8_t *gray, int totalPixels);

/**
 * Calculates Otsu's threshold for binarization, the level that best separates dark from light pixels.
 * For images with only 2 values it is raised by one, so that the darker value lies below it.
 * @return The threshold, 128 if all pixels are the same.
 */
uint8_t calculateOtsuThreshold(const uint8_t *gray, int totalPixels);

#endif