/**
 * @file
 * @brief Histogram of Oriented Gradients (HOG) feature extraction. No command uses it yet.
 */
#ifndef HOG_H
#define HOG_H

#include "ImageLoader.h"
#include "ImagePreprocess.h"

// ============================================================================
// Histogram of Oriented Gradients (HOG) Feature Extraction
// ============================================================================

/** HOG configuration. */
typedef struct {
    int cellSize;       ///< Cell size in pixels (default: 4)
    int blockSize;      ///< Block size in cells (default: 2)
    int numBins;        ///< Number of orientation bins (default: 9)
    int blockStride;    ///< Block stride in cells (default: 1)
    int signed_;        ///< Meant to choose signed gradients (0-360); not used, gradients are always unsigned (0-180)
} HOGConfig;

/** Default HOG config, suitable for character recognition. */
static inline HOGConfig defaultHOGConfig(void) {
    return (HOGConfig){
        .cellSize = 4,
        .blockSize = 2,
        .numBins = 9,
        .blockStride = 1,
        .signed_ = 0  // Unsigned (0-180 degrees)
    };
}

/** HOG feature descriptor result. Free with hogFree(). */
typedef struct {
    float *features;    ///< Feature vector, block by block; NULL after a failure
    int numFeatures;    ///< Total number of features
    int numCellsX;      ///< Number of cells horizontally
    int numCellsY;      ///< Number of cells vertically
    int numBlocksX;     ///< Number of blocks horizontally
    int numBlocksY;     ///< Number of blocks vertically
} HOGDescriptor;

// ============================================================================
// HOG Functions
// ============================================================================

/**
 * Computes HOG features from a grayscale image. An image with fewer cells than a block, on either side, is
 * measured with other cells and blocks, after a warning.
 * @param grayImage  Pixels [height x width].
 * @param width,height  Size of the image, at least 2x2.
 * @param cfg  Configuration.
 * @return The descriptor; free it with hogFree(). `features` is NULL if memory ran out.
 */
HOGDescriptor hogCompute(float *grayImage, int width, int height, HOGConfig cfg);

/**
 * Computes the number of HOG features for given image dimensions. It does not know about the other
 * configuration that hogCompute() uses for small images, so for them the two can differ.
 */
int hogFeatureSize(int width, int height, HOGConfig cfg);

/** Frees the features of a descriptor, not the descriptor itself. NULL is allowed. */
void hogFree(HOGDescriptor *hog);

// ============================================================================
// Convenience Functions
// ============================================================================

/**
 * Computes HOG from a RawImage, turned to gray from 0 to 1.
 * @return As in hogCompute().
 */
HOGDescriptor hogFromImage(RawImage *img, HOGConfig cfg);

/**
 * Computes HOG from a preprocessed float array (assumes a square image).
 * @return As in hogCompute().
 */
HOGDescriptor hogFromProcessed(float *data, int gridSize, HOGConfig cfg);

/**
 * Preprocesses an image and computes HOG features in one step.
 * @param img  Image; stays with the caller.
 * @param cfg  Configuration.
 * @param targetSize  Side of the preprocessed image.
 * @param[out] numFeatures  Length of the result, 0 on failure.
 * @return The feature vector (caller must free), or NULL on failure.
 */
float* imageToHOGFeatures(RawImage *img, HOGConfig cfg, int targetSize, int *numFeatures);

#endif // HOG_H
