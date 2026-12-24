/**
 * @file
 * @brief Histogram of Oriented Gradients (HOG) feature extraction. No command uses it yet.
 */
#ifndef HOG_H
#define HOG_H


// ============================================================================
// Histogram of Oriented Gradients (HOG) Feature Extraction
// ============================================================================

/** HOG configuration. */
typedef struct {
    int cellSize;       ///< Cell size in pixels (default: 2)
    int blockSize;      ///< Block size in cells (default: 2)
    int numBins;        ///< Number of orientation bins (default: 9)
    int blockStride;    ///< Block stride in cells (default: 1)
} HOGConfig;

/** Default config, for letters of 8x8 or 16x16 pixels. */
static inline HOGConfig defaultHOGConfig(void) {
    return (HOGConfig){
        .cellSize = 2,
        .blockSize = 2,
        .numBins = 9,
        .blockStride = 1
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
HOGDescriptor hogCompute(const float *grayImage, int width, int height, HOGConfig cfg);

/**
 * Computes the number of HOG features for given image dimensions. It does not know about the other
 * configuration that hogCompute() uses for small images, so for them the two can differ.
 */
int hogFeatureSize(int width, int height, HOGConfig cfg);

/** Frees the features of a descriptor, not the descriptor itself. NULL is allowed. */
void hogFree(HOGDescriptor *hog);

#endif // HOG_H
