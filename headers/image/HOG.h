#ifndef HOG_H
#define HOG_H

#include "ImageLoader.h"
#include "ImagePreprocess.h"

// ============================================================================
// Histogram of Oriented Gradients (HOG) Feature Extraction
// ============================================================================

// HOG configuration
typedef struct {
    int cellSize;       // Cell size in pixels (default: 4)
    int blockSize;      // Block size in cells (default: 2)
    int numBins;        // Number of orientation bins (default: 9)
    int blockStride;    // Block stride in cells (default: 1)
    int signed_;        // Use signed gradients (0-360) or unsigned (0-180)
} HOGConfig;

// Create default HOG config suitable for character recognition
static inline HOGConfig defaultHOGConfig(void) {
    return (HOGConfig){
        .cellSize = 4,
        .blockSize = 2,
        .numBins = 9,
        .blockStride = 1,
        .signed_ = 0  // Unsigned (0-180 degrees)
    };
}

// HOG feature descriptor result
typedef struct {
    float *features;    // Feature vector
    int numFeatures;    // Total number of features
    int numCellsX;      // Number of cells horizontally
    int numCellsY;      // Number of cells vertically
    int numBlocksX;     // Number of blocks horizontally
    int numBlocksY;     // Number of blocks vertically
} HOGDescriptor;

// ============================================================================
// HOG Functions
// ============================================================================

// Compute HOG features from a grayscale image
// Input: grayscale pixel array, dimensions, config
// Returns: HOGDescriptor (caller must free features)
HOGDescriptor hogCompute(float *grayImage, int width, int height, HOGConfig cfg);

// Compute HOG feature size for given image dimensions
int hogFeatureSize(int width, int height, HOGConfig cfg);

// Free HOGDescriptor
void hogFree(HOGDescriptor *hog);

// ============================================================================
// Convenience Functions
// ============================================================================

// Compute HOG from RawImage
HOGDescriptor hogFromImage(RawImage *img, HOGConfig cfg);

// Compute HOG from preprocessed float array (assumes square image)
HOGDescriptor hogFromProcessed(float *data, int gridSize, HOGConfig cfg);

// Preprocess image and compute HOG features in one step
// Returns feature vector (caller must free), sets numFeatures
float* imageToHOGFeatures(RawImage *img, HOGConfig cfg, int targetSize, int *numFeatures);

#endif // HOG_H
