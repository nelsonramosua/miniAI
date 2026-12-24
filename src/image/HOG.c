/**
 * @file
 * @brief Histogram of Oriented Gradients (HOG) feature extraction.
 */
#include "../../headers/image/HOG.h"
#include "../../headers/image/ImagePreprocess.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

// ============================================================================
// Helper Functions
// ============================================================================

#ifndef M_PI
/** For systems whose math.h does not have it. */
#define M_PI 3.14159265358979323846
#endif

/**
 * Computes gradient magnitude and orientation for each pixel, from the difference between its neighbours.
 * @param image  Pixels [height x width].
 * @param width,height  Its size, at least 2x2.
 * @param[out] magnitude  One value per pixel.
 * @param[out] orientation  One angle per pixel, in degrees from 0 to 180.
 */
static void computeGradients(float *image, int width, int height,
                             float *magnitude, float *orientation) {
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = y * width + x;
            
            // Gradient from the difference between neighbours
            float gx = 0, gy = 0;
            
            // Gradient in x direction
            if (x > 0 && x < width - 1) {
                gx = image[y * width + (x + 1)] - image[y * width + (x - 1)];
            } else if (x == 0) {
                gx = image[y * width + 1] - image[y * width];
            } else {
                gx = image[y * width + (width - 1)] - image[y * width + (width - 2)];
            }
            
            // Gradient in y direction
            if (y > 0 && y < height - 1) {
                gy = image[(y + 1) * width + x] - image[(y - 1) * width + x];
            } else if (y == 0) {
                gy = image[width + x] - image[x];
            } else {
                gy = image[(height - 1) * width + x] - image[(height - 2) * width + x];
            }
            
            magnitude[idx] = sqrtf(gx * gx + gy * gy);
            
            // Orientation in radians, then convert to degrees
            float angle = atan2f(gy, gx);
            angle = angle * 180.0f / (float)M_PI;
            
            // Convert to unsigned orientation (0-180 degrees)
            if (angle < 0) angle += 180.0f;
            if (angle >= 180.0f) angle -= 180.0f;
            
            orientation[idx] = angle;
        }
    }
}

/**
 * Computes the histogram for a single cell. Each pixel is shared between the two bins nearest to its angle.
 * @param magnitude,orientation  From computeGradients().
 * @param width,height  Size of the image.
 * @param cellX,cellY  The cell, counted in cells.
 * @param cellSize  Its side in pixels.
 * @param numBins  Bins over 180 degrees.
 * @param[out] histogram  numBins values.
 */
static void computeCellHistogram(float *magnitude, float *orientation,
                                  int width, int height,
                                  int cellX, int cellY, int cellSize,
                                  int numBins, float *histogram) {
    float binWidth = 180.0f / (float)numBins;
    
    // Initialize histogram
    for (int i = 0; i < numBins; i++) {
        histogram[i] = 0.0f;
    }
    
    int startX = cellX * cellSize;
    int startY = cellY * cellSize;
    
    for (int dy = 0; dy < cellSize; dy++) {
        for (int dx = 0; dx < cellSize; dx++) {
            int x = startX + dx;
            int y = startY + dy;
            
            if (x >= width || y >= height) continue;
            
            int idx = y * width + x;
            float mag = magnitude[idx];
            float angle = orientation[idx];
            
            // Linear interpolation between the two nearest bins
            float binPos = angle / binWidth;
            int bin0 = (int)binPos % numBins;
            int bin1 = (bin0 + 1) % numBins;
            float weight1 = binPos - (int)binPos;
            float weight0 = 1.0f - weight1;
            
            histogram[bin0] += mag * weight0;
            histogram[bin1] += mag * weight1;
        }
    }
}

/** L2-normalizes the `size` values of a block in place. */
static void normalizeBlock(float *block, int size) {
    float sum = 0.0f;
    float epsilon = 1e-6f;
    
    for (int i = 0; i < size; i++) {
        sum += block[i] * block[i];
    }
    
    float norm = sqrtf(sum + epsilon);
    
    for (int i = 0; i < size; i++) {
        block[i] /= norm;
    }
}

// ============================================================================
// Main HOG Functions
// ============================================================================

int hogFeatureSize(int width, int height, HOGConfig cfg) {
    int numCellsX = width / cfg.cellSize;
    int numCellsY = height / cfg.cellSize;
    
    int numBlocksX = (numCellsX - cfg.blockSize) / cfg.blockStride + 1;
    int numBlocksY = (numCellsY - cfg.blockSize) / cfg.blockStride + 1;
    
    if (numBlocksX <= 0) numBlocksX = 1;
    if (numBlocksY <= 0) numBlocksY = 1;
    
    int featuresPerBlock = cfg.blockSize * cfg.blockSize * cfg.numBins;
    
    return numBlocksX * numBlocksY * featuresPerBlock;
}

/**
 * Computes the histogram of every cell.
 * @param grayImage  Pixels [height x width].
 * @param width,height  Size of the image, at least 2x2.
 * @param cellsX,cellsY  Number of cells.
 * @param cfg  Configuration.
 * @return Histograms [cellsY x cellsX x bins], to free(), or NULL if out of memory.
 */
static float* cellHistograms(float *grayImage, int width, int height, int cellsX, int cellsY, HOGConfig cfg) {
    size_t pixels = (size_t)width * (size_t)height;
    float *magnitude = malloc(pixels * sizeof(float)), *orientation = malloc(pixels * sizeof(float));
    float *cells = malloc((size_t)cellsX * (size_t)cellsY * (size_t)cfg.numBins * sizeof(float));
    if (magnitude && orientation && cells) {
        computeGradients(grayImage, width, height, magnitude, orientation);
        for (int cy = 0; cy < cellsY; cy++)
            for (int cx = 0; cx < cellsX; cx++)
                computeCellHistogram(magnitude, orientation, width, height, cx, cy, cfg.cellSize, cfg.numBins,
                                     &cells[(cy * cellsX + cx) * cfg.numBins]);
    } else {
        free(cells);
        cells = NULL;
    }
    free(magnitude);
    free(orientation);
    return cells;
}

HOGDescriptor hogCompute(float *grayImage, int width, int height, HOGConfig cfg) {
    int cellsX = width / cfg.cellSize, cellsY = height / cfg.cellSize;
    if (cellsX < cfg.blockSize || cellsY < cfg.blockSize) {
        fprintf(stderr, "Warning: Image too small for HOG config. "
                "Cells: %dx%d, Block size: %d\n", cellsX, cellsY, cfg.blockSize);
        cfg.cellSize = width / 2 < 2 ? 2 : width / 2;
        cfg.blockSize = 1;
        cellsX = width / cfg.cellSize;
        cellsY = height / cfg.cellSize;
    }
    int blocksX = (cellsX - cfg.blockSize) / cfg.blockStride + 1, blocksY = (cellsY - cfg.blockSize) / cfg.blockStride + 1;
    if (blocksX <= 0) blocksX = 1;
    if (blocksY <= 0) blocksY = 1;
    int blockFeatures = cfg.blockSize * cfg.blockSize * cfg.numBins;
    HOGDescriptor result = { .numFeatures = blocksX * blocksY * blockFeatures, .numCellsX = cellsX, .numCellsY = cellsY,
                             .numBlocksX = blocksX, .numBlocksY = blocksY };

    float *cells = cellHistograms(grayImage, width, height, cellsX, cellsY, cfg);
    result.features = cells ? calloc((size_t)result.numFeatures, sizeof(float)) : NULL;
    if (!result.features) {
        fprintf(stderr, "Error: Failed to allocate HOG features\n");
        free(cells);
        result.numFeatures = 0;
        return result;
    }

    // Each block has the histograms of its cells, normalized together
    float *block = result.features;
    for (int by = 0; by < blocksY; by++)
        for (int bx = 0; bx < blocksX; bx++, block += blockFeatures) {
            float *to = block;
            for (int cy = by * cfg.blockStride; cy < by * cfg.blockStride + cfg.blockSize; cy++)
                for (int cx = bx * cfg.blockStride; cx < bx * cfg.blockStride + cfg.blockSize; cx++) {
                    if (cx >= cellsX || cy >= cellsY) continue;
                    memcpy(to, &cells[(cy * cellsX + cx) * cfg.numBins], (size_t)cfg.numBins * sizeof(float));
                    to += cfg.numBins;
                }
            normalizeBlock(block, blockFeatures);
        }
    free(cells);
    return result;
}

void hogFree(HOGDescriptor *hog) {
    if (hog && hog->features) {
        free(hog->features);
        hog->features = NULL;
        hog->numFeatures = 0;
    }
}

// ============================================================================
// Convenience Functions
// ============================================================================

HOGDescriptor hogFromImage(RawImage *img, HOGConfig cfg) {
    HOGDescriptor result = {0};
    
    // Convert to grayscale
    uint8_t *gray = convertToGrayscale(img);
    if (!gray) return result;
    
    // Convert to float (0-1 range)
    int size = img->width * img->height;
    float *grayFloat = malloc((size_t)size * sizeof(float));
    if (!grayFloat) {
        free(gray);
        return result;
    }
    
    for (int i = 0; i < size; i++) {
        grayFloat[i] = (float)gray[i] / 255.0f;
    }
    free(gray);
    
    result = hogCompute(grayFloat, img->width, img->height, cfg);
    free(grayFloat);
    
    return result;
}

HOGDescriptor hogFromProcessed(float *data, int gridSize, HOGConfig cfg) {
    return hogCompute(data, gridSize, gridSize, cfg);
}

float* imageToHOGFeatures(RawImage *img, HOGConfig cfg, int targetSize, int *numFeatures) {
    // First preprocess the image
    PreprocessConfig prepCfg = {
        .targetSize = targetSize,
        .threshold = 0.5f,
        .invertColors = -1  // Auto-detect
    };
    
    float *processed = imagePreprocess(img, prepCfg);
    if (!processed) {
        *numFeatures = 0;
        return NULL;
    }
    
    // Compute HOG
    HOGDescriptor hog = hogFromProcessed(processed, targetSize, cfg);
    free(processed);
    
    if (!hog.features) {
        *numFeatures = 0;
        return NULL;
    }
    
    *numFeatures = hog.numFeatures;
    return hog.features;  // Caller takes ownership
}
