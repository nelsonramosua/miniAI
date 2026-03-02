#include "../../headers/image/Segmenter.h"
#include "../../headers/image/ImagePreprocess.h"  // shared utility functions
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

// init capacity for character sequence
#define INITIAL_CAPACITY 32
#define MAX_COMPONENTS 2048

// Special marker for newlines (uses a specific address that won't be a valid malloc)
#define NEWLINE_MARKER ((float*)(uintptr_t)0x1)

typedef struct {
    int left;
    int right;
} CharBounds;

typedef struct {
    int top;
    int bottom;
} LineBounds;

// Connected component bounding box
typedef struct {
    int left, right, top, bottom;
    int pixelCount;  // Number of pixels in this component
    int label;       // Component label
} ComponentBox;

// check if background is light (should invert for dark-on-light text, i hope)
static int shouldInvertColors(uint8_t *gray, int width, int height) {
    float borderSum = 0;
    int borderCount = 0;

    // sample border pixels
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

    float avgBorder = borderSum / borderCount;
    return (avgBorder > 128) ? 1 : 0;
}

// compute vertical projection (sum of foreground pixels per column)
static int* computeVerticalProjection(uint8_t *binary, int width, int height) {
    int *projection = (int*)calloc(width, sizeof(int));
    if (!projection) { fprintf(stderr, "Error: Failed to allocate projection array\n"); return NULL; }

    for (int x = 0; x < width; x++) 
        for (int y = 0; y < height; y++) 
            if (binary[y * width + x] == 1) 
                projection[x]++;

    return projection;
}

// compute vertical projection for a specific row range (for line-by-line segmentation)
static int* computeVerticalProjectionInRange(uint8_t *binary, int width, int startY, int endY) {
    int *projection = (int*)calloc(width, sizeof(int));
    if (!projection) { fprintf(stderr, "Error: Failed to allocate projection array\n"); return NULL; }

    for (int x = 0; x < width; x++) 
        for (int y = startY; y <= endY; y++) 
            if (binary[y * width + x] == 1) 
                projection[x]++;

    return projection;
}

// compute horizontal projection (sum of foreground pixels per row)
static int* computeHorizontalProjection(uint8_t *binary, int width, int height) {
    int *projection = (int*)calloc(height, sizeof(int));
    if (!projection) { fprintf(stderr, "Error: Failed to allocate horizontal projection array\n"); return NULL; }

    for (int y = 0; y < height; y++) 
        for (int x = 0; x < width; x++) 
            if (binary[y * width + x] == 1) 
                projection[y]++;

    return projection;
}

// find line boundaries from horizontal projection
// returns an array of LineBounds, sets *numLines
static LineBounds* findLineBoundaries(int *projection, int height, int minLineHeight, int *numLines) {
    int capacity = INITIAL_CAPACITY;
    LineBounds *bounds = (LineBounds*)malloc(capacity * sizeof(LineBounds));
    if (!bounds) { fprintf(stderr, "Error: Failed to allocate line bounds array\n"); return NULL; }

    int count = 0;
    int inLine = 0;
    int lineStart = 0;

    for (int y = 0; y < height; y++) {
        if (projection[y] > 0) {
            if (!inLine) {
                // starting a new line
                lineStart = y;
                inLine = 1;
            }
        } else {
            // empty row
            if (inLine) {
                // ending a line
                int lineHeight = y - lineStart;
                if (lineHeight >= minLineHeight) {
                    // valid line
                    if (count >= capacity) {
                        capacity *= 2;
                        LineBounds *newBounds = realloc(bounds, capacity * sizeof(LineBounds));
                        if (!newBounds) { free(bounds); return NULL; }
                        bounds = newBounds;
                    }
                    bounds[count].top = lineStart;
                    bounds[count].bottom = y - 1;
                    count++;
                }
                inLine = 0;
            }
        }
    }

    // handle line that extends to bottom
    if (inLine) {
        int lineHeight = height - lineStart;
        if (lineHeight >= minLineHeight) {
            if (count >= capacity) {
                capacity *= 2;
                LineBounds *newBounds = realloc(bounds, capacity * sizeof(LineBounds));
                if (!newBounds) { free(bounds); return NULL; }
                bounds = newBounds;
            }
            bounds[count].top = lineStart;
            bounds[count].bottom = height - 1;
            count++;
        }
    }

    *numLines = count;
    return bounds;
}

// ============================================================================
// Connected Component Analysis (CCA) - more robust than projection-based
// Uses Union-Find for efficient labeling
// ============================================================================

// Union-Find parent array operations
static int findRoot(int *parent, int i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];  // Path compression
        i = parent[i];
    }
    return i;
}

static void unionLabels(int *parent, int a, int b) {
    int rootA = findRoot(parent, a);
    int rootB = findRoot(parent, b);
    if (rootA != rootB) {
        if (rootA < rootB) parent[rootB] = rootA;
        else parent[rootA] = rootB;
    }
}

// Comparator for sorting components by left edge
static int compareComponentsByLeft(const void *a, const void *b) {
    const ComponentBox *ca = (const ComponentBox *)a;
    const ComponentBox *cb = (const ComponentBox *)b;
    return ca->left - cb->left;
}

// Connected component labeling using two-pass algorithm
// Returns array of ComponentBox, sets *numComponents
// Only processes pixels within the specified line bounds (lineTop to lineBottom)
static ComponentBox* findConnectedComponents(uint8_t *binary, int width, int height,
                                              int lineTop, int lineBottom,
                                              int minPixels, int *numComponents) {
    int lineHeight = lineBottom - lineTop + 1;
    int *labels = (int*)calloc((size_t)width * (size_t)lineHeight, sizeof(int));
    int *parent = (int*)malloc(MAX_COMPONENTS * sizeof(int));
    if (!labels || !parent) {
        free(labels);
        free(parent);
        return NULL;
    }
    
    for (int i = 0; i < MAX_COMPONENTS; i++) parent[i] = i;
    
    int nextLabel = 1;
    
    // First pass: assign temporary labels
    for (int y = 0; y < lineHeight; y++) {
        int imgY = lineTop + y;
        for (int x = 0; x < width; x++) {
            if (binary[imgY * width + x] != 1) continue;  // Skip background
            
            int idx = y * width + x;
            int leftLabel = (x > 0) ? labels[y * width + (x - 1)] : 0;
            int topLabel = (y > 0) ? labels[(y - 1) * width + x] : 0;
            int topLeftLabel = (x > 0 && y > 0) ? labels[(y - 1) * width + (x - 1)] : 0;
            int topRightLabel = (x < width - 1 && y > 0) ? labels[(y - 1) * width + (x + 1)] : 0;
            
            // Find minimum non-zero neighbor label
            int minLabel = 0;
            if (leftLabel > 0) minLabel = leftLabel;
            if (topLabel > 0 && (minLabel == 0 || topLabel < minLabel)) minLabel = topLabel;
            if (topLeftLabel > 0 && (minLabel == 0 || topLeftLabel < minLabel)) minLabel = topLeftLabel;
            if (topRightLabel > 0 && (minLabel == 0 || topRightLabel < minLabel)) minLabel = topRightLabel;
            
            if (minLabel == 0) {
                // New component
                if (nextLabel >= MAX_COMPONENTS) {
                    fprintf(stderr, "Warning: Too many components, truncating\n");
                    break;
                }
                labels[idx] = nextLabel++;
            } else {
                labels[idx] = minLabel;
                // Union with all connected neighbors
                if (leftLabel > 0 && leftLabel != minLabel) unionLabels(parent, leftLabel, minLabel);
                if (topLabel > 0 && topLabel != minLabel) unionLabels(parent, topLabel, minLabel);
                if (topLeftLabel > 0 && topLeftLabel != minLabel) unionLabels(parent, topLeftLabel, minLabel);
                if (topRightLabel > 0 && topRightLabel != minLabel) unionLabels(parent, topRightLabel, minLabel);
            }
        }
    }
    
    // Second pass: resolve equivalences and compute bounding boxes
    ComponentBox *boxes = (ComponentBox*)calloc(nextLabel, sizeof(ComponentBox));
    if (!boxes) {
        free(labels);
        free(parent);
        return NULL;
    }
    
    // Initialize boxes
    for (int i = 0; i < nextLabel; i++) {
        boxes[i].left = width;
        boxes[i].right = -1;
        boxes[i].top = height;
        boxes[i].bottom = -1;
        boxes[i].pixelCount = 0;
        boxes[i].label = i;
    }
    
    // Compute bounding boxes
    for (int y = 0; y < lineHeight; y++) {
        int imgY = lineTop + y;
        for (int x = 0; x < width; x++) {
            int lbl = labels[y * width + x];
            if (lbl == 0) continue;
            
            int root = findRoot(parent, lbl);
            if (x < boxes[root].left) boxes[root].left = x;
            if (x > boxes[root].right) boxes[root].right = x;
            if (imgY < boxes[root].top) boxes[root].top = imgY;
            if (imgY > boxes[root].bottom) boxes[root].bottom = imgY;
            boxes[root].pixelCount++;
        }
    }
    
    free(labels);
    free(parent);
    
    // Filter and collect valid components
    ComponentBox *result = (ComponentBox*)malloc(nextLabel * sizeof(ComponentBox));
    if (!result) {
        free(boxes);
        return NULL;
    }
    
    int count = 0;
    for (int i = 1; i < nextLabel; i++) {
        if (boxes[i].pixelCount >= minPixels && boxes[i].right >= boxes[i].left) {
            result[count++] = boxes[i];
        }
    }
    
    free(boxes);
    
    // Sort by left edge (reading order)
    qsort(result, count, sizeof(ComponentBox), compareComponentsByLeft);
    
    *numComponents = count;
    return result;
}

// Merge overlapping or very close components (handles broken characters like 'i', ':', ';')
static void mergeCloseComponents(ComponentBox *components, int *numComponents, int maxGapY, int maxGapX) {
    int n = *numComponents;
    int *merged = (int*)calloc(n, sizeof(int));  // 0 = not merged, 1 = merged into another
    
    for (int i = 0; i < n; i++) {
        if (merged[i]) continue;
        
        for (int j = i + 1; j < n; j++) {
            if (merged[j]) continue;
            
            // Check if components should be merged (vertically aligned, close together)
            int horizontalOverlap = !(components[i].right < components[j].left - maxGapX ||
                                      components[j].right < components[i].left - maxGapX);
            
            int verticalGap = 0;
            if (components[i].bottom < components[j].top) {
                verticalGap = components[j].top - components[i].bottom;
            } else if (components[j].bottom < components[i].top) {
                verticalGap = components[i].top - components[j].bottom;
            }
            
            // Merge if horizontally overlapping and vertically close
            if (horizontalOverlap && verticalGap <= maxGapY) {
                // Merge j into i
                if (components[j].left < components[i].left) components[i].left = components[j].left;
                if (components[j].right > components[i].right) components[i].right = components[j].right;
                if (components[j].top < components[i].top) components[i].top = components[j].top;
                if (components[j].bottom > components[i].bottom) components[i].bottom = components[j].bottom;
                components[i].pixelCount += components[j].pixelCount;
                merged[j] = 1;
            }
        }
    }
    
    // Compact the array
    int writeIdx = 0;
    for (int i = 0; i < n; i++) {
        if (!merged[i]) {
            components[writeIdx++] = components[i];
        }
    }
    
    free(merged);
    *numComponents = writeIdx;
    
    // Re-sort after merging
    qsort(components, writeIdx, sizeof(ComponentBox), compareComponentsByLeft);
}

// Split components that are too wide using vertical projection within the component
// This handles cases where connected characters (like "Th") need to be separated
static ComponentBox* splitWideComponents(ComponentBox *components, int *numComponents,
                                          uint8_t *binary, int imgWidth, int imgHeight,
                                          int expectedCharWidth, int *newCount) {
    int n = *numComponents;
    
    // Calculate how many splits we might need (worst case: every component splits into 10)
    int maxOutput = n * 10;
    ComponentBox *result = (ComponentBox*)malloc(maxOutput * sizeof(ComponentBox));
    if (!result) {
        *newCount = n;
        return components;  // Return original on failure
    }
    
    int outIdx = 0;
    
    for (int i = 0; i < n && outIdx < maxOutput; i++) {
        int compWidth = components[i].right - components[i].left + 1;
        
        // If component is not too wide, keep it as is
        // Split if width > expected (catches touching character pairs)
        int splitThreshold = expectedCharWidth;  // 1.0× expected - aggressive
        if (compWidth <= splitThreshold) {
            result[outIdx++] = components[i];
            continue;
        }
        
        // Component is too wide - try to split using vertical projection
        int compLeft = components[i].left;
        int compRight = components[i].right;
        int compTop = components[i].top;
        int compBottom = components[i].bottom;
        
        // Compute vertical projection within this component's bounds
        int *vProj = (int*)calloc(compWidth, sizeof(int));
        if (!vProj) {
            result[outIdx++] = components[i];
            continue;
        }
        
        for (int y = compTop; y <= compBottom; y++) {
            for (int x = compLeft; x <= compRight; x++) {
                if (binary[y * imgWidth + x] == 1) {
                    vProj[x - compLeft]++;
                }
            }
        }
        
        // Find valleys (gaps or minima) in the projection to split at
        int minProj = 9999;
        for (int x = 0; x < compWidth; x++) {
            if (vProj[x] < minProj) minProj = vProj[x];
        }
        
        // Find split points (local minima that are close to overall minimum)
        int threshold = minProj + (compBottom - compTop + 1) / 4;  // Allow some tolerance
        
        int *splitPoints = (int*)malloc((compWidth + 2) * sizeof(int));
        int numSplits = 0;
        splitPoints[numSplits++] = 0;  // Start
        
        int inValley = 0;
        int valleyStart = 0;
        
        for (int x = 1; x < compWidth - 1; x++) {
            if (vProj[x] <= threshold) {
                if (!inValley) {
                    valleyStart = x;
                    inValley = 1;
                }
            } else {
                if (inValley) {
                    // End of valley - split at center of valley
                    int valleyCenter = (valleyStart + x) / 2;
                    // Only split if it creates segments of reasonable width
                    int prevSplit = splitPoints[numSplits - 1];
                    int segWidth = valleyCenter - prevSplit;
                    if (segWidth >= expectedCharWidth / 2) {
                        splitPoints[numSplits++] = valleyCenter;
                    }
                    inValley = 0;
                }
            }
        }
        splitPoints[numSplits++] = compWidth;  // End
        
        free(vProj);
        
        // Create sub-components from split points
        if (numSplits <= 2) {
            // No valid splits found, keep original
            result[outIdx++] = components[i];
            free(splitPoints);
            continue;
        }
        
        for (int s = 0; s < numSplits - 1 && outIdx < maxOutput; s++) {
            int segLeft = compLeft + splitPoints[s];
            int segRight = compLeft + splitPoints[s + 1] - 1;
            int segWidth = segRight - segLeft + 1;
            
            if (segWidth < expectedCharWidth / 2) continue;  // Too narrow, skip
            
            // Find actual vertical bounds within this segment
            int segTop = compBottom;
            int segBottom = compTop;
            int segPixels = 0;
            
            for (int y = compTop; y <= compBottom; y++) {
                for (int x = segLeft; x <= segRight; x++) {
                    if (binary[y * imgWidth + x] == 1) {
                        if (y < segTop) segTop = y;
                        if (y > segBottom) segBottom = y;
                        segPixels++;
                    }
                }
            }
            
            if (segPixels > 0) {
                result[outIdx].left = segLeft;
                result[outIdx].right = segRight;
                result[outIdx].top = segTop;
                result[outIdx].bottom = segBottom;
                result[outIdx].pixelCount = segPixels;
                result[outIdx].label = components[i].label;
                outIdx++;
            }
        }
        
        free(splitPoints);
    }
    
    (void)imgHeight;  // Suppress warning
    
    *newCount = outIdx;
    return result;
}

// find character boundaries from the vertical projection
// returns an array of CharBounds, sets *numChars
static CharBounds* findCharBoundaries(int *projection, int width, int minCharWidth, int *numChars, int **gapWidths) {
    // 1st pass: count characters and find gaps
    int capacity = INITIAL_CAPACITY;
    CharBounds *bounds = (CharBounds*)malloc(capacity * sizeof(CharBounds));
    int *gaps = (int*)malloc(capacity * sizeof(int));
    if (!bounds || !gaps) { free(bounds); free(gaps); fprintf(stderr, "Error: Failed to allocate bounds array\n"); return NULL; }

    int count = 0;
    int inChar = 0;
    int charStart = 0;
    int gapStart = 0;

    for (int x = 0; x < width; x++) {
        if (projection[x] > 0) {
            if (!inChar) {
                // starting a new character
                if (count > 0) {
                    // record gap width before this character
                    gaps[count - 1] = x - gapStart;
                }
                charStart = x;
                inChar = 1;
            }
        } else {
            // background column
            if (inChar) {
                // ending a character
                int charWidth = x - charStart;
                if (charWidth >= minCharWidth) {
                    // valid character
                    if (count >= capacity) {
                        capacity *= 2;
                        CharBounds *newBounds = realloc(bounds, capacity * sizeof(CharBounds));
                        int *newGaps = realloc(gaps, capacity * sizeof(int));
                        if (!newBounds || !newGaps) {
                            free(newBounds ? newBounds : bounds);
                            free(newGaps   ? newGaps   : gaps);
                            return NULL;
                        }
                        bounds = newBounds;
                        gaps   = newGaps;
                    }
                    bounds[count].left = charStart;
                    bounds[count].right = x - 1;
                    gaps[count] = 0;  // will be filled when next char starts
                    count++;
                }
                gapStart = x;
                inChar = 0;
            }
        }
    }

    // handle character that extends to edge
    if (inChar) {
        int charWidth = width - charStart;
        if (charWidth >= minCharWidth) {
            if (count >= capacity) {
                capacity *= 2;
                CharBounds *newBounds = realloc(bounds, capacity * sizeof(CharBounds));
                int *newGaps = realloc(gaps, capacity * sizeof(int));
                if (!newBounds || !newGaps) {
                    free(newBounds ? newBounds : bounds);
                    free(newGaps   ? newGaps   : gaps);
                    return NULL;
                }
                bounds = newBounds;
                gaps   = newGaps;
            }
            bounds[count].left = charStart;
            bounds[count].right = width - 1;
            gaps[count] = 0;
            count++;
        }
    }

    *numChars = count;
    *gapWidths = gaps;
    return bounds;
}

// find vertical bounding box for a character region
static void findVerticalBounds(uint8_t *binary, int width, int height, int left, int right, int *top, int *bottom) {
    *top = height;
    *bottom = 0;

    for (int y = 0; y < height; y++) 
        for (int x = left; x <= right; x++) 
            if (binary[y * width + x] == 1) {
                if (y < *top) *top = y;
                if (y > *bottom) *bottom = y;
            }

    // fallback if empty
    if (*top > *bottom) {
        *top = 0;
        *bottom = height - 1;
    }
}

// calc center of mass of foreground pixels
static void calculateCenterOfMass(uint8_t *binary, int width, int height,
                                   int left, int right, int top, int bottom,
                                   float *comX, float *comY) {
    float sumX = 0, sumY = 0;
    int count = 0;
    (void)height; // unused but passed, because original implementation required it, and it could still be used in the future.

    for (int y = top; y <= bottom; y++) 
        for (int x = left; x <= right; x++) 
            if (binary[y * width + x] == 1) {
                sumX += (x - left);  // relative to the bounding box
                sumY += (y - top);
                count++;
            }

    if (count > 0) {
        *comX = sumX / count;
        *comY = sumY / count;
    } else {
        // fallback to geom center
        *comX = (right - left) / 2.0f;
        *comY = (bottom - top) / 2.0f;
    }
}

// extract and resize a single character to target size
// uses center of mass for proper centering
static float* extractCharacter(uint8_t *gray, uint8_t *binary, int imgWidth, int imgHeight,
                               int left, int right, int targetSize, uint8_t threshold, int invert) {
    // 1. find vertical bounds using binary image
    int top, bottom;
    findVerticalBounds(binary, imgWidth, imgHeight, left, right, &top, &bottom);

    int charW = right - left + 1;
    int charH = bottom - top + 1;

    // 2. calculate center of mass using binary image
    float comX, comY;
    calculateCenterOfMass(binary, imgWidth, imgHeight, left, right, top, bottom, &comX, &comY);

    // 3. create square canvas, size based on max dimension + padding
    int maxDim = (charW > charH) ? charW : charH;
    int margin = maxDim / 4;  // 25% margin for proper padding
    if (margin < 2) margin = 2;
    int squareSize = maxDim + 2 * margin;

    uint8_t *square = (uint8_t*)malloc((size_t)squareSize * (size_t)squareSize);
    if (!square) return NULL;
    memset(square, 255, (size_t)squareSize * (size_t)squareSize);  // white bgr

    // 4. center by center of mass (and not by bounding box center)
    float squareCenter = squareSize / 2.0f;
    int offsetX = (int)(squareCenter - comX);
    int offsetY = (int)(squareCenter - comY);

    // 5. copy grayscale pixels to square, centered by COM
    for (int y = top; y <= bottom; y++) {
        for (int x = left; x <= right; x++) {
            int destX = (x - left) + offsetX;
            int destY = (y - top) + offsetY;
            if (destX >= 0 && destX < squareSize && destY >= 0 && destY < squareSize) 
                square[destY * squareSize + destX] = gray[y * imgWidth + x];
        }
    }

    // 6. resize to target size using bilinear interpolation (grayscale)
    uint8_t *resizedGray = (uint8_t*)malloc((size_t)targetSize * (size_t)targetSize);
    if (!resizedGray) { free(square); return NULL; }

    float scaleX = (float)squareSize / targetSize;
    float scaleY = (float)squareSize / targetSize;

    for (int y = 0; y < targetSize; y++) {
        for (int x = 0; x < targetSize; x++) {
            float srcX = x * scaleX;
            float srcY = y * scaleY;

            int x0 = (int)srcX;
            int y0 = (int)srcY;
            int x1 = (x0 + 1 < squareSize) ? x0 + 1 : x0;
            int y1 = (y0 + 1 < squareSize) ? y0 + 1 : y0;

            float fx = srcX - x0;
            float fy = srcY - y0;

            float p00 = square[y0 * squareSize + x0];
            float p01 = square[y0 * squareSize + x1];
            float p10 = square[y1 * squareSize + x0];
            float p11 = square[y1 * squareSize + x1];

            float value = (1 - fx) * (1 - fy) * p00 +
                          fx * (1 - fy) * p01 +
                          (1 - fx) * fy * p10 +
                          fx * fy * p11; // not legible... should have used different var names, sorry.

            resizedGray[y * targetSize + x] = (uint8_t)value;
        }
    }
    free(square);

    // 7. binarize and normalize
    float *normalized = (float*)malloc((size_t)targetSize * (size_t)targetSize * sizeof(float));
    if (!normalized) { free(resizedGray); return NULL; }

    (void)threshold; // unused but passed, because original implementation required it, and it could still be used in the future.
    // use Otsu on the resized character
    uint8_t charThreshold = calculateOtsuThreshold(resizedGray, targetSize * targetSize);

    for (int i = 0; i < targetSize * targetSize; i++) {
        // dark pixels = foreground (1.0f), light = background (0.0f)
        float value = (resizedGray[i] < charThreshold) ? 1.0f : 0.0f;
        // note:! NOT inverting here because training tipically uses invertColors=-1 (means auto-detect)
        // and the phrase images have light backgrounds too, so same detection applies
        // but we can alter this in the future...
        (void)invert;  // suppress warning
        normalized[i] = value;
    }

    free(resizedGray);
    return normalized;
}

// Extract character using pre-computed component bounding box
static float* extractCharacterFromBox(uint8_t *gray, uint8_t *binary, int imgWidth, int imgHeight,
                                       ComponentBox *box, int targetSize, uint8_t threshold, int invert) {
    int left = box->left;
    int right = box->right;
    int top = box->top;
    int bottom = box->bottom;
    
    int charW = right - left + 1;
    int charH = bottom - top + 1;

    // Calculate center of mass using binary image
    float comX, comY;
    calculateCenterOfMass(binary, imgWidth, imgHeight, left, right, top, bottom, &comX, &comY);

    // Create square canvas, size based on max dimension + padding
    int maxDim = (charW > charH) ? charW : charH;
    int margin = maxDim / 4;  // 25% margin for proper padding
    if (margin < 2) margin = 2;
    int squareSize = maxDim + 2 * margin;

    uint8_t *square = (uint8_t*)malloc((size_t)squareSize * (size_t)squareSize);
    if (!square) return NULL;
    memset(square, 255, (size_t)squareSize * (size_t)squareSize);  // white background

    // Center by center of mass
    float squareCenter = squareSize / 2.0f;
    int offsetX = (int)(squareCenter - comX);
    int offsetY = (int)(squareCenter - comY);

    // Copy grayscale pixels to square, centered by COM
    for (int y = top; y <= bottom; y++) {
        for (int x = left; x <= right; x++) {
            int destX = (x - left) + offsetX;
            int destY = (y - top) + offsetY;
            if (destX >= 0 && destX < squareSize && destY >= 0 && destY < squareSize) 
                square[destY * squareSize + destX] = gray[y * imgWidth + x];
        }
    }

    // Resize to target size using bilinear interpolation
    uint8_t *resizedGray = (uint8_t*)malloc((size_t)targetSize * (size_t)targetSize);
    if (!resizedGray) { free(square); return NULL; }

    float scaleX = (float)squareSize / targetSize;
    float scaleY = (float)squareSize / targetSize;

    for (int y = 0; y < targetSize; y++) {
        for (int x = 0; x < targetSize; x++) {
            float srcX = x * scaleX;
            float srcY = y * scaleY;

            int x0 = (int)srcX;
            int y0 = (int)srcY;
            int x1 = (x0 + 1 < squareSize) ? x0 + 1 : x0;
            int y1 = (y0 + 1 < squareSize) ? y0 + 1 : y0;

            float fx = srcX - x0;
            float fy = srcY - y0;

            float p00 = square[y0 * squareSize + x0];
            float p01 = square[y0 * squareSize + x1];
            float p10 = square[y1 * squareSize + x0];
            float p11 = square[y1 * squareSize + x1];

            float value = (1 - fx) * (1 - fy) * p00 +
                          fx * (1 - fy) * p01 +
                          (1 - fx) * fy * p10 +
                          fx * fy * p11;

            resizedGray[y * targetSize + x] = (uint8_t)value;
        }
    }
    free(square);

    // Binarize and normalize
    float *normalized = (float*)malloc((size_t)targetSize * (size_t)targetSize * sizeof(float));
    if (!normalized) { free(resizedGray); return NULL; }

    (void)threshold;
    uint8_t charThreshold = calculateOtsuThreshold(resizedGray, targetSize * targetSize);

    for (int i = 0; i < targetSize * targetSize; i++) {
        float value = (resizedGray[i] < charThreshold) ? 1.0f : 0.0f;
        (void)invert;
        normalized[i] = value;
    }

    free(resizedGray);
    return normalized;
}

int charSequenceAddSpace(CharSequence *seq) {
    if (seq->count >= seq->capacity) {
        int newCapacity = seq->capacity * 2;
        float **newChars = realloc(seq->chars, newCapacity * sizeof(float*));
        if (!newChars) { fprintf(stderr, "Error: Failed to expand CharSequence\n"); return -1; }

        seq->chars = newChars;
        seq->capacity = newCapacity;
    }

    seq->chars[seq->count] = NULL;  // NULL = space
    seq->count++;
    return 0;
}

int charSequenceAddNewline(CharSequence *seq) {
    if (seq->count >= seq->capacity) {
        int newCapacity = seq->capacity * 2;
        float **newChars = realloc(seq->chars, newCapacity * sizeof(float*));
        if (!newChars) { fprintf(stderr, "Error: Failed to expand CharSequence\n"); return -1; }

        seq->chars = newChars;
        seq->capacity = newCapacity;
    }

    seq->chars[seq->count] = NEWLINE_MARKER;  // Special marker for newline
    seq->count++;
    return 0;
}

int charSequenceIsSpace(CharSequence *seq, int idx) {
    if (!seq || idx < 0 || idx >= seq->count) return 0;
    return seq->chars[idx] == NULL;
}

int charSequenceIsNewline(CharSequence *seq, int idx) {
    if (!seq || idx < 0 || idx >= seq->count) return 0;
    return seq->chars[idx] == NEWLINE_MARKER;
}

int charSequenceAddChar(CharSequence *seq, float *charData, int charSize) {
    if (!charData) return -1;

    if (seq->count >= seq->capacity) {
        int newCapacity = seq->capacity * 2;
        float **newChars = realloc(seq->chars, newCapacity * sizeof(float*));
        if (!newChars) { fprintf(stderr, "Error: Failed to expand CharSequence\n"); return -1; }

        seq->chars = newChars;
        seq->capacity = newCapacity;
    }

    seq->chars[seq->count] = charData;
    seq->count++;
    seq->charSize = charSize;
    return 0;
}

void freeCharSequence(CharSequence *seq) {
    if (!seq) return;

    if (seq->chars) {
        for (int i = 0; i < seq->count; i++) 
            // Don't free NULL (space) or NEWLINE_MARKER
            if (seq->chars[i] && seq->chars[i] != NEWLINE_MARKER) 
                free(seq->chars[i]);
        free(seq->chars);
    }

    free(seq);
}

CharSequence* segmentPhrase(RawImage *img, SegmenterConfig cfg) {
    if (!img || !img->data) { fprintf(stderr, "Error: Invalid image passed to segmentPhrase\n"); return NULL; }

    // 1. convert to grayscale
    uint8_t *gray = convertToGrayscale(img);
    if (!gray) return NULL;

    // 2. determine if we need to invert colors
    int invert = shouldInvertColors(gray, img->width, img->height);

    // 3. binarize the image (for segmentation only!)
    uint8_t threshold = calculateOtsuThreshold(gray, img->width * img->height);
    uint8_t *binary = (uint8_t*)malloc((size_t)img->width * (size_t)img->height);
    if (!binary) { free(gray); return NULL; }

    for (int i = 0; i < img->width * img->height; i++) {
        int isForeground;
        if (invert) isForeground = (gray[i] < threshold);
        else isForeground = (gray[i] >= threshold);
        binary[i] = isForeground ? 1 : 0;
    }
    // NOTE: we keep gray for character extraction!

    // 4. compute horizontal projection to find text lines
    int *hProjection = computeHorizontalProjection(binary, img->width, img->height);
    if (!hProjection) { free(binary); free(gray); return NULL; }

    // 5. find line boundaries (minimum line height = half of minCharWidth to allow for single-pixel lines to merge)
    int numLines = 0;
    int minLineHeight = cfg.minCharWidth / 2;
    if (minLineHeight < 2) minLineHeight = 2;
    LineBounds *lines = findLineBoundaries(hProjection, img->height, minLineHeight, &numLines);
    free(hProjection);

    if (!lines || numLines == 0) { 
        free(binary); free(gray); free(lines);
        fprintf(stderr, "Warning: No text lines found in image\n"); 
        return NULL;
    }

    printf("Found %d text line(s)\n", numLines);

    // 6. create CharSequence
    CharSequence *seq = (CharSequence*)malloc(sizeof(CharSequence));
    if (!seq) { free(binary); free(gray); free(lines); 
        fprintf(stderr, "Warning: Could not allocate space for CharSequence.\n"); return NULL; 
    }

    seq->chars = (float**)malloc(INITIAL_CAPACITY * sizeof(float*));
    if (!seq->chars) { free(seq); free(binary); free(gray); free(lines); return NULL; }

    seq->count = 0;
    seq->capacity = INITIAL_CAPACITY;
    seq->charSize = cfg.targetSize * cfg.targetSize;

    // 7. process each line using Connected Component Analysis
    for (int lineIdx = 0; lineIdx < numLines; lineIdx++) {
        int lineTop = lines[lineIdx].top;
        int lineBottom = lines[lineIdx].bottom;
        int lineHeight = lineBottom - lineTop + 1;

        // Add newline marker before this line (except for the first line)
        if (lineIdx > 0) {
            charSequenceAddNewline(seq);
        }

        // Find connected components in this line
        int numComponents = 0;
        int minPixels = cfg.minCharWidth * 2;  // Minimum pixel count to be a valid character
        ComponentBox *components = findConnectedComponents(binary, img->width, img->height,
                                                            lineTop, lineBottom,
                                                            minPixels, &numComponents);
        
        if (!components || numComponents == 0) {
            free(components);
            continue;
        }

        // Merge vertically-aligned close components (handles 'i', 'j', ':', etc.)
        // Only merge if horizontally overlapping (for dots/diacritics)
        // Max vertical gap = 1/4 of line height, horizontal overlap required
        int maxVerticalGap = lineHeight / 4;
        if (maxVerticalGap < 2) maxVerticalGap = 2;
        mergeCloseComponents(components, &numComponents, maxVerticalGap, 0);  // 0 = require overlap

        // Split components that are too wide (merged characters)
        // Expected char width = 0.6 × line height (balance between under/over split)
        int expectedCharWidth = (lineHeight * 6) / 10;  // ~0.6 * lineHeight
        if (expectedCharWidth < cfg.minCharWidth) expectedCharWidth = cfg.minCharWidth;
        
        int newNumComponents = 0;
        ComponentBox *splitComponents = splitWideComponents(components, &numComponents,
                                                             binary, img->width, img->height,
                                                             expectedCharWidth, &newNumComponents);
        
        // If splitting created a new array, free the old one and use the new
        if (splitComponents != components) {
            free(components);
            components = splitComponents;
            numComponents = newNumComponents;
        }

        // Calculate space threshold based on gaps between components
        int maxGap = 0;
        int totalGap = 0;
        int gapCount = 0;
        
        for (int i = 0; i < numComponents - 1; i++) {
            int gap = components[i+1].left - components[i].right - 1;
            if (gap > 0) {
                if (gap > maxGap) maxGap = gap;
                totalGap += gap;
                gapCount++;
            }
        }
        
        int avgGap = (gapCount > 0) ? totalGap / gapCount : 0;
        int spaceThreshold;
        if (cfg.spaceThreshold > 0) {
            spaceThreshold = cfg.spaceThreshold;
        } else {
            // Space gaps are typically 1.5-2x the average inter-character gap
            spaceThreshold = (avgGap * 3) / 2;  // 1.5 * avgGap
            if (spaceThreshold < avgGap + 2) spaceThreshold = avgGap + 2;
        }

        // Extract each character using component bounding boxes
        for (int i = 0; i < numComponents; i++) {
            // Filter: Skip components that are too small (noise)
            int compWidth = components[i].right - components[i].left + 1;
            int compHeight = components[i].bottom - components[i].top + 1;
            
            // Allow short horizontal chars (hyphens) and thin vertical chars (l, i)
            int minHeight = lineHeight / 6;
            if (minHeight < 2) minHeight = 2;
            if (compHeight < minHeight || compWidth < 1) {
                continue;  // Skip noise
            }
            
            // Check for space before this character (except first in line)
            if (i > 0) {
                int gap = components[i].left - components[i-1].right - 1;
                if (gap > spaceThreshold) {
                    charSequenceAddSpace(seq);
                }
            }

            // Extract character using component bounds
            float *charData = extractCharacterFromBox(gray, binary, img->width, img->height,
                                                       &components[i],
                                                       cfg.targetSize, threshold, invert);

            if (charData) {
                // Filter: Check pixel density - reject if too sparse (noise)
                int pixelCount = 0;
                int totalPixels = cfg.targetSize * cfg.targetSize;
                for (int p = 0; p < totalPixels; p++) {
                    if (charData[p] > 0.5f) pixelCount++;
                }
                
                // Require at least 3% pixel density for a valid character
                if (pixelCount >= totalPixels / 33) {
                    charSequenceAddChar(seq, charData, totalPixels);
                } else {
                    free(charData);  // Discard sparse/noise character
                }
            }
        }

        free(components);
    }

    free(binary);
    free(gray);
    free(lines);

    printf("Segmented %d elements (chars + spaces + newlines)\n", seq->count);
    return seq;
}