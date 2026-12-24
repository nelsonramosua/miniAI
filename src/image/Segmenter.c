/**
 * @file
 * @brief Cuts the image of a phrase into characters by connected components.
 */
#include "../../headers/image/Segmenter.h"
#include "../../headers/image/ImagePreprocess.h"
#include "../../headers/image/Glyph.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#define INITIAL_CAPACITY 32  ///< First size of the arrays that grow
#define SPACE_SHARE 14  ///< Least width of a space, in percent of the line height
#define SMALL_TEXT 24   ///< Letters lower than this, in pixels, are enlarged before segmentation

/** Connected ink: a character, or part of one. */
typedef struct {
    int x0, /**< Left */ y0, /**< Top */ x1, /**< Right */ y1;  ///< Bottom
    int area;    ///< Pixels of ink
    int lineId;  ///< Line it was put in, before the lines were sorted; -1 for none
} Component;

/** A line of text. */
typedef struct {
    int yMin, /**< Top */ yMax;  ///< Bottom
    int *indices;  ///< Its components, malloc'd
    int count;     ///< How many there are
    int capacity;  ///< How many fit
} Line;

/** The larger of two numbers. */
static int maxInt(int a, int b) { return a > b ? a : b; }
/** The smaller of two numbers. */
static int minInt(int a, int b) { return a < b ? a : b; }
/** v, moved into the range lo to hi. */
static int clampInt(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/** Order of two components from top to bottom, then from left to right, for qsort(). */
static int cmpCompY(const void *a, const void *b) {
    const Component *ca = (const Component*)a;
    const Component *cb = (const Component*)b;
    if (ca->y0 != cb->y0) return (ca->y0 > cb->y0) - (ca->y0 < cb->y0);
    return (ca->x0 > cb->x0) - (ca->x0 < cb->x0);
}

/** Sorts the components of a line from left to right. */
static void sortLineIndices(int *indices, int count, const Component *comps) {
    for (int a = 0; a < count - 1; a++) {
        for (int b = a + 1; b < count; b++) {
            Component ca = comps[indices[a]];
            Component cb = comps[indices[b]];
            if (cb.x0 < ca.x0 || (cb.x0 == ca.x0 && cb.y0 < ca.y0)) {
                int t = indices[a];
                indices[a] = indices[b];
                indices[b] = t;
            }
        }
    }
}

/** Median height of the components, 0 if there are none or memory runs out. */
static int medianComponentHeight(const Component *comps, int count);

/**
 * Marks the ink of an image, a little beyond the threshold.
 * @return 1 for ink and 0 for paper, per pixel, to free(), or NULL if out of memory.
 */
static uint8_t* buildBinaryMask(const uint8_t *gray, int width, int height, uint8_t threshold) {
    int total = width * height;
    uint8_t *bin = (uint8_t*)malloc((size_t)total);
    if (!bin) return NULL;

    // slightly generous, so antialiased edges stay connected
    int limit = clampInt((int)threshold + 14, 0, 255);
    for (int i = 0; i < total; i++) bin[i] = gray[i] <= limit;

    return bin;
}

/**
 * Clears ink pixels with at most one ink neighbour. The edge of the image stays, and so does everything if
 * memory runs out.
 */
static void despeckleBinary(uint8_t *bin, int width, int height) {
    uint8_t *tmp = (uint8_t*)malloc((size_t)width * (size_t)height);
    if (!tmp) return;
    memcpy(tmp, bin, (size_t)width * (size_t)height);

    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
            int idx = y * width + x;
            if (!tmp[idx]) continue;

            int neighbors = 0;
            for (int oy = -1; oy <= 1; oy++) {
                for (int ox = -1; ox <= 1; ox++) {
                    if (ox == 0 && oy == 0) continue;
                    neighbors += tmp[(y + oy) * width + (x + ox)] ? 1 : 0;
                }
            }
            if (neighbors <= 1) bin[idx] = 0;
        }
    }
    free(tmp);
}

/**
 * Erases underlines: thin horizontal strokes much longer than any stroke of a letter.
 * @param[in,out] bin  Ink mask.
 * @param[in,out] gray  Image it was made from; erased there too.
 * @param width,height  Its size.
 * @param textHeight  The usual height of a component.
 */
static void removeUnderlines(uint8_t *bin, uint8_t *gray, int width, int height, int textHeight) {
    int longRun = maxInt(12, textHeight * 8 / 5), shortRun = maxInt(3, textHeight * 2 / 5);
    int maxThickness = maxInt(2, textHeight / 6);
    uint8_t *isLine = (uint8_t*)calloc((size_t)height, 1);
    if (!isLine) return;
    for (int y = 0; y < height; y++)
        for (int x = 0, run = 0; x < width; x++) {
            run = bin[y * width + x] ? run + 1 : 0;
            if (run >= longRun) { isLine[y] = 1; break; }
        }

    int y0 = 0;
    while (y0 < height) {
        if (!isLine[y0]) { y0++; continue; }
        int y1 = y0;
        while (y1 + 1 < height && isLine[y1 + 1]) y1++;
        // Only descenders touch an underline; the strokes of joined letters have ink all along
        int inked = 0, touching = 0;
        for (int x = 0; x < width; x++) {
            if (!bin[y0 * width + x] && !bin[y1 * width + x]) continue;
            inked++;
            touching += (y0 > 0 && bin[(y0 - 1) * width + x]) || (y1 + 1 < height && bin[(y1 + 1) * width + x]);
        }
        if (y1 - y0 + 1 <= maxThickness && touching * 3 <= inked) {
            for (int y = y0; y <= y1; y++) {
                int x = 0;
                while (x < width) {
                    int start = x;
                    while (x < width && bin[y * width + x]) x++;
                    if (x - start >= shortRun)
                        for (int k = start; k < x; k++) {
                            // Keep what belongs to a descender crossing the line
                            int above = y0 > 0 && bin[(y0 - 1) * width + k];
                            int below = y1 + 1 < height && bin[(y1 + 1) * width + k];
                            if (above && below) continue;
                            for (int row = maxInt(0, y0 - 1); row <= minInt(height - 1, y1 + 1); row++)
                                if (row == y || !bin[row * width + k]) gray[row * width + k] = 255;
                            bin[y * width + k] = 0;
                        }
                    x++;
                }
            }
        }
        y0 = y1 + 1;
    }
    free(isLine);
}

/**
 * Makes room for one more entry.
 * @return 0 on success, -1 if out of memory; the sequence stays valid.
 */
static int ensureCapacity(CharSequence *seq) {
    if (seq->count < seq->capacity) return 0;
    int newCapacity = seq->capacity * 2;

    // Keep each array as soon as it moves, so freeCharSequence() stays valid if a later one fails
    float **newChars = (float**)realloc(seq->chars, (size_t)newCapacity * sizeof(float*));
    if (!newChars) return -1;
    seq->chars = newChars;
    unsigned char *newTypes = (unsigned char*)realloc(seq->types, (size_t)newCapacity * sizeof(unsigned char));
    if (!newTypes) return -1;
    seq->types = newTypes;
    GlyphBox *newBoxes = (GlyphBox*)realloc(seq->boxes, (size_t)newCapacity * sizeof(GlyphBox));
    if (!newBoxes) return -1;
    seq->boxes = newBoxes;
    seq->capacity = newCapacity;
    return 0;
}

int charSequenceAddSpace(CharSequence *seq) {
    if (ensureCapacity(seq) != 0) return -1;
    seq->chars[seq->count] = NULL;
    seq->types[seq->count] = SEG_TOKEN_SPACE;
    seq->count++;
    return 0;
}

int charSequenceAddNewline(CharSequence *seq) {
    if (ensureCapacity(seq) != 0) return -1;
    seq->chars[seq->count] = NULL;
    seq->types[seq->count] = SEG_TOKEN_NEWLINE;
    seq->count++;
    return 0;
}

int charSequenceIsSpace(CharSequence *seq, int idx) {
    if (!seq || idx < 0 || idx >= seq->count) return 0;
    return seq->types[idx] == SEG_TOKEN_SPACE;
}

int charSequenceIsNewline(CharSequence *seq, int idx) {
    if (!seq || idx < 0 || idx >= seq->count) return 0;
    return seq->types[idx] == SEG_TOKEN_NEWLINE;
}

int charSequenceAddChar(CharSequence *seq, float *charData, int charSize, GlyphBox box) {
    if (!charData) return -1;
    if (ensureCapacity(seq) != 0) return -1;

    seq->chars[seq->count] = charData;
    seq->types[seq->count] = SEG_TOKEN_CHAR;
    seq->boxes[seq->count] = box;
    seq->count++;
    seq->charSize = charSize;
    return 0;
}

void freeCharSequence(CharSequence *seq) {
    if (!seq) return;

    if (seq->chars) {
        for (int i = 0; i < seq->count; i++) {
            if (seq->types && seq->types[i] == SEG_TOKEN_CHAR && seq->chars[i]) free(seq->chars[i]);
        }
        free(seq->chars);
    }
    free(seq->types);
    free(seq->boxes);
    free(seq);
}

/**
 * Finds connected ink, leaving out specks.
 * @param bin  Ink mask.
 * @param width,height  Its size.
 * @param[out] outCount  Number of components.
 * @return The components, to free(), or NULL if out of memory.
 */
static Component* findComponents(const uint8_t *bin, int width, int height, int *outCount) {
    int total = width * height;
    uint8_t *visited = (uint8_t*)calloc((size_t)total, 1);
    int *queue = (int*)malloc((size_t)total * sizeof(int));
    if (!visited || !queue) {
        free(visited);
        free(queue);
        return NULL;
    }

    int cap = INITIAL_CAPACITY;
    Component *comps = (Component*)malloc((size_t)cap * sizeof(Component));
    if (!comps) {
        free(visited);
        free(queue);
        return NULL;
    }

    int count = 0;
    int minArea = maxInt(3, (width * height) / 20000);

    for (int idx = 0; idx < total; idx++) {
        if (!bin[idx] || visited[idx]) continue;

        int qh = 0, qt = 0;
        queue[qt++] = idx;
        visited[idx] = 1;

        int x0 = idx % width;
        int y0 = idx / width;
        int x1 = x0;
        int y1 = y0;
        int area = 0;

        while (qh < qt) {
            int cur = queue[qh++];
            int x = cur % width;
            int y = cur / width;
            area++;

            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
            if (y < y0) y0 = y;
            if (y > y1) y1 = y;

            for (int oy = -1; oy <= 1; oy++) {
                for (int ox = -1; ox <= 1; ox++) {
                    if (ox == 0 && oy == 0) continue;
                    int nx = x + ox;
                    int ny = y + oy;
                    if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
                    int nidx = ny * width + nx;
                    if (bin[nidx] && !visited[nidx]) {
                        visited[nidx] = 1;
                        queue[qt++] = nidx;
                    }
                }
            }
        }

        if (area < minArea) continue;

        if (count >= cap) {
            cap *= 2;
            Component *tmp = (Component*)realloc(comps, (size_t)cap * sizeof(Component));
            if (!tmp) {
                free(comps);
                free(visited);
                free(queue);
                return NULL;
            }
            comps = tmp;
        }

        comps[count].x0 = x0;
        comps[count].y0 = y0;
        comps[count].x1 = x1;
        comps[count].y1 = y1;
        comps[count].area = area;
        comps[count].lineId = -1;
        count++;
    }

    free(visited);
    free(queue);
    *outCount = count;
    return comps;
}

static int medianComponentHeight(const Component *comps, int count) {
    if (!comps || count <= 0) return 0;
    int *heights = (int*)malloc((size_t)count * sizeof(int));
    if (!heights) return 0;

    for (int i = 0; i < count; i++) {
        heights[i] = comps[i].y1 - comps[i].y0 + 1;
    }

    for (int i = 0; i < count - 1; i++) {
        for (int j = i + 1; j < count; j++) {
            if (heights[j] < heights[i]) {
                int t = heights[i];
                heights[i] = heights[j];
                heights[j] = t;
            }
        }
    }

    int median = heights[count / 2];
    free(heights);
    return median;
}

/** Merges component `part` into `base`; the last component takes the free place. */
static void mergeInto(Component *comps, int *count, int base, int part) {
    comps[base].x0 = minInt(comps[base].x0, comps[part].x0);
    comps[base].y0 = minInt(comps[base].y0, comps[part].y0);
    comps[base].x1 = maxInt(comps[base].x1, comps[part].x1);
    comps[base].y1 = maxInt(comps[base].y1, comps[part].y1);
    comps[base].area += comps[part].area;
    comps[part] = comps[--*count];
}

/** Joins dots and accents to the letter below, and tiny fragments to what they touch. */
static void mergeDiacritics(Component *comps, int *count) {
    int n = *count;
    if (n <= 1) return;

    int medianH = medianComponentHeight(comps, n);
    if (medianH < 1) medianH = 12;
    
    // Pass 1: Only merge dots/accents that are DIRECTLY ABOVE a base glyph (for i, j, accents)
    int accentMaxH = maxInt(4, medianH / 3);  // More restrictive: dots are tiny
    int i = 0;
    while (i < n) {
        int hi = comps[i].y1 - comps[i].y0 + 1;
        int wi = comps[i].x1 - comps[i].x0 + 1;
        
        // Only consider very small, roughly square components (dots)
        if (hi > accentMaxH || wi > accentMaxH) { i++; continue; }

        int best = -1;
        int bestScore = 999999;
        int cxi = (comps[i].x0 + comps[i].x1) / 2;

        for (int j = 0; j < n; j++) {
            if (j == i) continue;

            int wj = comps[j].x1 - comps[j].x0 + 1;
            int hj = comps[j].y1 - comps[j].y0 + 1;
            if (hj < maxInt(6, medianH / 2)) continue;

            int cxj = (comps[j].x0 + comps[j].x1) / 2;
            int dx = cxi - cxj;
            if (dx < 0) dx = -dx;
            
            // Dot must be ABOVE the base (positive dy means gap below dot)
            int dy = comps[j].y0 - comps[i].y1;
            if (dy < 1 || dy > maxInt(4, medianH / 3)) continue;  // Must have gap, but not too much
            
            // Strict horizontal alignment: center of dot within half width of base
            if (dx > wj / 2) continue;

            int score = dy * 4 + dx;
            if (score < bestScore) {
                bestScore = score;
                best = j;
            }
        }

        if (best >= 0) mergeInto(comps, &n, best, i);
        else i++;
    }

    // Pass 2: Merge only truly tiny fragments (anti-aliasing artifacts, < 8 pixels)
    int tinyArea = maxInt(8, medianH);  // Much smaller threshold
    i = 0;
    while (i < n) {
        int wi = comps[i].x1 - comps[i].x0 + 1;
        int hi = comps[i].y1 - comps[i].y0 + 1;
        // Must be tiny in both area AND dimensions
        if (comps[i].area > tinyArea || wi > 2 || hi > 2) { i++; continue; }

        int best = -1;
        for (int j = 0; j < n; j++) {
            if (j == i) continue;

            // Must be touching or overlapping (gapX <= 0)
            int gapX = 0;
            if (comps[i].x1 < comps[j].x0) gapX = comps[j].x0 - comps[i].x1 - 1;
            else if (comps[j].x1 < comps[i].x0) gapX = comps[i].x0 - comps[j].x1 - 1;
            if (gapX > 0) continue;  // Must be touching

            int overlapY = minInt(comps[i].y1, comps[j].y1) - maxInt(comps[i].y0, comps[j].y0) + 1;
            if (overlapY < 1) continue;

            best = j;
            break;
        }

        if (best >= 0) mergeInto(comps, &n, best, i);
        else i++;
    }

    // Pass 3: DISABLED - thin stroke merge was too aggressive
    // Characters like 'l', 'i', '1' should not be merged

    *count = n;
}

/**
 * Splits components that are too wide (likely merged touching characters).
 * @param comps  Components, malloc'd. Freed if a new array is returned.
 * @param[in,out] count  How many there are.
 * @param bin  Ink mask.
 * @param imgW,imgH  Its size.
 * @return The new components, or `comps` unchanged if there is nothing to go by or memory runs out.
 */
static Component* splitWideComponents(Component *comps, int *count, const uint8_t *bin, int imgW, int imgH) {
    int n = *count;
    if (n <= 0) return comps;

    int medianH = medianComponentHeight(comps, n);
    if (medianH < 5) medianH = 12;

    // Estimate median width from components with normal aspect ratio
    int *widths = (int*)malloc((size_t)n * sizeof(int));
    if (!widths) return comps;
    int wCount = 0;
    for (int i = 0; i < n; i++) {
        int w = comps[i].x1 - comps[i].x0 + 1;
        int h = comps[i].y1 - comps[i].y0 + 1;
        // Only consider components with reasonable aspect ratio
        if (h >= medianH / 2 && w <= h * 2) {
            widths[wCount++] = w;
        }
    }
    if (wCount == 0) {
        free(widths);
        return comps;
    }
    // Sort to find median
    for (int i = 0; i < wCount - 1; i++) {
        for (int j = i + 1; j < wCount; j++) {
            if (widths[j] < widths[i]) {
                int t = widths[i];
                widths[i] = widths[j];
                widths[j] = t;
            }
        }
    }
    int medianW = widths[wCount / 2];
    free(widths);

    // Only split components that are significantly wider than normal
    // and have a clear ink valley between parts
    int minWidthForSplit = maxInt(medianW * 3 / 2, medianH * 3 / 4);  // ~1.5× medianW

    int cap = n + 64;  // Room for splits
    Component *newComps = (Component*)malloc((size_t)cap * sizeof(Component));
    if (!newComps) return comps;
    int newCount = 0;

    for (int i = 0; i < n; i++) {
        int w = comps[i].x1 - comps[i].x0 + 1;
        int h = comps[i].y1 - comps[i].y0 + 1;

        // Determine number of expected parts based on width vs medianW
        int numParts = (w + medianW / 2) / medianW;
        if (numParts < 2 || w < minWidthForSplit || h < medianH / 2) {
            // Keep as-is (single char or too short)
            if (newCount >= cap) {
                cap *= 2;
                Component *tmp = (Component*)realloc(newComps, (size_t)cap * sizeof(Component));
                if (!tmp) { free(newComps); return comps; }
                newComps = tmp;
            }
            newComps[newCount++] = comps[i];
            continue;
        }

        // Try to find valleys - only split if a clear valley exists
        int x0 = comps[i].x0;
        int y0 = comps[i].y0;
        int y1 = comps[i].y1;
        
        // For 2 parts, search for a single valley near the middle
        if (numParts == 2) {
            int searchStart = x0 + w / 3;
            int searchEnd = x0 + w * 2 / 3;
            
            int bestCut = -1;
            int bestInk = h;  // Maximum possible ink in a column
            int avgInk = 0;
            
            // Calculate average ink density first
            for (int cx = searchStart; cx <= searchEnd; cx++) {
                int ink = 0;
                for (int cy = y0; cy <= y1; cy++) {
                    if (cx >= 0 && cx < imgW && cy >= 0 && cy < imgH) {
                        ink += bin[cy * imgW + cx] ? 1 : 0;
                    }
                }
                avgInk += ink;
                if (ink < bestInk) {
                    bestInk = ink;
                    bestCut = cx;
                }
            }
            avgInk = (searchEnd > searchStart) ? avgInk / (searchEnd - searchStart + 1) : h;
            
            // Only split if the valley has near-zero ink (clear gap between chars)
            // This prevents splitting wide letters like W, M
            if (bestCut >= 0 && bestInk <= medianH / 16) {
                // Split at bestCut
                // Left part
                if (newCount >= cap) {
                    cap *= 2;
                    Component *tmp = (Component*)realloc(newComps, (size_t)cap * sizeof(Component));
                    if (!tmp) { free(newComps); return comps; }
                    newComps = tmp;
                }
                newComps[newCount].x0 = x0;
                newComps[newCount].y0 = y0;
                newComps[newCount].x1 = bestCut;
                newComps[newCount].y1 = y1;
                newComps[newCount].area = comps[i].area / 2;
                newComps[newCount].lineId = -1;
                newCount++;
                
                // Right part
                if (newCount >= cap) {
                    cap *= 2;
                    Component *tmp = (Component*)realloc(newComps, (size_t)cap * sizeof(Component));
                    if (!tmp) { free(newComps); return comps; }
                    newComps = tmp;
                }
                newComps[newCount].x0 = bestCut + 1;
                newComps[newCount].y0 = y0;
                newComps[newCount].x1 = comps[i].x1;
                newComps[newCount].y1 = y1;
                newComps[newCount].area = comps[i].area / 2;
                newComps[newCount].lineId = -1;
                newCount++;
            } else {
                // No clear valley - keep as single component (might be 'W', 'M', etc.)
                if (newCount >= cap) {
                    cap *= 2;
                    Component *tmp = (Component*)realloc(newComps, (size_t)cap * sizeof(Component));
                    if (!tmp) { free(newComps); return comps; }
                    newComps = tmp;
                }
                newComps[newCount++] = comps[i];
            }
            continue;
        }

        // For 3+ parts, fall back to simpler splitting
        int partWidth = w / numParts;
        int px0 = comps[i].x0;
        int py0 = comps[i].y0;
        int py1 = comps[i].y1;

        int leftBound = px0;
        for (int p = 0; p < numParts; p++) {
            int rightBound = (p == numParts - 1) ? comps[i].x1 : px0 + (p + 1) * partWidth - 1;

            // Find best cut point in the boundary region (look for minimum ink)
            if (p < numParts - 1) {
                int searchStart = rightBound - partWidth / 4;
                int searchEnd = rightBound + partWidth / 4;
                searchStart = maxInt(searchStart, leftBound + 2);
                searchEnd = minInt(searchEnd, comps[i].x1 - 2);

                int bestCut = rightBound;
                int bestInk = 999999;
                for (int cx = searchStart; cx <= searchEnd; cx++) {
                    int ink = 0;
                    for (int cy = py0; cy <= py1; cy++) {
                        if (cx >= 0 && cx < imgW && cy >= 0 && cy < imgH) {
                            ink += bin[cy * imgW + cx] ? 1 : 0;
                        }
                    }
                    if (ink < bestInk) {
                        bestInk = ink;
                        bestCut = cx;
                    }
                }
                rightBound = bestCut;
            }

            // Calculate actual bounds by scanning for ink
            int actualX0 = rightBound, actualX1 = leftBound;
            int actualY0 = py1, actualY1 = py0;
            int area = 0;
            for (int cy = py0; cy <= py1; cy++) {
                for (int cx = leftBound; cx <= rightBound; cx++) {
                    if (cx >= 0 && cx < imgW && cy >= 0 && cy < imgH && bin[cy * imgW + cx]) {
                        if (cx < actualX0) actualX0 = cx;
                        if (cx > actualX1) actualX1 = cx;
                        if (cy < actualY0) actualY0 = cy;
                        if (cy > actualY1) actualY1 = cy;
                        area++;
                    }
                }
            }

            if (area > 0 && actualX1 >= actualX0) {
                if (newCount >= cap) {
                    cap *= 2;
                    Component *tmp = (Component*)realloc(newComps, (size_t)cap * sizeof(Component));
                    if (!tmp) { free(newComps); return comps; }
                    newComps = tmp;
                }
                newComps[newCount].x0 = actualX0;
                newComps[newCount].y0 = actualY0;
                newComps[newCount].x1 = actualX1;
                newComps[newCount].y1 = actualY1;
                newComps[newCount].area = area;
                newComps[newCount].lineId = -1;
                newCount++;
            }

            // Next part starts after cut
            leftBound = rightBound + 1;
        }
    }

    free(comps);
    *count = newCount;
    return newComps;
}

/**
 * Groups components into lines of text, from top to bottom.
 * @param[in,out] comps  Components; sorted, and told their line.
 * @param count  How many there are.
 * @param[out] outLineCount  Number of lines.
 * @return The lines, to free with their indices, or NULL without components or if memory runs out.
 */
static Line* assignLines(Component *comps, int count, int *outLineCount) {
    if (count == 0) {
        *outLineCount = 0;
        return NULL;
    }

    qsort(comps, (size_t)count, sizeof(Component), cmpCompY);

    int lineCap = INITIAL_CAPACITY;
    Line *lines = (Line*)malloc((size_t)lineCap * sizeof(Line));
    if (!lines) return NULL;
    int lineCount = 0;

    for (int i = 0; i < count; i++) {
        int bestLine = -1;
        int bestOverlap = -1;
        int h = comps[i].y1 - comps[i].y0 + 1;

        for (int l = 0; l < lineCount; l++) {
            int overlap = minInt(comps[i].y1, lines[l].yMax) - maxInt(comps[i].y0, lines[l].yMin) + 1;
            int lineH = lines[l].yMax - lines[l].yMin + 1;
            int minReq = maxInt(1, minInt(h, lineH) / 3);
            if (overlap >= minReq && overlap > bestOverlap) {
                bestOverlap = overlap;
                bestLine = l;
            }
        }

        if (bestLine < 0) {
            if (lineCount >= lineCap) {
                lineCap *= 2;
                Line *tmp = (Line*)realloc(lines, (size_t)lineCap * sizeof(Line));
                if (!tmp) {
                    for (int l = 0; l < lineCount; l++) free(lines[l].indices);
                    free(lines);
                    return NULL;
                }
                lines = tmp;
            }
            bestLine = lineCount++;
            lines[bestLine].yMin = comps[i].y0;
            lines[bestLine].yMax = comps[i].y1;
            lines[bestLine].capacity = INITIAL_CAPACITY;
            lines[bestLine].count = 0;
            lines[bestLine].indices = (int*)malloc((size_t)INITIAL_CAPACITY * sizeof(int));
            if (!lines[bestLine].indices) {
                for (int l = 0; l < lineCount - 1; l++) free(lines[l].indices);
                free(lines);
                return NULL;
            }
        }

        Line *line = &lines[bestLine];
        if (line->count >= line->capacity) {
            line->capacity *= 2;
            int *tmp = (int*)realloc(line->indices, (size_t)line->capacity * sizeof(int));
            if (!tmp) {
                for (int l = 0; l < lineCount; l++) free(lines[l].indices);
                free(lines);
                return NULL;
            }
            line->indices = tmp;
        }

        line->indices[line->count++] = i;
        line->yMin = minInt(line->yMin, comps[i].y0);
        line->yMax = maxInt(line->yMax, comps[i].y1);
        comps[i].lineId = bestLine;
    }

    // order lines by yMin
    for (int a = 0; a < lineCount - 1; a++) {
        for (int b = a + 1; b < lineCount; b++) {
            if (lines[b].yMin < lines[a].yMin) {
                Line tmp = lines[a];
                lines[a] = lines[b];
                lines[b] = tmp;
            }
        }
    }

    *outLineCount = lineCount;
    return lines;
}

/**
 * Widest gap within a word on a line, in pixels: the largest of 2, 1.8 times the median gap and SPACE_SHARE
 * of the line height. Very large if there are no gaps.
 */
static int computeSpaceThreshold(Component *comps, const Line *line) {
    if (line->count <= 1) return 999999;

    int *gaps = (int*)malloc((size_t)(line->count - 1) * sizeof(int));
    if (!gaps) return 999999;

    int n = 0;
    for (int i = 1; i < line->count; i++) {
        Component prev = comps[line->indices[i - 1]];
        Component cur = comps[line->indices[i]];
        int gap = cur.x0 - prev.x1 - 1;
        if (gap > 0) gaps[n++] = gap;
    }
    if (n == 0) {
        free(gaps);
        return 999999;
    }

    for (int i = 0; i < n - 1; i++) {
        for (int j = i + 1; j < n; j++) {
            if (gaps[j] < gaps[i]) {
                int t = gaps[i];
                gaps[i] = gaps[j];
                gaps[j] = t;
            }
        }
    }

    int median = gaps[n / 2];
    free(gaps);
    // A space is also a fair share of the letter height, however tight the letters are
    int lineHeight = line->yMax - line->yMin + 1;
    return maxInt(maxInt(2, (median * 18) / 10), lineHeight * SPACE_SHARE / 100);
}

/**
 * Bilinear enlargement by a whole factor.
 * @return The larger image, to free(), or NULL if out of memory.
 */
static uint8_t* enlarge(const uint8_t *gray, int width, int height, int factor) {
    uint8_t *out = (uint8_t*)malloc((size_t)width * (size_t)height * (size_t)factor * (size_t)factor);
    if (!out) return NULL;
    for (int y = 0; y < height * factor; y++) {
        float sy = ((float)y + 0.5f) / (float)factor - 0.5f;
        int y0 = clampInt((int)floorf(sy), 0, height - 1), y1 = minInt(y0 + 1, height - 1);
        float fy = sy > (float)y0 ? sy - (float)y0 : 0.0f;
        for (int x = 0; x < width * factor; x++) {
            float sx = ((float)x + 0.5f) / (float)factor - 0.5f;
            int x0 = clampInt((int)floorf(sx), 0, width - 1), x1 = minInt(x0 + 1, width - 1);
            float fx = sx > (float)x0 ? sx - (float)x0 : 0.0f;
            float top = gray[y0 * width + x0] * (1 - fx) + gray[y0 * width + x1] * fx;
            float bottom = gray[y1 * width + x0] * (1 - fx) + gray[y1 * width + x1] * fx;
            out[(size_t)y * (size_t)(width * factor) + (size_t)x] = (uint8_t)(top * (1 - fy) + bottom * fy + 0.5f);
        }
    }
    return out;
}

CharSequence* segmentPhrase(RawImage *img, SegmenterConfig cfg) {
    if (!img || !img->data) {
        fprintf(stderr, "Error: Invalid image passed to segmentPhrase\n");
        return NULL;
    }

    int width = img->width, height = img->height;
    uint8_t *gray = convertToGrayscale(img);
    if (!gray) return NULL;

    // Everything below assumes dark text on a light background
    if (!isDarkOnLight(gray, width, height)) invertGray(gray, width * height);
    int total = width * height;
    stretchPaper(gray, total, calculateOtsuThreshold(gray, total));
    uint8_t threshold = calculateOtsuThreshold(gray, total);
    // Ink, without specks and underlines
    uint8_t *bin = buildBinaryMask(gray, width, height, threshold);
    if (!bin) {
        free(gray);
        return NULL;
    }

    despeckleBinary(bin, width, height);

    int compCount = 0;
    Component *comps = findComponents(bin, width, height, &compCount);
    if (comps && compCount > 0) {
        int textHeight = medianComponentHeight(comps, compCount);
        removeUnderlines(bin, gray, width, height, textHeight);

        // Small letters touch or break at whole pixels: enlarge them and look again
        int factor = textHeight > 0 && textHeight < SMALL_TEXT ? minInt(4, (SMALL_TEXT + textHeight - 1) / textHeight) : 1;
        if (factor > 1 && (long)width * height * factor * factor < 100000000L) {
            uint8_t *large = enlarge(gray, width, height, factor);
            uint8_t *largeBin = large ? buildBinaryMask(large, width * factor, height * factor, threshold) : NULL;
            if (largeBin) {
                free(gray);
                free(bin);
                gray = large;
                bin = largeBin;
                width *= factor;
                height *= factor;
            } else free(large);
        }
        free(comps);
        comps = findComponents(bin, width, height, &compCount);
    }
    if (!comps || compCount == 0) {
        fprintf(stderr, "Warning: No components found in image\n");
        free(comps);
        free(bin);
        free(gray);
        return NULL;
    }

    // One shape per letter, then letters to lines
    mergeDiacritics(comps, &compCount);
    comps = splitWideComponents(comps, &compCount, bin, width, height);

    int lineCount = 0;
    Line *lines = assignLines(comps, compCount, &lineCount);
    if (!lines || lineCount == 0) {
        fprintf(stderr, "Warning: No text lines found in image\n");
        free(lines);
        free(comps);
        free(bin);
        free(gray);
        return NULL;
    }

    CharSequence *seq = (CharSequence*)malloc(sizeof(CharSequence));
    if (!seq) {
        for (int i = 0; i < lineCount; i++) free(lines[i].indices);
        free(lines);
        free(comps);
        free(bin);
        free(gray);
        return NULL;
    }

    seq->chars = (float**)malloc((size_t)INITIAL_CAPACITY * sizeof(float*));
    seq->types = (unsigned char*)malloc((size_t)INITIAL_CAPACITY * sizeof(unsigned char));
    seq->boxes = (GlyphBox*)malloc((size_t)INITIAL_CAPACITY * sizeof(GlyphBox));
    if (!seq->chars || !seq->types || !seq->boxes) {
        free(seq->chars);
        free(seq->types);
        free(seq->boxes);
        free(seq);
        for (int i = 0; i < lineCount; i++) free(lines[i].indices);
        free(lines);
        free(comps);
        free(bin);
        free(gray);
        return NULL;
    }

    // Every letter as the network takes it, with the spaces and line breaks between them
    seq->count = 0;
    seq->capacity = INITIAL_CAPACITY;
    seq->charSize = cfg.targetSize * cfg.targetSize;

    for (int li = 0; li < lineCount; li++) {
        sortLineIndices(lines[li].indices, lines[li].count, comps);

        int spaceThreshold = cfg.spaceThreshold > 0 ? cfg.spaceThreshold : computeSpaceThreshold(comps, &lines[li]);

        for (int i = 0; i < lines[li].count; i++) {
            int idx = lines[li].indices[i];
            if (i > 0) {
                Component prev = comps[lines[li].indices[i - 1]];
                Component cur = comps[idx];
                int gap = cur.x0 - prev.x1 - 1;
                if (gap > spaceThreshold) charSequenceAddSpace(seq);
            }

            GlyphBox box = { comps[idx].x0, comps[idx].y0, comps[idx].x1, comps[idx].y1 };
            float *charData = glyphNormalize(gray, width, box, threshold, cfg.targetSize);
            if (charData && charSequenceAddChar(seq, charData, cfg.targetSize * cfg.targetSize, box) != 0) free(charData);
        }

        if (li < lineCount - 1) charSequenceAddNewline(seq);
    }

    for (int i = 0; i < lineCount; i++) free(lines[i].indices);
    free(lines);
    free(comps);
    free(bin);
    free(gray);

    if (seq->count == 0) {
        freeCharSequence(seq);
        return NULL;
    }

    return seq;
}
