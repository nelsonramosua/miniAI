#include "../../headers/image/Segmenter.h"
#include "../../headers/image/ImagePreprocess.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#define INITIAL_CAPACITY 32

typedef struct {
    int x0, y0, x1, y1;
    int area;
    int lineId;
} Component;

typedef struct {
    int yMin, yMax;
    int *indices;
    int count;
    int capacity;
} Line;

static int maxInt(int a, int b) { return a > b ? a : b; }
static int minInt(int a, int b) { return a < b ? a : b; }
static int clampInt(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static int cmpCompY(const void *a, const void *b) {
    const Component *ca = (const Component*)a;
    const Component *cb = (const Component*)b;
    if (ca->y0 != cb->y0) return (ca->y0 > cb->y0) - (ca->y0 < cb->y0);
    return (ca->x0 > cb->x0) - (ca->x0 < cb->x0);
}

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

static int shouldUseDarkForeground(const uint8_t *gray, int width, int height) {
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

    float avg = borderCount > 0 ? borderSum / (float)borderCount : 255.0f;
    return avg > 128.0f;
}

static uint8_t* buildBinaryMask(const uint8_t *gray, int width, int height, uint8_t threshold, int darkForeground) {
    int total = width * height;
    uint8_t *bin = (uint8_t*)malloc((size_t)total);
    if (!bin) return NULL;

    int effectiveThreshold = darkForeground
        ? clampInt((int)threshold + 14, 0, 255)
        : clampInt((int)threshold - 14, 0, 255);
    for (int i = 0; i < total; i++) {
        int fg = darkForeground ? (gray[i] <= effectiveThreshold) : (gray[i] >= effectiveThreshold);
        bin[i] = fg ? 1u : 0u;
    }

    return bin;
}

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

static int ensureCapacity(CharSequence *seq) {
    if (seq->count < seq->capacity) return 0;
    int newCapacity = seq->capacity * 2;

    float **newChars = (float**)realloc(seq->chars, (size_t)newCapacity * sizeof(float*));
    unsigned char *newTypes = (unsigned char*)realloc(seq->types, (size_t)newCapacity * sizeof(unsigned char));
    if (!newChars || !newTypes) {
        free(newChars);
        free(newTypes);
        return -1;
    }

    seq->chars = newChars;
    seq->types = newTypes;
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

int charSequenceAddChar(CharSequence *seq, float *charData, int charSize) {
    if (!charData) return -1;
    if (ensureCapacity(seq) != 0) return -1;

    seq->chars[seq->count] = charData;
    seq->types[seq->count] = SEG_TOKEN_CHAR;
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
    free(seq);
}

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

static void mergeDiacritics(Component *comps, int *count) {
    int n = *count;
    if (n <= 1) return;

    int medianH = medianComponentHeight(comps, n);
    if (medianH < 1) medianH = 12;
    
    // Pass 1: Only merge dots/accents that are DIRECTLY ABOVE a base glyph (for i, j, accents)
    int accentMaxH = maxInt(4, medianH / 3);  // More restrictive: dots are tiny
    for (int i = 0; i < n; i++) {
        int hi = comps[i].y1 - comps[i].y0 + 1;
        int wi = comps[i].x1 - comps[i].x0 + 1;
        
        // Only consider very small, roughly square components (dots)
        if (hi > accentMaxH || wi > accentMaxH) continue;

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

        if (best >= 0) {
            comps[best].x0 = minInt(comps[best].x0, comps[i].x0);
            comps[best].y0 = minInt(comps[best].y0, comps[i].y0);
            comps[best].x1 = maxInt(comps[best].x1, comps[i].x1);
            comps[best].y1 = maxInt(comps[best].y1, comps[i].y1);
            comps[best].area += comps[i].area;

            comps[i] = comps[n - 1];
            n--;
            i--;
        }
    }

    // Pass 2: Merge only truly tiny fragments (anti-aliasing artifacts, < 8 pixels)
    int tinyArea = maxInt(8, medianH);  // Much smaller threshold
    for (int i = 0; i < n; i++) {
        int wi = comps[i].x1 - comps[i].x0 + 1;
        int hi = comps[i].y1 - comps[i].y0 + 1;
        // Must be tiny in both area AND dimensions
        if (comps[i].area > tinyArea || wi > 2 || hi > 2) continue;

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

        if (best >= 0) {
            comps[best].x0 = minInt(comps[best].x0, comps[i].x0);
            comps[best].y0 = minInt(comps[best].y0, comps[i].y0);
            comps[best].x1 = maxInt(comps[best].x1, comps[i].x1);
            comps[best].y1 = maxInt(comps[best].y1, comps[i].y1);
            comps[best].area += comps[i].area;

            comps[i] = comps[n - 1];
            n--;
            i--;
        }
    }

    // Pass 3: DISABLED - thin stroke merge was too aggressive
    // Characters like 'l', 'i', '1' should not be merged

    *count = n;
}

// Split components that are too wide (likely merged touching characters)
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
            if (bestCut >= 0 && bestInk <= 2) {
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

        for (int p = 0; p < numParts; p++) {
            int leftBound = px0 + p * partWidth;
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
            if (p < numParts - 1) {
                leftBound = rightBound + 1;
            }
        }
    }

    free(comps);
    *count = newCount;
    return newComps;
}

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
    return maxInt(2, (median * 18) / 10);
}

static float* extractFromComponent(const uint8_t *gray, int imgW, int imgH,
                                   const Component *c, int targetSize, int darkForeground) {
    int charW = c->x1 - c->x0 + 1;
    int charH = c->y1 - c->y0 + 1;
    int maxDim = maxInt(charW, charH);
    int margin = maxInt(2, maxDim / 4);
    int square = maxDim + 2 * margin;

    uint8_t *canvas = (uint8_t*)malloc((size_t)square * (size_t)square);
    if (!canvas) return NULL;
    memset(canvas, 255, (size_t)square * (size_t)square);

    // Calculate center of mass (same as ImagePreprocess.c)
    uint8_t threshold = calculateOtsuThreshold(gray, imgW * imgH);
    float sumX = 0, sumY = 0;
    int count = 0;
    for (int y = c->y0; y <= c->y1; y++) {
        for (int x = c->x0; x <= c->x1; x++) {
            uint8_t pix = gray[y * imgW + x];
            int isForeground = darkForeground ? (pix < threshold) : (pix > threshold);
            if (isForeground) {
                sumX += (x - c->x0);
                sumY += (y - c->y0);
                count++;
            }
        }
    }
    
    float comX, comY;
    if (count > 0) {
        comX = sumX / count;
        comY = sumY / count;
    } else {
        comX = charW / 2.0f;
        comY = charH / 2.0f;
    }
    
    // Center by center of mass
    float squareCenter = square / 2.0f;
    int offX = (int)(squareCenter - comX);
    int offY = (int)(squareCenter - comY);

    for (int y = c->y0; y <= c->y1; y++) {
        for (int x = c->x0; x <= c->x1; x++) {
            int dx = offX + (x - c->x0);
            int dy = offY + (y - c->y0);
            if (dx >= 0 && dx < square && dy >= 0 && dy < square) {
                canvas[dy * square + dx] = gray[y * imgW + x];
            }
        }
    }

    uint8_t *resized = (uint8_t*)malloc((size_t)targetSize * (size_t)targetSize);
    if (!resized) {
        free(canvas);
        return NULL;
    }

    float scaleX = (float)square / (float)targetSize;
    float scaleY = (float)square / (float)targetSize;
    for (int y = 0; y < targetSize; y++) {
        for (int x = 0; x < targetSize; x++) {
            float sx = x * scaleX;
            float sy = y * scaleY;
            int x0 = (int)sx;
            int y0 = (int)sy;
            int x1 = (x0 + 1 < square) ? x0 + 1 : x0;
            int y1 = (y0 + 1 < square) ? y0 + 1 : y0;
            float fx = sx - x0;
            float fy = sy - y0;

            float p00 = canvas[y0 * square + x0];
            float p01 = canvas[y0 * square + x1];
            float p10 = canvas[y1 * square + x0];
            float p11 = canvas[y1 * square + x1];

            float v = (1 - fx) * (1 - fy) * p00 + fx * (1 - fy) * p01 +
                      (1 - fx) * fy * p10 + fx * fy * p11;
            resized[y * targetSize + x] = (uint8_t)v;
        }
    }

    free(canvas);

    float *out = (float*)malloc((size_t)targetSize * (size_t)targetSize * sizeof(float));
    if (!out) {
        free(resized);
        return NULL;
    }

    for (int i = 0; i < targetSize * targetSize; i++) {
        float v = (float)resized[i] / 255.0f;
        if (darkForeground) v = 1.0f - v;
        
        // Same normalization as ImagePreprocess.c normalizeAndEnhance()
        v = (v - 0.15f) / 0.75f;
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        out[i] = powf(v, 0.85f);  // Gamma curve
    }

    free(resized);
    (void)imgH;
    return out;
}

CharSequence* segmentPhrase(RawImage *img, SegmenterConfig cfg) {
    if (!img || !img->data) {
        fprintf(stderr, "Error: Invalid image passed to segmentPhrase\n");
        return NULL;
    }

    uint8_t *gray = convertToGrayscale(img);
    if (!gray) return NULL;

    // Bring light-on-dark images to dark-on-light: extractFromComponent pads
    // with white, and its output must be ink = 1 like imagePreprocess().
    int darkForeground = shouldUseDarkForeground(gray, img->width, img->height);
    if (!darkForeground) {
        int totalPixels = img->width * img->height;
        for (int i = 0; i < totalPixels; i++) gray[i] = 255 - gray[i];
        darkForeground = 1;
    }
    uint8_t threshold = calculateOtsuThreshold(gray, img->width * img->height);
    uint8_t *bin = buildBinaryMask(gray, img->width, img->height, threshold, darkForeground);
    if (!bin) {
        free(gray);
        return NULL;
    }

    despeckleBinary(bin, img->width, img->height);

    int compCount = 0;
    Component *comps = findComponents(bin, img->width, img->height, &compCount);
    if (!comps || compCount == 0) {
        fprintf(stderr, "Warning: No components found in image\n");
        free(comps);
        free(bin);
        free(gray);
        return NULL;
    }

    mergeDiacritics(comps, &compCount);
    comps = splitWideComponents(comps, &compCount, bin, img->width, img->height);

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
    if (!seq->chars || !seq->types) {
        free(seq->chars);
        free(seq->types);
        free(seq);
        for (int i = 0; i < lineCount; i++) free(lines[i].indices);
        free(lines);
        free(comps);
        free(bin);
        free(gray);
        return NULL;
    }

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

            float *charData = extractFromComponent(gray, img->width, img->height,
                                                   &comps[idx], cfg.targetSize,
                                                   darkForeground);
            if (charData) charSequenceAddChar(seq, charData, cfg.targetSize * cfg.targetSize);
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

    printf("Segmented %d elements (chars + spaces + newlines)\n", seq->count);
    return seq;
}
