/**
 * @file
 * @brief Tells the sheet of paper on a photograph from what is around it, and evens its light.
 */
#include "../../headers/image/PageParts.h"
#include "../../headers/image/ImagePreprocess.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define SAME_SHEET 0.06f      ///< How much light and colour may change from one block of paper to the next
#define SHADOW_TINT 0.28      ///< How far the colour of a shadow between the corners of the sheet may be from that of the sheet
#define FAINTEST 30           ///< Ink at least this much darker than paper is made darker still on faded sheets
#define FULL_INK 130.0f       ///< Faint ink is made darker until it is this much darker than paper
#define MOST_GAIN 3.0f        ///< But faint ink is not made darker by more than this factor

/**
 * Brightness of the paper in every block: nearly the brightest of its pixels.
 * @param v  Image [height x width].
 * @param width,height  Its size.
 * @param cols,rows  Number of blocks.
 * @param block  Side of a block in pixels.
 * @param around  Looking at the blocks `around` it too, thick letters do not pass for dark paper.
 * @return One value per block, to free(), or NULL if out of memory.
 */
static uint8_t* measureLight(const uint8_t *v, int width, int height, int cols, int rows, int block, int around) {
    uint8_t *light = malloc((size_t)cols * (size_t)rows);
    if (!light) return NULL;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            int histogram[256] = {0}, count = 0, seen = 0, level = 255;
            for (int y = maxI(0, (r - around) * block); y < minI(height, (r + 1 + around) * block); y++)
                for (int x = maxI(0, (c - around) * block); x < minI(width, (c + 1 + around) * block); x++, count++)
                    histogram[v[(ptrdiff_t)y * width + x]]++;
            while (level > 0 && (seen += histogram[level]) * 5 < count) level--;
            light[r * cols + c] = (uint8_t)level;
        }
    return light;
}

/**
 * Adds blocks beside the sheet whose light and colour are nearly those of the sheet there: coloured light
 * changes little by little across a sheet, while the edge to the table is sharp.
 * @param light,strongest  Weakest and strongest colour of each block.
 * @param cols,rows  Number of blocks.
 * @param[in,out] paper  1 for the blocks of the sheet, 0 for the others.
 */
static void growPaper(const uint8_t *light, const uint8_t *strongest, int cols, int rows, uint8_t *paper) {
    for (int changed = 1, round = 0; changed && round < cols + rows; round++) {
        changed = 0;
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < cols; x++) {
                int at = y * cols + x, like = 0;
                if (paper[at]) continue;
                const int next[4] = { x > 0 ? at - 1 : -1, x + 1 < cols ? at + 1 : -1, y > 0 ? at - cols : -1, y + 1 < rows ? at + cols : -1 };
                for (int k = 0; k < 4; k++) {
                    if (next[k] < 0 || !paper[next[k]]) continue;
                    float bright = (float)strongest[at] / (float)maxI(1, strongest[next[k]]), pale = (float)light[at] / (float)maxI(1, light[next[k]]);
                    like += fabsf(bright - 1.0f) < SAME_SHEET && fabsf(pale - 1.0f) < SAME_SHEET;
                }
                if (like) { paper[at] = 1; changed = 1; }
            }
    }
    // What the sheet surrounds, such as a dark logo, is on it. 2 marks what the edge of the image reaches.
    for (int i = 0; i < cols * rows; i++)
        if (!paper[i] && (i % cols == 0 || i % cols == cols - 1 || i < cols || i >= cols * (rows - 1))) paper[i] = 2;
    for (int changed = 1; changed; ) {
        changed = 0;
        for (int i = 0; i < cols * rows; i++) {
            if (paper[i]) continue;   // not at the edge, so it has all four neighbours
            if (paper[i - 1] == 2 || paper[i + 1] == 2 || paper[i - cols] == 2 || paper[i + cols] == 2) { paper[i] = 2; changed = 1; }
        }
    }
    for (int i = 0; i < cols * rows; i++) paper[i] = paper[i] != 2;
}

/**
 * Adds the shadows that cut into the sheet. A sheet has no notches, so between its corners a block may
 * differ more in colour than outside them; fingers differ more still.
 * @param light,strongest  Weakest and strongest colour of each block.
 * @param cols,rows  Number of blocks.
 * @param label,sheet  Blocks with this label are the well lit part of the sheet, which gives its outline: the others
 *     may be table.
 * @param darkest  Weakest colour a shadow must have.
 * @param tint  Weakest to strongest colour of the sheet.
 * @param[in,out] paper  1 for the blocks of the sheet, 0 for the others.
 * @return 0 on success, -1 if out of memory.
 */
static int fillNotches(const uint8_t *light, const uint8_t *strongest, int cols, int rows, const int *label, int sheet, double darkest, double tint, uint8_t *paper) {
    int *corner = malloc(2 * (size_t)rows * sizeof(int)), *end = malloc(2 * (size_t)rows * sizeof(int));
    if (!corner || !end) { free(corner); free(end); return -1; }
    for (int y = 0; y < rows; y++) {
        end[2 * y] = cols;
        end[2 * y + 1] = -1;
        for (int x = 0; x < cols; x++) if (label[y * cols + x] == sheet) { end[2 * y] = minI(end[2 * y], x); end[2 * y + 1] = x; }
    }
    for (int side = 0; side < 2; side++) {   // the outline of the left, then of the right, pulled tight
        int count = 0, sign = side ? -1 : 1;
        for (int y = 0; y < rows; y++) {
            if (end[2 * y + 1] < 0) continue;
            while (count > 1) {
                int a = corner[count - 2], b = corner[count - 1], xa = end[2 * a + side], xb = end[2 * b + side], x = end[2 * y + side];
                if (sign * ((xb - xa) * (y - a) - (x - xa) * (b - a)) < 0) break;   // b stands out
                count--;
            }
            corner[count++] = y;
        }
        for (int i = 1; i < count; i++) {
            int a = corner[i - 1], b = corner[i], xa = end[2 * a + side], xb = end[2 * b + side];
            for (int y = a + 1; y < b; y++) end[2 * y + side] = xa + (xb - xa) * (y - a) / (b - a);
        }
    }
    for (int y = 0; y < rows; y++)
        for (int x = end[2 * y]; x <= end[2 * y + 1]; x++) {
            int i = y * cols + x;
            if (light[i] > darkest && fabs((double)light[i] / maxI(1, strongest[i]) / tint - 1.0) < SHADOW_TINT) paper[i] = 1;
        }
    free(corner);
    free(end);
    return 0;
}

/**
 * Marks the blocks of the sheet: the largest bright area, if the rest is clearly darker, and its shadows.
 * Leaves every block marked when the paper fills the photograph.
 * @param light,strongest  Weakest and strongest colour of each block.
 * @param cols,rows  Number of blocks.
 * @param faded  1 if the sheet may be lit in several colours.
 * @param[out] paper  1 for the blocks of the sheet, 0 for the others.
 * @return 0 on success, -1 if out of memory.
 */
static int findPaper(const uint8_t *light, const uint8_t *strongest, int cols, int rows, int faded, uint8_t *paper) {
    int n = cols * rows, best = 0, bestId = 0, id = 0, threshold = calculateOtsuThreshold(light, n);
    int *label = calloc((size_t)n, sizeof(int)), *stack = malloc((size_t)n * sizeof(int));
    if (!label || !stack) { free(label); free(stack); return -1; }
    double sum[2] = {0};
    int count[2] = {0};
    for (int i = 0; i < n; i++) { sum[light[i] > threshold] += light[i]; count[light[i] > threshold]++; }
    memset(paper, 1, (size_t)n);

    if (count[0] && count[1] && sum[1] / count[1] - sum[0] / count[0] > 40.0) {
        for (int i = 0; i < n; i++) {
            if (label[i] || light[i] <= threshold) continue;
            int top = 0, size = 0;
            stack[top++] = i;
            label[i] = ++id;
            while (top) {
                int at = stack[--top], x = at % cols, y = at / cols;
                const int next[4] = { x > 0 ? at - 1 : -1, x + 1 < cols ? at + 1 : -1, y > 0 ? at - cols : -1, y + 1 < rows ? at + cols : -1 };
                size++;
                for (int k = 0; k < 4; k++)
                    if (next[k] >= 0 && !label[next[k]] && light[next[k]] > threshold) { label[next[k]] = id; stack[top++] = next[k]; }
            }
            if (size > best) { best = size; bestId = id; }
        }
        if (best * 5 > n)
            for (int y = 0; y < rows; y++) {
                // Shadows and dark print inside the sheet belong to it
                int first = cols, last = -1;
                for (int x = 0; x < cols; x++) if (label[y * cols + x] == bestId) { if (first == cols) first = x; last = x; }
                for (int x = 0; x < cols; x++) paper[y * cols + x] = x >= first && x <= last;
            }
    }
    if (best * 5 > n) {
        // Shadows on the sheet keep its colour. Anything much darker or of another colour is table.
        double tint = 0.0, bright = sum[1] / count[1];
        for (int i = 0; i < n; i++) if (label[i] == bestId) tint += (double)light[i] / maxI(1, strongest[i]) / best;
        for (int i = 0; i < n; i++)
            if (!paper[i]) paper[i] = light[i] * 5 > bright && fabs((double)light[i] / maxI(1, strongest[i]) / tint - 1.0) < 0.2;
        // Single blocks follow their surroundings
        for (int round = 0; round < 3; round++) {
            for (int i = 0; i < n; i++) stack[i] = paper[i];
            for (int y = 0; y < rows; y++)
                for (int x = 0; x < cols; x++) {
                    int in = 0, all = 0;
                    for (int v = maxI(0, y - 1); v <= minI(rows - 1, y + 1); v++)
                        for (int u = maxI(0, x - 1); u <= minI(cols - 1, x + 1); u++, all++) in += stack[v * cols + u];
                    paper[y * cols + x] = in * 2 > all;
                }
        }
        if (fillNotches(light, strongest, cols, rows, label, bestId, bright / 5.0, tint, paper) != 0) { free(label); free(stack); return -1; }
    }
    if (best * 5 > n && faded) growPaper(light, strongest, cols, rows, paper);
    // Blocks at the edge are part table
    if (best * 5 > n) {
        for (int i = 0; i < n; i++) label[i] = paper[i];
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < cols; x++)
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++)
                        if (x + dx >= 0 && x + dx < cols && y + dy >= 0 && y + dy < rows && !label[(y + dy) * cols + x + dx])
                            paper[y * cols + x] = 0;
    }
    free(label);
    free(stack);
    return 0;
}

/**
 * Makes faded print as dark as other print. Measured block by block, so that a dark edge or a logo does not
 * hide that the rest is pale.
 * @param[in,out] gray  Evenly lit page.
 * @param width,height  Its size.
 * @param block  Side of a block in pixels.
 * @return 0 on success, -1 if out of memory.
 */
static int raiseContrast(uint8_t *gray, int width, int height, int block) {
    int cols = (width + block - 1) / block, rows = (height + block - 1) / block;
    float *gain = malloc((size_t)cols * (size_t)rows * sizeof(float));
    if (!gain) return -1;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            int histogram[256] = {0}, count = 0, seen = 0, level = 0;
            for (int y = maxI(0, (r - 2) * block); y < minI(height, (r + 3) * block); y++)
                for (int x = maxI(0, (c - 2) * block); x < minI(width, (c + 3) * block); x++, count++)
                    histogram[gray[(ptrdiff_t)y * width + x]]++;
            while (level < 255 && (seen += histogram[level]) * 50 < count) level++;
            int strength = 255 - level;
            gain[r * cols + c] = strength < FAINTEST ? 1.0f : fminf(MOST_GAIN, fmaxf(1.0f, FULL_INK / (float)strength));
        }
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            float fx = fmaxf(0.0f, ((float)x + 0.5f) / (float)block - 0.5f), fy = fmaxf(0.0f, ((float)y + 0.5f) / (float)block - 0.5f);
            int c0 = minI(cols - 1, (int)fx), r0 = minI(rows - 1, (int)fy), c1 = minI(cols - 1, c0 + 1), r1 = minI(rows - 1, r0 + 1);
            fx -= (float)c0;
            fy -= (float)r0;
            float g = (gain[r0 * cols + c0] * (1 - fx) + gain[r0 * cols + c1] * fx) * (1 - fy) + (gain[r1 * cols + c0] * (1 - fx) + gain[r1 * cols + c1] * fx) * fy;
            uint8_t *v = &gray[(ptrdiff_t)y * width + x];
            *v = (uint8_t)fmaxf(0.0f, 255.0f - (255.0f - (float)*v) * g);
        }
    free(gain);
    return 0;
}

uint8_t* evenLight(const RawImage *img, int faded) {
    int width = img->width, height = img->height, side = maxI(width, height);
    int block = maxI(16, side / 100);   // side of the squares in which light and paper are measured
    int cols = (width + block - 1) / block, rows = (height + block - 1) / block;
    size_t total = (size_t)width * (size_t)height;
    uint8_t *gray = convertToGrayscale(img), *weakest = malloc(total);
    uint8_t *light = NULL, *pale = NULL, *hue = NULL, *strongest = malloc(total), *paper = malloc((size_t)cols * (size_t)rows);
    int ok = gray && weakest && strongest && paper;
    if (ok) {
        // Paper is bright in every colour; wood, skin and cloth are weak in at least one
        for (size_t i = 0; i < total; i++) {
            const uint8_t *p = img->data + i * (size_t)img->channels;
            strongest[i] = img->channels >= 3 ? (uint8_t)maxI(p[0], maxI(p[1], p[2])) : p[0];
            weakest[i] = img->channels >= 3 ? (uint8_t)minI(p[0], minI(p[1], p[2])) : p[0];
        }
        light = measureLight(gray, width, height, cols, rows, block, 1);
        pale = measureLight(weakest, width, height, cols, rows, block, 0);
        hue = measureLight(strongest, width, height, cols, rows, block, 0);
        ok = light && pale && hue && findPaper(pale, hue, cols, rows, faded, paper) == 0;
    }
    for (int y = 0; ok && y < height; y++)
        for (int x = 0; x < width; x++) {
            float fx = ((float)x + 0.5f) / (float)block - 0.5f, fy = ((float)y + 0.5f) / (float)block - 0.5f;
            int c0 = maxI(0, (int)floorf(fx)), r0 = maxI(0, (int)floorf(fy)), c1 = minI(cols - 1, c0 + 1), r1 = minI(rows - 1, r0 + 1);
            fx = fx > (float)c0 ? fx - (float)c0 : 0.0f;
            fy = fy > (float)r0 ? fy - (float)r0 : 0.0f;
            float l = (light[r0 * cols + c0] * (1 - fx) + light[r0 * cols + c1] * fx) * (1 - fy) +
                      (light[r1 * cols + c0] * (1 - fx) + light[r1 * cols + c1] * fx) * fy;
            ptrdiff_t at = (ptrdiff_t)y * width + x;
            int inside = paper[r0 * cols + c0] && paper[r0 * cols + c1] && paper[r1 * cols + c0] && paper[r1 * cols + c1];
            float v = inside && l > 1.0f ? (float)gray[at] * 255.0f / l : 255.0f;
            gray[at] = (uint8_t)(v > 255.0f ? 255.0f : v);
        }
    if (ok && faded) ok = raiseContrast(gray, width, height, block) == 0;
    free(weakest);
    free(strongest);
    free(hue);
    free(light);
    free(pale);
    free(paper);
    if (!ok) { free(gray); return NULL; }
    return gray;
}
