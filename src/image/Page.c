/**
 * @file
 * @brief Photographed sheets of paper: evens the light, straightens and flattens the sheet, erases its rules
 * and finds its text.
 */
#include "../../headers/image/Page.h"
#include "../../headers/image/ImagePreprocess.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INK 185              ///< On evenly lit paper (255), anything darker is ink
#define PALE_INK 228         ///< The same on faded prints, where the limit goes up to this
#define RULE_PALER 30        ///< Printed rules are often paler than writing, by up to this
#define MAX_COMPONENTS 20000  ///< Most connected shapes looked at on a page
#define SPECK 6                ///< Smaller shapes, in pixels, are left out once there are very many
#define SAME_SHEET 0.06f      ///< How much light and colour may change from one block of paper to the next
#define SHADOW_TINT 0.28      ///< How far the colour of a shadow between the corners of the sheet may be from that of the sheet
#define PRINTED 50            ///< A printed rule is at least this much darker than the limit for ink; stains are not
#define FAINTEST 30           ///< Ink at least this much darker than paper is made darker still on faded sheets
#define FULL_INK 130.0f       ///< Faint ink is made darker until it is this much darker than paper
#define MOST_GAIN 3.0f        ///< But faint ink is not made darker by more than this factor
#define RULES_SURER 1.3f      ///< printed rules tell the slope of a sheet better than text does

/** The smaller of two numbers. */
static int minI(int a, int b) { return a < b ? a : b; }
/** The larger of two numbers. */
static int maxI(int a, int b) { return a > b ? a : b; }

/** Order of two ints, for qsort(). */
static int compareInts(const void *a, const void *b) {
    int x = *(const int*)a, y = *(const int*)b;
    return (x > y) - (x < y);
}

// ---- Light and paper ----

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
                    histogram[v[(size_t)y * width + x]]++;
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
    float *gain = malloc((size_t)cols * rows * sizeof(float));
    if (!gain) return -1;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            int histogram[256] = {0}, count = 0, seen = 0, level = 0;
            for (int y = maxI(0, (r - 2) * block); y < minI(height, (r + 3) * block); y++)
                for (int x = maxI(0, (c - 2) * block); x < minI(width, (c + 3) * block); x++, count++)
                    histogram[gray[(size_t)y * width + x]]++;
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
            uint8_t *v = &gray[(size_t)y * width + x];
            *v = (uint8_t)fmaxf(0.0f, 255.0f - (255.0f - (float)*v) * g);
        }
    free(gain);
    return 0;
}

/**
 * Divides by the light, blended between block centres, and paints everything off the sheet white.
 * @param img  Photograph.
 * @param faded  1 to make faint print darker too.
 * @return Gray image of the same size, to free(), or NULL if out of memory.
 */
static uint8_t* evenLight(const RawImage *img, int faded) {
    int width = img->width, height = img->height, side = maxI(width, height);
    int block = maxI(16, side / 100);   // side of the squares in which light and paper are measured
    int cols = (width + block - 1) / block, rows = (height + block - 1) / block;
    size_t total = (size_t)width * height;
    uint8_t *gray = convertToGrayscale(img), *weakest = malloc(total);
    uint8_t *light = NULL, *pale = NULL, *hue = NULL, *strongest = malloc(total), *paper = malloc((size_t)cols * rows);
    int ok = gray && weakest && strongest && paper;
    if (ok) {
        // Paper is bright in every colour; wood, skin and cloth are weak in at least one
        for (size_t i = 0; i < total; i++) {
            const uint8_t *p = img->data + i * img->channels;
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
            size_t at = (size_t)y * width + x;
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

// ---- Ruled lines ----

/** A thin horizontal stroke, followed column by column so it may bend a little. */
typedef struct {
    int x0, /**< First column */ x1;  ///< Last column
    float *y;            ///< Centre in each column from x0 to x1, malloc'd
    float yEnd;          ///< Centre at its right end, smoothed
    int thickness;       ///< Average, in pixels
    int next, /**< Chaining of pieces into one rule: the next piece, or -1 */ linked;  ///< 1 if another piece comes before
} Stroke;

/** A list of strokes. Free with strokesFree(). */
typedef struct {
    Stroke *items;  ///< The strokes, malloc'd
    int count, /**< How many there are */ capacity;  ///< How many fit
} Strokes;

/** Frees the strokes and empties the list. */
static void strokesFree(Strokes *s) {
    for (int i = 0; i < s->count; i++) free(s->items[i].y);
    free(s->items);
    *s = (Strokes){0};
}

/**
 * Collects the horizontal strokes of a page, ordered by where they start.
 * @param gray  Page [height x width].
 * @param width,height  Its size.
 * @param ruleInk  Pixels darker than this are ink.
 * @param minLength  Least length, in pixels.
 * @param maxThickness  Most thickness, in pixels.
 * @param[out] found  The strokes; free with strokesFree().
 * @return 0 on success, -1 if out of memory; then the list is empty.
 */
static int findStrokes(const uint8_t *gray, int width, int height, int ruleInk, int minLength, int maxThickness, Strokes *found) {
    *found = (Strokes){0};
    int *open = malloc((size_t)height * sizeof(int)), openCount = 0;
    int *first = malloc((size_t)height * sizeof(int)), *after = malloc((size_t)height * sizeof(int));   // open strokes by row
    int ok = open && first && after;
    for (int x = 0; ok && x <= width; x++) {
        // Close strokes that ended more than two columns ago
        for (int i = 0; i < openCount; ) {
            Stroke *s = &found->items[open[i]];
            if (x < width && x - s->x1 <= 3) { i++; continue; }
            open[i] = open[--openCount];
        }
        if (x == width) break;
        for (int y = 0; y < height; y++) first[y] = -1;
        for (int i = openCount - 1; i >= 0; i--) {
            int row = (int)found->items[open[i]].yEnd;
            after[i] = first[row];
            first[row] = i;
        }
        for (int y = 0; ok && y < height; ) {
            if (gray[(size_t)y * width + x] >= ruleInk) { y++; continue; }
            int y0 = y;
            while (y < height && gray[(size_t)y * width + x] < ruleInk) y++;
            if (y - y0 > maxThickness) continue;
            float centre = (float)(y0 + y - 1) / 2.0f;
            Stroke *s = NULL;
            int chosen = -1;
            for (int row = maxI(0, (int)centre - 2); row <= minI(height - 1, (int)centre + 2); row++)
                for (int i = first[row]; i >= 0; i = after[i]) {
                    Stroke *o = &found->items[open[i]];
                    float off = fabsf(o->yEnd - centre), least = s ? fabsf(s->yEnd - centre) : 1.5f;
                    if (o->x1 < x && (off < least || (off <= least && (!s || i < chosen)))) { s = o; chosen = i; }
                }
            if (!s) {
                if (openCount == height) continue;
                if (found->count == found->capacity) {
                    int capacity = found->capacity ? 2 * found->capacity : 1024;
                    Stroke *grown = realloc(found->items, (size_t)capacity * sizeof(Stroke));
                    if (!grown) { ok = 0; break; }
                    found->items = grown;
                    found->capacity = capacity;
                }
                s = &found->items[found->count];
                *s = (Stroke){ .x0 = x, .x1 = x - 1, .yEnd = centre, .next = -1, .y = malloc(32 * sizeof(float)) };
                if (!s->y) { ok = 0; break; }
                open[openCount++] = found->count++;
            }
            // Columns skipped over get the new height; storage doubles at powers of two
            for (int k = s->x1 + 1; ok && k <= x; k++) {
                int n = k - s->x0;
                if (n >= 32 && (n & (n - 1)) == 0) {
                    float *grown = realloc(s->y, 2 * (size_t)n * sizeof(float));
                    if (!grown) { ok = 0; break; }
                    s->y = grown;
                }
                s->y[n] = centre;
            }
            if (!ok) break;
            s->x1 = x;
            s->yEnd = s->x1 - s->x0 < 3 ? centre : 0.5f * s->yEnd + 0.5f * centre;
            s->thickness += y - y0;   // the sum, until the stroke is complete
        }
    }
    free(open);
    free(first);
    free(after);

    int kept = 0;
    for (int i = 0; ok && i < found->count; i++) {
        int n = found->items[i].x1 - found->items[i].x0 + 1;
        found->items[i].thickness = (found->items[i].thickness + n / 2) / n;
        if (n >= minLength) found->items[kept++] = found->items[i];
        else free(found->items[i].y);
    }
    if (ok) found->count = kept;
    else strokesFree(found);
    return ok ? 0 : -1;
}

/**
 * Swaps rows and columns, so that upright lines become level.
 * @return An image [width x height], to free(), or NULL if out of memory.
 */
static uint8_t* transpose(const uint8_t *in, int width, int height) {
    uint8_t *out = malloc((size_t)width * (size_t)height);
    if (!out) return NULL;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) out[(size_t)x * height + y] = in[(size_t)y * width + x];
    return out;
}

// ---- Perspective ----

/**
 * Finds how the slope of the rules changes over a page. Lines that are parallel on paper meet in one point of
 * the photograph, so their slope depends linearly on their height: slope = base - bend * intercept, measured
 * from the centre.
 * @param strokes  Strokes; scribbles and steep ones are left out.
 * @param width,height  Size of the page.
 * @param[out] base,bend  As above; 0 if there is nothing to go by.
 * @return Number of strokes that count.
 */
static int fitSlopes(const Strokes *strokes, int width, int height, float *base, float *bend) {
    int n = 0;
    float (*line)[3] = malloc((size_t)(strokes->count + 1) * sizeof(*line));   // slope, intercept, weight
    *base = *bend = 0.0f;
    if (!line) return 0;
    for (int i = 0; i < strokes->count; i++) {
        const Stroke *s = &strokes->items[i];
        int length = s->x1 - s->x0 + 1;
        double sx = 0, sy = 0, sxx = 0, sxy = 0, off = 0;
        for (int k = 0; k < length; k++) {
            double x = s->x0 + k - width / 2.0, y = s->y[k] - height / 2.0;
            sx += x; sy += y; sxx += x * x; sxy += x * y;
        }
        double slope = (length * sxy - sx * sy) / (length * sxx - sx * sx), intercept = (sy - slope * sx) / length;
        for (int k = 0; k < length; k++)
            off += fabs(s->y[k] - height / 2.0 - slope * (s->x0 + k - width / 2.0) - intercept);
        if (off / length > 2.0 || fabs(slope) > 0.35) continue;   // a scribble, or running the other way
        line[n][0] = (float)slope;
        line[n][1] = (float)intercept;
        line[n++][2] = (float)length;
    }

    // Least squares, leaving out ever smaller misfits; starts from the most common slope
    float limit = 0.12f, a = 0.0f, b = 0.0f, mostWeight = 0.0f;
    for (int i = 0; i < n; i++) {
        float weight = 0.0f;
        for (int k = 0; k < n; k++) if (fabsf(line[k][0] - line[i][0]) < 0.03f) weight += line[k][2];
        if (weight > mostWeight) { mostWeight = weight; a = line[i][0]; }
    }
    for (int round = 0; round < 8 && n > 0; round++, limit = fmaxf(0.012f, limit * 0.6f)) {
        double w = 0, sb = 0, sm = 0, sbb = 0, sbm = 0;
        int used = 0;
        for (int i = 0; i < n; i++) {
            if (fabsf(line[i][0] - (a - b * line[i][1])) > limit) continue;
            double q = line[i][2], c = line[i][1], m = line[i][0];
            w += q; sb += q * c; sm += q * m; sbb += q * c * c; sbm += q * c * m;
            used++;
        }
        if (!used) break;
        double spread = sbb / w - (sb / w) * (sb / w);
        // Perspective only shows in lines far apart
        b = used >= 4 && spread > 0.02 * height * height ? (float)(-(sbm / w - sb / w * sm / w) / spread) : 0.0f;
        a = (float)(sm / w + b * sb / w);
    }
    *base = a;
    *bend = b;
    free(line);
    return n;
}

/**
 * The slope at which the ink falls into the clearest rows, for sheets without rules.
 * @param page  The page.
 * @param rules  Slope of the rules.
 * @return The slope; `rules` unless another is clearly better.
 */
static float textSlope(const Page *page, float rules) {
    int width = page->width, height = page->height, step = maxI(1, maxI(width, height) / 1000), n = 0;
    int bins = height / step + 2 * width / step / 2 + 2, room = (width / step + 1) * (height / step + 1);
    float *x = malloc((size_t)room * sizeof(float)), *y = malloc((size_t)room * sizeof(float)), best = rules, most = 0.0f;
    int *rows = malloc((size_t)bins * sizeof(int));
    for (int v = 0; x && y && rows && v < height; v += step)
        for (int u = 0; u < width; u += step)
            if (page->gray[(size_t)v * width + u] < page->ink) { x[n] = (float)(u - width / 2) / (float)step; y[n++] = (float)v / (float)step; }
    for (int i = -1; n > 200 && i <= 120; i++) {
        float slope = i < 0 ? rules : (float)(i - 60) * 0.005f, score = 0.0f;
        memset(rows, 0, (size_t)bins * sizeof(int));
        for (int k = 0; k < n; k++) {
            int row = (int)(y[k] - slope * x[k] + (float)width / (float)step / 2);
            if (row >= 0 && row < bins) rows[row]++;
        }
        for (int k = 1; k < bins; k++) score += (float)(rows[k] - rows[k - 1]) * (float)(rows[k] - rows[k - 1]);
        if (i < 0) score *= RULES_SURER;
        if (score > most) { most = score; best = slope; }
    }
    free(x);
    free(y);
    free(rows);
    return best;
}

/**
 * Redraws the page so that its ruled lines run straight across and down. Leaves it as it is if no sensible
 * view does that.
 * @param[in,out] page  The page; gets a new image, size and view.
 * @param byText  1 if rows of text can tell the slope too.
 * @return 0 on success, -1 if out of memory.
 */
static int straighten(Page *page, int byText) {
    int width = page->width, height = page->height, side = maxI(width, height);
    float across, acrossBend, down, downBend;
    Strokes strokes;
    if (findStrokes(page->gray, width, height, page->ink + RULE_PALER, maxI(16, side / 15), maxI(4, side / 200), &strokes) != 0) return -1;
    fitSlopes(&strokes, width, height, &across, &acrossBend);
    strokesFree(&strokes);
    float text = byText ? textSlope(page, across) : across;
    if (fabsf(text - across) > 0.01f) { across = text; acrossBend = 0.0f; }
    uint8_t *turned = transpose(page->gray, width, height);
    if (!turned || findStrokes(turned, height, width, page->ink + RULE_PALER, maxI(16, side / 15), maxI(4, side / 200), &strokes) != 0) { free(turned); return -1; }
    int uprights = fitSlopes(&strokes, height, width, &down, &downBend);
    strokesFree(&strokes);
    free(turned);
    if (uprights < 2) { down = -across; downBend = 0.0f; }   // assume a plain rotation
    if (fabsf(acrossBend) * width + fabsf(downBend) * height > 1.0f) acrossBend = downBend = 0.0f;

    // From the new page to the photograph, both measured from their centres:
    //   x = (X + down * Y) / q,  y = (across * X + Y) / q,  q = 1 + acrossBend * X + downBend * Y
    float left = 0, right = 0, top = 0, bottom = 0;
    for (int i = 0; i < 4; i++) {
        float x = (i & 1 ? 0.5f : -0.5f) * (float)width, y = (i & 2 ? 0.5f : -0.5f) * (float)height;
        float a = 1 - x * acrossBend, b = down - x * downBend, c = across - y * acrossBend, d = 1 - y * downBend, det = a * d - b * c;
        if (det < 0.2f) return 0;   // no sensible view: leave the page as it is
        float X = (d * x - b * y) / det, Y = (a * y - c * x) / det;
        left = fminf(left, X); right = fmaxf(right, X); top = fminf(top, Y); bottom = fmaxf(bottom, Y);
    }
    int outW = (int)(right - left) + 1, outH = (int)(bottom - top) + 1;
    if ((double)outW * outH > 4.0 * width * height) return 0;
    uint8_t *out = malloc((size_t)outW * (size_t)outH);
    if (!out) return -1;
    #pragma omp parallel for schedule(static)
    for (int oy = 0; oy < outH; oy++)
        for (int ox = 0; ox < outW; ox++) {
            float X = left + (float)ox, Y = top + (float)oy, q = 1 + acrossBend * X + downBend * Y;
            float x = (X + down * Y) / q + width / 2.0f, y = (across * X + Y) / q + height / 2.0f;
            int x0 = (int)floorf(x), y0 = (int)floorf(y);
            uint8_t *to = &out[(size_t)oy * outW + ox];
            *to = 255;
            if (q < 0.2f || x0 < 0 || y0 < 0 || x0 + 1 >= width || y0 + 1 >= height) continue;
            const uint8_t *p = page->gray + (size_t)y0 * width + x0;
            float fx = x - (float)x0, fy = y - (float)y0;
            *to = (uint8_t)((p[0] * (1 - fx) + p[1] * fx) * (1 - fy) + (p[width] * (1 - fx) + p[width + 1] * fx) * fy + 0.5f);
        }
    free(page->gray);
    *page = (Page){ .gray = out, .width = outW, .height = outH, .ink = page->ink,
                    .view = { .left = left, .top = top, .across = across, .acrossBend = acrossBend, .down = down, .downBend = downBend,
                              .width = width, .height = height } };
    return 0;
}

/**
 * Levels a page whose paper bends. Follows the slope of nearby rules across the page and moves every column
 * up or down until they are level.
 * @param[in,out] page  The page; gets a new image, and PageView::rise.
 * @return 0 on success, -1 if out of memory.
 */
static int flatten(Page *page) {
    enum { STEP = PAGE_RISE_STEP, PIECE = 64 };
    int width = page->width, height = page->height, side = maxI(width, height);
    int cols = width / STEP + 2, rows = height / STEP + 2;
    Strokes s;
    if (findStrokes(page->gray, width, height, page->ink + RULE_PALER, maxI(16, side / 15), maxI(4, side / 200), &s) != 0) return -1;
    float *slope = calloc((size_t)cols * rows, sizeof(float)), *weight = malloc((size_t)cols * rows * sizeof(float));
    uint8_t *out = malloc((size_t)width * height);
    int ok = slope && weight && out;
    // Without rules nearby the page is taken to be level already
    for (int i = 0; ok && i < cols * rows; i++) weight[i] = 0.3f;

    float reachX = (float)side / 10, reachY = (float)side / 14;
    for (int i = 0; ok && i < s.count; i++) {
        const Stroke *a = &s.items[i];
        for (int from = 0; from + PIECE <= a->x1 - a->x0 + 1; from += PIECE) {
            double sum = 0, mean = 0;
            for (int k = 0; k < PIECE; k++) { sum += (k - (PIECE - 1) / 2.0) * a->y[from + k]; mean += a->y[from + k] / PIECE; }
            float m = (float)(sum / (PIECE * (PIECE * PIECE - 1.0) / 12.0)), cx = (float)(a->x0 + from + PIECE / 2);
            if (fabsf(m) > 0.12f) continue;
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++) {
                    float dx = ((float)(c * STEP) - cx) / reachX, dy = ((float)(r * STEP) - (float)mean) / reachY, d = dx * dx + dy * dy;
                    if (d > 9.0f) continue;
                    float w = expf(-d);
                    slope[r * cols + c] += w * m;
                    weight[r * cols + c] += w;
                }
        }
    }
    strokesFree(&s);
    // Adding up the slopes from the middle column gives the height of each rule there
    for (int r = 0; ok && r < rows; r++) {
        float *line = slope + r * cols, *rise = weight + r * cols;
        for (int c = 0; c < cols; c++) line[c] /= rise[c];
        rise[cols / 2] = 0.0f;
        for (int c = cols / 2 + 1; c < cols; c++) rise[c] = rise[c - 1] + STEP * (line[c - 1] + line[c]) / 2;
        for (int c = cols / 2 - 1; c >= 0; c--) rise[c] = rise[c + 1] - STEP * (line[c + 1] + line[c]) / 2;
    }
    for (int y = 0; ok && y < height; y++)
        for (int x = 0; x < width; x++) {
            int c = x / STEP, r = y / STEP;
            float fx = (float)(x % STEP) / STEP, fy = (float)(y % STEP) / STEP;
            const float *a = weight + r * cols + c, *b = a + cols;
            float from = (float)y + (a[0] * (1 - fx) + a[1] * fx) * (1 - fy) + (b[0] * (1 - fx) + b[1] * fx) * fy;
            int y0 = (int)floorf(from);
            float f = from - (float)y0;
            out[(size_t)y * width + x] = y0 < 0 || y0 + 1 >= height ? 255 :
                (uint8_t)(page->gray[(size_t)y0 * width + x] * (1 - f) + page->gray[(size_t)(y0 + 1) * width + x] * f + 0.5f);
        }
    free(slope);
    if (!ok) { free(weight); free(out); return -1; }
    page->view.rise = weight;
    page->view.riseCols = cols;
    page->view.riseRows = rows;
    free(page->gray);
    page->gray = out;
    return 0;
}

// ---- Erasing rules ----

/**
 * Finds the ink of a rule in one column.
 * @param gray  Page [height x width].
 * @param width,height  Its size.
 * @param x  Column.
 * @param y  Centre of the rule.
 * @param ruleInk  Pixels darker than this are ink.
 * @param[out] top,bottom  First and last row of the ink, or the row nearest to `y` if there is none.
 * @return Its height, 0 if there is none.
 */
static int inkAt(const uint8_t *gray, int width, int height, int x, float y, int ruleInk, int *top, int *bottom) {
    int at = -1, middle = (int)lroundf(y);
    for (int d = 0; d <= 2 && at < 0; d++) {
        if (middle - d >= 0 && middle - d < height && gray[(size_t)(middle - d) * width + x] < ruleInk) at = middle - d;
        else if (middle + d >= 0 && middle + d < height && gray[(size_t)(middle + d) * width + x] < ruleInk) at = middle + d;
    }
    *top = *bottom = at < 0 ? maxI(0, minI(height - 1, middle)) : at;   // too faint to count as ink
    if (at < 0) return 0;
    while (*top > 0 && gray[(size_t)(*top - 1) * width + x] < ruleInk) (*top)--;
    while (*bottom + 1 < height && gray[(size_t)(*bottom + 1) * width + x] < ruleInk) (*bottom)++;
    return *bottom - *top + 1;
}

/**
 * Paints one column of a rule white. Where a letter touches or crosses the rule the ink is taller than the
 * rule alone, and stays: a trace of rule under a letter does little harm. Where a letter is only near, the ink
 * between them is a pale blur, and the rule goes up to its palest point.
 * @param[in,out] gray  Page to erase from.
 * @param before  The page before any erasing.
 * @param width,height  Its size.
 * @param x  Column.
 * @param y  Centre of the rule.
 * @param thickness  Of the rule.
 * @param ruleInk  Pixels darker than this are ink.
 */
static void eraseColumn(uint8_t *gray, const uint8_t *before, int width, int height, int x, float y, int thickness, int ruleInk) {
    int top, bottom;
    if (inkAt(before, width, height, x, y, ruleInk, &top, &bottom) > thickness + 1) {
        const uint8_t *column = before + x;
        int darkest = top;
        for (int k = maxI(top, (int)lroundf(y) - 1); k <= minI(bottom, (int)lroundf(y) + 1); k++)
            if (column[(size_t)k * width] < column[(size_t)darkest * width] || darkest < (int)lroundf(y) - 1) darkest = k;
        int dark = (column[(size_t)darkest * width] + ruleInk) / 2, first = darkest, last = darkest;
        while (first > 0 && column[(size_t)(first - 1) * width] < dark) first--;
        while (last + 1 < height && column[(size_t)(last + 1) * width] < dark) last++;
        if (last - first + 1 > thickness + 1 || column[(size_t)darkest * width] > ruleInk - PRINTED) return;
        while (first > 0 && column[(size_t)(first - 1) * width] > column[(size_t)first * width]) first--;
        while (last + 1 < height && column[(size_t)(last + 1) * width] > column[(size_t)last * width]) last++;
        for (int k = first; k <= last; k++) gray[(size_t)k * width + x] = 255;
        return;
    }
    for (int k = maxI(0, top - 2); k <= minI(height - 1, bottom + 2); k++) gray[(size_t)k * width + x] = 255;
}

/** The height of a chain of strokes at a column from the start of stroke `a` to the start of the next. */
static float heightAt(const Strokes *s, const Stroke *a, int x) {
    if (x <= a->x1) return a->y[x - a->x0];
    const Stroke *b = &s->items[a->next];
    return a->yEnd + (b->y[0] - a->yEnd) * (float)(x - a->x1) / (float)(b->x0 - a->x1);
}

/**
 * Whether a chain of strokes is a row of letters instead of a rule. The tops or feet of a row of letters also
 * line up. Unlike along a rule, stems rise or hang from some of the columns and there is no ink in some
 * others. Better to leave a rule than to cut letters.
 * @param gray  Page [height x width].
 * @param width,height  Its size.
 * @param s  Strokes.
 * @param first  First stroke of the chain.
 * @param span  Length of the chain in columns.
 * @param thickness  Of the strokes.
 * @param ruleInk  Pixels darker than this are ink.
 */
static int isRowOfLetters(const uint8_t *gray, int width, int height, const Strokes *s, int first, int span, int thickness, int ruleInk) {
    int stems = 0, empty = 0, top, bottom;
    for (int k = first; k >= 0; k = s->items[k].next) {
        const Stroke *a = &s->items[k];
        int end = a->next < 0 ? a->x1 + 1 : s->items[a->next].x0;
        for (int x = a->x0; x < end; x++) {
            int ink = inkAt(gray, width, height, x, heightAt(s, a, x), ruleInk, &top, &bottom);
            stems += ink > thickness + 1;
            empty += ink == 0;
        }
    }
    return stems * 20 > span && empty * 30 > span;
}

/**
 * Joins strokes that continue each other and erases those too long to be part of a letter.
 * @param[in,out] gray  Page [height x width].
 * @param width,height  Its size.
 * @param side  Longer side of the photograph, which sets the lengths.
 * @param ruleInk  Pixels darker than this are ink.
 * @return 0 on success, -1 if out of memory.
 */
static int eraseRules(uint8_t *gray, int width, int height, int side, int ruleInk) {
    int minLength = maxI(24, side / 12), reach = side / 12, maxThickness = maxI(4, side / 200);
    Strokes s;
    uint8_t *before = malloc((size_t)width * height);
    if (!before || findStrokes(gray, width, height, ruleInk, maxI(5, side / 200), maxThickness, &s) != 0) { free(before); return -1; }
    memcpy(before, gray, (size_t)width * height);

    // Strokes come ordered by where they start, so a continuation always comes later. They are looked up by the
    // row in which they start.
    int *first = malloc((size_t)height * sizeof(int)), *after = malloc(((size_t)s.count + 1) * sizeof(int));
    if (!first || !after) { free(first); free(after); strokesFree(&s); free(before); return -1; }
    for (int y = 0; y < height; y++) first[y] = -1;
    for (int k = s.count - 1; k >= 0; k--) {
        int row = (int)s.items[k].y[0];
        after[k] = first[row];
        first[row] = k;
    }
    for (int i = 0; i < s.count; i++) {
        Stroke *a = &s.items[i];
        int n = a->x1 - a->x0 + 1, back = minI(n - 1, 60), best = -1;
        float slope = n > 20 ? (a->y[n - 1] - a->y[n - 1 - back]) / (float)back : 0.0f, cost = 1e9f;
        if (fabsf(slope) > 0.05f) slope = 0.0f;
        int end = (int)a->y[n - 1], away = 4 + (int)(fabsf(slope) * (float)reach);
        for (int row = maxI(0, end - away); row <= minI(height - 1, end + away); row++)
            for (int k = first[row]; k >= 0 && s.items[k].x0 <= a->x1 + reach; k = after[k]) {
                Stroke *b = &s.items[k];
                int gap = b->x0 - a->x1;
                if (k <= i || b->linked || gap < 1) continue;
                float off = fabsf(b->y[0] - (a->y[n - 1] + slope * (float)gap)), price = (float)gap + 8 * off;
                if (off <= 2.5f && (price < cost || (price <= cost && k < best))) { cost = price; best = k; }
            }
        if (best >= 0) { a->next = best; s.items[best].linked = 1; }
    }
    free(first);
    free(after);
    for (int i = 0; i < s.count; i++) {
        if (s.items[i].linked) continue;
        int inked = 0, last = i, longest = 0;
        for (int k = i; k >= 0; k = s.items[k].next) {
            int n = s.items[k].x1 - s.items[k].x0 + 1;
            inked += n;
            longest = maxI(longest, n);
            last = k;
        }
        int span = s.items[last].x1 - s.items[i].x0 + 1;
        float rise = fabsf(s.items[last].yEnd - s.items[i].y[0]);
        // Too short, not level, or too broken for a rule
        if (span < minLength || rise > 0.05f * (float)span + 2.0f || inked * 5 < span * 2 || longest * 4 < minLength) continue;
        int usual = 0, weight = 0;   // thickness of the rule, from its longer pieces
        for (int k = i; k >= 0; k = s.items[k].next) {
            const Stroke *a = &s.items[k];
            int n = a->x1 - a->x0 + 1;
            usual += a->thickness * n;
            weight += n;
        }
        usual = (usual + weight / 2) / weight;
        if (isRowOfLetters(before, width, height, &s, i, span, usual, ruleInk)) continue;
        for (int k = i; k >= 0; k = s.items[k].next) {
            const Stroke *a = &s.items[k];
            int end = a->next < 0 ? a->x1 + 1 : s.items[a->next].x0;
            for (int x = a->x0; x < end; x++) eraseColumn(gray, before, width, height, x, heightAt(&s, a, x), usual, ruleInk);
        }
    }
    strokesFree(&s);
    free(before);
    return 0;
}

/**
 * The value of Page::ink: towards the paper from the darkest writing, by three fifths of the way, between INK
 * and PALE_INK.
 */
static int inkLevel(const Page *page) {
    long histogram[256] = {0}, seen = 0, total = (long)page->width * page->height;
    for (long i = 0; i < total; i++) histogram[page->gray[i]]++;
    int darkest = 0;
    while (darkest < 255 && (seen += histogram[darkest]) * 200 < total) darkest++;
    return maxI(INK, minI(PALE_INK, 255 - (255 - darkest) * 2 / 5));
}

int pageFromPhoto(const RawImage *img, int faded, Page *page) {
    *page = (Page){ .gray = evenLight(img, faded), .width = img->width, .height = img->height, .ink = INK,
                    .view = { .left = -(float)img->width / 2, .top = -(float)img->height / 2, .width = img->width, .height = img->height } };
    if (page->gray) page->ink = inkLevel(page);
    int side = maxI(img->width, img->height), ok = page->gray && straighten(page, faded) == 0 && flatten(page) == 0;
    uint8_t *turned = ok ? transpose(page->gray, page->width, page->height) : NULL;
    ok = turned && eraseRules(page->gray, page->width, page->height, side, page->ink + RULE_PALER) == 0 &&
         eraseRules(turned, page->height, page->width, side, page->ink + RULE_PALER) == 0;
    // Each pass sees the untouched page, so crossings do not cut the other direction into pieces
    if (ok)
        for (int y = 0; y < page->height; y++)
            for (int x = 0; x < page->width; x++)
                if (turned[(size_t)x * page->height + y] == 255) page->gray[(size_t)y * page->width + x] = 255;
    free(turned);
    if (!ok) pageFree(page);
    return ok ? 0 : -1;
}

void pageFree(Page *page) {
    free(page->gray);
    free(page->view.rise);
    *page = (Page){0};
}

void pageToPhoto(const Page *page, float x, float y, float *photoX, float *photoY) {
    const PageView *v = &page->view;
    if (v->rise) {
        float gx = fminf(fmaxf(x / PAGE_RISE_STEP, 0.0f), (float)v->riseCols - 1.001f), gy = fminf(fmaxf(y / PAGE_RISE_STEP, 0.0f), (float)v->riseRows - 1.001f);
        int c = (int)gx, r = (int)gy;
        float fx = gx - (float)c, fy = gy - (float)r;
        const float *a = v->rise + r * v->riseCols + c, *b = a + v->riseCols;
        y += (a[0] * (1 - fx) + a[1] * fx) * (1 - fy) + (b[0] * (1 - fx) + b[1] * fx) * fy;
    }
    float X = v->left + x, Y = v->top + y, q = fmaxf(0.2f, 1 + v->acrossBend * X + v->downBend * Y);
    *photoX = (X + v->down * Y) / q + (float)v->width / 2;
    *photoY = (v->across * X + Y) / q + (float)v->height / 2;
}

// ---- Text ----

/**
 * @var Blob::box
 * Where it is
 * @var Blob::area
 * Pixels
 * @var Blob::group
 * Another shape of the same text, itself at the root; see findRoot()
 */
/** A connected shape of ink. Shapes joined into one stretch of text form a tree. */
typedef struct { GlyphBox box; int area, group; } Blob;

/** The shape that stands for the whole stretch of text of shape `i`. Shortens the way there. */
static int findRoot(Blob *blobs, int i) {
    while (blobs[i].group != i) i = blobs[i].group = blobs[blobs[i].group].group;
    return i;
}

/** Order of two stretches of text by row, then from left to right, for qsort(). */
static int compareTexts(const void *a, const void *b) {
    const PageText *x = a, *y = b;
    if (x->row != y->row) return x->row - y->row;
    return x->box.x0 - y->box.x0;
}

/** Order of two stretches of text by the height of their middle, for qsort(). */
static int compareCentres(const void *a, const void *b) {
    const PageText *x = a, *y = b;
    return (x->box.y0 + x->box.y1) - (y->box.y0 + y->box.y1);
}

/**
 * Joins letters into stretches of text: those next to each other, and dots, accents and broken strokes above
 * or below.
 * @param[in,out] blobs  Shapes; their groups change.
 * @param count  How many there are.
 * @param height  Usual height of a letter.
 */
static void joinBlobs(Blob *blobs, int count, int height) {
    for (int i = 0; i < count; i++)
        for (int k = i + 1; k < count; k++) {
            const GlyphBox *a = &blobs[i].box, *b = &blobs[k].box;
            int gapX = maxI(a->x0, b->x0) - minI(a->x1, b->x1), gapY = maxI(a->y0, b->y0) - minI(a->y1, b->y1);
            int smaller = minI(a->y1 - a->y0, b->y1 - b->y0) + 1;
            int beside = -gapY * 5 >= smaller * 2 && gapX * 5 < height * 8;    // next to each other
            int stacked = gapX < 0 && gapY * 3 < height && smaller * 2 < height;   // dots, accents, broken strokes
            if (beside || stacked) blobs[findRoot(blobs, i)].group = findRoot(blobs, k);
        }
}

/**
 * Solves a 3x3 system by elimination.
 * @param[in,out] m  Coefficients, and the right side in the last column, which gets the solution.
 * @return 0 on success, -1 if there is no single solution.
 */
static int solve3(double m[3][4]) {
    for (int c = 0; c < 3; c++) {
        int best = c;
        for (int r = c + 1; r < 3; r++) if (fabs(m[r][c]) > fabs(m[best][c])) best = r;
        if (fabs(m[best][c]) < 1e-9) return -1;
        for (int k = 0; k < 4; k++) { double t = m[c][k]; m[c][k] = m[best][k]; m[best][k] = t; }
        for (int r = 0; r < 3; r++) {
            if (r == c) continue;
            double f = m[r][c] / m[c][c];
            for (int k = c; k < 4; k++) m[r][k] -= f * m[c][k];
        }
    }
    for (int r = 0; r < 3; r++) m[r][3] /= m[r][r];
    return 0;
}

/**
 * Levels a stretch of text on a slope or a bend: fits a parabola to the feet of its letters and moves each
 * column so that they stand on a straight line. Leaves it as it is if there are too few letters to tell.
 * @param[in,out] t  Text; gets a new image, and its place, slope and bend.
 * @param blobs,textOf,kept  Shapes, the text each belongs to, and how many there are.
 * @param mine  Number of this text.
 * @param usual  Usual height of a letter.
 * @return 0 on success, -1 if out of memory.
 */
static int levelText(PageText *t, const Blob *blobs, const int *textOf, int kept, int mine, int usual) {
    double curve[3] = {0}, half = t->width / 2.0;
    int letters = 0;
    float limit = 1e9f;
    for (int round = 0; round < 6; round++) {
        double m[3][4] = {{0}};
        int used = 0;
        for (int i = 0; i < kept; i++) {
            const GlyphBox *b = &blobs[i].box;
            if (textOf[i] != mine || (b->y1 - b->y0 + 1) * 2 < usual) continue;
            double x = ((b->x0 + b->x1) / 2.0 - (t->box.x0 - t->margin) - half) / half, y = b->y1 - t->box.y0;
            // Tails of g, p and q hang below the line, so they count less far than what is above
            double off = y - (curve[0] + curve[1] * x + curve[2] * x * x);
            if (round && (off > limit * 0.6f || -off > limit)) continue;
            const double v[3] = { 1, x, x * x };
            for (int a = 0; a < 3; a++) { for (int c = 0; c < 3; c++) m[a][c] += v[a] * v[c]; m[a][3] += v[a] * y; }
            used++;
        }
        if (round == 0) letters = used;
        if (letters < 8 || used < 6) return 0;   // too few letters to tell
        for (int a = 1; a < 3; a++) m[a][a] += 1e-3 * used;
        if (solve3(m) != 0) return 0;
        for (int a = 0; a < 3; a++) curve[a] = m[a][3];
        limit = fmaxf((float)usual * 0.15f, (float)usual * (round == 0 ? 1.0f : 0.6f / (float)round));
    }

    int extra = (int)ceil(fabs(curve[1]) + fabs(curve[2])) + 1, height = t->height + 2 * extra;
    if (extra > 4 * usual) return 0;
    uint8_t *out = malloc((size_t)t->width * (size_t)height);
    if (!out) return -1;
    for (int x = 0; x < t->width; x++) {
        double u = (x - half) / half, shift = curve[1] * u + curve[2] * u * u;
        for (int y = 0; y < height; y++) {
            double from = y - extra + shift;
            int y0 = (int)floor(from);
            float f = (float)(from - y0);
            int a = y0 >= 0 && y0 < t->height ? t->gray[(size_t)y0 * t->width + x] : 255;
            int b = y0 + 1 >= 0 && y0 + 1 < t->height ? t->gray[(size_t)(y0 + 1) * t->width + x] : 255;
            out[(size_t)y * t->width + x] = (uint8_t)((float)a * (1 - f) + (float)b * f + 0.5f);
        }
    }
    // The letters now stand between two rows of the levelled text
    int first = height, last = -1;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < t->width; x++)
            if (out[(size_t)y * t->width + x] < PALE_INK) { if (y < first) first = y; last = y; break; }
    if (last >= first) {
        t->top = (float)(t->box.y0 - t->margin - extra + first);
        t->bottom = (float)(t->box.y0 - t->margin - extra + last);
        double inner = (t->box.x1 - t->box.x0) / 2.0 / half;   // without the margin
        t->slope = (float)(curve[1] * inner);
        t->bend = (float)(curve[2] * inner * inner);
    }
    free(t->gray);
    t->gray = out;
    t->height = height;
    return 0;
}

/**
 * Gives every pixel within `reach` of a labelled one the label nearest to it.
 * @param[in,out] label  One per pixel [height x width]; -1 is no label.
 * @param width,height  Size of the page.
 * @param reach  Distance in pixels.
 * @return 0 on success, -1 if out of memory.
 */
static int spreadLabels(int *label, int width, int height, int reach) {
    size_t total = (size_t)width * height;
    int *steps = malloc(total * sizeof(int));   // distance: 3 across, 4 diagonally
    if (!steps) return -1;
    for (size_t i = 0; i < total; i++) steps[i] = label[i] >= 0 ? 0 : 3 * reach + 1;
    for (int pass = 0; pass < 2; pass++) {
        int way = pass ? -1 : 1;
        for (int row = 0; row < height; row++)
            for (int col = 0; col < width; col++) {
                int x = pass ? width - 1 - col : col, y = pass ? height - 1 - row : row, at = y * width + x;
                const int from[4][3] = { { -way, 0, 3 }, { 0, -way, 3 }, { -way, -way, 4 }, { way, -way, 4 } };
                for (int k = 0; k < 4; k++) {
                    int nx = x + from[k][0], ny = y + from[k][1];
                    if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
                    int d = steps[ny * width + nx] + from[k][2];
                    if (d < steps[at]) { steps[at] = d; label[at] = label[ny * width + nx]; }
                }
            }
    }
    free(steps);
    return 0;
}

/**
 * Finds the row that parts two lines read as one stretch of text: between two lines there is far less ink
 * than in either.
 * @param ink  Ink of the stretch, per row.
 * @param rows  Number of rows.
 * @param usual  Usual height of a letter.
 * @return The row, or -1 if there is none.
 */
static int valleyBetweenLines(const int *ink, int rows, int usual) {
    int best = -1, half = maxI(3, usual * 3 / 5), peak = 0;
    float least = 0.25f;
    for (int y = 0; y < rows; y++) peak = maxI(peak, ink[y]);
    for (int cut = half; cut < rows - half; cut++) {
        int above = 0, below = 0;
        for (int y = 0; y < rows; y++) {
            if (y < cut) above = maxI(above, ink[y]);
            else if (y > cut) below = maxI(below, ink[y]);
        }
        int lower = minI(above, below);
        if (lower * 5 < peak * 2) continue;
        float share = (float)ink[cut] / (float)lower;
        if (share < least) { least = share; best = cut; }
    }
    return best;
}

/**
 * Parts lines that are close together, where tails and dots join them. Such stretches of text are split
 * again, and the letters that touch are cut. Labels and blobs may be added.
 * @param[in,out] blobs  Shapes, room for MAX_COMPONENTS.
 * @param[in,out] kept  How many there are.
 * @param[in,out] label  Label of every pixel [height x width], 0 for paper.
 * @param[in,out] labels  Highest label.
 * @param[in,out] slot  Shape of each label, -1 for none.
 * @param width,height  Size of the page.
 * @param usual  Usual height of a letter.
 * @return 0 on success, -1 if out of memory.
 */
static int partLines(Blob *blobs, int *kept, int *label, int *labels, int *slot, int width, int height, int usual) {
    int *ink = malloc((size_t)height * sizeof(int)), *mine = malloc(MAX_COMPONENTS * sizeof(int)), failed = !ink || !mine;
    int next = 0;
    while (next < *kept && !failed) {
        int root = next++;
        if (blobs[root].group != root) continue;
        GlyphBox box = { width, height, -1, -1 };
        for (int i = 0; i < *kept; i++) {
            if (findRoot(blobs, i) != root) continue;
            const GlyphBox *b = &blobs[i].box;
            box = (GlyphBox){ minI(box.x0, b->x0), minI(box.y0, b->y0), maxI(box.x1, b->x1), maxI(box.y1, b->y1) };
        }
        int rows = box.y1 - box.y0 + 1;
        if (rows * 5 < usual * 8) continue;
        for (int y = 0; y < rows; y++) {
            ink[y] = 0;
            for (int x = box.x0; x <= box.x1; x++) {
                int s = slot[label[(size_t)(box.y0 + y) * width + x]];
                ink[y] += s >= 0 && findRoot(blobs, s) == root;
            }
        }
        int cut = valleyBetweenLines(ink, rows, usual), above = 0, below = 0, count = *kept;
        if (cut < 0) continue;
        cut += box.y0;
        for (int i = 0; i < count; i++) {
            const GlyphBox *b = &blobs[i].box;
            if (findRoot(blobs, i) != root || (b->y1 - b->y0 + 1) * 2 < usual) continue;
            above += (b->y0 + b->y1) / 2 <= cut;
            below += (b->y0 + b->y1) / 2 > cut;
        }
        if (above < 3 || below < 3) continue;   // a large letter or a sign

        for (int i = 0; i < count; i++) mine[i] = findRoot(blobs, i) == root;
        int heads[2] = { -1, -1 };
        for (int i = 0; i < count; i++) {
            if (!mine[i]) continue;
            Blob *b = &blobs[i];
            int side = (b->box.y0 + b->box.y1) / 2 > cut;
            if (cut - b->box.y0 > usual / 2 && b->box.y1 - cut > usual / 2 && *kept < MAX_COMPONENTS && *labels < MAX_COMPONENTS) {
                GlyphBox whole = b->box;
                int added = (*kept)++, name = ++(*labels);
                slot[name] = added;
                *b = (Blob){ { width, height, -1, -1 }, 0, i };
                blobs[added] = (Blob){ { width, height, -1, -1 }, 0, added };
                for (int y = whole.y0; y <= whole.y1; y++)
                    for (int x = whole.x0; x <= whole.x1; x++) {
                        int *at = &label[(size_t)y * width + x];
                        if (slot[*at] != i) continue;
                        if (y > cut) *at = name;
                        Blob *to = &blobs[y > cut ? added : i];
                        to->area++;
                        to->box = (GlyphBox){ minI(to->box.x0, x), minI(to->box.y0, y), maxI(to->box.x1, x), maxI(to->box.y1, y) };
                    }
                side = 0;
                if (heads[1] < 0) heads[1] = added;
                blobs[added].group = heads[1];
            }
            if (heads[side] < 0) heads[side] = i;
            b->group = heads[side];
        }
        next = 0;   // look again: there may be a third line
    }
    free(ink);
    free(mine);
    return failed ? -1 : 0;
}

PageText* pageFindText(const Page *page, int *count) {
    int width = page->width, height = page->height, n = 0, found = 0;
    size_t total = (size_t)width * height;
    int *label = calloc(total, sizeof(int)), *stack = malloc(total * sizeof(int));
    int *heights = malloc(MAX_COMPONENTS * sizeof(int)), *slot = NULL;
    Blob *blobs = malloc(MAX_COMPONENTS * sizeof(Blob));
    PageText *texts = NULL;
    *count = 0;
    if (!label || !stack || !heights || !blobs) goto cleanup;

    for (size_t i = 0; i < total && n < MAX_COMPONENTS; i++) {
        if (label[i] || page->gray[i] >= page->ink) continue;
        int top = 0;
        Blob b = { { width, height, -1, -1 }, 0, n };
        stack[top++] = (int)i;
        label[i] = n + 1;
        while (top) {
            int at = stack[--top], x = at % width, y = at / width;
            b.area++;
            b.box.x0 = minI(b.box.x0, x); b.box.x1 = maxI(b.box.x1, x);
            b.box.y0 = minI(b.box.y0, y); b.box.y1 = maxI(b.box.y1, y);
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    if (x + dx < 0 || x + dx >= width || y + dy < 0 || y + dy >= height) continue;
                    int to = at + dy * width + dx;
                    if (!label[to] && page->gray[to] < page->ink) { label[to] = n + 1; stack[top++] = to; }
                }
        }
        if (n >= MAX_COMPONENTS / 2 && b.area < SPECK) {   // a noisy page: keep the room for letters
            for (int y = b.box.y0; y <= b.box.y1; y++)
                for (int x = b.box.x0; x <= b.box.x1; x++)
                    if (label[(size_t)y * width + x] == n + 1) label[(size_t)y * width + x] = MAX_COMPONENTS + 1;
            continue;
        }
        blobs[n++] = b;
    }

    // Usual height of a letter, then forget specks and anything far larger
    int letters = 0;
    for (int i = 0; i < n; i++) {
        int h = blobs[i].box.y1 - blobs[i].box.y0 + 1;
        if (h >= 8 && blobs[i].area >= 20) heights[letters++] = h;
    }
    if (letters == 0) { texts = calloc(1, sizeof(PageText)); goto cleanup; }
    qsort(heights, (size_t)letters, sizeof(int), compareInts);
    int usual = heights[letters * 3 / 5];
    slot = malloc((MAX_COMPONENTS + 2) * sizeof(int));
    if (!slot) goto cleanup;
    int kept = 0;
    slot[0] = slot[MAX_COMPONENTS + 1] = -1;
    for (int i = 0; i < n; i++) {
        int h = blobs[i].box.y1 - blobs[i].box.y0 + 1;
        int good = blobs[i].area * 40 >= usual * usual / 2 && h <= 4 * usual;
        slot[i + 1] = good ? kept : -1;
        if (good) { blobs[kept] = blobs[i]; blobs[kept].group = kept; kept++; }
    }
    joinBlobs(blobs, kept, usual);
    if (partLines(blobs, &kept, label, &n, slot, width, height, usual) != 0) goto cleanup;

    texts = calloc((size_t)kept + 1, sizeof(PageText));
    if (!texts) goto cleanup;
    int *textOf = heights;   // no longer needed for heights; kept <= MAX_COMPONENTS
    for (int i = 0; i < kept; i++) textOf[i] = -1;
    for (int i = 0; i < kept; i++) {
        int root = findRoot(blobs, i);
        const GlyphBox *b = &blobs[i].box;
        if (textOf[root] < 0) { textOf[root] = found; texts[found++].box = *b; continue; }
        GlyphBox *t = &texts[textOf[root]].box;
        t->x0 = minI(t->x0, b->x0); t->x1 = maxI(t->x1, b->x1);
        t->y0 = minI(t->y0, b->y0); t->y1 = maxI(t->y1, b->y1);
    }
    // Dots and commas can stand alone, and thin strokes are paler than ink. Each belongs to the text
    // nearest to it. Texts lower than half a letter are such marks, or dirt.
    int reach = maxI(2, usual / 2);
    for (size_t i = 0; i < total; i++) {
        int s = slot[label[i]];
        label[i] = s >= 0 ? textOf[findRoot(blobs, s)] : -1;
        if (label[i] >= 0 && texts[label[i]].box.y1 - texts[label[i]].box.y0 + 1 < usual / 2) label[i] = -1;
    }
    if (spreadLabels(label, width, height, reach) != 0) { pageTextFree(texts, found); texts = NULL; found = 0; goto cleanup; }
    for (int i = 0; i < found; i++) {
        PageText *t = &texts[i];
        t->margin = reach + 1;
        t->width = t->box.x1 - t->box.x0 + 1 + 2 * t->margin;
        t->height = t->box.y1 - t->box.y0 + 1 + 2 * t->margin;
        t->top = (float)t->box.y0;
        t->bottom = (float)t->box.y1;
        if (t->box.y1 - t->box.y0 + 1 < usual / 2) continue;
        t->gray = malloc((size_t)t->width * (size_t)t->height);
        if (!t->gray) { pageTextFree(texts, found); texts = NULL; found = 0; goto cleanup; }
        int left = t->box.x0 - t->margin, top = t->box.y0 - t->margin;
        for (int y = 0; y < t->height; y++)
            for (int x = 0; x < t->width; x++) {
                int px = left + x, py = top + y;
                int mine = px >= 0 && px < width && py >= 0 && py < height && label[(size_t)py * width + px] == i;
                t->gray[(size_t)y * t->width + x] = mine ? page->gray[(size_t)py * width + px] : 255;
            }
    }
    for (int i = 0; i < kept; i++) label[i] = textOf[findRoot(blobs, i)];   // label is done; now text of each blob
    for (int i = 0; i < found; i++)
        if (texts[i].gray && levelText(&texts[i], blobs, label, kept, i, usual) != 0) {
            pageTextFree(texts, found);
            texts = NULL;
            goto cleanup;
        }
    int used = 0;
    for (int i = 0; i < found; i++) if (texts[i].gray) texts[used++] = texts[i];
    found = used;

    // Rows: texts whose middle lies at most half a letter below that of the row's first text
    qsort(texts, (size_t)found, sizeof(PageText), compareCentres);
    for (int i = 0, row = -1, limit = -1; i < found; i++) {
        int centre = (texts[i].box.y0 + texts[i].box.y1) / 2;
        if (row < 0 || centre > limit) { row++; limit = centre + usual / 2; }
        texts[i].row = row;
    }
    qsort(texts, (size_t)found, sizeof(PageText), compareTexts);
    *count = found;

cleanup:
    free(label);
    free(stack);
    free(heights);
    free(slot);
    free(blobs);
    return texts;
}

void pageTextFree(PageText *texts, int count) {
    for (int i = 0; texts && i < count; i++) free(texts[i].gray);
    free(texts);
}
