/**
 * @file
 * @brief Finds the printed rules of a sheet, straightens and flattens it by them, and erases them.
 */
#include "../../headers/image/PageParts.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define PRINTED 50            ///< A printed rule is at least this much darker than the limit for ink; stains are not
#define RULES_SURER 1.3f      ///< printed rules tell the slope of a sheet better than text does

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
            if (gray[(ptrdiff_t)y * width + x] >= ruleInk) { y++; continue; }
            int y0 = y;
            while (y < height && gray[(ptrdiff_t)y * width + x] < ruleInk) y++;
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

uint8_t* transpose(const uint8_t *in, int width, int height) {
    uint8_t *out = malloc((size_t)width * (size_t)height);
    if (!out) return NULL;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) out[(ptrdiff_t)x * height + y] = in[(ptrdiff_t)y * width + x];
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
            if (page->gray[(ptrdiff_t)v * width + u] < page->ink) { x[n] = (float)(u - width / 2) / (float)step; y[n++] = (float)v / (float)step; }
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

int straighten(Page *page, int byText) {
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
    if (fabsf(acrossBend) * (float)width + fabsf(downBend) * (float)height > 1.0f) acrossBend = downBend = 0.0f;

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
            float x = (X + down * Y) / q + (float)width / 2.0f, y = (across * X + Y) / q + (float)height / 2.0f;
            int x0 = (int)floorf(x), y0 = (int)floorf(y);
            uint8_t *to = &out[(ptrdiff_t)oy * outW + ox];
            *to = 255;
            if (q < 0.2f || x0 < 0 || y0 < 0 || x0 + 1 >= width || y0 + 1 >= height) continue;
            const uint8_t *p = page->gray + (ptrdiff_t)y0 * width + x0;
            float fx = x - (float)x0, fy = y - (float)y0;
            *to = (uint8_t)((p[0] * (1 - fx) + p[1] * fx) * (1 - fy) + (p[width] * (1 - fx) + p[width + 1] * fx) * fy + 0.5f);
        }
    free(page->gray);
    *page = (Page){ .gray = out, .width = outW, .height = outH, .ink = page->ink,
                    .view = { .left = left, .top = top, .across = across, .acrossBend = acrossBend, .down = down, .downBend = downBend,
                              .width = width, .height = height } };
    return 0;
}

int flatten(Page *page) {
    enum { STEP = PAGE_RISE_STEP, PIECE = 64 };
    int width = page->width, height = page->height, side = maxI(width, height);
    int cols = width / STEP + 2, rows = height / STEP + 2;
    Strokes s;
    if (findStrokes(page->gray, width, height, page->ink + RULE_PALER, maxI(16, side / 15), maxI(4, side / 200), &s) != 0) return -1;
    float *slope = calloc((size_t)cols * (size_t)rows, sizeof(float)), *weight = malloc((size_t)cols * (size_t)rows * sizeof(float));
    uint8_t *out = malloc((size_t)width * (size_t)height);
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
            out[(ptrdiff_t)y * width + x] = y0 < 0 || y0 + 1 >= height ? 255 :
                (uint8_t)(page->gray[(ptrdiff_t)y0 * width + x] * (1 - f) + page->gray[(ptrdiff_t)(y0 + 1) * width + x] * f + 0.5f);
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
        if (middle - d >= 0 && middle - d < height && gray[(ptrdiff_t)(middle - d) * width + x] < ruleInk) at = middle - d;
        else if (middle + d >= 0 && middle + d < height && gray[(ptrdiff_t)(middle + d) * width + x] < ruleInk) at = middle + d;
    }
    *top = *bottom = at < 0 ? maxI(0, minI(height - 1, middle)) : at;   // too faint to count as ink
    if (at < 0) return 0;
    while (*top > 0 && gray[(ptrdiff_t)(*top - 1) * width + x] < ruleInk) (*top)--;
    while (*bottom + 1 < height && gray[(ptrdiff_t)(*bottom + 1) * width + x] < ruleInk) (*bottom)++;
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
            if (column[(ptrdiff_t)k * width] < column[(ptrdiff_t)darkest * width] || darkest < (int)lroundf(y) - 1) darkest = k;
        int dark = (column[(ptrdiff_t)darkest * width] + ruleInk) / 2, first = darkest, last = darkest;
        while (first > 0 && column[(ptrdiff_t)(first - 1) * width] < dark) first--;
        while (last + 1 < height && column[(ptrdiff_t)(last + 1) * width] < dark) last++;
        if (last - first + 1 > thickness + 1 || column[(ptrdiff_t)darkest * width] > ruleInk - PRINTED) return;
        while (first > 0 && column[(ptrdiff_t)(first - 1) * width] > column[(ptrdiff_t)first * width]) first--;
        while (last + 1 < height && column[(ptrdiff_t)(last + 1) * width] > column[(ptrdiff_t)last * width]) last++;
        for (int k = first; k <= last; k++) gray[(ptrdiff_t)k * width + x] = 255;
        return;
    }
    for (int k = maxI(0, top - 2); k <= minI(height - 1, bottom + 2); k++) gray[(ptrdiff_t)k * width + x] = 255;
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

int eraseRules(uint8_t *gray, int width, int height, int side, int ruleInk) {
    int minLength = maxI(24, side / 12), reach = side / 12, maxThickness = maxI(4, side / 200);
    Strokes s;
    uint8_t *before = malloc((size_t)width * (size_t)height);
    if (!before || findStrokes(gray, width, height, ruleInk, maxI(5, side / 200), maxThickness, &s) != 0) { free(before); return -1; }
    memcpy(before, gray, (size_t)width * (size_t)height);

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
