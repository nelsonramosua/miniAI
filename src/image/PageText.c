/**
 * @file
 * @brief Finds the text of a page.
 */
#include "../../headers/image/PageParts.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

#define MAX_COMPONENTS 20000  ///< Most connected shapes looked at on a page
#define SPECK 6                ///< Smaller shapes, in pixels, are left out once there are very many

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
            int a = y0 >= 0 && y0 < t->height ? t->gray[(ptrdiff_t)y0 * t->width + x] : 255;
            int b = y0 + 1 >= 0 && y0 + 1 < t->height ? t->gray[(ptrdiff_t)(y0 + 1) * t->width + x] : 255;
            out[(ptrdiff_t)y * t->width + x] = (uint8_t)((float)a * (1 - f) + (float)b * f + 0.5f);
        }
    }
    // The letters now stand between two rows of the levelled text
    int first = height, last = -1;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < t->width; x++)
            if (out[(ptrdiff_t)y * t->width + x] < PALE_INK) { if (y < first) first = y; last = y; break; }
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
    size_t total = (size_t)width * (size_t)height;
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
                int s = slot[label[(ptrdiff_t)(box.y0 + y) * width + x]];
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
                        int *at = &label[(ptrdiff_t)y * width + x];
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

/**
 * Finds the connected shapes of ink.
 * @param page  The page.
 * @param[out] label  For every pixel, all 0 before: 0 for paper, else 1 + its shape, or MAX_COMPONENTS + 1 for
 *     specks that were left out.
 * @param stack  Working memory, one per pixel.
 * @param[out] blobs  The shapes, room for MAX_COMPONENTS.
 * @return How many there are.
 */
static int findShapes(const Page *page, int *label, int *stack, Blob *blobs) {
    int width = page->width, height = page->height, n = 0;
    size_t total = (size_t)width * (size_t)height;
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
                    if (label[(ptrdiff_t)y * width + x] == n + 1) label[(ptrdiff_t)y * width + x] = MAX_COMPONENTS + 1;
            continue;
        }
        blobs[n++] = b;
    }
    return n;
}

/**
 * Usual height of a letter.
 * @param blobs,n  Shapes.
 * @param heights  Working memory, one per shape.
 * @return It, in pixels, or 0 if nothing is large enough to be a letter.
 */
static int usualHeight(const Blob *blobs, int n, int *heights) {
    int letters = 0;
    for (int i = 0; i < n; i++) {
        int h = blobs[i].box.y1 - blobs[i].box.y0 + 1;
        if (h >= 8 && blobs[i].area >= 20) heights[letters++] = h;
    }
    if (letters == 0) return 0;
    qsort(heights, (size_t)letters, sizeof(int), compareInts);
    return heights[letters * 3 / 5];
}

/**
 * Forgets specks and anything far larger than letters.
 * @param[in,out] blobs  Shapes; the others move up.
 * @param n  How many there are.
 * @param usual  Usual height of a letter.
 * @param[out] slot  Shape of each label, -1 for none.
 * @return How many are left.
 */
static int keepLetters(Blob *blobs, int n, int usual, int *slot) {
    int kept = 0;
    slot[0] = slot[MAX_COMPONENTS + 1] = -1;
    for (int i = 0; i < n; i++) {
        int h = blobs[i].box.y1 - blobs[i].box.y0 + 1;
        int good = blobs[i].area * 40 >= usual * usual / 2 && h <= 4 * usual;
        slot[i + 1] = good ? kept : -1;
        if (good) { blobs[kept] = blobs[i]; blobs[kept].group = kept; kept++; }
    }
    return kept;
}

/**
 * Gives each group of shapes a text, with its box.
 * @param blobs,kept  Shapes, joined into groups.
 * @param[out] textOf  Text of each group, by the shape at its root.
 * @param[out] texts  The texts, all zero before.
 * @return How many there are.
 */
static int startTexts(Blob *blobs, int kept, int *textOf, PageText *texts) {
    int found = 0;
    for (int i = 0; i < kept; i++) textOf[i] = -1;
    for (int i = 0; i < kept; i++) {
        int root = findRoot(blobs, i);
        const GlyphBox *b = &blobs[i].box;
        if (textOf[root] < 0) { textOf[root] = found; texts[found++].box = *b; continue; }
        GlyphBox *t = &texts[textOf[root]].box;
        t->x0 = minI(t->x0, b->x0); t->x1 = maxI(t->x1, b->x1);
        t->y0 = minI(t->y0, b->y0); t->y1 = maxI(t->y1, b->y1);
    }
    return found;
}

/**
 * Cuts each text out of the page. Those lower than half a letter are marks or dirt and get no image.
 * @param page  The page.
 * @param label  Text of every pixel, -1 for none.
 * @param usual  Usual height of a letter.
 * @param reach  How far a text goes beyond its box.
 * @param[in,out] texts  Texts with their boxes.
 * @param found  How many there are.
 * @return 0 on success, -1 if out of memory.
 */
static int cutOutTexts(const Page *page, const int *label, int usual, int reach, PageText *texts, int found) {
    int width = page->width, height = page->height;
    for (int i = 0; i < found; i++) {
        PageText *t = &texts[i];
        t->margin = reach + 1;
        t->width = t->box.x1 - t->box.x0 + 1 + 2 * t->margin;
        t->height = t->box.y1 - t->box.y0 + 1 + 2 * t->margin;
        t->top = (float)t->box.y0;
        t->bottom = (float)t->box.y1;
        if (t->box.y1 - t->box.y0 + 1 < usual / 2) continue;
        t->gray = malloc((size_t)t->width * (size_t)t->height);
        if (!t->gray) return -1;
        int left = t->box.x0 - t->margin, top = t->box.y0 - t->margin;
        for (int y = 0; y < t->height; y++)
            for (int x = 0; x < t->width; x++) {
                int px = left + x, py = top + y;
                int mine = px >= 0 && px < width && py >= 0 && py < height && label[(ptrdiff_t)py * width + px] == i;
                t->gray[(ptrdiff_t)y * t->width + x] = mine ? page->gray[(ptrdiff_t)py * width + px] : 255;
            }
    }
    return 0;
}

/** Sorts texts into reading order. A row has those whose middle is at most half a letter below that of its first. */
static void orderTexts(PageText *texts, int found, int usual) {
    qsort(texts, (size_t)found, sizeof(PageText), compareCentres);
    for (int i = 0, row = -1, limit = -1; i < found; i++) {
        int centre = (texts[i].box.y0 + texts[i].box.y1) / 2;
        if (row < 0 || centre > limit) { row++; limit = centre + usual / 2; }
        texts[i].row = row;
    }
    qsort(texts, (size_t)found, sizeof(PageText), compareTexts);
}

PageText* pageFindText(const Page *page, int *count) {
    int width = page->width, height = page->height, found = 0;
    size_t total = (size_t)width * (size_t)height;
    int *label = calloc(total, sizeof(int)), *stack = malloc(total * sizeof(int));
    int *heights = malloc(MAX_COMPONENTS * sizeof(int)), *slot = malloc((MAX_COMPONENTS + 2) * sizeof(int));
    Blob *blobs = malloc(MAX_COMPONENTS * sizeof(Blob));
    PageText *texts = NULL;
    *count = 0;
    if (!label || !stack || !heights || !slot || !blobs) goto cleanup;

    int n = findShapes(page, label, stack, blobs), usual = usualHeight(blobs, n, heights);
    if (usual == 0) { texts = calloc(1, sizeof(PageText)); goto cleanup; }
    int kept = keepLetters(blobs, n, usual, slot);
    joinBlobs(blobs, kept, usual);
    if (partLines(blobs, &kept, label, &n, slot, width, height, usual) != 0) goto cleanup;

    texts = calloc((size_t)kept + 1, sizeof(PageText));
    if (!texts) goto cleanup;
    int *textOf = heights;   // no longer needed for heights; kept <= MAX_COMPONENTS
    found = startTexts(blobs, kept, textOf, texts);
    // Dots and commas can stand alone, and thin strokes are paler than ink. Each belongs to the text
    // nearest to it. Texts lower than half a letter are such marks, or dirt.
    int reach = maxI(2, usual / 2);
    for (size_t i = 0; i < total; i++) {
        int s = slot[label[i]];
        label[i] = s >= 0 ? textOf[findRoot(blobs, s)] : -1;
        if (label[i] >= 0 && texts[label[i]].box.y1 - texts[label[i]].box.y0 + 1 < usual / 2) label[i] = -1;
    }
    int failed = spreadLabels(label, width, height, reach) != 0 || cutOutTexts(page, label, usual, reach, texts, found) != 0;
    for (int i = 0; i < kept && !failed; i++) label[i] = textOf[findRoot(blobs, i)];   // label is done; now text of each blob
    for (int i = 0; i < found && !failed; i++)
        failed = texts[i].gray && levelText(&texts[i], blobs, label, kept, i, usual) != 0;
    if (failed) { pageTextFree(texts, found); texts = NULL; goto cleanup; }

    int used = 0;
    for (int i = 0; i < found; i++) if (texts[i].gray) texts[used++] = texts[i];
    orderTexts(texts, used, usual);
    *count = used;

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
