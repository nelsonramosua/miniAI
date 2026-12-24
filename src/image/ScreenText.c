/**
 * @file
 * @brief Finds the text of a screenshot: flattens its backgrounds, then joins letters to pieces and pieces to
 * lines.
 */
#include "../../headers/image/ScreenText.h"
#include "../../headers/image/LineImage.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define FLAT_STEP 3          ///< Neighbours that differ by at most this belong to the same background
#define PANEL_AREA 4096      ///< Wide or high plain areas this large, in pixels, are background
#define INK_CONTRAST 40      ///< Difference from the background that makes a letter
#define MARK_LEVEL 160       ///< On photographs, letters are lighter than this, or as dark
#define BAND 32              ///< Rows in each of the Bands
#define MAX_LETTER 160       ///< Height of the tallest letter; taller things are pictures

/** The smaller of two numbers. */
static int minI(int a, int b) { return a < b ? a : b; }
/** The larger of two numbers. */
static int maxI(int a, int b) { return a > b ? a : b; }

/** A connected area of an image. */
typedef struct {
    GlyphBox box;  ///< Its bounds
    int area;      ///< Pixels
    int left, /**< Pixels on the left side of the box */ right, /**< On its right side */ top, /**< On its top side */ bottom;  ///< On its bottom side
} Region;

/**
 * Labels connected pixels: of similar level if step >= 0, else those darker than white by INK_CONTRAST.
 * @param gray  Image [height x width].
 * @param width,height  Its size.
 * @param step  Most difference between neighbours, or negative as above.
 * @param[out] label  Region of each pixel, -1 where there is none.
 * @param[out] count  Number of regions.
 * @return The regions (malloc'd), or NULL if out of memory.
 */
static Region* findRegions(const uint8_t *gray, int width, int height, int step, int *label, int *count) {
    int total = width * height, n = 0, room = 256;
    int *stack = malloc((size_t)total * sizeof(int));
    Region *regions = malloc((size_t)room * sizeof(Region));
    int ok = stack && regions;
    for (int i = 0; i < total; i++) label[i] = -1;
    for (int start = 0; ok && start < total; start++) {
        if (label[start] >= 0 || (step < 0 && gray[start] > 255 - INK_CONTRAST)) continue;
        if (n == room) {
            Region *grown = realloc(regions, (size_t)room * 2 * sizeof(Region));
            if (!grown) { ok = 0; break; }
            regions = grown;
            room *= 2;
        }
        Region r = { .box = { width, height, -1, -1 } };
        int waiting = 0;
        stack[waiting++] = start;
        label[start] = n;
        while (waiting > 0) {
            int at = stack[--waiting], x = at % width, y = at / width;
            r.area++;
            r.box.x0 = minI(r.box.x0, x); r.box.x1 = maxI(r.box.x1, x);
            r.box.y0 = minI(r.box.y0, y); r.box.y1 = maxI(r.box.y1, y);
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    int u = x + dx, v = y + dy, to = v * width + u;
                    if (u < 0 || v < 0 || u >= width || v >= height || label[to] >= 0) continue;
                    // Backgrounds do not leak through corners
                    if (step >= 0 ? (dx && dy) || abs(gray[to] - gray[at]) > step : gray[to] > 255 - INK_CONTRAST) continue;
                    label[to] = n;
                    stack[waiting++] = to;
                }
        }
        regions[n++] = r;
    }
    free(stack);
    if (!ok) { free(regions); return NULL; }
    for (int i = 0; i < total; i++) {
        if (label[i] < 0) continue;
        Region *r = &regions[label[i]];
        int x = i % width, y = i / width;
        r->left += x == r->box.x0;
        r->right += x == r->box.x1;
        r->top += y == r->box.y0;
        r->bottom += y == r->box.y1;
    }
    *count = n;
    return regions;
}

/**
 * Whether a region reaches along the sides of its box, as buttons and frames do and letters do not. The short
 * sides of a wide one may be round.
 */
static int isRectangle(const Region *r) {
    int w = r->box.x1 - r->box.x0 + 1, h = r->box.y1 - r->box.y0 + 1;
    if (w < 10 || h < 10) return 0;
    int across = minI(r->top, r->bottom), down = minI(r->left, r->right);
    return (across * 4 >= w * 3 && down * 4 >= h * 3) || (w >= 2 * h && across * 2 >= w);
}

int flattenBackgrounds(uint8_t *gray, int width, int height) {
    int total = width * height, n = 0, largest = 0, first = 0, last = 0, result = -1;
    long plain = 0;
    int *label = malloc((size_t)total * sizeof(int)), *queue = malloc((size_t)total * sizeof(int));
    uint8_t *paper = malloc((size_t)total);
    Region *regions = label && queue && paper ? findRegions(gray, width, height, FLAT_STEP, label, &n) : NULL;
    if (!regions) goto cleanup;

    for (int i = 0; i < n; i++) if (regions[i].area > regions[largest].area) largest = i;
    for (int i = 0; i < n; i++) {
        Region *r = &regions[i];
        int box = (r->box.x1 - r->box.x0 + 1) * (r->box.y1 - r->box.y0 + 1);
        // A button has something written on it; a solid bar may be a letter
        int isWide = r->box.x1 - r->box.x0 > 2 * MAX_LETTER || r->box.y1 - r->box.y0 > MAX_LETTER;
        int background = i == largest || (isWide && r->area >= PANEL_AREA) ||
                         (isRectangle(r) && r->area * 2 > box && r->area * 100 < box * 97);
        if (background) plain += r->area;
        else r->area = 0;
    }
    if (plain * 5 < (long)total * 2) goto cleanup;

    // Everything else takes the level of the nearest background
    for (int i = 0; i < total; i++) {
        if (regions[label[i]].area == 0) { label[i] = -1; continue; }
        paper[i] = gray[i];
        queue[last++] = i;
    }
    while (first < last) {
        int at = queue[first++], x = at % width;
        const int next[4] = { x > 0 ? at - 1 : -1, x + 1 < width ? at + 1 : -1, at - width, at + width };
        for (int k = 0; k < 4; k++) {
            if (next[k] < 0 || next[k] >= total || label[next[k]] >= 0) continue;
            label[next[k]] = label[at];
            paper[next[k]] = paper[at];
            queue[last++] = next[k];
        }
    }
    for (int i = 0; i < total; i++) gray[i] = (uint8_t)(255 - abs(gray[i] - paper[i]));
    result = 0;

cleanup:
    free(regions);
    free(label);
    free(queue);
    free(paper);
    return result;
}

int isolateMarks(const uint8_t *gray, int width, int height, int light, uint8_t *marks) {
    int total = width * height, n = 0;
    for (int i = 0; i < total; i++) {
        int level = light ? gray[i] : 255 - gray[i];
        marks[i] = (uint8_t)(level <= MARK_LEVEL ? 255 : 255 - (level - MARK_LEVEL) * 255 / (255 - MARK_LEVEL));
    }
    int *label = malloc((size_t)total * sizeof(int));
    Region *regions = label ? findRegions(marks, width, height, -1, label, &n) : NULL;
    for (int i = 0; regions && i < total; i++) {   // the sky is no letter
        if (label[i] < 0) continue;
        GlyphBox b = regions[label[i]].box;
        if (b.y1 - b.y0 >= MAX_LETTER || b.x1 - b.x0 >= 2 * MAX_LETTER) marks[i] = 255;
    }
    int result = regions ? 0 : -1;
    free(regions);
    free(label);
    return result;
}

// ---- Letters to pieces ----

/** Connected shapes that belong together: first letters, in the end pieces of text. */
typedef struct {
    GlyphBox box;   ///< Around all of them
    int shapes;     ///< How many there are
    int area;       ///< In pixels, of a lone shape
    int isBlock;    ///< A photograph or a drawing: takes no part in lines of text
} Group;

/** Order of two groups from left to right, for qsort(). */
static int byLeft(const void *a, const void *b) {
    const GlyphBox *p = &((const Group*)a)->box, *q = &((const Group*)b)->box;
    return p->x0 != q->x0 ? p->x0 - q->x0 : p->y0 - q->y0;
}

/** Order of two pieces by line, then from left to right, for qsort(). */
static int byLine(const void *a, const void *b) {
    const TextPiece *p = a, *q = b;
    return p->line != q->line ? p->line - q->line : p->box.x0 - q->box.x0;
}

/** The group that stands for all those united with group `i`. Shortens the way there. */
static int rootOf(int *parent, int i) {
    while (parent[i] != i) i = parent[i] = parent[parent[i]];
    return i;
}

/** Height of a box in pixels. */
static int heightOf(GlyphBox b) { return b.y1 - b.y0 + 1; }

/** Whether two boxes of similar height stand on the same line. */
static int sideBySide(GlyphBox a, GlyphBox b) {
    int low = minI(heightOf(a), heightOf(b)), high = maxI(heightOf(a), heightOf(b));
    int level = minI(abs(a.y0 - b.y0), abs(a.y1 - b.y1));   // letters share the top or the foot, more or less
    return low * 2 >= high && level * 3 <= high && (minI(a.y1, b.y1) - maxI(a.y0, b.y0) + 1) * 2 >= low;
}

/** Whether a dot, comma, accent or dash belongs to a taller letter, going by heights alone. */
static int isMarkOf(GlyphBox mark, GlyphBox letter) {
    int high = heightOf(letter), middle = mark.y0 + mark.y1, slack = high * 6 / 10;
    int wide = mark.x1 - mark.x0 + 1, isDash = heightOf(mark) * 4 <= high;
    if (heightOf(mark) * 2 >= high || wide * 2 > high * (isDash ? 3 : 1)) return 0;   // short words are not marks
    return middle >= 2 * letter.y0 - slack && middle <= 2 * letter.y1 + slack;
}

/** Enlarges box `b` to hold `by` too. */
static void growBox(GlyphBox *b, GlyphBox by) {
    b->x0 = minI(b->x0, by.x0); b->x1 = maxI(b->x1, by.x1);
    b->y0 = minI(b->y0, by.y0); b->y1 = maxI(b->y1, by.y1);
}

/** Whether most of the smaller box lies within the other. */
static int isInside(GlyphBox a, GlyphBox b) {
    int across = minI(a.x1, b.x1) - maxI(a.x0, b.x0) + 1, down = minI(a.y1, b.y1) - maxI(a.y0, b.y0) + 1;
    return across > 0 && down > 0 && across * 10 >= 7 * minI(a.x1 - a.x0 + 1, b.x1 - b.x0 + 1) &&
           down * 10 >= 7 * minI(heightOf(a), heightOf(b));
}

/**
 * @var JOIN_LETTERS
 * Letters to words
 * @var JOIN_MARKS
 * Dots, accents and commas to their letters
 * @var JOIN_WORDS
 * Words to pieces of text
 * @var JOIN_INSIDE
 * What lies within a piece to it
 */
/** Steps from letters to pieces of text, for joinGroups(). */
typedef enum { JOIN_LETTERS, JOIN_MARKS, JOIN_WORDS, JOIN_INSIDE } Join;

/** Joins the groups of `i` and `k`; the lower number stands for both. */
static void unite(int *parent, int i, int k) {
    int p = rootOf(parent, i), q = rootOf(parent, k);
    parent[maxI(p, q)] = minI(p, q);
}

/** Whether a shape stands alone and is far larger than the letters of the page. */
static int isPicture(const Group *g, int usual) {
    return g->isBlock || (g->shapes == 1 && heightOf(g->box) > 3 * usual);
}

/**
 * Whether a shape is too wide or too full to be a letter of a large title. Photographs in a row would
 * otherwise pass for one, and take the text around them.
 */
static int isBlock(const Group *g, int usual) {
    int high = heightOf(g->box), wide = g->box.x1 - g->box.x0 + 1;
    return high > 3 * usual && (wide * 2 > high * 3 || (wide * 2 > high && g->area * 10 > wide * high * 9));
}

/** Which groups touch each band of rows, so that only near ones are compared. */
typedef struct {
    int *first,   /**< Where the list of each band starts in `item`; one more entry at the end */ *item;  ///< Groups, by band, then in their order
    int count;    ///< Bands
} Bands;

/** The band of a row. */
static int bandOf(const Bands *bands, int y) { return maxI(0, minI(bands->count - 1, y / BAND)); }

/** Frees the lists. */
static void bandsFree(Bands *bands) { free(bands->first); free(bands->item); }

/**
 * Lists the groups of each band.
 * @param[out] bands  Free with bandsFree(), also after a failure.
 * @param groups,n  Groups.
 * @param reach  A group also counts for the rows this many tenths of its height above and below it.
 * @return 0, or -1 if out of memory.
 */
static int bandsFill(Bands *bands, const Group *groups, int n, int reach) {
    int last = 0;
    for (int i = 0; i < n; i++) last = maxI(last, groups[i].box.y1);
    *bands = (Bands){ .count = last / BAND + 1 };
    bands->first = calloc((size_t)bands->count + 2, sizeof(int));
    if (!bands->first) return -1;
    // Count, then fill
    for (int i = 0; i < n; i++) {
        int more = heightOf(groups[i].box) * reach / 10 + (reach > 0), end = bandOf(bands, groups[i].box.y1 + more);
        for (int k = bandOf(bands, groups[i].box.y0 - more); k <= end; k++) bands->first[k + 2]++;
    }
    for (int k = 1; k <= bands->count + 1; k++) bands->first[k] += bands->first[k - 1];
    bands->item = malloc(((size_t)bands->first[bands->count + 1] + 1) * sizeof(int));
    if (!bands->item) return -1;
    for (int i = 0; i < n; i++) {
        int more = heightOf(groups[i].box) * reach / 10 + (reach > 0), end = bandOf(bands, groups[i].box.y1 + more);
        for (int k = bandOf(bands, groups[i].box.y0 - more); k <= end; k++) bands->item[bands->first[k + 1]++] = i;
    }
    return 0;
}

/**
 * The letter a mark belongs to: the nearest, so that pieces of an underline do not tie two lines together.
 * @param groups  Groups, sorted by their left side.
 * @param bands  Their bands, four tenths of a letter wider.
 * @param mark  The mark, one of them.
 * @param usual  Usual height of a letter.
 * @return Its number, or -1 if there is none.
 */
static int letterOf(const Group *groups, const Bands *bands, int mark, int usual) {
    GlyphBox m = groups[mark].box;
    int best = -1, nearest = 0, band = bandOf(bands, (m.y0 + m.y1) / 2);
    for (int at = bands->first[band]; at < bands->first[band + 1]; at++) {
        int i = bands->item[at];
        GlyphBox b = groups[i].box;
        if (b.x0 - m.x1 > MAX_LETTER) break;
        int aside = maxI(0, maxI(b.x0 - m.x1, m.x0 - b.x1)), above = maxI(0, maxI(b.y0 - m.y1, m.y0 - b.y1));
        if (i == mark || isPicture(&groups[i], usual) || aside * 2 > maxI(heightOf(b), usual) * 3 || !isMarkOf(m, b)) continue;
        int distance = aside + 2 * above;
        if (best < 0 || distance < nearest) { best = i; nearest = distance; }
    }
    return best;
}

/** Whether two groups belong together. `a` starts no further right than `b`. Not for JOIN_MARKS. */
static int belong(const Group *a, const Group *b, int usual, Join how) {
    if (a->isBlock || b->isBlock) return 0;
    if (how == JOIN_INSIDE) return isInside(a->box, b->box) && !isPicture(a, usual) && !isPicture(b, usual);
    int gap = b->box.x0 - a->box.x1, high = maxI(heightOf(a->box), heightOf(b->box));
    // Words may be further apart, above all in code, where a space is as wide as a letter. What stands
    // above or below is not beside.
    int most = how == JOIN_WORDS ? 2 * maxI(high, usual) : high;
    return gap * 4 >= -high && gap <= most && sideBySide(a->box, b->box);
}

/**
 * Joins groups that belong together.
 * @param[in,out] groups  Groups, sorted by their left side before and after.
 * @param n  How many there are.
 * @param parent  Room for n numbers.
 * @param usual  Usual height of a letter.
 * @param how  Which ones to join.
 * @return How many are left, or -1 if out of memory.
 */
static int joinGroups(Group *groups, int n, int *parent, int usual, Join how) {
    Bands bands;
    if (bandsFill(&bands, groups, n, how == JOIN_MARKS ? 4 : 0) != 0) { bandsFree(&bands); return -1; }
    for (int i = 0; i < n; i++) parent[i] = i;
    for (int i = 0; how == JOIN_MARKS && i < n; i++) {
        int letter = letterOf(groups, &bands, i, usual);
        if (letter >= 0) unite(parent, i, letter);
    }
    for (int band = 0; how != JOIN_MARKS && band < bands.count; band++)
        for (int p = bands.first[band]; p < bands.first[band + 1]; p++) {
            const Group *a = &groups[bands.item[p]];
            for (int q = p + 1; q < bands.first[band + 1] && groups[bands.item[q]].box.x0 - a->box.x1 <= 2 * MAX_LETTER; q++)
                if (belong(a, &groups[bands.item[q]], usual, how)) unite(parent, bands.item[p], bands.item[q]);
        }
    bandsFree(&bands);
    for (int i = 0; i < n; i++) {
        int root = rootOf(parent, i);
        if (root == i) continue;
        growBox(&groups[root].box, groups[i].box);
        groups[root].shapes += groups[i].shapes;
    }
    int kept = 0;
    for (int i = 0; i < n; i++) if (parent[i] == i) groups[kept++] = groups[i];
    qsort(groups, (size_t)kept, sizeof(Group), byLeft);
    return kept;
}

int orderPieces(TextPiece *pieces, int n, int width, int height) {
    int count = 0;
    uint8_t *page = malloc((size_t)width * (size_t)height);
    if (!page) return -1;
    memset(page, 255, (size_t)width * (size_t)height);
    for (int i = 0; i < n; i++)
        for (int y = pieces[i].box.y0; y <= pieces[i].box.y1; y++)
            memset(page + (ptrdiff_t)y * width + pieces[i].box.x0, 0, (size_t)(pieces[i].box.x1 - pieces[i].box.x0 + 1));
    int usual = 0;   // the middle height of the pieces
    for (int i = 0, lower = 0, same = 0; i < n && !usual; i++, lower = same = 0) {
        for (int k = 0; k < n; k++) {
            lower += heightOf(pieces[k].box) < heightOf(pieces[i].box);
            same += heightOf(pieces[k].box) == heightOf(pieces[i].box);
        }
        if (lower <= n / 2 && lower + same > n / 2) usual = heightOf(pieces[i].box);
    }
    GlyphBox *areas = layOutInk(page, width, height, usual, &count);
    free(page);
    if (!areas) return -1;
    // Pieces in one area are on the same line if they overlap; an area may hold several lines
    for (int i = 0; i < n; i++) {
        GlyphBox b = pieces[i].box;
        int x = (b.x0 + b.x1) / 2, y = (b.y0 + b.y1) / 2, area = 0;
        while (area < count && !(x >= areas[area].x0 && x <= areas[area].x1 && y >= areas[area].y0 && y <= areas[area].y1)) area++;
        int row = y;
        int k = 0;
        while (k < n) {   // the leftmost piece at this height names the line
            GlyphBox o = pieces[k++].box;
            int inside = (o.x0 + o.x1) / 2 >= (area < count ? areas[area].x0 : 0) && (o.x0 + o.x1) / 2 <= (area < count ? areas[area].x1 : width);
            if (inside && o.x0 < b.x0 && (minI(o.y1, b.y1) - maxI(o.y0, b.y0) + 1) * 3 >= 2 * minI(o.y1 - o.y0 + 1, b.y1 - b.y0 + 1)) {
                b = o;
                row = (o.y0 + o.y1) / 2;
                k = 0;   // look again from there
            }
        }
        pieces[i].line = area * height + row;
    }
    free(areas);
    qsort(pieces, (size_t)n, sizeof(TextPiece), byLine);
    return 0;
}

/** The middle height of the shapes that can be letters; specks do not count. */
static int usualHeight(const Group *groups, int n) {
    int count[MAX_LETTER + 1] = {0}, total = 0, seen = 0, height = 5;
    for (int i = 0; i < n; i++) {
        int h = heightOf(groups[i].box);
        if (h >= 5) { count[minI(h, MAX_LETTER)]++; total++; }
    }
    while (height < MAX_LETTER && (seen += count[height]) * 2 < total) height++;
    return height;
}

TextPiece* findTextPieces(const uint8_t *flat, int width, int height, int *count) {
    int n = 0, letters = 0, pieces = 0;
    int *label = malloc((size_t)width * (size_t)height * sizeof(int));
    Region *regions = label ? findRegions(flat, width, height, -1, label, &n) : NULL;
    Group *groups = malloc(((size_t)n + 1) * sizeof(Group));
    int *parent = malloc(((size_t)n + 1) * sizeof(int));
    TextPiece *found = malloc(((size_t)n + 1) * sizeof(TextPiece));
    *count = 0;
    free(label);
    if (!regions || !groups || !parent || !found) goto failed;

    for (int i = 0; i < n; i++) {
        GlyphBox b = regions[i].box;
        int w = b.x1 - b.x0 + 1, h = b.y1 - b.y0 + 1;
        int isRule = w > 16 * h || h > 16 * w, isFrame = isRectangle(&regions[i]) && regions[i].area * 10 < w * h * 4;
        if (h <= MAX_LETTER && !isRule && !isFrame && regions[i].area > 1) groups[letters++] = (Group){ .box = b, .shapes = 1, .area = regions[i].area };
    }
    qsort(groups, (size_t)letters, sizeof(Group), byLeft);
    int usual = usualHeight(groups, letters);
    for (int i = 0; i < letters; i++) groups[i].isBlock = isBlock(&groups[i], usual);
    for (int how = JOIN_LETTERS; how <= JOIN_INSIDE; how++) {
        letters = joinGroups(groups, letters, parent, usual, (Join)how);
        if (letters < 0) goto failed;
    }
    for (int i = 0; i < letters; i++)
        if (heightOf(groups[i].box) >= 5) found[pieces++] = (TextPiece){ .box = groups[i].box };   // not lone specks
    free(regions);
    free(groups);
    free(parent);
    *count = pieces;
    return found;

failed:
    free(regions);
    free(groups);
    free(parent);
    free(found);
    return NULL;
}
