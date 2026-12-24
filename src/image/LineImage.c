/**
 * @file
 * @brief Prepares a line of text for the line reader, and lays out an image: columns, then lines.
 */
#include "../../headers/image/LineImage.h"
#include "../../headers/image/ImagePreprocess.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define LEVEL_ADVANTAGE 1.1f         ///< How much sharper the rows of a line must be to level it

/**
 * Scales one axis with a triangle filter: interpolates when enlarging, averages when shrinking. Handles
 * `lines` rows (or columns): element i of line l is at l * lineStep + i * step, with inLine and inStep or
 * outLine and outStep for the two.
 * @param in  Source.
 * @param inSize  Elements per line of the source.
 * @param inStep  From one element of the source to the next.
 * @param inLine  From one line of the source to the next.
 * @param from  Where the output starts, in source pixels.
 * @param scale  Source pixels per output pixel.
 * @param[in,out] out  Result, added to what is there.
 * @param outSize  Elements per line of the result.
 * @param outStep  From one element of the result to the next.
 * @param outLine  From one line of the result to the next.
 * @param lines  Number of lines.
 */
static void resample(const float *in, int inSize, int inStep, int inLine, float from, float scale,
                     float *out, int outSize, int outStep, int outLine, int lines) {
    float reach = scale > 1.0f ? scale : 1.0f;   // in source pixels
    for (int o = 0; o < outSize; o++) {
        float centre = from + ((float)o + 0.5f) * scale;
        int first = (int)floorf(centre - reach), last = (int)ceilf(centre + reach);
        if (first < 0) first = 0;
        if (last > inSize - 1) last = inSize - 1;
        // Outside the image there is no ink, so weights are not renormalised
        for (int i = first; i <= last; i++) {
            float w = 1.0f - fabsf((float)i + 0.5f - centre) / reach;
            if (w <= 0.0f) continue;
            w /= reach;
            for (int l = 0; l < lines; l++) out[l * outLine + o * outStep] += w * in[l * inLine + i * inStep];
        }
    }
}

uint8_t* lineNormalize(uint8_t *gray, int imageWidth, int imageHeight, int *width) {
    int total = imageWidth * imageHeight;
    if (!isDarkOnLight(gray, imageWidth, imageHeight)) invertGray(gray, total);
    int threshold = calculateOtsuThreshold(gray, total);
    stretchPaper(gray, total, (uint8_t)threshold);
    threshold = calculateOtsuThreshold(gray, total);

    GlyphBox box = { imageWidth, imageHeight, -1, -1 };
    long histogram[256] = {0}, count = 0, seen = 0;
    for (int y = 0; y < imageHeight; y++)
        for (int x = 0; x < imageWidth; x++) {
            int v = gray[y * imageWidth + x];
            if (v > threshold || v > 250) continue;
            if (x < box.x0) box.x0 = x;
            if (x > box.x1) box.x1 = x;
            if (y < box.y0) box.y0 = y;
            if (y > box.y1) box.y1 = y;
            histogram[v]++;
            count++;
        }
    if (count == 0) return NULL;
    int darkest = 0;   // of all but a tenth of the ink
    while ((seen += histogram[darkest]) * 10 < count) darkest++;
    float full = (float)(255 - darkest);

    int w = box.x1 - box.x0 + 1, h = box.y1 - box.y0 + 1;
    float scaleY = (float)h / (LINE_HEIGHT - 2), scaleX = scaleY;   // one empty row above and below
    int outW = (int)lroundf((float)w / scaleX) + 4;
    if (outW > LINE_MAX_WIDTH) { outW = LINE_MAX_WIDTH; scaleX = (float)w / (float)(outW - 4); }

    float *ink = malloc((size_t)w * (size_t)h * sizeof(float));
    float *wide = calloc((size_t)w * LINE_HEIGHT, sizeof(float));
    float *line = calloc((size_t)outW * LINE_HEIGHT, sizeof(float));
    uint8_t *out = malloc((size_t)outW * LINE_HEIGHT);
    if (ink && wide && line && out) {
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                float v = (float)(255 - gray[(box.y0 + y) * imageWidth + box.x0 + x]) / full;
                ink[y * w + x] = v > 1.0f ? 1.0f : v;
            }
        resample(ink, h, w, 1, -scaleY, scaleY, wide, LINE_HEIGHT, w, 1, w);
        resample(wide, w, 1, w, -2.0f * scaleX, scaleX, line, outW, 1, outW, LINE_HEIGHT);
        for (int i = 0; i < outW * LINE_HEIGHT; i++) out[i] = (uint8_t)(fminf(line[i], 1.0f) * 255.0f + 0.5f);
        *width = outW;
    } else {
        free(out);
        out = NULL;
    }
    free(ink);
    free(wide);
    free(line);
    return out;
}

int levelLine(uint8_t *gray, int cols, int rows) {
    int most = rows * 2 / 3, step = rows / 32 + 1, skip = cols / 500 + 1, best = 0;
    if (cols < 4 * rows) return 0;   // too short to tell
    double *ink = malloc((size_t)(rows + 2 * most + 1) * sizeof(double)), sharpest = 0.0;
    uint8_t *column = malloc((size_t)rows);
    if (!ink || !column) { free(ink); free(column); return -1; }
    for (int pass = 0; pass < 2; pass++)   // first as it is, then every other slope
        for (int drop = pass ? -most : 0; drop <= (pass ? most : 0); drop += step) {
            double sharp = 0.0;
            for (int y = 0; y < rows + 2 * most + 1; y++) ink[y] = 0.0;
            for (int x = 0; x < cols; x += skip) {
                int down = most + (int)lroundf((float)drop * ((float)x / (float)cols - 0.5f));
                for (int y = 0; y < rows; y++) ink[y + down] += 255 - gray[(ptrdiff_t)y * cols + x];
            }
            for (int y = 0; y < rows + 2 * most + 1; y++) sharp += ink[y] * ink[y];
            if (!pass) sharpest = sharp * LEVEL_ADVANTAGE;
            else if (sharp > sharpest) { sharpest = sharp; best = drop; }
        }
    for (int x = 0; best && x < cols; x++) {
        int down = (int)lroundf((float)best * ((float)x / (float)cols - 0.5f));
        for (int y = 0; y < rows; y++) column[y] = gray[(ptrdiff_t)y * cols + x];
        for (int y = 0; y < rows; y++) gray[(ptrdiff_t)y * cols + x] = y - down >= 0 && y - down < rows ? column[y - down] : 255;
    }
    free(ink);
    free(column);
    return 0;
}

// ---- Layout: columns, then lines ----

/** A page while its lines are being found. */
typedef struct {
    const uint8_t *ink;     ///< 1 where there is ink
    int width;              ///< Of the page
    int usual;              ///< Usual height of a line if it is known, or 0
    GlyphBox *lines;        ///< Lines found so far, malloc'd
    int count, /**< Lines found */ room, /**< Lines allocated */ failed;  ///< 1 if memory ran out
} Layout;

/**
 * Rows of ink inside an area, with low ones (dots, accents, underlines) joined to the nearest. Boxes reach
 * from the first to the last ink of their rows.
 * @param l  Page.
 * @param area  Where to look.
 * @param[out] count  Number of rows.
 * @param[out] usual  Usual height of a line, 0 if there is none.
 * @return A malloc'd array, or NULL if out of memory.
 */
static GlyphBox* findBands(const Layout *l, GlyphBox area, int *count, int *usual) {
    GlyphBox *bands = malloc(((size_t)(area.y1 - area.y0 + 1) / 2 + 1) * sizeof(GlyphBox));
    int n = 0;
    *count = *usual = 0;
    if (!bands) return NULL;
    for (int y = area.y0, inside = 0; y <= area.y1; y++) {
        const uint8_t *row = l->ink + (size_t)y * (size_t)l->width;
        int x0 = area.x0, x1 = area.x1;
        while (x0 <= x1 && !row[x0]) x0++;
        while (x1 > x0 && !row[x1]) x1--;
        int inked = x0 <= x1;
        if (inked && !inside) bands[n++] = (GlyphBox){ x0, y, x1, y };
        if (inked) {
            GlyphBox *b = &bands[n - 1];
            b->y1 = y;
            if (x0 < b->x0) b->x0 = x0;
            if (x1 > b->x1) b->x1 = x1;
        }
        inside = inked;
    }
    // Three quarters are lower, so neither dots nor a picture set the usual height
    for (int i = 0; i < n; i++) {
        int size = bands[i].y1 - bands[i].y0 + 1, lower = 0, same = 0;
        for (int k = 0; k < n; k++) {
            int other = bands[k].y1 - bands[k].y0 + 1;
            lower += other < size;
            same += other == size;
        }
        if (lower <= n * 3 / 4 && lower + same > n * 3 / 4) *usual = size;
    }
    for (int i = 0; i < n && n > 1; ) {
        int size = bands[i].y1 - bands[i].y0 + 1;
        int above = i > 0 ? bands[i].y0 - bands[i - 1].y1 : area.y1 + 1;
        int below = i + 1 < n ? bands[i + 1].y0 - bands[i].y1 : area.y1 + 1;
        // The dots of bold letters are taller, but close
        int isLow = size * 5 < *usual * 2 || (size * 2 <= *usual && (above < below ? above : below) * 3 <= *usual);
        if (!isLow) { i++; continue; }
        GlyphBox *into = above < below ? &bands[i - 1] : &bands[i + 1];
        if (bands[i].x0 < into->x0) into->x0 = bands[i].x0;
        if (bands[i].x1 > into->x1) into->x1 = bands[i].x1;
        if (bands[i].y0 < into->y0) into->y0 = bands[i].y0;
        if (bands[i].y1 > into->y1) into->y1 = bands[i].y1;
        memmove(&bands[i], &bands[i + 1], (size_t)(n - i - 1) * sizeof(GlyphBox));
        n--;
    }
    *count = n;
    return bands;
}

/** Whether most lines are long: running text rather than the cells of a table. */
static int isRunningText(const GlyphBox *bands, int count, int usual) {
    int wide = 0;
    for (int i = 0; i < count; i++) wide += bands[i].x1 - bands[i].x0 > 12 * usual;
    return count >= 4 && wide * 3 > count * 2;
}

/**
 * Whether two areas side by side are read one after the other. The cells of a table and the parts of a line
 * stand at the same height, and are read across.
 * @param l  Page.
 * @param left,right  The areas.
 * @param interlock  1 if their rows leave no empty row between them. On a sheet held at an angle those of a table
 *     do too, so one side must be running text.
 */
static int areColumns(const Layout *l, GlyphBox left, GlyphBox right, int interlock) {
    int n = 0, m = 0, usualLeft = 0, usualRight = 0, apart = 0;
    GlyphBox *a = findBands(l, left, &n, &usualLeft), *b = findBands(l, right, &m, &usualRight);
    if (l->usual && usualLeft > 2 * l->usual) usualLeft = l->usual;
    if (l->usual && usualRight > 2 * l->usual) usualRight = l->usual;
    int textLeft = a && isRunningText(a, n, usualLeft), textRight = b && isRunningText(b, m, usualRight), columns = textLeft && textRight;
    if (a && b && !columns && n > 0 && m > 0 && (!interlock || textLeft || textRight)) {
        const GlyphBox *few = n <= m ? a : b, *many = n <= m ? b : a;
        int fewer = n <= m ? n : m, more = n <= m ? m : n;
        for (int i = 0; i < fewer; i++) {
            int touching = 0, level = 0;
            for (int k = 0; k < more; k++) {
                int top = few[i].y0 > many[k].y0 ? few[i].y0 : many[k].y0;
                int bottom = few[i].y1 < many[k].y1 ? few[i].y1 : many[k].y1;
                int high = few[i].y1 - few[i].y0, other = many[k].y1 - many[k].y0;
                if (bottom < top) continue;
                touching++;
                level += (bottom - top + 1) * 4 >= ((high < other ? high : other) + 1) * 3;
            }
            apart += touching != 1 || !level;
        }
        columns = apart * 5 > fewer;
    }
    free(a);
    free(b);
    return columns;
}

/**
 * Finds a gap from top to bottom between two columns.
 * @param l  Page.
 * @param area  Where to look.
 * @param usual  Usual height of a line.
 * @param interlock  See areColumns().
 * @return Its middle, or -1 if there is none or memory runs out.
 */
static int findColumnGap(const Layout *l, GlyphBox area, int usual, int interlock) {
    enum { TRIES = 6 };
    int at[TRIES], size[TRIES] = {0}, w = area.x1 - area.x0 + 1, found = -1;
    uint8_t *inked = calloc((size_t)w, 1);
    if (!inked) return -1;
    for (int y = area.y0; y <= area.y1; y++) {
        const uint8_t *row = l->ink + (size_t)y * (size_t)l->width + area.x0;
        for (int x = 0; x < w; x++) inked[x] |= row[x];
    }
    // The widest gaps, widest first
    for (int x = 0, last = -1; x < w; x++) {
        if (!inked[x]) continue;
        int gap = last < 0 ? 0 : x - last - 1, middle = area.x0 + (last + x) / 2;
        last = x;
        if (gap * 2 < usual * 3) continue;
        for (int i = 0; i < TRIES; i++) {
            if (gap <= size[i]) continue;
            int g = size[i], m = at[i];
            size[i] = gap; at[i] = middle;
            gap = g; middle = m;
        }
    }
    for (int i = 0; i < TRIES && size[i] > 0 && found < 0; i++) {
        GlyphBox left = { area.x0, area.y0, at[i], area.y1 }, right = { at[i] + 1, area.y0, area.x1, area.y1 };
        if (areColumns(l, left, right, interlock)) found = at[i];
    }
    free(inked);
    return found;
}

/** Adds rows of an area to the lines, with some paper around each. Sets `failed` if memory runs out. */
static void addLines(Layout *l, GlyphBox area, const GlyphBox *bands, int count) {
    if (l->count + count > l->room) {
        int room = (l->count + count) * 2;
        GlyphBox *grown = realloc(l->lines, (size_t)room * sizeof(GlyphBox));
        if (!grown) { l->failed = 1; return; }
        l->lines = grown;
        l->room = room;
    }
    for (int i = 0; i < count; i++) {
        // Leave some paper around each line, up to the middle of the gap
        int before = i > 0 ? (bands[i - 1].y1 + bands[i].y0 + 1) / 2 : area.y0;
        int after = i + 1 < count ? (bands[i].y1 + bands[i + 1].y0) / 2 : area.y1;
        GlyphBox b = { bands[i].x0 - 2, bands[i].y0 - 2, bands[i].x1 + 2, bands[i].y1 + 2 };
        if (b.x0 < area.x0) b.x0 = area.x0;
        if (b.x1 > area.x1) b.x1 = area.x1;
        if (b.y0 < before) b.y0 = before;
        if (b.y1 > after) b.y1 = after;
        l->lines[l->count++] = b;
    }
}

/**
 * Adds the lines of an area, column by column. Sets `failed` if memory runs out.
 * @return Whether it has columns.
 */
static int layOut(Layout *l, GlyphBox area) {
    int n = 0, usual = 0, columns = 0, before = l->count;
    GlyphBox *bands = findBands(l, area, &n, &usual);
    if (!bands) { l->failed = 1; return 0; }
    int interlock = l->usual && usual > 2 * l->usual;   // rows of two columns look like one tall line
    if (interlock) usual = l->usual;
    int middle = n > 0 ? findColumnGap(l, area, usual, interlock) : -1;
    if (middle >= 0) {
        layOut(l, (GlyphBox){ area.x0, area.y0, middle, area.y1 });
        layOut(l, (GlyphBox){ middle + 1, area.y0, area.x1, area.y1 });
        free(bands);
        return 1;
    }
    // A title above columns hides the gap between them: look above and below the largest gap
    int widest = 0, cut = -1;
    for (int i = 0; i + 1 < n; i++) {
        int gap = bands[i + 1].y0 - bands[i].y1 - 1, at = (bands[i].y1 + bands[i + 1].y0) / 2;
        // Of equal gaps the one nearest the middle, or a long page would be cut one line at a time
        if (gap > widest || (gap == widest && cut >= 0 && abs(2 * at - area.y0 - area.y1) < abs(2 * cut - area.y0 - area.y1))) { widest = gap; cut = at; }
    }
    if (cut >= 0 && widest * 2 >= usual) {
        columns = layOut(l, (GlyphBox){ area.x0, area.y0, area.x1, cut });
        columns |= layOut(l, (GlyphBox){ area.x0, cut + 1, area.x1, area.y1 });
    }
    if (!columns) {
        l->count = before;
        addLines(l, area, bands, n);
    }
    free(bands);
    return columns;
}

/**
 * Splits a page into lines, see findTextLines().
 * @param gray  Page [height x width].
 * @param width,height  Its size.
 * @param darkOnLight  1 if ink is dark, 0 if it is light.
 * @param threshold  Pixels up to this are dark.
 * @param usual  Usual height of a line, 0 if it is not known.
 * @param[out] count  Number of lines.
 * @return A malloc'd array, or NULL if out of memory.
 */
static GlyphBox* layOutPage(const uint8_t *gray, int width, int height, int darkOnLight, int threshold, int usual, int *count) {
    size_t total = (size_t)width * (size_t)height;
    uint8_t *ink = malloc(total);
    Layout l = { .ink = ink, .width = width, .usual = usual, .lines = malloc(16 * sizeof(GlyphBox)), .room = 16 };
    *count = 0;
    if (ink && l.lines) {
        for (size_t i = 0; i < total; i++) ink[i] = (gray[i] <= threshold) == darkOnLight;
        layOut(&l, (GlyphBox){ 0, 0, width - 1, height - 1 });
    }
    free(ink);
    if (!ink || l.failed) { free(l.lines); return NULL; }
    *count = l.count;
    return l.lines;
}

GlyphBox* findTextLines(const uint8_t *gray, int width, int height, int *count) {
    return layOutPage(gray, width, height, isDarkOnLight(gray, width, height), calculateOtsuThreshold(gray, width * height), 0, count);
}

GlyphBox* layOutInk(const uint8_t *page, int width, int height, int usual, int *count) {
    return layOutPage(page, width, height, 1, 127, usual, count);
}
