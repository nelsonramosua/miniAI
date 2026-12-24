/**
 * @file
 * @brief Makes a page of a photographed sheet: evens the light, straightens it and erases its rules.
 */
#include "../../headers/image/PageParts.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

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
                if (turned[(ptrdiff_t)x * page->height + y] == 255) page->gray[(ptrdiff_t)y * page->width + x] = 255;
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
