#ifndef PAGE_H
#define PAGE_H

#include "Glyph.h"
#include "ImageLoader.h"

// From a point of the page back to the photograph: up or down by `rise`, then turned and tilted
typedef struct {
    float left, top;            // the corner of the page, from the centre of the photograph
    float across, acrossBend, down, downBend;
    int width, height;          // of the photograph
    float *rise;                // [riseRows x riseCols], one every PAGE_RISE_STEP pixels; NULL if there is none
    int riseCols, riseRows;
} PageView;

#define PAGE_RISE_STEP 32

// A photographed sheet of paper made easy to read: seen from straight above, evenly lit, without
// the table around it and without ruled lines or table borders.
typedef struct {
    uint8_t *gray;      // [height x width], ink dark, paper 255
    int width, height;
    int ink;            // darker than this is writing; higher on faded prints
    PageView view;      // where each point was on the photograph
} Page;

// One stretch of text on a page. Stretches of the same row share `row`, counted from the top.
typedef struct {
    uint8_t *gray;      // only this text, on white
    int width, height;
    GlyphBox box;       // where on the page
    int margin;         // of gray around the box
    float top, bottom;  // of the letters, on the page and in the middle of the box
    float slope, bend;  // how far they are lower at the right end, and at both ends
    int row;
} PageText;

// Returns 0 on success. Free with pageFree(). With `faded`, for sheets that are hard to read, faint print is
// made darker, the sheet may be lit in several colours, and rows of text can tell its slope.
int pageFromPhoto(const RawImage *img, int faded, Page *page);
void pageFree(Page *page);

// Where a point of the page was on the photograph, in pixels
void pageToPhoto(const Page *page, float x, float y, float *photoX, float *photoY);

// Finds the text, in reading order. Returns a malloc'd array, to free with pageTextFree(), or NULL
// if memory runs out.
PageText* pageFindText(const Page *page, int *count);
void pageTextFree(PageText *texts, int count);

#endif // PAGE_H
