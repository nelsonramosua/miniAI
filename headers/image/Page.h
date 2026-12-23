#ifndef PAGE_H
#define PAGE_H

#include "Glyph.h"
#include "ImageLoader.h"

// A photographed sheet of paper made easy to read: seen from straight above, evenly lit, without
// the table around it and without ruled lines or table borders.
typedef struct {
    uint8_t *gray;      // [height x width], ink dark, paper 255
    int width, height;
    int ink;            // darker than this is writing; higher on faded prints
} Page;

// One stretch of text on a page. Stretches of the same row share `row`, counted from the top.
typedef struct {
    uint8_t *gray;      // only this text, on white
    int width, height;
    GlyphBox box;       // where on the page
    int row;
} PageText;

// Returns 0 on success. Free with pageFree().
int pageFromPhoto(const RawImage *img, Page *page);
void pageFree(Page *page);

// Finds the text, in reading order. Returns a malloc'd array, to free with pageTextFree(), or NULL
// if memory runs out.
PageText* pageFindText(const Page *page, int *count);
void pageTextFree(PageText *texts, int count);

#endif // PAGE_H
