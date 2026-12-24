/**
 * @file
 * @brief Photographed sheets of paper: making them easy to read, and finding their text.
 */
#ifndef PAGE_H
#define PAGE_H

#include "Glyph.h"
#include "ImageLoader.h"

/**
 * From a point of the page back to the photograph: up or down by `rise`, then turned and tilted. See
 * pageToPhoto().
 */
typedef struct {
    float left, /**< x of the corner of the page, from the centre of the photograph */ top;  ///< y of the corner of the page, from the centre of the photograph
    float across, /**< Slope of the level lines of the page */ acrossBend, /**< Tilt along the page */ down, /**< Lean of its upright lines */ downBend;  ///< Tilt down the page
    int width, /**< Of the photograph */ height;  ///< Of the photograph
    float *rise;                ///< [riseRows x riseCols], one every PAGE_RISE_STEP pixels; NULL if there is none
    int riseCols, /**< Columns of `rise` */ riseRows;  ///< Rows of `rise`
} PageView;

/** Pixels of the page between two values of PageView::rise. */
#define PAGE_RISE_STEP 32

/**
 * A photographed sheet of paper made easy to read: seen from straight above, evenly lit, without the table
 * around it and without ruled lines or table borders.
 */
typedef struct {
    uint8_t *gray;      ///< [height x width], ink dark, paper 255
    int width, /**< In pixels */ height;  ///< In pixels
    int ink;            ///< darker than this is writing; higher on faded prints
    PageView view;      ///< where each point was on the photograph
} Page;

/** One stretch of text on a page. Stretches of the same row share `row`, counted from the top. */
typedef struct {
    uint8_t *gray;      ///< only this text, on white
    int width, /**< Of `gray` */ height;  ///< Of `gray`
    GlyphBox box;       ///< where on the page
    int margin;         ///< of gray around the box
    float top, /**< Of the letters, on the page and in the middle of the box */ bottom;  ///< The same, of their feet
    float slope, /**< How far the letters are lower at the right end */ bend;  ///< How far they are lower at both ends
    int row;            ///< From 0
} PageText;

/**
 * Makes a page from a photograph.
 * @param img  Photograph; stays with the caller.
 * @param faded  For sheets that are hard to read: faint print is made darker, the sheet may be lit in several
 *     colours, and rows of text can tell its slope.
 * @param[out] page  The page. Free with pageFree().
 * @return 0 on success, -1 if out of memory; then there is nothing to free.
 */
int pageFromPhoto(const RawImage *img, int faded, Page *page);
/** Frees what a page holds, not the Page itself. */
void pageFree(Page *page);

/**
 * Where a point of the page was on the photograph.
 * @param page  The page.
 * @param x,y  Point of the page, in pixels.
 * @param[out] photoX,photoY  Point of the photograph, in pixels.
 */
void pageToPhoto(const Page *page, float x, float y, float *photoX, float *photoY);

/**
 * Finds the text, in reading order: rows from top to bottom, each from left to right.
 * @param page  The page.
 * @param[out] count  Number of stretches of text.
 * @return A malloc'd array, to free with pageTextFree(), or NULL if memory runs out.
 */
PageText* pageFindText(const Page *page, int *count);
/** Frees stretches of text and their images. NULL is allowed. */
void pageTextFree(PageText *texts, int count);

#endif // PAGE_H
