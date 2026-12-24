/**
 * @file
 * @brief What the files that make a page of a photograph (Page.h) share. Not for others.
 */
#ifndef PAGE_PARTS_H
#define PAGE_PARTS_H

#include "Page.h"

#define INK 185              ///< On evenly lit paper (255), anything darker is ink
#define PALE_INK 228         ///< The same on faded prints, where the limit goes up to this
#define RULE_PALER 30        ///< Printed rules are often paler than writing, by up to this

/** The smaller of two numbers. */
static inline int minI(int a, int b) { return a < b ? a : b; }
/** The larger of two numbers. */
static inline int maxI(int a, int b) { return a > b ? a : b; }

/** Order of two ints, for qsort(). */
static inline int compareInts(const void *a, const void *b) {
    int x = *(const int*)a, y = *(const int*)b;
    return (x > y) - (x < y);
}

// PageLight.c
/**
 * Divides by the light, blended between block centres, and paints everything off the sheet white.
 * @param img  Photograph.
 * @param faded  1 to make faint print darker too.
 * @return Gray image of the same size, to free(), or NULL if out of memory.
 */
uint8_t* evenLight(const RawImage *img, int faded);

// PageRules.c
/**
 * Swaps rows and columns, so that upright lines become level.
 * @return An image [width x height], to free(), or NULL if out of memory.
 */
uint8_t* transpose(const uint8_t *in, int width, int height);
/**
 * Redraws the page so that its ruled lines run straight across and down. Leaves it as it is if no sensible
 * view does that.
 * @param[in,out] page  The page; gets a new image, size and view.
 * @param byText  1 if rows of text can tell the slope too.
 * @return 0 on success, -1 if out of memory.
 */
int straighten(Page *page, int byText);
/**
 * Levels a page whose paper bends. Follows the slope of nearby rules across the page and moves every column
 * up or down until they are level.
 * @param[in,out] page  The page; gets a new image, and PageView::rise.
 * @return 0 on success, -1 if out of memory.
 */
int flatten(Page *page);
/**
 * Joins strokes that continue each other and erases those too long to be part of a letter.
 * @param[in,out] gray  Page [height x width].
 * @param width,height  Its size.
 * @param side  Longer side of the photograph, which sets the lengths.
 * @param ruleInk  Pixels darker than this are ink.
 * @return 0 on success, -1 if out of memory.
 */
int eraseRules(uint8_t *gray, int width, int height, int side, int ruleInk);

#endif // PAGE_PARTS_H
