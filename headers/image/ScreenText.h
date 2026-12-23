#ifndef SCREENTEXT_H
#define SCREENTEXT_H

#include "Glyph.h"
#include <stdint.h>

// Finds the text of a screenshot among panels, buttons, frames and pictures.

typedef struct {
    GlyphBox box;
    int id;          // free for the caller
    int line;        // set by orderPieces(): pieces of the same line follow each other, left to right
} TextPiece;

// Rewrites a screenshot as dark text on white paper: every pixel becomes its difference from the
// background around it, so light text on a dark button and dark text on the page look the same.
// Returns 0, or -1 without changes if the image has no plain backgrounds (a photograph).
int flattenBackgrounds(uint8_t *gray, int width, int height);

// Shows only the lightest or the darkest marks of an image, black on white, for text on photographs,
// where there is no plain background to compare with. Returns 0, or -1 if memory runs out.
int isolateMarks(const uint8_t *gray, int width, int height, int light, uint8_t *marks);

// Finds the pieces of text of a flattened image: words close to each other form a piece. Returns a
// malloc'd array.
TextPiece* findTextPieces(const uint8_t *flat, int width, int height, int *count);

// Sorts pieces in reading order and numbers their lines. Returns 0, or -1 if memory runs out.
int orderPieces(TextPiece *pieces, int count, int width, int height);

#endif // SCREENTEXT_H
