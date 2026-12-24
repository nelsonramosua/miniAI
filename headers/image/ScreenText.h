/**
 * @file
 * @brief Finds the text of a screenshot among panels, buttons, frames and pictures.
 */
#ifndef SCREENTEXT_H
#define SCREENTEXT_H

#include "Glyph.h"
#include <stdint.h>

/** A piece of text: words close to each other. */
typedef struct {
    GlyphBox box;    ///< Where it is
    int id;          ///< free for the caller
    int line;        ///< set by orderPieces(): pieces of the same line follow each other, left to right
} TextPiece;

/**
 * Rewrites a screenshot as dark text on white paper: every pixel becomes its difference from the background
 * around it, so light text on a dark button and dark text on the page look the same.
 * @param[in,out] gray  Image [height x width].
 * @param width,height  Its size.
 * @return 0, or -1 without changes if the image has no plain backgrounds (a photograph) or memory runs out.
 */
int flattenBackgrounds(uint8_t *gray, int width, int height);

/**
 * Shows only the lightest or the darkest marks of an image, black on white, for text on photographs, where
 * there is no plain background to compare with. Marks too large to be letters are left out.
 * @param gray  Image [height x width].
 * @param width,height  Its size.
 * @param light  1 for the lightest marks, 0 for the darkest.
 * @param[out] marks  The result, as large as the image.
 * @return 0, or -1 if memory runs out.
 */
int isolateMarks(const uint8_t *gray, int width, int height, int light, uint8_t *marks);

/**
 * Finds the pieces of text of a flattened image: words close to each other form a piece.
 * @param flat  Image [height x width], dark on white.
 * @param width,height  Its size.
 * @param[out] count  Number of pieces.
 * @return A malloc'd array, in no useful order (see orderPieces()), or NULL if memory runs out.
 */
TextPiece* findTextPieces(const uint8_t *flat, int width, int height, int *count);

/**
 * Sorts pieces in reading order and numbers their lines, by laying out their boxes as a page. The numbers may
 * have gaps.
 * @param[in,out] pieces  Pieces to sort.
 * @param count  How many there are.
 * @param width,height  Size of the image.
 * @return 0, or -1 if memory runs out.
 */
int orderPieces(TextPiece *pieces, int count, int width, int height);

#endif // SCREENTEXT_H
