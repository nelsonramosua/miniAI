/**
 * @file
 * @brief Boxes around glyphs, and the one place where a glyph becomes the input of a network.
 */
#ifndef GLYPH_H
#define GLYPH_H

#include <stdint.h>

/** Inclusive pixel bounds of a glyph. */
typedef struct {
    int x0, /**< Left */ y0, /**< Top */ x1, /**< Right */ y1;  ///< Bottom
} GlyphBox;

/**
 * Rescales so that the background (the median pixel from `threshold` up) becomes white. The threshold has to
 * be computed again afterwards.
 * @param[in,out] gray  Pixels, dark ink on a light background.
 * @param count  Number of pixels.
 * @param threshold  Pixels from here up count as background.
 */
void stretchPaper(uint8_t *gray, int count, uint8_t threshold);

/**
 * Turns the glyph inside `box` into the network's input: size x size floats, ink = 1, background = 0, centred
 * on its centre of mass, with its longer side filling 2/3 of the grid. Faint and coloured text comes out as
 * strong as black text.
 * Training images and segmented phrases both go through here, so they cannot drift apart. Bump
 * PREPROCESS_VERSION (AIHeader.h) when the output changes.
 * @param gray  Image, dark ink on a light background.
 * @param imageWidth  Pixels per row of the image.
 * @param box  The glyph.
 * @param threshold  Pixels below it count as ink for centring.
 * @param size  Side of the result.
 * @return size x size floats, to free(), or NULL with a message if out of memory.
 */
float* glyphNormalize(const uint8_t *gray, int imageWidth, GlyphBox box, uint8_t threshold, int size);

#endif // GLYPH_H
