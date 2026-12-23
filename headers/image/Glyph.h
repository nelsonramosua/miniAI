#ifndef GLYPH_H
#define GLYPH_H

#include <stdint.h>

// Inclusive pixel bounds of a glyph
typedef struct {
    int x0, y0, x1, y1;
} GlyphBox;

// Turns the glyph inside `box` into the network's input: size x size floats, ink = 1,
// background = 0, centred on its centre of mass, with its longer side filling 2/3 of the grid.
// `gray` is dark ink on a light background; pixels below `threshold` count as ink for centring.
// Training images and segmented phrases both go through here, so they cannot drift apart.
// Bump PREPROCESS_VERSION (AIHeader.h) when the output changes. Caller frees the result.
float* glyphNormalize(const uint8_t *gray, int imageWidth, GlyphBox box, uint8_t threshold, int size);

#endif // GLYPH_H
