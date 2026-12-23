#ifndef LINEIMAGE_H
#define LINEIMAGE_H

#include "Glyph.h"
#include "ImageLoader.h"

#define LINE_HEIGHT 24           // rows the line reader sees
#define LINE_MAX_WIDTH 4096      // columns; wider lines are squeezed
#define LINE_PREPROCESS_VERSION 101   // changes whenever lineNormalize() output changes

// Cuts one line of text out of a grayscale image, either polarity, and scales it to LINE_HEIGHT
// rows. Returns malloc'd [LINE_HEIGHT x *width] ink, 0 = paper to 255 = ink, or NULL if empty.
// Changes `gray`: afterwards it is dark on light.
uint8_t* lineNormalize(uint8_t *gray, int imageWidth, int imageHeight, int *width);

// Splits an image into lines of text, top to bottom and column by column. The cells of a table are
// read across. Returns a malloc'd array of boxes. Dots, accents and underlines stay with their line.
GlyphBox* findTextLines(const uint8_t *gray, int width, int height, int *count);

// The same for a page that is already black (0) on white (255).
GlyphBox* layOutInk(const uint8_t *page, int width, int height, int *count);

#endif // LINEIMAGE_H
