/**
 * @file
 * @brief Lines of text in images: finding them, and preparing one for the line reader.
 */
#ifndef LINEIMAGE_H
#define LINEIMAGE_H

#include "Glyph.h"
#include "ImageLoader.h"

#define LINE_HEIGHT 24           ///< Rows the line reader sees
#define LINE_MAX_WIDTH 4096      ///< Columns; wider lines are squeezed
#define LINE_PREPROCESS_VERSION 101   ///< Changes whenever lineNormalize() output changes

/**
 * Cuts one line of text out of a grayscale image, either polarity, and scales it to LINE_HEIGHT rows.
 * @param gray  Image. Changed: afterwards it is dark on light.
 * @param imageWidth,imageHeight  Its size.
 * @param[out] width  Columns of the result.
 * @return malloc'd [LINE_HEIGHT x *width] ink, 0 = paper to 255 = ink, or NULL if the image is empty or
 *     memory runs out.
 */
uint8_t* lineNormalize(uint8_t *gray, int imageWidth, int imageHeight, int *width);

/**
 * Levels a line that is higher at one end, by moving its columns. Leaves it alone if that does not make its rows
 * clearly sharper.
 * @param[in,out] gray  Image [rows x cols] of one line, dark on light.
 * @param cols,rows  Its size.
 * @return 0, or -1 if out of memory.
 */
int levelLine(uint8_t *gray, int cols, int rows);

/**
 * Splits an image into lines of text, top to bottom and column by column. The cells of a table are read
 * across. Dots, accents and underlines stay with their line.
 * @param gray  Image, either polarity.
 * @param width,height  Its size.
 * @param[out] count  Number of lines.
 * @return A malloc'd array of boxes, or NULL if out of memory.
 */
GlyphBox* findTextLines(const uint8_t *gray, int width, int height, int *count);

/** The same as findTextLines() for a page that is already black (0) on white (255), with lines usually `usual` high (0: not known). */
GlyphBox* layOutInk(const uint8_t *page, int width, int height, int usual, int *count);

#endif // LINEIMAGE_H
