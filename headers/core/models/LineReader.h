/**
 * @file
 * @brief Reads whole lines of text, on screenshots, scans and photographs.
 *
 * A line is read at once: convolutions slide along it and CTC (Ctc.h) turns the scores of its columns into
 * text. Nothing cuts the letters apart, so touching ones are no problem.
 */
#ifndef LINEREADER_H
#define LINEREADER_H

#include "Sequential.h"
#include "../../image/ImageLoader.h"
#include "../../image/Glyph.h"

/**
 * Characters the line reader knows, in class order, one byte each (utils/TextEncoding.h): letters, digits,
 * space and punctuation, then —•©®°ªº«»€£× and ÀÁÂÃÇÉÊÍÓÔÕÚÜàáâãçéêíóôõúü.
 * One more class, the last, is CTC's blank. tools/generateLines.py has the same list.
 */
#define CHARMAP_LINES "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 " \
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~" \
    "\227\225\251\256\260\252\272\253\273\200\243\327" \
    "\300\301\302\303\307\311\312\315\323\324\325\332\334\340\341\342\343\347\351\352\355\363\364\365\372\374"

/**
 * Creates an untrained line reader. Two columns of the image become one column of scores. Its three residual
 * blocks see about 28 columns of the image, some two or three letters, on either side.
 * @return The model, which lives in `arena`, or NULL with a message on failure.
 */
BaseModel* createLineReader(Arena *arena);

/**
 * Scores of a line prepared by lineNormalize().
 * @param m  Line reader.
 * @param line  Ink [LINE_HEIGHT x width], 0 to 255.
 * @param width  Columns of the line.
 * @param scratch  Keeps the scores.
 * @param training  1 to apply dropout, if the model has any; 0 to read.
 * @param[out] columns  Set to the number of columns of scores.
 * @return Scores [classes x columns], or NULL if scratch is full.
 */
Tensor* lineReaderForward(SequentialModel *m, const uint8_t *line, int width, Arena *scratch,
                          int training, int *columns);

/**
 * Reads a prepared line, with the help of the language (Language.h) and the known words (Words.h) if they are
 * loaded. Resets scratch first.
 * @param model  Line reader.
 * @param line  Ink [LINE_HEIGHT x width] from lineNormalize().
 * @param width  Columns of the line.
 * @param scratch  Working memory.
 * @param[out] confidences  One per character, malloc'd. May be NULL.
 * @return malloc'd text, one byte per character (textToUtf8() to show it), or NULL on failure.
 */
char* lineReaderRead(BaseModel *model, const uint8_t *line, int width, Arena *scratch, float **confidences);

/** Points along each edge of a TextEdges. */
#define EDGE_POINTS 9

/**
 * @var TextEdges::x
 * x of the upper edge
 * @var TextEdges::top
 * y of the upper edge
 * @var TextEdges::lowerX
 * x of the lower edge
 * @var TextEdges::bottom
 * y of the lower edge
 */
/**
 * The upper and lower edge of a stretch of text on a photograph, where lines are neither level nor straight:
 * points at equal steps from left to right, in pixels.
 */
typedef struct { float x[EDGE_POINTS], top[EDGE_POINTS], lowerX[EDGE_POINTS], bottom[EDGE_POINTS]; } TextEdges;

/** A line of text on an image. It owns its pointers; free with textLinesFree(). */
typedef struct {
    char *text;           ///< one byte per character
    float *confidence;    ///< one per character
    GlyphBox box;         ///< in pixels, both corners included
    GlyphBox *parts;      ///< the stretches of text in it, such as the columns of a table, left to right
    int *starts;          ///< where in `text` that of each part starts
    int partCount;        ///< Number of parts
    TextEdges *edges;     ///< of each part, only on photographs; otherwise NULL
} TextLine;

/**
 * Reads every line of an image in reading order, as a screen: text on plain backgrounds and light or dark
 * text on pictures.
 * @param model  Line reader.
 * @param img  Image; stays with the caller.
 * @param scratch  Working memory.
 * @param[out] count  Number of lines.
 * @return A malloc'd array, to free with textLinesFree(), or NULL on failure.
 */
TextLine* lineReaderReadLines(BaseModel *model, const RawImage *img, Arena *scratch, int *count);
/** Frees lines and everything in them. NULL is allowed. */
void textLinesFree(TextLine *lines, int count);

/**
 * The lines of an image of this size as JSON: text, place, parts, mean confidence (spaces left out) and, on
 * photographs, the edges of each part.
 * @return malloc'd text, or NULL if out of memory.
 */
char* textLinesToJson(const TextLine *lines, int count, int width, int height);

/**
 * The text of the lines, separated by newlines, "" if there are none.
 * @param lines  Lines.
 * @param count  How many there are.
 * @param[out] confidences  One per character, malloc'd; 0 for newlines and NULL if there is no text. May be
 *     NULL.
 * @return malloc'd text, one byte per character, or NULL if out of memory.
 */
char* textLinesToText(const TextLine *lines, int count, float **confidences);

/**
 * Reads every line of an image with lineReaderReadLines(), separated by newlines.
 * @param model  Line reader.
 * @param img  Image; stays with the caller.
 * @param scratch  Working memory.
 * @param[out] confidences  As in textLinesToText(). May be NULL.
 * @return malloc'd text, "" if there is none, or NULL on failure.
 */
char* lineReaderReadImage(BaseModel *model, RawImage *img, Arena *scratch, float **confidences);

/**
 * Puts a character forward for shapes the network passed over. A shape that stands alone must be some
 * character: where the scores say there is nothing new along all of it, the likeliest character is put
 * forward, unless it is very unlikely.
 * @param[in,out] scores  Scores (classes x columns).
 * @param model  Gives the character of each class.
 * @param line  Ink [LINE_HEIGHT x width].
 * @param width  Columns of the line.
 * @param columns  Columns of scores.
 */
void nameLoneShapes(float *scores, const BaseModel *model, const uint8_t *line, int width, int columns);

/**
 * Reads a photographed sheet of paper (Page.h), which is straightened and cleaned first. If that leaves
 * doubts, tries it again as a faded one and keeps the better reading. A page on its side or upside down is
 * turned. Places are on the photograph as it came.
 * @param model  Line reader.
 * @param img  Photograph; stays with the caller.
 * @param scratch  Working memory.
 * @param[out] count  Number of lines.
 * @return A malloc'd array, to free with textLinesFree(), or NULL on failure.
 */
TextLine* lineReaderReadPhoto(BaseModel *model, const RawImage *img, Arena *scratch, int *count);

/**
 * Reads an image of either kind: as a screen and, if that leaves doubts, as a photograph too. If the page seems to
 * lie on its side or upside down, it is turned; places are on the image as it came.
 * @param model  Line reader.
 * @param img  Image; stays with the caller.
 * @param scratch  Working memory.
 * @param[out] count  Number of lines.
 * @return The reading that is surer of more text, to free with textLinesFree(), or NULL on failure.
 */
TextLine* lineReaderReadAny(BaseModel *model, const RawImage *img, Arena *scratch, int *count);

#endif // LINEREADER_H
