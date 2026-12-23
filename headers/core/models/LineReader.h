#ifndef LINEREADER_H
#define LINEREADER_H

#include "Sequential.h"
#include "../../image/ImageLoader.h"
#include "../../image/Glyph.h"

// Reads a whole line of text at once: convolutions slide along it and CTC (Ctc.h) turns the
// scores of its columns into text. Nothing cuts the letters apart, so touching ones are no problem.

// Characters it knows, in class order, one byte each (utils/TextEncoding.h): letters, digits, space
// and punctuation, then —•©®°ªº«»€£×
// and ÀÁÂÃÇÉÊÍÓÔÕÚÜàáâãçéêíóôõúü. One more class, the last, is CTC's blank.
// tools/generateLines.py has the same list.
#define CHARMAP_LINES "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 " \
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~" \
    "\227\225\251\256\260\252\272\253\273\200\243\327" \
    "\300\301\302\303\307\311\312\315\323\324\325\332\334\340\341\342\343\347\351\352\355\363\364\365\372\374"

BaseModel* createLineReader(Arena *arena);

// Scores [classes x columns] of a line prepared by lineNormalize(), or NULL if scratch is full.
// Set *columns to their number.
Tensor* lineReaderForward(SequentialModel *m, const uint8_t *line, int width, Arena *scratch,
                          int training, int *columns);

// Reads a prepared line. Returns malloc'd text, one byte per character (textToUtf8() to show it); confidences (malloc'd, one per character) may be NULL.
char* lineReaderRead(BaseModel *model, const uint8_t *line, int width, Arena *scratch, float **confidences);

// The upper and lower edge of a stretch of text on a photograph, where lines are neither level nor
// straight: points at equal steps from left to right, in pixels
#define EDGE_POINTS 9
typedef struct { float x[EDGE_POINTS], top[EDGE_POINTS], lowerX[EDGE_POINTS], bottom[EDGE_POINTS]; } TextEdges;

// A line of text on an image
typedef struct {
    char *text;           // one byte per character
    float *confidence;    // one per character
    GlyphBox box;         // in pixels, both corners included
    GlyphBox *parts;      // the stretches of text in it, such as the columns of a table, left to right
    int partCount;
    TextEdges *edges;     // of each part, only on photographs; otherwise NULL
} TextLine;

// Reads every line of an image in reading order. Returns a malloc'd array, or NULL on failure.
TextLine* lineReaderReadLines(BaseModel *model, RawImage *img, Arena *scratch, int *count);
void textLinesFree(TextLine *lines, int count);

// The lines of an image of this size as JSON: text, place, parts and mean confidence. Returns malloc'd text.
char* textLinesToJson(const TextLine *lines, int count, int width, int height);

// The text of the lines, separated by newlines, "" if there are none; malloc'd. confidences may be NULL.
char* textLinesToText(const TextLine *lines, int count, float **confidences);

// Reads every line of an image, separated by newlines. Returns malloc'd text, "" if there is none.
char* lineReaderReadImage(BaseModel *model, RawImage *img, Arena *scratch, float **confidences);

// A shape that stands alone must be some character. Where the scores (classes x columns) say there is
// nothing new along all of it, the likeliest character is put forward, unless it is very unlikely.
void nameLoneShapes(float *scores, const BaseModel *model, const uint8_t *line, int width, int columns);

// The same for a photographed sheet of paper (Page.h), which is straightened and cleaned first.
// Places are on the photograph as it came.
TextLine* lineReaderReadPhoto(BaseModel *model, const RawImage *img, Arena *scratch, int *count);

// Reads an image of either kind: as a screen and, if that leaves doubts, as a photograph too.
// Returns the reading that is surer of more text.
TextLine* lineReaderReadAny(BaseModel *model, RawImage *img, Arena *scratch, int *count);

#endif // LINEREADER_H
