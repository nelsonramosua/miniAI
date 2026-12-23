#ifndef LINEREADER_H
#define LINEREADER_H

#include "Sequential.h"
#include "../../image/ImageLoader.h"

// Reads a whole line of text at once: convolutions slide along it and CTC (Ctc.h) turns the
// scores of its columns into text. Nothing cuts the letters apart, so touching ones are no problem.

// Characters it knows, in class order. One more class, the last, is CTC's blank.
#define CHARMAP_LINES "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 "

BaseModel* createLineReader(Arena *arena);

// Scores [classes x columns] of a line prepared by lineNormalize(), or NULL if scratch is full.
// Set *columns to their number.
Tensor* lineReaderForward(SequentialModel *m, const uint8_t *line, int width, Arena *scratch,
                          int training, int *columns);

// Reads a prepared line. Returns malloc'd text; confidences (malloc'd, one per character) may be NULL.
char* lineReaderRead(BaseModel *model, const uint8_t *line, int width, Arena *scratch, float **confidences);

// Reads every line of an image, separated by newlines. Returns malloc'd text, "" if there is none.
char* lineReaderReadImage(BaseModel *model, RawImage *img, Arena *scratch, float **confidences);

// The same for a photographed sheet of paper (Page.h), which is straightened and cleaned first.
char* lineReaderReadPhoto(BaseModel *model, const RawImage *img, Arena *scratch);

#endif // LINEREADER_H
