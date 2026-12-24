/**
 * @file
 * @brief Labelled lines of text, and the training of the line reader on them.
 */
#ifndef LINEDATASET_H
#define LINEDATASET_H

#include "../core/models/LineReader.h"

/** A labelled line of text, prepared for the line reader. Files come from tools/generateLines.py. */
typedef struct {
    uint8_t *pixels;    ///< [LINE_HEIGHT x width] from lineNormalize(), or NULL if the image is empty
    int width;          ///< Columns of pixels
    char *text;         ///< What it says, one byte per character
} LineSample;

/** The lines of a file. */
typedef struct {
    LineSample *samples;  ///< The lines, owned
    int count;            ///< How many there are
} LineDataset;

/**
 * Reads a .lines file: "LINE", int32 count, then per line uint16 width, height, text length, the text and the
 * grayscale pixels.
 * @return The lines, to free with lineDatasetFree(), or NULL with a message on failure.
 */
LineDataset* lineDatasetLoad(const char *filename);
/** Frees the lines and everything in them. NULL is allowed. */
void lineDatasetFree(LineDataset *ds);

/**
 * Trains on train.lines in `folder`, watching val.lines, and keeps the best model in modelFile.
 * @param model  Line reader; ends with the last weights, not the best ones.
 * @param folder  Folder of the two files.
 * @param passes  Times over the training lines.
 * @param modelFile  Where to save it.
 * @param resumed  1 if modelFile already holds these weights: it is then only replaced by better ones.
 * @return The lowest character error rate on val.lines in percent, or -1 on failure.
 */
float trainLineReader(BaseModel *model, const char *folder, int passes, const char *modelFile, int resumed);

#endif // LINEDATASET_H
