#ifndef LINEDATASET_H
#define LINEDATASET_H

#include "../core/models/LineReader.h"

// Labelled lines of text, prepared for the line reader. Files come from tools/generateLines.py.
typedef struct {
    uint8_t *pixels;    // [LINE_HEIGHT x width], or NULL
    int width;
    char *text;
} LineSample;

typedef struct {
    LineSample *samples;
    int count;
} LineDataset;

// Reads a .lines file: "LINE", int32 count, then per line uint16 width, height, text length,
// the text and the grayscale pixels. Returns NULL with a message on failure.
LineDataset* lineDatasetLoad(const char *filename);
void lineDatasetFree(LineDataset *ds);

// Trains on train.lines in `folder`, watching val.lines, and keeps the best model in modelFile.
// Returns the character error rate on val.lines in percent, or -1 on failure.
float trainLineReader(BaseModel *model, const char *folder, int passes, const char *modelFile);

#endif // LINEDATASET_H
