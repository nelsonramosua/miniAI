#ifndef SEGMENTER_H
#define SEGMENTER_H

#include "ImageLoader.h"
#include "ImagePreprocess.h"
#include "Glyph.h"

// Token types for character sequence
#define SEG_TOKEN_CHAR    0
#define SEG_TOKEN_SPACE   1
#define SEG_TOKEN_NEWLINE 2

// Represents a sequence of segmented characters from a phrase image
typedef struct {
    float **chars;          // Array of character data (each is targetSize x targetSize floats)
    GlyphBox *boxes;        // Where each character was in the image (unset for spaces and newlines)
    unsigned char *types;   // Token type for each entry (SEG_TOKEN_CHAR, SPACE, NEWLINE)
    int count;              // Number of characters found
    int capacity;           // Allocated capacity for chars array
    int charSize;           // Size of each character (targetSize x targetSize)
} CharSequence;

// Configuration for phrase segmentation
typedef struct {
    int targetSize;         // Target grid size for each char (pex, 8 for 8x8, 16 for 16x16)
    float binarizeThreshold;// UNUSED: Otsu is computed internally. Kept for ABI compatibility.
    int minCharWidth;       // UNUSED: filtering done by connected components. Kept for ABI.
    int spaceThreshold;     // Gap width (in pixels) to consider as word space
} SegmenterConfig;

// Default segmenter configuration
static inline SegmenterConfig defaultSegmenterConfig(int targetSize) {
    return (SegmenterConfig){
        .targetSize = targetSize,
        .binarizeThreshold = 0.5f,
        .minCharWidth = 3,
        .spaceThreshold = 0  // 0 = auto-calculate based on average char width * 1.5
    };
}

// Segments a phrase image into individual characters
// Returns NULL on failure
CharSequence* segmentPhrase(RawImage *img, SegmenterConfig cfg);

// Frees a CharSequence and all its character data
void freeCharSequence(CharSequence *seq);

// Adds a space marker to the sequence (represented as NULL pointer in chars array)
// Returns 0 on success, -1 on failure
int charSequenceAddSpace(CharSequence *seq);

// Adds a newline marker to the sequence (represented as special marker value)
// Returns 0 on success, -1 on failure
int charSequenceAddNewline(CharSequence *seq);

// Checks if a character entry is a space
int charSequenceIsSpace(CharSequence *seq, int idx);

// Checks if a character entry is a newline
int charSequenceIsNewline(CharSequence *seq, int idx);

// Adds a character to the sequence
// Returns 0 on success, -1 on failure
int charSequenceAddChar(CharSequence *seq, float *charData, int charSize, GlyphBox box);

#endif // SEGMENTER_H