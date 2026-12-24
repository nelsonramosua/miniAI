/**
 * @file
 * @brief Cuts the image of a phrase into characters, spaces and lines.
 */
#ifndef SEGMENTER_H
#define SEGMENTER_H

#include "ImageLoader.h"
#include "ImagePreprocess.h"
#include "Glyph.h"

// Token types for character sequence
#define SEG_TOKEN_CHAR    0  ///< Token type: a character
#define SEG_TOKEN_SPACE   1  ///< Token type: a space between words
#define SEG_TOKEN_NEWLINE 2  ///< Token type: the end of a line

/** A sequence of segmented characters from a phrase image. Free with freeCharSequence(). */
typedef struct {
    float **chars;          ///< Character data (each is targetSize x targetSize floats); NULL for spaces and newlines
    GlyphBox *boxes;        ///< Where each character was in the image (unset for spaces and newlines)
    unsigned char *types;   ///< Token type for each entry (SEG_TOKEN_CHAR, SPACE, NEWLINE)
    int count;              ///< Number of entries: characters, spaces and newlines
    int capacity;           ///< Allocated entries of each array
    int charSize;           ///< Values per character (targetSize x targetSize)
} CharSequence;

/** Configuration for phrase segmentation. */
typedef struct {
    int targetSize;         ///< Target grid size for each char (pex, 8 for 8x8, 16 for 16x16)
    float binarizeThreshold;///< UNUSED: Otsu is computed internally. Kept for ABI compatibility.
    int minCharWidth;       ///< UNUSED: filtering done by connected components. Kept for ABI.
    int spaceThreshold;     ///< Gaps wider than this, in pixels, are word spaces; 0 = worked out for each line
} SegmenterConfig;

/**
 * Default segmenter configuration. The width of a space is worked out for each line: the largest of 2 pixels,
 * 1.8 times the median gap and 14% of the line height.
 */
static inline SegmenterConfig defaultSegmenterConfig(int targetSize) {
    return (SegmenterConfig){
        .targetSize = targetSize,
        .binarizeThreshold = 0.5f,
        .minCharWidth = 3,
        .spaceThreshold = 0  // 0 = worked out for each line, see above
    };
}

/**
 * Segments a phrase image into individual characters.
 * @param img  Image, either polarity; stays with the caller.
 * @param cfg  Configuration.
 * @return The sequence, to free with freeCharSequence(), or NULL on failure or if nothing is found.
 */
CharSequence* segmentPhrase(RawImage *img, SegmenterConfig cfg);

/** Frees a CharSequence and all its character data. NULL is allowed. */
void freeCharSequence(CharSequence *seq);

/**
 * Adds a space marker to the sequence (NULL in the chars array, SEG_TOKEN_SPACE in types).
 * @return 0 on success, -1 on failure.
 */
int charSequenceAddSpace(CharSequence *seq);

/**
 * Adds a newline marker to the sequence (NULL in the chars array, SEG_TOKEN_NEWLINE in types).
 * @return 0 on success, -1 on failure.
 */
int charSequenceAddNewline(CharSequence *seq);

/** Checks if an entry is a space. 0 if idx is out of range. */
int charSequenceIsSpace(const CharSequence *seq, int idx);

/** Checks if an entry is a newline. 0 if idx is out of range. */
int charSequenceIsNewline(const CharSequence *seq, int idx);

/**
 * Adds a character to the sequence.
 * @param seq  Sequence.
 * @param charData  Its values, malloc'd. The sequence takes them over only on success.
 * @param charSize  How many there are.
 * @param box  Where it was in the image.
 * @return 0 on success, -1 on failure.
 */
int charSequenceAddChar(CharSequence *seq, float *charData, int charSize, GlyphBox box);

#endif // SEGMENTER_H