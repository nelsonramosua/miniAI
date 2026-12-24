/**
 * @file
 * @brief Connectionist temporal classification (CTC).
 *
 * It teaches a network to read a line from its text alone, without saying where each character is. The
 * network gives, for every column, a score per class; the last class is "blank" (nothing new here). Repeats
 * merge unless a blank separates them.
 */
#ifndef CTC_H
#define CTC_H

#include "Arena.h"

/**
 * Loss of a line of text, and its gradient.
 * @param scores  Scores [classes x columns].
 * @param classes  Number of classes, with the blank.
 * @param columns  Number of columns.
 * @param text  Class of each character.
 * @param length  Number of characters.
 * @param[out] grad  d loss / d scores [classes x columns].
 * @param scratch  Working memory, given back at the end unless it fills up.
 * @return The loss, or -1 if the text does not fit in the columns or scratch is full.
 */
float ctcLoss(const float *scores, int classes, int columns, const int *text, int length,
              float *grad, Arena *scratch);

/**
 * Reads the most likely class of each column.
 * @param scores  Scores [classes x columns].
 * @param classes  Number of classes, with the blank.
 * @param columns  Number of columns.
 * @param[out] text  Class of each character; needs room for `columns` entries.
 * @param[out] confidence  Highest probability of each character, from 0 to 1; needs the same room. May be
 *     NULL.
 * @return The number of characters.
 */
int ctcRead(const float *scores, int classes, int columns, int *text, float *confidence);

#endif // CTC_H
