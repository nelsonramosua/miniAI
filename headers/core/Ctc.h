#ifndef CTC_H
#define CTC_H

#include "Arena.h"

// Connectionist temporal classification: teaches a network to read a line from its text alone,
// without saying where each character is. The network gives, for every column, a score per class;
// the last class is "blank" (nothing new here). Repeats merge unless a blank separates them.

// scores and grad are [classes x columns]. Writes d loss / d scores to grad.
// Returns the loss, or -1 if the text does not fit in the columns or scratch is full.
float ctcLoss(const float *scores, int classes, int columns, const int *text, int length,
              float *grad, Arena *scratch);

// Reads the most likely class of each column. text needs room for `columns` entries and
// confidence, unless NULL, too. Returns the number of characters.
int ctcRead(const float *scores, int classes, int columns, int *text, float *confidence);

#endif // CTC_H
