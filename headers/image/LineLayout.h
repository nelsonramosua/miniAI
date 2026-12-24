/**
 * @file
 * @brief Tells lookalikes apart by their height and place on the line.
 */
#ifndef LINELAYOUT_H
#define LINELAYOUT_H

#include "Glyph.h"

/**
 * Reweights the network's probabilities by how well each character fits the baseline and letter heights that
 * explain the whole text line best.
 *
 * The network sees every glyph at the same size, so it cannot tell 'w' from 'W' or 'o' from 'O'. This uses
 * what normalization removed: how high each glyph reaches and where it sits. Without small letters in charMap
 * nothing changes.
 * @param[in,out] probs  n x strlen(charMap), one row per glyph, each row summing to 1; updated in place.
 * @param boxes  Where each glyph is.
 * @param n  Number of glyphs.
 * @param charMap  Character of each class.
 */
void lineLayoutRescore(float *probs, const GlyphBox *boxes, int n, const char *charMap);

#endif // LINELAYOUT_H
