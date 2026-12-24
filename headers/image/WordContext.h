/**
 * @file
 * @brief Settles lookalikes such as l/I/1 and O/0 with the rest of the word.
 */
#ifndef WORDCONTEXT_H
#define WORDCONTEXT_H

/**
 * Settles lookalikes such as l/I/1 and O/0 with the rest of the word: "PubIic" has a capital between small
 * letters, "2O24" a letter between digits. Finds the most plausible sequence of small letters, capitals and
 * digits, and favours the characters of each position's kind.
 * @param[in,out] probs  n x strlen(charMap), one row per glyph. The other kinds become 0 and each row sums to
 *     1 again.
 * @param starts  starts[i] is 1 where a word begins.
 * @param n  Number of glyphs.
 * @param charMap  Character of each class.
 */
void wordContextRescore(float *probs, const unsigned char *starts, int n, const char *charMap);

/**
 * The same for text without probabilities, only where the word leaves no doubt: "lll" is "III", "AP|" is
 * "API", "CONTROlS" is "CONTROIS", a lone "l" is "1".
 * @param[in,out] text  Changed in place; one byte per character.
 */
void fixLookalikes(char *text);

#endif // WORDCONTEXT_H
