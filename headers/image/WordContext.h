#ifndef WORDCONTEXT_H
#define WORDCONTEXT_H

// Settles lookalikes such as l/I/1 and O/0 with the rest of the word: "PubIic" has a capital
// between small letters, "2O24" a letter between digits. Finds the most plausible sequence of
// small letters, capitals and digits, and favours the characters of each position's kind.
// probs is n x strlen(charMap), one row per glyph; starts[i] is 1 where a word begins.
void wordContextRescore(float *probs, const unsigned char *starts, int n, const char *charMap);

// The same for text without probabilities, only where the word leaves no doubt: "lll" is "III",
// "AP|" is "API", "CONTROlS" is "CONTROIS", a lone "l" is "1". Changes text in place; one byte per character.
void fixLookalikes(char *text);

#endif // WORDCONTEXT_H
