#ifndef WORDS_H
#define WORDS_H

#include "ModelInterface.h"

// A list of known words, used to settle words that a line reader is unsure of. It is optional:
// without a list, nothing changes.

// Loads a text file with one UTF-8 word per line, replacing the list in use. Returns the number of words, or -1.
int wordsLoad(const char *path);
// Loads words.txt from the folder of a model file, if there is one.
void wordsLoadBeside(const char *modelPath);
void wordsFree(void);
// Whether a word of `length` characters, one byte each, is on the list; upper and lower case are the same.
int wordsKnow(const char *word, int length);

// Replaces words that are not on the list by ones that are, if they are at most two letters
// away and fit the scores (classes x columns) nearly as well. text and sure (one confidence per
// character) are malloc'd and may be replaced. start, if not NULL, is the column where each character
// begins; otherwise the text must be as ctcRead() gives it. Returns 0 on success; on failure they are unchanged.
int wordsRepair(const float *scores, const BaseModel *model, int columns, char **text, float **sure, const int *starts);

#endif // WORDS_H
