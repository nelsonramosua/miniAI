/**
 * @file
 * @brief A list of known words, used to settle words that a line reader is unsure of.
 *
 * It is optional: without a list, nothing changes. There is one list for the whole program.
 */
#ifndef WORDS_H
#define WORDS_H

#include "ModelInterface.h"

/**
 * Loads a text file with one UTF-8 word per line, replacing the list in use.
 * @return The number of words, or -1 on failure; the list in use then stays.
 */
int wordsLoad(const char *path);
/** Loads words.txt from the folder of a model file, if there is one. */
void wordsLoadBeside(const char *modelPath);
/** Frees the list in use. */
void wordsFree(void);
/**
 * Whether a word of `length` characters, one byte each, is on the list; upper and lower case are the same.
 * @return 1 if it is, 0 if not or if there is no list.
 */
int wordsKnow(const char *word, int length);

/**
 * Replaces words that are not on the list by ones that are, if they are at most two letters away and fit the
 * scores nearly as well. A digit drawn like a letter becomes that letter if this spells a listed word.
 * @param scores  Scores (classes x columns).
 * @param model  Gives the character of each class.
 * @param columns  Number of columns.
 * @param[in,out] text  Text to repair, malloc'd; may be replaced.
 * @param[in,out] sure  One confidence per character, malloc'd; may be replaced.
 * @param starts  If not NULL, the column where each character begins; otherwise the text must be as ctcRead()
 *     gives it.
 * @return 0 on success, -1 if out of memory; on failure `text` and `sure` are unchanged.
 */
int wordsRepair(const float *scores, const BaseModel *model, int columns, char **text, float **sure, const int *starts);

#endif // WORDS_H
