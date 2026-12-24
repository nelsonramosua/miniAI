/**
 * @file
 * @brief Language model: how likely each character is after the ones before it, in English, Portuguese and
 * code.
 *
 * It helps a line reader choose between readings that look alike: e or c, one word or two. It is optional.
 * There is one model for the whole program.
 */
#ifndef LANGUAGE_H
#define LANGUAGE_H

#include "ModelInterface.h"

/**
 * Loads a file made by tools/makeLanguage.py, replacing the one in use.
 * @return 0 on success, -1 on failure; the one in use then stays.
 */
int languageLoad(const char *path);
/** Loads language.bin from the folder of a model file, if there is one. */
void languageLoadBeside(const char *modelPath);
/** Frees the language in use. Reading then goes by the image alone. */
void languageFree(void);
/** Whether a language is loaded. */
int languageReady(void);
/**
 * Log probability of `c` after the `length` characters of `before`, one byte each.
 * @return The log probability, or 0 if no language is loaded.
 */
float languageScore(const char *before, int length, char c);

/**
 * Reads a line like ctcRead(), but chooses the text that best fits both the image and the language. All three
 * outputs need room for `columns` entries and, unlike in ctcRead(), none may be NULL.
 * @param scores  Scores [classes x columns].
 * @param model  Gives the character of each class.
 * @param columns  Number of columns.
 * @param[out] text  Class of each character.
 * @param[out] confidence  Highest probability of each character, from 0 to 1.
 * @param[out] start  Column where each character begins.
 * @return The number of characters, or -1 if out of memory.
 */
int languageRead(const float *scores, const BaseModel *model, int columns, int *text, float *confidence, int *start);

#endif // LANGUAGE_H
