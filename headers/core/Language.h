#ifndef LANGUAGE_H
#define LANGUAGE_H

#include "ModelInterface.h"

// How likely each character is after the ones before it, in English, Portuguese and code. It helps
// a line reader choose between readings that look alike: e or c, one word or two. It is optional.

// Loads a file made by tools/makeLanguage.py, replacing the one in use. Returns 0 on success.
int languageLoad(const char *path);
// Loads language.bin from the folder of a model file, if there is one.
void languageLoadBeside(const char *modelPath);
void languageFree(void);
int languageReady(void);
// Log probability of `c` after the `length` characters of `before`, one byte each.
float languageScore(const char *before, int length, char c);

// Like ctcRead(), but chooses the text that best fits both the image and the language. start gets the
// column where each character begins. Returns the number of characters, or -1 if out of memory.
int languageRead(const float *scores, const BaseModel *model, int columns, int *text, float *confidence, int *start);

#endif // LANGUAGE_H
