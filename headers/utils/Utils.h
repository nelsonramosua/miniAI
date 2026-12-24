/**
 * @file
 * @brief Small helpers: showing a grid and shuffling.
 */
#ifndef UTILS_H
#define UTILS_H

/** Prints a gridSide x gridSide grid, with "##" where a value is above 0.5. */
void printDigit(const float *data, const int gridSide);
/** Puts the n values of an array in random order, with rand(). */
void shuffle(int *array, int n);

#endif // UTILS_H