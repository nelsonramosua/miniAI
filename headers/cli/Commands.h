/**
 * @file
 * @brief The commands of miniAI. Each returns the exit code of the program: 0 on success, 1 on failure.
 */
#ifndef _COMMANDS_H
#define _COMMANDS_H

#include "ArgParse.h"

/**
 * Trains a model, or a line reader with --lines, then measures it on validation fonts if there are any.
 * With --load and without --resume it only measures the stored model.
 * @return 0 on success, 1 on failure.
 */
int cmdTrain(const CommandArgs *args);
/**
 * Tests a model on one image (--image) or on a dataset.
 * @return 0 on success, 1 on failure.
 */
int cmdTest(const CommandArgs *args);
/**
 * Measures accuracy on the chosen fonts and the character error rate on labelled phrases. Line readers, and
 * --phrases, only do the phrases.
 * @return 0 on success, 1 on failure or if any phrase could not be read.
 */
int cmdEval(const CommandArgs *args);
/**
 * Searches for the best hidden size and learning rate, and saves them.
 * @return 0 on success, 1 on failure.
 */
int cmdBenchmark(const CommandArgs *args);
/**
 * Reads the text of an image, with a line reader or letter by letter.
 * @return 0 on success, 1 on failure.
 */
int cmdRecognize(const CommandArgs *args);

/**
 * Runs the command in `args->command`. An invalid one shows the help text.
 * @return The exit code: that of the command, 1 if it is invalid.
 */
int executeCommand(const CommandArgs *args);

#endif // _COMMANDS_H