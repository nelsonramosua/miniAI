/**
 * @file
 * @brief What the commands share: opening datasets, splits, configurations and models.
 */
#ifndef _CLI_COMMON_H
#define _CLI_COMMON_H

#include "ArgParse.h"
#include "../dataset/Dataset.h"

/**
 * Character map for --dataset; its length is the number of classes.
 * @return CHARMAP_DIGITS for digits, CHARMAP_ALPHA for everything else.
 */
const char* charMapFor(const CommandArgs *args);

/**
 * Opens the dataset selected by --static / --data.
 * @return The dataset, to free with datasetFree(), or NULL after printing the reason.
 */
Dataset* openDataset(const CommandArgs *args);

/**
 * The part of `ds` to evaluate on (`args->split`).
 * @param args  Arguments.
 * @param ds  The whole dataset.
 * @param[out] splitName  Name of what is evaluated, for messages. Not to be freed.
 * @return A view, or `ds` itself for SPLIT_ALL and when it has no such split (static data, custom images
 *     without held-out fonts). For PNG data the missing split is reported; static data passes silently. Free
 *     the result with datasetFree() only if it differs from `ds`.
 */
Dataset* openEvalSplit(const CommandArgs *args, Dataset *ds, const char **splitName);

/** Loads --config, or the benchmark's best config for this dataset and model type, into g_trainConfig. */
void loadConfigFor(const CommandArgs *args);

/**
 * Preprocessing the selected data goes through, as stored in model files.
 * @return PREPROCESS_VERSION for PNG data, 0 for static data.
 */
int preprocessFor(const CommandArgs *args);

/**
 * Opens `args->modelFile` and checks that it fits the command and the selected dataset. For a line reader it
 * also loads the words and the language beside it, except to train it further.
 * @param args  Arguments.
 * @param perm  Arena that keeps the model.
 * @return The model, which lives in `perm`, or NULL after printing the reason.
 */
BaseModel* openTrainedModel(const CommandArgs *args, Arena *perm);

#endif // _CLI_COMMON_H
