#ifndef _CLI_COMMON_H
#define _CLI_COMMON_H

#include "ArgParse.h"
#include "../dataset/Dataset.h"

// Character map and number of classes for --dataset
const char* charMapFor(const CommandArgs *args);

// Opens the dataset selected by --static / --data. Prints the reason and returns NULL on failure.
Dataset* openDataset(const CommandArgs *args);

// The part of ds to evaluate on (args->split). Returns ds itself when it has no such split
// (static data, custom images without held-out fonts), after saying so.
// Free the result with datasetFree() only if it differs from ds.
Dataset* openEvalSplit(const CommandArgs *args, Dataset *ds, const char **splitName);

// Loads --config, or the benchmark's best config for this dataset and model type
void loadConfigFor(const CommandArgs *args);

// Preprocessing the selected data goes through, as stored in model files
int preprocessFor(const CommandArgs *args);

// Opens args->modelFile and checks that it fits the selected dataset
BaseModel* openTrainedModel(const CommandArgs *args, Arena *perm);

#endif // _CLI_COMMON_H
