#ifndef TEST_UTILS_H
#define TEST_UTILS_H

#include "../core/ModelInterface.h"
#include "Dataset.h"
#include "../core/Arena.h"

// Training functions
// Trains on `train` and writes the model to `saveFile`. With `val`, keeps the weights that scored best
// on it, stops once it no longer improves, and returns that accuracy in percent.
// Without `val` it runs every pass and returns 0. Returns a negative value on failure.
float trainModel(BaseModel *model, Dataset *train, Dataset *val, Arena *scratch, const char *saveFile);

// Testing functions
void testRobustness(BaseModel *model, Dataset *ds, Arena *scratch);
void visualDemo(BaseModel *model, Dataset *ds, Arena *scratch);

// Benchmark functions
typedef struct {
    int hiddenSize;
    float learningRate;
    float avgScore;
    float stdDev;
} BenchmarkResult;

int runBenchmark(Dataset *ds, Arena *perm, Arena *scratch, int repetitions, ModelType modelType);

// Configuration management
void bestConfigPath(char *out, size_t size, int isDigits, int isStatic, ModelType modelType);
void loadBestConfig(const char *configFile);
void saveBestConfig(const char *configFile, int hiddenSize, float lr);

#endif // TEST_UTILS_H