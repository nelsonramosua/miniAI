#ifndef TEST_UTILS_H
#define TEST_UTILS_H

#include "../core/ModelInterface.h"
#include "Dataset.h"
#include "../core/Arena.h"

// Training functions
void trainModel(BaseModel *model, Dataset *ds, Arena *scratch);

// Testing functions
void testPerfect(BaseModel *model, Dataset *ds, Arena *scratch);
void testRobustness(BaseModel *model, Dataset *ds, Arena *scratch);
void displayConfusionMatrix(BaseModel *model, Dataset *ds, Arena *scratch);
void visualDemo(BaseModel *model, Dataset *ds, Arena *scratch);

// Benchmark functions
typedef struct {
    int hiddenSize;
    float learningRate;
    float avgScore;
    float stdDev;
} BenchmarkResult;

void runBenchmark(Dataset *ds, Arena *perm, Arena *scratch, int repetitions, ModelType modelType);
BenchmarkResult runSingleExperiment(int hiddenSize, float lr, Dataset *ds, 
                                    Arena *perm, Arena *scratch, int repetitions,
                                    ModelType modelType);

// Configuration management
void loadBestConfig(const char *configFile);
void saveBestConfig(const char *configFile, int hiddenSize, float lr);

#endif // TEST_UTILS_H