/**
 * @file
 * @brief Training, testing and benchmarking of networks that read letters, and the benchmark's saved
 * configurations.
 */
#ifndef TEST_UTILS_H
#define TEST_UTILS_H

#include "../core/ModelInterface.h"
#include "Dataset.h"
#include "../core/Arena.h"

/**
 * Trains on `train` and writes the model to `saveFile`. With `val`, keeps the weights that scored best on it,
 * stops once it no longer improves, and returns that accuracy in percent. Without `val` it runs every pass
 * and returns 0. Learning rate and verbosity come from g_trainConfig.
 * @param model  Model; ends with the weights that were saved.
 * @param train  Training data.
 * @param val  Validation data, or NULL.
 * @param scratch  Working memory.
 * @param saveFile  Model file; its folder is created if needed.
 * @return Accuracy in percent or 0, as above; a negative value on failure.
 */
float trainModel(BaseModel *model, Dataset *train, Dataset *val, Arena *scratch, const char *saveFile);

/** Prints the accuracy on STRESS_TRIALS random samples with noise. */
void testRobustness(BaseModel *model, Dataset *ds, Arena *scratch);
/** Shows a random sample with some noise, and what the model takes it for. */
void visualDemo(BaseModel *model, Dataset *ds, Arena *scratch);

/** Outcome of one benchmark setting. */
typedef struct {
    int hiddenSize;      ///< Hidden neurons tried
    float learningRate;  ///< Learning rate tried
    float avgScore;      ///< Mean score of the repetitions, in percent
    float stdDev;        ///< Their standard deviation
} BenchmarkResult;

/**
 * Tries hidden sizes and learning rates, prints the results and saves the best. The user's trained model is
 * not touched.
 * @param ds  Dataset; its validation fonts give the score if it has any, robustness to noise otherwise.
 * @param perm  Arena for the models; reset for each one.
 * @param scratch  Working memory.
 * @param repetitions  Models trained per setting, at least 1.
 * @param modelType  Kind of model.
 * @return 0 on success, 1 on failure.
 */
int runBenchmark(Dataset *ds, Arena *perm, Arena *scratch, int repetitions, ModelType modelType);

/**
 * Path where the benchmark keeps its best configuration for a kind of data and model.
 * @param[out] out  The path.
 * @param size  Room in `out`, in bytes.
 * @param isDigits,isStatic  Which dataset.
 * @param modelType  Kind of model.
 */
void bestConfigPath(char *out, size_t size, int isDigits, int isStatic, ModelType modelType);
/**
 * Reads hidden size, learning rate and optimizer into g_trainConfig. A missing file changes nothing; a wrong
 * one gives a warning.
 */
void loadBestConfig(const char *configFile);
/** Writes a configuration, with the optimizer in g_trainConfig. A failure only gives a warning. */
void saveBestConfig(const char *configFile, int hiddenSize, float lr);

#endif // TEST_UTILS_H