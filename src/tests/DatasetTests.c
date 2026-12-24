// Splits by font, metrics and training with a validation set

#include "../../headers/tests/Tests.h"
#include "../../headers/tests/TestFramework.h"
#include "../../headers/core/Arena.h"
#include "../../headers/core/ModelInterface.h"
#include "../../headers/dataset/Dataset.h"
#include "../../headers/dataset/Metrics.h"
#include "../../headers/dataset/TestUtils.h"
#include "../../AIHeader.h"

int testDatasetSplit(void) {
    suiteBegin("Dataset split");

    EXPECT(datasetSplitForFile("Arial_3.png") == SPLIT_TRAIN,          "split: Arial is training");
    EXPECT(datasetSplitForFile("LiberationSans-Bold_9.png") == SPLIT_TRAIN, "split: Arial's lookalike is on the same side");
    EXPECT(datasetSplitForFile("Comic_Sans_MS_3.png") == SPLIT_VAL,    "split: Comic Sans is validation");
    EXPECT(datasetSplitForFile("comic_3.png") == SPLIT_VAL,            "split: ignores case");
    EXPECT(datasetSplitForFile("UbuntuMono-R_12.png") == SPLIT_TEST,   "split: Ubuntu Mono is test");
    EXPECT(datasetSplitForFile("val-Lobster_3.png") == SPLIT_VAL && datasetSplitForFile("test-Lobster_3.png") == SPLIT_TEST &&
           datasetSplitForFile("train-RobotoSlab_3.png") == SPLIT_TRAIN, "split: downloaded fonts name their split");
    EXPECT(datasetSplitForFile("5.png") == SPLIT_TRAIN,                "split: files without a font are training");

    float pixels[4][4] = {{0}, {1}, {2}, {3}};
    float *samples[4] = { pixels[0], pixels[1], pixels[2], pixels[3] };
    int labels[4] = { 0, 1, 0, 1 };
    unsigned char splits[4] = { SPLIT_TRAIN, SPLIT_VAL, SPLIT_TRAIN, SPLIT_TRAIN };
    Dataset ds = { .type = DATASET_PNG, .inputSize = 4, .outputSize = 2, .gridSize = 2, .name = "T", .charMap = "aA" };
    ds.png.samples = samples;
    ds.png.labels = labels;
    ds.png.splits = splits;
    ds.png.numSamples = 4;

    Dataset *train = datasetSplit(&ds, SPLIT_TRAIN);
    Dataset *val = datasetSplit(&ds, SPLIT_VAL);
    EXPECT(train && datasetGetNumSamples(train) == 3,                  "split view: training samples");
    EXPECT(val && datasetGetNumSamples(val) == 1 && datasetGetSample(val, 0) == samples[1] && datasetGetLabel(val, 0) == 1,
                                                                       "split view: keeps sample and label together");
    EXPECT(datasetSplit(&ds, SPLIT_TEST) == NULL,                      "split view: NULL when empty");

    // Metrics: every sample counts, and a==A when ignoring case
    Arena *perm = arenaInit(4 * MB), *scratch = arenaInit(4 * MB);
    BaseModel *m = createFeedForwardModel(perm, 4, 4, 2);
    Metrics metrics;
    EXPECT(metricsEvaluate(m, &ds, scratch, &metrics) == 0,            "metrics: evaluates");
    EXPECT(metrics.total == 4 && metrics.ignoreCase == 4,              "metrics: counts all samples, case-insensitive match");
    EXPECT(metrics.confusion[0] + metrics.confusion[1] == 2 &&
           metrics.confusion[0] + metrics.confusion[3] == metrics.exact, "metrics: confusion matrix is consistent");
    metricsFree(&metrics);
    datasetFree(train);
    datasetFree(val);
    arenaFree(scratch);
    arenaFree(perm);

    EXPECT(editDistance("HELLO", "HELLO", 0) == 0,                     "editDistance: equal");
    EXPECT(editDistance("kitten", "sitting", 0) == 3,                  "editDistance: kitten/sitting = 3");
    EXPECT(editDistance("", "abc", 0) == 3 && editDistance("abc", "", 0) == 3, "editDistance: empty strings");
    EXPECT(editDistance("Hello", "hELLO", 0) == 5 && editDistance("Hello", "hELLO", 1) == 0, "editDistance: ignore case");
    return g_failed;
}

// Training with validation must return the best checkpoint, not the last weights
int testTrainingCheckpoint(void) {
    suiteBegin("Training checkpoint");

    float a[4] = {1, 1, 0, 0}, b[4] = {0, 0, 1, 1};
    float *samples[4] = { a, b, a, b };
    int labels[4] = { 0, 1, 0, 1 };
    unsigned char splits[4] = { SPLIT_TRAIN, SPLIT_TRAIN, SPLIT_VAL, SPLIT_VAL };
    Dataset ds = { .type = DATASET_PNG, .inputSize = 4, .outputSize = 2, .gridSize = 2, .name = "T", .charMap = "ab" };
    ds.png.samples = samples;
    ds.png.labels = labels;
    ds.png.splits = splits;
    ds.png.numSamples = 4;
    Dataset *train = datasetSplit(&ds, SPLIT_TRAIN), *val = datasetSplit(&ds, SPLIT_VAL);

    TrainingConfig saved = g_trainConfig;
    g_trainConfig.learningRate = 0.05f;
    const char *file = "/tmp/miniAI_test_checkpoint.bin";
    Arena *perm = arenaInit(4 * MB), *scratch = arenaInit(4 * MB);
    BaseModel *m = createFeedForwardModel(perm, 4, 8, 2);
    float best = trainModel(m, train, val, scratch, file);
    Metrics metrics = {0};
    int ok = metricsEvaluate(m, val, scratch, &metrics) == 0;
    EXPECT(best == 100.0f,                                    "trainModel: learns a separable problem");
    EXPECT(ok && metricsExactPct(&metrics) == best,           "trainModel: model holds the best validation weights");
    metricsFree(&metrics);
    EXPECT(trainModel(m, train, NULL, scratch, "/no/such/dir/model.bin") < 0, "trainModel: fails when it cannot save");

    g_trainConfig = saved;
    remove(file);
    datasetFree(train);
    datasetFree(val);
    arenaFree(scratch);
    arenaFree(perm);
    return g_failed;
}
