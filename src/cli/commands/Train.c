/**
 * @file
 * @brief The train command, for networks that read letters and for line readers.
 */
#include "../../../headers/cli/Commands.h"
#include "../../../headers/cli/Common.h"
#include "../../../headers/dataset/TestUtils.h"
#include "../../../headers/dataset/Metrics.h"
#include "../../../headers/core/Optim.h"
#include "../../../headers/dataset/LineDataset.h"
#include "../../../AIHeader.h"
#include <stdio.h>

/**
 * Trains a line reader on the lines in `args->linesFolder`, from new weights or, with --resume, from a stored
 * model.
 * @return 0 on success, 1 on failure.
 */
static int trainLines(const CommandArgs *args) {
    Arena *perm = arenaInit(MODEL_ARENA);
    if (!perm) return 1;
    if (args->optimizer >= 0) g_trainConfig.optimizer = args->optimizer;
    BaseModel *model = args->resumeModel ? openTrainedModel(args, perm) : createLineReader(perm);
    float cer = -1.0f;
    if (model && model->type != MODEL_LINE) fprintf(stderr, "Error: %s is not a line reader\n", args->modelFile);
    else if (model) {
        modelPrintSummary(model);
        cer = trainLineReader(model, args->linesFolder, args->passes > 0 ? args->passes : LINE_PASSES, args->modelFile, args->resumeModel);
    }
    if (cer >= 0.0f) printf("\nBest validation CER: %.2f%%, in %s\n", cer, args->modelFile);
    arenaFree(perm);
    return cer < 0.0f;
}

int cmdTrain(const CommandArgs *args) {
    printf("=== TRAINING MODE ===\n\n");
    if (args->linesFolder) return trainLines(args);
    Arena *perm = arenaInit(MODEL_ARENA);
    Arena *scratch = arenaInit(16 * MB);
    Dataset *ds = NULL, *train = NULL, *val = NULL;
    int result = 1;
    if (!perm || !scratch) { fprintf(stderr, "Error: Could not allocate memory\n"); goto cleanup; }

    ds = openDataset(args);
    if (!ds) goto cleanup;

    // Fonts held out for validation and test never reach the training loop
    train = datasetSplit(ds, SPLIT_TRAIN);
    val = datasetSplit(ds, SPLIT_VAL);
    if (val && train) {
        printf("Split by font: %d training, %d validation images (test fonts left out)\n",
               datasetGetNumSamples(train), datasetGetNumSamples(val));
    } else if (!ds->isStatic) {
        printf("Note: no held-out fonts in this dataset, training on every image without validation.\n");
    }

    loadConfigFor(args);
    if (args->optimizer >= 0) g_trainConfig.optimizer = args->optimizer;
    BaseModel *model;
    if (args->resumeModel || args->loadModel) {
        model = openTrainedModel(args, perm);
    } else {
        model = createModel(perm, args->modelType, ds->inputSize, g_trainConfig.hiddenSize, ds->outputSize);
        if (model) {
            model->preprocess = preprocessFor(args);
            snprintf(model->charMap, sizeof(model->charMap), "%s", ds->charMap);
        } else {
            fprintf(stderr, "Error: Could not create model\n");
        }
    }
    if (!model) goto cleanup;

    modelPrintSummary(model);
    printf("Optimizer: %s, learning rate %.4f, weight decay %.4f\n\n",
           optimizerName((OptimizerType)g_trainConfig.optimizer), g_trainConfig.learningRate, WEIGHT_DECAY);

    if (!args->loadModel || args->resumeModel) {
        Dataset *trainOn = (val && train) ? train : ds;
        if (trainModel(model, trainOn, trainOn == train ? val : NULL, scratch, args->modelFile) < 0) goto cleanup;
    }

    Dataset *evalOn = val ? val : ds;
    Metrics m;
    if (metricsEvaluate(model, evalOn, scratch, &m) != 0) goto cleanup;
    metricsPrint(&m, ds->charMap, val ? "VALIDATION (fonts never trained on)" : "TRAINING SAMPLES");
    metricsFree(&m);
    testRobustness(model, evalOn, scratch);
    visualDemo(model, evalOn, scratch);

    printf("\nTraining complete!\n");
    result = 0;

cleanup:
    datasetFree(train);
    datasetFree(val);
    datasetFree(ds);
    arenaFree(perm);
    arenaFree(scratch);
    return result;
}
