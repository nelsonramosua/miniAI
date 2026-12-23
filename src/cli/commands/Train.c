#include "../../../headers/cli/Commands.h"
#include "../../../headers/cli/Common.h"
#include "../../../headers/dataset/TestUtils.h"
#include "../../../headers/dataset/Metrics.h"
#include "../../../headers/core/Optim.h"
#include "../../../AIHeader.h"
#include <stdio.h>

int cmdTrain(const CommandArgs *args) {
    printf("=== TRAINING MODE ===\n\n");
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
