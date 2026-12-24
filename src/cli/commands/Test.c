/**
 * @file
 * @brief The test command: one image, or a whole dataset.
 */
#include "../../../headers/cli/Commands.h"
#include "../../../headers/cli/Common.h"
#include "../../../headers/dataset/Metrics.h"
#include "../../../headers/dataset/TestUtils.h"
#include "../../../headers/core/ModelInterface.h"
#include "../../../headers/utils/Utils.h"
#include "../../../headers/image/ImageLoader.h"
#include "../../../headers/image/ImagePreprocess.h"
#include "../../../AIHeader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * Shows how the network sees one image and its five best guesses.
 * @return 0 on success, 1 on failure.
 */
static int testSingleImage(const CommandArgs *args);
/**
 * Measures accuracy on the chosen fonts, then robustness to noise, and shows one example.
 * @return 0 on success, 1 on failure.
 */
static int testDataset(const CommandArgs *args);

int cmdTest(const CommandArgs *args) {
    printf("=== TESTING MODE ===\n\n");
    
    if (!args->modelFile) {
        fprintf(stderr, "Error: test command requires --model option\n");
        return 1;
    }
    
    // If image provided, test single image
    if (args->imageFile) {
        return testSingleImage(args);
    }
    
    // Otherwise, test on dataset
    return testDataset(args);
}

/** Loads an image as the network takes it. @return The grid, to free(), or NULL with a message. */
static float* loadGrid(const char *file, int gridSize) {
    printf("Loading image: %s\n", file);
    RawImage *img = imageLoad(file);
    if (!img) { fprintf(stderr, "Error: Could not load image\n"); return NULL; }
    printf("Image size: %dx%d pixels, %d channels\n", img->width, img->height, img->channels);
    printf("Preprocessing to %dx%d grid...\n\n", gridSize, gridSize);
    PreprocessConfig cfg = {
        .targetSize = gridSize,
        .threshold = 0.5f,
        .invertColors = -1  // auto-detect; output is always ink = 1
    };
    float *grid = imagePreprocess(img, cfg);
    imageFree(img);
    if (!grid) fprintf(stderr, "Error: Could not preprocess image\n");
    return grid;
}

/** Prints the five likeliest characters. Changes `probs`. */
static void printLikeliest(Tensor *probs, int classes, const char *charMap) {
    printf("\nTop 5 predictions:\n");
    for (int rank = 0; rank < 5 && rank < classes; rank++) {
        int best = 0;
        for (int i = 1; i < classes; i++) if (probs->data[i] > probs->data[best]) best = i;
        printf("  %d. '%c' - %.2f%%\n", rank + 1, charMap[best], probs->data[best] * 100);
        probs->data[best] = -1;   // not again
    }
}

/** Says which character a grid is. @return 0, or 1 with a message. */
static int classifyGrid(BaseModel *model, const float *grid, int inputSize, const char *charMap, Arena *scratch) {
    int classes = (int)strlen(charMap), prediction = -1;
    float confidence = 0.0f;
    Tensor *input = tensorAlloc(scratch, inputSize, 1);
    if (input) {
        memcpy(input->data, grid, (size_t)inputSize * sizeof(float));
        prediction = modelPredict(model, input, scratch, &confidence);
    }
    Tensor *output = prediction >= 0 ? modelForward(model, input, scratch) : NULL;
    Tensor *probs = tensorAlloc(scratch, classes, 1);
    if (!output || !probs) { fprintf(stderr, "Error: Prediction failed\n"); return 1; }
    printf("=== PREDICTION ===\n");
    printf("Character: '%c'\n", charMap[prediction]);
    printf("Confidence: %.2f%%\n", confidence * 100);
    tensorSoftmax(probs, output);
    printLikeliest(probs, classes, charMap);
    return 0;
}

static int testSingleImage(const CommandArgs *args) {
    printf("Testing single image: %s\n\n", args->imageFile);
    Arena *perm = arenaInit(MODEL_ARENA), *scratch = arenaInit(16 * MB);
    int failed = 1;
    if (!perm || !scratch) fprintf(stderr, "Error: Could not allocate memory\n");
    else {
        BaseModel *model = openTrainedModel(args, perm);
        float *grid = model ? loadGrid(args->imageFile, args->gridSize) : NULL;
        if (grid) {
            printDigit(grid, args->gridSize);
            printf("\n");
            failed = classifyGrid(model, grid, args->gridSize * args->gridSize, charMapFor(args), scratch);
        }
        free(grid);
    }
    arenaFree(perm);
    arenaFree(scratch);
    return failed;
}

static int testDataset(const CommandArgs *args) {
    Arena *perm = arenaInit(MODEL_ARENA);
    Arena *scratch = arenaInit(16 * MB);
    Dataset *ds = NULL, *view = NULL;
    int result = 1;
    if (!perm || !scratch) { fprintf(stderr, "Error: Could not allocate memory\n"); goto cleanup; }

    ds = openDataset(args);
    if (!ds) goto cleanup;
    BaseModel *model = openTrainedModel(args, perm);
    if (!model) goto cleanup;

    const char *splitName;
    view = openEvalSplit(args, ds, &splitName);
    Metrics m;
    if (metricsEvaluate(model, view, scratch, &m) != 0) goto cleanup;
    metricsPrint(&m, ds->charMap, splitName);
    metricsFree(&m);
    testRobustness(model, view, scratch);
    visualDemo(model, view, scratch);

    printf("\nTesting complete!\n");
    result = 0;

cleanup:
    if (view && view != ds) datasetFree(view);
    datasetFree(ds);
    arenaFree(perm);
    arenaFree(scratch);
    return result;
}
