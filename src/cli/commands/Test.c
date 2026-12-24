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

static int testSingleImage(const CommandArgs *args) {
    printf("Testing single image: %s\n\n", args->imageFile);

    // Create arenas
    Arena *perm = arenaInit(MODEL_ARENA);
    Arena *scratch = arenaInit(16 * MB);
    
    if (!perm || !scratch) {
        fprintf(stderr, "Error: Could not allocate memory\n");
        return 1;
    }
    
    const char *charMap = charMapFor(args);
    int outputSize = (int)strlen(charMap);
    int inputSize = args->gridSize * args->gridSize;
    BaseModel *model = openTrainedModel(args, perm);
    if (!model) {
        arenaFree(perm);
        arenaFree(scratch);
        return 1;
    }

    // Load and preprocess image
    printf("Loading image: %s\n", args->imageFile);
    RawImage *img = imageLoad(args->imageFile);
    
    if (!img) {
        fprintf(stderr, "Error: Could not load image\n");
        arenaFree(perm);
        arenaFree(scratch);
        return 1;
    }
    
    printf("Image size: %dx%d pixels, %d channels\n", img->width, img->height, img->channels);
    printf("Preprocessing to %dx%d grid...\n\n", args->gridSize, args->gridSize);
    
    PreprocessConfig cfg = {
        .targetSize = args->gridSize,
        .threshold = 0.5f,
        .invertColors = -1  // auto-detect; output is always ink = 1
    };
    
    float *processed = imagePreprocess(img, cfg);
    imageFree(img);
    
    if (!processed) {
        fprintf(stderr, "Error: Could not preprocess image\n");
        arenaFree(perm);
        arenaFree(scratch);
        return 1;
    }
    
    // Display preprocessed image
    printDigit(processed, args->gridSize);
    printf("\n");
    
    // Run prediction
    arenaReset(scratch);
    Tensor *input = tensorAlloc(scratch, inputSize, 1);
    float confidence = 0.0f;
    int prediction = -1;
    if (input) {
        memcpy(input->data, processed, (size_t)inputSize * sizeof(float));
        prediction = modelPredict(model, input, scratch, &confidence);
    }
    Tensor *output = prediction >= 0 ? modelForward(model, input, scratch) : NULL;
    Tensor *probs = tensorAlloc(scratch, outputSize, 1);
    if (!output || !probs) {
        fprintf(stderr, "Error: Prediction failed\n");
        free(processed);
        arenaFree(perm);
        arenaFree(scratch);
        return 1;
    }
    
    printf("=== PREDICTION ===\n");
    printf("Character: '%c'\n", charMap[prediction]);
    printf("Confidence: %.2f%%\n", confidence * 100);
    
    // Show alternative predictions
    tensorSoftmax(probs, output);
    
    // Find top 5 predictions
    printf("\nTop 5 predictions:\n");
    for (int rank = 0; rank < 5 && rank < outputSize; rank++) {
        int maxIdx = 0;
        for (int i = 1; i < outputSize; i++) {
            if (probs->data[i] > probs->data[maxIdx]) {
                maxIdx = i;
            }
        }
        
        printf("  %d. '%c' - %.2f%%\n", rank + 1, charMap[maxIdx], probs->data[maxIdx] * 100);
        probs->data[maxIdx] = -1; // Remove from consideration
    }
    
    // Cleanup
    free(processed);
    arenaFree(perm);
    arenaFree(scratch);
    
    return 0;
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
