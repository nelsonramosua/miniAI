/**
 * @file
 * @brief The layers of the fully connected network.
 */
#include "../../../headers/core/models/Sequential.h"
#include "../../../headers/image/HOG.h"
#include <math.h>
#include <stdio.h>

BaseModel* createFeedForwardModel(Arena *arena, int inputSize, int hiddenSize, int outputSize) {
    LayerSpec specs[] = {
        { LAYER_DENSE, { inputSize, hiddenSize } },
        { LAYER_RELU,  { hiddenSize } },
        { LAYER_DENSE, { hiddenSize, outputSize } },
    };
    return sequentialCreate(arena, MODEL_FEEDFORWARD, specs, 3);
}

BaseModel* createHogModel(Arena *arena, int inputSize, int hiddenSize, int outputSize) {
    int side = (int)lroundf(sqrtf((float)inputSize));
    if (side * side != inputSize || side < 4) {
        fprintf(stderr, "Error: HOG needs a square image of at least 4x4\n");
        return NULL;
    }
    HOGConfig hog = defaultHOGConfig();
    int features = hogFeatureSize(side, side, hog);
    LayerSpec specs[] = {
        { LAYER_HOG,   { side, hog.cellSize, hog.blockSize, hog.numBins } },
        { LAYER_DENSE, { features, hiddenSize } },
        { LAYER_RELU,  { hiddenSize } },
        { LAYER_DENSE, { hiddenSize, outputSize } },
    };
    return sequentialCreate(arena, MODEL_HOG, specs, 4);
}
