/**
 * @file
 * @brief The layers of the fully connected network.
 */
#include "../../../headers/core/models/Sequential.h"

BaseModel* createFeedForwardModel(Arena *arena, int inputSize, int hiddenSize, int outputSize) {
    LayerSpec specs[] = {
        { LAYER_DENSE, { inputSize, hiddenSize } },
        { LAYER_RELU,  { hiddenSize } },
        { LAYER_DENSE, { hiddenSize, outputSize } },
    };
    return sequentialCreate(arena, MODEL_FEEDFORWARD, specs, 3);
}
