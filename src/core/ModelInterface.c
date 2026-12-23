#include "../../headers/core/ModelInterface.h"
#include <stdio.h>

// ============================================================================
// Model Factory Implementation
// ============================================================================

BaseModel* createModel(Arena *arena, ModelType type, int inputSize, int hiddenSize, int outputSize) {
    switch (type) {
        case MODEL_FEEDFORWARD:
            return createFeedForwardModel(arena, inputSize, hiddenSize, outputSize);
        case MODEL_CNN:
            return createCNNModel(arena, inputSize, outputSize);
        default:
            fprintf(stderr, "Error: Unknown model type %d\n", type);
            return NULL;
    }
}

// ============================================================================
// Utility Functions
// ============================================================================

const char* modelTypeName(ModelType type) {
    switch (type) {
        case MODEL_FEEDFORWARD: return "FeedForward";
        case MODEL_CNN: return "CNN";
        case MODEL_LINE: return "Line reader";
        default: return "Unknown";
    }
}
