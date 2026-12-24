/**
 * @file
 * @brief Creates models by type, and helpers for their names and paths.
 */
#include <stdlib.h>
#include <string.h>
#include "../../headers/core/ModelInterface.h"
#include <stdio.h>

// ============================================================================
// Model Factory Implementation
// ============================================================================

BaseModel* createModel(Arena *arena, ModelType type, int inputSize, int hiddenSize, int outputSize) {
    switch (type) {
        case MODEL_FEEDFORWARD:
            return createFeedForwardModel(arena, inputSize, hiddenSize, outputSize);
        case MODEL_HOG:
            return createHogModel(arena, inputSize, hiddenSize, outputSize);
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
        case MODEL_HOG: return "FeedForward + HOG";
        case MODEL_LINE: return "Line reader";
        default: return "Unknown";
    }
}

char* pathBeside(const char *modelPath, const char *name) {
    const char *slash = strrchr(modelPath, '/');
    size_t folder = slash ? (size_t)(slash - modelPath) + 1 : 0, length = strlen(name) + 1;
    char *path = malloc(folder + length);
    if (!path) return NULL;
    memcpy(path, modelPath, folder);
    memcpy(path + folder, name, length);
    return path;
}
