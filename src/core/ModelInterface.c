#include "../../headers/core/ModelInterface.h"
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>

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

int readModelHeader(const char *filename, ModelHeader *header) {
    FILE *f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "Error: Could not open %s for reading header\n", filename);
        return -1;
    }
    
    if (fread(header, sizeof(ModelHeader), 1, f) != 1) {
        fprintf(stderr, "Error: Could not read model header from %s\n", filename);
        fclose(f);
        return -1;
    }
    
    fclose(f);
    
    // Validate magic number
    if (header->magic != MODEL_MAGIC) {
        // Could be an old-format file (version 1) without header
        // Return special code to indicate legacy format
        return 1;  // Legacy format detected
    }
    
    return 0;  // Success
}

const char* modelTypeName(ModelType type) {
    switch (type) {
        case MODEL_FEEDFORWARD: return "FeedForward";
        case MODEL_CNN: return "CNN";
        default: return "Unknown";
    }
}
