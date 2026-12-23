#ifndef SEQUENTIAL_H
#define SEQUENTIAL_H

#include "../ModelInterface.h"
#include "../Layer.h"
#include "../Optim.h"

#define SEQ_MAX_LAYERS 24

// A chain of layers ending in one score per class. Every model is one of these;
// FeedForward.c and CNN.c only choose the layers.
typedef struct {
    BaseModel base;          // Must be first for polymorphism
    Layer layers[SEQ_MAX_LAYERS];
    int numLayers;
    Param params[2 * SEQ_MAX_LAYERS];   // all trainable tensors, in layer order
    int numParams;
    Optimizer optimizer;
} SequentialModel;

// Builds a model from layer specs. Each layer's input must match the previous output.
// Returns NULL, with a message, on mismatched layers or a full arena.
BaseModel* sequentialCreate(Arena *arena, ModelType type, const LayerSpec *specs, int count);

#endif // SEQUENTIAL_H
