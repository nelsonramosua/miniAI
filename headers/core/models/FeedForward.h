#ifndef FEEDFORWARD_H
#define FEEDFORWARD_H

#include "../ModelInterface.h"
#include "../Arena.h"
#include "../Tensor.h"

// ============================================================================
// FeedForward (MLP) Model
// ============================================================================

// Layer structure for FeedForward network
typedef struct {
    Tensor *w;      // Weights [out x in]
    Tensor *b;      // Bias [out x 1]
    Tensor *z;      // Pre-activation cache
    Tensor *a;      // Post-activation cache
    Tensor *gradW;  // Accumulated weight gradients
    Tensor *gradB;  // Accumulated bias gradients
} FFLayer;

// FeedForward model structure
typedef struct {
    BaseModel base;     // Must be first for polymorphism
    FFLayer *layers;    // Array of layers
    int layerCount;     // Number of layers
    int hiddenSize;     // Hidden layer size (for serialization/info)
} FeedForwardModel;

// Create a FeedForward model with specified dimensions
// dims: array of layer sizes [input, hidden1, hidden2, ..., output]
// count: number of elements in dims
FeedForwardModel* ffCreate(Arena *arena, int *dims, int count);

// Convenience constructor matching the interface signature
// Creates a 2-layer network: input -> hidden -> output
BaseModel* createFeedForwardModel(Arena *arena, int inputSize, int hiddenSize, int outputSize);

// Batched gradient accumulation: processes a whole mini-batch as matrix-matrix
// multiplies instead of one matrix-vector multiply per sample. Overwrites (not +=)
// gradW/gradB with the batch's summed gradient, ready for modelUpdateWeights().
void ffAccumulateGradientsBatch(BaseModel *self, float **rawSamples, int *labels,
                                 int batchSize, float noiseLevel, Arena *scratch);

#endif // FEEDFORWARD_H
