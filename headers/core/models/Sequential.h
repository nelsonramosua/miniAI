/**
 * @file
 * @brief Models made of a chain of layers. Every model is one of these; FeedForward.c, CNN.c and LineReader.c
 * only choose the layers.
 */
#ifndef SEQUENTIAL_H
#define SEQUENTIAL_H

#include "../ModelInterface.h"
#include "../Layer.h"
#include "../Optim.h"

/** Most layers a model can have. */
#define SEQ_MAX_LAYERS 24

/**
 * A chain of layers ending in one score per class. Every model is one of these; FeedForward.c, CNN.c and
 * LineReader.c only choose the layers.
 */
typedef struct {
    BaseModel base;          ///< Must be first for polymorphism
    Layer layers[SEQ_MAX_LAYERS];  ///< The layers, first to last
    int numLayers;           ///< How many are in use
    Param params[2 * SEQ_MAX_LAYERS];   ///< all trainable tensors, in layer order
    int numParams;           ///< How many are in use
    Optimizer optimizer;     ///< Trains `params`
} SequentialModel;

/**
 * Builds a model from layer specs, with new weights. Each layer's input must match the previous output. The
 * optimizer is the one in g_trainConfig.
 * @param arena  Keeps the model.
 * @param type  Kind of model, for display.
 * @param specs  Layers, first to last.
 * @param count  How many there are, 1 to SEQ_MAX_LAYERS.
 * @return The model, or NULL on invalid or mismatched layers or a full arena, with a message, and on a wrong
 *     `count`, without one.
 */
BaseModel* sequentialCreate(Arena *arena, ModelType type, const LayerSpec *specs, int count);

/**
 * Runs all the layers. For models whose input size varies, and for batches.
 * @param m  Model.
 * @param in  One sample per row [batch x inputSize].
 * @param scratch  Keeps the output and what sequentialBackward() needs.
 * @param training  1 to apply dropout.
 * @return The last layer's output, scores [batch x classes], or NULL if scratch is full.
 */
Tensor* sequentialForward(SequentialModel *m, Tensor *in, Arena *scratch, int training);

/**
 * Adds the gradients of the last sequentialForward(), whose scratch must not have been reset.
 * @param m  Model.
 * @param dOut  d loss / d output, same shape as the output.
 * @param scratch  Working memory.
 * @return 0 on success, -1 if scratch is full.
 */
int sequentialBackward(SequentialModel *m, Tensor *dOut, Arena *scratch);

#endif // SEQUENTIAL_H
