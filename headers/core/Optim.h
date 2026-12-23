#ifndef OPTIM_H
#define OPTIM_H

#include "Layer.h"

typedef enum {
    OPTIM_ADAMW,   // adapts the step per weight
    OPTIM_SGD      // plain gradient descent with momentum
} OptimizerType;

typedef struct {
    OptimizerType type;
    float weightDecay;   // decoupled: shrinks weights by lr * weightDecay per step
    float clipNorm;      // upper bound for the norm of the whole gradient, 0 = off
    float momentum;      // SGD
    float beta1, beta2;  // AdamW
    int step;

    Param *params;
    int numParams;
    Tensor **m;          // running mean of gradients
    Tensor **v;          // running mean of squared gradients (AdamW)
} Optimizer;

// Prepares the running averages for `params`, which must stay valid. Returns 0 on success.
int optimizerInit(Optimizer *opt, OptimizerType type, Param *params, int numParams, Arena *arena);

// One update from gradients summed over batchSize samples. Clears the gradients.
void optimizerStep(Optimizer *opt, float lr, int batchSize);

// "adamw" / "sgd", for messages and config files
const char* optimizerName(OptimizerType type);

// Returns 0 and sets *type if the name is known
int optimizerFromName(const char *name, OptimizerType *type);

#endif // OPTIM_H
