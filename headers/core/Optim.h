/**
 * @file
 * @brief Optimizers: AdamW, and gradient descent with momentum.
 */
#ifndef OPTIM_H
#define OPTIM_H

#include "Layer.h"

/** Kinds of optimizer. */
typedef enum {
    OPTIM_ADAMW,   ///< adapts the step per weight
    OPTIM_SGD      ///< plain gradient descent with momentum
} OptimizerType;

/** An optimizer and its running averages, which live in an arena. */
typedef struct {
    OptimizerType type;  ///< Kind
    float weightDecay;   ///< decoupled: shrinks weights by lr * weightDecay per step
    float clipNorm;      ///< upper bound for the norm of the whole gradient, 0 = off
    float momentum;      ///< SGD: share of the last step that is kept
    float beta1, /**< AdamW: how slowly the mean of gradients changes */ beta2;  ///< AdamW: the same for squared gradients
    int step;            ///< Updates so far

    Param *params;       ///< What it trains; belongs to the model
    int numParams;       ///< Number of trainable tensors
    Tensor **m;          ///< running mean of gradients
    Tensor **v;          ///< running mean of squared gradients (AdamW)
} Optimizer;

/**
 * Prepares the running averages for `params`, which must stay valid.
 * @param[out] opt  Optimizer to fill in.
 * @param type  Kind.
 * @param params  Tensors to train.
 * @param numParams  How many there are.
 * @param arena  Keeps the averages.
 * @return 0 on success, -1 if the arena is full.
 */
int optimizerInit(Optimizer *opt, OptimizerType type, Param *params, int numParams, Arena *arena);

/**
 * One update from gradients summed over batchSize samples. Clears the gradients.
 * @param opt  Optimizer.
 * @param lr  Learning rate.
 * @param batchSize  The gradients are divided by this.
 */
void optimizerStep(Optimizer *opt, float lr, int batchSize);

/** "adamw" / "sgd", for messages and config files. */
const char* optimizerName(OptimizerType type);

/**
 * Finds the optimizer with a name given by optimizerName().
 * @param name  Name.
 * @param[out] type  Set only if the name is known.
 * @return 0 if the name is known, -1 otherwise.
 */
int optimizerFromName(const char *name, OptimizerType *type);

#endif // OPTIM_H
