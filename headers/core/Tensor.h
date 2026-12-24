/**
 * @file
 * @brief Matrices of floats and the operations on them.
 *
 * When shapes do not match, these functions print an error and leave `out` as it was. `out` always belongs to
 * the caller and must have the right shape already.
 */
#ifndef TENSOR_H
#define TENSOR_H
#include "Arena.h"

/** A matrix, stored row by row: element (r, c) is `data[r * cols + c]`. */
typedef struct {
    int rows;     ///< Number of rows
    int cols;     ///< Number of columns
    float *data;  ///< rows * cols values
} Tensor;

/**
 * Allocates a tensor of zeros.
 * @return The tensor, which belongs to the arena, or NULL with a message if a side is not positive, the size
 *     overflows or the arena is full.
 */
Tensor* tensorAlloc(Arena *arena, int rows, int cols);
/**
 * Random initial weights, uniform between -sqrt(2 / inSize) and +sqrt(2 / inSize). Close to He
 * initialization, with a third of its variance.
 * @param t  Weights to fill.
 * @param inSize  Inputs of each neuron.
 */
void tensorFillXavier(Tensor *t, int inSize);  // Xavier/He initialization
/** Matrix product: out = a * b. */
void tensorDot(Tensor *out, Tensor *a, Tensor *b); // out = a * b
/**
 * Product with the first matrix transposed: out = a^T * b (a: n x m, b: n x p, out: m x p).
 * Used to propagate error backward through a layer without materializing W^T.
 */
void tensorDotAT(Tensor *out, Tensor *a, Tensor *b); // out = a^T * b
/**
 * Product with the second matrix transposed: out = a * b^T (a: m x n, b: p x n, out: m x p).
 * Used to accumulate weight gradients (delta * prevActivation^T) over a batch.
 */
void tensorDotBT(Tensor *out, Tensor *a, Tensor *b); // out = a * b^T
/** Sum of two tensors of the same shape: out = a + b. */
void tensorAdd(Tensor *out, Tensor *a, Tensor *b); // out = a + b
/** Sum out = a + bias, broadcasting bias (rows x 1) across every column of a (rows x cols). */
void tensorAddBroadcastCol(Tensor *out, Tensor *a, Tensor *bias); // out = a + bias (bias: rows x 1, broadcast over columns)
/** Sigmoid of x, between 0 and 1. */
float sigmoid(float x);
/** Writes the sigmoid of every value of `in` to `out`. */
void tensorSigmoid(Tensor *out, Tensor *in);
/** Turns a column of scores [n x 1] into probabilities that sum to 1. */
void tensorSoftmax(Tensor *out, Tensor *in);
/**
 * Per-column softmax, for batched (rows x batch) inputs: each column of `in` is an independent distribution.
 */
void tensorSoftmaxCols(Tensor *out, Tensor *in); // per-column softmax, for batched (rows x batch) inputs
/** Writes every value of `in` to `out`, with 0 in place of negative ones. */
void tensorReLU(Tensor *out, Tensor *in);

#endif