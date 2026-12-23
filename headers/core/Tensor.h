#ifndef TENSOR_H
#define TENSOR_H
#include "Arena.h"

typedef struct {
    int rows;
    int cols;
    float *data;
} Tensor;

Tensor* tensorAlloc(Arena *arena, int rows, int cols);
void tensorFillXavier(Tensor *t, int inSize);  // Xavier/He initialization
void tensorDot(Tensor *out, Tensor *a, Tensor *b); // out = a * b
void tensorDotAT(Tensor *out, Tensor *a, Tensor *b); // out = a^T * b
void tensorDotBT(Tensor *out, Tensor *a, Tensor *b); // out = a * b^T
void tensorAdd(Tensor *out, Tensor *a, Tensor *b); // out = a + b
void tensorAddBroadcastCol(Tensor *out, Tensor *a, Tensor *bias); // out = a + bias (bias: rows x 1, broadcast over columns)
float sigmoid(float x);
void tensorSigmoid(Tensor *out, Tensor *in);
void tensorSoftmax(Tensor *out, Tensor *in);
void tensorSoftmaxCols(Tensor *out, Tensor *in); // per-column softmax, for batched (rows x batch) inputs
void tensorReLU(Tensor *out, Tensor *in);

#endif