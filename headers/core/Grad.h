/**
 * @file
 * @brief Derivatives of the activation functions.
 */
#ifndef GRAD_H
#define GRAD_H
#include "Tensor.h"

/** Derivative of the sigmoid at `x`, the value before activation. */
float sigmoidDerivative(float x);
/** Writes sigmoidDerivative() of every value of `in` to `out`, which has the same shape. */
void tensorSigmoidPrime(Tensor *out, Tensor *in);
/**
 * Gradient of a ReLU: passes on the gradient where its input was positive, and 0 elsewhere.
 * @param[out] out  Gradient of the loss with respect to `z`, same shape.
 * @param z  Input of the ReLU.
 * @param upstreamDelta  Gradient of the loss with respect to its output.
 */
void tensorReLUDerivative(Tensor *out, Tensor *z, Tensor *upstreamDelta);

#endif