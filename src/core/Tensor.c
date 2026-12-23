#include "../../headers/core/Tensor.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>

Tensor* tensorAlloc(Arena *arena, int rows, int cols) {
    Tensor *t = (Tensor*)arenaAlloc(arena, sizeof(Tensor));
    if (!t) return NULL;

    // Validate dimensions to prevent negative or zero sizes and integer overflow
    if (rows <= 0 || cols <= 0) { fprintf(stderr, "Error: tensorAlloc received non-positive dimensions (%d x %d)\n", rows, cols); return NULL; }
    // Compute total number of elements using size_t and check for overflow in nrows * ncols
    size_t nrows = (size_t)rows; size_t ncols = (size_t)cols;
    if (nrows > SIZE_MAX / ncols) { fprintf(stderr, "Error: tensorAlloc dimension overflow (%d x %d)\n", rows, cols); return NULL; }
    size_t elements = nrows * ncols;
    // Check for overflow when scaling by sizeof(float) 
    if (elements > SIZE_MAX / sizeof(float)) { fprintf(stderr, "Error: tensorAlloc size overflow for (%d x %d)\n", rows, cols); return NULL; }

    t->rows = rows;
    t->cols = cols;
    t->data = (float*)arenaAlloc(arena, sizeof(float) * elements);
    if (!t->data) return NULL;

    return t;
}

void tensorDot(Tensor *out, Tensor *a, Tensor *b) {
    // validate dims: a->cols must equal b->rows for matrix multiplication
    if (a->cols != b->rows) { fprintf(stderr, "Error: tensorDot dimension mismatch: a(%d×%d) x b(%d×%d)\n", a->rows, a->cols, b->rows, b->cols); return; }
    
    #pragma omp parallel for schedule(static) // use openMP threading optimization
    for (int i = 0; i < a->rows; i++) {
        // inits row 'i' with zeros only once
        for (int j = 0; j < b->cols; j++) out->data[i * b->cols + j] = 0.0f;

        for (int k = 0; k < a->cols; k++) {
            float a_val = a->data[i * a->cols + k];
            for (int j = 0; j < b->cols; j++) 
                out->data[i * b->cols + j] += a_val * b->data[k * b->cols + j];
        }
    }
}

// out = a^T * b   (a: n x m, b: n x p -> out: m x p)
// Used to propagate error backward through a layer without materializing W^T.
void tensorDotAT(Tensor *out, Tensor *a, Tensor *b) {
    if (a->rows != b->rows) { fprintf(stderr, "Error: tensorDotAT dimension mismatch: a(%d×%d)^T x b(%d×%d)\n", a->rows, a->cols, b->rows, b->cols); return; }

    int n = a->rows, m = a->cols, p = b->cols;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < p; j++) out->data[i * p + j] = 0.0f;

        for (int k = 0; k < n; k++) {
            float a_val = a->data[k * m + i];
            for (int j = 0; j < p; j++)
                out->data[i * p + j] += a_val * b->data[k * p + j];
        }
    }
}

// out = a * b^T   (a: m x n, b: p x n -> out: m x p)
// Used to accumulate weight gradients (delta * prevActivation^T) over a batch.
void tensorDotBT(Tensor *out, Tensor *a, Tensor *b) {
    if (a->cols != b->cols) { fprintf(stderr, "Error: tensorDotBT dimension mismatch: a(%d×%d) x b(%d×%d)^T\n", a->rows, a->cols, b->rows, b->cols); return; }

    int m = a->rows, n = a->cols, p = b->rows;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < p; j++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++) sum += a->data[i * n + k] * b->data[j * n + k];
            out->data[i * p + j] = sum;
        }
    }
}

void tensorAdd(Tensor *out, Tensor *a, Tensor *b) {
    // Validate dimensions match
    if (a->rows != b->rows || a->cols != b->cols) { fprintf(stderr, "Error: tensorAdd dimension mismatch: a(%d×%d) + b(%d×%d)\n", a->rows, a->cols, b->rows, b->cols); return; }

    for (int i = 0; i < a->rows * a->cols; i++)
        out->data[i] = a->data[i] + b->data[i];
}

// out = a + bias, broadcasting bias (rows x 1) across every column of a (rows x cols)
void tensorAddBroadcastCol(Tensor *out, Tensor *a, Tensor *bias) {
    if (a->rows != bias->rows || bias->cols != 1) { fprintf(stderr, "Error: tensorAddBroadcastCol dimension mismatch: a(%d×%d) + bias(%d×%d)\n", a->rows, a->cols, bias->rows, bias->cols); return; }

    for (int i = 0; i < a->rows; i++) {
        float bv = bias->data[i];
        for (int j = 0; j < a->cols; j++)
            out->data[i * a->cols + j] = a->data[i * a->cols + j] + bv;
    }
}

float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

void tensorSigmoid(Tensor *out, Tensor *in) {
    for (int i = 0; i < in->rows * in->cols; i++) 
        out->data[i] = sigmoid(in->data[i]);
}

void tensorSoftmax(Tensor *out, Tensor *in) {
    float maxVal = in->data[0];
    for (int i = 1; i < in->rows; i++) 
        if (in->data[i] > maxVal) maxVal = in->data[i];

    float sum = 0.0f;
    for (int i = 0; i < in->rows; i++) {
        out->data[i] = expf(in->data[i] - maxVal);
        sum += out->data[i];
    }

    for (int i = 0; i < in->rows; i++) 
        out->data[i] /= sum;
}

// Per-column softmax: each column of `in` (rows x cols) is an independent distribution.
void tensorSoftmaxCols(Tensor *out, Tensor *in) {
    for (int c = 0; c < in->cols; c++) {
        float maxVal = in->data[c];
        for (int r = 1; r < in->rows; r++) {
            float v = in->data[r * in->cols + c];
            if (v > maxVal) maxVal = v;
        }

        float sum = 0.0f;
        for (int r = 0; r < in->rows; r++) {
            float e = expf(in->data[r * in->cols + c] - maxVal);
            out->data[r * in->cols + c] = e;
            sum += e;
        }

        for (int r = 0; r < in->rows; r++)
            out->data[r * in->cols + c] /= sum;
    }
}

void tensorReLU(Tensor *out, Tensor *in) {
    for (int i = 0; i < in->rows * in->cols; i++) 
        out->data[i] = (in->data[i] > 0) ? in->data[i] : 0.0f;
}

void tensorFillXavier(Tensor *t, int inSize) {
    float scale = sqrtf(2.0f / (float)inSize);
    for (int i = 0; i < t->rows * t->cols; i++)
        t->data[i] = (((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f) * scale;
}