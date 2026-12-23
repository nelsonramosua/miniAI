#ifndef LAYER_H
#define LAYER_H

#include "Arena.h"
#include "Tensor.h"

// A layer works on whole batches: tensors are [batch x features], one sample per row.
// Images are stored in a row as [channels x height x width].

typedef enum {
    LAYER_DENSE   = 1,   // args: inputs, outputs
    LAYER_CONV2D  = 2,   // args: channels, height, width, filters, kernel  (stride 1, no padding)
    LAYER_MAXPOOL = 3,   // args: channels, height, width                  (2x2, partial edge windows kept)
    LAYER_RELU    = 4,   // args: size
    LAYER_DROPOUT = 5,   // args: size, dropped units per thousand         (training only)
    // For text lines of any width, one line per batch. Sizes count values per column.
    LAYER_LINE_CONV = 6, // args: channels, height, filters, kernel height, kernel width
    LAYER_LINE_POOL = 7, // args: channels, height, window height, window width
    LAYER_RESIDUAL  = 8  // args: channels, kernel, dilation               (along the line)
} LayerKind;

#define LAYER_MAX_ARGS 5

// Everything needed to rebuild a layer, apart from its weights. Stored in model files.
typedef struct {
    int32_t kind;
    int32_t args[LAYER_MAX_ARGS];
} LayerSpec;

// A trainable tensor and its accumulated gradient
typedef struct {
    Tensor *value;
    Tensor *grad;
    int decay;           // apply weight decay (weights yes, biases no)
} Param;

typedef struct Layer Layer;

typedef struct {
    const char *name;
    // Returns the output [batch x outputSize], or NULL if scratch is full. Keeps in the layer
    // what backward needs, so scratch must not be reset in between.
    Tensor* (*forward)(Layer *self, Tensor *in, Arena *scratch, int training);
    // Adds to the parameter gradients and returns the gradient w.r.t. the input.
    // With needInputGrad = 0 (first layer) it skips that part and returns dOut.
    Tensor* (*backward)(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad);
} LayerVTable;

struct Layer {
    const LayerVTable *vtable;
    LayerSpec spec;
    int inputSize, outputSize;
    Param params[2];
    int numParams;

    // Kept by forward for backward
    Tensor *input;
    Tensor *output;
    float *workspace;    // conv: image patches as columns, dropout: mask
    int *indices;        // maxpool: position of each maximum
};

// Builds a layer with freshly initialised weights. Returns 0 on success, -1 on invalid
// arguments (specs can come from files) or a full arena.
int layerInit(Layer *layer, LayerSpec spec, Arena *arena);

// Size of one side after 2x2 pooling
static inline int poolOutput(int side) { return (side + 1) / 2; }

#endif // LAYER_H
