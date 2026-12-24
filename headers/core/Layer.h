/**
 * @file
 * @brief Layers of a network and what they have in common.
 *
 * A layer works on whole batches: tensors are [batch x features], one sample per row. Images are stored in a
 * row as [channels x height x width].
 */
#ifndef LAYER_H
#define LAYER_H

#include "Arena.h"
#include "Tensor.h"

/**
 * Kinds of layer, with the arguments each takes in LayerSpec::args. The numbers are stored in model files.
 * The kinds with LINE in their name and LAYER_RESIDUAL are for text lines of any width, one line per batch.
 * Their sizes count values per column.
 */
typedef enum {
    LAYER_DENSE   = 1,   ///< args: inputs, outputs
    LAYER_CONV2D  = 2,   ///< args: channels, height, width, filters, kernel  (stride 1, no padding)
    LAYER_MAXPOOL = 3,   ///< args: channels, height, width                  (2x2, partial edge windows kept)
    LAYER_RELU    = 4,   ///< args: size
    LAYER_DROPOUT = 5,   ///< args: size, dropped units per thousand         (training only)
    // For text lines of any width, one line per batch. Sizes count values per column.
    LAYER_LINE_CONV = 6, ///< args: channels, height, filters, kernel height, kernel width
    LAYER_LINE_POOL = 7, ///< args: channels, height, window height, window width
    LAYER_RESIDUAL  = 8, ///< args: channels, kernel, dilation               (along the line)
    LAYER_HOG       = 9  ///< args: side, cell, block, bins                  (gradient histograms of a square image; first layer only)
} LayerKind;

/** Most arguments a layer takes. */
#define LAYER_MAX_ARGS 5

/** Everything needed to rebuild a layer, apart from its weights. Stored in model files. */
typedef struct {
    int32_t kind;                  ///< LayerKind
    int32_t args[LAYER_MAX_ARGS];  ///< Its arguments, see LayerKind; unused ones are 0
} LayerSpec;

/** A trainable tensor and its accumulated gradient. Both live in the arena of the model. */
typedef struct {
    Tensor *value;       ///< The weights
    Tensor *grad;        ///< Their gradient, added up until the optimizer clears it
    int decay;           ///< apply weight decay (weights yes, biases no)
} Param;

/** A layer, see struct Layer. */
typedef struct Layer Layer;

/** The operations of a kind of layer. */
typedef struct {
    const char *name;  ///< For summaries
    /**
     * Computes the output. Keeps in the layer what backward needs, so scratch must not be reset in between.
     * @return The output [batch x outputSize], for the layers of text lines [1 x outputSize * columns], or
     *     NULL if scratch is full.
     */
    Tensor* (*forward)(Layer *self, Tensor *in, Arena *scratch, int training);
    /**
     * Adds to the parameter gradients and returns the gradient w.r.t. the input. With needInputGrad = 0
     * (first layer) it skips that part and returns dOut.
     * @return The gradient, or NULL if scratch is full.
     */
    Tensor* (*backward)(Layer *self, Tensor *dOut, Arena *scratch, int needInputGrad);
} LayerVTable;

/** A layer with its weights and what its last forward pass left behind. */
struct Layer {
    const LayerVTable *vtable;  ///< Operations of its kind
    LayerSpec spec;             ///< How it was built
    int inputSize, /**< Values per sample, or per column in layers of text lines */ outputSize;  ///< The same, of the output
    Param params[2];            ///< Weights, then biases
    int numParams;              ///< 0 for layers without weights

    // Kept by forward for backward
    Tensor *input;       ///< Input of the last forward pass
    Tensor *output;      ///< Output of the last forward pass
    float *workspace;    ///< conv: image patches as columns, dropout: mask
    int *indices;        ///< maxpool: position of each maximum
};

/**
 * Builds a layer with freshly initialised weights.
 * @param[out] layer  Layer to fill in.
 * @param spec  Kind and arguments; checked, because specs can come from files.
 * @param arena  Keeps the weights.
 * @return 0 on success, -1 on invalid arguments or a full arena.
 */
int layerInit(Layer *layer, LayerSpec spec, Arena *arena);

/** Size of one side after 2x2 pooling. A single row or column left at the edge counts. */
static inline int poolOutput(int side) { return (side + 1) / 2; }

#endif // LAYER_H
