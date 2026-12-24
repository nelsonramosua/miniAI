/**
 * @file
 * @brief Checks layer specs and builds the layers.
 */
#include "../../../headers/core/layers/Layers.h"
#include <stdio.h>

#define MAX_SIDE 4096   ///< Largest size argument: a generous bound that keeps size products inside an int

int layerAddParam(Layer *layer, Arena *arena, int rows, int cols, int decay) {
    Param *p = &layer->params[layer->numParams];
    p->value = tensorAlloc(arena, rows, cols);
    p->grad = tensorAlloc(arena, rows, cols);
    p->decay = decay;
    if (!p->value || !p->grad) return -1;
    layer->numParams++;
    return 0;
}

int layerInit(Layer *layer, LayerSpec spec, Arena *arena) {
    static const int argCount[] = { 0, 2, 5, 3, 1, 2, 5, 4, 3, 4 };
    *layer = (Layer){ .spec = spec };

    if (spec.kind < LAYER_DENSE || spec.kind > LAYER_HOG) {
        fprintf(stderr, "Error: Unknown layer kind %d\n", (int)spec.kind);
        return -1;
    }
    for (int i = 0; i < argCount[spec.kind]; i++) {
        int isRate = spec.kind == LAYER_DROPOUT && i == 1;
        int lowest = isRate ? 0 : 1, highest = isRate ? 999 : MAX_SIDE;
        // sizes of a flattened image may exceed a single side
        if (spec.kind == LAYER_RELU || (spec.kind == LAYER_DROPOUT && i == 0)) highest = MAX_SIDE * MAX_SIDE;
        if (spec.args[i] < lowest || spec.args[i] > highest) {
            fprintf(stderr, "Error: Invalid argument %d for layer kind %d\n", (int)spec.args[i], (int)spec.kind);
            return -1;
        }
    }
    if (spec.kind == LAYER_CONV2D || spec.kind == LAYER_MAXPOOL) {
        int64_t size = (int64_t)spec.args[0] * spec.args[1] * spec.args[2];
        if (size > MAX_SIDE * MAX_SIDE) { fprintf(stderr, "Error: Layer input too large\n"); return -1; }
    }

    if (spec.kind == LAYER_LINE_CONV && (int64_t)spec.args[0] * spec.args[3] * spec.args[4] > MAX_SIDE * MAX_SIDE) {
        fprintf(stderr, "Error: Layer kernel too large\n");
        return -1;
    }

    switch (spec.kind) {
        case LAYER_DENSE:   return denseInit(layer, arena);
        case LAYER_CONV2D:  return conv2dInit(layer, arena);
        case LAYER_MAXPOOL: return maxPoolInit(layer, arena);
        case LAYER_RELU:    return reluInit(layer, arena);
        case LAYER_DROPOUT: return dropoutInit(layer, arena);
        case LAYER_LINE_CONV: return lineConvInit(layer, arena);
        case LAYER_LINE_POOL: return linePoolInit(layer, arena);
        case LAYER_RESIDUAL:  return residualInit(layer, arena);
        default:            return hogInit(layer, arena);
    }
}
