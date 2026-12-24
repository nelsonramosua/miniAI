/**
 * @file
 * @brief Optimizers: AdamW, and gradient descent with momentum.
 */
#include "../../headers/core/Optim.h"
#include "../../AIHeader.h"
#include <math.h>
#include <string.h>

int optimizerInit(Optimizer *opt, OptimizerType type, Param *params, int numParams, Arena *arena) {
    *opt = (Optimizer){
        .type = type, .weightDecay = WEIGHT_DECAY, .clipNorm = GRAD_CLIP_NORM,
        .momentum = 0.9f, .beta1 = 0.9f, .beta2 = 0.999f,
        .params = params, .numParams = numParams
    };
    opt->m = arenaAlloc(arena, (size_t)numParams * sizeof(Tensor*));
    opt->v = arenaAlloc(arena, (size_t)numParams * sizeof(Tensor*));
    if (!opt->m || !opt->v) return -1;
    for (int i = 0; i < numParams; i++) {
        opt->m[i] = tensorAlloc(arena, params[i].value->rows, params[i].value->cols);
        opt->v[i] = tensorAlloc(arena, params[i].value->rows, params[i].value->cols);
        if (!opt->m[i] || !opt->v[i]) return -1;
    }
    return 0;
}

void optimizerStep(Optimizer *opt, float lr, int batchSize) {
    float scale = 1.0f / (float)batchSize;
    opt->step++;

    // Clipping the whole gradient keeps its direction, unlike clipping each entry
    if (opt->clipNorm > 0.0f) {
        double squares = 0.0;
        for (int i = 0; i < opt->numParams; i++) {
            Tensor *g = opt->params[i].grad;
            for (int j = 0; j < g->rows * g->cols; j++) squares += (double)g->data[j] * g->data[j];
        }
        float norm = (float)sqrt(squares) * scale;
        if (!isfinite(norm)) {   // one bad line must not spoil every weight
            for (int i = 0; i < opt->numParams; i++) {
                Tensor *g = opt->params[i].grad;
                memset(g->data, 0, (size_t)g->rows * (size_t)g->cols * sizeof(float));
            }
            opt->step--;
            return;
        }
        if (norm > opt->clipNorm) scale *= opt->clipNorm / norm;
    }

    float fix1 = 1.0f - powf(opt->beta1, (float)opt->step);
    float fix2 = 1.0f - powf(opt->beta2, (float)opt->step);
    for (int i = 0; i < opt->numParams; i++) {
        float *w = opt->params[i].value->data, *g = opt->params[i].grad->data;
        float *m = opt->m[i]->data, *v = opt->v[i]->data;
        int n = opt->params[i].value->rows * opt->params[i].value->cols;
        float shrink = opt->params[i].decay ? 1.0f - lr * opt->weightDecay : 1.0f;

        if (opt->type == OPTIM_SGD) {
            for (int j = 0; j < n; j++) {
                m[j] = opt->momentum * m[j] + g[j] * scale;
                w[j] = w[j] * shrink - lr * m[j];
            }
        } else {
            for (int j = 0; j < n; j++) {
                float grad = g[j] * scale;
                m[j] = opt->beta1 * m[j] + (1.0f - opt->beta1) * grad;
                v[j] = opt->beta2 * v[j] + (1.0f - opt->beta2) * grad * grad;
                w[j] = w[j] * shrink - lr * (m[j] / fix1) / (sqrtf(v[j] / fix2) + 1e-8f);
            }
        }
        memset(g, 0, (size_t)n * sizeof(float));
    }
}

const char* optimizerName(OptimizerType type) { return type == OPTIM_SGD ? "sgd" : "adamw"; }

int optimizerFromName(const char *name, OptimizerType *type) {
    if (strcmp(name, "adamw") == 0) *type = OPTIM_ADAMW;
    else if (strcmp(name, "sgd") == 0) *type = OPTIM_SGD;
    else return -1;
    return 0;
}
