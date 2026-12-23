#include "../../../headers/core/models/CNN.h"
#include "../../../headers/core/ModelInterface.h"
#include "../../../headers/core/Tensor.h"
#include "../../../headers/core/Grad.h"
#include "../../../AIHeader.h"
#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// ============================================================================
// Forward Declarations
// ============================================================================

static Tensor* cnnForward(BaseModel *self, Tensor *input, Arena *scratch);
static void cnnAccumulateGradients(BaseModel *self, float *rawData, int label, 
                                    float noiseLevel, Arena *scratch);
static void cnnUpdateWeights(BaseModel *self, float lr, int batchSize);
static int cnnPredict(BaseModel *self, Tensor *input, Arena *scratch, float *outConfidence);
static float cnnComputeLoss(BaseModel *self, Tensor *output, int label, Arena *scratch);
static int cnnSave(BaseModel *self, const char *filename);
static int cnnLoad(BaseModel *self, const char *filename);
static void cnnPrintSummary(BaseModel *self);
static const char* cnnGetName(BaseModel *self);
static ModelType cnnGetType(BaseModel *self);

// ============================================================================
// Helper Functions
// ============================================================================

static float cnnRelu(float x) {
    return x > 0 ? x : 0;
}

static float cnnReluDeriv(float x) {
    return x > 0 ? 1.0f : 0.0f;
}

// Xavier initialization for conv filters
static void initConvFilters(Tensor *filters, int fanIn) {
    float scale = sqrtf(2.0f / (float)fanIn);
    int total = filters->rows * filters->cols;
    for (int i = 0; i < total; i++) {
        filters->data[i] = (((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f) * scale;
    }
}

// ============================================================================
// Convolution Operations
// ============================================================================

// Forward conv: input [C_in x H x W], filters [C_out x C_in x K x K]
// Output: [C_out x H_out x W_out]
static void convForward(ConvLayer *layer, float *input, float *output, int inputH, int inputW) {
    int K = layer->filterSize;
    int C_in = layer->inputChannels;
    int C_out = layer->numFilters;
    int outH = layer->outputH;
    int outW = layer->outputW;
    int stride = layer->stride;
    int pad = layer->padding;
    
    // Zero output
    memset(output, 0, C_out * outH * outW * sizeof(float));

    for (int f = 0; f < C_out; f++) {
        for (int oh = 0; oh < outH; oh++) {
            for (int ow = 0; ow < outW; ow++) {
                float sum = 0.0f;
                
                for (int c = 0; c < C_in; c++) {
                    for (int kh = 0; kh < K; kh++) {
                        for (int kw = 0; kw < K; kw++) {
                            int ih = oh * stride + kh - pad;
                            int iw = ow * stride + kw - pad;
                            
                            if (ih >= 0 && ih < inputH && iw >= 0 && iw < inputW) {
                                // Input index: [c, ih, iw]
                                int inputIdx = c * inputH * inputW + ih * inputW + iw;
                                // Filter index: [f, c, kh, kw]
                                int filterIdx = f * C_in * K * K + c * K * K + kh * K + kw;
                                sum += input[inputIdx] * layer->filters->data[filterIdx];
                            }
                        }
                    }
                }
                
                // Add bias
                sum += layer->bias->data[f];
                
                // Output index: [f, oh, ow]
                int outIdx = f * outH * outW + oh * outW + ow;
                output[outIdx] = sum;
            }
        }
    }
}

// Apply ReLU activation
static void applyRelu(float *data, int size) {
    for (int i = 0; i < size; i++) {
        data[i] = cnnRelu(data[i]);
    }
}

// ============================================================================
// Pooling Operations
// ============================================================================

// Max pooling forward
static void maxPoolForward(PoolLayer *layer, float *input, float *output, int *maxIndices) {
    int C = layer->inputChannels;
    int inH = layer->inputH;
    int inW = layer->inputW;
    int outH = layer->outputH;
    int outW = layer->outputW;
    int poolSize = layer->poolSize;
    int stride = layer->stride;
    
    for (int c = 0; c < C; c++) {
        for (int oh = 0; oh < outH; oh++) {
            for (int ow = 0; ow < outW; ow++) {
                float maxVal = -1e30f;
                int maxIdx = 0;
                
                for (int ph = 0; ph < poolSize; ph++) {
                    for (int pw = 0; pw < poolSize; pw++) {
                        int ih = oh * stride + ph;
                        int iw = ow * stride + pw;
                        
                        if (ih < inH && iw < inW) {
                            int inputIdx = c * inH * inW + ih * inW + iw;
                            if (input[inputIdx] > maxVal) {
                                maxVal = input[inputIdx];
                                maxIdx = inputIdx;
                            }
                        }
                    }
                }
                
                int outIdx = c * outH * outW + oh * outW + ow;
                output[outIdx] = maxVal;
                maxIndices[outIdx] = maxIdx;
            }
        }
    }
}

// ============================================================================
// Virtual Table
// ============================================================================

static const ModelVTable cnnVTable = {
    .forward = cnnForward,
    .accumulateGradients = cnnAccumulateGradients,
    .updateWeights = cnnUpdateWeights,
    .predict = cnnPredict,
    .computeLoss = cnnComputeLoss,
    .save = cnnSave,
    .load = cnnLoad,
    .printSummary = cnnPrintSummary,
    .getName = cnnGetName,
    .getType = cnnGetType
};

// ============================================================================
// Construction
// ============================================================================

CNNModel* cnnCreate(Arena *arena, int inputSize, int outputSize) {
    CNNModel *cnn = (CNNModel*)arenaAlloc(arena, sizeof(CNNModel));
    if (!cnn) return NULL;
    
    // Determine input dimensions (assume square grayscale)
    int gridSize = (int)sqrtf((float)inputSize);
    if (gridSize * gridSize != inputSize) {
        fprintf(stderr, "Error: CNN inputSize must be a perfect square\n");
        return NULL;
    }
    
    // Setup base
    cnn->base.vtable = &cnnVTable;
    cnn->base.type = MODEL_CNN;
    cnn->base.inputSize = inputSize;
    cnn->base.outputSize = outputSize;
    
    cnn->inputH = gridSize;
    cnn->inputW = gridSize;
    cnn->inputChannels = 1;  // Grayscale
    
    // =========================================================================
    // Architecture design based on input size
    // For 8x8:   Conv(8) -> Pool(2x2) -> FC(64) -> FC(out)
    // For 16x16: Conv(16) -> Pool(2x2) -> Conv(32) -> Pool(2x2) -> FC(128) -> FC(out)
    // =========================================================================
    
    if (gridSize <= 8) {
        // Simple architecture for small inputs
        // Conv1: 1x8x8 -> 8x6x6 (3x3 filter, valid)
        cnn->numConvLayers = 1;
        cnn->numPoolLayers = 1;
        cnn->numFCLayers = 2;
        
        // Conv layer 1: 8 filters, 3x3
        ConvLayer *conv1 = &cnn->convLayers[0];
        conv1->numFilters = 8;
        conv1->filterSize = 3;
        conv1->inputChannels = 1;
        conv1->inputH = gridSize;
        conv1->inputW = gridSize;
        conv1->stride = 1;
        conv1->padding = 0;
        conv1->outputH = gridSize - 2;  // 6 for 8x8
        conv1->outputW = gridSize - 2;
        
        // Allocate conv1 parameters
        int filterTotal = conv1->numFilters * conv1->inputChannels * conv1->filterSize * conv1->filterSize;
        conv1->filters = tensorAlloc(arena, filterTotal, 1);
        conv1->bias = tensorAlloc(arena, conv1->numFilters, 1);
        conv1->gradFilters = tensorAlloc(arena, filterTotal, 1);
        conv1->gradBias = tensorAlloc(arena, conv1->numFilters, 1);
        
        if (!conv1->filters || !conv1->bias || !conv1->gradFilters || !conv1->gradBias) return NULL;
        
        initConvFilters(conv1->filters, conv1->inputChannels * conv1->filterSize * conv1->filterSize);
        memset(conv1->bias->data, 0, conv1->numFilters * sizeof(float));
        memset(conv1->gradFilters->data, 0, filterTotal * sizeof(float));
        memset(conv1->gradBias->data, 0, conv1->numFilters * sizeof(float));
        
        // Pool layer 1: 2x2
        PoolLayer *pool1 = &cnn->poolLayers[0];
        pool1->poolSize = 2;
        pool1->stride = 2;
        pool1->inputChannels = conv1->numFilters;
        pool1->inputH = conv1->outputH;
        pool1->inputW = conv1->outputW;
        pool1->outputH = conv1->outputH / 2;  // 3 for 8x8 input
        pool1->outputW = conv1->outputW / 2;
        
        // Flattened size after conv/pool
        cnn->flattenedSize = pool1->outputH * pool1->outputW * pool1->inputChannels;
        
        // FC layer 1: flattened -> 64
        FCLayer *fc1 = &cnn->fcLayers[0];
        fc1->w = tensorAlloc(arena, 64, cnn->flattenedSize);
        fc1->b = tensorAlloc(arena, 64, 1);
        fc1->gradW = tensorAlloc(arena, 64, cnn->flattenedSize);
        fc1->gradB = tensorAlloc(arena, 64, 1);
        if (!fc1->w || !fc1->b || !fc1->gradW || !fc1->gradB) return NULL;
        tensorFillXavier(fc1->w, cnn->flattenedSize);
        memset(fc1->b->data, 0, 64 * sizeof(float));
        memset(fc1->gradW->data, 0, 64 * cnn->flattenedSize * sizeof(float));
        memset(fc1->gradB->data, 0, 64 * sizeof(float));
        
        // FC layer 2: 64 -> output
        FCLayer *fc2 = &cnn->fcLayers[1];
        fc2->w = tensorAlloc(arena, outputSize, 64);
        fc2->b = tensorAlloc(arena, outputSize, 1);
        fc2->gradW = tensorAlloc(arena, outputSize, 64);
        fc2->gradB = tensorAlloc(arena, outputSize, 1);
        if (!fc2->w || !fc2->b || !fc2->gradW || !fc2->gradB) return NULL;
        tensorFillXavier(fc2->w, 64);
        memset(fc2->b->data, 0, outputSize * sizeof(float));
        memset(fc2->gradW->data, 0, outputSize * 64 * sizeof(float));
        memset(fc2->gradB->data, 0, outputSize * sizeof(float));
        
    } else {
        // Deeper architecture for larger inputs (16x16, 32x32)
        // Conv1: 1x16x16 -> 16x14x14
        // Pool1: 16x14x14 -> 16x7x7
        // Conv2: 16x7x7 -> 32x5x5
        // Pool2: 32x5x5 -> 32x2x2
        // FC1: 128 -> 128
        // FC2: 128 -> output
        
        cnn->numConvLayers = 2;
        cnn->numPoolLayers = 2;
        cnn->numFCLayers = 2;
        
        // Conv layer 1
        ConvLayer *conv1 = &cnn->convLayers[0];
        conv1->numFilters = 16;
        conv1->filterSize = 3;
        conv1->inputChannels = 1;
        conv1->inputH = gridSize;
        conv1->inputW = gridSize;
        conv1->stride = 1;
        conv1->padding = 0;
        conv1->outputH = gridSize - 2;
        conv1->outputW = gridSize - 2;
        
        int filterTotal1 = conv1->numFilters * conv1->inputChannels * conv1->filterSize * conv1->filterSize;
        conv1->filters = tensorAlloc(arena, filterTotal1, 1);
        conv1->bias = tensorAlloc(arena, conv1->numFilters, 1);
        conv1->gradFilters = tensorAlloc(arena, filterTotal1, 1);
        conv1->gradBias = tensorAlloc(arena, conv1->numFilters, 1);
        if (!conv1->filters || !conv1->bias) return NULL;
        initConvFilters(conv1->filters, conv1->inputChannels * conv1->filterSize * conv1->filterSize);
        memset(conv1->bias->data, 0, conv1->numFilters * sizeof(float));
        memset(conv1->gradFilters->data, 0, filterTotal1 * sizeof(float));
        memset(conv1->gradBias->data, 0, conv1->numFilters * sizeof(float));
        
        // Pool layer 1
        PoolLayer *pool1 = &cnn->poolLayers[0];
        pool1->poolSize = 2;
        pool1->stride = 2;
        pool1->inputChannels = conv1->numFilters;
        pool1->inputH = conv1->outputH;
        pool1->inputW = conv1->outputW;
        pool1->outputH = conv1->outputH / 2;
        pool1->outputW = conv1->outputW / 2;
        
        // Conv layer 2
        ConvLayer *conv2 = &cnn->convLayers[1];
        conv2->numFilters = 32;
        conv2->filterSize = 3;
        conv2->inputChannels = conv1->numFilters;
        conv2->inputH = pool1->outputH;
        conv2->inputW = pool1->outputW;
        conv2->stride = 1;
        conv2->padding = 0;
        conv2->outputH = pool1->outputH - 2;
        conv2->outputW = pool1->outputW - 2;
        
        int filterTotal2 = conv2->numFilters * conv2->inputChannels * conv2->filterSize * conv2->filterSize;
        conv2->filters = tensorAlloc(arena, filterTotal2, 1);
        conv2->bias = tensorAlloc(arena, conv2->numFilters, 1);
        conv2->gradFilters = tensorAlloc(arena, filterTotal2, 1);
        conv2->gradBias = tensorAlloc(arena, conv2->numFilters, 1);
        if (!conv2->filters || !conv2->bias) return NULL;
        initConvFilters(conv2->filters, conv2->inputChannels * conv2->filterSize * conv2->filterSize);
        memset(conv2->bias->data, 0, conv2->numFilters * sizeof(float));
        memset(conv2->gradFilters->data, 0, filterTotal2 * sizeof(float));
        memset(conv2->gradBias->data, 0, conv2->numFilters * sizeof(float));
        
        // Pool layer 2
        PoolLayer *pool2 = &cnn->poolLayers[1];
        pool2->poolSize = 2;
        pool2->stride = 2;
        pool2->inputChannels = conv2->numFilters;
        pool2->inputH = conv2->outputH;
        pool2->inputW = conv2->outputW;
        pool2->outputH = (conv2->outputH + 1) / 2;  // Ceil division
        pool2->outputW = (conv2->outputW + 1) / 2;
        
        // Flattened size
        cnn->flattenedSize = pool2->outputH * pool2->outputW * pool2->inputChannels;
        
        // FC layer 1
        FCLayer *fc1 = &cnn->fcLayers[0];
        fc1->w = tensorAlloc(arena, 128, cnn->flattenedSize);
        fc1->b = tensorAlloc(arena, 128, 1);
        fc1->gradW = tensorAlloc(arena, 128, cnn->flattenedSize);
        fc1->gradB = tensorAlloc(arena, 128, 1);
        if (!fc1->w || !fc1->b) return NULL;
        tensorFillXavier(fc1->w, cnn->flattenedSize);
        memset(fc1->b->data, 0, 128 * sizeof(float));
        memset(fc1->gradW->data, 0, 128 * cnn->flattenedSize * sizeof(float));
        memset(fc1->gradB->data, 0, 128 * sizeof(float));
        
        // FC layer 2
        FCLayer *fc2 = &cnn->fcLayers[1];
        fc2->w = tensorAlloc(arena, outputSize, 128);
        fc2->b = tensorAlloc(arena, outputSize, 1);
        fc2->gradW = tensorAlloc(arena, outputSize, 128);
        fc2->gradB = tensorAlloc(arena, outputSize, 1);
        if (!fc2->w || !fc2->b) return NULL;
        tensorFillXavier(fc2->w, 128);
        memset(fc2->b->data, 0, outputSize * sizeof(float));
        memset(fc2->gradW->data, 0, outputSize * 128 * sizeof(float));
        memset(fc2->gradB->data, 0, outputSize * sizeof(float));
    }
    
    return cnn;
}

BaseModel* createCNNModel(Arena *arena, int inputSize, int outputSize) {
    CNNModel *cnn = cnnCreate(arena, inputSize, outputSize);
    return cnn ? &cnn->base : NULL;
}

// ============================================================================
// Forward Pass
// ============================================================================

static Tensor* cnnForward(BaseModel *self, Tensor *input, Arena *scratch) {
    CNNModel *cnn = (CNNModel*)self;
    
    // Current activation (starts as input reshaped to [C x H x W])
    int currentSize = cnn->inputChannels * cnn->inputH * cnn->inputW;
    float *current = (float*)arenaAlloc(scratch, currentSize * sizeof(float));
    if (!current) return NULL;
    memcpy(current, input->data, currentSize * sizeof(float));
    
    int currentH = cnn->inputH;
    int currentW = cnn->inputW;
    int currentC = cnn->inputChannels;
    (void)currentC;  // Track for future use; suppress unused warning
    
    // Apply conv + pool layers
    for (int i = 0; i < cnn->numConvLayers; i++) {
        ConvLayer *conv = &cnn->convLayers[i];
        PoolLayer *pool = &cnn->poolLayers[i];
        
        // Allocate conv output
        int convOutSize = conv->numFilters * conv->outputH * conv->outputW;
        conv->z = tensorAlloc(scratch, convOutSize, 1);
        conv->a = tensorAlloc(scratch, convOutSize, 1);
        if (!conv->z || !conv->a) return NULL;
        
        // Forward conv
        convForward(conv, current, conv->z->data, currentH, currentW);
        
        // Copy to activation and apply ReLU
        memcpy(conv->a->data, conv->z->data, convOutSize * sizeof(float));
        applyRelu(conv->a->data, convOutSize);
        
        // Allocate pool output
        int poolOutSize = pool->inputChannels * pool->outputH * pool->outputW;
        pool->output = tensorAlloc(scratch, poolOutSize, 1);
        pool->maxIndices = (int*)arenaAlloc(scratch, poolOutSize * sizeof(int));
        if (!pool->output || !pool->maxIndices) return NULL;
        
        // Forward pool
        maxPoolForward(pool, conv->a->data, pool->output->data, pool->maxIndices);
        
        // Update current
        current = pool->output->data;
        currentH = pool->outputH;
        currentW = pool->outputW;
        currentC = pool->inputChannels;
    }
    
    // Flatten for FC layers
    cnn->flattenedInput = tensorAlloc(scratch, cnn->flattenedSize, 1);
    if (!cnn->flattenedInput) return NULL;
    memcpy(cnn->flattenedInput->data, current, cnn->flattenedSize * sizeof(float));
    
    // Apply FC layers
    Tensor *fcInput = cnn->flattenedInput;
    
    for (int i = 0; i < cnn->numFCLayers; i++) {
        FCLayer *fc = &cnn->fcLayers[i];
        
        fc->z = tensorAlloc(scratch, fc->w->rows, 1);
        fc->a = tensorAlloc(scratch, fc->w->rows, 1);
        if (!fc->z || !fc->a) return NULL;
        
        // z = W * input + b
        tensorDot(fc->z, fc->w, fcInput);
        tensorAdd(fc->z, fc->z, fc->b);
        
        // Activation: ReLU for hidden, raw for output
        if (i < cnn->numFCLayers - 1) {
            tensorReLU(fc->a, fc->z);
        } else {
            memcpy(fc->a->data, fc->z->data, fc->z->rows * sizeof(float));
        }
        
        fcInput = fc->a;
    }
    
    return cnn->fcLayers[cnn->numFCLayers - 1].a;
}

// ============================================================================
// Prediction
// ============================================================================

static int cnnPredict(BaseModel *self, Tensor *input, Arena *scratch, float *outConfidence) {
    size_t startPos = scratch->used;
    
    Tensor *output = cnnForward(self, input, scratch);
    if (!output) {
        scratch->used = startPos;
        return -1;
    }
    
    Tensor *probs = tensorAlloc(scratch, output->rows, 1);
    if (!probs) {
        scratch->used = startPos;
        return -1;
    }
    tensorSoftmax(probs, output);
    
    int guess = 0;
    for (int i = 1; i < probs->rows; i++) {
        if (probs->data[i] > probs->data[guess]) guess = i;
    }
    
    if (outConfidence) *outConfidence = probs->data[guess];
    
    scratch->used = startPos;
    return guess;
}

// ============================================================================
// Loss
// ============================================================================

static float cnnComputeLoss(BaseModel *self, Tensor *output, int label, Arena *scratch) {
    (void)self;
    float epsilon = 1e-7f;
    
    Tensor *probs = tensorAlloc(scratch, output->rows, 1);
    if (!probs) return 0.0f;
    tensorSoftmax(probs, output);
    
    float probOfCorrect = probs->data[label];
    if (probOfCorrect < epsilon) probOfCorrect = epsilon;
    
    return -logf(probOfCorrect);
}

// ============================================================================
// Backward Pass
// ============================================================================

static void cnnAccumulateGradients(BaseModel *self, float *rawData, int label, 
                                    float noiseLevel, Arena *scratch) {
    CNNModel *cnn = (CNNModel*)self;
    
    // Prepare input with noise augmentation
    Tensor *input = tensorAlloc(scratch, cnn->base.inputSize, 1);
    if (!input) return;
    
    for (int i = 0; i < input->rows; i++) {
        float val = rawData[i];
        if (noiseLevel > 0 && ((float)rand() / (float)RAND_MAX) < noiseLevel) {
            val = 1.0f - val;
        }
        input->data[i] = val;
    }
    
    // Forward pass
    Tensor *output = cnnForward(self, input, scratch);
    if (!output) return;
    
    Tensor *probs = tensorAlloc(scratch, output->rows, 1);
    if (!probs) return;
    tensorSoftmax(probs, output);
    
    // Initialize output delta
    Tensor *delta = tensorAlloc(scratch, output->rows, 1);
    if (!delta) return;
    
    for (int i = 0; i < output->rows; i++) {
        float target = (i == label) ? 1.0f : 0.0f;
        delta->data[i] = probs->data[i] - target;
    }
    
    // =========================================================================
    // Backprop through FC layers
    // =========================================================================
    
    for (int i = cnn->numFCLayers - 1; i >= 0; i--) {
        FCLayer *fc = &cnn->fcLayers[i];
        Tensor *prevA = (i == 0) ? cnn->flattenedInput : cnn->fcLayers[i - 1].a;
        
        // Accumulate gradients
        for (int r = 0; r < fc->w->rows; r++) {
            float d = delta->data[r];
            for (int c = 0; c < fc->w->cols; c++) {
                int idx = r * fc->w->cols + c;
                float grad = d * prevA->data[c];
                
                if (grad > GRAD_CLIP) grad = GRAD_CLIP;
                if (grad < -GRAD_CLIP) grad = -GRAD_CLIP;
                
                fc->gradW->data[idx] += grad;
            }
            fc->gradB->data[r] += d;
        }
        
        // Propagate error
        if (i > 0) {
            Tensor *upstreamDelta = tensorAlloc(scratch, fc->w->cols, 1);
            if (!upstreamDelta) return;
            
            for (int j = 0; j < fc->w->cols; j++) {
                float error = 0;
                for (int k = 0; k < fc->w->rows; k++) {
                    error += fc->w->data[k * fc->w->cols + j] * delta->data[k];
                }
                upstreamDelta->data[j] = error;
            }
            
            Tensor *nextDelta = tensorAlloc(scratch, fc->w->cols, 1);
            if (!nextDelta) return;
            tensorReLUDerivative(nextDelta, cnn->fcLayers[i - 1].z, upstreamDelta);
            delta = nextDelta;
        } else {
            // Propagate to flattened input
            Tensor *upstreamDelta = tensorAlloc(scratch, fc->w->cols, 1);
            if (!upstreamDelta) return;
            
            for (int j = 0; j < fc->w->cols; j++) {
                float error = 0;
                for (int k = 0; k < fc->w->rows; k++) {
                    error += fc->w->data[k * fc->w->cols + j] * delta->data[k];
                }
                upstreamDelta->data[j] = error;
            }
            delta = upstreamDelta;
        }
    }
    
    // =========================================================================
    // Backprop through conv/pool layers
    // At this point, delta is the gradient w.r.t. the flattened input
    // =========================================================================
    
    // Reshape delta to [C x H x W] format
    float *dPool = delta->data;  // Gradient w.r.t. last pool output
    
    for (int i = cnn->numConvLayers - 1; i >= 0; i--) {
        ConvLayer *conv = &cnn->convLayers[i];
        PoolLayer *pool = &cnn->poolLayers[i];
        
        // =====================================================================
        // Backprop through max pooling
        // =====================================================================
        int poolInSize = pool->inputChannels * pool->inputH * pool->inputW;
        float *dConvOut = (float*)arenaAlloc(scratch, poolInSize * sizeof(float));
        if (!dConvOut) return;
        memset(dConvOut, 0, poolInSize * sizeof(float));
        
        int poolOutSize = pool->inputChannels * pool->outputH * pool->outputW;
        for (int idx = 0; idx < poolOutSize; idx++) {
            dConvOut[pool->maxIndices[idx]] += dPool[idx];
        }
        
        // =====================================================================
        // Backprop through ReLU
        // =====================================================================
        for (int j = 0; j < poolInSize; j++) {
            dConvOut[j] *= cnnReluDeriv(conv->z->data[j]);
        }
        
        // =====================================================================
        // Backprop through convolution
        // Accumulate gradients for filters and biases
        // =====================================================================
        int K = conv->filterSize;
        int C_in = conv->inputChannels;
        int C_out = conv->numFilters;
        int outH = conv->outputH;
        int outW = conv->outputW;
        int inH = conv->inputH;
        int inW = conv->inputW;
        int stride = conv->stride;
        int pad = conv->padding;
        
        // Get input to this conv layer
        float *convInput;
        if (i == 0) {
            convInput = input->data;
        } else {
            // Use cached pool output from previous layer
            convInput = cnn->poolLayers[i - 1].output->data;
        }
        
        // Accumulate filter gradients
        for (int f = 0; f < C_out; f++) {
            for (int oh = 0; oh < outH; oh++) {
                for (int ow = 0; ow < outW; ow++) {
                    float dOut = dConvOut[f * outH * outW + oh * outW + ow];
                    
                    // Gradient for bias
                    conv->gradBias->data[f] += dOut;
                    
                    // Gradient for filters
                    for (int c = 0; c < C_in; c++) {
                        for (int kh = 0; kh < K; kh++) {
                            for (int kw = 0; kw < K; kw++) {
                                int ih = oh * stride + kh - pad;
                                int iw = ow * stride + kw - pad;
                                
                                if (ih >= 0 && ih < inH && iw >= 0 && iw < inW) {
                                    int inputIdx = c * inH * inW + ih * inW + iw;
                                    int filterIdx = f * C_in * K * K + c * K * K + kh * K + kw;
                                    float grad = dOut * convInput[inputIdx];
                                    
                                    if (grad > GRAD_CLIP) grad = GRAD_CLIP;
                                    if (grad < -GRAD_CLIP) grad = -GRAD_CLIP;
                                    
                                    conv->gradFilters->data[filterIdx] += grad;
                                }
                            }
                        }
                    }
                }
            }
        }
        
        // Propagate delta to previous layer (if not first)
        if (i > 0) {
            int prevPoolOutSize = cnn->poolLayers[i - 1].inputChannels * 
                                  cnn->poolLayers[i - 1].outputH * 
                                  cnn->poolLayers[i - 1].outputW;
            float *dPrev = (float*)arenaAlloc(scratch, prevPoolOutSize * sizeof(float));
            if (!dPrev) return;
            memset(dPrev, 0, prevPoolOutSize * sizeof(float));
            
            // Backprop through conv (transposed convolution)
            // Simplified: just propagate through
            for (int c = 0; c < C_in; c++) {
                for (int ih = 0; ih < inH; ih++) {
                    for (int iw = 0; iw < inW; iw++) {
                        float sum = 0;
                        
                        for (int f = 0; f < C_out; f++) {
                            for (int kh = 0; kh < K; kh++) {
                                for (int kw = 0; kw < K; kw++) {
                                    int oh = (ih + pad - kh) / stride;
                                    int ow = (iw + pad - kw) / stride;
                                    
                                    if ((ih + pad - kh) % stride == 0 &&
                                        (iw + pad - kw) % stride == 0 &&
                                        oh >= 0 && oh < outH &&
                                        ow >= 0 && ow < outW) {
                                        int dIdx = f * outH * outW + oh * outW + ow;
                                        int fIdx = f * C_in * K * K + c * K * K + kh * K + kw;
                                        sum += dConvOut[dIdx] * conv->filters->data[fIdx];
                                    }
                                }
                            }
                        }
                        
                        dPrev[c * inH * inW + ih * inW + iw] = sum;
                    }
                }
            }
            
            dPool = dPrev;
        }
    }
}

// ============================================================================
// Batched Backward Pass (data-parallel across the mini-batch)
// ============================================================================
//
// convForward/maxPoolForward's own per-call OpenMP regions parallelize a
// single sample's tiny spatial loops (a handful of iterations each) -- too
// fine-grained to amortize thread-spawn cost. Instead this parallelizes
// across the batch: each of the `batchSize` samples is independent, so each
// gets its own thread, own scratch arena, and its own zeroed gradient
// accumulators (a "shadow" CNNModel that shares the real model's read-only
// weights but has private cache/gradient tensors) -- then the per-slot
// gradients are summed into the model's real gradients afterward. The
// per-sample math itself (cnnForward, cnnAccumulateGradients) is untouched,
// so this is mathematically identical to calling it batchSize times
// sequentially, just computed in parallel.

void cnnAccumulateGradientsBatch(BaseModel *self, float **rawSamples, int *labels,
                                  int batchSize, float noiseLevel, Arena **slotScratch) {
    CNNModel *cnn = (CNNModel*)self;

    Tensor *slotGradFilters[CNN_MAX_CONV_LAYERS][BATCH_SIZE];
    Tensor *slotGradBias[CNN_MAX_CONV_LAYERS][BATCH_SIZE];
    Tensor *slotGradW[CNN_MAX_FC_LAYERS][BATCH_SIZE];
    Tensor *slotGradB[CNN_MAX_FC_LAYERS][BATCH_SIZE];

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < batchSize; b++) {
        Arena *scratch = slotScratch[b];
        arenaReset(scratch);

        CNNModel shadow = *cnn;  // shares read-only weights; cache tensors get freshly allocated below/by cnnForward

        for (int i = 0; i < shadow.numConvLayers; i++) {
            int filterTotal = shadow.convLayers[i].numFilters * shadow.convLayers[i].inputChannels *
                               shadow.convLayers[i].filterSize * shadow.convLayers[i].filterSize;
            shadow.convLayers[i].gradFilters = tensorAlloc(scratch, filterTotal, 1);
            shadow.convLayers[i].gradBias = tensorAlloc(scratch, shadow.convLayers[i].numFilters, 1);
        }
        for (int i = 0; i < shadow.numFCLayers; i++) {
            shadow.fcLayers[i].gradW = tensorAlloc(scratch, shadow.fcLayers[i].w->rows, shadow.fcLayers[i].w->cols);
            shadow.fcLayers[i].gradB = tensorAlloc(scratch, shadow.fcLayers[i].b->rows, 1);
        }

        cnnAccumulateGradients(&shadow.base, rawSamples[b], labels[b], noiseLevel, scratch);

        for (int i = 0; i < shadow.numConvLayers; i++) {
            slotGradFilters[i][b] = shadow.convLayers[i].gradFilters;
            slotGradBias[i][b] = shadow.convLayers[i].gradBias;
        }
        for (int i = 0; i < shadow.numFCLayers; i++) {
            slotGradW[i][b] = shadow.fcLayers[i].gradW;
            slotGradB[i][b] = shadow.fcLayers[i].gradB;
        }
    }

    // Sequential reduction into the model's real (persistent) gradient accumulators.
    for (int i = 0; i < cnn->numConvLayers; i++) {
        int filterTotal = cnn->convLayers[i].numFilters * cnn->convLayers[i].inputChannels *
                           cnn->convLayers[i].filterSize * cnn->convLayers[i].filterSize;
        for (int b = 0; b < batchSize; b++) {
            for (int idx = 0; idx < filterTotal; idx++)
                cnn->convLayers[i].gradFilters->data[idx] += slotGradFilters[i][b]->data[idx];
            for (int idx = 0; idx < cnn->convLayers[i].numFilters; idx++)
                cnn->convLayers[i].gradBias->data[idx] += slotGradBias[i][b]->data[idx];
        }
    }
    for (int i = 0; i < cnn->numFCLayers; i++) {
        int wSize = cnn->fcLayers[i].w->rows * cnn->fcLayers[i].w->cols;
        for (int b = 0; b < batchSize; b++) {
            for (int idx = 0; idx < wSize; idx++)
                cnn->fcLayers[i].gradW->data[idx] += slotGradW[i][b]->data[idx];
            for (int idx = 0; idx < cnn->fcLayers[i].b->rows; idx++)
                cnn->fcLayers[i].gradB->data[idx] += slotGradB[i][b]->data[idx];
        }
    }
}

// ============================================================================
// Weight Update
// ============================================================================

static void cnnUpdateWeights(BaseModel *self, float lr, int batchSize) {
    CNNModel *cnn = (CNNModel*)self;
    float scale = lr / (float)batchSize;
    
    // Update conv layers
    for (int i = 0; i < cnn->numConvLayers; i++) {
        ConvLayer *conv = &cnn->convLayers[i];
        int filterSize = conv->numFilters * conv->inputChannels * 
                         conv->filterSize * conv->filterSize;
        
        for (int j = 0; j < filterSize; j++) {
            float grad = conv->gradFilters->data[j];
            grad += LAMBDA * conv->filters->data[j];
            conv->filters->data[j] -= scale * grad;
            conv->gradFilters->data[j] = 0.0f;
        }
        
        for (int j = 0; j < conv->numFilters; j++) {
            conv->bias->data[j] -= scale * conv->gradBias->data[j];
            conv->gradBias->data[j] = 0.0f;
        }
    }
    
    // Update FC layers
    for (int i = 0; i < cnn->numFCLayers; i++) {
        FCLayer *fc = &cnn->fcLayers[i];
        int wSize = fc->w->rows * fc->w->cols;
        
        for (int j = 0; j < wSize; j++) {
            float grad = fc->gradW->data[j];
            grad += LAMBDA * fc->w->data[j];
            fc->w->data[j] -= scale * grad;
            fc->gradW->data[j] = 0.0f;
        }
        
        for (int j = 0; j < fc->b->rows; j++) {
            fc->b->data[j] -= scale * fc->gradB->data[j];
            fc->gradB->data[j] = 0.0f;
        }
    }
}

// ============================================================================
// Serialization
// ============================================================================

static int cnnSave(BaseModel *self, const char *filename) {
    CNNModel *cnn = (CNNModel*)self;
    
    int fd = open(filename, O_WRONLY | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR);
    if (fd < 0) {
        fprintf(stderr, "Error: Could not open %s for writing\n", filename);
        return -1;
    }
    FILE *f = fdopen(fd, "wb");
    if (!f) {
        fprintf(stderr, "Error: Could not create file stream for %s\n", filename);
        close(fd);
        return -1;
    }
    
    // Write header
    ModelHeader header = {
        .magic = MODEL_MAGIC,
        .type = MODEL_CNN,
        .inputSize = self->inputSize,
        .outputSize = self->outputSize,
        .reserved = {cnn->numConvLayers, cnn->numFCLayers, cnn->flattenedSize, 0}
    };
    fwrite(&header, sizeof(ModelHeader), 1, f);
    
    // Write architecture info
    fwrite(&cnn->inputH, sizeof(int), 1, f);
    fwrite(&cnn->inputW, sizeof(int), 1, f);
    fwrite(&cnn->inputChannels, sizeof(int), 1, f);
    
    // Write conv layers config and weights
    for (int i = 0; i < cnn->numConvLayers; i++) {
        ConvLayer *conv = &cnn->convLayers[i];
        fwrite(&conv->numFilters, sizeof(int), 1, f);
        fwrite(&conv->filterSize, sizeof(int), 1, f);
        fwrite(&conv->inputChannels, sizeof(int), 1, f);
        fwrite(&conv->inputH, sizeof(int), 1, f);
        fwrite(&conv->inputW, sizeof(int), 1, f);
        fwrite(&conv->stride, sizeof(int), 1, f);
        fwrite(&conv->padding, sizeof(int), 1, f);
        
        int filterTotal = conv->numFilters * conv->inputChannels * 
                          conv->filterSize * conv->filterSize;
        fwrite(conv->filters->data, sizeof(float), filterTotal, f);
        fwrite(conv->bias->data, sizeof(float), conv->numFilters, f);
    }
    
    // Write pool layers config
    for (int i = 0; i < cnn->numPoolLayers; i++) {
        PoolLayer *pool = &cnn->poolLayers[i];
        fwrite(&pool->poolSize, sizeof(int), 1, f);
        fwrite(&pool->stride, sizeof(int), 1, f);
    }
    
    // Write FC layers
    for (int i = 0; i < cnn->numFCLayers; i++) {
        FCLayer *fc = &cnn->fcLayers[i];
        fwrite(&fc->w->rows, sizeof(int), 1, f);
        fwrite(&fc->w->cols, sizeof(int), 1, f);
        fwrite(fc->w->data, sizeof(float), fc->w->rows * fc->w->cols, f);
        fwrite(fc->b->data, sizeof(float), fc->b->rows, f);
    }
    
    fclose(f);
    printf("CNN model saved to %s\n", filename);
    return 0;
}

static int cnnLoad(BaseModel *self, const char *filename) {
    CNNModel *cnn = (CNNModel*)self;
    
    FILE *f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "Error: Could not open %s\n", filename);
        return -1;
    }
    
    // Read and validate header
    ModelHeader header;
    if (fread(&header, sizeof(ModelHeader), 1, f) != 1) {
        fprintf(stderr, "Error: Could not read header from %s\n", filename);
        fclose(f);
        return -1;
    }
    
    if (header.magic != MODEL_MAGIC) {
        fprintf(stderr, "Error: Invalid model file (bad magic number)\n");
        fclose(f);
        return -1;
    }
    
    if (header.type != MODEL_CNN) {
        fprintf(stderr, "Error: Model type mismatch. File is %s, expected CNN\n",
                modelTypeName(header.type));
        fclose(f);
        return -1;
    }
    
    // Read and verify architecture dimensions
    int inputH, inputW, inputChannels;
    if (fread(&inputH, sizeof(int), 1, f) != 1 ||
        fread(&inputW, sizeof(int), 1, f) != 1 ||
        fread(&inputChannels, sizeof(int), 1, f) != 1) {
        fprintf(stderr, "Error: Failed to read CNN architecture\n");
        fclose(f);
        return -1;
    }
    if (inputH != cnn->inputH || inputW != cnn->inputW || inputChannels != cnn->inputChannels) {
        fprintf(stderr, "Error: CNN architecture mismatch. File: %dx%dx%d, Expected: %dx%dx%d\n",
                inputH, inputW, inputChannels, cnn->inputH, cnn->inputW, cnn->inputChannels);
        fclose(f);
        return -1;
    }
    
    // Read conv layers
    for (int i = 0; i < cnn->numConvLayers; i++) {
        ConvLayer *conv = &cnn->convLayers[i];
        int numFilters, filterSize, inChannels, inH, inW, stride, pad;
        if (fread(&numFilters, sizeof(int), 1, f) != 1 ||
            fread(&filterSize, sizeof(int), 1, f) != 1 ||
            fread(&inChannels, sizeof(int), 1, f) != 1 ||
            fread(&inH, sizeof(int), 1, f) != 1 ||
            fread(&inW, sizeof(int), 1, f) != 1 ||
            fread(&stride, sizeof(int), 1, f) != 1 ||
            fread(&pad, sizeof(int), 1, f) != 1) {
            fprintf(stderr, "Error: Failed to read conv layer %d config\n", i);
            fclose(f);
            return -1;
        }
        
        // Verify dimensions match
        if (numFilters != conv->numFilters || filterSize != conv->filterSize) {
            fprintf(stderr, "Error: Conv layer %d dimension mismatch\n", i);
            fclose(f);
            return -1;
        }
        
        int filterTotal = numFilters * inChannels * filterSize * filterSize;
        if (fread(conv->filters->data, sizeof(float), filterTotal, f) != (size_t)filterTotal ||
            fread(conv->bias->data, sizeof(float), numFilters, f) != (size_t)numFilters) {
            fprintf(stderr, "Error: Failed to read conv layer %d weights\n", i);
            fclose(f);
            return -1;
        }
    }
    
    // Read pool layers config (skip)
    for (int i = 0; i < cnn->numPoolLayers; i++) {
        int poolSize, stride;
        if (fread(&poolSize, sizeof(int), 1, f) != 1 ||
            fread(&stride, sizeof(int), 1, f) != 1) {
            fprintf(stderr, "Error: Failed to read pool layer %d config\n", i);
            fclose(f);
            return -1;
        }
    }
    
    // Read FC layers
    for (int i = 0; i < cnn->numFCLayers; i++) {
        FCLayer *fc = &cnn->fcLayers[i];
        int rows, cols;
        if (fread(&rows, sizeof(int), 1, f) != 1 ||
            fread(&cols, sizeof(int), 1, f) != 1) {
            fprintf(stderr, "Error: Failed to read FC layer %d dimensions\n", i);
            fclose(f);
            return -1;
        }
        
        if (rows != fc->w->rows || cols != fc->w->cols) {
            fprintf(stderr, "Error: FC layer %d dimension mismatch\n", i);
            fclose(f);
            return -1;
        }
        
        if (fread(fc->w->data, sizeof(float), rows * cols, f) != (size_t)(rows * cols) ||
            fread(fc->b->data, sizeof(float), rows, f) != (size_t)rows) {
            fprintf(stderr, "Error: Failed to read FC layer %d weights\n", i);
            fclose(f);
            return -1;
        }
    }
    
    fclose(f);
    printf("CNN model loaded from %s\n", filename);
    return 0;
}

// ============================================================================
// Info
// ============================================================================

static void cnnPrintSummary(BaseModel *self) {
    CNNModel *cnn = (CNNModel*)self;
    
    printf("=== CNN Model Summary ===\n");
    printf("Type: Convolutional Neural Network\n");
    printf("Input: %dx%dx%d (%d total)\n", cnn->inputH, cnn->inputW, 
           cnn->inputChannels, self->inputSize);
    printf("Output: %d classes\n", self->outputSize);
    
    int totalParams = 0;
    
    printf("\nConvolutional Layers:\n");
    for (int i = 0; i < cnn->numConvLayers; i++) {
        ConvLayer *conv = &cnn->convLayers[i];
        int filterParams = conv->numFilters * conv->inputChannels * 
                           conv->filterSize * conv->filterSize;
        int biasParams = conv->numFilters;
        totalParams += filterParams + biasParams;
        
        printf("  Conv%d: %dx%dx%d -> %dx%dx%d (%d filters, %dx%d kernel)\n",
               i + 1, conv->inputChannels, conv->inputH, conv->inputW,
               conv->numFilters, conv->outputH, conv->outputW,
               conv->numFilters, conv->filterSize, conv->filterSize);
        
        PoolLayer *pool = &cnn->poolLayers[i];
        printf("  Pool%d: %dx%dx%d -> %dx%dx%d (%dx%d max pool)\n",
               i + 1, pool->inputChannels, pool->inputH, pool->inputW,
               pool->inputChannels, pool->outputH, pool->outputW,
               pool->poolSize, pool->poolSize);
    }
    
    printf("\nFully Connected Layers:\n");
    for (int i = 0; i < cnn->numFCLayers; i++) {
        FCLayer *fc = &cnn->fcLayers[i];
        int layerParams = fc->w->rows * fc->w->cols + fc->b->rows;
        totalParams += layerParams;
        printf("  FC%d: %d -> %d (%d params)\n",
               i + 1, fc->w->cols, fc->w->rows, layerParams);
    }
    
    printf("\nFlatten size: %d\n", cnn->flattenedSize);
    printf("Total parameters: %d\n", totalParams);
    printf("=========================\n");
}

static const char* cnnGetName(BaseModel *self) {
    (void)self;
    return "CNN";
}

static ModelType cnnGetType(BaseModel *self) {
    (void)self;
    return MODEL_CNN;
}