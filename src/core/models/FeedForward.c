#include "../../../headers/core/models/FeedForward.h"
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

static Tensor* ffForward(BaseModel *self, Tensor *input, Arena *scratch);
static void ffAccumulateGradients(BaseModel *self, float *rawData, int label, 
                                   float noiseLevel, Arena *scratch);
static void ffUpdateWeights(BaseModel *self, float lr, int batchSize);
static int ffPredict(BaseModel *self, Tensor *input, Arena *scratch, float *outConfidence);
static float ffComputeLoss(BaseModel *self, Tensor *output, int label, Arena *scratch);
static int ffSave(BaseModel *self, const char *filename);
static int ffLoad(BaseModel *self, const char *filename);
static void ffPrintSummary(BaseModel *self);
static const char* ffGetName(BaseModel *self);
static ModelType ffGetType(BaseModel *self);

// ============================================================================
// Virtual Table
// ============================================================================

static const ModelVTable ffVTable = {
    .forward = ffForward,
    .accumulateGradients = ffAccumulateGradients,
    .updateWeights = ffUpdateWeights,
    .predict = ffPredict,
    .computeLoss = ffComputeLoss,
    .save = ffSave,
    .load = ffLoad,
    .printSummary = ffPrintSummary,
    .getName = ffGetName,
    .getType = ffGetType
};

// ============================================================================
// Construction
// ============================================================================

FeedForwardModel* ffCreate(Arena *arena, int *dims, int count) {
    FeedForwardModel *ff = (FeedForwardModel*)arenaAlloc(arena, sizeof(FeedForwardModel));
    if (!ff) return NULL;
    
    // Setup base model
    ff->base.vtable = &ffVTable;
    ff->base.type = MODEL_FEEDFORWARD;
    ff->base.inputSize = dims[0];
    ff->base.outputSize = dims[count - 1];
    
    ff->layerCount = count - 1;
    ff->hiddenSize = (count >= 3) ? dims[1] : 0;
    
    ff->layers = (FFLayer*)arenaAlloc(arena, sizeof(FFLayer) * ff->layerCount);
    if (!ff->layers) return NULL;
    
    for (int i = 0; i < ff->layerCount; i++) {
        ff->layers[i].w = tensorAlloc(arena, dims[i + 1], dims[i]);
        ff->layers[i].b = tensorAlloc(arena, dims[i + 1], 1);
        ff->layers[i].gradW = tensorAlloc(arena, dims[i + 1], dims[i]);
        ff->layers[i].gradB = tensorAlloc(arena, dims[i + 1], 1);
        
        if (!ff->layers[i].w || !ff->layers[i].b ||
            !ff->layers[i].gradW || !ff->layers[i].gradB) {
            return NULL;
        }
        
        // Xavier initialization for weights
        tensorFillXavier(ff->layers[i].w, dims[i]);
        
        // Zero biases and gradient accumulators
        for (int j = 0; j < ff->layers[i].b->rows; j++) {
            ff->layers[i].b->data[j] = 0.0f;
            ff->layers[i].gradB->data[j] = 0.0f;
        }
        for (int j = 0; j < ff->layers[i].gradW->rows * ff->layers[i].gradW->cols; j++) {
            ff->layers[i].gradW->data[j] = 0.0f;
        }
    }
    
    return ff;
}

BaseModel* createFeedForwardModel(Arena *arena, int inputSize, int hiddenSize, int outputSize) {
    int dims[] = {inputSize, hiddenSize, outputSize};
    FeedForwardModel *ff = ffCreate(arena, dims, 3);
    return ff ? &ff->base : NULL;
}

// ============================================================================
// Forward Pass
// ============================================================================

static Tensor* ffForward(BaseModel *self, Tensor *input, Arena *scratch) {
    FeedForwardModel *ff = (FeedForwardModel*)self;
    Tensor *currentInput = input;
    
    for (int i = 0; i < ff->layerCount; i++) {
        ff->layers[i].z = tensorAlloc(scratch, ff->layers[i].w->rows, 1);
        ff->layers[i].a = tensorAlloc(scratch, ff->layers[i].w->rows, 1);
        
        if (!ff->layers[i].z || !ff->layers[i].a) return NULL;
        
        tensorDot(ff->layers[i].z, ff->layers[i].w, currentInput);
        tensorAdd(ff->layers[i].z, ff->layers[i].z, ff->layers[i].b);
        
        // ReLU for hidden layers, raw output for final layer (softmax applied later)
        if (i < ff->layerCount - 1) {
            tensorReLU(ff->layers[i].a, ff->layers[i].z);
        } else {
            for (int j = 0; j < ff->layers[i].z->rows; j++) {
                ff->layers[i].a->data[j] = ff->layers[i].z->data[j];
            }
        }
        currentInput = ff->layers[i].a;
    }
    
    return currentInput;
}

// ============================================================================
// Prediction
// ============================================================================

static int ffPredict(BaseModel *self, Tensor *input, Arena *scratch, float *outConfidence) {
    size_t startPos = scratch->used;
    
    Tensor *output = ffForward(self, input, scratch);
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
// Loss Computation
// ============================================================================

static float ffComputeLoss(BaseModel *self, Tensor *output, int label, Arena *scratch) {
    (void)self;  // Not used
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

static void ffAccumulateGradients(BaseModel *self, float *rawData, int label, 
                                   float noiseLevel, Arena *scratch) {
    FeedForwardModel *ff = (FeedForwardModel*)self;
    
    // 1. Prepare input with optional noise augmentation
    Tensor *input = tensorAlloc(scratch, ff->layers[0].w->cols, 1);
    if (!input) return;
    
    for (int i = 0; i < input->rows; i++) {
        float val = rawData[i];
        if (noiseLevel > 0 && ((float)rand() / (float)RAND_MAX) < noiseLevel) {
            val = 1.0f - val;  // Flip pixel
        }
        input->data[i] = val;
    }
    
    // 2. Forward pass
    Tensor *output = ffForward(self, input, scratch);
    if (!output) return;
    
    Tensor *probs = tensorAlloc(scratch, output->rows, 1);
    if (!probs) return;
    tensorSoftmax(probs, output);
    
    // 3. Backward pass
    // Initialize output delta (softmax + cross-entropy shortcut)
    Tensor *delta = tensorAlloc(scratch, output->rows, 1);
    if (!delta) return;
    
    for (int i = 0; i < output->rows; i++) {
        float target = (i == label) ? 1.0f : 0.0f;
        delta->data[i] = probs->data[i] - target;
    }
    
    for (int i = ff->layerCount - 1; i >= 0; i--) {
        Tensor *prevA = (i == 0) ? input : ff->layers[i - 1].a;
        
        // Accumulate gradients for current layer
        for (int r = 0; r < ff->layers[i].w->rows; r++) {
            float d = delta->data[r];
            for (int c = 0; c < ff->layers[i].w->cols; c++) {
                int idx = r * ff->layers[i].w->cols + c;
                float gradW = d * prevA->data[c];
                
                // Gradient clipping
                if (gradW > GRAD_CLIP) gradW = GRAD_CLIP;
                if (gradW < -GRAD_CLIP) gradW = -GRAD_CLIP;
                
                ff->layers[i].gradW->data[idx] += gradW;
            }
            ff->layers[i].gradB->data[r] += d;
        }
        
        // Propagate error to previous layer
        if (i > 0) {
            Tensor *upstreamDelta = tensorAlloc(scratch, ff->layers[i - 1].a->rows, 1);
            if (!upstreamDelta) return;
            
            // W^T * delta
            for (int j = 0; j < ff->layers[i].w->cols; j++) {
                float error = 0;
                for (int k = 0; k < ff->layers[i].w->rows; k++) {
                    error += ff->layers[i].w->data[k * ff->layers[i].w->cols + j] * delta->data[k];
                }
                upstreamDelta->data[j] = error;
            }
            
            Tensor *nextDelta = tensorAlloc(scratch, ff->layers[i - 1].a->rows, 1);
            if (!nextDelta) return;
            tensorReLUDerivative(nextDelta, ff->layers[i - 1].z, upstreamDelta);
            delta = nextDelta;
        }
    }
}

// ============================================================================
// Batched Backward Pass (matrix-matrix GEMM over the whole mini-batch)
// ============================================================================
//
// Mathematically equivalent to calling ffAccumulateGradients once per sample and
// summing, except gradient clipping is applied to the batch-summed gradient
// (bounded to +-GRAD_CLIP*batchSize) rather than to each individual sample's
// contribution before summing. After modelUpdateWeights() divides by batchSize,
// both schemes bound the effective per-weight update to +-GRAD_CLIP; this version
// just applies the clip once per batch instead of once per sample.

void ffAccumulateGradientsBatch(BaseModel *self, float **rawSamples, int *labels,
                                 int batchSize, float noiseLevel, Arena *scratch) {
    FeedForwardModel *ff = (FeedForwardModel*)self;
    int inSize = ff->layers[0].w->cols;

    // 1. Build input batch matrix (inSize x batchSize), with optional noise augmentation
    Tensor *inputBatch = tensorAlloc(scratch, inSize, batchSize);
    if (!inputBatch) return;

    for (int c = 0; c < batchSize; c++) {
        float *raw = rawSamples[c];
        for (int r = 0; r < inSize; r++) {
            float val = raw[r];
            if (noiseLevel > 0 && ((float)rand() / (float)RAND_MAX) < noiseLevel) {
                val = 1.0f - val;  // Flip pixel
            }
            inputBatch->data[r * batchSize + c] = val;
        }
    }

    // 2. Forward pass (batched)
    Tensor *currentInput = inputBatch;
    for (int i = 0; i < ff->layerCount; i++) {
        ff->layers[i].z = tensorAlloc(scratch, ff->layers[i].w->rows, batchSize);
        ff->layers[i].a = tensorAlloc(scratch, ff->layers[i].w->rows, batchSize);
        if (!ff->layers[i].z || !ff->layers[i].a) return;

        tensorDot(ff->layers[i].z, ff->layers[i].w, currentInput);
        tensorAddBroadcastCol(ff->layers[i].z, ff->layers[i].z, ff->layers[i].b);

        if (i < ff->layerCount - 1) {
            tensorReLU(ff->layers[i].a, ff->layers[i].z);
        } else {
            memcpy(ff->layers[i].a->data, ff->layers[i].z->data,
                   (size_t)ff->layers[i].z->rows * (size_t)batchSize * sizeof(float));
        }
        currentInput = ff->layers[i].a;
    }

    Tensor *logits = currentInput;  // outSize x batchSize

    // 3. Softmax + output delta (softmax + cross-entropy shortcut), per column
    Tensor *probs = tensorAlloc(scratch, logits->rows, batchSize);
    if (!probs) return;
    tensorSoftmaxCols(probs, logits);

    Tensor *delta = tensorAlloc(scratch, logits->rows, batchSize);
    if (!delta) return;
    for (int c = 0; c < batchSize; c++) {
        int label = labels[c];
        for (int r = 0; r < logits->rows; r++) {
            float target = (r == label) ? 1.0f : 0.0f;
            delta->data[r * batchSize + c] = probs->data[r * batchSize + c] - target;
        }
    }

    // 4. Backward pass (batched)
    float clipBound = GRAD_CLIP * (float)batchSize;
    for (int i = ff->layerCount - 1; i >= 0; i--) {
        Tensor *prevA = (i == 0) ? inputBatch : ff->layers[i - 1].a;

        // dW = delta * prevA^T  (outSize x inSize), summed over the batch
        Tensor *dW = tensorAlloc(scratch, ff->layers[i].w->rows, ff->layers[i].w->cols);
        if (!dW) return;
        tensorDotBT(dW, delta, prevA);

        for (int idx = 0; idx < dW->rows * dW->cols; idx++) {
            float v = dW->data[idx];
            if (v > clipBound) v = clipBound;
            if (v < -clipBound) v = -clipBound;
            ff->layers[i].gradW->data[idx] = v;
        }

        // dB = row-sum of delta over the batch
        for (int r = 0; r < delta->rows; r++) {
            float sum = 0.0f;
            for (int c = 0; c < batchSize; c++) sum += delta->data[r * batchSize + c];
            ff->layers[i].gradB->data[r] = sum;
        }

        // Propagate error to previous layer: W^T * delta, then mask by ReLU'(z)
        if (i > 0) {
            Tensor *upstream = tensorAlloc(scratch, ff->layers[i].w->cols, batchSize);
            if (!upstream) return;
            tensorDotAT(upstream, ff->layers[i].w, delta);

            Tensor *nextDelta = tensorAlloc(scratch, ff->layers[i - 1].a->rows, batchSize);
            if (!nextDelta) return;
            tensorReLUDerivative(nextDelta, ff->layers[i - 1].z, upstream);
            delta = nextDelta;
        }
    }
}

// ============================================================================
// Weight Update
// ============================================================================

static void ffUpdateWeights(BaseModel *self, float lr, int batchSize) {
    FeedForwardModel *ff = (FeedForwardModel*)self;
    
    for (int i = 0; i < ff->layerCount; i++) {
        // Update weights
        for (int j = 0; j < ff->layers[i].w->rows * ff->layers[i].w->cols; j++) {
            float grad = ff->layers[i].gradW->data[j] / (float)batchSize;
            grad += LAMBDA * ff->layers[i].w->data[j];  // L2 regularization
            ff->layers[i].w->data[j] -= lr * grad;
            ff->layers[i].gradW->data[j] = 0.0f;
        }
        
        // Update biases
        for (int j = 0; j < ff->layers[i].b->rows; j++) {
            float avgGrad = ff->layers[i].gradB->data[j] / (float)batchSize;
            ff->layers[i].b->data[j] -= lr * avgGrad;
            ff->layers[i].gradB->data[j] = 0.0f;
        }
    }
}

// ============================================================================
// Serialization
// ============================================================================

static int ffSave(BaseModel *self, const char *filename) {
    FeedForwardModel *ff = (FeedForwardModel*)self;
    
    int fd = open(filename, O_WRONLY | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR);
    if (fd < 0) {
        fprintf(stderr, "Error: Could not open %s for writing\n", filename);
        return -1;
    }
    FILE *f = fdopen(fd, "wb");
    if (!f) {
        close(fd);
        fprintf(stderr, "Error: Could not open %s for writing\n", filename);
        return -1;
    }
    
    // Write model header
    ModelHeader header = {
        .magic = MODEL_MAGIC,
        .type = MODEL_FEEDFORWARD,
        .inputSize = self->inputSize,
        .outputSize = self->outputSize,
        .reserved = {ff->hiddenSize, ff->layerCount, 0, 0}
    };
    fwrite(&header, sizeof(ModelHeader), 1, f);
    
    // Write layer dimensions
    for (int i = 0; i < ff->layerCount; i++) {
        fwrite(&ff->layers[i].w->rows, sizeof(int), 1, f);
        fwrite(&ff->layers[i].w->cols, sizeof(int), 1, f);
    }
    
    // Write weights and biases
    for (int i = 0; i < ff->layerCount; i++) {
        size_t w_size = (size_t)ff->layers[i].w->rows * (size_t)ff->layers[i].w->cols;
        fwrite(ff->layers[i].w->data, sizeof(float), w_size, f);
        fwrite(ff->layers[i].b->data, sizeof(float), ff->layers[i].b->rows, f);
    }
    
    fclose(f);
    printf("Model saved to %s (FeedForward: %d -> %d -> %d)\n", 
           filename, self->inputSize, ff->hiddenSize, self->outputSize);
    return 0;
}

static int ffLoad(BaseModel *self, const char *filename) {
    FeedForwardModel *ff = (FeedForwardModel*)self;
    
    FILE *f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "Error: Could not open %s\n", filename);
        return -1;
    }
    
    // Try to read header
    ModelHeader header;
    if (fread(&header, sizeof(ModelHeader), 1, f) != 1) {
        fprintf(stderr, "Error: Could not read header from %s\n", filename);
        fclose(f);
        return -1;
    }
    
    // Check if this is a new format or legacy format
    if (header.magic != MODEL_MAGIC) {
        // Legacy format - rewind and read old format
        rewind(f);
        
        int count;
        if (fread(&count, sizeof(int), 1, f) != 1) {
            fprintf(stderr, "Error: Failed to read model count from %s\n", filename);
            fclose(f);
            return -1;
        }
        
        if (count != ff->layerCount) {
            fprintf(stderr, "Error: Model layer count mismatch (file: %d, expected: %d)\n", 
                    count, ff->layerCount);
            fclose(f);
            return -1;
        }
        
        // Verify dimensions
        for (int i = 0; i < ff->layerCount; i++) {
            int rows, cols;
            if (fread(&rows, sizeof(int), 1, f) != 1 || fread(&cols, sizeof(int), 1, f) != 1) {
                fprintf(stderr, "Error: Failed to read layer %d dimensions from %s\n", i, filename);
                fclose(f);
                return -1;
            }
            if (rows != ff->layers[i].w->rows || cols != ff->layers[i].w->cols) {
                fprintf(stderr, "Error: Layer %d dimension mismatch! File: %dx%d, Expected: %dx%d\n",
                        i, rows, cols, ff->layers[i].w->rows, ff->layers[i].w->cols);
                fclose(f);
                return -1;
            }
        }
        
        // Read weights and biases
        for (int i = 0; i < ff->layerCount; i++) {
            size_t w_size = (size_t)ff->layers[i].w->rows * (size_t)ff->layers[i].w->cols;
            if (fread(ff->layers[i].w->data, sizeof(float), w_size, f) != w_size) {
                fprintf(stderr, "Error: Failed to read weights for layer %d\n", i);
                fclose(f);
                return -1;
            }
            if (fread(ff->layers[i].b->data, sizeof(float), ff->layers[i].b->rows, f) != (size_t)ff->layers[i].b->rows) {
                fprintf(stderr, "Error: Failed to read biases for layer %d\n", i);
                fclose(f);
                return -1;
            }
        }
        
        fclose(f);
        printf("Model loaded from %s (legacy format)\n", filename);
        return 0;
    }
    
    // New format - validate header
    if (header.type != MODEL_FEEDFORWARD) {
        fprintf(stderr, "Error: Model type mismatch. File is %s, expected FeedForward\n",
                modelTypeName(header.type));
        fclose(f);
        return -1;
    }
    
    int fileHidden = header.reserved[0];
    int fileLayers = header.reserved[1];
    
    if (fileLayers != ff->layerCount) {
        fprintf(stderr, "Error: Layer count mismatch (file: %d, expected: %d)\n",
                fileLayers, ff->layerCount);
        fclose(f);
        return -1;
    }
    
    // Verify and read layer dimensions
    for (int i = 0; i < ff->layerCount; i++) {
        int rows, cols;
        if (fread(&rows, sizeof(int), 1, f) != 1 || fread(&cols, sizeof(int), 1, f) != 1) {
            fprintf(stderr, "Error: Failed to read layer %d dimensions from %s\n", i, filename);
            fclose(f);
            return -1;
        }
        if (rows != ff->layers[i].w->rows || cols != ff->layers[i].w->cols) {
            fprintf(stderr, "Error: Layer %d dimension mismatch! File: %dx%d, Expected: %dx%d\n",
                    i, rows, cols, ff->layers[i].w->rows, ff->layers[i].w->cols);
            fprintf(stderr, "Hint: File has hidden=%d, you created hidden=%d\n", fileHidden, ff->hiddenSize);
            fclose(f);
            return -1;
        }
    }
    
    // Read weights and biases
    for (int i = 0; i < ff->layerCount; i++) {
        size_t w_size = (size_t)ff->layers[i].w->rows * (size_t)ff->layers[i].w->cols;
        if (fread(ff->layers[i].w->data, sizeof(float), w_size, f) != w_size) {
            fprintf(stderr, "Error: Failed to read weights for layer %d\n", i);
            fclose(f);
            return -1;
        }
        if (fread(ff->layers[i].b->data, sizeof(float), ff->layers[i].b->rows, f) != (size_t)ff->layers[i].b->rows) {
            fprintf(stderr, "Error: Failed to read biases for layer %d\n", i);
            fclose(f);
            return -1;
        }
    }
    
    fclose(f);
    printf("Model loaded from %s (FeedForward)\n", filename);
    return 0;
}

// ============================================================================
// Info
// ============================================================================

static void ffPrintSummary(BaseModel *self) {
    FeedForwardModel *ff = (FeedForwardModel*)self;
    
    printf("=== FeedForward Model Summary ===\n");
    printf("Type: FeedForward (MLP)\n");
    printf("Input size: %d\n", self->inputSize);
    printf("Hidden size: %d\n", ff->hiddenSize);
    printf("Output size: %d\n", self->outputSize);
    printf("Layers: %d\n", ff->layerCount);
    
    int totalParams = 0;
    for (int i = 0; i < ff->layerCount; i++) {
        int layerParams = ff->layers[i].w->rows * ff->layers[i].w->cols + ff->layers[i].b->rows;
        totalParams += layerParams;
        printf("  Layer %d: %d x %d weights + %d biases = %d params\n",
               i, ff->layers[i].w->rows, ff->layers[i].w->cols,
               ff->layers[i].b->rows, layerParams);
    }
    printf("Total parameters: %d\n", totalParams);
    printf("==================================\n");
}

static const char* ffGetName(BaseModel *self) {
    (void)self;
    return "FeedForward";
}

static ModelType ffGetType(BaseModel *self) {
    (void)self;
    return MODEL_FEEDFORWARD;
}
