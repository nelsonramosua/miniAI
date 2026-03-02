#ifndef MODEL_INTERFACE_H
#define MODEL_INTERFACE_H

#include "Arena.h"
#include "Tensor.h"

// ============================================================================
// Model Type Enumeration
// ============================================================================

typedef enum {
    MODEL_FEEDFORWARD = 0,  // Classic MLP (fully-connected)
    MODEL_CNN = 1,          // Convolutional Neural Network
    // Future: MODEL_RNN, MODEL_TRANSFORMER, etc.
} ModelType;

// Magic number for model file validation
#define MODEL_MAGIC 0x4D494E49  // "MINI" in ASCII

// Model file header (written at start of .bin files)
typedef struct {
    uint32_t magic;         // MODEL_MAGIC
    ModelType type;         // Model type
    int32_t inputSize;      // Input dimensions
    int32_t outputSize;     // Output dimensions
    int32_t reserved[4];    // Future use
} ModelHeader;

// ============================================================================
// Forward declarations
// ============================================================================

typedef struct ModelVTable ModelVTable;
typedef struct BaseModel BaseModel;

// ============================================================================
// Model Virtual Table (interface)
// ============================================================================

struct ModelVTable {
    // Core operations
    Tensor* (*forward)(BaseModel *self, Tensor *input, Arena *scratch);
    void (*accumulateGradients)(BaseModel *self, float *rawData, int label, 
                                 float noiseLevel, Arena *scratch);
    void (*updateWeights)(BaseModel *self, float lr, int batchSize);
    
    // Inference
    int (*predict)(BaseModel *self, Tensor *input, Arena *scratch, float *outConfidence);
    float (*computeLoss)(BaseModel *self, Tensor *output, int label, Arena *scratch);
    
    // Serialization
    int (*save)(BaseModel *self, const char *filename);
    int (*load)(BaseModel *self, const char *filename);
    
    // Info
    void (*printSummary)(BaseModel *self);
    const char* (*getName)(BaseModel *self);
    ModelType (*getType)(BaseModel *self);
};

// ============================================================================
// Base Model Structure
// ============================================================================

struct BaseModel {
    const ModelVTable *vtable;  // Virtual function table
    ModelType type;             // Model type
    int inputSize;              // Input size
    int outputSize;             // Output size (num classes)
};

// ============================================================================
// Unified Model API (dispatches to vtable)
// ============================================================================

static inline Tensor* modelForward(BaseModel *m, Tensor *input, Arena *scratch) {
    return m->vtable->forward(m, input, scratch);
}

static inline void modelAccumulateGradients(BaseModel *m, float *rawData, int label, 
                                            float noiseLevel, Arena *scratch) {
    m->vtable->accumulateGradients(m, rawData, label, noiseLevel, scratch);
}

static inline void modelUpdateWeights(BaseModel *m, float lr, int batchSize) {
    m->vtable->updateWeights(m, lr, batchSize);
}

static inline int modelPredict(BaseModel *m, Tensor *input, Arena *scratch, float *outConf) {
    return m->vtable->predict(m, input, scratch, outConf);
}

static inline float modelComputeLoss(BaseModel *m, Tensor *output, int label, Arena *scratch) {
    return m->vtable->computeLoss(m, output, label, scratch);
}

static inline int modelSaveBase(BaseModel *m, const char *filename) {
    return m->vtable->save(m, filename);
}

static inline int modelLoadBase(BaseModel *m, const char *filename) {
    return m->vtable->load(m, filename);
}

static inline void modelPrintSummary(BaseModel *m) {
    m->vtable->printSummary(m);
}

static inline const char* modelGetName(BaseModel *m) {
    return m->vtable->getName(m);
}

static inline ModelType modelGetType(BaseModel *m) {
    return m->vtable->getType(m);
}

// ============================================================================
// Model Factory Functions
// ============================================================================

// Create a FeedForward model
BaseModel* createFeedForwardModel(Arena *arena, int inputSize, int hiddenSize, int outputSize);

// Create a CNN model
BaseModel* createCNNModel(Arena *arena, int inputSize, int outputSize);

// Generic factory (uses ModelType)
BaseModel* createModel(Arena *arena, ModelType type, int inputSize, int hiddenSize, int outputSize);

// ============================================================================
// Utility Functions
// ============================================================================

// Read model header from file (to determine type before loading)
int readModelHeader(const char *filename, ModelHeader *header);

// Get model type name
const char* modelTypeName(ModelType type);

#endif // MODEL_INTERFACE_H
