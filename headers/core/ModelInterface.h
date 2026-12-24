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
    MODEL_LINE = 2          // Reads whole lines of text (LineReader.h)
} ModelType;

#define MODEL_MAGIC 0x4D494E49      // "MINI" in ASCII
#define MODEL_FILE_VERSION 3
#define MODEL_CHARMAP_MAX 256

// Start of a .bin file. The layers and weights follow, so a file describes itself completely.
typedef struct {
    uint32_t magic;
    int32_t version;                    // MODEL_FILE_VERSION
    int32_t type;                       // ModelType, for display
    int32_t preprocess;                 // PREPROCESS_VERSION of the training images, 0 = raw data
    int32_t numLayers;
    char charMap[MODEL_CHARMAP_MAX];    // character of each class, zero-terminated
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
    // Adds the gradients of a whole batch. Returns 0, or -1 if scratch is too small.
    int (*accumulateBatch)(BaseModel *self, float **samples, const int *labels, int batchSize,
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
    int preprocess;             // See ModelHeader
    char charMap[MODEL_CHARMAP_MAX];
};

// ============================================================================
// Unified Model API (dispatches to vtable)
// ============================================================================

static inline Tensor* modelForward(BaseModel *m, Tensor *input, Arena *scratch) {
    return m->vtable->forward(m, input, scratch);
}

static inline int modelAccumulateBatch(BaseModel *m, float **samples, const int *labels, int batchSize,
                                       float noiseLevel, Arena *scratch) {
    return m->vtable->accumulateBatch(m, samples, labels, batchSize, noiseLevel, scratch);
}

static inline int modelAccumulateGradients(BaseModel *m, float *sample, int label,
                                           float noiseLevel, Arena *scratch) {
    return m->vtable->accumulateBatch(m, &sample, &label, 1, noiseLevel, scratch);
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

// Rebuilds a model from its file alone: layers, weights and character map.
// Returns NULL with a message if the file is missing, damaged or from another version.
BaseModel* modelOpen(Arena *arena, const char *filename);
// The path of another file in the folder of a model, to free(); NULL if out of memory.
char* pathBeside(const char *modelPath, const char *name);

// Get model type name
const char* modelTypeName(ModelType type);

#endif // MODEL_INTERFACE_H
