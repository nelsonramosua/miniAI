/**
 * @file
 * @brief The interface every model offers, the start of model files, and the functions that create and open
 * models.
 */
#ifndef MODEL_INTERFACE_H
#define MODEL_INTERFACE_H

#include "Arena.h"
#include "Tensor.h"

// ============================================================================
// Model Type Enumeration
// ============================================================================

/** Kinds of model. */
typedef enum {
    MODEL_FEEDFORWARD = 0,  ///< Classic MLP (fully-connected)
    MODEL_CNN = 1,          ///< Convolutional Neural Network
    MODEL_LINE = 2,         ///< Reads whole lines of text (LineReader.h)
    MODEL_HOG = 3           ///< Fully-connected, on gradient histograms of the image
} ModelType;

/** First bytes of a model file. */
#define MODEL_MAGIC 0x4D494E49      ///< "MINI" in ASCII
/** Version of the file format; files of any other are refused. */
#define MODEL_FILE_VERSION 3
/** The same with weights of 8 bits, made by tools/shrinkModel.py: a scale for each row of a matrix, then its values. */
#define MODEL_FILE_SMALL 4
/** Bytes of a character map, with the zero at its end. */
#define MODEL_CHARMAP_MAX 256

/** Start of a .bin file. The layers and weights follow, so a file describes itself completely. */
typedef struct {
    uint32_t magic;                     ///< MODEL_MAGIC
    int32_t version;                    ///< MODEL_FILE_VERSION or MODEL_FILE_SMALL
    int32_t type;                       ///< ModelType, for display
    int32_t preprocess;                 ///< PREPROCESS_VERSION of the training images, 0 = raw data
    int32_t numLayers;                  ///< How many LayerSpec follow
    char charMap[MODEL_CHARMAP_MAX];    ///< character of each class, zero-terminated
} ModelHeader;

// ============================================================================
// Forward declarations
// ============================================================================

/** Operations of a model, see struct ModelVTable. */
typedef struct ModelVTable ModelVTable;
/** A model of any kind, see struct BaseModel. */
typedef struct BaseModel BaseModel;

// ============================================================================
// Model Virtual Table (interface)
// ============================================================================

/** Operations of a model. Call them through the functions below, such as modelForward(). */
struct ModelVTable {
    // Core operations
    Tensor* (*forward)(BaseModel *self, Tensor *input, Arena *scratch);  ///< Scores of one sample, see modelForward()
    /** Adds the gradients of a whole batch. Returns 0, or -1 if scratch is too small. */
    int (*accumulateBatch)(BaseModel *self, float **samples, const int *labels, int batchSize,
                           float noiseLevel, Arena *scratch);
    void (*updateWeights)(BaseModel *self, float lr, int batchSize);  ///< One optimizer step, see modelUpdateWeights()
    
    // Inference
    int (*predict)(BaseModel *self, Tensor *input, Arena *scratch, float *outConfidence);  ///< Best class of one sample, see modelPredict()
    float (*computeLoss)(BaseModel *self, Tensor *output, int label, Arena *scratch);  ///< Loss of one output, see modelComputeLoss()
    
    // Serialization
    int (*save)(BaseModel *self, const char *filename);  ///< Writes the model file, see modelSaveBase()
    int (*load)(BaseModel *self, const char *filename);  ///< Reads weights back, see modelLoadBase()
    
    // Info
    void (*printSummary)(BaseModel *self);    ///< Prints the layers, see modelPrintSummary()
    const char* (*getName)(BaseModel *self);  ///< Name of the kind, see modelGetName()
    ModelType (*getType)(BaseModel *self);    ///< Kind, see modelGetType()
};

// ============================================================================
// Base Model Structure
// ============================================================================

/** What every model starts with. Models live in an arena, so they are never freed one by one. */
struct BaseModel {
    const ModelVTable *vtable;  ///< Virtual function table
    ModelType type;             ///< Model type
    int inputSize;              ///< Input size
    int outputSize;             ///< Output size (num classes)
    int preprocess;             ///< How its images were prepared, see ModelHeader
    char charMap[MODEL_CHARMAP_MAX];  ///< Character of each class, zero-terminated
};

// ============================================================================
// Unified Model API (dispatches to vtable)
// ============================================================================

/**
 * Scores of one sample, before softmax.
 * @param m  Model.
 * @param input  Sample [inputSize x 1].
 * @param scratch  Keeps the result.
 * @return Scores [outputSize x 1], or NULL if scratch is full.
 */
static inline Tensor* modelForward(BaseModel *m, Tensor *input, Arena *scratch) {
    return m->vtable->forward(m, input, scratch);
}

/**
 * Adds the gradients of a whole batch, for modelUpdateWeights().
 * @param m  Model.
 * @param samples  Samples of inputSize values each; not changed.
 * @param labels  Class of each sample.
 * @param batchSize  Number of samples.
 * @param noiseLevel  Share of the values to flip (v becomes 1 - v), from 0 to 1.
 * @param scratch  Working memory.
 * @return 0, or -1 if scratch is too small.
 */
static inline int modelAccumulateBatch(BaseModel *m, float **samples, const int *labels, int batchSize,
                                       float noiseLevel, Arena *scratch) {
    return m->vtable->accumulateBatch(m, samples, labels, batchSize, noiseLevel, scratch);
}

/**
 * Adds the gradients of one sample, like modelAccumulateBatch() with a batch of one.
 * @return 0, or -1 if scratch is too small.
 */
static inline int modelAccumulateGradients(BaseModel *m, float *sample, int label,
                                           float noiseLevel, Arena *scratch) {
    return m->vtable->accumulateBatch(m, &sample, &label, 1, noiseLevel, scratch);
}

/**
 * Changes the weights by the gradients added up so far, and clears them.
 * @param m  Model.
 * @param lr  Learning rate.
 * @param batchSize  Samples behind the gradients.
 */
static inline void modelUpdateWeights(BaseModel *m, float lr, int batchSize) {
    m->vtable->updateWeights(m, lr, batchSize);
}

/**
 * Most likely class of one sample. Leaves scratch as it was.
 * @param m  Model.
 * @param input  Sample [inputSize x 1].
 * @param scratch  Working memory.
 * @param[out] outConf  Probability of that class, from 0 to 1. May be NULL.
 * @return The class, or -1 if scratch is full.
 */
static inline int modelPredict(BaseModel *m, Tensor *input, Arena *scratch, float *outConf) {
    return m->vtable->predict(m, input, scratch, outConf);
}

/**
 * Cross-entropy of one output.
 * @param m  Model.
 * @param output  Scores from modelForward().
 * @param label  The right class.
 * @param scratch  Working memory.
 * @return The loss, or 0 if scratch is full.
 */
static inline float modelComputeLoss(BaseModel *m, Tensor *output, int label, Arena *scratch) {
    return m->vtable->computeLoss(m, output, label, scratch);
}

/**
 * Writes the model to a file, replacing it.
 * @return 0 on success, -1 with a message on failure.
 */
static inline int modelSaveBase(BaseModel *m, const char *filename) {
    return m->vtable->save(m, filename);
}

/**
 * Reads the weights of a file into a model with the same layers. The model is unusable if this fails half
 * way.
 * @return 0 on success, -1 with a message on failure.
 */
static inline int modelLoadBase(BaseModel *m, const char *filename) {
    return m->vtable->load(m, filename);
}

/** Prints the layers and their number of parameters. */
static inline void modelPrintSummary(BaseModel *m) {
    m->vtable->printSummary(m);
}

/** Name of the kind of model, a constant. */
static inline const char* modelGetName(BaseModel *m) {
    return m->vtable->getName(m);
}

/** Kind of model. */
static inline ModelType modelGetType(BaseModel *m) {
    return m->vtable->getType(m);
}

// ============================================================================
// Model Factory Functions
// ============================================================================

/**
 * Creates a FeedForward model, fully connected: input -> hidden -> output.
 * @return The model, which lives in `arena`, or NULL with a message on failure.
 */
BaseModel* createFeedForwardModel(Arena *arena, int inputSize, int hiddenSize, int outputSize);

/**
 * Creates a FeedForward model that sees gradient histograms (HOG) of the image instead of its pixels: input ->
 * histograms -> hidden -> output. It still takes pixels.
 * @param arena  Keeps the model.
 * @param inputSize  Pixels of a square image of at least 4x4.
 * @param hiddenSize  Hidden neurons.
 * @param outputSize  Number of classes.
 * @return The model, or NULL with a message on failure.
 */
BaseModel* createHogModel(Arena *arena, int inputSize, int hiddenSize, int outputSize);

/**
 * Creates a CNN model, sized for its input:
 * - up to 8x8: conv(8) -> dense(64) -> classes
 * - larger: conv(16) -> conv(32) -> dense(128) -> classes
 *
 * @param arena  Keeps the model.
 * @param inputSize  Pixels of a square image of at least 3x3.
 * @param outputSize  Number of classes.
 * @return The model, or NULL with a message on failure.
 */
BaseModel* createCNNModel(Arena *arena, int inputSize, int outputSize);

/**
 * Generic factory: creates a FeedForward, HOG or CNN model, by its ModelType. Line readers come from
 * createLineReader().
 * @param arena  Keeps the model.
 * @param type  Kind of model.
 * @param inputSize  Values per sample.
 * @param hiddenSize  Hidden neurons; a CNN ignores it.
 * @param outputSize  Number of classes.
 * @return The model, or NULL with a message on failure.
 */
BaseModel* createModel(Arena *arena, ModelType type, int inputSize, int hiddenSize, int outputSize);

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Rebuilds a model from its file alone: layers, weights and character map.
 * @param arena  Keeps the model.
 * @param filename  Model file.
 * @return The model, or NULL with a message if the file is missing, damaged or from another version.
 */
BaseModel* modelOpen(Arena *arena, const char *filename);
/**
 * The path of another file in the folder of a model.
 * @return The path, to free(), or NULL if out of memory.
 */
char* pathBeside(const char *modelPath, const char *name);

/** Name of a model type for messages, a constant; "Unknown" for others. */
const char* modelTypeName(ModelType type);

#endif // MODEL_INTERFACE_H
