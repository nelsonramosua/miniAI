#ifndef CNN_H
#define CNN_H

#include "../ModelInterface.h"
#include "../Arena.h"
#include "../Tensor.h"

// ============================================================================
// Convolutional Neural Network
// ============================================================================

// Maximum supported configuration
#define CNN_MAX_CONV_LAYERS 4
#define CNN_MAX_FC_LAYERS 3

// Convolution layer configuration
typedef struct {
    int numFilters;     // Number of output channels
    int filterSize;     // Filter kernel size (3x3, 5x5, etc.)
    int stride;         // Stride
    int padding;        // Padding (0 = valid, 1 = same)
} ConvConfig;

// Convolution layer structure
typedef struct {
    int numFilters;
    int filterSize;
    int inputChannels;
    int inputH, inputW;
    int outputH, outputW;
    int stride;
    int padding;
    
    // Parameters [numFilters x inputChannels x filterSize x filterSize]
    Tensor *filters;
    // Bias [numFilters]
    Tensor *bias;
    
    // Cached activations for backprop
    Tensor *z;      // Pre-activation
    Tensor *a;      // Post-activation (after ReLU)
    
    // Gradients
    Tensor *gradFilters;
    Tensor *gradBias;
} ConvLayer;

// Pooling layer (max pooling)
typedef struct {
    int poolSize;
    int stride;
    int inputH, inputW, inputChannels;
    int outputH, outputW;
    
    // Cached max indices for backprop
    int *maxIndices;
} PoolLayer;

// Fully connected layer
typedef struct {
    Tensor *w;
    Tensor *b;
    Tensor *z;
    Tensor *a;
    Tensor *gradW;
    Tensor *gradB;
} FCLayer;

// CNN Model structure
typedef struct {
    BaseModel base;
    
    // Input dimensions
    int inputH, inputW, inputChannels;
    
    // Convolutional layers
    ConvLayer convLayers[CNN_MAX_CONV_LAYERS];
    int numConvLayers;
    
    // Pooling after each conv
    PoolLayer poolLayers[CNN_MAX_CONV_LAYERS];
    int numPoolLayers;
    
    // Fully connected layers
    FCLayer fcLayers[CNN_MAX_FC_LAYERS];
    int numFCLayers;
    
    // Flattened size after conv/pool
    int flattenedSize;
    
    // Cache for backprop
    Tensor *flattenedInput;  // Input to FC layers
    
} CNNModel;

// Create a CNN model optimized for character recognition
// inputSize must be a perfect square (e.g., 64 for 8x8, 256 for 16x16)
CNNModel* cnnCreate(Arena *arena, int inputSize, int outputSize);

// Interface factory function
BaseModel* createCNNModel(Arena *arena, int inputSize, int outputSize);

#endif // CNN_H
