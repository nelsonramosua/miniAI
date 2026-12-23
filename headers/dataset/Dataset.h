#ifndef _DATASET_H
#define _DATASET_H

#include "../core/Arena.h"
#include "../image/Segmenter.h"

// Dataset type enumeration
typedef enum {
    DATASET_MEMORY,    // In-memory array (like digits or alphabet)
    DATASET_PNG,       // PNG files from directory
    DATASET_PHRASE     // Single phrase image (for recognition)
} DatasetType;

// Which fonts a sample comes from. Splitting by font (not by image) keeps
// near-identical renderings of one font out of both sides.
typedef enum {
    SPLIT_TRAIN,
    SPLIT_VAL,         // tuning and early stopping
    SPLIT_TEST,        // final numbers only
    SPLIT_ALL
} DatasetSplit;

// Unified dataset structure
typedef struct {
    DatasetType type;
    
    // Common fields
    int inputSize;      // Size of each sample (25, 64, 256, etc.)
    int outputSize;     // Number of classes (10, 62, etc.)
    int gridSize;       // Grid dimension (5, 8, 16, etc.)
    const char *name;   // Dataset name (e.g., "DIGITS", "ALPHANUMERIC")
    const char *saveFile; // Model save path
    const char *charMap;  // Character mapping string
    int isStatic;       // 1 if static in-memory, 0 if PNG
    
    // Type-specific data
    union {
        struct {
            float *data;              // For DATASET_MEMORY (flat array)
        } memory;
        
        struct {
            float **samples;          // For DATASET_PNG (array of sample pointers)
            int *labels;              // Label for each sample (class index)
            unsigned char *splits;    // DatasetSplit of each sample, from its font name
            int ownsSamples;          // 0 for datasetSplit() views, which borrow samples
            int numSamples;           // Total number of loaded samples (all variants)
            int capacity;             // Allocated capacity
        } png;
        
        struct {
            CharSequence *sequence;   // For DATASET_PHRASE
            char *imagePath;          // Path to phrase image
        } phrase;
    };
} Dataset;

// Dataset creation functions
Dataset* datasetCreateMemory(int inputSize, int outputSize, int gridSize,
                            float *data, const char *name, 
                            const char *saveFile, const char *charMap);

Dataset* datasetCreatePNG(const char *dir, int gridSize, 
                         int outputSize, const char *name,
                         const char *saveFile, const char *charMap);

Dataset* datasetCreatePhrase(const char *imagePath, int gridSize,
                            const char *modelFile, const char *charMap);

// Split a PNG file belongs to, from its "Font_N.png" name. Unknown fonts are training data.
DatasetSplit datasetSplitForFile(const char *filename);

// View over one split of a PNG dataset. It borrows ds's samples: free it before ds.
// Returns NULL if ds has no samples in that split (always, for static datasets).
Dataset* datasetSplit(Dataset *ds, DatasetSplit split);

// Dataset access functions
float* datasetGetSample(Dataset *ds, int idx);
int datasetGetLabel(Dataset *ds, int idx);
int datasetGetNumSamples(Dataset *ds);

// Get a sample for a specific class (for testing - returns first variant)
float* datasetGetSampleForClass(Dataset *ds, int classIdx);

// Dataset cleanup
void datasetFree(Dataset *ds);

// Character maps (shared constants)
extern const char *CHARMAP_DIGITS;
extern const char *CHARMAP_ALPHA;

#endif // _DATASET_H