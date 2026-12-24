/**
 * @file
 * @brief Datasets: samples with their labels, in memory, from PNG files or from the image of a phrase.
 */
#ifndef _DATASET_H
#define _DATASET_H

#include "../core/Arena.h"
#include "../image/Segmenter.h"

/** Kinds of dataset. */
typedef enum {
    DATASET_MEMORY,    ///< In-memory array (like digits or alphabet)
    DATASET_PNG,       ///< PNG files from directory
    DATASET_PHRASE     ///< Single phrase image (for recognition)
} DatasetType;

/**
 * Which fonts a sample comes from. Splitting by font (not by image) keeps near-identical renderings of one
 * font out of both sides.
 */
typedef enum {
    SPLIT_TRAIN,       ///< Training
    SPLIT_VAL,         ///< Tuning and early stopping
    SPLIT_TEST,        ///< Final numbers only
    SPLIT_ALL          ///< Every sample
} DatasetSplit;

/** A dataset of any kind. The strings are not owned by it, except the path of a phrase. */
typedef struct {
    DatasetType type;  ///< Kind; tells which part of the union is used
    
    // Common fields
    int inputSize;      ///< Size of each sample (25, 64, 256, etc.)
    int outputSize;     ///< Number of classes (10, 62, etc.)
    int gridSize;       ///< Grid dimension (5, 8, 16, etc.)
    const char *name;   ///< Dataset name (e.g., "DIGITS", "ALPHANUMERIC")
    const char *saveFile; ///< Model save path
    const char *charMap;  ///< Character mapping string
    int isStatic;       ///< 1 if static in-memory, 0 if PNG
    
    // Type-specific data
    union {
        struct {
            float *data;              ///< For DATASET_MEMORY (flat array)
        } memory;                     ///< For DATASET_MEMORY
        
        struct {
            float **samples;          ///< For DATASET_PNG (array of sample pointers)
            int *labels;              ///< Label for each sample (class index)
            unsigned char *splits;    ///< DatasetSplit of each sample, from its font name
            int ownsSamples;          ///< 0 for datasetSplit() views, which borrow samples
            int numSamples;           ///< Total number of loaded samples (all variants)
            int capacity;             ///< Allocated capacity
        } png;                        ///< For DATASET_PNG
        
        struct {
            CharSequence *sequence;   ///< For DATASET_PHRASE
            char *imagePath;          ///< Path to phrase image
        } phrase;                     ///< For DATASET_PHRASE
    };
} Dataset;

/**
 * Dataset over an array with one sample per class, in the order of the classes.
 * @param inputSize  Values per sample.
 * @param outputSize  Number of classes.
 * @param gridSize  Side of a sample.
 * @param data  Samples [outputSize x inputSize]; stays with the caller.
 * @param name,saveFile,charMap  Strings that must outlive the dataset: its name, the path of its model and
 *     the character of each class.
 * @return The dataset, to free with datasetFree(), or NULL if out of memory.
 */
Dataset* datasetCreateMemory(int inputSize, int outputSize, int gridSize,
                            float *data, const char *name, 
                            const char *saveFile, const char *charMap);

/**
 * Loads every image of a folder, prepared by imagePreprocess(): dir/A/Font_N.png, or an older flat layout.
 * Missing classes are left out.
 * @param dir  Folder.
 * @param gridSize  Side of a sample.
 * @param outputSize  Number of classes.
 * @param name,saveFile,charMap  Strings that must outlive the dataset: its name, the path of its model and
 *     the character of each class.
 * @return The dataset, to free with datasetFree(), possibly without samples, or NULL if out of memory.
 */
Dataset* datasetCreatePNG(const char *dir, int gridSize, 
                         int outputSize, const char *name,
                         const char *saveFile, const char *charMap);

/**
 * Loads the image of a phrase and cuts it into characters.
 * @param imagePath  Image; the path is copied.
 * @param gridSize  Side of a sample.
 * @param modelFile,charMap  Strings that must outlive the dataset: the path of its model and the character of
 *     each class.
 * @return The dataset, to free with datasetFree(), or NULL with a message if the image cannot be loaded or
 *     segmented.
 */
Dataset* datasetCreatePhrase(const char *imagePath, int gridSize,
                            const char *modelFile, const char *charMap);

/**
 * Split a PNG file belongs to, from its "Font_N.png" name without folder. Unknown fonts are training data.
 */
DatasetSplit datasetSplitForFile(const char *filename);

/**
 * View over one split of a PNG dataset. It borrows ds's samples: free it before ds.
 * @return The view, to free with datasetFree(), or NULL if ds has no samples in that split (always, for
 *     static datasets) or memory runs out.
 */
Dataset* datasetSplit(Dataset *ds, DatasetSplit split);

/**
 * A sample. In a phrase, spaces and newlines have none.
 * @return inputSize values that belong to the dataset, or NULL if idx is out of range.
 */
float* datasetGetSample(Dataset *ds, int idx);
/**
 * Class of a sample.
 * @return The class, or -1 if idx is out of range or the dataset is a phrase.
 */
int datasetGetLabel(Dataset *ds, int idx);
/** Number of samples; in a phrase, with spaces and newlines. 0 for NULL. */
int datasetGetNumSamples(Dataset *ds);

/**
 * Gets a sample for a specific class (for testing - returns first variant).
 * @return inputSize values that belong to the dataset, or NULL if there is none.
 */
float* datasetGetSampleForClass(Dataset *ds, int classIdx);

/**
 * Frees a dataset and the samples it owns; not those of a memory dataset, nor those a view borrows. NULL is
 * allowed.
 */
void datasetFree(Dataset *ds);

/** Characters of the digits datasets, in class order. */
extern const char *CHARMAP_DIGITS;
/** Characters of the alphanumeric datasets, in class order: digits, capitals, small letters. */
extern const char *CHARMAP_ALPHA;

#endif // _DATASET_H