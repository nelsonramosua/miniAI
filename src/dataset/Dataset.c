/**
 * @file
 * @brief Datasets in memory, from PNG files and from the image of a phrase.
 */
#include "../../headers/dataset/Dataset.h"
#include "../../headers/image/ImageLoader.h"
#include "../../headers/image/ImagePreprocess.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <dirent.h>
#include <strings.h>

const char *CHARMAP_DIGITS = "0123456789";
const char *CHARMAP_ALPHA = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

// ===== MEMORY DATASET =====

Dataset* datasetCreateMemory(int inputSize, int outputSize, int gridSize,
                            float *data, const char *name, 
                            const char *saveFile, const char *charMap) {
    Dataset *ds = (Dataset*)malloc(sizeof(Dataset));
    if (!ds) return NULL;
    
    ds->type = DATASET_MEMORY;
    ds->inputSize = inputSize;
    ds->outputSize = outputSize;
    ds->gridSize = gridSize;
    ds->name = name;
    ds->saveFile = saveFile;
    ds->charMap = charMap;
    ds->isStatic = 1;  // Static in-memory dataset
    ds->memory.data = data;
    
    return ds;
}

// ===== PNG DATASET =====

/**
 * Loads a single image and prepares it.
 * @return targetSize x targetSize floats, to free(), or NULL on failure.
 */
static float* loadAndPreprocess(const char *filename, PreprocessConfig cfg) {
    RawImage *img = imageLoad(filename);
    if (!img) return NULL;
    
    float *processed = imagePreprocess(img, cfg);
    imageFree(img);
    return processed;
}

/**
 * Held-out fonts for validation, by the start of their file names.
 * Lookalikes must stay on the same side, or the split leaks: Liberation Sans/Serif are drawn after
 * Arial/Times, so all four are training fonts. Downloaded fonts carry their split in the name
 * (tools/googleFonts.tsv).
 */
static const char *VAL_FONTS[]  = { "val-", "Comic", "Courier", "FreeMono", "Noto" };
/** Held-out fonts for the final test, by the start of their file names. See VAL_FONTS. */
static const char *TEST_FONTS[] = { "test-", "Georgia", "Trebuc", "Ubuntu", "Roboto" };

/** Whether a file name starts with one of `count` names, ignoring case. */
static int hasFontPrefix(const char *filename, const char *const *fonts, size_t count) {
    for (size_t i = 0; i < count; i++)
        if (strncasecmp(filename, fonts[i], strlen(fonts[i])) == 0) return 1;
    return 0;
}

DatasetSplit datasetSplitForFile(const char *filename) {
    if (hasFontPrefix(filename, VAL_FONTS, sizeof(VAL_FONTS) / sizeof(VAL_FONTS[0]))) return SPLIT_VAL;
    if (hasFontPrefix(filename, TEST_FONTS, sizeof(TEST_FONTS) / sizeof(TEST_FONTS[0]))) return SPLIT_TEST;
    return SPLIT_TRAIN;
}

/**
 * Allocates the sample arrays. After a failure datasetFree() still works.
 * @return 0 on success, -1 if out of memory.
 */
static int pngAllocArrays(Dataset *ds, int capacity) {
    ds->png.samples = malloc((size_t)capacity * sizeof(float*));
    ds->png.labels = malloc((size_t)capacity * sizeof(int));
    ds->png.splits = malloc((size_t)capacity);
    ds->png.numSamples = 0;
    ds->png.capacity = capacity;
    return (ds->png.samples && ds->png.labels && ds->png.splits) ? 0 : -1;
}

/**
 * Appends a sample, growing the arrays as needed. The dataset takes over the sample only on success.
 * @return 0 on success, -1 if out of memory.
 */
static int pngAppend(Dataset *ds, float *sample, int label, DatasetSplit split) {
    if (ds->png.numSamples >= ds->png.capacity) {
        int capacity = ds->png.capacity * 2;
        float **samples = realloc(ds->png.samples, (size_t)capacity * sizeof(float*));
        if (samples) ds->png.samples = samples;
        int *labels = realloc(ds->png.labels, (size_t)capacity * sizeof(int));
        if (labels) ds->png.labels = labels;
        unsigned char *splits = realloc(ds->png.splits, (size_t)capacity);
        if (splits) ds->png.splits = splits;
        if (!samples || !labels || !splits) return -1;
        ds->png.capacity = capacity;
    }
    int n = ds->png.numSamples++;
    ds->png.samples[n] = sample;
    ds->png.labels[n] = label;
    ds->png.splits[n] = (unsigned char)split;
    return 0;
}

/**
 * Loads one file if it exists.
 * @return 1 if added, 0 if missing or unreadable, -1 if out of memory.
 */
static int pngAddFile(Dataset *ds, const char *path, int label, PreprocessConfig cfg) {
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    float *sample = loadAndPreprocess(path, cfg);
    if (!sample) return 0;

    const char *slash = strrchr(path, '/');
    if (pngAppend(ds, sample, label, datasetSplitForFile(slash ? slash + 1 : path)) != 0) {
        free(sample);
        return -1;
    }
    return 1;
}

/** Whether the name of a directory entry ends in .png, for scandir(). */
static int isPngFile(const struct dirent *entry) {
    size_t len = strlen(entry->d_name);
    return len >= 5 && strcmp(entry->d_name + len - 4, ".png") == 0;
}

/**
 * Orders directory entries by name. Directory order varies between machines; a fixed order keeps --seed
 * meaningful.
 */
static int byName(const struct dirent **a, const struct dirent **b) {
    return strcmp((*a)->d_name, (*b)->d_name);
}

/**
 * Loads every image of one class.
 * @param ds  Dataset to add to.
 * @param dir  Folder of the dataset.
 * @param c  Character, which names the files.
 * @param label  Its class.
 * @param cfg  How to prepare the images.
 * @return How many, or -1 if out of memory.
 */
static int pngLoadClass(Dataset *ds, const char *dir, char c, int label, PreprocessConfig cfg) {
    char path[1024];
    int loaded = 0;

    // dir/A/Font_N.png
    snprintf(path, sizeof(path), "%s/%c", dir, c);
    struct dirent **entries = NULL;
    int n = scandir(path, &entries, isPngFile, byName);
    int failed = 0;
    for (int i = 0; i < n; i++) {
        snprintf(path, sizeof(path), "%s/%c/%s", dir, c, entries[i]->d_name);
        free(entries[i]);
        int added = failed ? 0 : pngAddFile(ds, path, label, cfg);
        if (added < 0) failed = 1;
        else loaded += added;
    }
    if (n >= 0) free(entries);
    if (failed) return -1;
    if (loaded > 0) return loaded;

    // Older flat layout: dir/A.png, or dir/065_A.png and dir/065_A_vN.png for 16x16
    if (ds->gridSize != 16) {
        snprintf(path, sizeof(path), "%s/%c.png", dir, c);
        return pngAddFile(ds, path, label, cfg);
    }
    snprintf(path, sizeof(path), "%s/%03d_%c.png", dir, (int)c, c);
    loaded = pngAddFile(ds, path, label, cfg);
    for (int v = 1; loaded >= 0 && v <= 50; v++) {
        snprintf(path, sizeof(path), "%s/%03d_%c_v%d.png", dir, (int)c, c, v);
        int added = pngAddFile(ds, path, label, cfg);
        if (added < 0) return -1;
        if (added == 0) break;
        loaded++;
    }
    return loaded;
}

Dataset* datasetCreatePNG(const char *dir, int gridSize, 
                         int outputSize, const char *name,
                         const char *saveFile, const char *charMap) {
    Dataset *ds = (Dataset*)calloc(1, sizeof(Dataset));
    if (!ds) return NULL;
    
    ds->type = DATASET_PNG;
    ds->inputSize = gridSize * gridSize;
    ds->outputSize = outputSize;
    ds->gridSize = gridSize;
    ds->name = name;
    ds->saveFile = saveFile;
    ds->charMap = charMap;
    ds->png.ownsSamples = 1;
    
    int numChars = (int)strlen(charMap);
    PreprocessConfig cfg = {
        .targetSize = gridSize,
        .threshold = 0.5f,
        .invertColors = -1  // auto-detect; output is always ink = 1
    };

    int classesLoaded = 0;
    int ok = pngAllocArrays(ds, numChars * 20) == 0;
    for (int i = 0; ok && i < numChars; i++) {
        int loaded = pngLoadClass(ds, dir, charMap[i], i, cfg);
        ok = loaded >= 0;
        classesLoaded += loaded > 0;
    }
    if (!ok) {
        fprintf(stderr, "Error: Out of memory loading %s\n", dir);
        datasetFree(ds);
        return NULL;
    }
    
    printf("Loaded %d samples (%d classes) from %s\n", ds->png.numSamples, classesLoaded, dir);
    return ds;
}

Dataset* datasetSplit(Dataset *ds, DatasetSplit split) {
    if (!ds || ds->type != DATASET_PNG) return NULL;

    int count = 0;
    for (int i = 0; i < ds->png.numSamples; i++)
        count += split == SPLIT_ALL || ds->png.splits[i] == split;
    if (count == 0) return NULL;

    Dataset *view = malloc(sizeof(Dataset));
    if (!view) return NULL;
    *view = *ds;
    view->png.ownsSamples = 0;
    if (pngAllocArrays(view, count) != 0) { datasetFree(view); return NULL; }

    for (int i = 0; i < ds->png.numSamples; i++)
        if (split == SPLIT_ALL || ds->png.splits[i] == split)
            pngAppend(view, ds->png.samples[i], ds->png.labels[i], ds->png.splits[i]);
    return view;
}

// ===== PHRASE DATASET =====

Dataset* datasetCreatePhrase(const char *imagePath, int gridSize,
                            const char *modelFile, const char *charMap) {
    Dataset *ds = (Dataset*)malloc(sizeof(Dataset));
    if (!ds) return NULL;
    
    ds->type = DATASET_PHRASE;
    ds->inputSize = gridSize * gridSize;
    ds->outputSize = (int)strlen(charMap);
    ds->gridSize = gridSize;
    ds->name = "PHRASE";
    ds->saveFile = modelFile;
    ds->charMap = charMap;
    ds->isStatic = 0;  // Phrase uses PNG processing, not static
    
    // Load image
    RawImage *img = imageLoad(imagePath);
    if (!img) {
        fprintf(stderr, "Error: Could not load image %s\n", imagePath);
        free(ds);
        return NULL;
    }
    
    // Segment phrase
    SegmenterConfig cfg = defaultSegmenterConfig(gridSize);
    CharSequence *seq = segmentPhrase(img, cfg);
    imageFree(img);
    
    if (!seq) {
        fprintf(stderr, "Error: Could not segment phrase from %s\n", imagePath);
        free(ds);
        return NULL;
    }
    
    printf("Segmented %d elements (chars + spaces + newlines)\n", seq->count);
    ds->phrase.sequence = seq;
    ds->phrase.imagePath = strdup(imagePath);
    
    return ds;
}

// ===== DATASET ACCESS =====

float* datasetGetSample(Dataset *ds, int idx) {
    if (!ds) return NULL;
    
    switch(ds->type) {
        case DATASET_MEMORY:
            if (idx < 0 || idx >= ds->outputSize) return NULL;
            return ds->memory.data + (idx * ds->inputSize);
            
        case DATASET_PNG:
            if (idx < 0 || idx >= ds->png.numSamples) return NULL;
            return ds->png.samples[idx];
            
        case DATASET_PHRASE:
            if (idx < 0 || idx >= ds->phrase.sequence->count) return NULL;
            return ds->phrase.sequence->chars[idx];
            
        default:
            return NULL;
    }
}

int datasetGetLabel(Dataset *ds, int idx) {
    if (!ds) return -1;
    
    switch(ds->type) {
        case DATASET_MEMORY:
            // For memory datasets, idx IS the label
            if (idx < 0 || idx >= ds->outputSize) return -1;
            return idx;
            
        case DATASET_PNG:
            if (idx < 0 || idx >= ds->png.numSamples) return -1;
            return ds->png.labels[idx];
            
        case DATASET_PHRASE:
            // Phrase samples don't have training labels
            return -1;
            
        default:
            return -1;
    }
}

int datasetGetNumSamples(Dataset *ds) {
    if (!ds) return 0;
    
    switch(ds->type) {
        case DATASET_MEMORY:
            return ds->outputSize;
            
        case DATASET_PNG:
            return ds->png.numSamples;
            
        case DATASET_PHRASE:
            return ds->phrase.sequence ? ds->phrase.sequence->count : 0;
            
        default:
            return 0;
    }
}

float* datasetGetSampleForClass(Dataset *ds, int classIdx) {
    if (!ds || classIdx < 0 || classIdx >= ds->outputSize) return NULL;
    
    switch(ds->type) {
        case DATASET_MEMORY:
            // For memory datasets, classIdx directly maps to sample
            return ds->memory.data + (classIdx * ds->inputSize);
            
        case DATASET_PNG:
            // Find first sample with matching label
            for (int i = 0; i < ds->png.numSamples; i++) {
                if (ds->png.labels[i] == classIdx) {
                    return ds->png.samples[i];
                }
            }
            return NULL;  // No sample found for this class
            
        case DATASET_PHRASE:
            // Not applicable for phrase datasets
            return NULL;
            
        default:
            return NULL;
    }
}

// ===== CLEANUP =====

void datasetFree(Dataset *ds) {
    if (!ds) return;
    
    switch(ds->type) {
        case DATASET_MEMORY:
            // Memory dataset doesn't own the data pointer
            break;
            
        case DATASET_PNG:
            if (ds->png.samples && ds->png.ownsSamples)
                for (int i = 0; i < ds->png.numSamples; i++) free(ds->png.samples[i]);
            free(ds->png.samples);
            free(ds->png.labels);
            free(ds->png.splits);
            break;
            
        case DATASET_PHRASE:
            if (ds->phrase.sequence) {
                freeCharSequence(ds->phrase.sequence);
            }
            free(ds->phrase.imagePath);
            break;
    }
    
    free(ds);
}
