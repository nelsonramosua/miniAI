#include "../../headers/dataset/Dataset.h"
#include "../../headers/image/ImageLoader.h"
#include "../../headers/image/ImagePreprocess.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <dirent.h>

// Character map constants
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

// Helper to load a single image and preprocess it
static float* loadAndPreprocess(const char *filename, PreprocessConfig cfg) {
    RawImage *img = imageLoad(filename);
    if (!img) return NULL;
    
    float *processed = imagePreprocess(img, cfg);
    imageFree(img);
    return processed;
}

Dataset* datasetCreatePNG(const char *dir, int gridSize, 
                         int outputSize, const char *name,
                         const char *saveFile, const char *charMap) {
    Dataset *ds = (Dataset*)malloc(sizeof(Dataset));
    if (!ds) return NULL;
    
    ds->type = DATASET_PNG;
    ds->inputSize = gridSize * gridSize;
    ds->outputSize = outputSize;
    ds->gridSize = gridSize;
    ds->name = name;
    ds->saveFile = saveFile;
    ds->charMap = charMap;
    ds->isStatic = 0;  // PNG dataset, not static
    
    int numChars = strlen(charMap);
    
    // Initial capacity: assume up to 20 variants per class
    int initialCapacity = numChars * 20;
    ds->png.samples = (float**)malloc(initialCapacity * sizeof(float*));
    ds->png.labels = (int*)malloc(initialCapacity * sizeof(int));
    if (!ds->png.samples || !ds->png.labels) {
        free(ds->png.samples);
        free(ds->png.labels);
        free(ds);
        return NULL;
    }
    
    ds->png.numSamples = 0;
    ds->png.capacity = initialCapacity;
    
    PreprocessConfig cfg = {
        .targetSize = gridSize,
        .threshold = 0.5f,
        .invertColors = -1  // auto-detect; output is always ink = 1
    };
    
    int classesLoaded = 0;
    
    for (int i = 0; i < numChars; i++) {
        char filename[1024];
        char c = charMap[i];
        int variantsForClass = 0;
        
        // === NEW: Try directory-based format first (e.g., dir/e/*.png) ===
        char charDir[512];
        snprintf(charDir, sizeof(charDir), "%s/%c", dir, c);
        
        struct stat st;
        if (stat(charDir, &st) == 0 && S_ISDIR(st.st_mode)) {
            // Scan directory for all PNG files
            DIR *d = opendir(charDir);
            if (d) {
                struct dirent *entry;
                while ((entry = readdir(d)) != NULL) {
                    // Check for .png extension
                    size_t len = strlen(entry->d_name);
                    if (len < 5) continue;
                    if (strcmp(entry->d_name + len - 4, ".png") != 0) continue;
                    
                    snprintf(filename, sizeof(filename), "%s/%s", charDir, entry->d_name);
                    
                    float *processed = loadAndPreprocess(filename, cfg);
                    if (processed) {
                        // Grow arrays if needed
                        if (ds->png.numSamples >= ds->png.capacity) {
                            ds->png.capacity *= 2;
                            float **tmpS = realloc(ds->png.samples, ds->png.capacity * sizeof(float*));
                            int   *tmpL  = realloc(ds->png.labels,  ds->png.capacity * sizeof(int));
                            if (!tmpS || !tmpL) { free(processed); break; }
                            ds->png.samples = tmpS;
                            ds->png.labels  = tmpL;
                        }
                        ds->png.samples[ds->png.numSamples] = processed;
                        ds->png.labels[ds->png.numSamples] = i;
                        ds->png.numSamples++;
                        variantsForClass++;
                    }
                }
                closedir(d);
            }
        }
        
        // === OLD: Fall back to flat file format (048_0.png) ===
        if (variantsForClass == 0) {
            if (gridSize == 16) {
                snprintf(filename, sizeof(filename), "%s/%03d_%c.png", dir, (int)c, c);
            } else {
                snprintf(filename, sizeof(filename), "%s/%c.png", dir, c);
            }
            
            if (stat(filename, &st) == 0) {
                float *processed = loadAndPreprocess(filename, cfg);
                if (processed) {
                    if (ds->png.numSamples >= ds->png.capacity) {
                        ds->png.capacity *= 2;
                        float **tmpS = realloc(ds->png.samples, ds->png.capacity * sizeof(float*));
                        int   *tmpL  = realloc(ds->png.labels,  ds->png.capacity * sizeof(int));
                        if (!tmpS || !tmpL) { free(processed); break; }
                        ds->png.samples = tmpS;
                        ds->png.labels  = tmpL;
                    }
                    ds->png.samples[ds->png.numSamples] = processed;
                    ds->png.labels[ds->png.numSamples] = i;
                    ds->png.numSamples++;
                    variantsForClass++;
                }
            }
            
            // Try variant format: 048_0_v1.png, etc.
            if (gridSize == 16) {
                for (int v = 1; v <= 50; v++) {
                    snprintf(filename, sizeof(filename), "%s/%03d_%c_v%d.png", dir, (int)c, c, v);
                    if (stat(filename, &st) != 0) break;
                    
                    float *processed = loadAndPreprocess(filename, cfg);
                    if (processed) {
                        if (ds->png.numSamples >= ds->png.capacity) {
                            ds->png.capacity *= 2;
                            float **tmpS = realloc(ds->png.samples, ds->png.capacity * sizeof(float*));
                            int   *tmpL  = realloc(ds->png.labels,  ds->png.capacity * sizeof(int));
                            if (!tmpS || !tmpL) { free(processed); break; }
                            ds->png.samples = tmpS;
                            ds->png.labels  = tmpL;
                        }
                        ds->png.samples[ds->png.numSamples] = processed;
                        ds->png.labels[ds->png.numSamples] = i;
                        ds->png.numSamples++;
                        variantsForClass++;
                    }
                }
            }
        }
        
        if (variantsForClass > 0) {
            classesLoaded++;
        }
    }
    
    printf("Loaded %d samples (%d classes) from %s\n", ds->png.numSamples, classesLoaded, dir);
    
    return ds;
}

// ===== PHRASE DATASET =====

Dataset* datasetCreatePhrase(const char *imagePath, int gridSize,
                            const char *modelFile, const char *charMap) {
    Dataset *ds = (Dataset*)malloc(sizeof(Dataset));
    if (!ds) return NULL;
    
    ds->type = DATASET_PHRASE;
    ds->inputSize = gridSize * gridSize;
    ds->outputSize = strlen(charMap);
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
            if (ds->png.samples) {
                for (int i = 0; i < ds->png.numSamples; i++) {
                    if (ds->png.samples[i]) {
                        free(ds->png.samples[i]);
                    }
                }
                free(ds->png.samples);
            }
            if (ds->png.labels) {
                free(ds->png.labels);
            }
            break;
            
        case DATASET_PHRASE:
            if (ds->phrase.sequence) {
                freeCharSequence(ds->phrase.sequence);
            }
            if (ds->phrase.imagePath) {
                free(ds->phrase.imagePath);
            }
            break;
    }
    
    free(ds);
}