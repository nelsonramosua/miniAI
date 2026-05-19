#include "../../../headers/cli/Commands.h"
#include "../../../headers/dataset/Dataset.h"
#include "../../../headers/core/ModelInterface.h"
#include "../../../headers/image/Segmenter.h"
#include "../../../AIHeader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern TrainingConfig g_trainConfig;
extern void loadBestConfig(const char *configFile);

int cmdRecognize(const CommandArgs *args) {
    printf("=== PHRASE RECOGNITION MODE ===\n\n");
    
    if (!args->imageFile) {
        fprintf(stderr, "Error: recognize command requires --image option\n");
        return 1;
    }
    
    if (!args->modelFile) {
        fprintf(stderr, "Error: recognize command requires --model option\n");
        return 1;
    }
    
    // Create arenas
    Arena *perm = arenaInit(8 * MB);
    Arena *scratch = arenaInit(2 * MB);
    
    if (!perm || !scratch) {
        fprintf(stderr, "Error: Could not allocate memory\n");
        return 1;
    }
    
    // Determine character map and output size
    const char *charMap;
    int outputSize;
    
    if (args->dataset == DATASET_SPEC_DIGITS) {
        charMap = CHARMAP_DIGITS;
        outputSize = 10;
    } else {
        charMap = CHARMAP_ALPHA;
        outputSize = 62;
    }
    
    int inputSize = args->gridSize * args->gridSize;
    
    // Create phrase dataset (segments the image)
    printf("Loading and segmenting phrase from: %s\n", args->imageFile);
    Dataset *ds = datasetCreatePhrase(args->imageFile, args->gridSize, args->modelFile, charMap);
    
    if (!ds) {
        fprintf(stderr, "Error: Could not load or segment phrase\n");
        arenaFree(perm);
        arenaFree(scratch);
        return 1;
    }
    
<<<<<<< HEAD
    printf("Grid: %dx%d (%d inputs per character)\n", args.gridSize, args.gridSize, inputSize);
    printf("Model type: %s\n\n", modelTypeName(args.modelType));
=======
    printf("Grid: %dx%d (%d inputs per character)\n\n", args->gridSize, args->gridSize, inputSize);
>>>>>>> b9a5f14e4518de7e05b7099a26e6588ee1628b32

    // Load config file if provided, or use default config for this model
    if (args->configFile) {
        loadBestConfig(args->configFile);
    } else {
        // Auto-detect config file based on model name
        const char *configFile = NULL;
        if (strstr(args->modelFile, "alpha_brain_png")) {
            configFile = "IO/configs/best_config_alpha_png.txt";
        } else if (strstr(args->modelFile, "alpha_brain")) {
            fprintf(stdout, "Can not use static model for PNG. Using alphaPNG.");
            configFile = "IO/configs/best_config_alpha_png.txt";
        } else if (strstr(args->modelFile, "digit_brain_png")) {
            configFile = "IO/configs/best_config_digits_png.txt";
        } else if (strstr(args->modelFile, "digit_brain")) {
            fprintf(stdout, "Can not use static model for PNG. Using digitsPNG.");
            configFile = "IO/configs/best_config_digits_png.txt";
        }

        if (configFile) {
            loadBestConfig(configFile);
            printf("Auto-loaded config from: %s\n", configFile);
        }
    }
    
    // Create and load model using new interface
    BaseModel *model = createModel(perm, args.modelType, inputSize, g_trainConfig.hiddenSize, outputSize);
    
    if (!model) {
        fprintf(stderr, "Error: Could not create model\n");
        datasetFree(ds);
        arenaFree(perm);
        arenaFree(scratch);
        return 1;
    }
    
<<<<<<< HEAD
    printf("Loading model from %s\n", args.modelFile);
    if (modelLoadBase(model, args.modelFile) != 0) {
=======
    printf("Loading model from %s\n", args->modelFile);
    if (modelLoad(model, args->modelFile) != 0) {
>>>>>>> b9a5f14e4518de7e05b7099a26e6588ee1628b32
        fprintf(stderr, "Error: Could not load model\n");
        datasetFree(ds);
        arenaFree(perm);
        arenaFree(scratch);
        return 1;
    }
    
    // Recognize each character
    char *phrase = (char*)malloc(ds->phrase.sequence->count + 1);
    float *confidences = (float*)malloc(ds->phrase.sequence->count * sizeof(float));
    
    if (!phrase || !confidences) {
        fprintf(stderr, "Error: Could not allocate memory for results\n");
        datasetFree(ds);
        arenaFree(perm);
        arenaFree(scratch);
        return 1;
    }

    // Debug: print first few characters if verbose
    if (args.verbose && ds->phrase.sequence->count > 0) {
        printf("\n--- Debug: First 5 extracted characters ---\n");
        for (int dbgIdx = 0; dbgIdx < 5 && dbgIdx < ds->phrase.sequence->count; dbgIdx++) {
            if (charSequenceIsSpace(ds->phrase.sequence, dbgIdx)) {
                printf("Char %d: [SPACE]\n", dbgIdx);
                continue;
            }
            if (charSequenceIsNewline(ds->phrase.sequence, dbgIdx)) {
                printf("Char %d: [NEWLINE]\n", dbgIdx);
                continue;
            }
            printf("Char %d:\n", dbgIdx);
            float *charData = ds->phrase.sequence->chars[dbgIdx];
            for (int y = 0; y < args.gridSize; y++) {
                printf("  ");
                for (int x = 0; x < args.gridSize; x++) {
                    float v = charData[y * args.gridSize + x];
                    printf("%c", v > 0.5f ? '#' : '.');
                }
                printf("\n");
            }
            printf("\n");
        }
    }
    
    printf("\n========================================\n");
    printf("         RECOGNIZED PHRASE\n");
    printf("========================================\n\n");
    
    int phraseLen = 0;
    for (int i = 0; i < ds->phrase.sequence->count; i++) {
        arenaReset(scratch);
        
        // Check for space
        if (charSequenceIsSpace(ds->phrase.sequence, i)) {
            phrase[phraseLen++] = ' ';
            confidences[i] = 0;
            continue;
        }
        
        // Check for newline
        if (charSequenceIsNewline(ds->phrase.sequence, i)) {
            phrase[phraseLen++] = '\n';
            confidences[i] = 0;
            continue;
        }
        
        // Create input tensor
        Tensor *input = tensorAlloc(scratch, inputSize, 1);
        memcpy(input->data, ds->phrase.sequence->chars[i], inputSize * sizeof(float));
        
        // Predict using new interface
        float conf;
        int prediction = modelPredict(model, input, scratch, &conf);
        
        phrase[phraseLen++] = charMap[prediction];
        confidences[i] = conf;
    }
    phrase[phraseLen] = '\0';
    
    // Display result
    printf("  \"%s\"\n\n", phrase);
    
    // Show character details
    printf("--- Character Details ---\n");
    printf("Pos | Char | Confidence\n");
    printf("----|------|------------\n");
    
    for (int i = 0; i < ds->phrase.sequence->count; i++) {
        if (charSequenceIsSpace(ds->phrase.sequence, i)) {
            printf("%3d |      | (space)\n", i);
        } else if (charSequenceIsNewline(ds->phrase.sequence, i)) {
            printf("%3d |  \\n  | (newline)\n", i);
        } else {
            printf("%3d |  %c   |   %.2f%%\n", i, phrase[i], confidences[i] * 100);
        }
    }
    
    printf("\n========================================\n");
    
    // Cleanup
    free(phrase);
    free(confidences);
    datasetFree(ds);
    arenaFree(perm);
    arenaFree(scratch);
    
    return 0;
}