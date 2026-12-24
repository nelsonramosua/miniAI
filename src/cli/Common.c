/**
 * @file
 * @brief What the commands share: opening datasets, splits, configurations and models.
 */
#include "../../headers/cli/Common.h"
#include "../../headers/dataset/TestUtils.h"
#include "../../headers/core/Language.h"
#include "../../headers/core/Words.h"
#include "../../headers/core/models/LineReader.h"
#include "../../headers/image/LineImage.h"
#include "../../AIHeader.h"
#include "../../IO/MemoryDatasets.h"
#include <stdio.h>
#include <string.h>

const char* charMapFor(const CommandArgs *args) {
    return args->dataset == DATASET_SPEC_DIGITS ? CHARMAP_DIGITS : CHARMAP_ALPHA;
}

int preprocessFor(const CommandArgs *args) { return args->useStatic ? 0 : PREPROCESS_VERSION; }

Dataset* openDataset(const CommandArgs *args) {
    int isDigits = args->dataset == DATASET_SPEC_DIGITS;
    const char *charMap = charMapFor(args);
    const char *name = isDigits ? "DIGITS" : "ALPHANUMERIC";
    int classes = (int)strlen(charMap);
    Dataset *ds = NULL;

    if (args->useStatic) {
        int builtInGrid = isDigits ? 5 : 8;
        if (args->gridSize != builtInGrid) {
            fprintf(stderr, "Error: the static %s dataset is %dx%d, --grid %d does not apply\n",
                    isDigits ? "digits" : "alpha", builtInGrid, builtInGrid, args->gridSize);
            return NULL;
        }
        printf("Dataset: Static in-memory\n");
        ds = datasetCreateMemory(args->gridSize * args->gridSize, classes, args->gridSize,
                                 isDigits ? (float*)digits : (float*)dataset, name, args->modelFile, charMap);
    } else if (args->dataPath) {
        printf("Dataset: PNG from %s\n", args->dataPath);
        ds = datasetCreatePNG(args->dataPath, args->gridSize, classes, name, args->modelFile, charMap);
        if (ds && datasetGetNumSamples(ds) == 0) {
            fprintf(stderr, "Error: no images in %s. PNG datasets are not in git: run 'make dataset' first.\n",
                    args->dataPath);
            datasetFree(ds);
            return NULL;
        }
    } else {
        fprintf(stderr, "Error: No dataset specified (use --static or --data)\n");
        return NULL;
    }

    if (!ds) { fprintf(stderr, "Error: Could not create dataset\n"); return NULL; }
    printf("Grid: %dx%d (%d inputs)\nClasses: %d\n\n", args->gridSize, args->gridSize, ds->inputSize, classes);
    return ds;
}

Dataset* openEvalSplit(const CommandArgs *args, Dataset *ds, const char **splitName) {
    static const char *names[] = { "training fonts", "validation fonts", "test fonts", "all samples" };
    *splitName = names[args->split];
    if (args->split == SPLIT_ALL) return ds;

    Dataset *view = datasetSplit(ds, args->split);
    if (view) return view;

    if (!ds->isStatic) printf("Note: no %s in this dataset, evaluating on every image, including training ones.\n", *splitName);
    *splitName = names[SPLIT_ALL];
    return ds;
}

void loadConfigFor(const CommandArgs *args) {
    char path[256];
    if (args->configFile) {
        loadBestConfig(args->configFile);
        return;
    }
    bestConfigPath(path, sizeof(path), args->dataset == DATASET_SPEC_DIGITS, args->useStatic, args->modelType);
    loadBestConfig(path);
}

BaseModel* openTrainedModel(const CommandArgs *args, Arena *perm) {
    BaseModel *model = modelOpen(perm, args->modelFile);
    if (!model) return NULL;

    if (model->type == MODEL_LINE) {
        int reads = args->command == CMD_EVAL || args->command == CMD_RECOGNIZE || args->linesFolder;
        if (!reads || model->preprocess != LINE_PREPROCESS_VERSION || strcmp(model->charMap, CHARMAP_LINES) != 0) {
            fprintf(stderr, "Error: %s is a line reader %s\n", args->modelFile,
                    reads ? "of another miniAI version; train it again" : "and works with eval, recognize and train --lines only");
            return NULL;
        }
        if (!args->linesFolder) {
            wordsLoadBeside(args->modelFile);
            languageLoadBeside(args->modelFile);
        }
        if (!args->json) printf("Loaded %s model from %s\n", modelTypeName(model->type), args->modelFile);
        return model;
    }
    if (model->inputSize != args->gridSize * args->gridSize || strcmp(model->charMap, charMapFor(args)) != 0) {
        fprintf(stderr, "Error: %s reads %d inputs and %d characters; this command needs %d inputs and %d characters. "
                "Check --dataset, --grid and --static.\n", args->modelFile, model->inputSize, model->outputSize,
                args->gridSize * args->gridSize, (int)strlen(charMapFor(args)));
        return NULL;
    }
    if (args->hog && model->type != MODEL_HOG) {
        fprintf(stderr, "Error: %s was trained without --features hog\n", args->modelFile);
        return NULL;
    }
    if (model->preprocess != preprocessFor(args)) {
        fprintf(stderr, "Error: %s was trained on differently prepared images; train it again\n", args->modelFile);
        return NULL;
    }
    if (!args->json) printf("Loaded %s model from %s\n", modelTypeName(model->type), args->modelFile);
    return model;
}
