#include "../../headers/cli/Common.h"
#include "../../headers/dataset/TestUtils.h"
#include "../../AIHeader.h"
#include "../../IO/MemoryDatasets.h"
#include <stdio.h>
#include <string.h>

const char* charMapFor(const CommandArgs *args) {
    return args->dataset == DATASET_SPEC_DIGITS ? CHARMAP_DIGITS : CHARMAP_ALPHA;
}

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
    loadConfigFor(args);
    BaseModel *model = createModel(perm, args->modelType, args->gridSize * args->gridSize,
                                   g_trainConfig.hiddenSize, (int)strlen(charMapFor(args)));
    if (!model) { fprintf(stderr, "Error: Could not create model\n"); return NULL; }

    printf("Loading %s model from %s\n", modelTypeName(args->modelType), args->modelFile);
    if (modelLoadBase(model, args->modelFile) != 0) {
        fprintf(stderr, "Error: Could not load model\n");
        return NULL;
    }
    return model;
}
