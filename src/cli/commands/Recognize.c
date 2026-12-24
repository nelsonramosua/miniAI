/**
 * @file
 * @brief The recognize command: reads the text of an image.
 */
#include "../../../headers/cli/Commands.h"
#include "../../../headers/cli/Common.h"
#include "../../../headers/dataset/Metrics.h"
#include "../../../headers/dataset/TestUtils.h"
#include "../../../headers/core/ModelInterface.h"
#include "../../../headers/core/models/LineReader.h"
#include "../../../headers/utils/TextEncoding.h"
#include "../../../headers/image/ImageLoader.h"
#include "../../../headers/image/Segmenter.h"
#include "../../../AIHeader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * Prints the lines of an image as JSON. Only JSON goes to the standard output, so other programs can read it.
 * @param model  Line reader.
 * @param img  Image; stays with the caller.
 * @param photo  1 to read it as a photographed page, 0 to decide from the image.
 * @param scratch  Working memory.
 * @return 0 on success, 1 on failure.
 */
static int recognizeJson(BaseModel *model, RawImage *img, int photo, Arena *scratch) {
    int count = 0;
    TextLine *lines = photo ? lineReaderReadPhoto(model, img, scratch, &count) : lineReaderReadAny(model, img, scratch, &count);
    char *json = lines ? textLinesToJson(lines, count, img->width, img->height) : NULL;
    if (json) printf("%s\n", json);
    else fprintf(stderr, "Error: Could not read the image\n");
    int failed = json == NULL;
    free(json);
    textLinesFree(lines, count);
    return failed;
}

/**
 * Reads an image with a line reader and prints its text, as JSON with --json. With --verbose it adds the
 * confidence of each character.
 * @return 0 on success, 1 on failure.
 */
static int recognizeLines(const CommandArgs *args, BaseModel *model, Arena *scratch) {
    RawImage *img = imageLoad(args->imageFile);
    if (!img) { fprintf(stderr, "Error: Could not load %s\n", args->imageFile); return 1; }
    if (args->json) {
        int failed = recognizeJson(model, img, args->photo, scratch);
        imageFree(img);
        return failed;
    }
    float *confidences = NULL;
    int count = 0;
    TextLine *lines = args->photo ? lineReaderReadPhoto(model, img, scratch, &count) : lineReaderReadAny(model, img, scratch, &count);
    char *text = lines ? textLinesToText(lines, count, &confidences) : NULL;
    textLinesFree(lines, count);
    imageFree(img);
    if (!text) { fprintf(stderr, "Error: Could not read the image\n"); return 1; }
    char *shown = textToUtf8(text);
    if (shown) printf("\n%s\n", shown);
    free(shown);
    for (int i = 0; args->verbose && confidences && text[i]; i++)
        if (text[i] != ' ' && text[i] != '\n') {
            char *one = textToUtf8((char[]){ text[i], '\0' });
            if (one) printf("%3d |  %s   |   %.2f%%\n", i, one, confidences[i] * 100);
            free(one);
        }
    free(text);
    free(confidences);
    return 0;
}

int cmdRecognize(const CommandArgs *args) {
    if (!args->json) printf("=== PHRASE RECOGNITION MODE ===\n\n");
    
    if (!args->imageFile) {
        fprintf(stderr, "Error: recognize command requires --image option\n");
        return 1;
    }
    
    if (!args->modelFile) {
        fprintf(stderr, "Error: recognize command requires --model option\n");
        return 1;
    }
    
    // Create arenas
    Arena *perm = arenaInit(MODEL_ARENA);
    Arena *scratch = arenaInit(READ_ARENA);
    
    if (!perm || !scratch) {
        fprintf(stderr, "Error: Could not allocate memory\n");
        return 1;
    }
    
    BaseModel *model = openTrainedModel(args, perm);
    if (!model) {
        arenaFree(perm);
        arenaFree(scratch);
        return 1;
    }
    if (model->type == MODEL_LINE) {
        int failed = recognizeLines(args, model, scratch);
        arenaFree(perm);
        arenaFree(scratch);
        return failed;
    }
    if (args->json || args->photo) {
        fprintf(stderr, "Error: %s needs a line reader model (train --lines)\n", args->json ? "--json" : "--photo");
        arenaFree(perm);
        arenaFree(scratch);
        return 1;
    }

    const char *charMap = charMapFor(args);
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
    
    printf("Grid: %dx%d (%d inputs per character)\n", args->gridSize, args->gridSize, inputSize);
    printf("\n");

    // Recognize each character
    float *confidences = (float*)malloc(ds->phrase.sequence->count * sizeof(float));
    char *phrase = confidences ? recognizeSequence(model, ds->phrase.sequence, charMap, scratch, confidences) : NULL;
    
    if (!phrase || !confidences) {
        fprintf(stderr, "Error: Could not recognize phrase\n");
        free(phrase);
        free(confidences);
        datasetFree(ds);
        arenaFree(perm);
        arenaFree(scratch);
        return 1;
    }

    // Debug: print first few characters if verbose
    if (args->verbose && ds->phrase.sequence->count > 0) {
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
            for (int y = 0; y < args->gridSize; y++) {
                printf("  ");
                for (int x = 0; x < args->gridSize; x++) {
                    float v = charData[y * args->gridSize + x];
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