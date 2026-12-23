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

static void printJsonText(const char *text) {
    char *utf8 = textToUtf8(text);
    putchar('"');
    for (const char *c = utf8 ? utf8 : ""; *c; c++) {
        if (*c == '"' || *c == '\\') printf("\\%c", *c);
        else if ((unsigned char)*c < 0x20) printf("\\u%04x", *c);
        else putchar(*c);
    }
    putchar('"');
    free(utf8);
}

// Only JSON goes to the standard output, so other programs can read it
static int recognizeJson(BaseModel *model, RawImage *img, Arena *scratch) {
    int count = 0;
    TextLine *lines = lineReaderReadLines(model, img, scratch, &count);
    if (!lines) { fprintf(stderr, "Error: Could not read the image\n"); return 1; }
    printf("{\"width\": %d, \"height\": %d, \"lines\": [", img->width, img->height);
    for (int i = 0; i < count; i++) {
        GlyphBox b = lines[i].box;
        int letters = 0;
        float sum = 0.0f;
        for (int k = 0; lines[i].text[k]; k++) if (lines[i].text[k] != ' ') { sum += lines[i].confidence[k]; letters++; }
        printf("%s\n  {\"text\": ", i ? "," : "");
        printJsonText(lines[i].text);
        printf(", \"x\": %d, \"y\": %d, \"width\": %d, \"height\": %d, \"confidence\": %.3f}",
               b.x0, b.y0, b.x1 - b.x0 + 1, b.y1 - b.y0 + 1, letters ? sum / (float)letters : 0.0f);
    }
    printf("%s]}\n", count ? "\n" : "");
    textLinesFree(lines, count);
    return 0;
}

static int recognizeLines(const CommandArgs *args, BaseModel *model, Arena *scratch) {
    RawImage *img = imageLoad(args->imageFile);
    if (!img) { fprintf(stderr, "Error: Could not load %s\n", args->imageFile); return 1; }
    if (args->json) {
        int failed = recognizeJson(model, img, scratch);
        imageFree(img);
        return failed;
    }
    float *confidences = NULL;
    char *text = args->photo ? lineReaderReadPhoto(model, img, scratch)
                             : lineReaderReadImage(model, img, scratch, &confidences);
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