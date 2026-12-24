/**
 * @file
 * @brief The eval command: accuracy on unseen fonts and character error rate on phrases.
 */
#include "../../../headers/cli/Commands.h"
#include "../../../headers/cli/Common.h"
#include "../../../headers/dataset/Metrics.h"
#include "../../../headers/core/models/LineReader.h"
#include "../../../headers/utils/TextEncoding.h"
#include "../../../headers/image/ImageLoader.h"
#include "../../../AIHeader.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * Prints the character error rate over the labelled phrases, per group of fonts.
 * Columns of the labels file: image (relative to the file), dataset (alpha/digits), fonts (train/val/test),
 * text. Images must stay inside the folder of the labels file.
 * @param args  Selects the dataset, the fonts and the grid; `verbose` shows every phrase.
 * @param model  Line reader, or a model that reads letters.
 * @param scratch  Working memory.
 * @param labels  Path of the labels file.
 * @param title  Heading to print.
 * @return 0 on success, 1 if the file or any of its phrases could not be used.
 */
static int evalPhrases(const CommandArgs *args, BaseModel *model, Arena *scratch,
                       const char *labels, const char *title) {
    static const char *groups[] = { "train", "val", "test" };
    FILE *f = fopen(labels, "r");
    if (!f) { fprintf(stderr, "Error: Could not open %s\n", labels); return 1; }

    const char *slash = strrchr(labels, '/');
    const char *dir = slash ? labels : ".";
    int dirLen = slash ? (int)(slash - labels) : 1;
    const char *wantedData = args->dataset == DATASET_SPEC_DIGITS ? "digits" : "alpha";
    int edits[3] = {0}, editsNoCase[3] = {0}, chars[3] = {0}, phrases[3] = {0};
    int failed = 0;
    char line[1024];

    printf("\n--- %s ---\n", title);
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = '\0';
        if (line[0] == '#' || line[0] == '\0') continue;
        char *image = strtok(line, "\t"), *data = strtok(NULL, "\t");
        char *fonts = strtok(NULL, "\t"), *text = strtok(NULL, "\t");
        if (!text) { fprintf(stderr, "Error: malformed line in %s: %s\n", labels, line); failed = 1; continue; }
        if (strcmp(data, wantedData) != 0) continue;

        int g = 0;
        while (g < 3 && strcmp(fonts, groups[g]) != 0) g++;
        if (g == 3) { fprintf(stderr, "Error: unknown font group '%s' in %s\n", fonts, labels); failed = 1; continue; }
        if (args->split != SPLIT_ALL && (int)args->split != g) continue;

        // Only images below the folder of the labels file
        if (image[0] == '/' || strstr(image, "..")) { fprintf(stderr, "Error: %s must stay inside its folder\n", image); failed = 1; continue; }
        char path[1024];
        snprintf(path, sizeof(path), "%.*s/%s", dirLen, dir, image);
        RawImage *img = imageLoad(path);
        if (!img) { fprintf(stderr, "Error: Could not load %s\n", path); failed = 1; continue; }
        char *read, *expected = textFromUtf8(text);
        if (model->type == MODEL_LINE) {
            read = lineReaderReadImage(model, img, scratch, NULL);
        } else {
            // A phrase that cannot be segmented counts as fully wrong, not as skipped
            CharSequence *seq = segmentPhrase(img, defaultSegmenterConfig(args->gridSize));
            read = seq ? recognizeSequence(model, seq, charMapFor(args), scratch, NULL) : calloc(1, 1);
            if (seq) freeCharSequence(seq);
        }
        imageFree(img);
        char *shown = read ? textToUtf8(read) : NULL;
        if (!read || !expected || !shown) { failed = 1; free(read); free(expected); free(shown); continue; }

        edits[g] += editDistance(expected, read, 0);
        editsNoCase[g] += editDistance(expected, read, 1);
        chars[g] += (int)strlen(expected);
        phrases[g]++;
        if (args->verbose) printf("  %-28s \"%s\" -> \"%s\"\n", image, text, shown);
        free(read);
        free(expected);
        free(shown);
    }
    fclose(f);
    if (args->phrasesFile && phrases[0] + phrases[1] + phrases[2] == 0) {
        fprintf(stderr, "Error: No phrase could be read from %s\n", labels);
        return 1;
    }

    for (int g = 0; g < 3; g++)
        if (chars[g])
            printf("%-5s fonts: CER %.1f%% (ignoring case %.1f%%), %d phrases, %d characters\n", groups[g],
                   100.0f * (float)edits[g] / (float)chars[g], 100.0f * (float)editsNoCase[g] / (float)chars[g], phrases[g], chars[g]);
    return failed;
}

int cmdEval(const CommandArgs *args) {
    printf("=== EVALUATION MODE ===\n\n");
    Arena *perm = arenaInit(MODEL_ARENA);
    Arena *scratch = arenaInit(READ_ARENA);
    Dataset *ds = NULL, *view = NULL;
    int result = 1;
    if (!perm || !scratch) { fprintf(stderr, "Error: Could not allocate memory\n"); goto cleanup; }

    BaseModel *model = openTrainedModel(args, perm);
    if (!model) goto cleanup;
    if (args->phrasesFile) {   // only the lines: no dataset needed
        result = evalPhrases(args, model, scratch, args->phrasesFile, args->phrasesFile);
        goto cleanup;
    }
    if (model->type == MODEL_LINE) {   // it does not read single characters
        result = evalPhrases(args, model, scratch, PHRASE_LABELS, "PHRASES");
        result |= evalPhrases(args, model, scratch, SCREEN_LABELS, "WEB-STYLE LINES");
        goto cleanup;
    }

    ds = openDataset(args);
    if (!ds) goto cleanup;

    const char *splitName;
    view = openEvalSplit(args, ds, &splitName);
    Metrics m;
    if (metricsEvaluate(model, view, scratch, &m) != 0) goto cleanup;
    char title[64];
    snprintf(title, sizeof(title), "CHARACTERS (%s)", splitName);
    metricsPrint(&m, ds->charMap, title);
    metricsFree(&m);

    // Static models never see preprocessed images, so phrases do not apply to them
    result = 0;
    if (!args->useStatic) {
        result |= evalPhrases(args, model, scratch, PHRASE_LABELS, "PHRASES");
        if (args->dataset != DATASET_SPEC_DIGITS)   // it has no digit-only lines
            result |= evalPhrases(args, model, scratch, SCREEN_LABELS, "WEB-STYLE LINES");
    }

cleanup:
    if (view && view != ds) datasetFree(view);
    datasetFree(ds);
    arenaFree(perm);
    arenaFree(scratch);
    return result;
}
