/**
 * @file
 * @brief The recognize command: reads the text of an image.
 */
#include "../../../headers/cli/Commands.h"
#include "../../../headers/cli/Common.h"
#include "../../../headers/cli/Inputs.h"
#include "../../../headers/dataset/Metrics.h"
#include "../../../headers/dataset/TestUtils.h"
#include "../../../headers/core/ModelInterface.h"
#include "../../../headers/core/SearchablePdf.h"
#include "../../../headers/core/models/LineReader.h"
#include "../../../headers/utils/TextEncoding.h"
#include "../../../headers/image/ImageLoader.h"
#include "../../../headers/image/Segmenter.h"
#include "../../../AIHeader.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/** What reading the images needs. */
typedef struct {
    const CommandArgs *args;  ///< Options
    BaseModel *model;         ///< Line reader
    Arena *scratch;           ///< Working memory
    int many;                 ///< Whether results say which image they are of
    SearchablePdf *pdf;       ///< Document for --pdf, or NULL
    char **written;           ///< Files written so far, so that none is overwritten by another image
    int writtenCount;         ///< How many
} Job;

/** Writes a file name as a JSON string. */
static void printName(FILE *out, const char *name) {
    fputc('"', out);
    for (const unsigned char *c = (const unsigned char*)name; *c; c++) {
        if (*c < 0x20) fprintf(out, "\\u%04x", *c);
        else {
            if (*c == '"' || *c == '\\') fputc('\\', out);
            fputc(*c, out);
        }
    }
    fputc('"', out);
}

/**
 * Opens the file for the text of an image: its name and page, then .txt or .json.
 * @return The file, or NULL with a message.
 */
static FILE* openOutput(Job *job, const Input *input) {
    const char *name = strrchr(input->source, '/');
    char page[16] = "", path[4096];
    name = name ? name + 1 : input->source;
    if (input->page) snprintf(page, sizeof(page), "-%03d", input->page);
    int length = snprintf(path, sizeof(path), "%s/%s%s.%s", job->args->outputFolder, name, page, job->args->json ? "json" : "txt");
    if (length < 0 || (size_t)length >= sizeof(path)) { fprintf(stderr, "Error: Name too long: %s\n", input->source); return NULL; }
    for (int i = 0; i < job->writtenCount; i++)
        if (strcmp(job->written[i], path) == 0) {
            fprintf(stderr, "Error: %s already holds the text of another image, so %s was left out\n", path, input->source);
            return NULL;
        }
    char **grown = realloc(job->written, ((size_t)job->writtenCount + 1) * sizeof(char*));
    if (grown) job->written = grown;
    char *kept = grown ? malloc((size_t)length + 1) : NULL;
    int file = kept ? open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644) : -1;   // only the owner may change it
    FILE *out = file >= 0 ? fdopen(file, "w") : NULL;
    if (!out) {
        fprintf(stderr, "Error: Could not write %s\n", path);
        if (file >= 0) close(file);
        free(kept);
        return NULL;
    }
    memcpy(kept, path, (size_t)length + 1);
    job->written[job->writtenCount++] = kept;
    return out;
}

/** Prints the lines of an image as JSON; those of several images take one row each. */
static int printJson(const Job *job, const Input *input, FILE *out, const TextLine *lines, int count, const RawImage *img) {
    char *json = textLinesToJson(lines, count, img->width, img->height);
    if (!json) return -1;
    if (!job->many) fprintf(out, "%s\n", json);
    else {
        fputs("{\"file\": ", out);
        printName(out, input->source);
        if (input->page) fprintf(out, ", \"page\": %d", input->page);
        fputs(", ", out);
        for (const char *c = json + 1; *c; c++) if (*c != '\n') fputc(*c, out);
        fputc('\n', out);
    }
    free(json);
    return 0;
}

/** Prints the text of an image. With --verbose it adds the confidence of each character. */
static int printText(const Job *job, const Input *input, FILE *out, const TextLine *lines, int count) {
    float *confidences = NULL;
    char *text = textLinesToText(lines, count, &confidences), *shown = text ? textToUtf8(text) : NULL;
    if (shown && job->args->outputFolder) fprintf(out, "%s\n", shown);
    else if (shown) {
        if (job->many && input->page) printf("\n== %s, page %d ==\n", input->source, input->page);
        else if (job->many) printf("\n== %s ==\n", input->source);
        printf("\n%s\n", shown);
        for (int i = 0; job->args->verbose && confidences && text[i]; i++)
            if (text[i] != ' ' && text[i] != '\n') {
                char *one = textToUtf8((char[]){ text[i], '\0' });
                if (one) printf("%3d |  %s   |   %.2f%%\n", i, one, confidences[i] * 100);
                free(one);
            }
    }
    int failed = shown == NULL;
    free(shown);
    free(text);
    free(confidences);
    return failed ? -1 : 0;
}

/** Reads one image with a line reader and prints or writes its text. An InputReader; `context` is the Job. */
static int recognizeLines(const Input *input, void *context) {
    Job *job = context;
    RawImage *img = imageLoad(input->file);
    if (!img) { fprintf(stderr, "Error: Could not load %s\n", input->source); return -1; }
    int count = 0;
    TextLine *lines = job->args->photo ? lineReaderReadPhoto(job->model, img, job->scratch, &count)
                                       : lineReaderReadAny(job->model, img, job->scratch, &count);
    if (!lines) { fprintf(stderr, "Error: Could not read %s\n", input->source); imageFree(img); return -1; }
    // With --pdf, the text goes nowhere else unless asked for
    if (job->pdf && !job->args->outputFolder && !job->args->json) {
        int failed = pdfAddPage(job->pdf, img, input->file, input->page ? INPUT_PDF_DPI : 0, lines, count);
        if (failed) fprintf(stderr, "Error: Could not add %s to the PDF\n", input->source);
        textLinesFree(lines, count);
        imageFree(img);
        return failed;
    }
    FILE *out = job->args->outputFolder ? openOutput(job, input) : stdout;
    int failed = !out;
    if (job->pdf && pdfAddPage(job->pdf, img, input->file, input->page ? INPUT_PDF_DPI : 0, lines, count) != 0) failed = 1;
    if (out) {
        failed = (job->args->json ? printJson(job, input, out, lines, count, img) : printText(job, input, out, lines, count)) != 0;
        int lost = out == stdout ? fflush(out) != 0 : (ferror(out) != 0) | (fclose(out) != 0);
        if (failed || lost) { fprintf(stderr, "Error: Could not write the text of %s\n", input->source); failed = 1; }
        else if (out != stdout && !job->args->json) printf("%s\n", job->written[job->writtenCount - 1]);
    }
    textLinesFree(lines, count);
    imageFree(img);
    return failed ? -1 : 0;
}

/** Whether two names are of the same file, which exists. */
static int sameFile(const char *a, const char *b) {
    struct stat x, y;
    return stat(a, &x) == 0 && stat(b, &y) == 0 && x.st_dev == y.st_dev && x.st_ino == y.st_ino;
}

/** Reads all images with a line reader. @return 0, or 1 if any could not be read. */
static int recognizeAll(const CommandArgs *args, BaseModel *model, Arena *scratch) {
    if (args->outputFolder && mkdir(args->outputFolder, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "Error: Could not make the folder %s\n", args->outputFolder);
        return 1;
    }
    Job job = { .args = args, .model = model, .scratch = scratch, .many = inputsAreMany(args->images, args->imageCount) };
    for (int i = 0; args->pdfFile && i < args->imageCount; i++)
        if (sameFile(args->pdfFile, args->images[i])) {
            fprintf(stderr, "Error: --pdf would write over %s, which is to be read\n", args->images[i]);
            return 1;
        }
    if (args->pdfFile && !(job.pdf = pdfCreate(args->pdfFile))) return 1;
    int failed = inputsRead(args->images, args->imageCount, recognizeLines, &job);
    if (failed && job.many) fprintf(stderr, "Error: %d could not be read\n", failed);
    for (int i = 0; i < job.writtenCount; i++) free(job.written[i]);
    free(job.written);
    if (job.pdf && pdfClose(job.pdf) != 0) failed = 1;
    else if (job.pdf && !args->json) printf("%s\n", args->pdfFile);
    return failed != 0;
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
        int failed = recognizeAll(args, model, scratch);
        arenaFree(perm);
        arenaFree(scratch);
        return failed;
    }
    int many = inputsAreMany(args->images, args->imageCount);
    if (args->json || args->photo || args->outputFolder || args->pdfFile || many) {
        fprintf(stderr, "Error: %s needs a line reader model (train --lines)\n",
                args->json ? "--json" : args->photo ? "--photo" : args->outputFolder ? "--output" : args->pdfFile ? "--pdf" : "reading several images or a PDF");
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