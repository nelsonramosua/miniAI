/**
 * @file
 * @brief miniAI for the browser, compiled to WebAssembly by `make web`.
 *
 * JavaScript (worker.js) loads a model once and then hands over the pixels of one image at a time.
 */
#include "../../headers/core/Language.h"
#include "../../headers/core/SearchablePdf.h"
#include "../../headers/core/Words.h"
#include "../../headers/core/ModelInterface.h"
#include "../../headers/core/models/LineReader.h"
#include "../../headers/dataset/Metrics.h"
#include "../../headers/image/ImageLoader.h"
#include "../../headers/image/ImagePreprocess.h"
#include "../../headers/image/LineImage.h"
#include "../../headers/image/Segmenter.h"
#include "../../headers/utils/TextEncoding.h"
#include "../../AIHeader.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/** Global training configuration. Nothing is trained here, but creating a model reads it. */
TrainingConfig g_trainConfig = { .hiddenSize = DEFAULT_HIDDEN, .learningRate = DEFAULT_LR };

/** Enough for the longest line; phones have less to give than READ_ARENA. */
#define WEB_ARENA ((size_t)128 * 1024 * 1024)

static Arena *memory, /**< Keeps the model */ *scratch;  ///< Working memory
static BaseModel *model;  ///< The model in use, or NULL
static TextLine *kept;    ///< Lines of the last reading that was to be kept, for webSavePdf(), or NULL
static int keptCount;     ///< How many
static int keptWidth;     ///< Width of the image they were read on
static int keptHeight;    ///< Height of that image

/**
 * Opens a model, which replaces the one before. That one is gone either way.
 * @return 1 on success, 0 on failure.
 */
int webOpenModel(const char *path) {
    model = NULL;
    if (memory) arenaFree(memory);
    memory = arenaInit(MODEL_ARENA);
    if (!scratch) scratch = arenaInit(WEB_ARENA);
    if (memory && scratch) model = modelOpen(memory, path);
    if (model && model->type == MODEL_LINE && model->preprocess != LINE_PREPROCESS_VERSION) model = NULL;
    return model != NULL;
}

/**
 * Replaces the known words by those of a file, one per line.
 * @return How many there are, 0 on failure.
 */
int webLoadWords(const char *path) {
    int count = wordsLoad(path);
    return count > 0 ? count : 0;
}

/**
 * Loads what helps to choose between readings that look alike (tools/makeLanguage.py).
 * @return 1 on success, 0 on failure.
 */
int webLoadLanguage(const char *path) { return languageLoad(path) == 0; }

/**
 * Reads an image letter by letter.
 * @return The text as JSON, with the box each letter was cut out in, to free(), or NULL on failure.
 */
static char* readLetters(RawImage *img) {
    CharSequence *letters = segmentPhrase(img, defaultSegmenterConfig((int)lroundf(sqrtf((float)model->inputSize))));
    float *confidences = letters ? malloc(((size_t)letters->count + 1) * sizeof(float)) : NULL;
    char *text = confidences ? recognizeSequence(model, letters, model->charMap, scratch, confidences) : NULL;
    char *quoted = text ? textToJson(text) : NULL, *json = quoted ? malloc(strlen(quoted) + 32 + (size_t)letters->count * 56) : NULL;
    if (json) {
        char *out = json + sprintf(json, "{\"text\": %s, \"cuts\": [", quoted), *first = out;
        for (int i = 0; i < letters->count; i++) {
            GlyphBox b = letters->boxes[i];
            if (letters->types[i] == SEG_TOKEN_CHAR)
                out += sprintf(out, "%s[%d, %d, %d, %d]", out > first ? ", " : "", b.x0, b.y0, b.x1 - b.x0 + 1, b.y1 - b.y0 + 1);
        }
        strcpy(out, "]}");
    }
    free(confidences);
    free(text);
    free(quoted);
    if (letters) freeCharSequence(letters);
    return json;
}

/**
 * Names the one letter in an image: what the network gets to see (inputs from 0 to 9, row by row) and its
 * three best guesses.
 * @param rgba  Pixels, 4 bytes each; stay with the caller.
 * @param width,height  Size of the image.
 * @return JSON to free(), or NULL on failure or if the model is a line reader.
 */
char* webNameLetter(uint8_t *rgba, int width, int height) {
    if (!model || model->type == MODEL_LINE) return NULL;
    RawImage img = { .width = width, .height = height, .channels = 4, .data = rgba };
    float *input = imagePreprocess(&img, (PreprocessConfig){ .targetSize = (int)lroundf(sqrtf((float)model->inputSize)), .invertColors = -1 });
    char *json = input ? malloc((size_t)model->inputSize + 256) : NULL;
    arenaReset(scratch);
    Tensor *in = tensorAlloc(scratch, model->inputSize, 1), *sure = tensorAlloc(scratch, model->outputSize, 1), *scores = NULL;
    if (json && in && sure) {
        memcpy(in->data, input, (size_t)model->inputSize * sizeof(float));
        scores = modelForward(model, in, scratch);
    }
    if (scores) {
        tensorSoftmax(sure, scores);
        char *out = json + sprintf(json, "{\"input\": \"");
        for (int i = 0; i < model->inputSize; i++) *out++ = (char)('0' + (int)(fminf(fmaxf(input[i], 0.0f), 1.0f) * 9.0f + 0.5f));
        out += sprintf(out, "\", \"guesses\": [");
        for (int k = 0; k < 3; k++) {
            int best = 0;
            for (int c = 1; c < model->outputSize; c++) if (sure->data[c] > sure->data[best]) best = c;
            out += sprintf(out, "%s[\"%c\", %.3f]", k ? ", " : "", model->charMap[best], sure->data[best]);
            sure->data[best] = -1.0f;
        }
        strcpy(out, "]}");
    } else { free(json); json = NULL; }
    free(input);
    return json;
}

/**
 * Reads an image.
 * @param rgba  Pixels, 4 bytes each; stay with the caller.
 * @param width,height  Size of the image.
 * @param keep  1 to keep the lines for webSavePdf(), in place of those kept before.
 * @return JSON to free(): "lines", or "text" and "cuts" from networks that read letters. NULL on failure.
 */
char* webRead(uint8_t *rgba, int width, int height, int keep) {
    if (!model) return NULL;
    RawImage img = { .width = width, .height = height, .channels = 4, .data = rgba };
    if (model->type != MODEL_LINE) return readLetters(&img);
    int count = 0;
    TextLine *lines = lineReaderReadAny(model, &img, scratch, &count);
    char *json = lines ? textLinesToJson(lines, count, width, height) : NULL;
    if (keep) {
        textLinesFree(kept, keptCount);
        kept = lines;
        keptCount = lines ? count : 0;
        keptWidth = width;
        keptHeight = height;
    } else textLinesFree(lines, count);
    return json;
}

/**
 * Writes the image of the last kept reading as a PDF document whose text can be searched.
 * @param path  Where to.
 * @param rgba  Its pixels, 4 bytes each. Changed: they become 3 bytes each.
 * @param width,height  Size of the image.
 * @param dpi  Pixels per inch, or 0 if not known.
 * @return 1 on success, 0 on failure or if the last kept reading is of an image of another size.
 */
int webSavePdf(const char *path, uint8_t *rgba, int width, int height, float dpi) {
    if (!kept || width != keptWidth || height != keptHeight) return 0;
    for (size_t i = 0; i < (size_t)width * (size_t)height; i++) memmove(rgba + 3 * i, rgba + 4 * i, 3);
    RawImage img = { .width = width, .height = height, .channels = 3, .data = rgba };
    SearchablePdf *pdf = pdfCreate(path);
    if (!pdf) return 0;
    int failed = pdfAddPage(pdf, &img, NULL, dpi, kept, keptCount) != 0;
    return (pdfClose(pdf) == 0) && !failed;
}
