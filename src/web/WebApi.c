#include "../../headers/core/ModelInterface.h"
#include "../../headers/core/models/LineReader.h"
#include "../../headers/dataset/Metrics.h"
#include "../../headers/image/ImageLoader.h"
#include "../../headers/image/LineImage.h"
#include "../../headers/image/Segmenter.h"
#include "../../headers/utils/TextEncoding.h"
#include "../../AIHeader.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// miniAI for the browser, compiled to WebAssembly by `make web`. JavaScript (reader.js) loads a
// model once and then hands over the pixels of one image at a time.

TrainingConfig g_trainConfig = { .hiddenSize = DEFAULT_HIDDEN, .learningRate = DEFAULT_LR };

// Enough for the longest line; phones have less to give than READ_ARENA
#define WEB_ARENA ((size_t)128 * 1024 * 1024)

static Arena *memory, *scratch;
static BaseModel *model;

// Returns 1 on success. The model before it is gone either way.
int webOpenModel(const char *path) {
    model = NULL;
    if (memory) arenaFree(memory);
    memory = arenaInit(MODEL_ARENA);
    if (!scratch) scratch = arenaInit(WEB_ARENA);
    if (memory && scratch) model = modelOpen(memory, path);
    if (model && model->type == MODEL_LINE && model->preprocess != LINE_PREPROCESS_VERSION) model = NULL;
    return model != NULL;
}

static char* readLetters(RawImage *img) {
    CharSequence *letters = segmentPhrase(img, defaultSegmenterConfig((int)lroundf(sqrtf((float)model->inputSize))));
    float *confidences = letters ? malloc(((size_t)letters->count + 1) * sizeof(float)) : NULL;
    char *text = confidences ? recognizeSequence(model, letters, model->charMap, scratch, confidences) : NULL;
    free(confidences);
    if (letters) freeCharSequence(letters);
    return text;
}

// Reads an image of 4 bytes per pixel. Returns JSON to free() with "lines", or only "text" where the
// model or the way of reading gives no places. NULL on failure.
char* webRead(uint8_t *rgba, int width, int height, int photo) {
    if (!model) return NULL;
    RawImage img = { .width = width, .height = height, .channels = 4, .data = rgba };
    if (model->type == MODEL_LINE && !photo) {
        int count = 0;
        TextLine *lines = lineReaderReadLines(model, &img, scratch, &count);
        char *json = lines ? textLinesToJson(lines, count, width, height) : NULL;
        textLinesFree(lines, count);
        return json;
    }
    char *text = model->type == MODEL_LINE ? lineReaderReadPhoto(model, &img, scratch) : readLetters(&img);
    char *quoted = text ? textToJson(text) : NULL, *json = quoted ? malloc(strlen(quoted) + 16) : NULL;
    if (json) {
        strcpy(json, "{\"text\": ");
        strcat(strcat(json, quoted), "}");
    }
    free(text);
    free(quoted);
    return json;
}
