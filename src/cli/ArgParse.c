/**
 * @file
 * @brief Command-line parser and help text.
 */
#include "../../headers/cli/ArgParse.h"
#include "../../headers/core/Optim.h"
#include "../../AIHeader.h"
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void printUsage(const char *progName) {
    printf("miniAI %s - Neural Network Training and Recognition Tool\n\n", MINIAI_VERSION);
    printf("Usage: %s <command> [options]\n\n", progName);
    
    printf("Commands:\n");
    printf("  train      Train a new model\n");
    printf("  test       Test an existing model (on dataset or specific image)\n");
    printf("  eval       Measure accuracy on unseen fonts and character error rate on phrases\n");
    printf("  benchmark  Run hyperparameter optimization\n");
    printf("  recognize  Recognize characters/phrases in images\n");
    printf("  help       Show this help message\n");
    printf("  version    Show version information\n\n");
    
    printf("Model Architecture Options:\n");
    printf("  --model-type <type>  Model architecture: feedforward, cnn\n");
    printf("                       (default: cnn for alpha+PNG, feedforward otherwise)\n");
    printf("  --features <mode>    Feature extraction: raw, hog (default: raw). hog: feedforward only\n\n");
    
    printf("Dataset Options:\n");
    printf("  --dataset <type>    Dataset type: digits, alpha (default: alpha)\n");
    printf("  --data [path]       Use PNG dataset (optional path, defaults to standard dirs)\n");
    printf("  --static            Use static in-memory dataset\n");
    printf("  --model <path>      Path to model file (recognize: IO/models/line_reader.bin if there is one)\n");
    printf("  --image <path>      Path to image file (optional for test, required for recognize)\n");
    printf("                      recognize with a line reader takes several, folders and PDF documents too\n");
    printf("  --output <folder>   recognize, line reader: write the text of each image into a file there\n");
    printf("  --pdf <file>        recognize, line reader: write a PDF of the images whose text can be searched and copied\n");
    printf("  --photo             recognize: treat the image as a photograph of a page; by default, decided from the image\n");
    printf("                      first. Line reader only. Leave it out for screenshots.\n");
    printf("  --split <fonts>     Fonts used by test and eval: train, val, test, all (default: val)\n");
    printf("  --grid <size>       Grid size: 8 or 16 (default: auto)\n\n");
    
    printf("Training Options:\n");
    printf("  --lines <folder>    train: a line reader, on lines from tools/generateLines.py\n");
    printf("  --passes <n>        train --lines: times over the data (default: %d)\n", LINE_PASSES);
    printf("  --phrases <file>    eval: read these labelled lines (see tools/captureScreens.py)\n");
    printf("  --optimizer <name>  adamw or sgd (default: adamw, or the benchmark's choice)\n");
    printf("  --reps <n>          Benchmark repetitions (default: 3)\n");
    printf("  --load              Load existing model instead of training\n");
    printf("  --resume            Load existing model and continue training\n");
    printf("  --seed <n>          Fixed random seed for reproducibility (default: random)\n");
    printf("  --json              recognize, line reader: print lines, places and confidence as JSON\n");
    printf("  --verbose           Verbose output (loss every pass, extra detail)\n\n");
    
    printf("Dataset Types:\n");
    printf("  Static (--static):  In-memory arrays, faster training\n");
    printf("    - digits: 5x5 grid, model: digit_brain.bin\n");
    printf("    - alpha:  8x8 grid, model: alpha_brain.bin\n");
    printf("  PNG (--data):       From PNG files, realistic testing\n");
    printf("    - digits: 8x8 grid (IO/images/digitsPNG), model: digit_brain_png.bin\n");
    printf("    - alpha:  16x16 grid (IO/images/alphanumericPNG), model: alpha_cnn_png.bin (ff: alpha_brain_png.bin)\n");
    printf("  Note: Models trained on static datasets won't work with PNG and vice-versa!\n\n");
    printf("  Note: Testing with --image automatically uses PNG mode (use --static to override)\n\n");
    
    printf("Examples:\n");
    printf("  # Train with static dataset (5x5, fast)\n");
    printf("  %s train --dataset digits --static\n\n", progName);
    
    printf("  # Train with PNG dataset (8x8, uses IO/images/digitsPNG)\n");
    printf("  %s train --dataset digits --data\n\n", progName);
    
    printf("  # Train with custom PNG directory\n");
    printf("  %s train --dataset digits --data custom/pngs\n\n", progName);
    
    printf("  # Test static model on static dataset\n");
    printf("  %s test --model IO/models/digit_brain.bin --dataset digits --static\n\n", progName);
    
    printf("  # Test PNG model on PNG dataset (uses IO/images/digitsPNG)\n");
    printf("  %s test --model IO/models/digit_brain_png.bin --dataset digits --data\n\n", progName);
    
    printf("  # Test PNG model on image (PNG mode is automatic, passing --data not mandatory)\n");
    printf("  %s test --model IO/models/digit_brain_png.bin --dataset digits --image test.png\n\n", progName);
    
    printf("  # Force static mode with image (rarely needed)\n");
    printf("  %s test --model IO/models/digit_brain.bin --dataset digits --image test.png --static\n\n", progName);
    
    printf("  # Benchmark on PNG dataset\n");
    printf("  %s benchmark --dataset digits --data --reps 5\n\n", progName);
    
    printf("  # Read the text of a page\n");
    printf("  %s recognize --model IO/models/line_reader.bin --image page.png\n\n", progName);
    
    printf("  # Read a folder and a document, one text file per image or page\n");
    printf("  %s recognize --model IO/models/line_reader.bin --image scans/ paper.pdf --output texts\n\n", progName);
    
    printf("Model Types:\n");
    printf("  feedforward   Classic Multi-Layer Perceptron (fast, simple)\n");
    printf("  cnn           Convolutional Neural Network (better generalization)\n\n");
    
    printf("Feature Modes:\n");
    printf("  raw           Use raw pixel values (default)\n");
    printf("  hog           Show the network which way edges run (Histogram of Oriented Gradients):\n");
    printf("                better on single letters of fonts never seen, worse on phrases\n\n");
    
    printf("CNN Examples:\n");
    printf("  %s train --model-type cnn --data\n", progName);
    printf("  %s test --model-type cnn --model IO/models/alpha_cnn.bin --image test.png\n\n", progName);
}

void getDefaultPaths(DatasetSpec spec, int useStatic, ModelType modelType, const char **dataPath,
                    const char **modelFile, int *gridSize) {
    switch(spec) {
        case DATASET_SPEC_DIGITS:
            if (useStatic) {
                // Static in-memory dataset (5x5)
                if (dataPath) *dataPath = NULL;  // Use in-memory
                if (modelFile) *modelFile = modelType == MODEL_HOG ? "IO/models/digit_hog.bin" : "IO/models/digit_brain.bin";
                if (gridSize) *gridSize = 5;
            } else {
                // PNG dataset (8x8)
                if (dataPath) *dataPath = "IO/images/digitsPNG";
                if (modelFile) *modelFile = modelType == MODEL_CNN ? "IO/models/digit_cnn_png.bin" :
                                           modelType == MODEL_HOG ? "IO/models/digit_hog_png.bin" : "IO/models/digit_brain_png.bin";
                if (gridSize) *gridSize = 8;
            }
            break;

        case DATASET_SPEC_ALPHA:
            if (useStatic) {
                // Static in-memory dataset (8x8)
                if (dataPath) *dataPath = NULL;  // Use in-memory
                if (modelFile) *modelFile = modelType == MODEL_HOG ? "IO/models/alpha_hog.bin" : "IO/models/alpha_brain.bin";
                if (gridSize) *gridSize = 8;
            } else {
                // PNG dataset (16x16)
                if (dataPath) *dataPath = "IO/images/alphanumericPNG";
                if (modelFile) *modelFile = modelType == MODEL_CNN ? "IO/models/alpha_cnn_png.bin" :
                                           modelType == MODEL_HOG ? "IO/models/alpha_hog_png.bin" : "IO/models/alpha_brain_png.bin";
                if (gridSize) *gridSize = 16;
            }
            break;
            
        case DATASET_SPEC_CUSTOM:
        default:
            if (dataPath) *dataPath = NULL;
            if (modelFile) *modelFile = "IO/models/custom_brain.bin";
            if (gridSize) *gridSize = 8;
            break;
    }
}

/** The same options with CMD_INVALID as command, to return from parseArgs(). */
static CommandArgs invalid(CommandArgs args) {
    args.command = CMD_INVALID;
    return args;
}

/**
 * Reads a whole number that is not negative.
 * @param option  Its option, for the message.
 * @param text  What was given.
 * @param[out] number  The number.
 * @return 0, or -1 with a message.
 */
static int readNumber(const char *option, const char *text, int *number) {
    char *end;
    errno = 0;
    long n = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno || n < 0 || n > INT_MAX) {
        fprintf(stderr, "Error: %s needs a whole number (got '%s')\n", option, text);
        return -1;
    }
    *number = (int)n;
    return 0;
}

/** Reads the name of a command. @return It, or CMD_INVALID. */
static CommandType commandFromName(const char *name) {
    static const struct { const char *name; CommandType command; } names[] = {
        { "train", CMD_TRAIN }, { "test", CMD_TEST }, { "eval", CMD_EVAL },
        { "benchmark", CMD_BENCHMARK }, { "bench", CMD_BENCHMARK },
        { "recognize", CMD_RECOGNIZE }, { "rec", CMD_RECOGNIZE },
        { "help", CMD_HELP }, { "--help", CMD_HELP }, { "-h", CMD_HELP },
        { "version", CMD_VERSION }, { "--version", CMD_VERSION }, { "-v", CMD_VERSION }, { "-V", CMD_VERSION }
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
        if (strcmp(name, names[i].name) == 0) return names[i].command;
    return CMD_INVALID;
}

/** Options that only set a member of CommandArgs. */
typedef struct {
    const char *name;                               ///< As written, with its dashes
    enum { OPTION_FLAG, OPTION_TEXT, OPTION_NUMBER } kind;  ///< No value (the member becomes 1), text, or a whole number
    size_t member;                                  ///< Where the member is
} PlainOption;

/** All of them. */
static const PlainOption plainOptions[] = {
    { "--static", OPTION_FLAG, offsetof(CommandArgs, useStatic) },
    { "--photo", OPTION_FLAG, offsetof(CommandArgs, photo) },
    { "--load", OPTION_FLAG, offsetof(CommandArgs, loadModel) },
    { "run", OPTION_FLAG, offsetof(CommandArgs, loadModel) },   // from older versions
    { "--resume", OPTION_FLAG, offsetof(CommandArgs, resumeModel) },
    { "--json", OPTION_FLAG, offsetof(CommandArgs, json) },
    { "--verbose", OPTION_FLAG, offsetof(CommandArgs, verbose) },
    { "-v", OPTION_FLAG, offsetof(CommandArgs, verbose) },
    { "--model", OPTION_TEXT, offsetof(CommandArgs, modelFile) },
    { "--pdf", OPTION_TEXT, offsetof(CommandArgs, pdfFile) },
    { "--output", OPTION_TEXT, offsetof(CommandArgs, outputFolder) },
    { "--config", OPTION_TEXT, offsetof(CommandArgs, configFile) },
    { "--phrases", OPTION_TEXT, offsetof(CommandArgs, phrasesFile) },
    { "--lines", OPTION_TEXT, offsetof(CommandArgs, linesFolder) },
    { "--passes", OPTION_NUMBER, offsetof(CommandArgs, passes) },
    { "--grid", OPTION_NUMBER, offsetof(CommandArgs, gridSize) },
    { "--reps", OPTION_NUMBER, offsetof(CommandArgs, benchmarkReps) },
    { "--seed", OPTION_NUMBER, offsetof(CommandArgs, seed) }
};

/**
 * Reads an option that only sets a member.
 * @param option  Option.
 * @param value  What follows it, or NULL.
 * @param[in,out] args  Gets the value.
 * @return How many words were read, 0 if it is not such an option or lacks its value, -1 after a message.
 */
static int readPlainOption(const char *option, const char *value, CommandArgs *args) {
    for (size_t i = 0; i < sizeof(plainOptions) / sizeof(plainOptions[0]); i++) {
        const PlainOption *o = &plainOptions[i];
        void *member = (char*)args + o->member;
        if (strcmp(option, o->name) != 0) continue;
        if (o->kind == OPTION_FLAG) { *(int*)member = 1; return 1; }
        if (!value) return 0;
        if (o->kind == OPTION_NUMBER) return readNumber(option, value, member) == 0 ? 2 : -1;
        *(const char**)member = value;
        return 2;
    }
    return 0;
}

/**
 * Reads an option whose value is one of a few names.
 * @param option,value,args  As in readPlainOption().
 * @param[out] modelTypeGiven,datasetGiven  Set to 1 by --model-type and --dataset.
 * @return As readPlainOption().
 */
static int readChoice(const char *option, const char *value, CommandArgs *args, int *modelTypeGiven, int *datasetGiven) {
    if (!value) return 0;
    const char *choices;
    if (strcmp(option, "--dataset") == 0) {
        choices = "digits or alpha";
        *datasetGiven = 1;
        if (strcmp(value, "digits") == 0) { args->dataset = DATASET_SPEC_DIGITS; return 2; }
        if (strcmp(value, "alpha") == 0) { args->dataset = DATASET_SPEC_ALPHA; return 2; }
    } else if (strcmp(option, "--model-type") == 0) {
        choices = "cnn or ff";
        *modelTypeGiven = 1;
        if (strcmp(value, "cnn") == 0) { args->modelType = MODEL_CNN; return 2; }
        if (strcmp(value, "feedforward") == 0 || strcmp(value, "ff") == 0) { args->modelType = MODEL_FEEDFORWARD; return 2; }
    } else if (strcmp(option, "--features") == 0) {
        choices = "raw or hog";
        if (strcmp(value, "raw") == 0) { args->hog = 0; return 2; }
        if (strcmp(value, "hog") == 0) { args->hog = 1; return 2; }
    } else if (strcmp(option, "--optimizer") == 0) {
        OptimizerType type;
        choices = "adamw or sgd";
        if (optimizerFromName(value, &type) == 0) { args->optimizer = type; return 2; }
    } else if (strcmp(option, "--split") == 0) {
        static const char *names[] = { "train", "val", "test", "all" };
        choices = "train, val, test or all";
        for (int s = 0; s < 4; s++) if (strcmp(value, names[s]) == 0) { args->split = (DatasetSplit)s; return 2; }
    } else return 0;
    fprintf(stderr, "Error: %s must be %s (got '%s')\n", option, choices, value);
    return -1;
}

/**
 * Reads the images after --image. recognize takes several; words that older versions took alone keep their
 * meaning.
 * @param argc,argv  Command line.
 * @param i  Where --image is; something follows it.
 * @param[in,out] args  Gets the images.
 * @return How many words were read.
 */
static int readImages(int argc, char **argv, int i, CommandArgs *args) {
    int end = i + 2;
    while (args->command == CMD_RECOGNIZE && end < argc && argv[end][0] != '-' && strcmp(argv[end], "digits") != 0 &&
           strcmp(argv[end], "alpha") != 0 && strcmp(argv[end], "run") != 0) end++;
    args->imageFile = argv[i + 1];
    args->images = &argv[i + 1];
    args->imageCount = end - i - 1;
    return end - i;
}

/** Where a line reader is kept. */
#define LINE_READER_FILE "IO/models/line_reader.bin"

/** @return 1 if there is a file that can be read there. */
static int fileExists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f) fclose(f);
    return f != NULL;
}

/**
 * Fills in what the options left open.
 * @param[in,out] args  The options read so far.
 * @param modelTypeGiven,datasetGiven  1 if --model-type or --dataset was among them.
 */
static void fillDefaults(CommandArgs *args, int modelTypeGiven, int datasetGiven) {
    // Options that only make sense for single letters ask for a model for those
    int letters = modelTypeGiven || datasetGiven || args->hog || args->gridSize || args->dataPath || args->useStatic != -1;
    if (args->command == CMD_RECOGNIZE && !args->modelFile && !letters && fileExists(LINE_READER_FILE))
        args->modelFile = LINE_READER_FILE;

    // Commands that read images take PNG data; train, test and benchmark the faster data in memory
    if (args->useStatic == -1)
        args->useStatic = !(args->command == CMD_RECOGNIZE || args->command == CMD_EVAL || args->dataPath || args->imageFile);

    // A plain FeedForward has no spatial weight sharing, so it generalizes poorly across fonts, sizes and
    // positions compared to a CNN
    if (args->hog && !(modelTypeGiven && args->modelType == MODEL_CNN)) args->modelType = MODEL_HOG;   // checkOptions() refuses a CNN
    else if (!modelTypeGiven && args->dataset == DATASET_SPEC_ALPHA && !args->useStatic) args->modelType = MODEL_CNN;
    if (args->linesFolder && !args->modelFile) args->modelFile = LINE_READER_FILE;

    const char *data, *model;
    int grid;
    getDefaultPaths(args->dataset, args->useStatic, args->modelType, &data, &model, &grid);
    if (!args->modelFile) args->modelFile = model;
    if (args->gridSize == 0) args->gridSize = grid;
    if (args->dataPath && args->dataPath[0] == '\0') args->dataPath = data;   // --data without a path
}

/** Looks for options that do not go with the command. @return 0, or -1 with a message for each. */
static int checkOptions(const CommandArgs *args) {
    int wrong = 0;
    if (args->linesFolder && args->command == CMD_TRAIN && args->loadModel)
        wrong = fprintf(stderr, "Error: --load does not apply to --lines; use --resume to train a model further\n");
    if (args->hog && args->modelType == MODEL_CNN) wrong = fprintf(stderr, "Error: --features hog only applies to --model-type feedforward\n");
    if (args->hog && args->linesFolder) wrong = fprintf(stderr, "Error: --features does not apply to --lines\n");
    if (args->photo && args->command != CMD_RECOGNIZE) wrong = fprintf(stderr, "Error: --photo only applies to recognize\n");
    if (args->outputFolder && args->command != CMD_RECOGNIZE) wrong = fprintf(stderr, "Error: --output only applies to recognize\n");
    if (args->pdfFile && args->command != CMD_RECOGNIZE) wrong = fprintf(stderr, "Error: --pdf only applies to recognize\n");
    if (args->command == CMD_RECOGNIZE && !args->imageFile) wrong = fprintf(stderr, "Error: recognize command requires --image option\n");
    return wrong ? -1 : 0;
}

CommandArgs parseArgs(int argc, char **argv) {
    CommandArgs args = {
        .command = CMD_HELP,
        .dataset = DATASET_SPEC_ALPHA,
        .modelType = MODEL_FEEDFORWARD,
        .split = SPLIT_VAL,
        .optimizer = -1,
        .benchmarkReps = 3,
        .useStatic = -1   // not given
    };
    if (argc < 2) return args;
    args.command = commandFromName(argv[1]);
    if (args.command == CMD_INVALID) fprintf(stderr, "Error: Unknown command: %s\n", argv[1]);
    if (args.command == CMD_INVALID || args.command == CMD_HELP || args.command == CMD_VERSION) return args;

    int modelTypeGiven = 0, datasetGiven = 0;
    for (int i = 2; i < argc;) {
        const char *option = argv[i], *value = i + 1 < argc ? argv[i + 1] : NULL;
        int read = readPlainOption(option, value, &args);
        if (read == 0) read = readChoice(option, value, &args, &modelTypeGiven, &datasetGiven);
        if (read < 0) return invalid(args);
        if (read > 0) { i += read; continue; }

        if (strcmp(option, "--image") == 0 && value) i += readImages(argc, argv, i, &args);
        else if (strcmp(option, "--data") == 0) {
            int hasPath = value && value[0] != '-';
            args.dataPath = hasPath ? value : "";   // empty: the usual folder
            if (args.useStatic == -1) args.useStatic = 0;
            i += 1 + hasPath;
        } else if (strcmp(option, "digits") == 0 || strcmp(option, "alpha") == 0) {   // from older versions
            args.dataset = option[0] == 'd' ? DATASET_SPEC_DIGITS : DATASET_SPEC_ALPHA;
            datasetGiven = 1;
            i++;
        } else if (strcmp(option, "--help") == 0 || strcmp(option, "-h") == 0) {
            args.command = CMD_HELP;
            return args;
        } else {
            // Those with a value get here if it is missing
            fprintf(stderr, "Error: Unknown option, or one without its value: %s\n", option);
            return invalid(args);
        }
    }
    fillDefaults(&args, modelTypeGiven, datasetGiven);
    return checkOptions(&args) == 0 ? args : invalid(args);
}
