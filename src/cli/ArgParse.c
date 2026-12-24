/**
 * @file
 * @brief Command-line parser and help text.
 */
#include "../../headers/cli/ArgParse.h"
#include "../../headers/core/Optim.h"
#include "../../AIHeader.h"
#include <errno.h>
#include <limits.h>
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
    printf("  --features <mode>    Feature extraction: raw, hog (default: raw; hog has no effect yet)\n\n");
    
    printf("Dataset Options:\n");
    printf("  --dataset <type>    Dataset type: digits, alpha (default: alpha)\n");
    printf("  --data [path]       Use PNG dataset (optional path, defaults to standard dirs)\n");
    printf("  --static            Use static in-memory dataset\n");
    printf("  --model <path>      Path to model file\n");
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
    printf("  hog           Use HOG (Histogram of Oriented Gradients) features\n");
    printf("                (no effect yet)\n\n");
    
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
                if (modelFile) *modelFile = "IO/models/digit_brain.bin";
                if (gridSize) *gridSize = 5;
            } else {
                // PNG dataset (8x8)
                if (dataPath) *dataPath = "IO/images/digitsPNG";
                if (modelFile) *modelFile = (modelType == MODEL_CNN) ? "IO/models/digit_cnn_png.bin" : "IO/models/digit_brain_png.bin";
                if (gridSize) *gridSize = 8;
            }
            break;

        case DATASET_SPEC_ALPHA:
            if (useStatic) {
                // Static in-memory dataset (8x8)
                if (dataPath) *dataPath = NULL;  // Use in-memory
                if (modelFile) *modelFile = "IO/models/alpha_brain.bin";
                if (gridSize) *gridSize = 8;
            } else {
                // PNG dataset (16x16)
                if (dataPath) *dataPath = "IO/images/alphanumericPNG";
                if (modelFile) *modelFile = (modelType == MODEL_CNN) ? "IO/models/alpha_cnn_png.bin" : "IO/models/alpha_brain_png.bin";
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

CommandArgs parseArgs(int argc, char **argv) {
    CommandArgs args = {
        .command = CMD_INVALID,
        .dataset = DATASET_SPEC_ALPHA,
        .modelType = MODEL_FEEDFORWARD,
        .featureMode = FEATURE_RAW,
        .dataPath = NULL,
        .modelFile = NULL,
        .imageFile = NULL,
        .configFile = NULL,
        .split = SPLIT_VAL,
        .gridSize = 0,
        .phrasesFile = NULL,
        .linesFolder = NULL,
        .photo = 0,
        .passes = 0,
        .optimizer = -1,
        .benchmarkReps = 3,
        .loadModel = 0,
        .resumeModel = 0,
        .useStatic = -1,  // -1 = not specified, will be determined later
        .verbose = 0,
        .json = 0,
        .seed = 0
    };
    
    if (argc < 2) {
        args.command = CMD_HELP;
        return args;
    }
    
    // Parse command
    const char *cmd = argv[1];
    if (strcmp(cmd, "train") == 0) {
        args.command = CMD_TRAIN;
    } else if (strcmp(cmd, "test") == 0) {
        args.command = CMD_TEST;
    } else if (strcmp(cmd, "eval") == 0) {
        args.command = CMD_EVAL;
    } else if (strcmp(cmd, "benchmark") == 0 || strcmp(cmd, "bench") == 0) {
        args.command = CMD_BENCHMARK;
    } else if (strcmp(cmd, "recognize") == 0 || strcmp(cmd, "rec") == 0) {
        args.command = CMD_RECOGNIZE;
    } else if (strcmp(cmd, "help") == 0 || strcmp(cmd, "--help") == 0 || strcmp(cmd, "-h") == 0) {
        args.command = CMD_HELP;
        return args;
    } else if (strcmp(cmd, "version") == 0 || strcmp(cmd, "--version") == 0 || strcmp(cmd, "-v") == 0 || strcmp(cmd, "-V") == 0) {
        args.command = CMD_VERSION;
        return args;
    } else {
        fprintf(stderr, "Error: Unknown command: %s\n", cmd);
        args.command = CMD_INVALID;
        return args;
    }
    
    int modelTypeSpecified = 0;

    // Parse options
    int i = 2;
    while (i < argc) {
        if (strcmp(argv[i], "--dataset") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "digits") == 0) {
                args.dataset = DATASET_SPEC_DIGITS;
            } else if (strcmp(argv[i], "alpha") == 0) {
                args.dataset = DATASET_SPEC_ALPHA;
            } else {
                fprintf(stderr, "Error: --dataset must be digits or alpha (got '%s')\n", argv[i]);
                return invalid(args);
            }
            i++;
        } else if (strcmp(argv[i], "--data") == 0) {
            // Check if next argument is a path (not a flag)
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                // Custom path provided
                args.dataPath = argv[++i];
            } else {
                // No path provided, will use defaults
                args.dataPath = "";  // Empty string signals "use default"
            }
            if (args.useStatic == -1) args.useStatic = 0;  // --data implies PNG
            i++;
        } else if (strcmp(argv[i], "--static") == 0) {
            args.useStatic = 1; i++;
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            args.modelFile = argv[++i]; i++;
        } else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc) {
            args.imageFile = argv[++i];
            args.images = &argv[i++];
            args.imageCount = 1;
            // recognize takes several; words that older versions took alone keep their meaning
            while (args.command == CMD_RECOGNIZE && i < argc && argv[i][0] != '-' && strcmp(argv[i], "digits") != 0 &&
                   strcmp(argv[i], "alpha") != 0 && strcmp(argv[i], "run") != 0) { args.imageCount++; i++; }
        } else if (strcmp(argv[i], "--pdf") == 0 && i + 1 < argc) {
            args.pdfFile = argv[i + 1]; i += 2;
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            args.outputFolder = argv[++i]; i++;
        } else if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            args.configFile = argv[++i]; i++;
        } else if (strcmp(argv[i], "--phrases") == 0 && i + 1 < argc) {
            args.phrasesFile = argv[++i]; i++;
        } else if (strcmp(argv[i], "--lines") == 0 && i + 1 < argc) {
            args.linesFolder = argv[++i]; i++;
        } else if (strcmp(argv[i], "--photo") == 0) {
            args.photo = 1; i++;
        } else if (strcmp(argv[i], "--passes") == 0 && i + 1 < argc) {
            if (readNumber(argv[i], argv[i + 1], &args.passes) != 0) return invalid(args);
            i += 2;
        } else if (strcmp(argv[i], "--optimizer") == 0 && i + 1 < argc) {
            OptimizerType type;
            i++;
            if (optimizerFromName(argv[i], &type) != 0) {
                fprintf(stderr, "Error: --optimizer must be adamw or sgd (got '%s')\n", argv[i]);
                args.command = CMD_INVALID;
                return args;
            }
            args.optimizer = type;
            i++;
        } else if (strcmp(argv[i], "--split") == 0 && i + 1 < argc) {
            static const char *names[] = { "train", "val", "test", "all" };
            int s = 0;
            i++;
            while (s < 4 && strcmp(argv[i], names[s]) != 0) s++;
            if (s == 4) {
                fprintf(stderr, "Error: --split must be train, val, test or all (got '%s')\n", argv[i]);
                args.command = CMD_INVALID;
                return args;
            }
            args.split = (DatasetSplit)s;
            i++;
        } else if (strcmp(argv[i], "--grid") == 0 && i + 1 < argc) {
            if (readNumber(argv[i], argv[i + 1], &args.gridSize) != 0) return invalid(args);
            i += 2;
        } else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            if (readNumber(argv[i], argv[i + 1], &args.benchmarkReps) != 0) return invalid(args);
            i += 2;
        } else if (strcmp(argv[i], "--load") == 0) {
            args.loadModel = 1; i++;
        } else if (strcmp(argv[i], "--resume") == 0) {
            args.resumeModel = 1; i++;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (readNumber(argv[i], argv[i + 1], &args.seed) != 0) return invalid(args);
            i += 2;
        } else if (strcmp(argv[i], "--json") == 0) {
            args.json = 1; i++;
        } else if (strcmp(argv[i], "--verbose") == 0 || strcmp(argv[i], "-v") == 0) {
            args.verbose = 1; i++;
        } else if (strcmp(argv[i], "--model-type") == 0 && i + 1 < argc) {
            i++;
            modelTypeSpecified = 1;
            if (strcmp(argv[i], "cnn") == 0) {
                args.modelType = MODEL_CNN;
            } else if (strcmp(argv[i], "feedforward") == 0 || strcmp(argv[i], "ff") == 0) {
                args.modelType = MODEL_FEEDFORWARD;
            } else {
                fprintf(stderr, "Error: --model-type must be cnn or ff (got '%s')\n", argv[i]);
                return invalid(args);
            }
            i++;
        } else if (strcmp(argv[i], "--features") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "hog") == 0) {
                args.featureMode = FEATURE_HOG;
            } else if (strcmp(argv[i], "raw") == 0) {
                args.featureMode = FEATURE_RAW;
            } else {
                fprintf(stderr, "Error: --features must be raw or hog (got '%s')\n", argv[i]);
                return invalid(args);
            }
            i++;
        } else if (strcmp(argv[i], "digits") == 0) {
            // Legacy: support "command digits" format
            args.dataset = DATASET_SPEC_DIGITS; i++;
        } else if (strcmp(argv[i], "alpha") == 0) {
            // Legacy: support "command alpha" format
            args.dataset = DATASET_SPEC_ALPHA; i++;
        } else if (strcmp(argv[i], "run") == 0) {
            // Legacy: support "run" as load flag
            args.loadModel = 1; i++;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            args.command = CMD_HELP;
            return args;
        } else {
            // Those with a value get here if it is missing
            fprintf(stderr, "Error: Unknown option, or one without its value: %s\n", argv[i]);
            return invalid(args);
        }
    }
    
    // Determine useStatic if not specified
    // Logic:
    // - If --image provided: default to PNG (realistic testing)
    // - If recognize or eval command: PNG (they read images)
    // - If --data specified: PNG
    // - Otherwise: static (faster training/testing)
    if (args.useStatic == -1) {
        if (args.command == CMD_RECOGNIZE || args.command == CMD_EVAL || args.dataPath != NULL || args.imageFile != NULL) {
            args.useStatic = 0;  // PNG
        } else {
            args.useStatic = 1;  // Static by default for train/test/benchmark without images
        }
    }

    // Default to CNN for alpha + PNG: a plain FeedForward has no spatial weight
    // sharing, so it generalizes poorly across fonts/sizes/positions compared
    // to a CNN. Only applies when the user didn't explicitly pick a model type.
    if (!modelTypeSpecified && args.dataset == DATASET_SPEC_ALPHA && !args.useStatic) {
        args.modelType = MODEL_CNN;
    }

    if (args.linesFolder && !args.modelFile) args.modelFile = "IO/models/line_reader.bin";

    // Apply defaults if not specified
    // Empty dataPath ("") means use defaults for PNG
    if (!args.modelFile || args.gridSize == 0 ||
        (args.dataPath != NULL && args.dataPath[0] == '\0')) {
        const char *defaultData, *defaultModel;
        int defaultGrid;
        getDefaultPaths(args.dataset, args.useStatic, args.modelType, &defaultData, &defaultModel, &defaultGrid);
        
        if (!args.modelFile) args.modelFile = defaultModel;
        if (args.gridSize == 0) args.gridSize = defaultGrid;
        
        // If dataPath is empty string, replace with default
        if (args.dataPath != NULL && args.dataPath[0] == '\0') {
            args.dataPath = defaultData;
        }
    }
    
    // Validation
    if (args.linesFolder && args.command == CMD_TRAIN && args.loadModel) {
        fprintf(stderr, "Error: --load does not apply to --lines; use --resume to train a model further\n");
        args.command = CMD_INVALID;
    }
    if (args.photo && args.command != CMD_RECOGNIZE) {
        fprintf(stderr, "Error: --photo only applies to recognize\n");
        args.command = CMD_INVALID;
    }
    if (args.outputFolder && args.command != CMD_RECOGNIZE) {
        fprintf(stderr, "Error: --output only applies to recognize\n");
        args.command = CMD_INVALID;
    }
    if (args.pdfFile && args.command != CMD_RECOGNIZE) {
        fprintf(stderr, "Error: --pdf only applies to recognize\n");
        args.command = CMD_INVALID;
    }
    if (args.command == CMD_RECOGNIZE && !args.imageFile) {
        fprintf(stderr, "Error: recognize command requires --image option\n");
        args.command = CMD_INVALID;
    }
    
    return args;
}