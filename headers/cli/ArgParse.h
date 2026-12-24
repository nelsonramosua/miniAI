/**
 * @file
 * @brief Command-line arguments: their types, the parser and the help text.
 */
#ifndef ARGPARSE_H
#define ARGPARSE_H

#include "../core/ModelInterface.h"
#include "../dataset/Dataset.h"

/** Command types. */
typedef enum {
    CMD_TRAIN,      ///< Train a model
    CMD_TEST,       ///< Test a model on a dataset or on one image
    CMD_EVAL,       ///< Accuracy on unseen fonts and error rate on phrases
    CMD_BENCHMARK,  ///< Search for the best hyperparameters
    CMD_RECOGNIZE,  ///< Read the text of an image
    CMD_HELP,       ///< Show the help text
    CMD_VERSION,    ///< Show the version
    CMD_INVALID     ///< Unknown command or wrong options
} CommandType;

/** Dataset specification. */
typedef enum {
    DATASET_SPEC_DIGITS,  ///< 0 to 9
    DATASET_SPEC_ALPHA,   ///< Digits, capitals and small letters
    DATASET_SPEC_CUSTOM   ///< Any other name given to --dataset
} DatasetSpec;

/** Feature extraction mode. Parsed from --features, but nothing uses it yet. */
typedef enum {
    FEATURE_RAW,       ///< Raw pixel values (default)
    FEATURE_HOG        ///< HOG features
} FeatureMode;

/** Parsed command-line arguments. Strings point into argv or to constants, so nothing is freed. */
typedef struct {
    CommandType command;       ///< What to do
    DatasetSpec dataset;       ///< Characters to work with
    ModelType modelType;       ///< Model type: feedforward, cnn
    FeatureMode featureMode;   ///< Feature extraction: raw, hog. Not used by any command yet
    
    const char *dataPath;      ///< Path to data (directory for PNG, file for phrase)
    const char *modelFile;     ///< Path to model file
    const char *imageFile;     ///< Path to image file (for test/recognize); the first if there are several
    char *const *images;       ///< recognize: all that --image names, files and folders
    int imageCount;            ///< How many
    const char *outputFolder;  ///< recognize: write the text of each image into this folder
    const char *pdfFile;       ///< recognize: write a PDF document of the images whose text can be searched
    const char *configFile;    ///< Path to config file
    
    DatasetSplit split;        ///< Which fonts test/eval measure (default: validation)
    int gridSize;              ///< Grid size (0 = auto-detect)
    const char *phrasesFile;   ///< eval: labels file to read instead of the built-in ones
    const char *linesFolder;   ///< train: lines from tools/generateLines.py, trains a line reader
    int photo;                 ///< recognize: the image is a photograph of a sheet of paper
    int passes;                ///< train --lines: times over the data, 0 = default
    int optimizer;             ///< OptimizerType, or -1 to use the config
    int benchmarkReps;         ///< Benchmark repetitions (default 3)
    int loadModel;             ///< Load existing model (1) or train (0)
    int resumeModel;           ///< Load existing model and continue training (1)
    int useStatic;             ///< Use static in-memory dataset (1) or PNG (0)
    int verbose;               ///< Verbose output
    int json;                  ///< recognize: lines with their places, as JSON
    int seed;                  ///< Random seed (0 = random, >0 = fixed for reproducibility)
} CommandArgs;

/**
 * Parses the command line and fills in defaults: PNG data for commands that read images, a CNN for alpha with
 * PNG data, and the usual paths.
 * @return The arguments; `command` is CMD_INVALID on an error (most are explained on stderr) and CMD_HELP
 *     without arguments.
 */
CommandArgs parseArgs(int argc, char **argv);

/**
 * Prints usage information.
 * @param progName  Name shown in the examples.
 */
void printUsage(const char *progName);

/**
 * Gets the default paths and grid size of a dataset. Any of the outputs may be NULL.
 * @param spec  Dataset.
 * @param useStatic  1 for the dataset in memory, 0 for PNG files.
 * @param modelType  CNN models on PNG data have files of their own.
 * @param[out] dataPath  Folder of the images, NULL for static and custom datasets.
 * @param[out] modelFile  Where the model is kept.
 * @param[out] gridSize  Side of the input grid.
 */
void getDefaultPaths(DatasetSpec spec, int useStatic, ModelType modelType, const char **dataPath,
                    const char **modelFile, int *gridSize);

#endif // ARGPARSE_H