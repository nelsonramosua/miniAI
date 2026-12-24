/**
 * @file
 * @brief Version, defaults and limits shared by the whole program, and the training configuration.
 */
#ifndef AI_HEADER_H
#define AI_HEADER_H

/** Version shown by `miniAI version`. */
#define MINIAI_VERSION "0.1.0"

// --- Network Architecture Defaults ---
#define DEFAULT_HIDDEN  512     ///< Default number of hidden neurons

// --- Training Parameters ---
#define DEFAULT_LR      0.003f   ///< For AdamW; SGD needs about 0.01
#define WEIGHT_DECAY    0.01f    ///< Each step shrinks weights by learning rate * this
#define GRAD_CLIP_NORM  5.0f     ///< Upper bound for the norm of the whole gradient

#define TOTAL_PASSES    1500     ///< Upper bound of passes; with validation fonts training stops much earlier
#define DECAY_STEP      300      ///< Static datasets: passes between learning rate decays
#define PNG_DECAY_STEP  12       ///< The same as DECAY_STEP for PNG datasets, where one pass is over 1,000 batches
#define DECAY_RATE      0.5f     ///< What the learning rate is multiplied by at each decay
/**
 * Share of pixels flipped while training on static datasets.
 * They have one sample per class, so noise is their only variation; on PNG datasets it costs far more
 * accuracy than it brings.
 */
#define STATIC_NOISE    0.20f
#define PNG_NOISE       0.0f  ///< The same as STATIC_NOISE for PNG datasets

#define BATCH_SIZE      32       ///< mini-batch size

#define VAL_INTERVAL      5      ///< passes between validation checks
#define EARLY_STOP_PASSES 15     ///< stop after this many passes without a better validation score
#define LOSS_SAMPLES      50     ///< samples behind the loss shown while training

/** Changes whenever glyphNormalize() output changes; models only fit the version they trained on. */
#define PREPROCESS_VERSION 3

// --- Line reader (train --lines) ---
#define LINE_LR           0.001f ///< Highest learning rate, after the warm-up
#define LINE_PASSES       10     ///< Times over the training lines, unless --passes says otherwise
#define LINE_BATCH        64     ///< Lines per training step
#define LINE_WARMUP_STEPS 500    ///< Steps over which the learning rate rises to LINE_LR
#define LINE_CHECK_STEPS  1000   ///< steps between validation checks

/** Scratch memory for reading; the line reader needs most, up to about 80 KB per column of image. */
#define READ_ARENA      ((size_t)384 * 1024 * 1024)

/** Memory for a model: weights, gradients and two optimizer averages. */
#define MODEL_ARENA     ((size_t)64 * 1024 * 1024)

// --- Testing Parameters ---
#define STRESS_TRIALS   1000   ///< Noisy samples tried by testRobustness()
#define STRESS_NOISE    2      ///< pixels to flip
#define PHRASE_LABELS   "IO/images/testPhrases/labels.tsv"  ///< Labelled phrases read by eval
#define SCREEN_LABELS   "IO/images/testPhrases/screens.tsv"   ///< web-style: small, coloured, dark mode

// --- Benchmarking Parameters ---
#define BENCHMARK_REPETITIONS 1  ///< Default of TrainingConfig::benchmarkReps

/** Training parameters that can be adjusted at run time. */
typedef struct {
    int   hiddenSize;   ///< Hidden neurons of a feedforward model
    float learningRate; ///< Learning rate at the start
    int   benchmarkReps;  ///< Models trained per benchmark setting
    int   optimizer;    ///< OptimizerType: 0 = AdamW, 1 = SGD with momentum
    int   verbose;      ///< 0 = normal output, 1 = verbose (loss every pass, etc.)
    int   seed;         ///< 0 = random seed, >0 = fixed seed for reproducibility
} TrainingConfig;

/** Global training configuration (replaces individual globals). Each program defines it once. */
extern TrainingConfig g_trainConfig;

/** The configuration a run starts with, before arguments and saved configs change it. */
static inline TrainingConfig defaultTrainingConfig(void) {
    return (TrainingConfig){
        .hiddenSize = DEFAULT_HIDDEN,
        .learningRate = DEFAULT_LR,
        .benchmarkReps = BENCHMARK_REPETITIONS,
        .optimizer = 0,
        .verbose = 0,
        .seed = 0
    };
}

#endif