#ifndef AI_HEADER_H
#define AI_HEADER_H

// --- Project Version ---
#define MINIAI_VERSION "0.1.0"

// --- Network Architecture Defaults ---
#define DEFAULT_HIDDEN  512     // default hidden layer neurons

// --- Training Parameters ---
#define DEFAULT_LR      0.005f   // Good for CNN training
#define LAMBDA          0.0012f  // Stronger L2 regularization (low data/param ratio)
#define GRAD_CLIP       2.0f     // Gradient clipping threshold

#define TOTAL_PASSES    1500     // Quick test - increase for full training
#define DECAY_STEP      300      // Decay 5 times
#define DECAY_RATE      0.5f
#define TRAIN_NOISE     0.20f    // Noise augmentation for regularization

#define BATCH_SIZE      32       // mini-batch size

#define VAL_INTERVAL      5      // passes between validation checks
#define EARLY_STOP_PASSES 60     // stop after this many passes without a better validation score
#define LOSS_SAMPLES      50     // samples behind the loss shown while training

// Changes whenever glyphNormalize() output changes; models only fit the version they trained on
#define PREPROCESS_VERSION 2

// --- Testing Parameters ---
#define STRESS_TRIALS   1000
#define STRESS_NOISE    2      // pixels to flip
#define PHRASE_LABELS   "IO/images/testPhrases/labels.tsv"

// --- Benchmarking Parameters ---
#define BENCHMARK_REPETITIONS 1

// --- Training Configuration ---
// Holds runtime-adjustable training parameters
typedef struct {
    int   hiddenSize;
    float learningRate;
    int   benchmarkReps;
    int   verbose;      // 0 = normal output, 1 = verbose (loss every pass, etc.)
    int   seed;         // 0 = random seed, >0 = fixed seed for reproducibility
} TrainingConfig;

// Global training config instance (replaces individual globals)
extern TrainingConfig g_trainConfig;

// Helper to initialize default training config
static inline TrainingConfig defaultTrainingConfig(void) {
    return (TrainingConfig){
        .hiddenSize = DEFAULT_HIDDEN,
        .learningRate = DEFAULT_LR,
        .benchmarkReps = BENCHMARK_REPETITIONS,
        .verbose = 0,
        .seed = 0
    };
}

#endif