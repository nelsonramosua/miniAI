/**
 * @file
 * @brief Training, testing and benchmarking of networks that read letters.
 */
#include "../../headers/dataset/TestUtils.h"
#include "../../headers/dataset/Metrics.h"
#include "../../headers/core/ModelInterface.h"
#include "../../headers/core/Optim.h"
#include "../../headers/utils/Utils.h"
#include "../../AIHeader.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// ============================================================================
// Training and Testing Functions
// ============================================================================

/** Average loss over a few random samples, for progress output. */
static float sampleLoss(BaseModel *model, Dataset *ds, Arena *scratch) {
    float total = 0.0f;
    int count = 0;
    for (int k = 0; k < LOSS_SAMPLES; k++) {
        int idx = rand() % datasetGetNumSamples(ds);
        float *sample = datasetGetSample(ds, idx);
        int label = datasetGetLabel(ds, idx);
        if (!sample || label < 0) continue;

        arenaReset(scratch);
        Tensor *input = tensorAlloc(scratch, ds->inputSize, 1);
        if (!input) break;
        memcpy(input->data, sample, (size_t)ds->inputSize * sizeof(float));
        total += modelComputeLoss(model, modelForward(model, input, scratch), label, scratch);
        count++;
    }
    return count ? total / (float)count : 0.0f;
}

/** Creates the directory that will hold `path` (one level, e.g. IO/models). */
static void ensureParentDir(const char *path) {
    char dir[512];
    snprintf(dir, sizeof(dir), "%s", path);
    char *slash = strrchr(dir, '/');
    if (!slash || slash == dir) return;
    *slash = '\0';
    mkdir(dir, 0755);  // fails harmlessly if it exists; a real problem shows up when saving
}

/** Whether `path` can be created or overwritten. Leaves an existing file as it is and creates none. */
static int canWrite(const char *path) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd >= 0) {
        close(fd);
        unlink(path);
        return 1;
    }
    fd = errno == EEXIST ? open(path, O_WRONLY) : -1;
    if (fd < 0) return 0;
    close(fd);
    return 1;
}

float trainModel(BaseModel *model, Dataset *train, Dataset *val, Arena *scratch, const char *saveFile) {
    float lr = g_trainConfig.learningRate;
    int numSamples = datasetGetNumSamples(train);
    float noise = train->isStatic ? STATIC_NOISE : PNG_NOISE;
    int decayStep = train->isStatic ? DECAY_STEP : PNG_DECAY_STEP;
    float result = -1.0f;
    float *batchSamples[BATCH_SIZE];
    int batchLabels[BATCH_SIZE];

    printf("--- TRAINING PHASE (%s) [%s] ---\n", train->name, modelTypeName(model->type));
    if (g_trainConfig.verbose)
        printf("[verbose] up to %d passes, batch=%d, initial LR=%.4f, decay every %d passes (x%.1f)\n\n",
               TOTAL_PASSES, BATCH_SIZE, lr, decayStep, DECAY_RATE);

    // Find out now, not after hours of training, that the model cannot be written
    ensureParentDir(saveFile);
    if (!val && !canWrite(saveFile)) { fprintf(stderr, "Error: Could not write to %s\n", saveFile); return -1.0f; }

    int *indices = malloc((size_t)numSamples * sizeof(int));
    if (!indices) { fprintf(stderr, "Error: Could not allocate indices array\n"); return -1.0f; }
    for (int i = 0; i < numSamples; i++) indices[i] = i;

    float best = -1.0f;
    int bestPass = 0;
    for (int pass = 1; pass <= TOTAL_PASSES; pass++) {
        shuffle(indices, numSamples);

        int count = 0;
        for (int i = 0; i < numSamples; i++) {
            float *sample = datasetGetSample(train, indices[i]);
            int label = datasetGetLabel(train, indices[i]);
            if (sample && label >= 0) {
                batchSamples[count] = sample;
                batchLabels[count] = label;
                count++;
            }
            if (count == 0 || (count < BATCH_SIZE && i < numSamples - 1)) continue;

            arenaReset(scratch);
            if (modelAccumulateBatch(model, batchSamples, batchLabels, count, noise, scratch) != 0) {
                fprintf(stderr, "Error: Training step failed\n");
                goto cleanup;
            }
            modelUpdateWeights(model, lr, count);
            count = 0;
        }

        if (pass % decayStep == 0) lr *= DECAY_RATE;

        if (val && (pass % VAL_INTERVAL == 0 || pass == TOTAL_PASSES)) {
            Metrics m;
            if (metricsEvaluate(model, val, scratch, &m) != 0) goto cleanup;
            float acc = metricsExactPct(&m);
            float accNoCase = metricsIgnoreCasePct(&m);
            metricsFree(&m);

            int improved = acc > best;
            if (improved) {
                best = acc;
                bestPass = pass;
                if (modelSaveBase(model, saveFile) != 0) goto cleanup;
            }
            if (g_trainConfig.verbose || improved)
                printf("Pass %d/%d | Loss: %.4f | Validation: %.2f%% (ignoring case %.2f%%) | LR: %.6f%s\n", pass,
                       TOTAL_PASSES, sampleLoss(model, train, scratch), acc, accNoCase, lr, improved ? " | best" : "");
            fflush(stdout);
            if (pass - bestPass >= EARLY_STOP_PASSES) {
                printf("No improvement for %d passes, stopping.\n", EARLY_STOP_PASSES);
                break;
            }
        } else if (!val && (pass % decayStep == 0 || (g_trainConfig.verbose && pass % 100 == 0))) {
            printf("Pass %d/%d | Avg Loss: %.6f | LR: %.6f\n", pass, TOTAL_PASSES, sampleLoss(model, train, scratch), lr);
        }
    }

    if (val) {
        if (modelLoadBase(model, saveFile) != 0) goto cleanup;
        printf("Kept pass %d: %.2f%% on validation fonts\n", bestPass, best);
        result = best;
    } else {
        if (modelSaveBase(model, saveFile) != 0) goto cleanup;
        result = 0.0f;
    }
    printf("Model saved to %s\n", saveFile);

cleanup:
    free(indices);
    return result;
}

/** Accuracy with STRESS_NOISE random pixels flipped, in percent. */
static float robustnessScore(BaseModel *model, Dataset *ds, Arena *scratch) {
    int correct = 0;
    int tested = 0;
    for (int i = 0; i < STRESS_TRIALS; i++) {
        int idx = rand() % datasetGetNumSamples(ds);
        float *sample = datasetGetSample(ds, idx);
        if (!sample) continue;

        arenaReset(scratch);
        Tensor *input = tensorAlloc(scratch, ds->inputSize, 1);
        if (!input) break;
        memcpy(input->data, sample, (size_t)ds->inputSize * sizeof(float));
        for (int n = 0; n < STRESS_NOISE; n++) {
            int pixel = rand() % ds->inputSize;
            input->data[pixel] = 1.0f - input->data[pixel];
        }
        correct += modelPredict(model, input, scratch, NULL) == datasetGetLabel(ds, idx);
        tested++;
    }
    return tested ? 100.0f * (float)correct / (float)tested : 0.0f;
}

void testRobustness(BaseModel *model, Dataset *ds, Arena *scratch) {
    printf("\n--- STRESS TEST (SALT & PEPPER) (%d SAMPLES) ---\n", STRESS_TRIALS);
    printf("Robustness Score (%d-pixel noise): %.2f%%\n", STRESS_NOISE, robustnessScore(model, ds, scratch));
}

void visualDemo(BaseModel *model, Dataset *ds, Arena *scratch) {
    printf("\n--- VISUAL DEMO ---\n");
    
    int idx = rand() % ds->outputSize;
    float *sample = datasetGetSampleForClass(ds, idx);
    if (!sample) {
        printf("Could not get sample for demo\n");
        return;
    }
    
    arenaReset(scratch);
    Tensor *input = tensorAlloc(scratch, ds->inputSize, 1);
    if (!input) return;
    memcpy(input->data, sample, (size_t)ds->inputSize * sizeof(float));
    
    for (int i = 0; i < 3; i++) {
        int pos = rand() % ds->inputSize;
        input->data[pos] = 1.0f - input->data[pos];
    }
    
    printf("Noisy sample of '%c':\n", ds->charMap[idx]);
    printDigit(input->data, ds->gridSize);
    
    float conf;
    int guess = modelPredict(model, input, scratch, &conf);
    if (guess < 0) return;
    printf("AI Prediction: '%c' (Confidence: %.2f%%)\n", 
           ds->charMap[guess], conf * 100);
}

/**
 * Trains `repetitions` models and scores each: validation accuracy when there are held-out fonts, noise
 * robustness otherwise (static datasets have a single sample per class).
 * @param[in,out] result  Setting to try; gets the mean score and its deviation.
 * @param train  Training data.
 * @param val  Validation data, or NULL.
 * @param perm  Arena for the models; reset for each one.
 * @param scratch  Working memory.
 * @param repetitions  Models to train.
 * @param modelType  Kind of model.
 * @param checkpoint  File the models are saved to while training.
 * @return 0 on success, -1 on failure.
 */
static int runSingleExperiment(BenchmarkResult *result, Dataset *train, Dataset *val, Arena *perm, Arena *scratch,
                               int repetitions, ModelType modelType, const char *checkpoint) {
    float *scores = malloc((size_t)repetitions * sizeof(float));
    if (!scores) return -1;

    TrainingConfig saved = g_trainConfig;
    g_trainConfig.learningRate = result->learningRate;
    int status = 0;
    float sum = 0.0f;
    for (int rep = 0; rep < repetitions && status == 0; rep++) {
        arenaReset(perm);
        BaseModel *model = createModel(perm, modelType, train->inputSize, result->hiddenSize, train->outputSize);
        float score = model ? trainModel(model, train, val, scratch, checkpoint) : -1.0f;
        if (score < 0) { status = -1; break; }
        scores[rep] = val ? score : robustnessScore(model, train, scratch);
        sum += scores[rep];
    }
    g_trainConfig = saved;

    if (status == 0) {
        result->avgScore = sum / (float)repetitions;
        float squares = 0.0f;
        for (int i = 0; i < repetitions; i++) {
            float diff = scores[i] - result->avgScore;
            squares += diff * diff;
        }
        result->stdDev = sqrtf(squares / (float)repetitions);
    }
    free(scores);
    return status;
}

int runBenchmark(Dataset *ds, Arena *perm, Arena *scratch, int repetitions, ModelType modelType) {
    static const int hiddenSizes[] = {16, 32, 64, 128, 256, 512, 1024};
    static const float learningRates[] = {0.0003f, 0.001f, 0.002f, 0.004f, 0.01f, 0.02f};
    // The CNN's layers have fixed sizes, so only the learning rate matters for it
    int numHidden = modelType == MODEL_CNN ? 1 : (int)(sizeof(hiddenSizes) / sizeof(hiddenSizes[0]));
    int numLR = (int)(sizeof(learningRates) / sizeof(learningRates[0]));
    if (repetitions < 1) { fprintf(stderr, "Error: --reps must be at least 1\n"); return 1; }

    // Never overwrite the user's trained model with a benchmark candidate
    char checkpoint[] = "/tmp/miniAI_bench_XXXXXX";
    int fd = mkstemp(checkpoint);
    if (fd < 0) { fprintf(stderr, "Error: Could not create a temporary checkpoint\n"); return 1; }
    close(fd);

    Dataset *val = datasetSplit(ds, SPLIT_VAL);
    Dataset *train = val ? datasetSplit(ds, SPLIT_TRAIN) : NULL;
    Dataset *trainOn = train ? train : ds;
    Dataset *valOn = train ? val : NULL;

    printf("--- BENCHMARK (N=%d) [%s] on %s, score = %s ---\n", repetitions, modelTypeName(modelType), ds->name,
           valOn ? "validation accuracy" : "noise robustness");

    BenchmarkResult best = { .avgScore = -1.0f };
    int status = 0;
    for (int h = 0; h < numHidden && status == 0; h++) {
        for (int l = 0; l < numLR; l++) {
            BenchmarkResult r = {
                .hiddenSize = modelType == MODEL_CNN ? DEFAULT_HIDDEN : hiddenSizes[h],
                .learningRate = learningRates[l]
            };
            status = runSingleExperiment(&r, trainOn, valOn, perm, scratch, repetitions, modelType, checkpoint);
            if (status != 0) break;
            int isBest = r.avgScore > best.avgScore;
            if (isBest) best = r;
            printf("RESULT Hidden=%-4d LR=%.4f | %6.2f%% +- %.2f%s\n\n", r.hiddenSize, r.learningRate, r.avgScore,
                   r.stdDev, isBest ? " <-- best so far" : "");
            fflush(stdout);
        }
    }

    remove(checkpoint);
    datasetFree(train);
    datasetFree(val);
    if (status != 0) { fprintf(stderr, "Error: Benchmark run failed\n"); return 1; }

    printf("WINNER: Hidden=%d, LR=%.4f (Avg: %.2f%%)\n", best.hiddenSize, best.learningRate, best.avgScore);
    char configFile[256];
    bestConfigPath(configFile, sizeof(configFile), strcmp(ds->name, "DIGITS") == 0, ds->isStatic, modelType);
    saveBestConfig(configFile, best.hiddenSize, best.learningRate);
    return 0;
}

// ===== CONFIGURATION MANAGEMENT =====

void bestConfigPath(char *out, size_t size, int isDigits, int isStatic, ModelType modelType) {
    snprintf(out, size, "IO/configs/best_config_%s_%s%s.txt", isDigits ? "digits" : "alpha",
             isStatic ? "static" : "png", modelType == MODEL_CNN ? "_cnn" : modelType == MODEL_HOG ? "_hog" : "");
}

void loadBestConfig(const char *configFile) {
    FILE *f = fopen(configFile, "r");
    if (!f) return;

    int hidden;
    float lr;
    char name[16];
    OptimizerType optimizer;
    // The optimizer is part of the result: a learning rate only means something together with it
    if (fscanf(f, "%d %f %15s", &hidden, &lr, name) == 3 && optimizerFromName(name, &optimizer) == 0) {
        g_trainConfig.hiddenSize = hidden;
        g_trainConfig.learningRate = lr;
        g_trainConfig.optimizer = optimizer;
        printf("Loaded config: Hidden=%d, LR=%.4f, %s\n", hidden, lr, name);
    } else {
        fprintf(stderr, "Warning: ignoring %s: expected hidden size, learning rate and optimizer (adamw or sgd)\n", configFile);
    }
    fclose(f);
}

void saveBestConfig(const char *configFile, int hiddenSize, float lr) {
    int fd = open(configFile, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd == -1) { fprintf(stderr, "Warning: Could not save config to %s\n", configFile); return; }
    FILE *f = fdopen(fd, "w");
    if (!f) { close(fd); fprintf(stderr, "Warning: Could not save config to %s\n", configFile); return; }

    fprintf(f, "%d\n%f\n%s\n", hiddenSize, lr, optimizerName((OptimizerType)g_trainConfig.optimizer));
    fclose(f);
    printf("Saved optimized config to %s\n", configFile);
}
