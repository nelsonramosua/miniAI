#include "../../headers/dataset/TestUtils.h"
#include "../../headers/core/ModelInterface.h"
#include "../../headers/core/models/FeedForward.h"
#include "../../headers/core/models/CNN.h"
#include "../../headers/utils/Utils.h"
#include "../../AIHeader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

extern TrainingConfig g_trainConfig;

// ============================================================================
// Training and Testing Functions
// ============================================================================

void trainModel(BaseModel *model, Dataset *ds, Arena *scratch) {
    printf("--- TRAINING PHASE (%s) [%s] ---\n", ds->name, modelTypeName(model->type));
    if (g_trainConfig.verbose)
        printf("[verbose] %d passes, batch=%d, initial LR=%.4f, decay every %d passes (x%.1f)\n\n",
               TOTAL_PASSES, BATCH_SIZE, g_trainConfig.learningRate, DECAY_STEP, DECAY_RATE);

    float lr = g_trainConfig.learningRate;
    
    int numSamples = datasetGetNumSamples(ds);
    int *indices = (int*)malloc(numSamples * sizeof(int));
    if (!indices) { fprintf(stderr, "Error: Could not allocate indices array\n"); return; }

    for(int i = 0; i < numSamples; i++) indices[i] = i;

    // FeedForward trains via batched GEMM (whole mini-batch as one matrix-matrix
    // multiply). CNN trains data-parallel across the batch (one thread per
    // sample, reusing the unchanged per-sample forward/backward). Other model
    // types still accumulate gradients per sample, sequentially.
    float *batchSamples[BATCH_SIZE];
    int batchLabels[BATCH_SIZE];

    Arena *cnnSlotScratch[BATCH_SIZE];
    if (model->type == MODEL_CNN) {
        for (int b = 0; b < BATCH_SIZE; b++) cnnSlotScratch[b] = arenaInit(MB);
    }

    for (int pass = 0; pass < TOTAL_PASSES; pass++) {
        shuffle(indices, numSamples);

        if (model->type == MODEL_FEEDFORWARD) {
            int count = 0;

            for (int i = 0; i < numSamples; i++) {
                int idx = indices[i];
                int label = datasetGetLabel(ds, idx);
                float *sample = datasetGetSample(ds, idx);

                if (sample && label >= 0) {
                    batchSamples[count] = sample;
                    batchLabels[count] = label;
                    count++;
                }

                if (count == BATCH_SIZE || i == numSamples - 1) {
                    if (count > 0) {
                        arenaReset(scratch);
                        ffAccumulateGradientsBatch(model, batchSamples, batchLabels, count, (float)TRAIN_NOISE, scratch);
                        modelUpdateWeights(model, lr, count);
                        count = 0;
                    }
                }
            }
        } else if (model->type == MODEL_CNN) {
            int count = 0;

            for (int i = 0; i < numSamples; i++) {
                int idx = indices[i];
                int label = datasetGetLabel(ds, idx);
                float *sample = datasetGetSample(ds, idx);

                if (sample && label >= 0) {
                    batchSamples[count] = sample;
                    batchLabels[count] = label;
                    count++;
                }

                if (count == BATCH_SIZE || i == numSamples - 1) {
                    if (count > 0) {
                        cnnAccumulateGradientsBatch(model, batchSamples, batchLabels, count, (float)TRAIN_NOISE, cnnSlotScratch);
                        modelUpdateWeights(model, lr, count);
                        count = 0;
                    }
                }
            }
        } else {
            int currentBatchSize = 0;

            for (int i = 0; i < numSamples; i++) {
                arenaReset(scratch);
                int idx = indices[i];
                int label = datasetGetLabel(ds, idx);

                float *sample = datasetGetSample(ds, idx);

                if (sample && label >= 0) {
                    // Use model interface - it handles noise internally
                    modelAccumulateGradients(model, sample, label, (float)TRAIN_NOISE, scratch);
                    currentBatchSize++;
                }

                if (currentBatchSize == BATCH_SIZE || i == numSamples - 1) {
                    if (currentBatchSize > 0) {
                        modelUpdateWeights(model, lr, currentBatchSize);
                        currentBatchSize = 0;
                    }
                }
            }
        }

        // Learning rate decay and diagnostic logging
        if (pass > 0 && pass % (DECAY_STEP) == 0) {
            lr *= DECAY_RATE;
            
            // Compute diagnostic loss averaged over 50 samples
            float totalLoss = 0;
            int lossCount = 0;
            for (int k = 0; k < 50; k++) {
                arenaReset(scratch);
                int testIdx = rand() % numSamples;
                int testLabel = datasetGetLabel(ds, testIdx);
                Tensor *input = tensorAlloc(scratch, ds->inputSize, 1);
                float *sample = datasetGetSample(ds, testIdx);
                if (sample && testLabel >= 0) {
                    memcpy(input->data, sample, ds->inputSize * sizeof(float));
                    Tensor *output = modelForward(model, input, scratch);
                    totalLoss += modelComputeLoss(model, output, testLabel, scratch);
                    lossCount++;
                }
            }
            if (lossCount > 0) {
                printf("Pass %d | Avg Loss: %.6f | LR: %f\n", pass, totalLoss / lossCount, lr);
            }
        } else if (g_trainConfig.verbose && pass % 100 == 0 && pass > 0) {
            float totalLoss = 0;
            int lossCount = 0;
            for (int k = 0; k < 50; k++) {
                arenaReset(scratch);
                int testIdx = rand() % numSamples;
                int testLabel = datasetGetLabel(ds, testIdx);
                Tensor *input = tensorAlloc(scratch, ds->inputSize, 1);
                float *sample = datasetGetSample(ds, testIdx);
                if (sample && testLabel >= 0) {
                    memcpy(input->data, sample, ds->inputSize * sizeof(float));
                    Tensor *output = modelForward(model, input, scratch);
                    totalLoss += modelComputeLoss(model, output, testLabel, scratch);
                    lossCount++;
                }
            }
            if (lossCount > 0) {
                printf("Pass %d/%d | Avg Loss: %.6f | LR: %.6f\n", pass, TOTAL_PASSES, totalLoss / lossCount, lr);
            }
        }
    }
    
    free(indices);
    if (model->type == MODEL_CNN) {
        for (int b = 0; b < BATCH_SIZE; b++) arenaFree(cnnSlotScratch[b]);
    }
    modelSaveBase(model, ds->saveFile);
}

void testPerfect(BaseModel *model, Dataset *ds, Arena *scratch) {
    printf("\n--- TEST 1: PERFECT SAMPLES ---\n");
    int correct = 0;
    int tested = 0;
    
    for (int t = 0; t < ds->outputSize; t++) {
        arenaReset(scratch);
        
        float *sample = datasetGetSampleForClass(ds, t);
        if (!sample) continue;
        
        Tensor *input = tensorAlloc(scratch, ds->inputSize, 1);
        memcpy(input->data, sample, ds->inputSize * sizeof(float));
        
        float conf;
        int guess = modelPredict(model, input, scratch, &conf);
        
        if (guess == t) correct++;
        tested++;
        
        printf("Real: %c | AI: %c (Confidence: %.2f%%)\n", 
               ds->charMap[t], ds->charMap[guess], conf * 100);
    }
    
    printf("Accuracy: %d/%d (%.2f%%)\n", correct, tested, 
           tested > 0 ? (float)correct / tested * 100 : 0);
}

void testRobustness(BaseModel *model, Dataset *ds, Arena *scratch) {
    printf("\n--- TEST 2: STRESS TEST (SALT & PEPPER) (%d SAMPLES) ---\n", STRESS_TRIALS);
    int correct = 0;
    
    for (int i = 0; i < STRESS_TRIALS; i++) {
        arenaReset(scratch);
        int label = rand() % ds->outputSize;
        
        float *sample = datasetGetSampleForClass(ds, label);
        if (!sample) continue;
        
        Tensor *input = tensorAlloc(scratch, ds->inputSize, 1);
        
        // Copy and add noise
        memcpy(input->data, sample, ds->inputSize * sizeof(float));
        for(int n = 0; n < STRESS_NOISE; n++) {
            int idx = rand() % ds->inputSize;
            input->data[idx] = 1.0f - input->data[idx];
        }
        
        float conf;
        if (modelPredict(model, input, scratch, &conf) == label) {
            correct++;
        }
    }
    
    printf("Robustness Score (%d-pixel noise): %.2f%%\n", 
           STRESS_NOISE, (float)correct / STRESS_TRIALS * 100);
}

void displayConfusionMatrix(BaseModel *model, Dataset *ds, Arena *scratch) {
    printf("\n--- CONFUSION MATRIX ---\n");
    
    int **matrix = (int**)malloc(ds->outputSize * sizeof(int*));
    for (int i = 0; i < ds->outputSize; i++) {
        matrix[i] = (int*)calloc(ds->outputSize, sizeof(int));
    }
    
    for (int i = 0; i < CONFUSION_TESTS; i++) {
        arenaReset(scratch);
        int label = rand() % ds->outputSize;
        
        float *sample = datasetGetSampleForClass(ds, label);
        if (!sample) continue;
        
        Tensor *input = tensorAlloc(scratch, ds->inputSize, 1);
        
        for(int j = 0; j < ds->inputSize; j++) {
            float val = sample[j];
            if ((rand() % 250) < 5) {
                val = 1.0f - val;
            }
            input->data[j] = val;
        }
        
        int guess = modelPredict(model, input, scratch, NULL);
        matrix[label][guess]++;
    }
    
    printf("Real \\ AI | ");
    for (int j = 0; j < ds->outputSize; j++) {
        printf("%2c ", ds->charMap[j]);
    }
    printf("\n");
    
    for (int i = 0; i < ds->outputSize; i++) {
        printf("    %c     | ", ds->charMap[i]);
        for (int j = 0; j < ds->outputSize; j++) {
            printf("%2d ", matrix[i][j]);
        }
        printf("\n");
    }
    
    for (int i = 0; i < ds->outputSize; i++) {
        free(matrix[i]);
    }
    free(matrix);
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
    memcpy(input->data, sample, ds->inputSize * sizeof(float));
    
    for (int i = 0; i < 3; i++) {
        int pos = rand() % ds->inputSize;
        input->data[pos] = 1.0f - input->data[pos];
    }
    
    printf("Noisy sample of '%c':\n", ds->charMap[idx]);
    printDigit(input->data, ds->gridSize);
    
    float conf;
    int guess = modelPredict(model, input, scratch, &conf);
    printf("AI Prediction: '%c' (Confidence: %.2f%%)\n", 
           ds->charMap[guess], conf * 100);
}

BenchmarkResult runSingleExperiment(int hiddenSize, float lr, Dataset *ds, 
                                    Arena *perm, Arena *scratch, int repetitions,
                                    ModelType modelType) {
    BenchmarkResult result = {
        .hiddenSize = hiddenSize,
        .learningRate = lr,
        .avgScore = 0,
        .stdDev = 0
    };
    
    float *scores = (float*)malloc(repetitions * sizeof(float));
    if (!scores) return result;
    
    float sum = 0;
    
    for (int rep = 0; rep < repetitions; rep++) {
        arenaReset(perm);
        
        // Create model using factory
        BaseModel *model = createModel(perm, modelType, ds->inputSize, hiddenSize, ds->outputSize);
        if (!model) {
            fprintf(stderr, "Failed to create model\n");
            continue;
        }
        
        // Train
        float learningRate = lr;
        int numSamples = datasetGetNumSamples(ds);
        int *indices = (int*)malloc(numSamples * sizeof(int));
        for(int i = 0; i < numSamples; i++) indices[i] = i;
        
        for (int pass = 0; pass < TOTAL_PASSES; pass++) {
            shuffle(indices, numSamples);
            int currentBatchSize = 0;

            for (int i = 0; i < numSamples; i++) {
                arenaReset(scratch);
                int idx = indices[i];
                int label = datasetGetLabel(ds, idx);
                float *sample = datasetGetSample(ds, idx);
                if (sample && label >= 0) {
                    // Use model interface - handles noise internally
                    modelAccumulateGradients(model, sample, label, (float)TRAIN_NOISE, scratch);
                    currentBatchSize++;
                }

                if (currentBatchSize == BATCH_SIZE || i == numSamples - 1) {
                    if (currentBatchSize > 0) {
                        modelUpdateWeights(model, learningRate, currentBatchSize);
                        currentBatchSize = 0;
                    }
                }
            }
            if (pass > 0 && pass % DECAY_STEP == 0) {
                learningRate *= DECAY_RATE;
            }
        }
        free(indices);
        
        // Test robustness
        int correct = 0;
        for (int i = 0; i < STRESS_TRIALS; i++) {
            arenaReset(scratch);
            int label = rand() % ds->outputSize;
            float *sample = datasetGetSampleForClass(ds, label);
            if (!sample) continue;
            
            Tensor *input = tensorAlloc(scratch, ds->inputSize, 1);
            memcpy(input->data, sample, ds->inputSize * sizeof(float));
            for(int n = 0; n < STRESS_NOISE; n++) {
                int idx = rand() % ds->inputSize;
                input->data[idx] = 1.0f - input->data[idx];
            }
            
            if (modelPredict(model, input, scratch, NULL) == label) {
                correct++;
            }
        }
        
        scores[rep] = (float)correct / STRESS_TRIALS * 100.0f;
        sum += scores[rep];
    }
    
    result.avgScore = sum / repetitions;
    
    float sumSqDiff = 0;
    for (int i = 0; i < repetitions; i++) {
        float diff = scores[i] - result.avgScore;
        sumSqDiff += diff * diff;
    }
    result.stdDev = sqrtf(sumSqDiff / repetitions);
    
    free(scores);
    return result;
}

void runBenchmark(Dataset *ds, Arena *perm, Arena *scratch, int repetitions, ModelType modelType) {
    printf("--- SCIENTIFIC AI BENCHMARK (N=%d) [%s] ---\n", repetitions, modelTypeName(modelType));
    printf("Dataset: %s\n", ds->name);
    printf("Hidden |  LR   |  Avg Score |  Std Dev  | Status\n");
    printf("-------|-------|------------|-----------|--------\n");
    
    float bestAvgScore = 0;
    int bestH = 0;
    float bestL = 0;
    
    int hiddenSizes[] = {16, 32, 64, 128, 256, 512, 1024};
    float learningRates[] = {0.001f, 0.005f, 0.008f, 0.01f, 0.015f, 0.02f};
    
    int numHidden = sizeof(hiddenSizes) / sizeof(hiddenSizes[0]);
    int numLR = sizeof(learningRates) / sizeof(learningRates[0]);
    
    for (int h = 0; h < numHidden; h++) {
        for (int l = 0; l < numLR; l++) {
            BenchmarkResult result = runSingleExperiment(
                hiddenSizes[h], learningRates[l], ds, perm, scratch, repetitions, modelType
            );
            
            const char* status = "";
            if (result.avgScore > bestAvgScore) {
                bestAvgScore = result.avgScore;
                bestH = hiddenSizes[h];
                bestL = learningRates[l];
                status = (result.stdDev < 2.0f) ? " <-- STABLE" : " <-- UNSTABLE";
            }
            
            printf("  %4d | %.3f |   %6.2f%%  |  %6.2f   | %s\n", 
                   hiddenSizes[h], learningRates[l], result.avgScore, result.stdDev, status);
        }
        printf("-------|-------|------------|-----------|--------\n");
    }
    
    printf("\nWINNER: Hidden=%d, LR=%.3f (Avg: %.2f%%)\n", bestH, bestL, bestAvgScore);
    
    char configFile[256];
    const char *datasetType = ds->isStatic ? "static" : "png";
    if (strcmp(ds->name, "DIGITS") == 0) {
        snprintf(configFile, sizeof(configFile), "IO/configs/best_config_digits_%s.txt", datasetType);
    } else {
        snprintf(configFile, sizeof(configFile), "IO/configs/best_config_alpha_%s.txt", datasetType);
    }
    saveBestConfig(configFile, bestH, bestL);
}

// ===== CONFIGURATION MANAGEMENT =====

void loadBestConfig(const char *configFile) {
    FILE *f = fopen(configFile, "r");
    if (f) {
        if (fscanf(f, "%d\n%f", &g_trainConfig.hiddenSize, &g_trainConfig.learningRate) == 2) {
            printf("Loaded config: Hidden=%d, LR=%.3f\n", 
                   g_trainConfig.hiddenSize, g_trainConfig.learningRate);
        }
        fclose(f);
    }
}

void saveBestConfig(const char *configFile, int hiddenSize, float lr) {
    int fd = open(configFile, O_WRONLY | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR);
    if (fd == -1) { fprintf(stderr, "Warning: Could not save config to %s\n", configFile); return; }
    FILE *f = fdopen(fd, "w");
    if (!f) { close(fd); fprintf(stderr, "Warning: Could not save config to %s\n", configFile); return; }

    fprintf(f, "%d\n%f", hiddenSize, lr);
    fclose(f);
    printf("Saved optimized config to %s\n", configFile);
}