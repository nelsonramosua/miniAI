// Networks for single letters: structure, layers, gradients, optimizers and model files

#include "../../headers/tests/Tests.h"
#include "../../headers/tests/TestFramework.h"
#include "../../headers/core/models/LineReader.h"
#include "../../headers/core/Arena.h"
#include "../../headers/image/HOG.h"
#include "../../headers/core/Tensor.h"
#include "../../headers/core/ModelInterface.h"
#include "../../headers/core/models/Sequential.h"
#include "../../AIHeader.h"
#include <stdio.h>
#include <unistd.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

int testModel(void) {
    suiteBegin("BaseModel (FeedForward)");

    Arena *perm = arenaInit(4 * 1024 * 1024);
    int inputSize = 4, hiddenSize = 8, outputSize = 3;

    // --- Structure ---
    BaseModel *m = createFeedForwardModel(perm, inputSize, hiddenSize, outputSize);
    EXPECT(m != NULL,                         "createFeedForwardModel returns non-NULL");
    EXPECT(m->type == MODEL_FEEDFORWARD,      "model type is FEEDFORWARD");
    EXPECT(m->inputSize == inputSize,         "inputSize matches");
    EXPECT(m->outputSize == outputSize,       "outputSize matches");
    EXPECT(m->vtable != NULL,                 "vtable is non-NULL");

    // Check vtable has all functions
    EXPECT(m->vtable->forward != NULL,        "vtable: forward exists");
    EXPECT(m->vtable->accumulateBatch != NULL, "vtable: accumulateBatch exists");
    EXPECT(m->vtable->updateWeights != NULL,  "vtable: updateWeights exists");
    EXPECT(m->vtable->predict != NULL,        "vtable: predict exists");
    EXPECT(m->vtable->computeLoss != NULL,    "vtable: computeLoss exists");
    EXPECT(m->vtable->save != NULL,           "vtable: save exists");
    EXPECT(m->vtable->load != NULL,           "vtable: load exists");
    EXPECT(m->vtable->getName != NULL,        "vtable: getName exists");
    EXPECT(m->vtable->getType != NULL,        "vtable: getType exists");

    // Test model info functions
    EXPECT(modelGetType(m) == MODEL_FEEDFORWARD, "modelGetType returns FEEDFORWARD");
    EXPECT(strcmp(modelGetName(m), "FeedForward") == 0, "modelGetName returns correct name");

    // --- Save / Load round-trip ---
    const char *tmpFile = "/tmp/miniAI_test_ff_model.bin";
    EXPECT(modelSaveBase(m, tmpFile) == 0,    "modelSave: returns 0 on success");

    Arena *perm2 = arenaInit(4 * 1024 * 1024);
    BaseModel *m2 = createFeedForwardModel(perm2, inputSize, hiddenSize, outputSize);
    EXPECT(m2 != NULL,                        "createFeedForwardModel for load target succeeds");
    EXPECT(modelLoadBase(m2, tmpFile) == 0,   "modelLoad: returns 0 on success");

    // Forward pass should give same results after loading
    Arena *scratch = arenaInit(512 * 1024);
    Tensor *input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = 0.5f;
    
    Tensor *out1 = modelForward(m, input, scratch);
    
    arenaReset(scratch);
    input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = 0.5f;
    Tensor *out2 = modelForward(m2, input, scratch);
    
    int outputsMatch = 1;
    for (int i = 0; i < outputSize; i++) {
        if (out1->data[i] != out2->data[i]) outputsMatch = 0;
    }
    EXPECT(outputsMatch,                      "forward outputs identical after save/load");

    // Load into wrong architecture must fail
    Arena *perm3 = arenaInit(4 * 1024 * 1024);
    BaseModel *m3 = createFeedForwardModel(perm3, inputSize, 16, outputSize);  // different hidden
    EXPECT(modelLoadBase(m3, tmpFile) != 0,   "modelLoad: error on architecture mismatch");

    // Load from nonexistent file must fail
    EXPECT(modelLoadBase(m2, "/tmp/miniAI_no_such_file.bin") != 0,
                                              "modelLoad: error on missing file");

    remove(tmpFile);
    arenaFree(scratch);
    arenaFree(perm3);
    arenaFree(perm2);
    arenaFree(perm);
    return g_failed;
}

int testModelInterface(void) {
    suiteBegin("ModelInterface");

    int inputSize = 4, hiddenSize = 8, outputSize = 3;

    Arena *perm    = arenaInit(2 * 1024 * 1024);
    Arena *scratch = arenaInit(1 * 1024 * 1024);

    TrainingConfig savedCfg = g_trainConfig;

    BaseModel *m = createFeedForwardModel(perm, inputSize, hiddenSize, outputSize);
    EXPECT(m != NULL,                         "createFeedForwardModel succeeds");

    // --- modelForward output shape and validity ---
    Tensor *input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = 0.5f;

    Tensor *output = modelForward(m, input, scratch);
    EXPECT(output != NULL,                    "modelForward: returns non-NULL");
    EXPECT(output->rows == outputSize,        "modelForward: output rows == outputSize");
    EXPECT(output->cols == 1,                 "modelForward: output is column vector");

    int outputFinite = 1;
    for (int i = 0; i < outputSize; i++)
        if (!fisvalid(output->data[i])) outputFinite = 0;
    EXPECT(outputFinite,                      "modelForward: all output values finite");

    // --- modelPredict valid class ---
    arenaReset(scratch);
    float conf = -1.0f;
    input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = 0.5f;
    int pred = modelPredict(m, input, scratch, &conf);
    EXPECT(pred >= 0 && pred < outputSize,    "modelPredict: returns valid class index");
    EXPECT(conf > 0.0f && conf <= 1.0f,       "modelPredict: confidence in (0, 1]");

    arenaReset(scratch);
    input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = 0.5f;
    int pred2 = modelPredict(m, input, scratch, NULL);
    EXPECT(pred2 >= 0 && pred2 < outputSize,  "modelPredict: works with NULL confidence pointer");

    // --- modelComputeLoss positive and finite ---
    arenaReset(scratch);
    input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = 0.5f;
    output = modelForward(m, input, scratch);
    float loss = modelComputeLoss(m, output, 0, scratch);
    EXPECT(loss > 0.0f,                       "modelComputeLoss: loss > 0");
    EXPECT(fisvalid(loss),                    "modelComputeLoss: loss is finite");

    // Run gradient steps toward label 0, loss should decrease
    float rawInput[4] = {1.0f, 0.0f, 1.0f, 0.0f};
    int label = 0;

    arenaReset(scratch);
    Tensor *inp0 = tensorAlloc(scratch, inputSize, 1);
    memcpy(inp0->data, rawInput, (size_t)inputSize * sizeof(float));
    float lossBefore = modelComputeLoss(m, modelForward(m, inp0, scratch), label, scratch);

    // Several gradient steps toward label
    for (int s = 0; s < 50; s++) {
        arenaReset(scratch);
        modelAccumulateGradients(m, rawInput, label, 0.0f, scratch);
        modelUpdateWeights(m, 0.05f, 1);
    }

    arenaReset(scratch);
    Tensor *inp1 = tensorAlloc(scratch, inputSize, 1);
    memcpy(inp1->data, rawInput, (size_t)inputSize * sizeof(float));
    float lossAfter = modelComputeLoss(m, modelForward(m, inp1, scratch), label, scratch);

    EXPECT(lossAfter < lossBefore,            "backprop: loss decreases after gradient steps");

    // Prediction should converge to the trained label
    arenaReset(scratch);
    Tensor *finalInp = tensorAlloc(scratch, inputSize, 1);
    memcpy(finalInp->data, rawInput, (size_t)inputSize * sizeof(float));
    EXPECT(modelPredict(m, finalInp, scratch, NULL) == label,
                                              "backprop: predict converges to correct label");

    // --- Loss ordering: correct label < wrong label ---
    arenaReset(scratch);
    Tensor *lossInp = tensorAlloc(scratch, inputSize, 1);
    memcpy(lossInp->data, rawInput, (size_t)inputSize * sizeof(float));
    Tensor *lossOut = modelForward(m, lossInp, scratch);
    float lossCorrect = modelComputeLoss(m, lossOut, 0, scratch);
    float lossWrong   = modelComputeLoss(m, lossOut, 1, scratch);
    EXPECT(lossCorrect < lossWrong,           "modelComputeLoss: correct label < wrong label after training");

    // --- Numeric stability: loss must never be NaN or Inf ---
    Arena *perm2   = arenaInit(1 * 1024 * 1024);
    Arena *scratch2 = arenaInit(512 * 1024);
    BaseModel *m2 = createFeedForwardModel(perm2, inputSize, hiddenSize, outputSize);
    int allLossValid = 1;
    for (int trial = 0; trial < 10; trial++) {
        arenaReset(scratch2);
        Tensor *trialInp = tensorAlloc(scratch2, inputSize, 1);
        for (int i = 0; i < inputSize; i++) trialInp->data[i] = (float)rand() / (float)RAND_MAX;
        Tensor *trialOut = modelForward(m2, trialInp, scratch2);
        float trialLoss  = modelComputeLoss(m2, trialOut, rand() % outputSize, scratch2);
        if (!fisvalid(trialLoss) || trialLoss <= 0.0f) allLossValid = 0;
    }
    EXPECT(allLossValid,                      "modelComputeLoss: always finite and positive (10 random trials)");
    arenaFree(scratch2);
    arenaFree(perm2);

    g_trainConfig = savedCfg;
    arenaFree(scratch);
    arenaFree(perm);
    return g_failed;
}

int testCNNModel(void) {
    suiteBegin("BaseModel (CNN)");

    Arena *perm = arenaInit(32 * 1024 * 1024);  // CNNs need more memory
    int inputSize = 64;    // 8x8 grayscale image
    int outputSize = 10;   // 10 classes

    // --- Structure ---
    BaseModel *m = createCNNModel(perm, inputSize, outputSize);
    EXPECT(m != NULL,                         "createCNNModel returns non-NULL");
    EXPECT(m->type == MODEL_CNN,              "model type is CNN");
    EXPECT(m->inputSize == inputSize,         "inputSize matches");
    EXPECT(m->outputSize == outputSize,       "outputSize matches");
    EXPECT(m->vtable != NULL,                 "vtable is non-NULL");

    // Check vtable has all functions
    EXPECT(m->vtable->forward != NULL,        "vtable: forward exists");
    EXPECT(m->vtable->accumulateBatch != NULL, "vtable: accumulateBatch exists");
    EXPECT(m->vtable->updateWeights != NULL,  "vtable: updateWeights exists");
    EXPECT(m->vtable->predict != NULL,        "vtable: predict exists");
    EXPECT(m->vtable->computeLoss != NULL,    "vtable: computeLoss exists");
    EXPECT(m->vtable->save != NULL,           "vtable: save exists");
    EXPECT(m->vtable->load != NULL,           "vtable: load exists");
    EXPECT(m->vtable->getName != NULL,        "vtable: getName exists");
    EXPECT(m->vtable->getType != NULL,        "vtable: getType exists");

    // Test model info functions
    EXPECT(modelGetType(m) == MODEL_CNN,      "modelGetType returns CNN");
    EXPECT(strcmp(modelGetName(m), "CNN") == 0, "modelGetName returns correct name");

    // --- Save / Load round-trip ---
    const char *tmpFile = "/tmp/miniAI_test_cnn_model.bin";
    EXPECT(modelSaveBase(m, tmpFile) == 0,    "modelSave: returns 0 on success");

    Arena *perm2 = arenaInit(32 * 1024 * 1024);
    BaseModel *m2 = createCNNModel(perm2, inputSize, outputSize);
    EXPECT(m2 != NULL,                        "createCNNModel for load target succeeds");
    EXPECT(modelLoadBase(m2, tmpFile) == 0,   "modelLoad: returns 0 on success");

    // Forward pass should give same results after loading
    Arena *scratch = arenaInit(4 * 1024 * 1024);
    Tensor *input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = 0.5f;
    
    Tensor *out1 = modelForward(m, input, scratch);
    
    arenaReset(scratch);
    input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = 0.5f;
    Tensor *out2 = modelForward(m2, input, scratch);
    
    int outputsMatch = 1;
    for (int i = 0; i < outputSize; i++) {
        if (fabsf(out1->data[i] - out2->data[i]) > 1e-5f) outputsMatch = 0;
    }
    EXPECT(outputsMatch,                      "forward outputs identical after save/load");

    // Load from nonexistent file must fail
    EXPECT(modelLoadBase(m2, "/tmp/miniAI_no_such_file.bin") != 0,
                                              "modelLoad: error on missing file");

    remove(tmpFile);
    arenaFree(scratch);
    arenaFree(perm2);
    arenaFree(perm);
    return g_failed;
}

int testCNNInterface(void) {
    suiteBegin("CNN ModelInterface");

    int inputSize = 64;    // 8x8 grayscale
    int outputSize = 3;

    Arena *perm    = arenaInit(32 * 1024 * 1024);
    Arena *scratch = arenaInit(8 * 1024 * 1024);

    TrainingConfig savedCfg = g_trainConfig;

    BaseModel *m = createCNNModel(perm, inputSize, outputSize);
    EXPECT(m != NULL,                         "createCNNModel succeeds");

    // --- Forward pass output shape and validity ---
    Tensor *input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = (float)i / (float)inputSize;

    Tensor *output = modelForward(m, input, scratch);
    EXPECT(output != NULL,                    "cnnForward: returns non-NULL");
    EXPECT(output->rows == outputSize,        "cnnForward: output rows == outputSize");
    EXPECT(output->cols == 1,                 "cnnForward: output is column vector");

    int outputFinite = 1;
    for (int i = 0; i < outputSize; i++)
        if (!fisvalid(output->data[i])) outputFinite = 0;
    EXPECT(outputFinite,                      "cnnForward: all output values finite");

    // --- Predict valid class ---
    arenaReset(scratch);
    float conf = -1.0f;
    input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = (float)i / (float)inputSize;
    int pred = modelPredict(m, input, scratch, &conf);
    EXPECT(pred >= 0 && pred < outputSize,    "cnnPredict: returns valid class index");
    EXPECT(conf > 0.0f && conf <= 1.0f,       "cnnPredict: confidence in (0, 1]");

    arenaReset(scratch);
    input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = 0.5f;
    int pred2 = modelPredict(m, input, scratch, NULL);
    EXPECT(pred2 >= 0 && pred2 < outputSize,  "cnnPredict: works with NULL confidence pointer");

    // --- ComputeLoss positive and finite ---
    arenaReset(scratch);
    input = tensorAlloc(scratch, inputSize, 1);
    for (int i = 0; i < inputSize; i++) input->data[i] = 0.5f;
    output = modelForward(m, input, scratch);
    float loss = modelComputeLoss(m, output, 0, scratch);
    EXPECT(loss > 0.0f,                       "cnnComputeLoss: loss > 0");
    EXPECT(fisvalid(loss),                    "cnnComputeLoss: loss is finite");

    // --- Gradient descent reduces loss ---
    float rawInput[64];
    for (int i = 0; i < 64; i++) rawInput[i] = (float)(i % 8) / 8.0f;
    int label = 0;

    arenaReset(scratch);
    Tensor *inp0 = tensorAlloc(scratch, inputSize, 1);
    memcpy(inp0->data, rawInput, (size_t)inputSize * sizeof(float));
    float lossBefore = modelComputeLoss(m, modelForward(m, inp0, scratch), label, scratch);

    // Several gradient steps
    for (int s = 0; s < 30; s++) {
        arenaReset(scratch);
        modelAccumulateGradients(m, rawInput, label, 0.0f, scratch);
        modelUpdateWeights(m, 0.01f, 1);
    }

    arenaReset(scratch);
    Tensor *inp1 = tensorAlloc(scratch, inputSize, 1);
    memcpy(inp1->data, rawInput, (size_t)inputSize * sizeof(float));
    float lossAfter = modelComputeLoss(m, modelForward(m, inp1, scratch), label, scratch);

    EXPECT(lossAfter < lossBefore,            "CNN backprop: loss decreases after gradient steps");

    // --- Numeric stability: loss must never be NaN or Inf ---
    Arena *perm2 = arenaInit(32 * 1024 * 1024);
    Arena *scratch2 = arenaInit(4 * 1024 * 1024);
    BaseModel *m2 = createCNNModel(perm2, inputSize, outputSize);
    int allLossValid = 1;
    for (int trial = 0; trial < 10; trial++) {
        arenaReset(scratch2);
        Tensor *trialInp = tensorAlloc(scratch2, inputSize, 1);
        for (int i = 0; i < inputSize; i++) trialInp->data[i] = (float)rand() / (float)RAND_MAX;
        Tensor *trialOut = modelForward(m2, trialInp, scratch2);
        float trialLoss = modelComputeLoss(m2, trialOut, rand() % outputSize, scratch2);
        if (!fisvalid(trialLoss) || trialLoss <= 0.0f) allLossValid = 0;
    }
    EXPECT(allLossValid,                      "cnnComputeLoss: always finite and positive (10 random trials)");
    arenaFree(scratch2);
    arenaFree(perm2);

    g_trainConfig = savedCfg;
    arenaFree(scratch);
    arenaFree(perm);
    return g_failed;
}

static float lossFor(BaseModel *m, const float *x, int label, Arena *scratch) {
    arenaReset(scratch);
    Tensor *input = tensorAlloc(scratch, m->inputSize, 1);
    memcpy(input->data, x, (size_t)m->inputSize * sizeof(float));
    return modelComputeLoss(m, modelForward(m, input, scratch), label, scratch);
}

// Relative difference between the analytic gradient and central differences, over up to 40
// entries spread across the tensor: ~0 when backprop is right, ~1 when unrelated.
static float gradientError(BaseModel *m, Param param, const float *x, int label, Arena *scratch) {
    const float h = 2e-3f;
    int n = param.value->rows * param.value->cols;
    int step = n > 40 ? n / 40 : 1;
    double diff = 0, scale = 0;
    for (int i = 0; i < n; i += step) {
        float original = param.value->data[i];
        param.value->data[i] = original + h;
        float up = lossFor(m, x, label, scratch);
        param.value->data[i] = original - h;
        float down = lossFor(m, x, label, scratch);
        param.value->data[i] = original;
        double numeric = ((double)up - down) / (2 * h), analytic = param.grad->data[i];
        diff += (numeric - analytic) * (numeric - analytic);
        scale += numeric * numeric + analytic * analytic;
    }
    return scale > 1e-12 ? (float)sqrt(diff / scale) : 0.0f;
}

static void checkModelGradients(BaseModel *m, const char *name, Arena *scratch) {
    SequentialModel *seq = (SequentialModel*)m;
    float x[256];
    for (int i = 0; i < 256; i++) x[i] = (float)rand() / (float)RAND_MAX;
    arenaReset(scratch);
    EXPECT(modelAccumulateGradients(m, x, 2, 0.0f, scratch) == 0, "gradients computed");
    for (int i = 0; i < seq->numLayers; i++)
        for (int p = 0; p < seq->layers[i].numParams; p++) {
            char msg[128];
            float err = gradientError(m, seq->layers[i].params[p], x, 2, scratch);
            snprintf(msg, sizeof(msg), "%s: layer %d (%s) %s, relative error %.4f", name, i + 1,
                     seq->layers[i].vtable->name, p ? "biases" : "weights", err);
            EXPECT(err < 0.05f, msg);
        }
}

int testHogModel(void) {
    suiteBegin("Gradient histograms");
    const char *file = "/tmp/miniAI_test_hog.bin";
    Arena *perm = arenaInit(16 * MB), *scratch = arenaInit(8 * MB);

    // Edges of an upright bar run across, so only the bin of 0 degrees gets anything; on its side, only that of 90
    float upright[256] = {0}, level[256] = {0};
    for (int y = 0; y < 16; y++) for (int x = 6; x < 10; x++) upright[y * 16 + x] = level[x * 16 + y] = 1.0f;
    HOGConfig cfg = defaultHOGConfig();
    HOGDescriptor a = hogCompute(upright, 16, 16, cfg), b = hogCompute(level, 16, 16, cfg);
    EXPECT(a.features && b.features && a.numFeatures == 1764 && hogFeatureSize(16, 16, cfg) == 1764, "HOG: 49 blocks of 4 cells with 9 bins");
    float wrongA = 0.0f, wrongB = 0.0f, sumA = 0.0f, sumB = 0.0f;
    for (int i = 0; i < a.numFeatures; i++) {
        sumA += a.features[i];
        sumB += b.features[i];
        if (i % 9 != 0) wrongA += a.features[i];
        if (i % 9 != 4 && i % 9 != 5) wrongB += b.features[i];
    }
    EXPECT(sumA > 1.0f && wrongA < 1e-4f, "HOG: an upright bar has edges in one direction");
    EXPECT(sumB > 1.0f && wrongB < 1e-4f, "HOG: a level bar has them in the other");
    hogFree(&a);
    hogFree(&b);

    BaseModel *m = createModel(perm, MODEL_HOG, 256, 16, 5);
    EXPECT(m && m->type == MODEL_HOG && m->inputSize == 256 && m->outputSize == 5, "HOG model: takes pixels, gives classes");
    if (m) {
        strcpy(m->charMap, "abcde");
        BaseModel *opened = modelSaveBase(m, file) == 0 ? modelOpen(perm, file) : NULL;
        EXPECT(opened && opened->type == MODEL_HOG && lossFor(m, upright, 2, scratch) == lossFor(opened, upright, 2, scratch), "HOG model: the same after saving and opening");
        remove(file);
    }
    EXPECT(createHogModel(perm, 200, 16, 5) == NULL, "HOG model: refuses an image that is not square");
    LayerSpec late[] = { { LAYER_DENSE, { 9, 256 } }, { LAYER_HOG, { 16, 2, 2, 9 } } };
    EXPECT(sequentialCreate(perm, MODEL_HOG, late, 2) == NULL, "HOG layer: refused after another layer");
    LayerSpec wide[] = { { LAYER_HOG, { 16, 8, 3, 9 } } };
    EXPECT(sequentialCreate(perm, MODEL_HOG, wide, 1) == NULL, "HOG layer: refuses blocks larger than the image");
    arenaFree(scratch);
    arenaFree(perm);
    return g_failed;
}

int testGradientCheck(void) {
    suiteBegin("Gradient check");
    srand(7);
    Arena *perm = arenaInit(16 * MB), *scratch = arenaInit(8 * MB);
    checkModelGradients(createFeedForwardModel(perm, 64, 16, 5), "FeedForward", scratch);
    checkModelGradients(createCNNModel(perm, 256, 5), "CNN 16x16", scratch);
    checkModelGradients(createCNNModel(perm, 64, 5), "CNN 8x8", scratch);
    checkModelGradients(createHogModel(perm, 256, 16, 5), "FeedForward + HOG", scratch);
    arenaFree(scratch);
    arenaFree(perm);
    return g_failed;
}

int testLayers(void) {
    suiteBegin("Layers");
    Arena *perm = arenaInit(8 * MB), *scratch = arenaInit(8 * MB);

    // 1x3x3 image, 2x2 kernel of ones, bias 1: each output is the sum of a 2x2 window + 1
    Layer conv;
    EXPECT(layerInit(&conv, (LayerSpec){ LAYER_CONV2D, { 1, 3, 3, 1, 2 } }, perm) == 0, "Conv2D: creates");
    for (int i = 0; i < 4; i++) conv.params[0].value->data[i] = 1.0f;
    conv.params[1].value->data[0] = 1.0f;
    Tensor *in = tensorAlloc(scratch, 1, 9);
    for (int i = 0; i < 9; i++) in->data[i] = (float)(i + 1);
    Tensor *out = conv.vtable->forward(&conv, in, scratch, 1);
    EXPECT(feq(out->data[0], 13) && feq(out->data[1], 17) && feq(out->data[2], 25) && feq(out->data[3], 29), "Conv2D: window sums");

    // 3x3 pooled 2x2 keeps the partial windows at the edge
    Layer pool;
    layerInit(&pool, (LayerSpec){ LAYER_MAXPOOL, { 1, 3, 3 } }, perm);
    out = pool.vtable->forward(&pool, in, scratch, 1);
    EXPECT(pool.outputSize == 4 && feq(out->data[0], 5) && feq(out->data[1], 6) && feq(out->data[2], 8) && feq(out->data[3], 9),
           "MaxPool: maxima including edges");
    Tensor *back = pool.vtable->backward(&pool, out, scratch, 1);
    EXPECT(feq(back->data[4], 5) && feq(back->data[8], 9) && feq(back->data[0], 0), "MaxPool: gradient goes to the maximum");

    Layer drop;
    layerInit(&drop, (LayerSpec){ LAYER_DROPOUT, { 2000, 250 } }, perm);
    Tensor *ones = tensorAlloc(scratch, 1, 2000);
    for (int i = 0; i < 2000; i++) ones->data[i] = 1.0f;
    EXPECT(drop.vtable->forward(&drop, ones, scratch, 0) == ones, "Dropout: does nothing when predicting");
    out = drop.vtable->forward(&drop, ones, scratch, 1);
    int zeros = 0;
    float sum = 0.0f;
    for (int i = 0; i < 2000; i++) { zeros += out->data[i] == 0.0f; sum += out->data[i]; }
    EXPECT(zeros > 400 && zeros < 600, "Dropout: drops about a quarter");
    EXPECT(sum > 1850.0f && sum < 2150.0f, "Dropout: keeps the expected sum");
    back = drop.vtable->backward(&drop, ones, scratch, 1);
    EXPECT(memcmp(back->data, out->data, 2000 * sizeof(float)) == 0, "Dropout: gradient uses the same mask");

    Layer bad;
    EXPECT(layerInit(&bad, (LayerSpec){ LAYER_CONV2D, { 1, 2, 2, 4, 3 } }, perm) != 0, "layerInit: rejects a kernel larger than the image");
    EXPECT(layerInit(&bad, (LayerSpec){ LAYER_DENSE, { -1, 4 } }, perm) != 0,          "layerInit: rejects negative sizes");
    EXPECT(layerInit(&bad, (LayerSpec){ 99, { 1 } }, perm) != 0,                       "layerInit: rejects unknown kinds");
    LayerSpec mismatched[] = { { LAYER_DENSE, { 4, 8 } }, { LAYER_DENSE, { 9, 2 } } };
    EXPECT(sequentialCreate(perm, MODEL_FEEDFORWARD, mismatched, 2) == NULL,           "sequentialCreate: rejects layers that do not fit");

    // A batch must give the sum of its samples' gradients
    BaseModel *m = createCNNModel(perm, 64, 4);
    SequentialModel *seq = (SequentialModel*)m;
    float data[3][64], *samples[3] = { data[0], data[1], data[2] };
    int labels[3] = { 0, 3, 1 };
    for (int i = 0; i < 3 * 64; i++) data[i / 64][i % 64] = (float)rand() / (float)RAND_MAX;
    Param first = seq->params[0];
    int n = first.grad->rows * first.grad->cols;
    float batchGrad[256];
    arenaReset(scratch);
    modelAccumulateBatch(m, samples, labels, 3, 0.0f, scratch);
    memcpy(batchGrad, first.grad->data, (size_t)n * sizeof(float));
    memset(first.grad->data, 0, (size_t)n * sizeof(float));
    for (int s = 0; s < 3; s++) { arenaReset(scratch); modelAccumulateGradients(m, samples[s], labels[s], 0.0f, scratch); }
    float worst = 0.0f;
    for (int i = 0; i < n; i++) worst = fmaxf(worst, fabsf(batchGrad[i] - first.grad->data[i]));
    EXPECT(worst < 1e-5f, "batch gradient equals the sum over samples");

    arenaFree(scratch);
    arenaFree(perm);
    return g_failed;
}

int testOptimizers(void) {
    suiteBegin("Optimizers");
    // Minimise (w - 3)^2 from 0
    for (int type = OPTIM_ADAMW; type <= OPTIM_SGD; type++) {
        Arena *arena = arenaInit(MB);
        Param p = { tensorAlloc(arena, 1, 1), tensorAlloc(arena, 1, 1), 0 };
        Optimizer opt;
        EXPECT(optimizerInit(&opt, (OptimizerType)type, &p, 1, arena) == 0, "optimizerInit succeeds");
        for (int i = 0; i < 500; i++) {
            p.grad->data[0] = 2.0f * (p.value->data[0] - 3.0f);
            optimizerStep(&opt, 0.05f, 1);
        }
        EXPECT(fabsf(p.value->data[0] - 3.0f) < 0.05f, type == OPTIM_SGD ? "SGD: finds the minimum" : "AdamW: finds the minimum");
        EXPECT(p.grad->data[0] == 0.0f, "optimizerStep: clears gradients");
        arenaFree(arena);
    }

    // SGD without momentum history: the first step is lr * gradient, clipped to clipNorm
    Arena *arena = arenaInit(MB);
    Param p = { tensorAlloc(arena, 1, 2), tensorAlloc(arena, 1, 2), 0 };
    Optimizer opt;
    optimizerInit(&opt, OPTIM_SGD, &p, 1, arena);
    opt.clipNorm = 1.0f;
    p.grad->data[0] = 30.0f;
    p.grad->data[1] = 40.0f;
    optimizerStep(&opt, 1.0f, 1);
    EXPECT(feq(p.value->data[0], -0.6f) && feq(p.value->data[1], -0.8f), "clipping limits the norm and keeps the direction");

    float before = p.value->data[0];
    p.grad->data[0] = NAN;
    optimizerStep(&opt, 1.0f, 1);
    EXPECT(p.value->data[0] == before && p.grad->data[0] == 0.0f, "a step without a finite gradient changes nothing");
    arenaFree(arena);
    return g_failed;
}

int testModelFile(void) {
    suiteBegin("Model file");
    const char *file = "/tmp/miniAI_test_model_v2.bin";
    Arena *perm = arenaInit(64 * MB), *scratch = arenaInit(4 * MB);
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)rand() / (float)RAND_MAX;

    BaseModel *m = createCNNModel(perm, 64, 10);
    m->preprocess = 7;
    strcpy(m->charMap, "0123456789");
    modelSaveBase(m, file);
    BaseModel *opened = modelOpen(perm, file);
    EXPECT(opened && opened->type == MODEL_CNN && opened->inputSize == 64 && opened->outputSize == 10, "modelOpen: rebuilds the architecture");
    EXPECT(opened && opened->preprocess == 7 && strcmp(opened->charMap, "0123456789") == 0, "modelOpen: restores character map and preprocessing");
    EXPECT(opened && lossFor(m, x, 3, scratch) == lossFor(opened, x, 3, scratch), "modelOpen: identical predictions");

    // Cut the file short, then break the header: both must be refused
    FILE *f = fopen(file, "rb+");
    fseek(f, 0, SEEK_END);
    EXPECT(truncate(file, ftell(f) - 4) == 0 && modelOpen(perm, file) == NULL, "modelOpen: rejects a truncated file");
    int32_t version = 1;
    fseek(f, sizeof(uint32_t), SEEK_SET);
    fwrite(&version, sizeof(version), 1, f);
    fclose(f);
    EXPECT(modelOpen(perm, file) == NULL, "modelOpen: rejects other versions");

    // A line reader whose classes and characters do not agree would be read past its end
    BaseModel *reader = createLineReader(perm);
    EXPECT(reader && modelSaveBase(reader, file) == 0 && modelOpen(perm, file) != NULL, "modelOpen: takes a line reader");
    if (reader) {
        reader->charMap[strlen(reader->charMap) - 1] = '\0';
        modelSaveBase(reader, file);
    }
    EXPECT(modelOpen(perm, file) == NULL, "modelOpen: rejects classes without a character");

    // A folder in the way of the new file stops the saving; the old model must still be there
    char part[64];
    snprintf(part, sizeof(part), "%s.tmp", file);
    modelSaveBase(m, file);
    EXPECT(mkdir(part, 0700) == 0 && modelSaveBase(m, file) != 0 && modelOpen(perm, file) != NULL, "a failed save keeps the old model");
    rmdir(part);

    remove(file);
    arenaFree(scratch);
    arenaFree(perm);
    return g_failed;
}
