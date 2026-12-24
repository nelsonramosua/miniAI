#include "../../headers/tests/Tests.h"
#include "../../headers/core/Language.h"
#include "../../headers/core/Words.h"
#include "../../headers/core/Arena.h"
#include "../../headers/core/Tensor.h"
#include "../../headers/core/Grad.h"
#include "../../headers/core/ModelInterface.h"
#include "../../headers/core/models/Sequential.h"
#include "../../headers/image/LineLayout.h"
#include "../../headers/image/WordContext.h"
#include "../../headers/image/LineImage.h"
#include "../../headers/image/ScreenText.h"
#include "../../headers/image/Page.h"
#include "../../headers/core/Ctc.h"
#include "../../headers/core/models/LineReader.h"
#include "../../headers/utils/TextEncoding.h"
#include "../../headers/image/ImagePreprocess.h"
#include "../../headers/image/Segmenter.h"
#include "../../headers/image/Glyph.h"
#include "../../headers/utils/Utils.h"
#include "../../headers/dataset/Dataset.h"
#include "../../headers/dataset/Metrics.h"
#include "../../headers/dataset/LineDataset.h"
#include "../../headers/dataset/TestUtils.h"
#include "../../AIHeader.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <unistd.h>

//  Minimal test framework

static int g_passed = 0;
static int g_failed = 0;

#define EXPECT(cond, msg) do { \
    if (cond) { \
        printf("  PASS  %s\n", msg); \
        g_passed++; \
    } else { \
        printf("  FAIL  %s  [%s:%d]\n", msg, __FILE__, __LINE__); \
        g_failed++; \
    } \
} while(0)

static void suiteBegin(const char *name) {
    printf("\n--- %s ---\n", name);
}

static int feq(float a, float b)             { return fabsf(a - b) < 1e-5f; }
static int feqr(float a, float b, float tol) { return fabsf(a - b) < tol; }
static int fisvalid(float x)                 { return !isnan(x) && !isinf(x); }

//  1. Arena

int testArena(void) {
    suiteBegin("Arena");

    Arena *a = arenaInit(1024);
    EXPECT(a != NULL,                         "arenaInit returns non-NULL");
    EXPECT(a->used == 0,                      "initial used == 0");
    EXPECT(a->capacity == 1024,               "capacity matches requested size");
    EXPECT(arenaRemainingCapacity(a) == 1024, "remaining == capacity initially");

    void *p1 = arenaAlloc(a, 16);
    EXPECT(p1 != NULL,                        "arenaAlloc 16 bytes succeeds");
    EXPECT(a->used == 16,                     "used == 16 after 16-byte alloc");

    // 8-byte alignment: 7 bytes must consume 8
    void *p2 = arenaAlloc(a, 7);
    EXPECT(p2 != NULL,                        "arenaAlloc 7 bytes succeeds");
    EXPECT(a->used == 24,                     "used == 24 after 7-byte alloc (aligned to 8)");
    EXPECT((char*)p2 >= (char*)p1 + 16,       "allocations do not overlap");

    // Zero-initialisation
    unsigned char *bytes = (unsigned char*)arenaAlloc(a, 8);
    int allZero = 1;
    for (int i = 0; i < 8; i++) if (bytes[i] != 0) allZero = 0;
    EXPECT(allZero,                           "arenaAlloc returns zeroed memory");

    // Exact capacity fill
    arenaReset(a);
    void *full = arenaAlloc(a, 1024);
    EXPECT(full != NULL,                      "arenaAlloc exactly to capacity succeeds");
    EXPECT(arenaRemainingCapacity(a) == 0,    "remaining == 0 after full alloc");

    // Over capacity must fail
    arenaReset(a);
    arenaAlloc(a, 1017);   // aligns to 1024
    void *over = arenaAlloc(a, 8);
    EXPECT(over == NULL,                      "arenaAlloc beyond capacity returns NULL");

    // Reset restores availability
    arenaReset(a);
    EXPECT(a->used == 0,                      "arenaReset sets used == 0");
    EXPECT(arenaRemainingCapacity(a) == 1024, "remaining == capacity after reset");
    void *p3 = arenaAlloc(a, 32);
    EXPECT(p3 != NULL,                        "arenaAlloc after reset succeeds");

    // Two independent arenas do not interfere
    Arena *b = arenaInit(512);
    void *pb = arenaAlloc(b, 64);
    void *pa = arenaAlloc(a, 64);
    EXPECT(pb != NULL && pa != NULL,          "two independent arenas both allocate");
    EXPECT((char*)pb < (char*)a->buffer ||
           (char*)pb >= (char*)a->buffer + a->capacity,
                                              "arena B pointer outside arena A buffer");
    arenaFree(b);
    arenaFree(a);
    EXPECT(1,                                 "arenaFree does not crash");

    return g_failed;
}

// ============================================================
//  2. Tensor
// ============================================================

int testTensor(void) {
    suiteBegin("Tensor");

    Arena *a = arenaInit(256 * 1024);

    // --- Allocation ---
    Tensor *t = tensorAlloc(a, 3, 2);
    EXPECT(t != NULL,                         "tensorAlloc returns non-NULL");
    EXPECT(t->rows == 3 && t->cols == 2,      "rows/cols set correctly");
    int allZero = 1;
    for (int i = 0; i < 6; i++) if (t->data[i] != 0.0f) allZero = 0;
    EXPECT(allZero,                           "tensorAlloc data is zero-initialised");

    EXPECT(tensorAlloc(a, 0, 5)  == NULL,     "tensorAlloc: zero rows returns NULL");
    EXPECT(tensorAlloc(a, 5, 0)  == NULL,     "tensorAlloc: zero cols returns NULL");
    EXPECT(tensorAlloc(a, -1, 4) == NULL,     "tensorAlloc: negative rows returns NULL");

    // --- tensorDot ---
    // [1 2] * [5] = [17]
    // [3 4]   [6]   [39]
    Tensor *ma = tensorAlloc(a, 2, 2);
    Tensor *mb = tensorAlloc(a, 2, 1);
    Tensor *mc = tensorAlloc(a, 2, 1);
    ma->data[0]=1; ma->data[1]=2; ma->data[2]=3; ma->data[3]=4;
    mb->data[0]=5; mb->data[1]=6;
    tensorDot(mc, ma, mb);
    EXPECT(feq(mc->data[0], 17.0f),           "tensorDot: result[0] == 17");
    EXPECT(feq(mc->data[1], 39.0f),           "tensorDot: result[1] == 39");

    // Identity matrix: I * v = v
    Tensor *eye = tensorAlloc(a, 3, 3);
    Tensor *vec = tensorAlloc(a, 3, 1);
    Tensor *res = tensorAlloc(a, 3, 1);
    eye->data[0]=1; eye->data[4]=1; eye->data[8]=1;
    vec->data[0]=7; vec->data[1]=-3; vec->data[2]=2;
    tensorDot(res, eye, vec);
    EXPECT(feq(res->data[0], 7.0f) &&
           feq(res->data[1], -3.0f) &&
           feq(res->data[2], 2.0f),           "tensorDot: I * v == v");

    // --- tensorAdd ---
    Tensor *aa = tensorAlloc(a, 2, 1);
    Tensor *ab = tensorAlloc(a, 2, 1);
    Tensor *ac = tensorAlloc(a, 2, 1);
    aa->data[0]=1.5f; aa->data[1]=-2.0f;
    ab->data[0]=0.5f; ab->data[1]=3.0f;
    tensorAdd(ac, aa, ab);
    EXPECT(feq(ac->data[0], 2.0f),            "tensorAdd: result[0] == 2.0");
    EXPECT(feq(ac->data[1], 1.0f),            "tensorAdd: result[1] == 1.0");

    // Commutativity
    Tensor *ba_res = tensorAlloc(a, 2, 1);
    tensorAdd(ba_res, ab, aa);
    EXPECT(feq(ba_res->data[0], ac->data[0]) &&
           feq(ba_res->data[1], ac->data[1]), "tensorAdd: commutative");

    // --- tensorSigmoid ---
    Tensor *si = tensorAlloc(a, 5, 1);
    Tensor *so = tensorAlloc(a, 5, 1);
    si->data[0]=0.0f;    // 0.5
    si->data[1]=100.0f;  // ~1
    si->data[2]=-100.0f; // ~0
    si->data[3]=1.0f;    // ~0.731
    si->data[4]=-1.0f;   // ~0.269
    tensorSigmoid(so, si);
    EXPECT(feq(so->data[0], 0.5f),            "tensorSigmoid(0) == 0.5");
    EXPECT(feqr(so->data[1], 1.0f, 1e-4f),   "tensorSigmoid(+large) ~= 1");
    EXPECT(feqr(so->data[2], 0.0f, 1e-4f),   "tensorSigmoid(-large) ~= 0");
    // f(x) + f(-x) == 1 (symmetry)
    EXPECT(feqr(so->data[3] + so->data[4], 1.0f, 1e-5f),
                                              "tensorSigmoid: f(x) + f(-x) == 1");
    // Moderate inputs (±1) must be strictly in (0, 1)
    EXPECT(so->data[3] > 0.0f && so->data[3] < 1.0f &&
           so->data[4] > 0.0f && so->data[4] < 1.0f,
                                              "tensorSigmoid: moderate inputs strictly in (0, 1)");
    // Monotonically increasing: sigmoid(-1) < sigmoid(0) < sigmoid(1)
    EXPECT(so->data[4] < so->data[0] && so->data[0] < so->data[3],
                                              "tensorSigmoid: monotonically increasing");

    // --- tensorSoftmax ---
    Tensor *smin = tensorAlloc(a, 3, 1);
    Tensor *smout = tensorAlloc(a, 3, 1);
    smin->data[0]=0.0f; smin->data[1]=1.0f; smin->data[2]=2.0f;
    tensorSoftmax(smout, smin);
    float smsum = smout->data[0] + smout->data[1] + smout->data[2];
    EXPECT(feqr(smsum, 1.0f, 1e-5f),         "tensorSoftmax: sums to 1.0");
    EXPECT(smout->data[0] > 0 &&
           smout->data[1] > 0 &&
           smout->data[2] > 0,               "tensorSoftmax: all outputs positive");
    EXPECT(smout->data[2] > smout->data[1] &&
           smout->data[1] > smout->data[0],  "tensorSoftmax: preserves ordering");

    // Uniform input -> uniform output (1/n each)
    Tensor *uni  = tensorAlloc(a, 4, 1);
    Tensor *unio = tensorAlloc(a, 4, 1);
    for (int i = 0; i < 4; i++) uni->data[i] = 1.0f;
    tensorSoftmax(unio, uni);
    EXPECT(feqr(unio->data[0], 0.25f, 1e-5f) &&
           feqr(unio->data[3], 0.25f, 1e-5f),"tensorSoftmax: uniform input -> 1/n each");

    // Numerical stability with large values
    Tensor *largeIn  = tensorAlloc(a, 3, 1);
    Tensor *largeOut = tensorAlloc(a, 3, 1);
    largeIn->data[0]=1000.0f; largeIn->data[1]=1001.0f; largeIn->data[2]=1002.0f;
    tensorSoftmax(largeOut, largeIn);
    float lsum = largeOut->data[0] + largeOut->data[1] + largeOut->data[2];
    EXPECT(fisvalid(lsum),                    "tensorSoftmax: no NaN/Inf with large inputs");
    EXPECT(feqr(lsum, 1.0f, 1e-5f),          "tensorSoftmax: sum == 1.0 with large inputs");

    // --- tensorReLU ---
    Tensor *ri = tensorAlloc(a, 4, 1);
    Tensor *ro = tensorAlloc(a, 4, 1);
    ri->data[0]=-2.0f; ri->data[1]=0.0f; ri->data[2]=1.0f; ri->data[3]=-0.001f;
    tensorReLU(ro, ri);
    EXPECT(feq(ro->data[0], 0.0f),            "tensorReLU(-2)     == 0");
    EXPECT(feq(ro->data[1], 0.0f),            "tensorReLU(0)      == 0");
    EXPECT(feq(ro->data[2], 1.0f),            "tensorReLU(1)      == 1");
    EXPECT(feq(ro->data[3], 0.0f),            "tensorReLU(-0.001) == 0");

    // --- tensorFillXavier ---
    // All values must be in [-scale, scale] where scale = sqrt(2/fanIn)
    // Mean must be close to 0 (statistical)
    Tensor *xav = tensorAlloc(a, 100, 100);
    int fanIn = 64;
    tensorFillXavier(xav, fanIn);
    float scale = sqrtf(2.0f / (float)fanIn);
    float xmean = 0.0f;
    int outOfRange = 0;
    int total = xav->rows * xav->cols;
    for (int i = 0; i < total; i++) {
        xmean += xav->data[i];
        if (xav->data[i] < -scale || xav->data[i] > scale) outOfRange++;
    }
    xmean /= total;
    EXPECT(fabsf(xmean) < 0.05f,             "tensorFillXavier: mean close to 0");
    EXPECT(outOfRange == 0,                  "tensorFillXavier: all values in [-scale, scale]");

    // Values must not all be identical (not degenerate)
    Tensor *xav2 = tensorAlloc(a, 4, 4);
    tensorFillXavier(xav2, 4);
    int hasVariance = 0;
    for (int i = 1; i < 16; i++)
        if (!feq(xav2->data[i], xav2->data[0])) { hasVariance = 1; break; }
    EXPECT(hasVariance,                       "tensorFillXavier: produces varied values");

    arenaFree(a);
    return g_failed;
}

// ============================================================
//  3. Grad
// ============================================================

int testGrad(void) {
    suiteBegin("Grad");

    Arena *a = arenaInit(8 * 1024);

    // --- sigmoidDerivative ---
    EXPECT(feq(sigmoidDerivative(0.0f), 0.25f),
                                              "sigmoidDerivative(0) == 0.25");
    EXPECT(sigmoidDerivative(100.0f) < 1e-4f,
                                              "sigmoidDerivative(+large) ~= 0");
    EXPECT(sigmoidDerivative(-100.0f) < 1e-4f,
                                              "sigmoidDerivative(-large) ~= 0");
    EXPECT(feq(sigmoidDerivative(2.0f), sigmoidDerivative(-2.0f)),
                                              "sigmoidDerivative: f'(x) == f'(-x)");
    EXPECT(sigmoidDerivative(-5.0f) >= 0.0f &&
           sigmoidDerivative(0.0f)  >= 0.0f &&
           sigmoidDerivative(5.0f)  >= 0.0f, "sigmoidDerivative: always >= 0");
    EXPECT(sigmoidDerivative(0.0f) > sigmoidDerivative(1.0f),
                                              "sigmoidDerivative: peak at x=0");

    // --- tensorSigmoidPrime ---
    Tensor *sp_in  = tensorAlloc(a, 3, 1);
    Tensor *sp_out = tensorAlloc(a, 3, 1);
    sp_in->data[0]=0.0f; sp_in->data[1]=1.0f; sp_in->data[2]=-1.0f;
    tensorSigmoidPrime(sp_out, sp_in);
    EXPECT(feq(sp_out->data[0], 0.25f),       "tensorSigmoidPrime(0) == 0.25");
    EXPECT(feq(sp_out->data[1], sigmoidDerivative(1.0f)),
                                              "tensorSigmoidPrime(1) matches scalar");
    EXPECT(feq(sp_out->data[2], sigmoidDerivative(-1.0f)),
                                              "tensorSigmoidPrime(-1) matches scalar");

    // --- tensorReLUDerivative ---
    Tensor *z    = tensorAlloc(a, 5, 1);
    Tensor *up   = tensorAlloc(a, 5, 1);
    Tensor *dout = tensorAlloc(a, 5, 1);
    z->data[0]=-2.0f; z->data[1]=-0.001f; z->data[2]=0.0f;
    z->data[3]=0.001f; z->data[4]=3.0f;
    for (int i = 0; i < 5; i++) up->data[i] = 5.0f;
    tensorReLUDerivative(dout, z, up);
    EXPECT(feq(dout->data[0], 0.0f),          "ReLUDerivative: negative z => 0");
    EXPECT(feq(dout->data[1], 0.0f),          "ReLUDerivative: small negative z => 0");
    EXPECT(feq(dout->data[2], 0.0f),          "ReLUDerivative: z==0 => 0");
    EXPECT(feq(dout->data[3], 5.0f),          "ReLUDerivative: small positive z => upstream");
    EXPECT(feq(dout->data[4], 5.0f),          "ReLUDerivative: large positive z => upstream");

    // Scales correctly with upstream magnitude
    Tensor *up2  = tensorAlloc(a, 2, 1);
    Tensor *z2   = tensorAlloc(a, 2, 1);
    Tensor *out2 = tensorAlloc(a, 2, 1);
    z2->data[0]=1.0f;  z2->data[1]=1.0f;
    up2->data[0]=2.0f; up2->data[1]=7.0f;
    tensorReLUDerivative(out2, z2, up2);
    EXPECT(feq(out2->data[0], 2.0f) &&
           feq(out2->data[1], 7.0f),          "ReLUDerivative: scales with upstream gradient");

    arenaFree(a);
    return g_failed;
}

// ============================================================
//  4. Shuffle
// ============================================================

int testShuffle(void) {
    suiteBegin("Shuffle");

    int n = 10;
    int arr[10];
    for (int i = 0; i < n; i++) arr[i] = i;
    shuffle(arr, n);

    int seen[10] = {0};
    for (int i = 0; i < n; i++) {
        EXPECT(arr[i] >= 0 && arr[i] < n,    "shuffle: element in valid range");
        seen[arr[i]]++;
    }
    int allSeen = 1;
    for (int i = 0; i < n; i++) if (seen[i] != 1) allSeen = 0;
    EXPECT(allSeen,                           "shuffle: all original elements present exactly once");

    // Edge cases
    int single = 42;
    shuffle(&single, 1);
    EXPECT(single == 42,                      "shuffle: length-1 unchanged");
    shuffle(arr, 0);
    EXPECT(1,                                 "shuffle: length-0 does not crash");

    // Statistical: 20-element shuffle almost certainly not identity (1/20! chance)
    int big[20];
    for (int i = 0; i < 20; i++) big[i] = i;
    shuffle(big, 20);
    int isIdentity = 1;
    for (int i = 0; i < 20; i++) if (big[i] != i) { isIdentity = 0; break; }
    EXPECT(!isIdentity,                       "shuffle: 20-element result is not identity permutation");

    return g_failed;
}

// ============================================================
//  5. BaseModel/FeedForward (structure, save/load round-trip)
// ============================================================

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

// ============================================================
//  6. ModelInterface (forward pass, predict, loss, backprop)
// ============================================================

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
    memcpy(inp0->data, rawInput, inputSize * sizeof(float));
    float lossBefore = modelComputeLoss(m, modelForward(m, inp0, scratch), label, scratch);

    // Several gradient steps toward label
    for (int s = 0; s < 50; s++) {
        arenaReset(scratch);
        modelAccumulateGradients(m, rawInput, label, 0.0f, scratch);
        modelUpdateWeights(m, 0.05f, 1);
    }

    arenaReset(scratch);
    Tensor *inp1 = tensorAlloc(scratch, inputSize, 1);
    memcpy(inp1->data, rawInput, inputSize * sizeof(float));
    float lossAfter = modelComputeLoss(m, modelForward(m, inp1, scratch), label, scratch);

    EXPECT(lossAfter < lossBefore,            "backprop: loss decreases after gradient steps");

    // Prediction should converge to the trained label
    arenaReset(scratch);
    Tensor *finalInp = tensorAlloc(scratch, inputSize, 1);
    memcpy(finalInp->data, rawInput, inputSize * sizeof(float));
    EXPECT(modelPredict(m, finalInp, scratch, NULL) == label,
                                              "backprop: predict converges to correct label");

    // --- Loss ordering: correct label < wrong label ---
    arenaReset(scratch);
    Tensor *lossInp = tensorAlloc(scratch, inputSize, 1);
    memcpy(lossInp->data, rawInput, inputSize * sizeof(float));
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
        for (int i = 0; i < inputSize; i++) trialInp->data[i] = (float)rand() / RAND_MAX;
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

// ============================================================
//  7. CNN Model (structure, save/load round-trip)
// ============================================================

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

// ============================================================
//  8. CNN Interface (forward, predict, loss, backprop)
// ============================================================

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
    for (int i = 0; i < inputSize; i++) input->data[i] = (float)i / inputSize;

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
    for (int i = 0; i < inputSize; i++) input->data[i] = (float)i / inputSize;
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
    memcpy(inp0->data, rawInput, inputSize * sizeof(float));
    float lossBefore = modelComputeLoss(m, modelForward(m, inp0, scratch), label, scratch);

    // Several gradient steps
    for (int s = 0; s < 30; s++) {
        arenaReset(scratch);
        modelAccumulateGradients(m, rawInput, label, 0.0f, scratch);
        modelUpdateWeights(m, 0.01f, 1);
    }

    arenaReset(scratch);
    Tensor *inp1 = tensorAlloc(scratch, inputSize, 1);
    memcpy(inp1->data, rawInput, inputSize * sizeof(float));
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
        for (int i = 0; i < inputSize; i++) trialInp->data[i] = (float)rand() / RAND_MAX;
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

// ============================================================
//  9. Image Preprocessing (pure functions)
// ============================================================

int testImagePreprocess(void) {
    suiteBegin("ImagePreprocess");

    // --- rgbToGray ---
    EXPECT(rgbToGray(255, 255, 255) == 255,         "rgbToGray: white -> 255");
    EXPECT(rgbToGray(0, 0, 0) == 0,                 "rgbToGray: black -> 0");

    // ITU-R 601 coefficients: 0.299 R + 0.587 G + 0.114 B
    uint8_t gR = rgbToGray(255, 0, 0);
    uint8_t gG = rgbToGray(0, 255, 0);
    uint8_t gB = rgbToGray(0, 0, 255);
    EXPECT(gR >= 75 && gR <= 77,                    "rgbToGray: pure red ~= 76");
    EXPECT(gG >= 148 && gG <= 150,                  "rgbToGray: pure green ~= 149");
    EXPECT(gB >= 28 && gB <= 30,                    "rgbToGray: pure blue ~= 29");
    // Green channel contributes most (highest luminance coefficient)
    EXPECT(gG > gR && gR > gB,                      "rgbToGray: green > red > blue (per coefficients)");
    // Monotonic with uniform brightness
    EXPECT(rgbToGray(100,100,100) <= rgbToGray(200,200,200),
                                                    "rgbToGray: monotonic with brightness");

    // --- calculateOtsuThreshold ---
    // Perfectly bimodal [0, 255]: threshold must be between the two clusters
    int totalPixels = 512;
    uint8_t *bimodal = (uint8_t*)malloc(totalPixels);
    for (int i = 0; i < totalPixels / 2; i++) bimodal[i] = 0;
    for (int i = totalPixels / 2; i < totalPixels; i++) bimodal[i] = 255;
    uint8_t t1 = calculateOtsuThreshold(bimodal, totalPixels);
    EXPECT(t1 > 0 && t1 < 255,                      "Otsu: [0,255] bimodal -> threshold between clusters");
    free(bimodal);

    // Uniform image: all same value — must not crash, threshold within [0,254]
    uint8_t *uniform = (uint8_t*)malloc(256);
    for (int i = 0; i < 256; i++) uniform[i] = 128;
    uint8_t t2 = calculateOtsuThreshold(uniform, 256);
    EXPECT((int)t2 < 255,                               "Otsu: uniform image -> threshold < 255, no crash");
    free(uniform);

    // Two well-separated clusters [50, 200]: threshold must fall between them
    uint8_t *known = (uint8_t*)malloc(200);
    for (int i = 0; i < 100; i++) known[i] = 50;
    for (int i = 100; i < 200; i++) known[i] = 200;
    uint8_t t3 = calculateOtsuThreshold(known, 200);
    EXPECT(t3 > 50 && t3 < 200,                     "Otsu: clusters at 50/200 -> threshold between them");
    free(known);

    // Binary image [0, 255]: the +1 correction in the implementation
    // should push threshold above 0 so foreground (dark) pixels are classified correctly
    uint8_t *binary = (uint8_t*)malloc(100);
    for (int i = 0; i < 50; i++) binary[i] = 0;
    for (int i = 50; i < 100; i++) binary[i] = 255;
    uint8_t t4 = calculateOtsuThreshold(binary, 100);
    EXPECT(t4 > 0,                                  "Otsu: binary image threshold corrected above 0");
    EXPECT((int)t4 < 255,                           "Otsu: binary image threshold below max value");
    free(binary);

    // --- Polarity: training (imagePreprocess) and recognition (segmentPhrase)
    // must both output ink = 1, for dark-on-light and light-on-dark sources ---
    for (int lightText = 0; lightText <= 1; lightText++) {
        uint8_t pixels[40 * 40];
        for (int y = 0; y < 40; y++)
            for (int x = 0; x < 40; x++) {
                int ink = x >= 14 && x < 26 && y >= 8 && y < 32;
                pixels[y * 40 + x] = (ink != lightText) ? 0 : 255;
            }
        RawImage img = { .width = 40, .height = 40, .channels = 1, .data = pixels };

        PreprocessConfig cfg = { .targetSize = 16, .threshold = 0.5f, .invertColors = -1 };
        float *trained = imagePreprocess(&img, cfg);
        EXPECT(trained && trained[0] < 0.1f && trained[8 * 16 + 8] > 0.9f,
               lightText ? "imagePreprocess: light-on-dark -> ink = 1" : "imagePreprocess: dark-on-light -> ink = 1");

        CharSequence *seq = segmentPhrase(&img, defaultSegmenterConfig(16));
        EXPECT(seq && seq->count == 1 && seq->chars[0][0] < 0.1f && seq->chars[0][8 * 16 + 8] > 0.9f,
               lightText ? "segmentPhrase: light-on-dark -> ink = 1" : "segmentPhrase: dark-on-light -> ink = 1");

        float worst = 1.0f;
        if (trained && seq && seq->count == 1) {
            worst = 0.0f;
            for (int i = 0; i < 256; i++) worst = fmaxf(worst, fabsf(trained[i] - seq->chars[0][i]));
        }
        EXPECT(worst < 1e-5f, "training and recognition produce the same input for the same glyph");

        free(trained);
        if (seq) freeCharSequence(seq);
    }

    // --- glyphNormalize: an L shape drawn at 12 px and at 96 px gives nearly the same input ---
    float *small = NULL, *large = NULL;
    for (int scale = 1; scale <= 8; scale += 7) {
        int side = 16 * scale;
        uint8_t *g = malloc((size_t)(side * side));
        for (int y = 0; y < side; y++)
            for (int x = 0; x < side; x++) {
                int sx = x / scale, sy = y / scale;
                int ink = sy >= 2 && sy < 14 && ((sx >= 3 && sx < 5) || (sy >= 12 && sx >= 3 && sx < 11));
                g[y * side + x] = ink ? 0 : 255;
            }
        GlyphBox box = { 3 * scale, 2 * scale, 11 * scale - 1, 14 * scale - 1 };
        float *out = glyphNormalize(g, side, box, 128, 16);
        if (scale == 1) small = out; else large = out;
        free(g);
    }
    float scaleDiff = 0.0f;
    for (int i = 0; i < 256; i++) scaleDiff = fmaxf(scaleDiff, fabsf(small[i] - large[i]));
    EXPECT(scaleDiff < 1e-3f,                       "glyphNormalize: independent of glyph size");
    free(small);
    free(large);

    // --- a 2 px stroke in a 90 px glyph falls between point samples; averaging must keep it ---
    uint8_t *thin = malloc(100 * 100);
    memset(thin, 255, 100 * 100);
    for (int i = 5; i < 95; i++) { thin[i * 100 + 5] = 0; thin[i * 100 + 6] = 0; thin[i * 100 + 94] = 0; thin[i * 100 + 93] = 0; }
    float *kept = glyphNormalize(thin, 100, (GlyphBox){ 5, 5, 94, 94 }, 128, 16);
    float leftInk = 0.0f, rightInk = 0.0f;
    for (int x = 0; x < 16; x++) { if (x < 8) leftInk += kept[8 * 16 + x]; else rightInk += kept[8 * 16 + x]; }
    EXPECT(leftInk > 0.02f && rightInk > 0.02f,     "glyphNormalize: thin strokes survive shrinking");
    free(kept);
    free(thin);

    return g_failed;
}

// ============================================================
//  10. Font splits and metrics
// ============================================================

int testDatasetSplit(void) {
    suiteBegin("Dataset split");

    EXPECT(datasetSplitForFile("Arial_3.png") == SPLIT_TRAIN,          "split: Arial is training");
    EXPECT(datasetSplitForFile("LiberationSans-Bold_9.png") == SPLIT_TRAIN, "split: Arial's lookalike is on the same side");
    EXPECT(datasetSplitForFile("Comic_Sans_MS_3.png") == SPLIT_VAL,    "split: Comic Sans is validation");
    EXPECT(datasetSplitForFile("comic_3.png") == SPLIT_VAL,            "split: ignores case");
    EXPECT(datasetSplitForFile("UbuntuMono-R_12.png") == SPLIT_TEST,   "split: Ubuntu Mono is test");
    EXPECT(datasetSplitForFile("val-Lobster_3.png") == SPLIT_VAL && datasetSplitForFile("test-Lobster_3.png") == SPLIT_TEST &&
           datasetSplitForFile("train-RobotoSlab_3.png") == SPLIT_TRAIN, "split: downloaded fonts name their split");
    EXPECT(datasetSplitForFile("5.png") == SPLIT_TRAIN,                "split: files without a font are training");

    float pixels[4][4] = {{0}, {1}, {2}, {3}};
    float *samples[4] = { pixels[0], pixels[1], pixels[2], pixels[3] };
    int labels[4] = { 0, 1, 0, 1 };
    unsigned char splits[4] = { SPLIT_TRAIN, SPLIT_VAL, SPLIT_TRAIN, SPLIT_TRAIN };
    Dataset ds = { .type = DATASET_PNG, .inputSize = 4, .outputSize = 2, .gridSize = 2, .name = "T", .charMap = "aA" };
    ds.png.samples = samples;
    ds.png.labels = labels;
    ds.png.splits = splits;
    ds.png.numSamples = 4;

    Dataset *train = datasetSplit(&ds, SPLIT_TRAIN);
    Dataset *val = datasetSplit(&ds, SPLIT_VAL);
    EXPECT(train && datasetGetNumSamples(train) == 3,                  "split view: training samples");
    EXPECT(val && datasetGetNumSamples(val) == 1 && datasetGetSample(val, 0) == samples[1] && datasetGetLabel(val, 0) == 1,
                                                                       "split view: keeps sample and label together");
    EXPECT(datasetSplit(&ds, SPLIT_TEST) == NULL,                      "split view: NULL when empty");

    // Metrics: every sample counts, and a==A when ignoring case
    Arena *perm = arenaInit(4 * MB), *scratch = arenaInit(4 * MB);
    BaseModel *m = createFeedForwardModel(perm, 4, 4, 2);
    Metrics metrics;
    EXPECT(metricsEvaluate(m, &ds, scratch, &metrics) == 0,            "metrics: evaluates");
    EXPECT(metrics.total == 4 && metrics.ignoreCase == 4,              "metrics: counts all samples, case-insensitive match");
    EXPECT(metrics.confusion[0] + metrics.confusion[1] == 2 &&
           metrics.confusion[0] + metrics.confusion[3] == metrics.exact, "metrics: confusion matrix is consistent");
    metricsFree(&metrics);
    datasetFree(train);
    datasetFree(val);
    arenaFree(scratch);
    arenaFree(perm);

    EXPECT(editDistance("HELLO", "HELLO", 0) == 0,                     "editDistance: equal");
    EXPECT(editDistance("kitten", "sitting", 0) == 3,                  "editDistance: kitten/sitting = 3");
    EXPECT(editDistance("", "abc", 0) == 3 && editDistance("abc", "", 0) == 3, "editDistance: empty strings");
    EXPECT(editDistance("Hello", "hELLO", 0) == 5 && editDistance("Hello", "hELLO", 1) == 0, "editDistance: ignore case");
    return g_failed;
}

// ============================================================
//  11. Training with a validation set
// ============================================================

// Training with validation must return the best checkpoint, not the last weights
int testTrainingCheckpoint(void) {
    suiteBegin("Training checkpoint");

    float a[4] = {1, 1, 0, 0}, b[4] = {0, 0, 1, 1};
    float *samples[4] = { a, b, a, b };
    int labels[4] = { 0, 1, 0, 1 };
    unsigned char splits[4] = { SPLIT_TRAIN, SPLIT_TRAIN, SPLIT_VAL, SPLIT_VAL };
    Dataset ds = { .type = DATASET_PNG, .inputSize = 4, .outputSize = 2, .gridSize = 2, .name = "T", .charMap = "ab" };
    ds.png.samples = samples;
    ds.png.labels = labels;
    ds.png.splits = splits;
    ds.png.numSamples = 4;
    Dataset *train = datasetSplit(&ds, SPLIT_TRAIN), *val = datasetSplit(&ds, SPLIT_VAL);

    TrainingConfig saved = g_trainConfig;
    g_trainConfig.learningRate = 0.05f;
    const char *file = "/tmp/miniAI_test_checkpoint.bin";
    Arena *perm = arenaInit(4 * MB), *scratch = arenaInit(4 * MB);
    BaseModel *m = createFeedForwardModel(perm, 4, 8, 2);
    float best = trainModel(m, train, val, scratch, file);
    Metrics metrics = {0};
    int ok = metricsEvaluate(m, val, scratch, &metrics) == 0;
    EXPECT(best == 100.0f,                                    "trainModel: learns a separable problem");
    EXPECT(ok && metricsExactPct(&metrics) == best,           "trainModel: model holds the best validation weights");
    metricsFree(&metrics);
    EXPECT(trainModel(m, train, NULL, scratch, "/no/such/dir/model.bin") < 0, "trainModel: fails when it cannot save");

    g_trainConfig = saved;
    remove(file);
    datasetFree(train);
    datasetFree(val);
    arenaFree(scratch);
    arenaFree(perm);
    return g_failed;
}

// ============================================================
//  12. Backprop against finite differences
// ============================================================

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
    for (int i = 0; i < 256; i++) x[i] = (float)rand() / RAND_MAX;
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

int testGradientCheck(void) {
    suiteBegin("Gradient check");
    srand(7);
    Arena *perm = arenaInit(16 * MB), *scratch = arenaInit(8 * MB);
    checkModelGradients(createFeedForwardModel(perm, 64, 16, 5), "FeedForward", scratch);
    checkModelGradients(createCNNModel(perm, 256, 5), "CNN 16x16", scratch);
    checkModelGradients(createCNNModel(perm, 64, 5), "CNN 8x8", scratch);
    arenaFree(scratch);
    arenaFree(perm);
    return g_failed;
}

// ============================================================
//  13. Layers, optimizers and model files
// ============================================================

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
    for (int i = 0; i < 3 * 64; i++) data[i / 64][i % 64] = (float)rand() / RAND_MAX;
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
    arenaFree(arena);
    return g_failed;
}

int testModelFile(void) {
    suiteBegin("Model file");
    const char *file = "/tmp/miniAI_test_model_v2.bin";
    Arena *perm = arenaInit(16 * MB), *scratch = arenaInit(4 * MB);
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)rand() / RAND_MAX;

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

    remove(file);
    arenaFree(scratch);
    arenaFree(perm);
    return g_failed;
}

// ============================================================
//  14. Line layout
// ============================================================

// Rescores `text` as if the network gave its case only `share` of the probability, for letters whose
// height tells the case. b/B, l/L and the like are equally tall: there the network is right.
// Capitals are 20 px tall, on a baseline at y = 40.
static void rescoreText(const char *text, float share, char *out) {
    static const char map[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    int n = (int)strlen(text), classes = (int)strlen(map);
    float probs[16 * 52] = {0};
    GlyphBox boxes[16];
    for (int i = 0; i < n; i++) {
        char c = text[i];
        int lower = c >= 'a', index = (int)(strchr(map, c) - map);
        int isShort = strchr("acegmnopqrsuvwxyz", c) != NULL, descends = strchr("gjpqy", c) != NULL;
        float p = strchr("acegmnopqrsuvwxyz", lower ? c : c + 32) ? share : 0.9f;
        probs[i * classes + index] = p;
        probs[i * classes + index + (lower ? -26 : 26)] = 1.0f - p;
        boxes[i] = (GlyphBox){ i * 20, isShort ? 25 : 20, i * 20 + 12, descends ? 45 : 39 };
    }
    lineLayoutRescore(probs, boxes, n, map);
    for (int i = 0; i < n; i++) {
        int best = 0;
        for (int c = 1; c < classes; c++) if (probs[i * classes + c] > probs[i * classes + best]) best = c;
        out[i] = map[best];
    }
    out[n] = '\0';
}

int testLineLayout(void) {
    suiteBegin("Line layout");
    char out[17];
    // The network leans towards the wrong case for every letter; heights have to correct it
    rescoreText("Lisbow", 0.3f, out);
    EXPECT(strcmp(out, "Lisbow") == 0, "mixed line: heights correct o, s and w");
    rescoreText("windowsXp", 0.3f, out);
    EXPECT(strcmp(out, "windowsXp") == 0, "a capital inside a word is kept");
    rescoreText("PORTO", 0.6f, out);
    EXPECT(strcmp(out, "PORTO") == 0, "all-capital line stays capital");
    rescoreText("sox", 0.6f, out);
    EXPECT(strcmp(out, "sox") == 0, "line of equal heights follows the network");

    float digits[10] = { 0.6f, 0.4f };
    GlyphBox box = { 0, 0, 10, 10 };
    lineLayoutRescore(digits, &box, 1, "0123456789");
    EXPECT(feq(digits[0], 0.6f) && feq(digits[1], 0.4f), "digit models are left alone");

    float row[4] = { 0.7f, 0.1f, 0.1f, 0.1f };
    lineLayoutRescore(row, &box, 1, "oO0x");
    EXPECT(feq(row[0] + row[1] + row[2] + row[3], 1.0f), "probabilities still sum to 1");
    return g_failed;
}

// ============================================================
//  15. Contrast
// ============================================================

// Draws a 6x12 bar in a 24x24 image and preprocesses it
static float* barOnPaper(unsigned char ink, unsigned char paper) {
    unsigned char data[24 * 24];
    for (int i = 0; i < 24 * 24; i++) {
        int x = i % 24, y = i / 24;
        data[i] = x >= 9 && x < 15 && y >= 6 && y < 18 ? ink : paper;
    }
    RawImage img = { .width = 24, .height = 24, .channels = 1, .data = data };
    return imagePreprocess(&img, (PreprocessConfig){ .targetSize = 16, .threshold = 0.5f, .invertColors = -1 });
}

int testContrast(void) {
    suiteBegin("Contrast");
    float *black = barOnPaper(0, 255);
    const unsigned char cases[][2] = { { 119, 255 }, { 100, 200 }, { 232, 32 }, { 150, 20 } };
    const char *names[] = { "grey on white", "grey on grey", "dark mode", "faint dark mode" };
    for (int k = 0; k < 4; k++) {
        float *other = barOnPaper(cases[k][0], cases[k][1]);
        float worst = 1.0f;
        if (black && other) {
            worst = 0.0f;
            for (int i = 0; i < 256; i++) worst = fmaxf(worst, fabsf(black[i] - other[i]));
        }
        EXPECT(worst < 0.03f, names[k]);
        free(other);
    }
    free(black);
    return g_failed;
}

// ============================================================
//  16. Text on screens
// ============================================================

static void fillBox(unsigned char *rgb, int width, int x0, int y0, int x1, int y1, const unsigned char *colour) {
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) memcpy(rgb + 3 * (y * width + x), colour, 3);
}

// Segments five bars, 4 px wide and `tall` px high, with an underline if thickness > 0
static CharSequence* segmentBars(const unsigned char *ink, const unsigned char *paper, int tall, int thickness) {
    enum { W = 80, H = 48 };
    static unsigned char rgb[3 * W * H];
    fillBox(rgb, W, 0, 0, W, H, paper);
    for (int i = 0; i < 5; i++) fillBox(rgb, W, 10 + i * 12, 8, 14 + i * 12, 8 + tall, ink);
    if (thickness) fillBox(rgb, W, 8, 10 + tall, 66, 10 + tall + thickness, ink);
    RawImage img = { .width = W, .height = H, .channels = 3, .data = rgb };
    return segmentPhrase(&img, defaultSegmenterConfig(16));
}

int testScreenText(void) {
    suiteBegin("Text on screens");
    // 300,000 pixels: products of the pixel counts do not fit an int
    unsigned char *large = malloc(300000);
    if (large) {
        for (int i = 0; i < 300000; i++) large[i] = i % 3 == 0 ? (i % 2 ? 60 : 50) : (i % 2 ? 200 : 190);
        int t = calculateOtsuThreshold(large, 300000);
        EXPECT(t >= 60 && t < 190, "Otsu: separates ink from paper in a large image");
        free(large);
    }
    const unsigned char black[] = { 0, 0, 0 }, white[] = { 255, 255, 255 }, cyan[] = { 48, 200, 220 };
    CharSequence *seq = segmentBars(white, cyan, 28, 0);
    EXPECT(seq && seq->count == 5, "white on cyan: finds the letters, not the gaps");
    if (seq) freeCharSequence(seq);
    seq = segmentBars(black, white, 28, 2);
    EXPECT(seq && seq->count == 5, "underlined: the underline is not a letter");
    if (seq) {
        float *plain = NULL;
        CharSequence *other = segmentBars(black, white, 28, 0);
        if (other) plain = other->chars[2];
        EXPECT(plain && memcmp(plain, seq->chars[2], 256 * sizeof(float)) == 0, "underlined: letters come out unchanged");
        if (other) freeCharSequence(other);
        freeCharSequence(seq);
    }
    seq = segmentBars(black, white, 10, 0);
    EXPECT(seq && seq->count == 5, "small letters: enlarged and still separate");
    if (seq) freeCharSequence(seq);
    return g_failed;
}

int testWordContext(void) {
    suiteBegin("Word context");
    // Rows: P u b ? i c, where ? is I or l
    static const char map[] = "PubiclI120O";
    const char *word = "Pub?ic";
    enum { N = 6, C = 11 };
    float probs[N * C] = {0};
    unsigned char starts[N] = { 1 };
    for (int i = 0; i < N; i++) if (word[i] != '?') probs[i * C + (int)(strchr(map, word[i]) - map)] = 1.0f;
    probs[3 * C + 6] = 0.6f;   // I
    probs[3 * C + 5] = 0.4f;   // l
    wordContextRescore(probs, starts, N, map);
    EXPECT(probs[3 * C + 5] > 0.99f, "I between small letters becomes l");
    EXPECT(probs[0] > 0.99f, "a capital at the start stays");

    float year[4 * C] = {0};   // 2 O 2 1
    unsigned char yearStarts[4] = { 1 };
    year[0 * C + 8] = year[2 * C + 8] = year[3 * C + 7] = 1.0f;
    year[1 * C + 10] = 0.7f;
    year[1 * C + 9] = 0.3f;
    wordContextRescore(year, yearStarts, 4, map);
    EXPECT(year[1 * C + 9] > 0.99f, "O between digits becomes 0");
    return g_failed;
}

// ============================================================
//  17. Line reader
// ============================================================

// Probability of a text by trying every path of classes through the columns
static double bruteForceCtc(const float *scores, int classes, int columns, const int *text, int length) {
    int paths = 1;
    for (int t = 0; t < columns; t++) paths *= classes;
    double total = 0.0;
    for (int path = 0; path < paths; path++) {
        int n = 0, previous = -1, matches = 1;
        double p = 1.0;
        for (int t = 0, rest = path; t < columns; t++, rest /= classes) {
            int c = rest % classes;
            double sum = 0.0;
            for (int k = 0; k < classes; k++) sum += exp(scores[k * columns + t]);
            p *= exp(scores[c * columns + t]) / sum;
            if (c != previous && c != classes - 1) {
                if (n >= length || text[n] != c) matches = 0;
                n++;
            }
            previous = c;
        }
        if (matches && n == length) total += p;
    }
    return total;
}

int testCtc(void) {
    suiteBegin("CTC");
    enum { K = 4, T = 6 };
    Arena *scratch = arenaInit(1 << 20);
    float scores[K * T], grad[K * T], ignored[K * T];
    srand(5);
    for (int i = 0; i < K * T; i++) scores[i] = (float)rand() / (float)RAND_MAX * 4 - 2;

    const int texts[][3] = { {0, 1, 2}, {1, 1, 0}, {2, 2, 2}, {0, 0, 0}, {0, 0, 0} };
    const int lengths[] = { 3, 3, 3, 1, 0 };
    for (int i = 0; i < 5; i++) {
        float loss = ctcLoss(scores, K, T, texts[i], lengths[i], grad, scratch);
        double exact = -log(bruteForceCtc(scores, K, T, texts[i], lengths[i]));
        EXPECT(fabs(loss - exact) < 1e-4, "loss equals the sum over every path");
        float worst = 0.0f;
        for (int k = 0; k < K * T; k++) {
            float keep = scores[k], h = 1e-2f;
            scores[k] = keep + h;
            float up = ctcLoss(scores, K, T, texts[i], lengths[i], ignored, scratch);
            scores[k] = keep - h;
            float down = ctcLoss(scores, K, T, texts[i], lengths[i], ignored, scratch);
            scores[k] = keep;
            worst = fmaxf(worst, fabsf((up - down) / (2 * h) - grad[k]));
        }
        EXPECT(worst < 1e-3f, "gradient equals the slope of the loss");
    }
    EXPECT(ctcLoss(scores, K, 4, texts[2], 3, grad, scratch) < 0.0f, "text longer than the columns allow: refused");

    // Columns: 0 0 blank 0 1 blank  ->  0 0 1
    const int path[T] = { 0, 0, 3, 0, 1, 3 };
    int read[T];
    memset(scores, 0, sizeof(scores));
    for (int t = 0; t < T; t++) scores[path[t] * T + t] = 5.0f;
    int n = ctcRead(scores, K, T, read, NULL);
    EXPECT(n == 3 && read[0] == 0 && read[1] == 0 && read[2] == 1, "reading merges repeats unless a blank separates them");
    arenaFree(scratch);
    return g_failed;
}

// Largest difference between analytic and numeric gradients of sum(output * weights)
static float lineGradientError(SequentialModel *m, Tensor *x, Arena *scratch) {
    static float want[4096];
    float worst = 0.0f;
    arenaReset(scratch);
    Tensor *out = sequentialForward(m, x, scratch, 1);
    if (!out || out->cols > 4096) return 1e9f;
    Tensor *d = tensorAlloc(scratch, 1, out->cols);
    if (!d) return 1e9f;
    for (int i = 0; i < d->cols; i++) want[i] = d->data[i] = (float)(i * 7 % 11) / 11.0f - 0.4f;
    if (sequentialBackward(m, d, scratch) != 0) return 1e9f;

    for (int p = 0; p < m->numParams; p++) {
        Tensor *w = m->params[p].value;
        int count = w->rows * w->cols, step = count > 25 ? count / 25 : 1;
        for (int i = 0; i < count; i += step) {
            float keep = w->data[i], h = 1e-2f;
            double side[2];
            for (int s = 0; s < 2; s++) {
                w->data[i] = s ? keep - h : keep + h;
                arenaReset(scratch);
                out = sequentialForward(m, x, scratch, 1);
                if (!out) return 1e9f;
                side[s] = 0.0;
                for (int k = 0; k < out->cols; k++) side[s] += (double)out->data[k] * want[k];
            }
            w->data[i] = keep;
            float numeric = (float)((side[0] - side[1]) / (2 * h)), analytic = m->params[p].grad->data[i];
            worst = fmaxf(worst, fabsf(numeric - analytic) / fmaxf(1.0f, fabsf(numeric)));
        }
    }
    return worst;
}

int testLineLayers(void) {
    suiteBegin("Line layers");
    srand(11);
    // No ReLU after the first convolution: it has kinks that spoil numeric gradients
    const LayerSpec specs[] = {
        { LAYER_LINE_CONV, { 2, 6, 3, 3, 3 } }, { LAYER_LINE_CONV, { 3, 6, 9, 6, 1 } },
        { LAYER_RESIDUAL, { 9, 3, 2 } },        { LAYER_LINE_CONV, { 9, 1, 4, 1, 1 } },
    };
    Arena *perm = arenaInit(4 << 20), *scratch = arenaInit(4 << 20);
    SequentialModel *m = (SequentialModel*)sequentialCreate(perm, MODEL_LINE, specs, 4);
    EXPECT(m != NULL, "a line model can be built");
    if (m) {
        for (int width = 1; width <= 13; width += 6) {
            Tensor *x = tensorAlloc(perm, 1, 2 * 6 * width);
            for (int i = 0; i < x->cols; i++) x->data[i] = (float)rand() / (float)RAND_MAX;
            for (int p = 0; p < m->numParams; p++)
                memset(m->params[p].grad->data, 0, (size_t)m->params[p].grad->rows * m->params[p].grad->cols * sizeof(float));
            EXPECT(lineGradientError(m, x, scratch) < 2e-2f, "gradients match at any width");
        }
        Tensor bad = { 1, 2 * 6 * 3 + 1, NULL };
        EXPECT(sequentialForward(m, &bad, scratch, 0) == NULL, "an input that is not whole columns is refused");
    }

    Layer pool;
    EXPECT(layerInit(&pool, (LayerSpec){ LAYER_LINE_POOL, { 1, 3, 2, 2 } }, perm) == 0 && pool.outputSize == 2, "pooling keeps partial windows");
    Tensor *x = tensorAlloc(perm, 1, 9);
    for (int i = 0; i < 9; i++) x->data[i] = (float)i;
    Tensor *y = pool.vtable->forward(&pool, x, scratch, 1);
    EXPECT(y && y->cols == 4 && y->data[0] == 4 && y->data[1] == 5 && y->data[3] == 8, "pooling takes the largest value");
    Layer even;
    EXPECT(layerInit(&even, (LayerSpec){ LAYER_LINE_CONV, { 1, 8, 4, 3, 2 } }, perm) != 0, "kernels that cannot be centred are refused");
    arenaFree(perm);
    arenaFree(scratch);
    return g_failed;
}

int testLookalikes(void) {
    suiteBegin("Lookalikes in text");
    static const char *cases[][2] = {
        { "Artemis lll Short", "Artemis III Short" }, { "AP| Reference", "API Reference" }, { "Il", "II" },
        { "CONTROlS", "CONTROIS" }, { "he|lo", "hello" },
        { "we'll I'll", "we'll I'll" }, { "a | b || c", "a | b || c" }, { "getItem Illinois all", "getItem Illinois all" },
        { "ls -l", "ls -l" }, { "DECEMBER l, 2026", "DECEMBER 1, 2026" }, { "l'eau", "l'eau" }, { "Al", "Al" }, { "", "" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char text[64];
        snprintf(text, sizeof(text), "%s", cases[i][0]);
        fixLookalikes(text);
        EXPECT(strcmp(text, cases[i][1]) == 0, cases[i][1]);
    }
    return g_failed;
}

// A language in which b always follows a and c never does, in the format of tools/makeLanguage.py
static void writeLanguage(const char *path) {
    enum { SIZE = 16 };
    static const struct { uint64_t key; uint8_t log; } known[] = { { 'a', 16 }, { 'b', 32 }, { 'c', 32 }, { 'a' << 8 | 'b', 0 }, { 'a' << 8 | 'c', 160 } };
    struct { uint16_t mark; uint8_t log, rest; } entries[SIZE] = {{ 0, 0, 0 }};
    for (size_t i = 0; i < sizeof(known) / sizeof(known[0]); i++) {
        uint64_t h = known[i].key * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 29;
        h *= 0x9E3779B97F4A7C15ULL;
        size_t at = h & (SIZE - 1);
        while (entries[at].mark) at = (at + 1) & (SIZE - 1);
        entries[at].mark = (uint16_t)(h >> 48) ? (uint16_t)(h >> 48) : 1;
        entries[at].log = known[i].log;
    }
    int32_t sizes[2] = { 2, SIZE };
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite("LANG", 4, 1, f);
    fwrite(sizes, sizeof(sizes), 1, f);
    fwrite(entries, sizeof(entries), 1, f);
    fclose(f);
}

int testLanguage(void) {
    suiteBegin("Language");
    const char *path = "/tmp/miniAI_language_test.bin";
    writeLanguage(path);
    EXPECT(languageLoad(path) == 0 && languageReady(), "a language is loaded");
    EXPECT(languageScore("a", 1, 'b') > languageScore("a", 1, 'c') + 5.0f, "what follows depends on what came before");
    EXPECT(fabsf(languageScore("A", 1, 'B') - languageScore("a", 1, 'b')) < 3.0f, "capitals follow the same rules");

    enum { COLUMNS = 6, CLASSES = 4 };   // a, b, c and nothing new
    BaseModel model = { .charMap = "abc", .outputSize = CLASSES };
    for (int clearly = 0; clearly < 2; clearly++) {
        // The image says a c, but b is nearly as likely as c unless it is clear
        float s[CLASSES * COLUMNS] = {0}, sure[COLUMNS];
        int text[COLUMNS], start[COLUMNS];
        for (int c = 0; c < COLUMNS; c++) s[(c == 1 ? 0 : c == 3 ? 2 : 3) * COLUMNS + c] = 9.0f;
        s[1 * COLUMNS + 3] = clearly ? 0.0f : 8.5f;
        int length = languageRead(s, &model, COLUMNS, text, sure, start);
        EXPECT(length == 2 && text[0] == 0 && text[1] == (clearly ? 2 : 1), clearly ? "a clear letter stays, however unusual" : "a doubtful letter becomes the usual one");
        EXPECT(length == 2 && start[0] == 1 && start[1] == 3 && sure[0] > 0.99f && (clearly ? sure[1] > 0.99f : sure[1] < 0.5f), "places and confidences are those of the image");
    }

    float same[CLASSES * COLUMNS] = {0}, sure[COLUMNS];
    int text[COLUMNS], start[COLUMNS];
    for (int c = 0; c < COLUMNS; c++) same[(c == 2 ? 3 : 0) * COLUMNS + c] = 9.0f;
    EXPECT(languageRead(same, &model, COLUMNS, text, sure, start) == 2, "a gap parts two equal letters, repeats are one");

    FILE *f = fopen(path, "wb");
    if (f) { fputs("LANGnonsense", f); fclose(f); }
    EXPECT(languageLoad(path) == -1 && languageReady(), "a damaged file is refused and the language before it stays");
    languageFree();
    EXPECT(!languageReady() && languageScore("a", 1, 'b') == 0.0f, "without a language nothing changes");
    remove(path);
    return g_failed;
}

int testWords(void) {
    suiteBegin("Known words");
    const char *path = "/tmp/miniAI_words_test.txt";
    FILE *f = fopen(path, "w");
    if (f) { fputs("bacab\naç\n", f); fclose(f); }
    EXPECT(wordsLoad(path) == 2 && wordsKnow("BaCab", 5) && wordsKnow("A\307", 2) && !wordsKnow("baca", 4), "a list is loaded, whatever the case");

    // The image says b a c c b, with doubts about the second c: a is nearly as likely
    enum { COLUMNS = 10, CLASSES = 5 };   // a, b, c, space and nothing new
    BaseModel model = { .charMap = "abc ", .outputSize = CLASSES };
    static const int seen[] = { 1, 0, 2, 2, 1 };
    float scores[CLASSES * COLUMNS] = {0};
    for (int c = 0; c < COLUMNS; c++) scores[(c % 2 ? 4 : seen[c / 2]) * COLUMNS + c] = 9.0f;
    scores[0 * COLUMNS + 6] = 8.0f;
    for (int listed = 0; listed < 2; listed++) {
        int classes[COLUMNS];
        char *text = calloc(COLUMNS + 1, 1);
        float *sure = calloc(COLUMNS, sizeof(float));
        if (!text || !sure) { free(text); free(sure); break; }
        int length = ctcRead(scores, CLASSES, COLUMNS, classes, sure);
        for (int i = 0; i < length; i++) text[i] = model.charMap[classes[i]];
        if (!listed) wordsFree();
        else wordsLoad(path);
        EXPECT(wordsRepair(scores, &model, COLUMNS, &text, &sure, NULL) == 0 && strcmp(text, listed ? "bacab" : "baccb") == 0,
               listed ? "a doubtful word becomes the listed one that fits" : "without a list the text stays as read");
        free(text);
        free(sure);
    }
    // b a 1 a b: the digit may be the c it resembles, and nothing of it is left over
    for (int digitSure = 0; digitSure < 2; digitSure++) {
        BaseModel digits = { .charMap = "abc1", .outputSize = CLASSES };
        static const int shown[] = { 1, 0, 3, 0, 1 };
        float s[CLASSES * COLUMNS] = {0};
        for (int c = 0; c < COLUMNS; c++) s[(c % 2 ? 4 : shown[c / 2]) * COLUMNS + c] = 9.0f;
        s[2 * COLUMNS + 4] = 8.0f;
        char *text = calloc(COLUMNS + 1, 1);
        float *sure = calloc(COLUMNS, sizeof(float));
        if (text && sure) {
            strcpy(text, "ba1ab");
            for (int i = 0; i < 5; i++) sure[i] = i == 2 && !digitSure ? 0.7f : i == 1 ? 0.9f : 0.999f;
            EXPECT(wordsRepair(s, &digits, COLUMNS, &text, &sure, NULL) == 0 && strcmp(text, digitSure ? "ba1ab" : "bacab") == 0,
                   digitSure ? "a clear digit stays" : "a doubtful digit in a word becomes a letter");
        }
        free(text);
        free(sure);
    }
    // A digit that looks like a letter gives way to a listed word, but only to one
    f = fopen(path, "w");
    if (f) { fputs("ideia\nmodelo\n", f); fclose(f); }
    wordsLoad(path);
    static const char *const twins[][2] = { { "1deia", "Ideia" }, { "MODEL0", "MODELO" }, { "mode1o", "modelo" }, { "mode1", "mode1" }, { "2deia", "2deia" } };
    for (int i = 0; i < 5; i++) {
        char *text = calloc(COLUMNS + 1, 1);
        float *sure = calloc(COLUMNS, sizeof(float));
        if (text && sure) {
            strcpy(text, twins[i][0]);
            for (int k = 0; k < COLUMNS; k++) sure[k] = 0.999f;
            sure[2] = 0.9f;   // some doubt, or nothing is looked up
            EXPECT(wordsRepair(scores, &model, COLUMNS, &text, &sure, NULL) == 0 && strcmp(text, twins[i][1]) == 0, twins[i][1]);
        }
        free(text);
        free(sure);
    }
    // b a I a b, listed as baiab: the capital goes only if the image allows a small letter
    f = fopen(path, "w");
    if (f) { fputs("baiab\n", f); fclose(f); }
    wordsLoad(path);
    for (int clearly = 0; clearly < 2; clearly++) {
        BaseModel capital = { .charMap = "abIi", .outputSize = CLASSES };
        static const int shown[] = { 1, 0, 2, 0, 1 };
        float s[CLASSES * COLUMNS] = {0};
        for (int c = 0; c < COLUMNS; c++) s[(c % 2 ? 4 : shown[c / 2]) * COLUMNS + c] = 9.0f;
        s[3 * COLUMNS + 4] = clearly ? 0.0f : 7.0f;
        char *text = calloc(COLUMNS + 1, 1);
        float *sure = calloc(COLUMNS, sizeof(float));
        if (text && sure) {
            strcpy(text, "baIab");
            EXPECT(wordsRepair(s, &capital, COLUMNS, &text, &sure, NULL) == 0 && strcmp(text, clearly ? "baIab" : "baiab") == 0,
                   clearly ? "a clear capital inside a word stays, as in LinkedIn" : "a stray capital I inside a word becomes small");
        }
        free(text);
        free(sure);
    }
    // No doubt: the word stays, listed or not
    scores[0 * COLUMNS + 6] = 0.0f;
    char *text = calloc(COLUMNS + 1, 1);
    float *sure = calloc(COLUMNS, sizeof(float));
    if (text && sure) {
        strcpy(text, "baccb");
        for (int i = 0; i < 5; i++) sure[i] = 0.999f;
        EXPECT(wordsRepair(scores, &model, COLUMNS, &text, &sure, NULL) == 0 && strcmp(text, "baccb") == 0, "a clear word stays as read");
    }
    free(text);
    free(sure);
    wordsFree();
    remove(path);
    return g_failed;
}

int testLoneShapes(void) {
    suiteBegin("Shapes that stand alone");
    enum { WIDTH = 24, COLUMNS = 12, CLASSES = 3 };   // 'O', ' ' and nothing new
    BaseModel model = { .charMap = "O ", .outputSize = CLASSES };
    uint8_t line[LINE_HEIGHT * WIDTH] = {0};
    for (int x = 4; x < 14; x++) line[10 * WIDTH + x] = 255;   // columns 2 to 6
    int text[COLUMNS];
    float unsure[CLASSES * COLUMNS] = {0}, unlikely[CLASSES * COLUMNS] = {0}, named[CLASSES * COLUMNS] = {0};
    for (int c = 0; c < COLUMNS; c++) unsure[2 * COLUMNS + c] = named[2 * COLUMNS + c] = 7.0f, unlikely[2 * COLUMNS + c] = 20.0f;
    unsure[4] = 3.0f;
    named[7] = 9.0f;   // named one column late
    nameLoneShapes(unsure, &model, line, WIDTH, COLUMNS);
    EXPECT(ctcRead(unsure, CLASSES, COLUMNS, text, NULL) == 1 && text[0] == 0, "A clear shape gets its likeliest character");
    nameLoneShapes(unlikely, &model, line, WIDTH, COLUMNS);
    EXPECT(ctcRead(unlikely, CLASSES, COLUMNS, text, NULL) == 0, "A shape like no character stays unread");
    nameLoneShapes(named, &model, line, WIDTH, COLUMNS);
    EXPECT(ctcRead(named, CLASSES, COLUMNS, text, NULL) == 1, "A shape already named is not named twice");
    return g_failed;
}

int testTextEncoding(void) {
    suiteBegin("Text encoding");
    char *text = textFromUtf8("Ação — 5 €"), *back = text ? textToUtf8(text) : NULL;
    EXPECT(text && strlen(text) == 10, "one byte per character");
    EXPECT(back && strcmp(back, "Ação — 5 €") == 0, "UTF-8 survives the round trip");
    char *json = textToJson("a\"\\\n\347");
    EXPECT(json && strcmp(json, "\"a\\\"\\\\\\u000aç\"") == 0, "quotes, backslashes and line ends are escaped in JSON");
    free(json);
    EXPECT(text && editDistance(text, "A\307\303O \227 5 \200", 1) == 0, "case is ignored for accented letters too");
    free(text);
    free(back);
    text = textFromUtf8("“It’s” 1–2…");
    EXPECT(text && strcmp(text, "\"It's\" 1-2...") == 0, "marks that look alike become one");
    free(text);
    text = textFromUtf8("a\xE2\x82");
    EXPECT(text && text[0] == 'a' && text[1] == TEXT_UNKNOWN, "a cut sequence is not read past its end");
    free(text);
    text = textFromUtf8("日b");
    EXPECT(text && text[0] == TEXT_UNKNOWN && strcmp(text + 1, "b") == 0, "characters it cannot hold are marked");
    free(text);
    int known = 1;
    for (const char *c = CHARMAP_LINES; *c; c++) known &= strchr(c + 1, *c) == NULL;
    EXPECT(known && strlen(CHARMAP_LINES) == 133 && strlen(CHARMAP_LINES) < MODEL_CHARMAP_MAX, "every character has one class");
    return g_failed;
}

int testLineImages(void) {
    suiteBegin("Line images");
    enum { W = 60, H = 70 };
    unsigned char gray[W * H], inverted[W * H];
    memset(gray, 230, sizeof(gray));
    // Two lines; the first has a dot above it and an underline
    for (int y = 0; y < H; y++)
        for (int x = 10; x < 50; x++)
            if ((y >= 5 && y < 8 && x < 14) || (y >= 10 && y < 26 && x % 8 < 4) || y == 29 || (y >= 45 && y < 61 && x % 8 < 4))
                gray[y * W + x] = 20;
    for (int i = 0; i < W * H; i++) inverted[i] = 255 - gray[i];

    for (int dark = 0; dark < 2; dark++) {
        int count = 0;
        GlyphBox *lines = findTextLines(dark ? inverted : gray, W, H, &count);
        EXPECT(lines && count == 2, dark ? "dark mode: two lines" : "two lines; dots and underlines are not lines");
        if (lines && count == 2) EXPECT(lines[0].y0 <= 5 && lines[0].y1 >= 29 && lines[1].y0 > 30, "each line keeps its dots and underline");
        free(lines);
    }

    // A picture far taller than the text
    enum { TALL = 300 };
    unsigned char *page = malloc(W * TALL);
    if (page) {
        memset(page, 230, W * TALL);
        for (int y = 0; y < TALL; y++)
            for (int x = 10; x < 50; x++)
                if ((y < 160 && y % 40 >= 10 && y % 40 < 24 && x % 8 < 4) || (y >= 180 && y < 290)) page[y * W + x] = 20;
        int count = 0;
        GlyphBox *lines = findTextLines(page, W, TALL, &count);
        EXPECT(lines && count == 5, "a picture does not swallow the lines of text");
        free(lines);
        free(page);
    }

    // A menu on the left whose items stand between the lines on the right, then the same as a table
    enum { WIDE = 200, HIGH = 160 };
    for (int table = 0; table < 2; table++) {
        unsigned char *sheet = malloc(WIDE * HIGH);
        if (!sheet) break;
        memset(sheet, 230, WIDE * HIGH);
        for (int y = 0; y < HIGH; y++)
            for (int x = 0; x < WIDE; x++) {
                int item = x >= 5 && x < 45 && (table ? y % 40 >= 10 && y % 40 < 22 : (y + 8) % 40 >= 10 && (y + 8) % 40 < 22);
                int text = x >= 100 && x < 190 && y % 40 >= 10 && y % 40 < 22;
                if ((item || text) && x % 8 < 4) sheet[y * WIDE + x] = 20;
            }
        int count = 0;
        GlyphBox *lines = findTextLines(sheet, WIDE, HIGH, &count);
        EXPECT(lines && count == (table ? 4 : 8), table ? "the cells of a table are one line" : "a menu beside text is a column of its own");
        if (lines && !table && count == 8) EXPECT(lines[3].x1 < 60 && lines[4].x0 > 90, "columns are read one after the other");
        free(lines);
        free(sheet);
    }

    int a = 0, b = 0;
    unsigned char *light = lineNormalize(gray, W, H, &a), *dark = lineNormalize(inverted, W, H, &b);
    int worst = 0;
    for (int i = 0; light && dark && a == b && i < a * LINE_HEIGHT; i++) worst = worst > abs(light[i] - dark[i]) ? worst : abs(light[i] - dark[i]);
    EXPECT(light && dark && a == b && worst < 26, "light and dark mode look the same to the reader");
    free(light);
    free(dark);
    unsigned char blank[64];
    memset(blank, 255, sizeof(blank));
    EXPECT(lineNormalize(blank, 8, 8, &a) == NULL, "an empty image has no line");
    return g_failed;
}

// A row of letter-like shapes: a bar with a foot, every 10 pixels
static void drawWord(unsigned char *page, int width, int x0, int y0, int letters, int level) {
    for (int l = 0; l < letters; l++)
        for (int y = 0; y < 12; y++)
            for (int x = 0; x < 7; x++)
                if (x < 2 || y >= 10) page[(y0 + y) * width + x0 + l * 10 + x] = (unsigned char)level;
}

// A reader that sees an 'A' everywhere, so what is tested is where the lines are
int testReadLines(void) {
    suiteBegin("Lines and their places");
    enum { W = 300, H = 120 };
    static unsigned char gray[W * H], rgb[3 * W * H];
    memset(gray, 255, sizeof(gray));
    drawWord(gray, W, 20, 20, 8, 0);
    drawWord(gray, W, 20, 70, 6, 0);
    for (int i = 0; i < W * H; i++) rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = gray[i];
    RawImage img = { .width = W, .height = H, .channels = 3, .data = rgb };
    Arena *perm = arenaInit(64 << 20), *scratch = arenaInit(64 << 20);
    BaseModel *model = createLineReader(perm);
    SequentialModel *m = (SequentialModel*)model;
    int count = 0;
    EXPECT(model != NULL, "a line reader can be built");
    if (model) {
        for (int p = 0; p < m->numParams; p++)
            memset(m->params[p].value->data, 0, (size_t)m->params[p].value->rows * m->params[p].value->cols * sizeof(float));
        m->params[m->numParams - 1].value->data[0] = 20.0f;   // the last bias: class 0 is 'A'
        TextLine *lines = lineReaderReadLines(model, &img, scratch, &count);
        EXPECT(lines && count == 2, "two lines are found");
        if (lines && count == 2) {
            GlyphBox a = lines[0].box, b = lines[1].box;
            EXPECT(strcmp(lines[0].text, "A") == 0 && lines[0].confidence[0] > 0.99f, "each has its text and confidence");
            EXPECT(a.x0 == 20 && a.y0 == 20 && a.x1 == 96 && a.y1 == 31 && b.x0 == 20 && b.y0 == 70 && b.x1 == 76, "and its place on the image");
        }
        char *json = lines ? textLinesToJson(lines, count, W, H) : NULL;
        EXPECT(json && strstr(json, "{\"width\": 300, \"height\": 120, \"lines\": [") == json &&
               strstr(json, "{\"text\": \"A\", \"x\": 20, \"y\": 70, \"width\": 57, \"height\": 12, \"confidence\": 1.000, \"parts\": [[20, 70, 57, 12]]}\n]}"), "and as JSON");
        free(json);
        textLinesFree(lines, count);
        char *text = lineReaderReadImage(model, &img, scratch, NULL);
        EXPECT(text && strcmp(text, "A\nA") == 0, "as text there is one line per line");
        free(text);
    }
    arenaFree(perm);
    arenaFree(scratch);
    return g_failed;
}

// A till receipt in faint ink, held at an angle: nothing but rows of letters tells its slope
int testFadedSheets(void) {
    suiteBegin("Faded sheets");
    enum { W = 800, H = 600 };
    unsigned char *gray = malloc(W * H), *rgb = malloc(3 * W * H);
    if (!gray || !rgb) { free(gray); free(rgb); return g_failed; }
    memset(gray, 240, W * H);
    for (int row = 0; row < 12; row++)
        for (int l = 0; l < 50; l++)
            if (l % 7 != 6) drawWord(gray, W, 100 + l * 12, 60 + row * 40 + l * 12 / 20, 1, 200);   // 1 down in 20 across
    for (int i = 0; i < W * H; i++) rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = gray[i];
    RawImage img = { .width = W, .height = H, .channels = 3, .data = rgb };
    Page plain, faded;
    int first = pageFromPhoto(&img, 0, &plain) == 0, second = pageFromPhoto(&img, 1, &faded) == 0;
    EXPECT(first && second, "a faint sheet can be prepared both ways");
    if (first && second) {
        int darkest[2] = { 255, 255 };
        for (int i = 0; i < plain.width * plain.height; i++) if (plain.gray[i] < darkest[0]) darkest[0] = plain.gray[i];
        for (int i = 0; i < faded.width * faded.height; i++) if (faded.gray[i] < darkest[1]) darkest[1] = faded.gray[i];
        EXPECT(darkest[0] > 190 && darkest[1] < 160, "as a faded sheet its print becomes darker");
        EXPECT(fabsf(faded.view.across - 0.05f) < 0.011f, "and rows of text tell its slope");
    }
    if (first) pageFree(&plain);
    if (second) pageFree(&faded);
    free(gray);
    free(rgb);
    return g_failed;
}

static int writeTrainingLines(const char *path, int count) {
    enum { W = 40, H = 24 };
    unsigned char pixels[W * H];
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite("LINE", 4, 1, f);
    fwrite(&count, sizeof(count), 1, f);
    for (int i = 0; i < count; i++) {
        unsigned short sizes[3] = { W, H, 2 };
        memset(pixels, 255, sizeof(pixels));
        drawWord(pixels, W, 4 + i % 5, 6, 2, 0);
        fwrite(sizes, sizeof(sizes), 1, f);
        fwrite("LL", 2, 1, f);
        fwrite(pixels, sizeof(pixels), 1, f);
    }
    return fclose(f);
}

// Any layers that suit a line can be trained, not only those of createLineReader
int testTrainLines(void) {
    suiteBegin("Training a line reader with other layers");
    enum { H = LINE_HEIGHT, CLASSES = sizeof(CHARMAP_LINES) };
    const LayerSpec specs[] = {
        { LAYER_LINE_CONV, { 1, H, 4, H, 3 } }, { LAYER_RELU, { 4 } },
        { LAYER_LINE_CONV, { 4, 1, CLASSES, 1, 1 } }
    };
    char folder[] = "/tmp/miniai-lines-XXXXXX", train[64], val[64], file[64];
    if (!mkdtemp(folder)) return g_failed;
    snprintf(train, sizeof(train), "%s/train.lines", folder);
    snprintf(val, sizeof(val), "%s/val.lines", folder);
    snprintf(file, sizeof(file), "%s/model.bin", folder);
    Arena *perm = arenaInit(64 << 20);
    BaseModel *model = perm ? sequentialCreate(perm, MODEL_LINE, specs, 3) : NULL;
    if (model && writeTrainingLines(train, 64) == 0 && writeTrainingLines(val, 4) == 0) {
        snprintf(model->charMap, sizeof(model->charMap), "%s", CHARMAP_LINES);
        model->preprocess = LINE_PREPROCESS_VERSION;
        EXPECT(trainLineReader(model, folder, 1, file) >= 0.0f, "it trains and is measured");
        BaseModel *saved = modelOpen(perm, file);
        EXPECT(saved && ((SequentialModel*)saved)->numLayers == 3, "and its file has the same layers");
    }
    unlink(train);
    unlink(val);
    unlink(file);
    rmdir(folder);
    arenaFree(perm);
    return g_failed;
}

int testScreenPieces(void) {
    suiteBegin("Text on screens");
    enum { W = 400, H = 300 };
    unsigned char *page = malloc(W * H);
    if (!page) return g_failed;
    memset(page, 250, W * H);
    drawWord(page, W, 20, 20, 8, 30);                      // dark text on the page
    for (int y = 60; y < 90; y++) memset(page + y * W + 20, 40, 120);
    drawWord(page, W, 35, 69, 6, 240);                     // light text on a dark button
    for (int y = 180; y < 184; y++) memset(page + y * W + 20, 90, 300);   // a rule
    drawWord(page, W, 200, 20, 5, 30);                     // two lines beside a tall icon
    drawWord(page, W, 200, 38, 5, 30);
    for (int y = 18; y < 52; y++)
        for (int x = 170; x < 192; x++) if ((x + y) % 5) page[y * W + x] = 60;

    int count = 0;
    EXPECT(flattenBackgrounds(page, W, H) == 0, "a page with plain backgrounds is flattened");
    EXPECT(page[62 * W + 22] == 255 && page[72 * W + 35] < 100, "light text on a dark button becomes dark on white");
    TextPiece *found = findTextPieces(page, W, H, &count);
    int button = 0, upper = 0, lower = 0, rule = 0;
    for (int i = 0; found && i < count; i++) {
        GlyphBox b = found[i].box;
        button += b.x0 == 35 && b.y0 == 69 && b.x1 == 91 && b.y1 == 80;
        upper += b.x0 == 200 && b.y0 == 20 && b.y1 == 31;
        lower += b.x0 == 200 && b.y0 == 38 && b.y1 == 49;
        rule += b.y0 >= 170;
    }
    EXPECT(button == 1, "the text of a button is one piece");
    EXPECT(upper == 1 && lower == 1, "an icon does not tie two lines together");
    EXPECT(found && rule == 0, "rules are not text");
    free(found);

    // A round photograph beside three words, none of which belongs to it
    memset(page, 255, W * H);
    for (int y = 0; y < 100; y++)
        for (int x = 0; x < 100; x++) if ((x - 50) * (x - 50) + (y - 50) * (y - 50) < 2500) page[(y + 20) * W + x + 10] = 40;
    for (int l = 0; l < 3; l++) drawWord(page, W, 130, 40 + l * 20, 1 + l, 0);
    found = findTextPieces(page, W, H, &count);
    int words = 0;
    for (int i = 0; found && i < count; i++) words += found[i].box.x0 == 130 && found[i].box.y1 - found[i].box.y0 == 11;
    EXPECT(words == 3, "a photograph does not collect the letters around it");
    free(found);

    // Photographs in a row, with a title above each
    memset(page, 255, W * H);
    for (int i = 0; i < 3; i++) {
        drawWord(page, W, 20 + i * 125, 40, 5, 0);
        for (int y = 60; y < 130; y++) for (int x = 0; x < 115; x++) page[y * W + 15 + i * 125 + x] = (unsigned char)(90 + (x + y) % 60);
    }
    found = findTextPieces(page, W, H, &count);
    int titles = 0;
    for (int i = 0; found && i < count; i++) titles += found[i].box.y0 == 40 && found[i].box.y1 == 51;
    EXPECT(titles == 3, "photographs in a row do not take the titles above them");
    free(found);

    // A heavy title, whose letters nearly fill their boxes, over small text
    memset(page, 255, W * H);
    for (int l = 0; l < 3; l++) drawWord(page, W, 20, 150 + l * 20, 8, 0);
    for (int l = 0; l < 4; l++)
        for (int y = 0; y < 60; y++) for (int x = 0; x < 40; x++) if (y < 48 || x < 20) page[(y + 40) * W + 20 + l * 46 + x] = 0;
    found = findTextPieces(page, W, H, &count);
    int heavy = 0;
    for (int i = 0; found && i < count; i++) heavy += found[i].box.x0 == 20 && found[i].box.x1 == 197 && found[i].box.y0 == 40;
    EXPECT(heavy == 1, "the letters of a heavy title stay together");
    free(found);

    // White letters on a picture that is dark to grey, and a bright sky
    unsigned char *marks = malloc(W * H);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) page[y * W + x] = (unsigned char)(y < 60 ? 235 : (x * 7 + y * 13) % 140);
    drawWord(page, W, 100, 150, 8, 250);
    EXPECT(marks && isolateMarks(page, W, H, 1, marks) == 0, "light marks are isolated");
    found = marks ? findTextPieces(marks, W, H, &count) : NULL;
    EXPECT(found && count == 1 && found[0].box.x0 == 100 && found[0].box.y0 == 150 && found[0].box.y1 == 161,
           "light text on a picture is found, the sky is not");
    free(found);
    free(marks);

    TextPiece shuffled[3] = { { { 60, 10, 90, 20 }, 0, 0 }, { { 10, 40, 90, 50 }, 1, 0 }, { { 10, 10, 40, 20 }, 2, 0 } };
    EXPECT(orderPieces(shuffled, 3, W, H) == 0 && shuffled[0].id == 2 && shuffled[1].id == 0 && shuffled[2].id == 1 &&
           shuffled[0].line == shuffled[1].line && shuffled[1].line != shuffled[2].line, "pieces are put in reading order");

    unsigned seed = 7;
    for (int i = 0; i < W * H; i++) { seed = seed * 1103515245u + 12345u; page[i] = (unsigned char)(seed >> 16); }
    EXPECT(flattenBackgrounds(page, W, H) == -1, "an image without plain backgrounds is left alone");
    memset(page, 200, W * H);
    EXPECT(flattenBackgrounds(page, W, H) == 0, "an empty page is flattened");
    found = findTextPieces(page, W, H, &count);
    EXPECT(found && count == 0, "an empty page has no text");
    free(found);
    free(page);
    return g_failed;
}

// ============================================================
//  18. Photographed pages
// ============================================================

// Darkness of a made-up sheet at (x, y): two rows of letters, one standing on a rule, and a border
static int sheetInk(float x, float y, int ruled) {
    int column = (int)floorf(x / 16.0f);
    float inLetter = x - 16.0f * (float)column;
    int row = (y >= 150 && y < 172) || (y >= 250 && y < 272);
    if (row && column >= 10 && column < 30 && inLetter >= 3 && inLetter < 7) return 1;
    // A foot, so that letters are not mistaken for upright rules
    if (((y >= 168 && y < 172) || (y >= 268 && y < 272)) && column >= 10 && column < 30 && inLetter >= 3 && inLetter < 12) return 1;
    if (!ruled) return 0;
    return (x >= 90 && x < 560 && ((y >= 172 && y < 174) || (y >= 320 && y < 322) || (y >= 90 && y < 92))) ||
           (y >= 90 && y < 322 && ((x >= 90 && x < 92) || (x >= 558 && x < 560)));
}

// Photographs the sheet turned by `slope`, on a dark table, with light fading to the right
static RawImage photographSheet(float slope, int ruled) {
    enum { W = 660, H = 420 };
    static unsigned char rgb[3 * W * H];
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float u = (float)(x - W / 2) + slope * (float)(y - H / 2) + W / 2, v = (float)(y - H / 2) - slope * (float)(x - W / 2) + H / 2;
            float light = 1.0f - 0.4f * (float)x / W;
            unsigned char *p = rgb + 3 * (y * W + x);
            if (u < 40 || u > 620 || v < 40 || v > 380) { p[0] = 110; p[1] = 70; p[2] = 30; continue; }
            p[0] = p[1] = p[2] = (unsigned char)((sheetInk(u, v, ruled) ? 60 : 225) * light);
        }
    return (RawImage){ .width = W, .height = H, .channels = 3, .data = rgb };
}

int testPhotographedPage(void) {
    suiteBegin("Photographed pages");
    for (int turned = 0; turned < 2; turned++) {
        RawImage img = photographSheet(turned ? 0.06f : 0.0f, 1);
        Page page;
        int ok = pageFromPhoto(&img, 0, &page) == 0, count = 0;
        EXPECT(ok, turned ? "a turned sheet is read" : "a sheet is read");
        if (!ok) continue;
        PageText *texts = pageFindText(&page, &count);
        EXPECT(texts && count == 2, "two lines of text; table, border and rules are gone");
        if (texts && count == 2) {
            EXPECT(texts[0].row == 0 && texts[1].row == 1, "lines come in reading order");
            EXPECT(texts[1].box.y1 - texts[1].box.y0 < 27, "the page was straightened");
            int width = texts[0].box.x1 - texts[0].box.x0;
            EXPECT(width > 290 && width < 330 && texts[0].box.y1 - texts[0].box.y0 >= 20, "letters standing on a rule stay whole");
            // The upper left corner of the second line is at (163, 250) on the sheet
            float slope = turned ? 0.06f : 0.0f, u = 163.0f - 330.0f, v = 250.0f - 210.0f, x, y;
            pageToPhoto(&page, (float)texts[1].box.x0, texts[1].top - texts[1].slope + texts[1].bend, &x, &y);
            EXPECT(fabsf(x - (330.0f + (u - slope * v) / (1 + slope * slope))) < 4.0f && fabsf(y - (210.0f + (v + slope * u) / (1 + slope * slope))) < 4.0f,
                   "a place on the page is found again on the photograph");
        }
        pageTextFree(texts, count);
        pageFree(&page);
    }

    // Nothing printed to go by: the letters themselves show the slope
    RawImage img = photographSheet(0.06f, 0);
    Page page;
    int count = 0;
    if (pageFromPhoto(&img, 0, &page) == 0) {
        PageText *texts = pageFindText(&page, &count);
        EXPECT(texts && count == 2, "without rules: two lines of text");
        if (texts && count == 2) {
            int top = texts[0].height, bottom = -1;
            for (int i = 0; i < texts[0].width * texts[0].height; i++)
                if (texts[0].gray[i] < 128) { int y = i / texts[0].width; if (y < top) top = y; bottom = y; }
            EXPECT(bottom - top < 27, "without rules: each line is levelled by its letters");
        }
        pageTextFree(texts, count);
        pageFree(&page);
    }

    // A pale comma under the last letter of the first line, and a dot as dark as ink over the first
    img = photographSheet(0.0f, 0);
    for (int y = 0; y < 5; y++)
        for (int x = 0; x < 4; x++)
            for (int c = 0; c < 3; c++) {
                img.data[3 * ((174 + y) * img.width + 480 + x) + c] = (unsigned char)(img.data[3 * ((174 + y) * img.width + 480 + x) + c] * 0.88f);
                img.data[3 * ((143 + y) * img.width + 163 + x) + c] = 40;
            }
    if (pageFromPhoto(&img, 0, &page) == 0) {
        PageText *texts = pageFindText(&page, &count);
        int first = 1000, last = 0;
        for (int i = 0; texts && count == 2 && i < texts[0].width * texts[0].height; i++)
            if (texts[0].gray[i] < 240) { int y = i / texts[0].width; if (y < first) first = y; if (y > last) last = y; }
        EXPECT(last - first >= 32, "pale commas and loose dots stay with their line");
        pageTextFree(texts, count);
        pageFree(&page);
    }

    // The tops of a row of letters like z and n line up as a rule does, but are no rule
    img = photographSheet(0.0f, 0);
    for (int letter = 0; letter < 16; letter++)
        for (int y = 0; y < 14; y++)
            for (int x = 0; x < 14; x++)
                if (y < 2 || (letter % 4 && (x < 3 || x > 10)) || (letter % 4 == 0 && y > 11))
                    for (int c = 0; c < 3; c++) img.data[3 * ((200 + y) * img.width + 165 + letter * 18 + x) + c] = 40;
    if (pageFromPhoto(&img, 0, &page) == 0) {
        int tops = 0;
        for (int x = 0; x < 16 * 18 && x + 165 < page.width; x++) {
            float px, py;
            int inked = 0;
            for (int y = 0; y < page.height; y++) {
                if (page.gray[y * page.width + x + 165] >= 128) continue;
                pageToPhoto(&page, (float)(x + 165), (float)y, &px, &py);
                inked |= py > 198.0f && py < 203.0f;
            }
            tops += inked;
        }
        EXPECT(tops > 200, "the tops of a row of letters are not erased as a rule");
        pageFree(&page);
    }

    // A second line so close to the first that tails of letters touch it
    img = photographSheet(0.0f, 0);
    for (int y = 172; y < 200; y++)
        for (int x = 160; x < 480; x++) {
            int inLetter = x % 16, beside = (x + 8) % 16;   // letters are not one under the other, as in a table
            int tail = y < 178 && (x / 16) % 5 == 2 && inLetter >= 3 && inLetter < (y < 176 ? 7 : 13);
            int letter = y >= 178 && beside >= 3 && beside < (y < 196 ? 7 : 12);
            for (int c = 0; c < 3 && (tail || letter); c++) img.data[3 * (y * img.width + x) + c] = 40;
        }
    if (pageFromPhoto(&img, 0, &page) == 0) {
        PageText *texts = pageFindText(&page, &count);
        EXPECT(texts && count == 3 && texts[0].box.y1 < texts[1].box.y0 + 8 && texts[1].box.x1 - texts[1].box.x0 > 290,
               "lines that touch are parted");
        pageTextFree(texts, count);
        pageFree(&page);
    }

    // A deep shadow over the left half is not table
    img = photographSheet(0.0f, 0);
    for (int y = 0; y < img.height; y++)
        for (int x = 0; x < 300; x++)
            for (int c = 0; c < 3; c++) img.data[3 * (y * img.width + x) + c] = img.data[3 * (y * img.width + x) + c] * 2 / 5;
    if (pageFromPhoto(&img, 0, &page) == 0) {
        PageText *texts = pageFindText(&page, &count);
        int left = page.width, right = 0;
        for (int i = 0; i < count; i++) { if (texts[i].box.x0 < left) left = texts[i].box.x0; if (texts[i].box.x1 > right) right = texts[i].box.x1; }
        EXPECT(count >= 2 && right - left > 290, "text in the shadow is kept");
        pageTextFree(texts, count);
        pageFree(&page);
    }

    char word[] = "a";
    float sure[] = { 1.0f };
    GlyphBox part = { 1, 2, 30, 14 };
    TextEdges edges = { .x = { 1 }, .top = { 2 }, .lowerX = { 3 }, .bottom = { 14 } };
    TextLine line = { word, sure, part, &part, 1, &edges };
    char *json = textLinesToJson(&line, 1, 40, 20);
    EXPECT(json && strstr(json, "\"parts\": [[1, 2, 30, 13]], \"edges\": [[[1, 2, 3, 14], [0, 0, 0, 0],") && strstr(json, "[0, 0, 0, 0]]]}\n]}"), "edges of text on a photograph as JSON");
    free(json);
    for (int n = 0; n < EDGE_POINTS; n++) edges.x[n] = edges.top[n] = edges.lowerX[n] = edges.bottom[n] = -1e38f;
    json = textLinesToJson(&line, 1, 40, 20);
    EXPECT(json && strlen(json) > EDGE_POINTS * 4 * 39 && strstr(json, "]]]}\n]}"), "numbers of any length fit in the JSON");
    free(json);

    unsigned char blank[3 * 20 * 20];
    memset(blank, 240, sizeof(blank));
    RawImage empty = { .width = 20, .height = 20, .channels = 3, .data = blank };
    int ok = pageFromPhoto(&empty, 0, &page) == 0;
    PageText *none = ok ? pageFindText(&page, &count) : NULL;
    EXPECT(ok && none && count == 0, "an empty sheet has no text");
    pageTextFree(none, count);
    if (ok) pageFree(&page);
    return g_failed;
}

// ============================================================
//  Entry point
// ============================================================

int runAllTests(void) {
    g_passed = 0;
    g_failed = 0;

    testArena();
    testTensor();
    testGrad();
    testShuffle();
    testModel();
    testModelInterface();
    testCNNModel();
    testCNNInterface();
    testImagePreprocess();
    testDatasetSplit();
    testTrainingCheckpoint();
    testGradientCheck();
    testLayers();
    testOptimizers();
    testModelFile();
    testLineLayout();
    testContrast();
    testScreenText();
    testWordContext();
    testCtc();
    testLineLayers();
    testTextEncoding();
    testLookalikes();
    testWords();
    testLanguage();
    testLoneShapes();
    testLineImages();
    testTrainLines();
    testFadedSheets();
    testScreenPieces();
    testPhotographedPage();
    testReadLines();

    printf("\n========================================\n");
    printf("  Results: %d passed, %d failed\n", g_passed, g_failed);
    printf("========================================\n\n");

    return g_failed;
}

int main(void) {
    int failures = runAllTests();
    return failures > 0 ? 1 : 0;
}