// Memory, matrices and activation functions

#include "../../headers/tests/Tests.h"
#include "../../headers/tests/TestFramework.h"
#include "../../headers/core/Arena.h"
#include "../../headers/core/Tensor.h"
#include "../../headers/core/Grad.h"
#include "../../headers/core/ModelInterface.h"
#include "../../headers/utils/Utils.h"
#include <math.h>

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
    xmean /= (float)total;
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
