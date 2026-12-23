#include "../../headers/image/WordContext.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { SMALL, CAPITAL, DIGIT, KINDS };

// Rough shares in English text; only their order of magnitude matters
static const float FIRST[KINDS] = { 0.60f, 0.32f, 0.08f };
static const float NEXT[KINDS][KINDS] = {   // [previous][next]
    { 0.970f, 0.020f, 0.010f },
    { 0.550f, 0.430f, 0.020f },
    { 0.050f, 0.050f, 0.900f },
};

static int kindOf(char c) {
    return c >= '0' && c <= '9' ? DIGIT : c >= 'A' && c <= 'Z' ? CAPITAL : SMALL;
}

void wordContextRescore(float *probs, const unsigned char *starts, int n, const char *charMap) {
    int classes = (int)strlen(charMap);
    int present[KINDS] = {0};
    for (int c = 0; c < classes; c++) present[kindOf(charMap[c])] = 1;
    if (n < 1 || present[SMALL] + present[CAPITAL] + present[DIGIT] < 2) return;

    float *score = malloc((size_t)n * KINDS * sizeof(float));
    int *from = malloc((size_t)n * KINDS * sizeof(int));
    if (!score || !from) { free(score); free(from); return; }

    // Most likely sequence of kinds (Viterbi), given the best character of each kind
    for (int i = 0; i < n; i++) {
        float best[KINDS] = { 1e-9f, 1e-9f, 1e-9f };
        for (int c = 0; c < classes; c++) {
            int kind = kindOf(charMap[c]);
            best[kind] = fmaxf(best[kind], probs[i * classes + c]);
        }
        for (int k = 0; k < KINDS; k++) {
            int previous = 0;
            float reach = 0.0f;
            if (i > 0) {
                reach = -INFINITY;
                for (int p = 0; p < KINDS; p++) {
                    float s = score[(i - 1) * KINDS + p] + (starts[i] ? 0.0f : logf(NEXT[p][k]));
                    if (s > reach) { reach = s; previous = p; }
                }
            }
            if (i == 0 || starts[i]) reach += logf(FIRST[k]);
            score[i * KINDS + k] = reach + logf(best[k]);
            from[i * KINDS + k] = previous;
        }
    }

    int kind = 0;
    for (int k = 1; k < KINDS; k++) if (score[(n - 1) * KINDS + k] > score[(n - 1) * KINDS + kind]) kind = k;
    for (int i = n - 1; i >= 0; i--) {
        float *row = probs + i * classes, inKind = 0.0f;
        for (int c = 0; c < classes; c++) if (kindOf(charMap[c]) == kind) inKind += row[c];
        if (inKind > 0.0f)
            for (int c = 0; c < classes; c++) row[c] = kindOf(charMap[c]) == kind ? row[c] / inKind : 0.0f;
        kind = from[i * KINDS + kind];
    }
    free(score);
    free(from);
}
