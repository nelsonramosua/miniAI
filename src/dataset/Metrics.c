#include "../../headers/dataset/Metrics.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WORST_SHOWN 8

int metricsEvaluate(BaseModel *model, Dataset *ds, Arena *scratch, Metrics *out) {
    int n = ds->outputSize;
    *out = (Metrics){ .classes = n };
    out->confusion = calloc((size_t)n * (size_t)n, sizeof(int));
    if (!out->confusion) { fprintf(stderr, "Error: Could not allocate confusion matrix\n"); return -1; }

    int count = datasetGetNumSamples(ds);
    for (int i = 0; i < count; i++) {
        float *sample = datasetGetSample(ds, i);
        int label = datasetGetLabel(ds, i);
        if (!sample || label < 0) continue;

        arenaReset(scratch);
        Tensor *input = tensorAlloc(scratch, ds->inputSize, 1);
        if (!input) { metricsFree(out); return -1; }
        memcpy(input->data, sample, (size_t)ds->inputSize * sizeof(float));

        int guess = modelPredict(model, input, scratch, NULL);
        if (guess < 0) { metricsFree(out); return -1; }

        out->confusion[label * n + guess]++;
        out->total++;
        out->exact += guess == label;
        out->ignoreCase += tolower((unsigned char)ds->charMap[guess]) == tolower((unsigned char)ds->charMap[label]);
    }
    return 0;
}

float metricsExactPct(const Metrics *m)      { return m->total ? 100.0f * m->exact / m->total : 0.0f; }
float metricsIgnoreCasePct(const Metrics *m) { return m->total ? 100.0f * m->ignoreCase / m->total : 0.0f; }

void metricsPrint(const Metrics *m, const char *charMap, const char *title) {
    int n = m->classes;
    printf("\n--- %s ---\n", title);
    printf("Accuracy: %d/%d (%.2f%%)\n", m->exact, m->total, metricsExactPct(m));
    printf("Ignoring case: %.2f%%\n", metricsIgnoreCasePct(m));
    if (m->exact == m->total) return;

    char *shown = calloc((size_t)n * (size_t)n, 1);
    if (!shown) return;

    printf("Weakest characters:");
    for (int k = 0; k < WORST_SHOWN; k++) {
        int worst = -1;
        float worstAcc = 1.0f;
        for (int c = 0; c < n; c++) {
            int total = 0;
            for (int j = 0; j < n; j++) total += m->confusion[c * n + j];
            if (!total || shown[c]) continue;
            float acc = (float)m->confusion[c * n + c] / total;
            if (acc < worstAcc) { worstAcc = acc; worst = c; }
        }
        if (worst < 0) break;
        shown[worst] = 1;
        printf("  %c %.0f%%", charMap[worst], worstAcc * 100);
    }

    memset(shown, 0, (size_t)n * (size_t)n);
    printf("\nTop confusions (real->read):");
    for (int k = 0; k < WORST_SHOWN; k++) {
        int best = -1;
        for (int i = 0; i < n * n; i++) {
            if (i / n == i % n || shown[i] || m->confusion[i] == 0) continue;
            if (best < 0 || m->confusion[i] > m->confusion[best]) best = i;
        }
        if (best < 0) break;
        shown[best] = 1;
        printf("  %c->%c x%d", charMap[best / n], charMap[best % n], m->confusion[best]);
    }
    printf("\n");
    free(shown);
}

void metricsFree(Metrics *m) {
    free(m->confusion);
    m->confusion = NULL;
}

int editDistance(const char *a, const char *b, int ignoreCase) {
    size_t la = strlen(a), lb = strlen(b);
    int *row = malloc((lb + 1) * sizeof(int));
    if (!row) return -1;
    for (size_t j = 0; j <= lb; j++) row[j] = (int)j;

    for (size_t i = 1; i <= la; i++) {
        int diagonal = row[0];
        row[0] = (int)i;
        for (size_t j = 1; j <= lb; j++) {
            int ca = (unsigned char)a[i - 1], cb = (unsigned char)b[j - 1];
            if (ignoreCase) { ca = tolower(ca); cb = tolower(cb); }
            int best = diagonal + (ca != cb);
            if (row[j] + 1 < best) best = row[j] + 1;
            if (row[j - 1] + 1 < best) best = row[j - 1] + 1;
            diagonal = row[j];
            row[j] = best;
        }
    }
    int distance = row[lb];
    free(row);
    return distance;
}

char* recognizeSequence(BaseModel *model, CharSequence *seq, const char *charMap,
                        Arena *scratch, float *confidences) {
    char *text = malloc((size_t)seq->count + 1);
    if (!text) return NULL;

    for (int i = 0; i < seq->count; i++) {
        float conf = 0.0f;
        if (charSequenceIsSpace(seq, i)) {
            text[i] = ' ';
        } else if (charSequenceIsNewline(seq, i)) {
            text[i] = '\n';
        } else {
            arenaReset(scratch);
            Tensor *input = tensorAlloc(scratch, model->inputSize, 1);
            if (!input) { free(text); return NULL; }
            memcpy(input->data, seq->chars[i], (size_t)model->inputSize * sizeof(float));
            int guess = modelPredict(model, input, scratch, &conf);
            if (guess < 0) { free(text); return NULL; }
            text[i] = charMap[guess];
        }
        if (confidences) confidences[i] = conf;
    }
    text[seq->count] = '\0';
    return text;
}
