#ifndef METRICS_H
#define METRICS_H

#include "Dataset.h"
#include "../core/ModelInterface.h"

// Accuracy over every sample of a dataset
typedef struct {
    int classes;
    int total;
    int exact;         // predicted the right character
    int ignoreCase;    // right letter, possibly the wrong case
    int *confusion;    // classes x classes, [label * classes + prediction]
} Metrics;

// Returns 0 on success. Call metricsFree() afterwards.
int metricsEvaluate(BaseModel *model, Dataset *ds, Arena *scratch, Metrics *out);
float metricsExactPct(const Metrics *m);
float metricsIgnoreCasePct(const Metrics *m);
void metricsPrint(const Metrics *m, const char *charMap, const char *title);
void metricsFree(Metrics *m);

// Levenshtein distance; ignoreCase compares letters case-insensitively. -1 on allocation failure.
int editDistance(const char *a, const char *b, int ignoreCase);

// Reads a segmented phrase. Returns a malloc'd string, one char per token.
// confidences may be NULL, otherwise it needs seq->count entries (0 for spaces and newlines).
char* recognizeSequence(BaseModel *model, CharSequence *seq, const char *charMap,
                        Arena *scratch, float *confidences);

#endif // METRICS_H
