/**
 * @file
 * @brief Accuracy, confusions and edit distance, and the reading of segmented phrases.
 */
#ifndef METRICS_H
#define METRICS_H

#include "Dataset.h"
#include "../core/ModelInterface.h"

/** Accuracy over every sample of a dataset. */
typedef struct {
    int classes;       ///< Number of classes
    int total;         ///< Samples measured
    int exact;         ///< Predicted the right character
    int ignoreCase;    ///< Right letter, possibly the wrong case
    int *confusion;    ///< classes x classes, [label * classes + prediction]
} Metrics;

/**
 * Runs a model over every labelled sample of a dataset.
 * @param model  Model.
 * @param ds  Dataset.
 * @param scratch  Working memory; reset for each sample.
 * @param[out] out  Counts. Call metricsFree() afterwards.
 * @return 0 on success, -1 on failure; then there is nothing to free.
 */
int metricsEvaluate(BaseModel *model, Dataset *ds, Arena *scratch, Metrics *out);
/** Share of samples with the right character, in percent. 0 if there are no samples. */
float metricsExactPct(const Metrics *m);
/** The same as metricsExactPct() if upper and lower case count as equal. */
float metricsIgnoreCasePct(const Metrics *m);
/**
 * Prints the accuracy, the weakest characters and the most common confusions.
 * @param m  Counts.
 * @param charMap  Character of each class.
 * @param title  Heading.
 */
void metricsPrint(const Metrics *m, const char *charMap, const char *title);
/** Frees the confusion matrix, not `m` itself. */
void metricsFree(Metrics *m);

/**
 * Levenshtein distance; ignoreCase compares letters case-insensitively.
 * @param a,b  Texts, one byte per character (Windows-1252).
 * @param ignoreCase  1 to ignore case.
 * @return Characters to insert, remove or replace, or -1 on allocation failure.
 */
int editDistance(const char *a, const char *b, int ignoreCase);

/**
 * Reads a segmented phrase. The heights of the letters (LineLayout.h) and the rest of each word
 * (WordContext.h) settle lookalikes.
 * @param model  Network that reads letters.
 * @param seq  Phrase from segmentPhrase().
 * @param charMap  Character of each class.
 * @param scratch  Working memory; reset for each character.
 * @param[out] confidences  May be NULL, otherwise it needs seq->count entries (0 for spaces and newlines).
 * @return A malloc'd string, one char per token, or NULL on failure.
 */
char* recognizeSequence(BaseModel *model, CharSequence *seq, const char *charMap,
                        Arena *scratch, float *confidences);

#endif // METRICS_H
