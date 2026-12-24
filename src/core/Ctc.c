/**
 * @file
 * @brief CTC loss and reading.
 *
 * In ctcLoss() the path runs over states blank, text[0], blank, text[1], ..., blank. `ahead` holds, per
 * column and state, the probability of getting there; `rest` the probability of finishing from there. Both
 * are rescaled in every column, otherwise they vanish on long lines.
 */
#include "../../headers/core/Ctc.h"
#include <math.h>
#include <stddef.h>

/**
 * Probabilities of one column's classes. Never quite 0, so logarithms of them are safe.
 * @param scores  Scores [classes x columns].
 * @param classes,columns  Shape of the scores.
 * @param t  Column.
 * @param[out] probs  One probability per class.
 */
static void softmaxColumn(const float *scores, int classes, int columns, int t, double *probs) {
    float top = scores[t];
    double sum = 0.0;
    for (int c = 1; c < classes; c++) if (scores[c * columns + t] > top) top = scores[c * columns + t];
    for (int c = 0; c < classes; c++) sum += probs[c] = exp((double)(scores[c * columns + t] - top));
    for (int c = 0; c < classes; c++) probs[c] = probs[c] / sum + 1e-30;
}

/**
 * @def LABEL
 * Class at a state of the path in ctcLoss(). Only defined inside it.
 *
 * @def CAN_SKIP
 * Whether the state before this one may be left out in ctcLoss(): a blank between two different characters.
 * Only defined inside it.
 */
float ctcLoss(const float *scores, int classes, int columns, const int *text, int length,
              float *grad, Arena *scratch) {
    int states = 2 * length + 1, blank = classes - 1, needed = length;
    for (int i = 1; i < length; i++) needed += text[i] == text[i - 1];
    if (columns < 1 || needed > columns) return -1.0f;

    size_t start = scratch->used, cells = (size_t)columns * (size_t)states;
    double *probs = arenaAlloc(scratch, (size_t)columns * (size_t)classes * sizeof(double));
    double *ahead = arenaAlloc(scratch, cells * sizeof(double));
    double *rest = arenaAlloc(scratch, (size_t)states * sizeof(double));
    double *next = arenaAlloc(scratch, (size_t)states * sizeof(double));
    if (!probs || !ahead || !rest || !next) { scratch->used = start; return -2.0f; }

    #define LABEL(s) ((s) % 2 ? text[(s) / 2] : blank)
    // A blank may be skipped between two different characters
    #define CAN_SKIP(s) ((s) >= 2 && (s) % 2 && text[(s) / 2] != text[(s) / 2 - 1])

    double loss = 0.0;
    for (int t = 0; t < columns; t++) {
        double *p = probs + (ptrdiff_t)t * classes, *now = ahead + (ptrdiff_t)t * states, sum = 0.0;
        softmaxColumn(scores, classes, columns, t, p);
        for (int s = 0; s < states; s++) {
            double reach = 0.0;
            if (t == 0) reach = s < 2 ? 1.0 : 0.0;
            else {
                const double *before = now - states;
                reach = before[s];
                if (s >= 1) reach += before[s - 1];
                if (CAN_SKIP(s)) reach += before[s - 2];
            }
            sum += now[s] = reach * p[LABEL(s)];
        }
        // States too far behind to finish in time do not count
        if (sum <= 0.0) { scratch->used = start; return -1.0f; }
        for (int s = 0; s < states; s++) now[s] /= sum;
        loss -= log(sum);
    }
    const double *last = ahead + cells - states;
    double finished = last[states - 1] + (states > 1 ? last[states - 2] : 0.0);
    if (finished <= 0.0) { scratch->used = start; return -1.0f; }
    loss -= log(finished);

    for (int s = 0; s < states; s++) rest[s] = s >= states - 2 ? 1.0 : 0.0;
    for (int t = columns - 1; t >= 0; t--) {
        const double *p = probs + (ptrdiff_t)t * classes, *now = ahead + (ptrdiff_t)t * states;
        double total = 0.0;
        for (int s = 0; s < states; s++) total += now[s] * rest[s];
        for (int c = 0; c < classes; c++) grad[c * columns + t] = (float)p[c];
        if (total > 0.0)
            for (int s = 0; s < states; s++) grad[LABEL(s) * columns + t] -= (float)(now[s] * rest[s] / total);

        double sum = 0.0;
        for (int s = 0; s < states; s++) {
            next[s] = rest[s] * p[LABEL(s)];
            if (s + 1 < states) next[s] += rest[s + 1] * p[LABEL(s + 1)];
            if (s + 2 < states && CAN_SKIP(s + 2)) next[s] += rest[s + 2] * p[LABEL(s + 2)];
            sum += next[s];
        }
        for (int s = 0; s < states; s++) rest[s] = next[s] / sum;
    }
    #undef LABEL
    #undef CAN_SKIP
    scratch->used = start;
    return (float)loss;
}

int ctcRead(const float *scores, int classes, int columns, int *text, float *confidence) {
    int length = 0, previous = classes - 1;
    for (int t = 0; t < columns; t++) {
        int best = 0;
        for (int c = 1; c < classes; c++) if (scores[c * columns + t] > scores[best * columns + t]) best = c;
        if (best != classes - 1) {
            double sum = 0.0;
            if (confidence)
                for (int c = 0; c < classes; c++) sum += exp((double)(scores[c * columns + t] - scores[best * columns + t]));
            if (best != previous) {
                text[length] = best;
                if (confidence) confidence[length] = (float)(1.0 / sum);
                length++;
            } else if (confidence && (float)(1.0 / sum) > confidence[length - 1]) {
                confidence[length - 1] = (float)(1.0 / sum);
            }
        }
        previous = best;
    }
    return length;
}
