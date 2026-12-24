/**
 * @file
 * @brief Settles lookalikes such as l/I/1 and O/0 with the rest of the word.
 */
#include "../../headers/image/WordContext.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/**
 * @var SMALL
 * Small letters, and anything else
 * @var CAPITAL
 * Capitals
 * @var DIGIT
 * Digits
 * @var KINDS
 * How many kinds there are
 */
/** Kinds of character, for the tables below. */
enum { SMALL, CAPITAL, DIGIT, KINDS };

/**
 * Share of words that begin with each kind. Rough shares in English text; only their order of magnitude
 * matters.
 */
static const float FIRST[KINDS] = { 0.60f, 0.32f, 0.08f };
/** Share of each kind after the one before it, inside a word: [previous][next]. */
static const float NEXT[KINDS][KINDS] = {
    { 0.970f, 0.020f, 0.010f },
    { 0.550f, 0.430f, 0.020f },
    { 0.050f, 0.050f, 0.900f },
};

/** Kind of a character. */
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

/** Whether a Windows-1252 character is a capital, with or without accent. */
static int isCapital(char c) {
    unsigned char u = (unsigned char)c;
    return (u >= 'A' && u <= 'Z') || (u >= 0xC0 && u <= 0xDE && u != 0xD7);
}

/** Whether a Windows-1252 character is a small letter, with or without accent. */
static int isSmall(char c) {
    unsigned char u = (unsigned char)c;
    return (u >= 'a' && u <= 'z') || (u >= 0xDF && u != 0xF7);
}

/** Whether a character is drawn as a bar: I, l or |. */
static int isBar(char c) { return c == 'I' || c == 'l' || c == '|'; }

void fixLookalikes(char *text) {
    for (int start = 0; text[start]; ) {
        if (!isCapital(text[start]) && !isSmall(text[start]) && text[start] != '|') { start++; continue; }
        int end = start, bars = 0, capitals = 0, small = 0;
        for (; isCapital(text[end]) || isSmall(text[end]) || text[end] == '|'; end++) {
            bars += isBar(text[end]);
            capitals += isCapital(text[end]) && !isBar(text[end]);
            small += isSmall(text[end]) && !isBar(text[end]);
        }
        int length = end - start, contracted = start > 0 && text[start - 1] == '\'', pipes = 0;
        for (int i = start; i < end; i++) pipes += text[i] == '|';
        if (length == 1 && text[start] == 'l' && (start == 0 || text[start - 1] == ' ') && text[end] != '\'') {
            text[start] = '1';   // no word is a lone l, but "-l" is an option and "l'eau" is French
        } else if (bars == length) {
            // Roman numerals, but not the end of "we'll", nor the "||" of programs
            if (length > 1 && length < 4 && !contracted && pipes < length)
                for (int i = start; i < end; i++) text[i] = 'I';
        } else if (small == 0 && capitals > 1) {
            for (int i = start; i < end; i++) if (isBar(text[i])) text[i] = 'I';
        } else if (capitals == 0 && pipes > 0) {
            for (int i = start; i < end; i++) if (text[i] == '|') text[i] = 'l';
        }
        start = end;
    }
}
