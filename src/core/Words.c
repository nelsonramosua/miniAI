/**
 * @file
 * @brief Known words, kept as hashes, and the repair of words that are not among them.
 */
#include "../../headers/core/Words.h"
#include "../../headers/utils/TextEncoding.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/** A digit in a word may be any letter if it is less sure than this. */
#define DOUBT 0.97f         ///< a digit in a word may be any letter if it is less sure than this
#define WORD_BONUS 5.0f     ///< how much worse (log) a listed word may fit the image
#define LENGTH_BONUS 1.0f   ///< more of it per letter beyond FREE_LENGTH: long words have few neighbours
/** Letters of a word that give no LENGTH_BONUS. */
#define FREE_LENGTH 5
#define EDIT_PENALTY 1.0f   ///< less of it for the second letter changed
#define SHORTEST 4          ///< Least letters of a word to repair; shorter words have too many neighbours
#define LONGEST 24          ///< Most letters of a word to repair
#define NEAR 60             ///< spellings kept for a second change
#define NEVER (-1e9f)       ///< Stands for the logarithm of 0

/**
 * @var Spelling::word
 * One byte per character, without a zero at the end
 * @var Spelling::length
 * Characters
 * @var Spelling::score
 * Log probability from fit()
 */
/** A spelling tried for a word. */
typedef struct { char word[LONGEST + 4]; int length; float score; } Spelling;

static uint64_t *g_words;   ///< Hashes of the words: open addressing; 0 is empty. NULL without a list
static size_t g_mask;       ///< Size of the table - 1

/** Whether a Windows-1252 character is a capital, with or without accent. */
static int isUpper(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 0xC0 && c <= 0xDE && c != 0xD7); }
/** Whether a Windows-1252 character is a letter. */
static int isLetter(unsigned char c) { return isUpper(c) || (c >= 'a' && c <= 'z') || (c >= 0xDF && c != 0xF7); }

/** Whether a character is a digit. */
static int isDigit(unsigned char c) { return c >= '0' && c <= '9'; }

/** Hash of a word (FNV-1a), the same for capitals and small letters. Never 0. */
static uint64_t hashWord(const char *word, int length) {
    uint64_t h = 1469598103934665603ULL;   // FNV-1a
    for (int i = 0; i < length; i++) {
        unsigned char c = (unsigned char)word[i];
        h = (h ^ (isUpper(c) ? c + 32u : c)) * 1099511628211ULL;
    }
    return h ? h : 1;
}

void wordsFree(void) {
    free(g_words);
    g_words = NULL;
}

int wordsLoad(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char line[256];
    size_t lines = 0, size = 1024;
    while (fgets(line, sizeof(line), f)) lines++;
    while (size < lines * 2) size *= 2;
    uint64_t *table = calloc(size, sizeof(uint64_t));
    int count = 0;
    rewind(f);
    while (table && fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = '\0';
        char *word = textFromUtf8(line);
        int length = word ? (int)strlen(word) : 0;
        if (length > 0 && (size_t)count < size / 2) {
            uint64_t h = hashWord(word, length);
            size_t i = h & (size - 1);
            while (table[i] && table[i] != h) i = (i + 1) & (size - 1);
            count += table[i] == 0;
            table[i] = h;
        }
        free(word);
    }
    fclose(f);
    if (!table) return -1;
    wordsFree();
    g_words = table;
    g_mask = size - 1;
    return count;
}

void wordsLoadBeside(const char *modelPath) {
    char *path = pathBeside(modelPath, "words.txt");
    if (path) wordsLoad(path);
    free(path);
}

int wordsKnow(const char *word, int length) {
    if (!g_words) return 0;
    uint64_t h = hashWord(word, length);
    for (size_t i = h & g_mask; g_words[i]; i = (i + 1) & g_mask) if (g_words[i] == h) return 1;
    return 0;
}

/** Logarithm of the sum of two numbers given by their logarithms. */
static float addLogs(float a, float b) {
    return a > b ? a + log1pf(expf(b - a)) : b + log1pf(expf(a - b));
}

/**
 * The log probability of all ways in which columns from..to-1 spell a word.
 * @param logs  Log probabilities [classes x columns].
 * @param classOf  Class of each character.
 * @param blank  Class of the blank.
 * @param columns  Columns of `logs`.
 * @param from,to  Columns to spell it in.
 * @param word,length  The word, at most LONGEST + 4 characters.
 * @return The log probability, very low if the word does not fit in the columns.
 */
static float fit(const float *logs, const int *classOf, int blank, int columns, int from, int to, const char *word, int length) {
    float now[2 * (LONGEST + 4) + 1], next[2 * (LONGEST + 4) + 1];
    int states = 2 * length + 1;   // blanks at even places, letters between them
    for (int s = 0; s < states; s++) now[s] = NEVER;
    for (int c = from; c < to; c++) {
        for (int s = 0; s < states; s++) {
            int class = s % 2 ? classOf[(unsigned char)word[s / 2]] : blank;
            float sum = c == from ? (s < 2 ? 0.0f : NEVER) : now[s];
            if (c > from && s > 0) sum = addLogs(sum, now[s - 1]);
            if (c > from && s % 2 && s > 1 && word[s / 2] != word[s / 2 - 1]) sum = addLogs(sum, now[s - 2]);
            next[s] = sum + logs[(ptrdiff_t)class * columns + c];
        }
        memcpy(now, next, (size_t)states * sizeof(float));
    }
    return addLogs(now[states - 1], now[states - 2]);
}

/**
 * Whether a word has a capital I between small letters. The list ignores case, so it cannot tell that poInts
 * is points.
 */
static int hasStrayCapital(const char *word, int length) {
    for (int i = 1; i + 1 < length; i++) {
        unsigned char before = (unsigned char)word[i - 1], after = (unsigned char)word[i + 1];
        if (word[i] == 'I' && isLetter(before) && !isUpper(before) && isLetter(after) && !isUpper(after)) return 1;
    }
    return 0;
}

/**
 * Puts the best listed word near `word` in `best`. It tries all changes of one letter and, from the NEAR best
 * of these, a second one.
 * @param logs  Log probabilities [classes x columns].
 * @param model  Gives the character of each class.
 * @param classOf  Class of each character.
 * @param columns  Columns of `logs`.
 * @param from,to  Columns of the word, from..to-1.
 * @param word,length  The word as read, SHORTEST to LONGEST characters.
 * @param[out] best  The listed word, or `word` itself if none is good enough; needs LONGEST + 4 bytes and
 *     gets no zero at its end.
 * @return Its length.
 */
static int nearestWord(const float *logs, const BaseModel *model, const int *classOf, int columns, int from, int to,
                       const char *word, int length, char *best) {
    enum { REPLACE, REMOVE, INSERT };
    int blank = model->outputSize - 1, bestLength = length, kept = 1;
    int capitals = isUpper((unsigned char)word[isDigit((unsigned char)word[1]) ? 2 : 1]);
    int capital = isUpper((unsigned char)word[0]), either = isDigit((unsigned char)word[0]);   // 1 may be I or l
    float top = fit(logs, classOf, blank, columns, from, to, word, length);
    float bonus = WORD_BONUS + LENGTH_BONUS * (float)(length > FREE_LENGTH ? length - FREE_LENGTH : 0);
    Spelling near[NEAR], found[NEAR];
    // No word fits better than its least likely letter does in its best column
    float seen[256];
    for (int k = 0; k < blank; k++) {
        seen[k] = NEVER;
        for (int c = from; c < to; c++) seen[k] = fmaxf(seen[k], logs[(ptrdiff_t)k * columns + c]);
    }
    memcpy(best, word, (size_t)length);
    memcpy(near[0].word, word, (size_t)length);
    near[0].length = length;
    for (int round = 0; round < 2; round++) {
        int count = 0;
        for (int n = 0; n < kept; n++)
            for (int at = 0; at <= near[n].length; at++)
                for (int change = REPLACE; change <= INSERT; change++) {
                    if (change != INSERT && at == near[n].length) continue;
                    if (change == REMOVE && (near[n].length <= SHORTEST || isDigit((unsigned char)near[n].word[at]))) continue;
                    for (int k = 0; k < (change == REMOVE ? 1 : blank); k++) {
                        char c = model->charMap[k];
                        if (change != REMOVE && seen[k] + bonus <= top) continue;
                        if (change != REMOVE && !isLetter((unsigned char)c)) continue;
                        if (change != REMOVE && !(at == 0 && either) && isUpper((unsigned char)c) != (capitals || (at == 0 && capital))) continue;
                        Spelling s = { .length = near[n].length + (change == INSERT) - (change == REMOVE) };
                        int skip = change != INSERT;
                        memcpy(s.word, near[n].word, (size_t)at);
                        if (change != REMOVE) s.word[at] = c;
                        memcpy(s.word + at + (change != REMOVE), near[n].word + at + skip, (size_t)(near[n].length - at - skip));
                        int listed = wordsKnow(s.word, s.length) && !hasStrayCapital(s.word, s.length);
                        if (round == 1 && !listed) continue;
                        s.score = fit(logs, classOf, blank, columns, from, to, s.word, s.length);
                        float value = s.score + bonus - EDIT_PENALTY * (float)round;
                        if (listed && value > top) { top = value; bestLength = s.length; memcpy(best, s.word, (size_t)s.length); }
                        if (round == 1) continue;
                        int place = count;
                        if (count < NEAR) count++;
                        else {
                            place = 0;
                            for (int i = 1; i < NEAR; i++) if (found[i].score < found[place].score) place = i;
                            if (found[place].score >= s.score) continue;
                        }
                        found[place] = s;
                    }
                }
        memcpy(near, found, (size_t)count * sizeof(Spelling));
        kept = count;
    }
    return bestLength;
}

/**
 * Changes a digit drawn like a letter (0, 1, 5) into one if that spells a listed word, however sure the
 * reader was.
 * @param word,length  The word as read.
 * @param digit  Position of its only digit.
 * @param[out] best  The word with the letter; needs `length` bytes.
 * @return 1 if `best` is a listed word, 0 otherwise.
 */
static int spellOut(const char *word, int length, int digit, char *best) {
    static const char *const twins[] = { "0oO", "1lI", "5sS" };
    memcpy(best, word, (size_t)length);
    int capital = digit == 0 || isUpper((unsigned char)word[digit - 1]);
    for (int t = 0; t < 3; t++) {
        if (word[digit] != twins[t][0]) continue;
        best[digit] = twins[t][1];
        if (digit > 0 && !capital) return wordsKnow(best, length);
        best[digit] = twins[t][2];
        if (wordsKnow(best, length)) return 1;
        best[digit] = twins[t][1];
        return wordsKnow(best, length);
    }
    return 0;
}

/** Whether no class is likelier than `class` in a column. */
static int isBest(const float *logs, int classes, int columns, int column, int class) {
    for (int k = 0; k < classes; k++) if (logs[(ptrdiff_t)k * columns + column] > logs[(ptrdiff_t)class * columns + column]) return 0;
    return 1;
}

int wordsRepair(const float *scores, const BaseModel *model, int columns, char **text, float **sure, const int *starts) {
    int length = (int)strlen(*text), classes = model->outputSize, blank = classes - 1, letters = 0;
    if (!g_words || length == 0) return 0;
    float *logs = malloc((size_t)classes * (size_t)columns * sizeof(float)), *outSure = malloc(((size_t)length * 2 + 1) * sizeof(float));
    int *start = malloc(((size_t)columns + 1) * sizeof(int)), classOf[256] = {0};
    char *out = malloc((size_t)length * 2 + 1);
    if (!logs || !outSure || !start || !out) { free(logs); free(outSure); free(start); free(out); return -1; }

    for (int k = 0; k < blank; k++) classOf[(unsigned char)model->charMap[k]] = k;
    for (int c = 0, previous = blank; c < columns; c++) {
        int best = 0;
        float sum = 0.0f;
        for (int k = 1; k < classes; k++) if (scores[k * columns + c] > scores[best * columns + c]) best = k;
        for (int k = 0; k < classes; k++) sum += expf(scores[k * columns + c] - scores[best * columns + c]);
        for (int k = 0; k < classes; k++) logs[k * columns + c] = scores[k * columns + c] - scores[best * columns + c] - logf(sum);
        if (best != blank && best != previous) start[letters++] = c;   // as ctcRead()
        previous = best;
    }

    if (starts) { memcpy(start, starts, (size_t)length * sizeof(int)); letters = length; }

    int used = 0;
    for (int i = 0, end; i < length; i = end) {
        // A digit among letters may be a misread letter, so it belongs to the word
        int digits = 0, clear = 0, digit = 0;
        for (end = i; end < length && (isLetter((unsigned char)(*text)[end]) || isDigit((unsigned char)(*text)[end])); end++) {
            if (!isDigit((unsigned char)(*text)[end])) continue;
            digits++;
            digit = end - i;
            clear += (*sure)[end] >= DOUBT;
        }
        if (end == i) end++;
        char best[LONGEST + 4];
        int old = end - i, now = old;
        const char *word = *text + i;
        if (digits == 1 && old >= SHORTEST && old <= LONGEST && spellOut(word, old, digit, best)) word = best;
        else if (letters == length && old >= SHORTEST && old <= LONGEST && digits < 2 && !clear && (!wordsKnow(word, old) || hasStrayCapital(word, old))) {
            int from = i > 0 ? start[i - 1] + 1 : 0, to = end < length ? start[end] : columns;
            // The character before may go on for some columns
            while (i > 0 && from < to && isBest(logs, classes, columns, from, classOf[(unsigned char)(*text)[i - 1]])) from++;
            now = nearestWord(logs, model, classOf, columns, from, to, word, old, best);
            word = best;
        }
        memcpy(out + used, word, (size_t)now);
        for (int k = 0; k < now; k++) outSure[used + k] = (*sure)[i + k * old / now];
        used += now;
    }
    out[used] = '\0';
    free(logs);
    free(start);
    free(*text);
    free(*sure);
    *text = out;
    *sure = outSure;
    return 0;
}
