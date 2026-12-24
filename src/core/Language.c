/**
 * @file
 * @brief Language model kept in a hash table, and the beam search that reads a line with it.
 */
#include "../../headers/core/Language.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MOST_BEFORE 8            ///< characters of context a file may ask for
#define SCALE (1.0f / 16.0f)     ///< Of the numbers in the file
#define UNKNOWN (-9.0f)          ///< log probability of a character the file does not have
#define DIGIT (-2.302585f)       ///< The file has only 0, for any of ten

#define LANGUAGE_WEIGHT 0.25f    ///< Weight of the language against the image
#define CHARACTER_BONUS 0.5f     ///< Added for each character, or the language would favour short texts
#define CLOSING (-1.0f)          ///< least log probability of closing a bracket: the language forgets that one is open
#define BEAMS 12                 ///< texts followed at a time
#define CANDIDATE (-7.0f)        ///< log probability a character needs to be tried
#define NEVER (-1e9f)            ///< Stands for the logarithm of 0

/**
 * @var Entry::mark
 * From the hash of the characters; 0 is empty
 * @var Entry::log
 * Minus the log probability of the last character, in units of SCALE
 * @var Entry::rest
 * The same for falling back from this context to a shorter one
 */
/** One context and character of the file, as stored in it. */
typedef struct { uint16_t mark; uint8_t log, rest; } Entry;

static Entry *g_entries;         ///< The table: open addressing; mark 0 is empty. NULL without a language
static uint64_t g_mask;          ///< Size of the table - 1
static int g_before;             ///< Characters of context the language looks at

/** Whether a Windows-1252 character is a capital, with or without accent. */
static int isUpper(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 0xC0 && c <= 0xDE && c != 0xD7); }
/** Whether a Windows-1252 character is a letter. */
static int isLetter(unsigned char c) { return isUpper(c) || (c >= 'a' && c <= 'z') || (c >= 0xDF && c != 0xF7); }
/** Whether a character is a digit. */
static int isDigit(unsigned char c) { return c >= '0' && c <= '9'; }

void languageFree(void) {
    free(g_entries);
    g_entries = NULL;
}

int languageReady(void) { return g_entries != NULL; }

int languageLoad(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[4];
    int32_t order = 0, size = 0;
    Entry *entries = NULL;
    int ok = fread(magic, 4, 1, f) == 1 && memcmp(magic, "LANG", 4) == 0 && fread(&order, 4, 1, f) == 1 &&
             fread(&size, 4, 1, f) == 1 && order > 1 && order <= MOST_BEFORE && size > 0 && size <= 1 << 26 && !(size & (size - 1));
    if (ok) ok = (entries = malloc((size_t)size * sizeof(Entry))) && fread(entries, sizeof(Entry), (size_t)size, f) == (size_t)size;
    fclose(f);
    int empty = 0;   // a search ends at one
    for (int i = 0; ok && i < size && !empty; i++) empty = entries[i].mark == 0;
    if (!ok || !empty) { free(entries); return -1; }
    languageFree();
    g_entries = entries;
    g_mask = (uint64_t)size - 1;
    g_before = order - 1;
    return 0;
}

void languageLoadBeside(const char *modelPath) {
    char *path = pathBeside(modelPath, "language.bin");
    if (path) languageLoad(path);
    free(path);
}

/**
 * Looks up an entry. A language must be loaded.
 * @param key  The last characters as one number, a byte each, the latest lowest.
 * @return The entry, or NULL if the file does not have it.
 */
static const Entry* find(uint64_t key) {
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 29;
    h *= 0x9E3779B97F4A7C15ULL;
    uint16_t mark = (uint16_t)(h >> 48);
    if (!mark) mark = 1;
    for (uint64_t i = h & g_mask; g_entries[i].mark; i = (i + 1) & g_mask) if (g_entries[i].mark == mark) return &g_entries[i];
    return NULL;
}

/** A character as the file has it: small letters, and 0 for every digit. */
static unsigned char plain(unsigned char c) { return isDigit(c) ? '0' : isUpper(c) ? c + 32 : c; }

/**
 * How likely a capital or small letter is, from the letters before it.
 * @return Its log probability, 0 for anything but letters.
 */
static float caseScore(const char *before, int length, unsigned char c) {
    if (!isLetter(c)) return 0.0f;
    unsigned char last = length > 0 ? (unsigned char)before[length - 1] : ' ', other = length > 1 ? (unsigned char)before[length - 2] : ' ';
    float capital = !isLetter(last) ? 0.25f : !isUpper(last) ? 0.01f : isLetter(other) && isUpper(other) ? 0.95f : 0.2f;
    return logf(isUpper(c) ? capital : 1.0f - capital);
}

float languageScore(const char *before, int length, char c) {
    if (!g_entries) return 0.0f;
    uint64_t key = 0;
    int known = 0;
    for (int i = length > g_before ? length - g_before : 0; i < length; i++, known++) key = key << 8 | plain((unsigned char)before[i]);
    if (known < g_before) key |= (uint64_t)' ' << (8 * known++);   // a line starts like a word
    float score = caseScore(before, length, (unsigned char)c) + (isDigit((unsigned char)c) ? DIGIT : 0.0f);
    for (; known >= 0; known--) {
        key &= ((uint64_t)1 << (8 * known)) - 1;
        const Entry *e = find(key << 8 | plain((unsigned char)c));
        if (e) return score - SCALE * e->log;
        const Entry *context = known ? find(key) : NULL;
        if (context) score -= SCALE * context->rest;
    }
    return score + UNKNOWN;
}

// ---- Search ----

/** Logarithm of the sum of two numbers given by their logarithms. */
static float addLogs(float a, float b) {
    if (a < b) { float t = a; a = b; b = t; }
    return b <= NEVER / 2 ? a : a + log1pf(expf(b - a));
}

/**
 * @var Node::parent
 * Node before it, -1 for none
 * @var Node::class
 * Its class
 * @var Node::length
 * Characters up to here
 * @var Node::open
 * Brackets open after it
 */
/**
 * A character of a text followed by the search. Texts share their beginnings: each node is one more
 * character.
 */
typedef struct { int parent, class, length, open; } Node;

/**
 * @var Beam::node
 * Last character, -1 for the empty text
 * @var Beam::blank
 * Ending in a blank
 * @var Beam::letter
 * Ending in the last character
 * @var Beam::extra
 * From the language and the length
 */
/** A text the search follows, with log probabilities by how the last column ended. */
typedef struct { int node; float blank, letter, extra; } Beam;

/** How good a text is: image, language and length together. */
static float worth(const Beam *b) { return addLogs(b->blank, b->letter) + b->extra; }

/** The beam for the text of `parent` and one more character, if there is one, or NULL. */
static Beam* findBeam(Beam *beams, int count, const Node *nodes, int parent, int class) {
    for (int i = 0; i < count; i++)
        if (beams[i].node >= 0 && nodes[beams[i].node].parent == parent && nodes[beams[i].node].class == class) return &beams[i];
    return NULL;
}

/**
 * Finds where each character of a text stands, on the likeliest way to spell it. The search cannot tell: it
 * knows only where a character was first tried, however unlikely it was there.
 * @param logs  Log probabilities [classes x columns].
 * @param blank  Class of the blank.
 * @param columns  Number of columns.
 * @param text,length  Class of each character. It must fit in the columns.
 * @param[out] confidence  Highest probability of each character where it stands.
 * @param[out] start  First column of each character.
 * @return 0, or -1 if out of memory.
 */
static int placeLetters(const float *logs, int blank, int columns, const int *text, int length, float *confidence, int *start) {
    int states = 2 * length + 1;   // blanks at even places, characters between them
    float *now = malloc((size_t)states * sizeof(float));
    unsigned char *back = malloc((size_t)states * (size_t)columns);   // states moved on since the column before
    if (!now || !back) { free(now); free(back); return -1; }
    for (int t = 0; t < columns; t++)
        for (int s = states - 1; s >= 0; s--) {   // downwards: the ones before still hold the last column
            float best = t ? now[s] : s < 2 ? 0.0f : NEVER;
            int step = 0;
            if (t && s > 0 && now[s - 1] > best) { best = now[s - 1]; step = 1; }
            if (t && s > 1 && s % 2 && text[s / 2] != text[s / 2 - 1] && now[s - 2] > best) { best = now[s - 2]; step = 2; }
            now[s] = best + logs[(ptrdiff_t)(s % 2 ? text[s / 2] : blank) * columns + t];
            back[(ptrdiff_t)t * states + s] = (unsigned char)step;
        }
    for (int i = 0; i < length; i++) { confidence[i] = 0.0f; start[i] = 0; }
    int s = length && now[states - 2] > now[states - 1] ? states - 2 : states - 1;
    for (int t = columns - 1; t >= 0; t--) {
        if (s % 2) {
            start[s / 2] = t;
            confidence[s / 2] = fmaxf(confidence[s / 2], expf(logs[(ptrdiff_t)text[s / 2] * columns + t]));
        }
        s -= back[(ptrdiff_t)t * states + s];
    }
    free(now);
    free(back);
    return 0;
}

int languageRead(const float *scores, const BaseModel *model, int columns, int *text, float *confidence, int *start) {
    int classes = model->outputSize, blank = classes - 1, used = 0, room = 1024, count = 1;
    Node *nodes = malloc((size_t)room * sizeof(Node));
    float *logs = malloc((size_t)classes * (size_t)columns * sizeof(float));
    Beam now[BEAMS] = {{ -1, 0.0f, NEVER, 0.0f }};
    enum { MOST = BEAMS * 40 };
    Beam *next = malloc(MOST * sizeof(Beam));
    if (!nodes || !logs || !next) { free(nodes); free(logs); free(next); return -1; }

    for (int t = 0; t < columns; t++) {
        int tried[32], candidates = 0, found = 0;
        float top = scores[t], sum = 0.0f;
        for (int k = 1; k < classes; k++) top = fmaxf(top, scores[k * columns + t]);
        for (int k = 0; k < classes; k++) sum += expf(scores[k * columns + t] - top);
        for (int k = 0; k < classes; k++) {
            float log = logs[k * columns + t] = scores[k * columns + t] - top - logf(sum);
            if (k != blank && log > CANDIDATE && candidates < 32) tried[candidates++] = k;
        }
        float empty = logs[blank * columns + t];
        for (int b = 0; b < count; b++) {   // nothing new
            Beam *to = &next[found++];
            float same = now[b].node >= 0 ? logs[nodes[now[b].node].class * columns + t] : NEVER;
            *to = (Beam){ now[b].node, addLogs(now[b].blank, now[b].letter) + empty, now[b].letter + same, now[b].extra };
        }
        for (int b = 0; b < count; b++) {
            char before[MOST_BEFORE];
            int length = 0, node = now[b].node;
            if (candidates)
                for (int n = node; n >= 0 && length < MOST_BEFORE; n = nodes[n].parent) before[MOST_BEFORE - 1 - length++] = model->charMap[nodes[n].class];
            for (int i = 0; i < candidates; i++) {
                int k = tried[i];
                float from = node >= 0 && nodes[node].class == k ? now[b].blank : addLogs(now[b].blank, now[b].letter);
                if (from <= NEVER / 2) continue;
                float score = from + logs[k * columns + t];
                Beam *to = findBeam(next, found, nodes, node, k);
                if (to) { to->letter = addLogs(to->letter, score); continue; }
                if (found == MOST) continue;
                if (used == room) {
                    Node *more = realloc(nodes, (size_t)(room *= 2) * sizeof(Node));
                    if (!more) { free(nodes); free(logs); free(next); return -1; }
                    nodes = more;
                }
                char c = model->charMap[k];
                int open = node >= 0 ? nodes[node].open : 0, closes = open > 0 && (c == ')' || c == ']');
                float language = languageScore(before + MOST_BEFORE - length, length, c);
                nodes[used] = (Node){ node, k, node >= 0 ? nodes[node].length + 1 : 1, open + (c == '(' || c == '[') - closes };
                next[found++] = (Beam){ used++, NEVER, score, now[b].extra + CHARACTER_BONUS +
                                        LANGUAGE_WEIGHT * (closes ? fmaxf(language, CLOSING) : language) };
            }
        }
        count = 0;
        for (int i = 0; i < found; i++) {   // keep the best
            float value = worth(&next[i]);
            int at = count < BEAMS ? count++ : BEAMS;
            for (; at > 0 && value > worth(&now[at - 1]); at--) if (at < BEAMS) now[at] = now[at - 1];
            if (at < BEAMS) now[at] = next[i];
        }
    }

    int length = now[0].node >= 0 ? nodes[now[0].node].length : 0;
    for (int n = now[0].node, i = length - 1; n >= 0; n = nodes[n].parent, i--) text[i] = nodes[n].class;
    int failed = placeLetters(logs, blank, columns, text, length, confidence, start) != 0;
    free(nodes);
    free(logs);
    free(next);
    return failed ? -1 : length;
}
