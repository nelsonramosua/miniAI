// Known words and the language model

#include "../../headers/tests/Tests.h"
#include "../../headers/tests/TestFramework.h"
#include "../../headers/core/Language.h"
#include "../../headers/core/Words.h"
#include "../../headers/core/ModelInterface.h"
#include "../../headers/core/Ctc.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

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

    {   // a letter hardly possible at first, and clear later: it stands where it is clear
        float late[CLASSES * COLUMNS] = {0}, sureLate[COLUMNS];
        int text[COLUMNS], start[COLUMNS];
        for (int c = 0; c < COLUMNS; c++) late[(c == 4 ? 0 : 3) * COLUMNS + c] = 9.0f;
        late[1] = 4.0f;
        int length = languageRead(late, &model, COLUMNS, text, sureLate, start);
        EXPECT(length == 1 && text[0] == 0 && start[0] == 4 && sureLate[0] > 0.99f, "a letter stands where it is clear, not where it was first possible");
    }

    // A bracket the language does not expect, and the image is not quite sure of
    BaseModel brackets = { .charMap = "(a)", .outputSize = CLASSES };
    for (int opened = 0; opened < 2; opened++) {
        float s[CLASSES * COLUMNS] = {0}, sureEach[COLUMNS];
        int text[COLUMNS], start[COLUMNS];
        for (int c = 0; c < COLUMNS; c++) s[(c == 1 ? !opened : c == 3 ? 1 : c == 5 ? 2 : 3) * COLUMNS + c] = 9.0f;
        s[3 * COLUMNS + 5] = 8.3f;
        int length = languageRead(s, &brackets, COLUMNS, text, sureEach, start);
        EXPECT(length == 2 + opened, opened ? "a bracket that closes another stays" : "one that closes none needs a clear image");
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
