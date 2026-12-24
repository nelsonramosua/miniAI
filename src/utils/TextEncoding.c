/**
 * @file
 * @brief Conversions between UTF-8 and one byte per character.
 */
#include "../../headers/utils/TextEncoding.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * Characters written as others that look alike, and those of Windows-1252 that Latin-1 does not have:
 * Unicode, and what it becomes.
 */
static const struct { unsigned code; const char *text; } FOLDED[] = {
    { 0x00A0, " " },  { 0x2009, " " },  { 0x202F, " " },
    { 0x2018, "'" },  { 0x2019, "'" },  { 0x2032, "'" },
    { 0x201C, "\"" }, { 0x201D, "\"" }, { 0x2033, "\"" },
    { 0x2010, "-" },  { 0x2011, "-" },  { 0x2013, "-" }, { 0x2212, "-" },
    { 0x2026, "..." },
    { 0x20AC, "\200" }, { 0x2022, "\225" }, { 0x00B7, "\225" }, { 0x2014, "\227" },
};

/**
 * Reads one UTF-8 character and moves *at past it.
 * @return Its code; broken sequences give 0xFFFD.
 */
static unsigned nextCode(const unsigned char **at) {
    const unsigned char *p = *at;
    int more = p[0] >= 0xF0 && p[0] < 0xF8 ? 3 : p[0] >= 0xE0 ? 2 : 1;
    unsigned code = p[0] & (0x3Fu >> more);
    *at = p + 1;
    if (p[0] < 0x80) return p[0];
    if (p[0] < 0xC2 || p[0] >= 0xF8) return 0xFFFD;
    for (int i = 1; i <= more; i++) {
        if ((p[i] & 0xC0) != 0x80) return 0xFFFD;   // also stops at the end of the text
        code = code << 6 | (p[i] & 0x3Fu);
        *at = p + i + 1;
    }
    return code;
}

char* textFromUtf8(const char *utf8) {
    char *text = malloc(strlen(utf8) + 1), *out = text;   // never longer than the input
    if (!text) return NULL;
    for (const unsigned char *p = (const unsigned char*)utf8; *p; ) {
        unsigned code = nextCode(&p);
        const char *folded = NULL;
        for (size_t i = 0; i < sizeof(FOLDED) / sizeof(FOLDED[0]); i++) if (FOLDED[i].code == code) folded = FOLDED[i].text;
        if (folded) {
            size_t n = strlen(folded);
            memcpy(out, folded, n);
            out += n;
        } else {
            *out++ = code < 0x80 || (code > 0xA0 && code <= 0xFF) ? (char)code : TEXT_UNKNOWN;
        }
    }
    *out = '\0';
    return text;
}

char* textToUtf8(const char *text) {
    char *utf8 = malloc(strlen(text) * 3 + 1), *out = utf8;
    if (!utf8) return NULL;
    for (const unsigned char *p = (const unsigned char*)text; *p; p++) {
        unsigned code = *p == 0x80 ? 0x20AC : *p == 0x95 ? 0x2022 : *p == 0x97 ? 0x2014 :
                        *p > 0x80 && *p < 0xA0 ? 0xFFFD : *p;
        if (code < 0x80) {
            *out++ = (char)code;
        } else if (code < 0x800) {
            *out++ = (char)(0xC0 | code >> 6);
            *out++ = (char)(0x80 | (code & 0x3F));
        } else {
            *out++ = (char)(0xE0 | code >> 12);
            *out++ = (char)(0x80 | (code >> 6 & 0x3F));
            *out++ = (char)(0x80 | (code & 0x3F));
        }
    }
    *out = '\0';
    return utf8;
}

char* textToJson(const char *text) {
    char *utf8 = textToUtf8(text), *json = utf8 ? malloc(strlen(utf8) * 6 + 3) : NULL, *out = json;
    if (json) {
        *out++ = '"';
        for (const char *c = utf8; *c; c++) {
            if ((unsigned char)*c < 0x20) { out += sprintf(out, "\\u%04x", (unsigned)*c); continue; }
            if (*c == '"' || *c == '\\') *out++ = '\\';
            *out++ = *c;
        }
        *out++ = '"';
        *out = '\0';
    }
    free(utf8);
    return json;
}
