#ifndef TESTFRAMEWORK_H
#define TESTFRAMEWORK_H

#include <math.h>
#include <stdio.h>

// What every test file needs. Checks are counted over all of them.
extern int g_passed, g_failed;

#define EXPECT(cond, msg) do { \
    if (cond) { \
        printf("  PASS  %s\n", msg); \
        g_passed++; \
    } else { \
        printf("  FAIL  %s  [%s:%d]\n", msg, __FILE__, __LINE__); \
        g_failed++; \
    } \
} while(0)

void suiteBegin(const char *name);

static inline int feq(float a, float b)             { return fabsf(a - b) < 1e-5f; }
static inline int feqr(float a, float b, float tol) { return fabsf(a - b) < tol; }
static inline int fisvalid(float x)                 { return !isnan(x) && !isinf(x); }

// A row of letter-like shapes: a bar with a foot, every 10 pixels
void drawWord(unsigned char *page, int width, int x0, int y0, int letters, int level);

#endif // TESTFRAMEWORK_H
