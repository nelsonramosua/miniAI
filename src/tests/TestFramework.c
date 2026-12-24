#include "../../headers/tests/TestFramework.h"

int g_passed = 0;
int g_failed = 0;

void suiteBegin(const char *name) {
    printf("\n--- %s ---\n", name);
}

void drawWord(unsigned char *page, int width, int x0, int y0, int letters, int level) {
    for (int l = 0; l < letters; l++)
        for (int y = 0; y < 12; y++)
            for (int x = 0; x < 7; x++)
                if (x < 2 || y >= 10) page[(y0 + y) * width + x0 + l * 10 + x] = (unsigned char)level;
}
