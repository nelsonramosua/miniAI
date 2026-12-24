// Finding text on screens and on photographed sheets

#include "../../headers/tests/Tests.h"
#include "../../headers/tests/TestFramework.h"
#include "../../headers/core/ModelInterface.h"
#include "../../headers/image/ScreenText.h"
#include "../../headers/image/Page.h"
#include "../../headers/image/LineImage.h"
#include "../../headers/core/models/LineReader.h"
#include "../../headers/image/Glyph.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

int testScreenPieces(void) {
    suiteBegin("Text on screens");
    enum { W = 400, H = 300 };
    unsigned char *page = malloc(W * H);
    if (!page) return g_failed;
    memset(page, 250, W * H);
    drawWord(page, W, 20, 20, 8, 30);                      // dark text on the page
    for (int y = 60; y < 90; y++) memset(page + y * W + 20, 40, 120);
    drawWord(page, W, 35, 69, 6, 240);                     // light text on a dark button
    for (int y = 180; y < 184; y++) memset(page + y * W + 20, 90, 300);   // a rule
    drawWord(page, W, 200, 20, 5, 30);                     // two lines beside a tall icon
    drawWord(page, W, 200, 38, 5, 30);
    for (int y = 18; y < 52; y++)
        for (int x = 170; x < 192; x++) if ((x + y) % 5) page[y * W + x] = 60;

    int count = 0;
    EXPECT(flattenBackgrounds(page, W, H) == 0, "a page with plain backgrounds is flattened");
    EXPECT(page[62 * W + 22] == 255 && page[72 * W + 35] < 100, "light text on a dark button becomes dark on white");
    TextPiece *found = findTextPieces(page, W, H, &count);
    int button = 0, upper = 0, lower = 0, rule = 0;
    for (int i = 0; found && i < count; i++) {
        GlyphBox b = found[i].box;
        button += b.x0 == 35 && b.y0 == 69 && b.x1 == 91 && b.y1 == 80;
        upper += b.x0 == 200 && b.y0 == 20 && b.y1 == 31;
        lower += b.x0 == 200 && b.y0 == 38 && b.y1 == 49;
        rule += b.y0 >= 170;
    }
    EXPECT(button == 1, "the text of a button is one piece");
    EXPECT(upper == 1 && lower == 1, "an icon does not tie two lines together");
    EXPECT(found && rule == 0, "rules are not text");
    free(found);

    // A round photograph beside three words, none of which belongs to it
    memset(page, 255, W * H);
    for (int y = 0; y < 100; y++)
        for (int x = 0; x < 100; x++) if ((x - 50) * (x - 50) + (y - 50) * (y - 50) < 2500) page[(y + 20) * W + x + 10] = 40;
    for (int l = 0; l < 3; l++) drawWord(page, W, 130, 40 + l * 20, 1 + l, 0);
    found = findTextPieces(page, W, H, &count);
    int words = 0;
    for (int i = 0; found && i < count; i++) words += found[i].box.x0 == 130 && found[i].box.y1 - found[i].box.y0 == 11;
    EXPECT(words == 3, "a photograph does not collect the letters around it");
    free(found);

    // Photographs in a row, with a title above each
    memset(page, 255, W * H);
    for (int i = 0; i < 3; i++) {
        drawWord(page, W, 20 + i * 125, 40, 5, 0);
        for (int y = 60; y < 130; y++) for (int x = 0; x < 115; x++) page[y * W + 15 + i * 125 + x] = (unsigned char)(90 + (x + y) % 60);
    }
    found = findTextPieces(page, W, H, &count);
    int titles = 0;
    for (int i = 0; found && i < count; i++) titles += found[i].box.y0 == 40 && found[i].box.y1 == 51;
    EXPECT(titles == 3, "photographs in a row do not take the titles above them");
    free(found);

    // A heavy title, whose letters nearly fill their boxes, over small text
    memset(page, 255, W * H);
    for (int l = 0; l < 3; l++) drawWord(page, W, 20, 150 + l * 20, 8, 0);
    for (int l = 0; l < 4; l++)
        for (int y = 0; y < 60; y++) for (int x = 0; x < 40; x++) if (y < 48 || x < 20) page[(y + 40) * W + 20 + l * 46 + x] = 0;
    found = findTextPieces(page, W, H, &count);
    int heavy = 0;
    for (int i = 0; found && i < count; i++) heavy += found[i].box.x0 == 20 && found[i].box.x1 == 197 && found[i].box.y0 == 40;
    EXPECT(heavy == 1, "the letters of a heavy title stay together");
    free(found);

    // White letters on a picture that is dark to grey, and a bright sky
    unsigned char *marks = malloc(W * H);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) page[y * W + x] = (unsigned char)(y < 60 ? 235 : (x * 7 + y * 13) % 140);
    drawWord(page, W, 100, 150, 8, 250);
    EXPECT(marks && isolateMarks(page, W, H, 1, marks) == 0, "light marks are isolated");
    found = marks ? findTextPieces(marks, W, H, &count) : NULL;
    EXPECT(found && count == 1 && found[0].box.x0 == 100 && found[0].box.y0 == 150 && found[0].box.y1 == 161,
           "light text on a picture is found, the sky is not");
    free(found);
    free(marks);

    TextPiece shuffled[3] = { { { 60, 10, 90, 20 }, 0, 0 }, { { 10, 40, 90, 50 }, 1, 0 }, { { 10, 10, 40, 20 }, 2, 0 } };
    EXPECT(orderPieces(shuffled, 3, W, H) == 0 && shuffled[0].id == 2 && shuffled[1].id == 0 && shuffled[2].id == 1 &&
           shuffled[0].line == shuffled[1].line && shuffled[1].line != shuffled[2].line, "pieces are put in reading order");

    // Tight lines beside a narrower column of numbers: together they leave no empty row
    TextPiece columns[52];
    for (int i = 0; i < 52; i++) {
        int number = i >= 20, k = number ? i - 20 : i;
        columns[i] = (TextPiece){ .box = { number ? 250 : 10, number ? 12 + k * 8 : 10 + k * 13, number ? 256 : 210, number ? 17 + k * 8 : 20 + k * 13 }, .id = number };
    }
    int mixed = orderPieces(columns, 52, W, H) != 0;
    for (int i = 0; i < 52; i++) mixed |= columns[i].id != (i >= 20);
    EXPECT(!mixed, "numbers in a column beside the text are not mixed with its lines");

    unsigned seed = 7;
    for (int i = 0; i < W * H; i++) { seed = seed * 1103515245u + 12345u; page[i] = (unsigned char)(seed >> 16); }
    EXPECT(flattenBackgrounds(page, W, H) == -1, "an image without plain backgrounds is left alone");
    memset(page, 200, W * H);
    EXPECT(flattenBackgrounds(page, W, H) == 0, "an empty page is flattened");
    found = findTextPieces(page, W, H, &count);
    EXPECT(found && count == 0, "an empty page has no text");
    free(found);
    free(page);
    return g_failed;
}

// A till receipt in faint ink, held at an angle: nothing but rows of letters tells its slope
int testFadedSheets(void) {
    suiteBegin("Faded sheets");
    enum { W = 800, H = 600 };
    unsigned char *gray = malloc(W * H), *rgb = malloc(3 * W * H);
    if (!gray || !rgb) { free(gray); free(rgb); return g_failed; }
    memset(gray, 240, W * H);
    for (int row = 0; row < 12; row++)
        for (int l = 0; l < 50; l++)
            if (l % 7 != 6) drawWord(gray, W, 100 + l * 12, 60 + row * 40 + l * 12 / 20, 1, 200);   // 1 down in 20 across
    for (int i = 0; i < W * H; i++) rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = gray[i];
    RawImage img = { .width = W, .height = H, .channels = 3, .data = rgb };
    Page plain, faded;
    int first = pageFromPhoto(&img, 0, &plain) == 0, second = pageFromPhoto(&img, 1, &faded) == 0;
    EXPECT(first && second, "a faint sheet can be prepared both ways");
    if (first && second) {
        int darkest[2] = { 255, 255 };
        for (int i = 0; i < plain.width * plain.height; i++) if (plain.gray[i] < darkest[0]) darkest[0] = plain.gray[i];
        for (int i = 0; i < faded.width * faded.height; i++) if (faded.gray[i] < darkest[1]) darkest[1] = faded.gray[i];
        EXPECT(darkest[0] > 190 && darkest[1] < 160, "as a faded sheet its print becomes darker");
        EXPECT(fabsf(faded.view.across - 0.05f) < 0.011f, "and rows of text tell its slope");
    }
    if (first) pageFree(&plain);
    if (second) pageFree(&faded);
    free(gray);
    free(rgb);
    return g_failed;
}

// Darkness of a made-up sheet at (x, y): two rows of letters, one standing on a rule, and a border
static int sheetInk(float x, float y, int ruled) {
    int column = (int)floorf(x / 16.0f);
    float inLetter = x - 16.0f * (float)column;
    int row = (y >= 150 && y < 172) || (y >= 250 && y < 272);
    if (row && column >= 10 && column < 30 && inLetter >= 3 && inLetter < 7) return 1;
    // A foot, so that letters are not mistaken for upright rules
    if (((y >= 168 && y < 172) || (y >= 268 && y < 272)) && column >= 10 && column < 30 && inLetter >= 3 && inLetter < 12) return 1;
    if (!ruled) return 0;
    return (x >= 90 && x < 560 && ((y >= 172 && y < 174) || (y >= 320 && y < 322) || (y >= 90 && y < 92))) ||
           (y >= 90 && y < 322 && ((x >= 90 && x < 92) || (x >= 558 && x < 560)));
}

// Photographs the sheet turned by `slope`, on a dark table, with light fading to the right
static RawImage photographSheet(float slope, int ruled) {
    enum { W = 660, H = 420 };
    static unsigned char rgb[3 * W * H];
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float u = (float)(x - W / 2) + slope * (float)(y - H / 2) + W / 2, v = (float)(y - H / 2) - slope * (float)(x - W / 2) + H / 2;
            float light = 1.0f - 0.4f * (float)x / W;
            unsigned char *p = rgb + 3 * (y * W + x);
            if (u < 40 || u > 620 || v < 40 || v > 380) { p[0] = 110; p[1] = 70; p[2] = 30; continue; }
            p[0] = p[1] = p[2] = (unsigned char)((sheetInk(u, v, ruled) ? 60 : 225) * light);
        }
    return (RawImage){ .width = W, .height = H, .channels = 3, .data = rgb };
}

int testPhotographedPage(void) {
    suiteBegin("Photographed pages");
    for (int turned = 0; turned < 2; turned++) {
        RawImage img = photographSheet(turned ? 0.06f : 0.0f, 1);
        Page page;
        int ok = pageFromPhoto(&img, 0, &page) == 0, count = 0;
        EXPECT(ok, turned ? "a turned sheet is read" : "a sheet is read");
        if (!ok) continue;
        PageText *texts = pageFindText(&page, &count);
        EXPECT(texts && count == 2, "two lines of text; table, border and rules are gone");
        if (texts && count == 2) {
            EXPECT(texts[0].row == 0 && texts[1].row == 1, "lines come in reading order");
            EXPECT(texts[1].box.y1 - texts[1].box.y0 < 27, "the page was straightened");
            int width = texts[0].box.x1 - texts[0].box.x0;
            EXPECT(width > 290 && width < 330 && texts[0].box.y1 - texts[0].box.y0 >= 20, "letters standing on a rule stay whole");
            // The upper left corner of the second line is at (163, 250) on the sheet
            float slope = turned ? 0.06f : 0.0f, u = 163.0f - 330.0f, v = 250.0f - 210.0f, x, y;
            pageToPhoto(&page, (float)texts[1].box.x0, texts[1].top - texts[1].slope + texts[1].bend, &x, &y);
            EXPECT(fabsf(x - (330.0f + (u - slope * v) / (1 + slope * slope))) < 4.0f && fabsf(y - (210.0f + (v + slope * u) / (1 + slope * slope))) < 4.0f,
                   "a place on the page is found again on the photograph");
        }
        pageTextFree(texts, count);
        pageFree(&page);
    }

    // Nothing printed to go by: the letters themselves show the slope
    RawImage img = photographSheet(0.06f, 0);
    Page page;
    int count = 0;
    if (pageFromPhoto(&img, 0, &page) == 0) {
        PageText *texts = pageFindText(&page, &count);
        EXPECT(texts && count == 2, "without rules: two lines of text");
        if (texts && count == 2) {
            int top = texts[0].height, bottom = -1;
            for (int i = 0; i < texts[0].width * texts[0].height; i++)
                if (texts[0].gray[i] < 128) { int y = i / texts[0].width; if (y < top) top = y; bottom = y; }
            EXPECT(bottom - top < 27, "without rules: each line is levelled by its letters");
        }
        pageTextFree(texts, count);
        pageFree(&page);
    }

    // A pale comma under the last letter of the first line, and a dot as dark as ink over the first
    img = photographSheet(0.0f, 0);
    for (int y = 0; y < 5; y++)
        for (int x = 0; x < 4; x++)
            for (int c = 0; c < 3; c++) {
                img.data[3 * ((174 + y) * img.width + 480 + x) + c] = (unsigned char)(img.data[3 * ((174 + y) * img.width + 480 + x) + c] * 0.88f);
                img.data[3 * ((143 + y) * img.width + 163 + x) + c] = 40;
            }
    if (pageFromPhoto(&img, 0, &page) == 0) {
        PageText *texts = pageFindText(&page, &count);
        int first = 1000, last = 0;
        for (int i = 0; texts && count == 2 && i < texts[0].width * texts[0].height; i++)
            if (texts[0].gray[i] < 240) { int y = i / texts[0].width; if (y < first) first = y; if (y > last) last = y; }
        EXPECT(last - first >= 32, "pale commas and loose dots stay with their line");
        pageTextFree(texts, count);
        pageFree(&page);
    }

    // A pale blur between a rule and what stands over it
    img = photographSheet(0.0f, 1);
    for (int y = 306; y < 320; y++)
        for (int x = 300; x < 308; x++)
            for (int c = 0; c < 3; c++) img.data[3 * (y * img.width + x) + c] = (unsigned char)(img.data[3 * (y * img.width + x) + c] * 0.66f);
    if (pageFromPhoto(&img, 0, &page) == 0) {
        int darkest = 255;
        for (int y = 300; y < 330; y++)
            for (int x = 290; x < 320; x++) if (page.gray[y * page.width + x] < darkest) darkest = page.gray[y * page.width + x];
        EXPECT(darkest > 120 && darkest < 185, "a rule is erased up to a blur that touches it, the blur stays");
        pageFree(&page);
    }

    // The tops of a row of letters like z and n line up as a rule does, but are no rule
    img = photographSheet(0.0f, 0);
    for (int letter = 0; letter < 16; letter++)
        for (int y = 0; y < 14; y++)
            for (int x = 0; x < 14; x++)
                if (y < 2 || (letter % 4 && (x < 3 || x > 10)) || (letter % 4 == 0 && y > 11))
                    for (int c = 0; c < 3; c++) img.data[3 * ((200 + y) * img.width + 165 + letter * 18 + x) + c] = 40;
    if (pageFromPhoto(&img, 0, &page) == 0) {
        int tops = 0;
        for (int x = 0; x < 16 * 18 && x + 165 < page.width; x++) {
            float px, py;
            int inked = 0;
            for (int y = 0; y < page.height; y++) {
                if (page.gray[y * page.width + x + 165] >= 128) continue;
                pageToPhoto(&page, (float)(x + 165), (float)y, &px, &py);
                inked |= py > 198.0f && py < 203.0f;
            }
            tops += inked;
        }
        EXPECT(tops > 200, "the tops of a row of letters are not erased as a rule");
        pageFree(&page);
    }

    // A second line so close to the first that tails of letters touch it
    img = photographSheet(0.0f, 0);
    for (int y = 172; y < 200; y++)
        for (int x = 160; x < 480; x++) {
            int inLetter = x % 16, beside = (x + 8) % 16;   // letters are not one under the other, as in a table
            int tail = y < 178 && (x / 16) % 5 == 2 && inLetter >= 3 && inLetter < (y < 176 ? 7 : 13);
            int letter = y >= 178 && beside >= 3 && beside < (y < 196 ? 7 : 12);
            for (int c = 0; c < 3 && (tail || letter); c++) img.data[3 * (y * img.width + x) + c] = 40;
        }
    if (pageFromPhoto(&img, 0, &page) == 0) {
        PageText *texts = pageFindText(&page, &count);
        EXPECT(texts && count == 3 && texts[0].box.y1 < texts[1].box.y0 + 8 && texts[1].box.x1 - texts[1].box.x0 > 290,
               "lines that touch are parted");
        pageTextFree(texts, count);
        pageFree(&page);
    }

    // A deep shadow over the left half is not table
    img = photographSheet(0.0f, 0);
    for (int y = 0; y < img.height; y++)
        for (int x = 0; x < 300; x++)
            for (int c = 0; c < 3; c++) img.data[3 * (y * img.width + x) + c] = (uint8_t)(img.data[3 * (y * img.width + x) + c] * 2 / 5);
    if (pageFromPhoto(&img, 0, &page) == 0) {
        PageText *texts = pageFindText(&page, &count);
        int left = page.width, right = 0;
        for (int i = 0; i < count; i++) { if (texts[i].box.x0 < left) left = texts[i].box.x0; if (texts[i].box.x1 > right) right = texts[i].box.x1; }
        EXPECT(count >= 2 && right - left > 290, "text in the shadow is kept");
        pageTextFree(texts, count);
        pageFree(&page);
    }

    // Nor is a shadow that comes in from the side and is yellower than the sheet
    img = photographSheet(0.0f, 0);
    for (int y = 120; y < 260; y++)
        for (int x = 0; x < 300; x++)
            for (int c = 0; c < 3; c++) img.data[3 * (y * img.width + x) + c] = (unsigned char)(img.data[3 * (y * img.width + x) + c] * (c == 2 ? 29 : 40) / 100);
    if (pageFromPhoto(&img, 0, &page) == 0) {
        PageText *texts = pageFindText(&page, &count);
        int left = page.width, right = 0;
        for (int i = 0; i < count; i++) { if (texts[i].box.x0 < left) left = texts[i].box.x0; if (texts[i].box.x1 > right) right = texts[i].box.x1; }
        EXPECT(count >= 1 && right - left > 290, "text in a shadow of another colour is kept");
        pageTextFree(texts, count);
        pageFree(&page);
    }

    // A line of letters 10 high that drops by 12 from end to end
    enum { LONG = 300, HIGH = 24 };
    unsigned char *tilted = malloc(LONG * HIGH);
    if (tilted) {
        memset(tilted, 255, LONG * HIGH);
        for (int x = 0; x < LONG; x++) for (int y = 0; y < 10 && x % 10 < 5; y++) tilted[(y + 1 + x * 12 / LONG) * LONG + x] = 20;
        int levelled = levelLine(tilted, LONG, HIGH) == 0, first = HIGH, last = -1;
        for (int i = 0; i < LONG * HIGH; i++) if (tilted[i] < 128) { if (i / LONG < first) first = i / LONG; last = i / LONG; }
        EXPECT(levelled && last - first < 12 && last - first >= 9, "a sloping line is levelled and its letters stay whole");
        free(tilted);
    }

    char word[] = "a";
    float sure[] = { 1.0f };
    GlyphBox part = { 1, 2, 30, 14 };
    TextEdges edges = { .x = { 1 }, .top = { 2 }, .lowerX = { 3 }, .bottom = { 14 } };
    TextLine line = { .text = word, .confidence = sure, .box = part, .parts = &part, .partCount = 1, .edges = &edges };
    char *json = textLinesToJson(&line, 1, 40, 20);
    EXPECT(json && strstr(json, "\"parts\": [[1, 2, 30, 13]], \"edges\": [[[1, 2, 3, 14], [0, 0, 0, 0],") && strstr(json, "[0, 0, 0, 0]]]}\n]}"), "edges of text on a photograph as JSON");
    free(json);
    for (int n = 0; n < EDGE_POINTS; n++) edges.x[n] = edges.top[n] = edges.lowerX[n] = edges.bottom[n] = -1e38f;
    json = textLinesToJson(&line, 1, 40, 20);
    EXPECT(json && strlen(json) > EDGE_POINTS * 4 * 39 && strstr(json, "]]]}\n]}"), "numbers of any length fit in the JSON");
    free(json);

    unsigned char blank[3 * 20 * 20];
    memset(blank, 240, sizeof(blank));
    RawImage empty = { .width = 20, .height = 20, .channels = 3, .data = blank };
    int ok = pageFromPhoto(&empty, 0, &page) == 0;
    PageText *none = ok ? pageFindText(&page, &count) : NULL;
    EXPECT(ok && none && count == 0, "an empty sheet has no text");
    pageTextFree(none, count);
    if (ok) pageFree(&page);
    return g_failed;
}
