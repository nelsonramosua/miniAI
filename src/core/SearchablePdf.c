/**
 * @file
 * @brief Writes PDF documents of images whose text can be searched, selected and copied.
 */
#include "../../headers/core/SearchablePdf.h"
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/** Makes stb_image_write.h define its functions here. */
#define STB_IMAGE_WRITE_IMPLEMENTATION
/** Leaves out the functions of stb_image_write.h that open files. */
#define STBI_WRITE_NO_STDIO
// Not our code: its conversions are its own business
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include "../../IO/external/stb_image_write.h"
#pragma GCC diagnostic pop

#define LONG_SIDE 842.0f      ///< of A4, in points
#define PHOTO_BYTES 0.7f      ///< per pixel; images that take more without loss are stored as JPEG
#define PHOTO_QUALITY 88      ///< of that JPEG, up to 100
#define BASELINE 0.2f         ///< of the height of a line, from its lower edge
#define NEARLY_LEVEL 0.27f    ///< slope of words that are laid level, some 15 degrees
#define GLYPH_WIDTH 0.6f      ///< of the size of the letters, for all characters of Courier

enum { CATALOG = 1, PAGES, FONT, FIRST_FREE };   ///< Numbers of the objects every document has

/** A document being written. */
struct SearchablePdf {
    FILE *f;           ///< Open document
    char *path;        ///< Where it goes in the end
    char *part;        ///< Where it is written
    long *offsets;     ///< Where each object starts, by its number
    int objects;       ///< Numbers given out, with 0
    int *pages;        ///< Numbers of the pages
    int pageCount;     ///< How many
    int failed;        ///< Something went wrong
};

/** Bytes that grow. */
typedef struct {
    char *data;     ///< malloc'd
    size_t size;    ///< Bytes in use
    size_t room;    ///< Bytes there is room for
    int failed;     ///< Out of memory
} Bytes;

/** Adds data at the end. */
static void addBytes(Bytes *b, const void *data, size_t size) {
    if (b->failed) return;
    if (b->size + size > b->room) {
        size_t room = (b->size + size) * 2;
        char *grown = realloc(b->data, room);
        if (!grown) { b->failed = 1; return; }
        b->data = grown;
        b->room = room;
    }
    memcpy(b->data + b->size, data, size);
    b->size += size;
}

/** Adds formatted text, of up to 255 characters. */
static void addText(Bytes *b, const char *format, ...) {
    char text[256];
    va_list args;
    va_start(args, format);
    int length = vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    if (length < 0 || (size_t)length >= sizeof(text)) b->failed = 1;
    else addBytes(b, text, (size_t)length);
}

/** For stb_image_write. */
static void addImageBytes(void *context, void *data, int size) { addBytes(context, data, (size_t)size); }

/** Gives out the number of an object. @return It, or 0 if out of memory. */
static int newObject(SearchablePdf *pdf) {
    long *grown = realloc(pdf->offsets, ((size_t)pdf->objects + 1) * sizeof(long));
    if (!grown) { pdf->failed = 1; return 0; }
    pdf->offsets = grown;
    pdf->offsets[pdf->objects] = 0;
    return pdf->objects++;
}

/** Starts writing an object. */
static void beginObject(SearchablePdf *pdf, int number) {
    pdf->offsets[number] = ftell(pdf->f);
    fprintf(pdf->f, "%d 0 obj\n", number);
}

/** Writes an object that holds data. `entries` describes the data. */
static void writeStream(SearchablePdf *pdf, int number, const char *entries, const void *data, size_t size) {
    beginObject(pdf, number);
    fprintf(pdf->f, "<< %s /Length %zu >>\nstream\n", entries, size);
    if (fwrite(data, 1, size, pdf->f) != size) pdf->failed = 1;
    fputs("\nendstream\nendobj\n", pdf->f);
}

SearchablePdf* pdfCreate(const char *path) {
    SearchablePdf *pdf = calloc(1, sizeof(SearchablePdf));
    size_t length = strlen(path);
    if (!pdf) { fprintf(stderr, "Error: Out of memory\n"); return NULL; }
    pdf->path = malloc(length + 1);
    pdf->part = malloc(length + 5);
    pdf->offsets = calloc(FIRST_FREE, sizeof(long));
    pdf->objects = FIRST_FREE;
    int file = -1;
    if (pdf->path && pdf->part && pdf->offsets) {
        memcpy(pdf->path, path, length + 1);
        snprintf(pdf->part, length + 5, "%s.tmp", path);
        file = open(pdf->part, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        pdf->f = file >= 0 ? fdopen(file, "wb") : NULL;
    }
    if (!pdf->f) {
        fprintf(stderr, "Error: Could not write %s\n", path);
        if (file >= 0) close(file);
        free(pdf->path);
        free(pdf->part);
        free(pdf->offsets);
        free(pdf);
        return NULL;
    }
    fputs("%PDF-1.4\n%\xE2\xE3\xCF\xD3\n", pdf->f);   // bytes that show it is not a text file
    return pdf;
}

/** Reads a whole file. @return Whether it could be read. */
static int readFile(const char *path, Bytes *b) {
    char part[1 << 16];
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    for (size_t n; (n = fread(part, 1, sizeof(part), f)) > 0; ) addBytes(b, part, n);
    int ok = !ferror(f) && !b->failed;
    fclose(f);
    return ok;
}

/**
 * Size and colours of a JPEG file.
 * @param d,size  The file.
 * @param[out] width,height,colours  As stored, before it is turned upright.
 * @return Whether it is one that can go into a document.
 */
static int jpegSize(const unsigned char *d, size_t size, int *width, int *height, int *colours) {
    if (size < 4 || d[0] != 0xFF || d[1] != 0xD8) return 0;
    for (size_t at = 2; at + 10 <= size && d[at] == 0xFF; ) {
        int kind = d[at + 1];
        if (kind == 0xFF) { at++; continue; }   // filling
        if (kind >= 0xC0 && kind <= 0xC2) {
            *height = d[at + 5] << 8 | d[at + 6];
            *width = d[at + 7] << 8 | d[at + 8];
            *colours = d[at + 9];
            return d[at + 4] == 8 && (*colours == 1 || *colours == 3);
        }
        at += 2 + (size_t)(d[at + 2] << 8 | d[at + 3]);
    }
    return 0;
}

/** Writes the pixels as an image object: without loss or, if that takes too much room, as JPEG. */
static void writePixels(SearchablePdf *pdf, int number, const RawImage *img) {
    char entries[256];
    Bytes jpeg = {0};
    int length = 0, w = img->width, h = img->height, c = img->channels;
    const char *colours = c == 1 ? "DeviceGray" : "DeviceRGB";
    unsigned char *png = stbi_write_png_to_mem(img->data, (ptrdiff_t)w * c, w, h, c, &length);
    // One IDAT chunk follows the signature (8 bytes) and the header (25); its data is what PDF calls Flate with PNG predictors
    size_t size = png && length > 57 ? (size_t)png[33] << 24 | (size_t)png[34] << 16 | (size_t)png[35] << 8 | png[36] : 0;
    if (!png || size + 57 > (size_t)length) { pdf->failed = 1; STBIW_FREE(png); return; }
    if ((float)size > PHOTO_BYTES * (float)w * (float)h &&
        !(stbi_write_jpg_to_func(addImageBytes, &jpeg, w, h, c, img->data, PHOTO_QUALITY) && !jpeg.failed)) jpeg.size = 0;
    if (jpeg.size > 0 && jpeg.size < size) {   // always written with three colours
        snprintf(entries, sizeof(entries), "/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB "
                 "/BitsPerComponent 8 /Filter /DCTDecode", w, h);
        writeStream(pdf, number, entries, jpeg.data, jpeg.size);
    } else {
        snprintf(entries, sizeof(entries), "/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /%s /BitsPerComponent 8 "
                 "/Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors %d /Columns %d >>", w, h, colours, c, w);
        writeStream(pdf, number, entries, png + 41, size);
    }
    free(jpeg.data);
    STBIW_FREE(png);
}

/**
 * Writes the image object of a page.
 * @return How the image lies in it, as in imageOriented().
 */
static int writeImage(SearchablePdf *pdf, int number, const RawImage *img, const char *file) {
    Bytes jpeg = {0};
    int w = 0, h = 0, colours = 0, orientation = file ? imageJpegOrientation(file) : 1;
    int whole = file && readFile(file, &jpeg) && jpegSize((unsigned char*)jpeg.data, jpeg.size, &w, &h, &colours);
    if (whole && (orientation < 5 ? w == img->width && h == img->height : h == img->width && w == img->height)) {
        char entries[256];
        snprintf(entries, sizeof(entries), "/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /%s "
                 "/BitsPerComponent 8 /Filter /DCTDecode", w, h, colours == 1 ? "DeviceGray" : "DeviceRGB");
        writeStream(pdf, number, entries, jpeg.data, jpeg.size);
    } else {
        orientation = 1;
        writePixels(pdf, number, img);
    }
    free(jpeg.data);
    return orientation;
}

/** Where a corner of the stored image is on the upright one; all from 0 to 1, from the top left. */
static void uprightCorner(int orientation, float u, float v, float *x, float *y) {
    *x = orientation >= 5 ? v : u;
    *y = orientation >= 5 ? u : v;
    if (orientation == 2 || orientation == 3 || orientation == 6 || orientation == 7) *x = 1.0f - *x;
    if (orientation == 3 || orientation == 4 || orientation == 7 || orientation == 8) *y = 1.0f - *y;
}

/** Draws the image over the whole page. */
static void drawImage(Bytes *b, int orientation, float width, float height) {
    float x0, y0, x1, y1, x2, y2;
    uprightCorner(orientation, 0.0f, 1.0f, &x0, &y0);   // PDF images start at the lower left
    uprightCorner(orientation, 1.0f, 1.0f, &x1, &y1);
    uprightCorner(orientation, 0.0f, 0.0f, &x2, &y2);
    addText(b, "q %.2f %.2f %.2f %.2f %.2f %.2f cm /I Do Q\n", (x1 - x0) * width, (y0 - y1) * height,
            (x2 - x0) * width, (y0 - y2) * height, x0 * width, (1.0f - y0) * height);
}

/** Width a character usually has, in thousandths of the size of the letters: that of Helvetica. */
static int usualWidth(unsigned char c) {
    static const short WIDTHS[95] = {
        278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556,
        556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
        667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556,
        556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584
    };
    return c >= 32 && c < 127 ? WIDTHS[c - 32] : 556;
}

/** Edges of a part that is not on a photograph. One that is much taller than wide is read from the top down. */
static TextEdges straightEdges(GlyphBox box, int characters) {
    TextEdges e;
    float x0 = (float)box.x0, y0 = (float)box.y0, x1 = (float)box.x1 + 1.0f, y1 = (float)box.y1 + 1.0f;
    int down = characters > 2 && y1 - y0 > 2.0f * (x1 - x0);
    for (int k = 0; k < EDGE_POINTS; k++) {
        float t = (float)k / (EDGE_POINTS - 1);
        e.x[k] = down ? x1 : x0 + (x1 - x0) * t;
        e.top[k] = down ? y0 + (y1 - y0) * t : y0;
        e.lowerX[k] = down ? x0 : e.x[k];
        e.bottom[k] = down ? e.top[k] : y1;
    }
    return e;
}

/** A place along a part, from 0 to 1: on the baseline, and the way from there up to the height of the line. */
static void alongPart(const TextEdges *e, float t, float *x, float *y, float *upX, float *upY) {
    float at = fmaxf(0.0f, fminf(1.0f, t)) * (EDGE_POINTS - 1);
    int k = at >= EDGE_POINTS - 1 ? EDGE_POINTS - 2 : (int)at;
    float r = at - (float)k;
    float topX = e->x[k] + (e->x[k + 1] - e->x[k]) * r, topY = e->top[k] + (e->top[k + 1] - e->top[k]) * r;
    float lowX = e->lowerX[k] + (e->lowerX[k + 1] - e->lowerX[k]) * r, lowY = e->bottom[k] + (e->bottom[k + 1] - e->bottom[k]) * r;
    *upX = topX - lowX;
    *upY = topY - lowY;
    *x = lowX + *upX * BASELINE;
    *y = lowY + *upY * BASELINE;
}

/**
 * Lays the words of a part on the page.
 * @param b  Contents of the page, inside a text object.
 * @param text,length  One byte per character, in Windows-1252, which PDF calls WinAnsi.
 * @param e  Where they are on the image.
 * @param scale  Points per pixel.
 * @param height  Of the page, in points.
 */
static void addWords(Bytes *b, const char *text, int length, const TextEdges *e, float scale, float height) {
    float all = 0.0f, before = 0.0f;
    for (int i = 0; i < length; i++) all += (float)usualWidth((unsigned char)text[i]);
    for (int i = 0; i < length; ) {
        int end = i;
        float wide = 0.0f, gap = 0.0f, x0, y0, x1, y1, upX, upY, ignoredX, ignoredY;
        while (end < length && text[end] != ' ') wide += (float)usualWidth((unsigned char)text[end++]);
        int next = end;
        while (next < length && text[next] == ' ') gap += (float)usualWidth((unsigned char)text[next++]);
        alongPart(e, before / all, &x0, &y0, &ignoredX, &ignoredY);
        alongPart(e, (before + wide) / all, &x1, &y1, &ignoredX, &ignoredY);
        alongPart(e, (before + wide / 2.0f) / all, &ignoredX, &ignoredY, &upX, &upY);
        float dx = x1 - x0, dy = y1 - y0, long_ = hypotf(dx, dy), size = hypotf(upX, upY);
        if (fabsf(dy) < NEARLY_LEVEL * dx) {   // programs that take out the text break sloping words apart
            y0 = (y0 + y1) / 2.0f;
            dy = 0.0f;
            long_ = dx;
        }
        if (end > i && long_ > 0.01f && size > 0.01f) {
            float each = scale / (GLYPH_WIDTH * (float)(end - i));   // so that the word is as long as on the image
            addText(b, "%.4f %.4f %.4f %.4f %.2f %.2f Tm (", dx * each, -dy * each, dy / long_ * size * scale,
                    dx / long_ * size * scale, x0 * scale, height - y0 * scale);
            for (int k = i; k < end; k++) {
                unsigned char c = (unsigned char)text[k];
                if (c < 32 || c > 126 || c == '(' || c == ')' || c == '\\') addText(b, "\\%03o", c);
                else addBytes(b, &text[k], 1);
            }
            addText(b, " ) Tj\n");
        }
        before += wide + gap;
        i = next;
    }
}

int pdfAddPage(SearchablePdf *pdf, const RawImage *img, const char *file, float dpi, const TextLine *lines, int count) {
    int page = newObject(pdf), contents = newObject(pdf), image = newObject(pdf);
    int *pages = realloc(pdf->pages, ((size_t)pdf->pageCount + 1) * sizeof(int));
    if (pages) pdf->pages = pages;
    if (!page || !contents || !image || !pages) { pdf->failed = 1; return -1; }
    pdf->pages[pdf->pageCount++] = page;

    float longer = (float)(img->width > img->height ? img->width : img->height);
    float scale = dpi > 0.0f ? 72.0f / dpi : LONG_SIDE / longer;
    float width = (float)img->width * scale, height = (float)img->height * scale;
    Bytes b = {0};
    drawImage(&b, writeImage(pdf, image, img, file), width, height);
    addText(&b, "BT /F 1 Tf 3 Tr\n");   // 3: invisible
    for (int i = 0; i < count; i++)
        for (int p = 0; p < lines[i].partCount; p++) {
            const TextLine *line = &lines[i];
            int start = line->starts[p], end = p + 1 < line->partCount ? line->starts[p + 1] : (int)strlen(line->text);
            TextEdges edges = line->edges ? line->edges[p] : straightEdges(line->parts[p], end - start);
            addWords(&b, line->text + start, end - start, &edges, scale, height);
        }
    addText(&b, "ET\n");
    if (b.failed) pdf->failed = 1;
    else writeStream(pdf, contents, "", b.data, b.size);
    free(b.data);

    beginObject(pdf, page);
    fprintf(pdf->f, "<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.2f %.2f] /Contents %d 0 R "
            "/Resources << /Font << /F %d 0 R >> /XObject << /I %d 0 R >> >> >>\nendobj\n",
            PAGES, width, height, contents, FONT, image);
    if (ferror(pdf->f)) pdf->failed = 1;
    return pdf->failed ? -1 : 0;
}

int pdfClose(SearchablePdf *pdf) {
    FILE *f = pdf->f;
    beginObject(pdf, CATALOG);
    fprintf(f, "<< /Type /Catalog /Pages %d 0 R >>\nendobj\n", PAGES);
    beginObject(pdf, PAGES);
    fprintf(f, "<< /Type /Pages /Count %d /Kids [", pdf->pageCount);
    for (int i = 0; i < pdf->pageCount; i++) fprintf(f, "%d 0 R\n", pdf->pages[i]);
    fputs("] >>\nendobj\n", f);
    beginObject(pdf, FONT);
    fputs("<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>\nendobj\n", f);
    long table = ftell(f);
    fprintf(f, "xref\n0 %d\n0000000000 65535 f \n", pdf->objects);
    for (int i = 1; i < pdf->objects; i++) fprintf(f, "%010ld 00000 n \n", pdf->offsets[i]);
    fprintf(f, "trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%ld\n%%%%EOF\n", pdf->objects, CATALOG, table);

    int failed = pdf->failed || pdf->pageCount == 0 || table < 0 || ferror(f);
    if (fclose(f) != 0) failed = 1;
    if (!failed && rename(pdf->part, pdf->path) != 0) failed = 1;
    if (failed) {
        fprintf(stderr, "Error: Could not write %s\n", pdf->path);
        remove(pdf->part);
    }
    free(pdf->path);
    free(pdf->part);
    free(pdf->offsets);
    free(pdf->pages);
    free(pdf);
    return failed ? -1 : 0;
}
