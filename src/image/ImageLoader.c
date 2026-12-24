/**
 * @file
 * @brief Loading of image files, with stb_image.
 */
#include "../../headers/image/ImageLoader.h"
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

/** Makes stb_image.h define its functions here. */
#define STB_IMAGE_IMPLEMENTATION
// Not our code: its conversions are its own business
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include "../../IO/external/stb_image.h"
#pragma GCC diagnostic pop

/** The two bytes of `d` at `p` as a number, in the order that `little` says. For Exif data. */
#define READ2(p) (little ? (size_t)d[p] | (size_t)d[(p) + 1] << 8 : (size_t)d[p] << 8 | d[(p) + 1])
/** The four bytes of `d` at `p` as a number, in the order that `little` says. For Exif data. */
#define READ4(p) (little ? READ2(p) | READ2((p) + 2) << 16 : READ2(p) << 16 | READ2((p) + 2))

int imageJpegOrientation(const char *filename) {
    enum { MOST = 1 << 16 };   // the tag stands in the first segments
    unsigned char *d = malloc(MOST);
    FILE *f = d ? fopen(filename, "rb") : NULL;
    size_t size = f ? fread(d, 1, MOST, f) : 0;
    int found = 1;
    if (f) fclose(f);
    for (size_t at = 2; size > 4 && d[0] == 0xFF && d[1] == 0xD8 && at + 4 <= size && d[at] == 0xFF && d[at + 1] != 0xDA; ) {
        size_t length = (size_t)d[at + 2] << 8 | d[at + 3], end = at + 2 + length, tiff = at + 10;
        if (length < 2) break;
        if (d[at + 1] == 0xE1 && end <= size && length >= 16 && memcmp(d + at + 4, "Exif\0\0", 6) == 0) {
            int little = d[tiff] == 'I';
            size_t list = READ4(tiff + 4);
            if (list > length || tiff + list + 2 > end) break;
            list += tiff;
            for (size_t k = 0, n = READ2(list); k < n && list + 2 + 12 * (k + 1) <= end; k++) {
                size_t entry = list + 2 + 12 * k;
                if (READ2(entry) != 0x0112) continue;
                size_t value = READ2(entry + 8);
                if (value >= 1 && value <= 8) found = (int)value;
            }
            break;
        }
        at = end;
    }
    free(d);
    return found;
}

RawImage* imageOriented(const RawImage *img, int orientation) {
    int w = img->width, h = img->height, c = img->channels, swap = orientation >= 5;
    int outW = swap ? h : w, outH = swap ? w : h;
    RawImage *turned = malloc(sizeof(RawImage));
    uint8_t *out = malloc((size_t)w * (size_t)h * (size_t)c);
    if (!turned || !out) { free(turned); free(out); return NULL; }
    for (int y = 0; y < outH; y++)
        for (int x = 0; x < outW; x++) {
            int u = swap ? y : x, v = swap ? x : y;   // where it is in the image given
            if (orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8) u = w - 1 - u;
            if (orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7) v = h - 1 - v;
            memcpy(out + ((ptrdiff_t)y * outW + x) * c, img->data + ((ptrdiff_t)v * w + u) * c, (size_t)c);
        }
    *turned = (RawImage){ .width = outW, .height = outH, .channels = c, .data = out };
    return turned;
}

/** Lays an image with transparent parts on white, or on black if what it shows is light. */
static void removeTransparency(RawImage *img) {
    int c = img->channels, colours = c - 1;
    if (c != 2 && c != 4) return;
    size_t total = (size_t)img->width * (size_t)img->height;
    double light = 0.0, weight = 0.0;
    int clear = 0;
    for (size_t i = 0; i < total; i++) {
        const uint8_t *p = img->data + i * (size_t)c;
        clear |= p[colours] < 128;
        light += (double)p[colours] * p[colours == 3 ? 1 : 0];
        weight += p[colours];
    }
    int paper = clear && weight > 0.0 && light / weight > 170.0 ? 0 : 255;
    for (size_t i = 0; i < total; i++) {
        const uint8_t *p = img->data + i * (size_t)c;
        int alpha = p[colours];
        for (int k = 0; k < colours; k++) img->data[i * (size_t)colours + (size_t)k] = (uint8_t)((p[k] * alpha + paper * (255 - alpha) + 127) / 255);
    }
    img->channels = colours;
}

RawImage* imageLoad(const char *filename) {
    RawImage *img = malloc(sizeof(RawImage));
    if (!img) { fprintf(stderr, "Error: could not alloc memory for a RawImage\n"); return NULL; }

    img->data = stbi_load(filename, &img->width, &img->height, &img->channels, 0);   // 0: as many channels as the file has
    if (!img->data) { fprintf(stderr, "Error loading image: %s\n", filename); free(img); return NULL; }
    int orientation = imageJpegOrientation(filename);
    if (orientation != 1) {
        RawImage *upright = imageOriented(img, orientation);
        imageFree(img);
        if (!upright) { fprintf(stderr, "Error: not enough memory to turn %s upright\n", filename); return NULL; }
        img = upright;
    }
    removeTransparency(img);
    return img;
}

void imageFree(RawImage *img) {
    if (img) {
        if (img->data) stbi_image_free(img->data);
        free(img);
    }
}
