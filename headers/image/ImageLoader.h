#ifndef IMAGE_LOADER_H
#define IMAGE_LOADER_H

#include <stdint.h>

typedef struct {
    uint8_t *data;    // Raw pixel data
    int width;
    int height;
    int channels;     // 1=grayscale, 3=RGB
} RawImage;

// Loads a PNG, JPEG or other image that stb_image knows. Photographs are turned upright as their
// file says, and transparent parts are laid on white, or on black if what the image shows is light,
// so the result has 1 or 3 channels. Returns NULL on failure.
RawImage* imageLoad(const char *filename);

// Frees image memory
void imageFree(RawImage *img);

#endif
