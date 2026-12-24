/**
 * @file
 * @brief Loading of image files.
 */
#ifndef IMAGE_LOADER_H
#define IMAGE_LOADER_H

#include <stdint.h>

/** An image as loaded, row by row, with the channels of a pixel side by side. */
typedef struct {
    uint8_t *data;    ///< Raw pixel data
    int width;        ///< In pixels
    int height;       ///< In pixels
    int channels;     ///< 1=grayscale, 2=grayscale and alpha, 3=RGB, 4=RGBA
} RawImage;

/**
 * Loads an image in any format stb_image knows, such as PNG or JPEG, with the channels it has.
 * @return The image, to free with imageFree(), or NULL with a message on failure.
 */
RawImage* imageLoad(const char *filename);

/** Frees image memory. NULL is allowed. */
void imageFree(RawImage *img);

#endif