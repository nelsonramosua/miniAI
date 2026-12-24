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
    int channels;     ///< 1=grayscale, 3=RGB (from imageLoad(); others may have alpha last)
} RawImage;

/**
 * Loads an image in any format stb_image knows, such as PNG or JPEG. Photographs are turned upright as their
 * file says, and transparent parts are laid on white, or on black if what the image shows is light, so the
 * result has 1 or 3 channels.
 * @return The image, to free with imageFree(), or NULL with a message on failure.
 */
RawImage* imageLoad(const char *filename);

/**
 * Turns or mirrors an image.
 * @param img  Image; stays with the caller.
 * @param orientation  How the image lies, as photographs say it in their Exif data: 1 upright, 3 upside down, 6
 *     needs a quarter turn clockwise and 8 one counterclockwise; 2, 4, 5 and 7 are mirrored.
 * @return The upright image, to free with imageFree(), or NULL if out of memory.
 */
RawImage* imageOriented(const RawImage *img, int orientation);

/** How a JPEG photograph lies, as its Exif data says, for imageOriented(); 1 if it does not say or is no JPEG. */
int imageJpegOrientation(const char *filename);

/** Frees image memory. NULL is allowed. */
void imageFree(RawImage *img);

#endif
