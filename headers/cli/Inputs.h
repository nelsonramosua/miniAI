/**
 * @file
 * @brief The images a command is to read: files, folders of images and PDF documents.
 */
#ifndef INPUTS_H
#define INPUTS_H

#define INPUT_PDF_DPI 200   ///< Pixels per inch that the pages of PDF documents are drawn with

/** An image to read. */
typedef struct {
    const char *file;    ///< Image file to open
    const char *source;  ///< File it comes from, to show: the image itself or the PDF document
    int page;            ///< Page of the document, from 1, or 0 for images
} Input;

/**
 * Does something with an image.
 * @param input  Only valid during the call.
 * @param context  As given to inputsRead().
 * @return 0 on success, anything else on failure.
 */
typedef int (*InputReader)(const Input *input, void *context);

/** Whether the inputs may be more than one image: several of them, a folder or a PDF document. */
int inputsAreMany(char *const *paths, int count);

/**
 * Calls `read` for every image, in order. Of folders it takes the images and documents directly in them, by name.
 * Pages of PDF documents are drawn with pdftoppm (Poppler), which has to be installed, into a temporary folder.
 * @param paths,count  Files and folders.
 * @param read  Called for each image; if it fails, the others are still read.
 * @param context  Passed on to `read`.
 * @return How many could not be read, with messages for those that never reached `read`.
 */
int inputsRead(char *const *paths, int count, InputReader read, void *context);

#endif // INPUTS_H
