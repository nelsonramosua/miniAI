/**
 * @file
 * @brief Writes PDF documents of images whose text can be searched, selected and copied.
 *
 * Each page shows the image, with the text that was read lying on it, invisible, word by word.
 */
#ifndef SEARCHABLE_PDF_H
#define SEARCHABLE_PDF_H

#include "models/LineReader.h"

/** A document being written. */
typedef struct SearchablePdf SearchablePdf;

/**
 * Starts a document. It is written beside `path`, which only changes when pdfClose() finds everything well.
 * @return The document, to finish with pdfClose(), or NULL with a message on failure.
 */
SearchablePdf* pdfCreate(const char *path);

/**
 * Adds a page.
 * @param pdf  Document.
 * @param img  Image, as loaded by imageLoad().
 * @param file  Where it was loaded from. JPEG files are put into the document as they are.
 * @param dpi  Pixels per inch, for the size of the page; 0 if not known, which makes its longer side that of A4.
 * @param lines,count  Text on the image, with places on it.
 * @return 0 on success, -1 on failure; pdfClose() then fails too.
 */
int pdfAddPage(SearchablePdf *pdf, const RawImage *img, const char *file, float dpi, const TextLine *lines, int count);

/**
 * Finishes the document and frees it.
 * @return 0 on success, -1 if anything could not be written or there are no pages; then there is no document.
 */
int pdfClose(SearchablePdf *pdf);

#endif // SEARCHABLE_PDF_H
