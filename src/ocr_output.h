#ifndef LFM_OCR_OUTPUT_H
#define LFM_OCR_OUTPUT_H

#include "vision.h"

/* Write grounded Markdown with inline PNGs, or with relative links in a new folder. */
int lfm_ocr_render_terminal(const char *markdown, const lfm_image *image);
int lfm_ocr_write(const char *markdown, const lfm_image *image, const char *directory_stem);

#endif
