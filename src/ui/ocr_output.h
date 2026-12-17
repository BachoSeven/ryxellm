#ifndef XELLM_OCR_OUTPUT_H
#define XELLM_OCR_OUTPUT_H

#include "vision.h"
#include "streamer.h"

/* Write grounded Markdown with inline PNGs, or with relative links in a new folder. */
typedef struct {
    chat_streamer renderer;
    const xellm_image *image;
    char marker[128];
    size_t marker_len, marker_shown;
    int decoding_line, skip_space;
} xellm_ocr_stream;

int xellm_ocr_stream_write(xellm_ocr_stream *stream, const char *text, int len);
void xellm_ocr_stream_finish(xellm_ocr_stream *stream);
int xellm_ocr_write(const char *markdown, const xellm_image *image, const char *directory_stem);
int xellm_ocr_write_file(const char *markdown, const xellm_image *image, const char *path);

#endif
