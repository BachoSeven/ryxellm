#ifndef LFM_OCR_OUTPUT_H
#define LFM_OCR_OUTPUT_H

#include "vision.h"
#include "streamer.h"

/* Write grounded Markdown with inline PNGs, or with relative links in a new folder. */
typedef struct {
    chat_streamer renderer;
    const lfm_image *image;
    char marker[128];
    size_t marker_len, marker_shown;
    int decoding_line, skip_space, figure_cols;
} lfm_ocr_stream;

int lfm_ocr_stream_write(lfm_ocr_stream *stream, const char *text, int len);
void lfm_ocr_stream_finish(lfm_ocr_stream *stream);
int lfm_ocr_debug_render(FILE *out, const char *markdown, const lfm_image *image, int figure_cols);
int lfm_ocr_write(const char *markdown, const lfm_image *image, const char *directory_stem);

#endif
