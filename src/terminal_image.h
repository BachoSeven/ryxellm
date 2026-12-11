#ifndef LFM_TERMINAL_IMAGE_H
#define LFM_TERMINAL_IMAGE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

int lfm_png_write(FILE *out, const uint8_t *rgb, int width, int height, int stride);
int lfm_base64_write(FILE *out, const char *data, size_t size);

typedef struct {
    int max_rows, magnification, max_cols;
} lfm_terminal_image_size;

/* Draw a strided RGB preview at the start of the current line.
 * A zero column limit uses the default for the magnification.
 * Returns the number of occupied rows, 0 if graphics are unavailable, or -1 on error.
 * Reports the occupied columns on success if cols_out is supplied. */
int lfm_terminal_image(FILE *out, const uint8_t *rgb, int width, int height,
                       int stride, lfm_terminal_image_size size, int *cols_out);

#endif
