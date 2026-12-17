#ifndef XELLM_TERMINAL_IMAGE_H
#define XELLM_TERMINAL_IMAGE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

int xellm_png_write(FILE *out, const uint8_t *rgb, int width, int height, int stride);
int xellm_base64_write(FILE *out, const char *data, size_t size);

/* Draw a strided RGB preview at the start of the current line.
 * Returns the number of occupied rows, 0 if graphics are unavailable, or -1 on error. */
int xellm_terminal_image(FILE *out, const uint8_t *rgb, int width, int height,
                       int stride, int max_rows, int magnification);

#endif
