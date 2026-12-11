#define _GNU_SOURCE
#include "terminal_image.h"

#include <math.h>
#include <png.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

typedef enum { GRAPHICS_NONE, GRAPHICS_KITTY, GRAPHICS_ITERM, GRAPHICS_SIXEL } graphics_protocol;

static graphics_protocol terminal_graphics(void) {
    const char *term = getenv("TERM");
    const char *program = getenv("TERM_PROGRAM");
    const char *choice = getenv("LFMX_IMAGE_PROTOCOL");
    if (choice) {
        if (!strcmp(choice, "none")) return GRAPHICS_NONE;
        if (!strcmp(choice, "kitty")) return GRAPHICS_KITTY;
        if (!strcmp(choice, "iterm")) return GRAPHICS_ITERM;
        if (!strcmp(choice, "sixel")) return GRAPHICS_SIXEL;
    }
    if (getenv("TMUX") || getenv("STY") ||
        (term && (!strcmp(term, "dumb") || !strncmp(term, "screen", 6) || !strncmp(term, "tmux", 4))))
        return GRAPHICS_NONE;
    if (getenv("KITTY_WINDOW_ID") || getenv("GHOSTTY_RESOURCES_DIR") ||
        (term && (strstr(term, "kitty") || strstr(term, "ghostty"))) ||
        (program && !strcmp(program, "ghostty")))
        return GRAPHICS_KITTY;
    if (getenv("ITERM_SESSION_ID") || (program && (!strcmp(program, "iTerm.app") || !strcmp(program, "WezTerm"))))
        return GRAPHICS_ITERM;
    if (term && (strstr(term, "sixel") || !strcmp(term, "foot") || !strcmp(term, "foot-extra") ||
                 !strcmp(term, "mlterm")))
        return GRAPHICS_SIXEL;
    return GRAPHICS_NONE;
}

int lfm_png_write(FILE *out, const uint8_t *rgb, int width, int height, int stride) {
    png_image image = { .version = PNG_IMAGE_VERSION, .width = width, .height = height,
                        .format = PNG_FORMAT_RGB };
    int ok = png_image_write_to_stdio(&image, out, 0, rgb, stride, NULL);
    png_image_free(&image);
    return ok ? 0 : -1;
}

int lfm_base64_write(FILE *out, const char *data, size_t size) {
    static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < size; i += 3) {
        const size_t left = size - i;
        const uint8_t a = (uint8_t)data[i];
        const uint8_t b = left > 1 ? (uint8_t)data[i + 1] : 0;
        const uint8_t c = left > 2 ? (uint8_t)data[i + 2] : 0;
        const char encoded[4] = {alphabet[a >> 2], alphabet[((a & 3) << 4) | (b >> 4)],
                                 left > 1 ? alphabet[((b & 15) << 2) | (c >> 6)] : '=',
                                 left > 2 ? alphabet[c & 63] : '='};
        if (fwrite(encoded, 1, sizeof encoded, out) != sizeof encoded) return -1;
    }
    return 0;
}

static int write_graphics_png(FILE *out, graphics_protocol protocol, const char *data, size_t size,
                              int cols, int rows) {
    if (protocol == GRAPHICS_ITERM) {
        fprintf(out, "\033]1337;File=inline=1;width=%d;height=%d;preserveAspectRatio=1:", cols, rows);
        int rc = lfm_base64_write(out, data, size);
        fputc('\007', out);
        return rc;
    }
    for (size_t i = 0; i < size; i += 3072) {
        size_t count = size - i > 3072 ? 3072 : size - i;
        int more = i + count < size;
        if (i == 0) fprintf(out, "\033_Ga=T,f=100,q=2,C=1,c=%d,r=%d,m=%d;", cols, rows, more);
        else fprintf(out, "\033_Gm=%d;", more);
        int rc = lfm_base64_write(out, data + i, count);
        fputs("\033\\", out);
        if (rc) return rc;
    }
    return 0;
}

enum { PREVIEW_WIDTH = 960, PREVIEW_HEIGHT = 720, SIXEL_COLORS = 64 };

static void write_sixel(FILE *out, const uint8_t *rgb, int width, int height, int stride) {
    unsigned char bands[SIXEL_COLORS][PREVIEW_WIDTH];
    fprintf(out, "\033P7;1q\"1;1;%d;%d", width, height);
    for (int color = 0; color < SIXEL_COLORS; color++) {
        fprintf(out, "#%d;2;%d;%d;%d", color, ((color >> 4) & 3) * 100 / 3,
                ((color >> 2) & 3) * 100 / 3, (color & 3) * 100 / 3);
    }
    for (int y = 0; y < height; y += 6) {
        int end[SIXEL_COLORS] = {0};
        memset(bands, 0, sizeof bands);
        for (int bit = 0; bit < 6 && y + bit < height; bit++) {
            const uint8_t *row = rgb + (size_t)(y + bit) * stride;
            for (int x = 0; x < width; x++) {
                const uint8_t *p = row + x * 3;
                int color = ((p[0] * 3 + 127) / 255) * 16 +
                            ((p[1] * 3 + 127) / 255) * 4 + (p[2] * 3 + 127) / 255;
                bands[color][x] |= (unsigned char)(1 << bit);
                if (x >= end[color]) end[color] = x + 1;
            }
        }
        for (int color = 0; color < SIXEL_COLORS; color++) {
            if (!end[color]) continue;
            fprintf(out, "#%d", color);
            for (int x = 0; x < end[color];) {
                int next = x + 1;
                while (next < end[color] && bands[color][next] == bands[color][x]) next++;
                int value = '?' + bands[color][x];
                if (next - x >= 4) fprintf(out, "!%d%c", next - x, value);
                else for (int i = x; i < next; i++) fputc(value, out);
                x = next;
            }
            fputc('$', out);
        }
        if (y + 6 < height) fputc('-', out);
    }
    fputs("\033\\", out);
}

int lfm_terminal_image(FILE *out, const uint8_t *rgb, int width, int height, int stride,
                       lfm_terminal_image_size limits, int *cols_out) {
    const int magnification = limits.magnification;
    int max_rows = limits.max_rows;
    if (!rgb || width <= 0 || height <= 0 || max_rows <= 0 || magnification <= 0 || !isatty(fileno(out))) return 0;
    const graphics_protocol protocol = terminal_graphics();
    if (protocol == GRAPHICS_NONE) return 0;

    struct winsize ws = {0};
    ioctl(fileno(out), TIOCGWINSZ, &ws);
    if (ws.ws_col == 1 || (ws.ws_row && ws.ws_row < 3)) return 0;
    const double cell_w = ws.ws_xpixel && ws.ws_col ? (double)ws.ws_xpixel / ws.ws_col : 8;
    const double cell_h = ws.ws_ypixel && ws.ws_row ? (double)ws.ws_ypixel / ws.ws_row : 16;
    int max_cols = limits.max_cols > 0 ? limits.max_cols : 48 * magnification;
    if (ws.ws_col && ws.ws_col <= max_cols) max_cols = ws.ws_col - 1;
    max_rows *= magnification;
    if (ws.ws_row && ws.ws_row < max_rows + 2) max_rows = ws.ws_row - 2;
    const double max_w = fmin(PREVIEW_WIDTH, max_cols * cell_w);
    const double max_h = fmin(PREVIEW_HEIGHT, max_rows * cell_h);
    const double display_scale = fmin(magnification, fmin(max_w / width, max_h / height));
    const int cols = (int)fmax(1.0, ceil(width * display_scale / cell_w));
    const int rows = (int)fmax(1.0, ceil(height * display_scale / cell_h));
    /* PNG protocols scale at display time. Keep their payloads compact, including iTerm's OSC limit. */
    const double raster_scale = protocol == GRAPHICS_SIXEL ? display_scale :
                                fmin(display_scale, fmin(1.0, fmin(600.0 / width, 360.0 / height)));
    const int w = (int)fmax(1.0, floor(width * raster_scale));
    const int h = (int)fmax(1.0, floor(height * raster_scale));

    uint8_t *small = NULL;
    if (w != width || h != height) {
        small = malloc((size_t)w * h * 3);
        if (!small) return -1;
        for (int y = 0; y < h; y++) {
            const uint8_t *row = rgb + (size_t)((int64_t)y * height / h) * stride;
            for (int x = 0; x < w; x++)
                memcpy(small + ((size_t)y * w + x) * 3, row + (size_t)((int64_t)x * width / w) * 3, 3);
        }
        rgb = small;
        stride = w * 3;
    }

    char *png = NULL;
    size_t size = 0;
    int rc = 0;
    if (protocol != GRAPHICS_SIXEL) {
        FILE *buffer = open_memstream(&png, &size);
        rc = buffer ? lfm_png_write(buffer, rgb, w, h, stride) : -1;
        if (buffer && fclose(buffer)) rc = -1;
    }

    if (!rc) {
        /* Reserve the rows first so a preview fits even at the scroll margin. */
        for (int row = 0; row < rows; row++) fputc('\n', out);
        fputs("\r\0337", out);
        fprintf(out, "\033[%dA", rows);
        if (protocol == GRAPHICS_SIXEL) write_sixel(out, rgb, w, h, stride);
        else rc = write_graphics_png(out, protocol, png, size, cols, rows);
        fputs("\0338", out);
        if (fflush(out)) rc = -1;
    }
    free(png);
    free(small);
    if (!rc && cols_out) *cols_out = cols;
    return rc ? -1 : rows;
}
