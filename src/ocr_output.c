#define _GNU_SOURCE
#include "ocr_output.h"
#include "sbuf.h"
#include "streamer.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <png.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/ioctl.h>
#include <unistd.h>

static int grounding_url(const char *line, size_t len, int box[4], size_t *url_start, size_t *url_end, int *visual) {
    static const char *labels[] = {"image", "chart", "header_image", "footer_image"};
    if (len < 6 || line[0] != '!' || line[1] != '[') return 0;
    const char *label_end = memchr(line + 2, ']', len - 2);
    if (!label_end || label_end + 1 >= line + len || label_end[1] != '(') return 0;
    size_t label_len = (size_t)(label_end - line - 2);
    if (label_len && label_end[-1] == '+') label_len--;
    *visual = 0;
    for (size_t i = 0; i < sizeof labels / sizeof *labels; i++)
        if (strlen(labels[i]) == label_len && !memcmp(line + 2, labels[i], label_len)) *visual = 1;

    const char *start = label_end + 2;
    int chars = 0;
    if (sscanf(start, "%4d , %4d , %4d , %4d )%n", &box[0], &box[1], &box[2], &box[3], &chars) != 4 ||
        chars <= 0 || start + chars > line + len)
        return 0;
    if (box[0] < 0 || box[1] < 0 || box[2] > 1000 || box[3] > 1000 ||
        box[0] >= box[2] || box[1] >= box[3]) return 0;
    *url_start = (size_t)(start - line);
    *url_end = *url_start + (size_t)chars - 1;
    return 1;
}

static void crop_rect(const lfm_image *image, const int box[4], int rect[4]) {
    for (int i = 0; i < 4; i++) {
        int dim = i % 2 ? image->height : image->width;
        rect[i] = (int)(((int64_t)box[i] * dim + (i >= 2 ? 999 : 0)) / 1000);
    }
}

static int write_crop(FILE *out, const lfm_image *image, const int box[4]) {
    int rect[4];
    crop_rect(image, box, rect);
    png_image crop = { .version = PNG_IMAGE_VERSION, .width = rect[2] - rect[0], .height = rect[3] - rect[1],
                       .format = PNG_FORMAT_RGB };
    const uint8_t *pixels = image->rgb + ((size_t)rect[1] * image->width + rect[0]) * 3;
    int ok = png_image_write_to_stdio(&crop, out, 0, pixels, image->width * 3, NULL);
    if (!ok) fprintf(stderr, "error: cannot encode OCR figure: %s\n", crop.message);
    png_image_free(&crop);
    return ok ? 0 : -1;
}

static int write_base64(FILE *out, const char *data, size_t size) {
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

static int crop_png(const lfm_image *image, const int box[4], char **data, size_t *size) {
    FILE *png = open_memstream(data, size);
    if (!png) return -1;
    int rc = write_crop(png, image, box);
    if (fclose(png)) rc = -1;
    return rc;
}

static int write_inline_crop(FILE *out, const lfm_image *image, const int box[4]) {
    char *data = NULL;
    size_t size = 0;
    int rc = crop_png(image, box, &data, &size);
    if (!rc && (fputs("data:image/png;base64,", out) < 0 || write_base64(out, data, size))) rc = -1;
    free(data);
    return rc;
}

typedef enum { GRAPHICS_NONE, GRAPHICS_KITTY, GRAPHICS_ITERM } graphics_protocol;

static graphics_protocol terminal_graphics(void) {
    const char *term = getenv("TERM");
    const char *program = getenv("TERM_PROGRAM");
    if (getenv("TMUX") || getenv("STY") || (term && (!strncmp(term, "screen", 6) || !strncmp(term, "tmux", 4))))
        return GRAPHICS_NONE;
    if (getenv("KITTY_WINDOW_ID") || getenv("GHOSTTY_RESOURCES_DIR") ||
        (term && (strstr(term, "kitty") || strstr(term, "ghostty"))) ||
        (program && !strcmp(program, "ghostty")))
        return GRAPHICS_KITTY;
    if (getenv("ITERM_SESSION_ID") || (program && (!strcmp(program, "iTerm.app") || !strcmp(program, "WezTerm"))))
        return GRAPHICS_ITERM;
    return GRAPHICS_NONE;
}

static int render_terminal_figure(graphics_protocol protocol, const lfm_image *image, const int box[4]) {
    int rect[4];
    crop_rect(image, box, rect);
    const int width = rect[2] - rect[0], height = rect[3] - rect[1];
    struct winsize ws = {0};
    ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws);
    const double cell_w = ws.ws_xpixel && ws.ws_col ? (double)ws.ws_xpixel / ws.ws_col : 8;
    const double cell_h = ws.ws_ypixel && ws.ws_row ? (double)ws.ws_ypixel / ws.ws_row : 16;
    int max_cols = ws.ws_col > 1 && ws.ws_col < 49 ? ws.ws_col - 1 : 48;
    int max_rows = ws.ws_row > 2 && ws.ws_row < 18 ? ws.ws_row - 2 : 16;
    const double scale = fmin(1.0, fmin(max_cols * cell_w / width, max_rows * cell_h / height));
    const int cols = (int)ceil(width * scale / cell_w);
    const int rows = (int)ceil(height * scale / cell_h);

    char *data = NULL;
    size_t size = 0;
    if (crop_png(image, box, &data, &size)) { free(data); return -1; }
    int rc = 0;
    if (protocol == GRAPHICS_KITTY) {
        /* Reserve the image rows before placing it, including at the bottom of the viewport. */
        for (int row = 0; row < rows; row++) fputc('\n', stdout);
        printf("\033[%dA", rows);
        for (size_t i = 0; i < size; i += 3072) {
            size_t count = size - i > 3072 ? 3072 : size - i;
            int more = i + count < size;
            if (i == 0) printf("\033_Ga=T,f=100,q=2,C=1,c=%d,r=%d,m=%d;", cols, rows, more);
            else printf("\033_Gm=%d;", more);
            rc = write_base64(stdout, data + i, count);
            fputs("\033\\", stdout);
            if (rc) break;
        }
        printf("\033[%dB", rows);
    } else if (size <= 750000) {
        printf("\033]1337;File=inline=1;width=%d;height=%d;preserveAspectRatio=1:", cols, rows);
        rc = write_base64(stdout, data, size);
        fputs("\007\n", stdout);
    } else {
        puts("[Figure preview exceeds terminal transfer limit]");
    }
    free(data);
    return rc;
}

static void render_ocr_line(const lfm_sbuf *line, const markdown_palette *palette,
                            int light, int *math_delimiter) {
    size_t start = 0;
    for (size_t i = 0; i < line->len; i++) {
        if (line->data[i] != '$' || (i && line->data[i - 1] == '\\')) continue;
        const int delimiter = i + 1 < line->len && line->data[i + 1] == '$' ? 2 : 1;
        if (*math_delimiter && *math_delimiter != delimiter) continue;
        if (*math_delimiter) {
            fwrite(line->data + start, 1, i - start + (size_t)delimiter, stdout);
            *math_delimiter = 0;
        } else {
            streamer_render_markdown_slice_src(stdout, line->data + start, NULL,
                                               (int)(i - start), palette, start == 0, light);
            fwrite(line->data + i, 1, (size_t)delimiter, stdout);
            *math_delimiter = delimiter;
        }
        i += (size_t)delimiter - 1;
        start = i + 1;
    }
    if (*math_delimiter) {
        fwrite(line->data + start, 1, line->len - start, stdout);
        if (*math_delimiter == 1) *math_delimiter = 0;
    } else {
        streamer_render_markdown_slice_src(stdout, line->data + start, NULL,
                                           (int)(line->len - start), palette, start == 0, light);
    }
}

int lfm_ocr_render_terminal(const char *markdown, const lfm_image *image) {
    const graphics_protocol protocol = terminal_graphics();
    const int light = streamer_detect_light_theme();
    const markdown_palette palette = streamer_get_palette(light, 0);
    lfm_sbuf safe = {0};
    int rc = 0, math_delimiter = 0;
    for (const char *line = markdown; *line;) {
        const char *nl = strchr(line, '\n');
        const size_t len = nl ? (size_t)(nl - line) + 1 : strlen(line);
        size_t start, end;
        int box[4], visual;
        const char *content = line;
        if (grounding_url(line, len, box, &start, &end, &visual)) {
            content = line + end + 1;
            while (content < line + len && (*content == ' ' || *content == '\t')) content++;
            if (visual && protocol != GRAPHICS_NONE) {
                if (render_terminal_figure(protocol, image, box)) { rc = -1; break; }
            } else if (visual) {
                fputs("[Figure] ", stdout);
            }
        }
        safe.len = 0;
        for (const char *p = content; p < line + len; p++) {
            const unsigned char c = (unsigned char)*p;
            if ((c >= 32 && c != 127) || c == '\n' || c == '\t') {
                if (lfm_sbuf_putc(&safe, (char)c)) { rc = -1; break; }
            }
        }
        if (rc) break;
        if (safe.len) render_ocr_line(&safe, &palette, light, &math_delimiter);
        if (!nl) fputc('\n', stdout);
        if (fflush(stdout)) { rc = -1; break; }
        line += len;
    }
    lfm_sbuf_free(&safe);
    return rc;
}

static FILE *create_file(int dir, const char *name) {
    int fd = openat(dir, name, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (fd < 0) return NULL;
    FILE *out = fdopen(fd, "wb");
    if (!out) {
        int error = errno;
        close(fd);
        unlinkat(dir, name, 0);
        errno = error;
    }
    return out;
}

static int write_markdown(FILE *out, int dir, unsigned *figures, const char *markdown, const lfm_image *image) {
    for (const char *line = markdown; *line;) {
        const char *nl = strchr(line, '\n');
        size_t len = nl ? (size_t)(nl - line) + 1 : strlen(line);
        size_t start, end;
        int box[4], visual;
        if (grounding_url(line, len, box, &start, &end, &visual) && visual) {
            if (fwrite(line, 1, start, out) != start) return -1;
            if (dir < 0) {
                if (write_inline_crop(out, image, box)) return -1;
            } else {
                char name[40];
                snprintf(name, sizeof name, "figure-%03u.png", *figures + 1);
                FILE *png = create_file(dir, name);
                if (!png) return -1;
                ++*figures;
                int rc = write_crop(png, image, box);
                if (fclose(png)) rc = -1;
                if (rc || fputs(name, out) < 0) return -1;
            }
            line += end;
            len -= end;
        }
        if (fwrite(line, 1, len, out) != len) return -1;
        line += len;
    }
    return 0;
}

int lfm_ocr_write(const char *markdown, const lfm_image *image, const char *stem) {
    unsigned figures = 0;
    if (!stem)
        return write_markdown(stdout, -1, &figures, markdown, image) || fflush(stdout) ? -1 : 0;

    char *name = NULL;
    if (asprintf(&name, "%s.md", stem) < 0) return -1;
    if (mkdir(stem, 0777)) {
        fprintf(stderr, "error: cannot create OCR directory '%s': %s\n", stem, strerror(errno));
        free(name);
        return -1;
    }
    int dir = open(stem, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    FILE *out = dir < 0 ? NULL : create_file(dir, name);
    int rc = -1;
    if (out) {
        rc = write_markdown(out, dir, &figures, markdown, image);
        if (fclose(out)) rc = -1;
        if (rc) unlinkat(dir, name, 0);
    }
    if (rc) {
        while (figures) {
            char png[40];
            snprintf(png, sizeof png, "figure-%03u.png", figures--);
            unlinkat(dir, png, 0);
        }
    }
    if (dir >= 0) close(dir);
    if (rc) rmdir(stem);
    else fprintf(stderr, "OCR output: %s/%s\n", stem, name);
    free(name);
    return rc;
}
