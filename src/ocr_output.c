#define _GNU_SOURCE
#include "ocr_output.h"
#include "sbuf.h"
#include "streamer.h"
#include "terminal_image.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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
    const uint8_t *pixels = image->rgb + ((size_t)rect[1] * image->width + rect[0]) * 3;
    return lfm_png_write(out, pixels, rect[2] - rect[0], rect[3] - rect[1], image->width * 3);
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
    if (!rc && (fputs("data:image/png;base64,", out) < 0 || lfm_base64_write(out, data, size))) rc = -1;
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
            if (visual) {
                int rect[4];
                crop_rect(image, box, rect);
                const uint8_t *pixels = image->rgb + ((size_t)rect[1] * image->width + rect[0]) * 3;
                const int rows = lfm_terminal_image(stdout, pixels, rect[2] - rect[0], rect[3] - rect[1],
                                                    image->width * 3, 16);
                if (rows < 0) { rc = -1; break; }
                if (!rows) fputs("[Figure] ", stdout);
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
