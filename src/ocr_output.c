#define _GNU_SOURCE
#include "ocr_output.h"
#include "sbuf.h"
#include "streamer.h"
#include "terminal_image.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int grounding_url(const char *line, size_t len, int box[4], size_t *url_start,
                         size_t *url_end, int *visual, size_t *type_len) {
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
    if (url_start) *url_start = (size_t)(start - line);
    if (url_end) *url_end = (size_t)(start - line) + (size_t)chars - 1;
    if (type_len) *type_len = label_len;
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

static void show_ocr_marker(lfm_ocr_stream *stream) {
    size_t n = stream->marker_len - stream->marker_shown;
    if (stream->marker_len < 2 || stream->marker[1] != '[' || !n) return;
    chat_streamer *renderer = &stream->renderer;
    renderer->dim_literal = 1;
    streamer_reapply_styles(renderer);
    streamer_write(renderer, stream->marker + stream->marker_shown, (int)n);
    renderer->dim_literal = 0;
    fputs("\033[22m", renderer->out);
    streamer_reapply_styles(renderer);
    stream->marker_shown = stream->marker_len;
}

static int emit_ocr_marker(lfm_ocr_stream *stream) {
    show_ocr_marker(stream);
    const size_t len = stream->marker_len, shown = stream->marker_shown;
    stream->marker[len] = '\0';
    stream->marker_len = stream->marker_shown = 0;
    size_t start, end;
    int box[4], visual;
    chat_streamer *renderer = &stream->renderer;
    if (!grounding_url(stream->marker, len, box, &start, &end, &visual, NULL)) {
        streamer_write(renderer, stream->marker + shown, (int)(len - shown));
        return 0;
    }

    if (!visual) return 0;
    stream->skip_space = 1;
    streamer_write(renderer, "\n", 1);
    const lfm_image *image = stream->image;
    int rect[4];
    crop_rect(image, box, rect);
    const uint8_t *pixels = image->rgb + ((size_t)rect[1] * image->width + rect[0]) * 3;
    streamer_clear_footer(renderer);
    int cols = 0;
    const int rows = lfm_terminal_image(renderer->out, pixels, rect[2] - rect[0], rect[3] - rect[1],
                                        image->width * 3,
                                        (lfm_terminal_image_size){ .max_rows = 16, .magnification = 2 }, &cols);
    if (rows < 0) return -1;
    if (cols > stream->figure_cols) stream->figure_cols = cols;
    renderer->total_lines += rows;
    renderer->conv_lines += rows;
    renderer->italic_caption = 1;
    streamer_reapply_styles(renderer);
    return 0;
}

int lfm_ocr_stream_write(lfm_ocr_stream *stream, const char *text, int len) {
    while (len > 0) {
        const char *newline = memchr(text, '\n', (size_t)len);
        int n = newline ? (int)(newline - text) : len;
        if (!stream->decoding_line && n && (stream->marker_len || *text == '!')) {
            while (n > 0 && stream->marker_len < sizeof(stream->marker) - 1) {
                char c = *text;
                if ((unsigned char)c < 32 || c == 127) break;
                stream->marker[stream->marker_len++] = c;
                text++;
                n--;
                len--;
                if ((stream->marker_len == 2 && c != '[') || c == ')') break;
            }
            if (!n && !newline && stream->marker_len < sizeof(stream->marker) - 1 &&
                stream->marker[stream->marker_len - 1] != ')' &&
                (stream->marker_len != 2 || stream->marker[1] == '[')) {
                show_ocr_marker(stream);
                return fflush(stream->renderer.out);
            }
            if (emit_ocr_marker(stream)) return -1;
            stream->decoding_line = 1;
        } else if (newline && stream->marker_len) {
            if (emit_ocr_marker(stream)) return -1;
        }
        if (stream->skip_space) {
            while (n > 0 && (*text == ' ' || *text == '\t')) { text++; n--; len--; }
            if (n || newline) stream->skip_space = 0;
        }
        if (n) stream->decoding_line = 1;
        for (int off = 0; off < n;) {
            char safe[256];
            int count = 0;
            while (off < n && count < (int)sizeof safe) {
                const unsigned char c = (unsigned char)text[off++];
                if ((c >= 32 && c != 127) || c == '\t') safe[count++] = (char)c;
            }
            streamer_write(&stream->renderer, safe, count);
        }
        text += n;
        len -= n;
        if (newline) {
            if (stream->renderer.italic_caption) {
                stream->renderer.italic_caption = 0;
                fputs("\033[23m", stream->renderer.out);
            }
            streamer_write(&stream->renderer, "\n", 1);
            stream->decoding_line = 0;
            text++;
            len--;
        }
    }
    return fflush(stream->renderer.out);
}

void lfm_ocr_stream_finish(lfm_ocr_stream *stream) {
    show_ocr_marker(stream);
    if (stream->marker_len > stream->marker_shown)
        streamer_write(&stream->renderer, stream->marker + stream->marker_shown,
                       (int)(stream->marker_len - stream->marker_shown));
    streamer_finish(&stream->renderer);
}

static const uint8_t *overlay_color(const char *label, size_t len, int visual) {
    static const uint8_t gray[] = {119, 112, 108}, blue[] = {42, 99, 234},
                         orange[] = {216, 118, 14}, teal[] = {21, 147, 135},
                         purple[] = {123, 61, 236};
    if (visual) return purple;
    if ((len == 6 && !memcmp(label, "header", 6)) ||
        (len == 6 && !memcmp(label, "footer", 6))) return gray;
    if (len == 5 && !memcmp(label, "title", 5)) return orange;
    if ((len == 7 && !memcmp(label, "formula", 7)) ||
        (len == 5 && !memcmp(label, "table", 5))) return teal;
    return blue;
}

static void paint_rect(lfm_image *image, int x0, int y0, int x1, int y1, const uint8_t color[3]) {
    if (x1 > image->width) x1 = image->width;
    if (y1 > image->height) y1 = image->height;
    if (x0 >= x1 || y0 >= y1) return;
    for (int y = y0; y < y1; y++) {
        uint8_t *pixel = image->rgb + ((size_t)y * image->width + x0) * 3;
        for (int x = x0; x < x1; x++, pixel += 3) memcpy(pixel, color, 3);
    }
}

/* Five-bit rows for the uppercase labels shown on the overlay. */
static const uint8_t overlay_letters[26][7] = {
    {14,17,17,31,17,17,17}, {30,17,17,30,17,17,30}, {14,17,16,16,16,17,14},
    {30,17,17,17,17,17,30}, {31,16,16,30,16,16,31}, {31,16,16,30,16,16,16},
    {14,17,16,23,17,17,15}, {17,17,17,31,17,17,17}, {14,4,4,4,4,4,14},
    {7,2,2,2,18,18,12},    {17,18,20,24,20,18,17}, {16,16,16,16,16,16,31},
    {17,27,21,21,17,17,17}, {17,25,21,19,17,17,17}, {14,17,17,17,17,17,14},
    {30,17,17,30,16,16,16}, {14,17,17,17,21,18,13}, {30,17,17,30,20,18,17},
    {15,16,16,14,1,1,30},   {31,4,4,4,4,4,4},       {17,17,17,17,17,17,14},
    {17,17,17,17,17,10,4},  {17,17,17,21,21,21,10}, {17,17,10,4,10,17,17},
    {17,17,10,4,4,4,4},     {31,1,2,4,8,16,31},
};

typedef struct { int x, y, w, h; } overlay_label;

static void draw_label(lfm_image *image, int x, int y, const char *label, size_t len,
                       const uint8_t color[3], int scale, overlay_label *labels, size_t *count) {
    if (!len) return;
    static const uint8_t white[] = {255, 255, 255};
    const int max_chars = image->width / (6 * scale) - 1;
    if (max_chars <= 0) return;
    if (len > (size_t)max_chars) len = (size_t)max_chars;
    const int w = ((int)len * 6 + 3) * scale, h = 9 * scale;
    if (x + w > image->width) x = image->width - w;
    y = y >= h ? y - h : y;
    const int start_x = x;
    for (size_t i = 0; i < *count;) {
        const overlay_label *other = &labels[i++];
        if (x >= other->x + other->w || x + w <= other->x ||
            y >= other->y + other->h || y + h <= other->y) continue;
        x = other->x + other->w + scale;
        if (x + w > image->width) {
            x = start_x;
            y = other->y + other->h + scale;
            if (y + h > image->height) return;
        }
        i = 0;
    }
    labels[(*count)++] = (overlay_label){x, y, w, h};
    paint_rect(image, x, y, x + w, y + h, color);
    x += 2 * scale;
    y += scale;
    for (size_t i = 0; i < len; i++, x += 6 * scale) {
        int c = toupper((unsigned char)label[i]);
        for (int row = 0; row < 7; row++) {
            int bits = c >= 'A' && c <= 'Z' ? overlay_letters[c - 'A'][row] :
                       (c == '_' && row == 6) ? 31 : 0;
            for (int col = 0; col < 5; col++)
                if (bits & (16 >> col))
                    paint_rect(image, x + col * scale, y + row * scale,
                               x + (col + 1) * scale, y + (row + 1) * scale, white);
        }
    }
}

int lfm_ocr_debug_render(FILE *out, const char *markdown, const lfm_image *image, int figure_cols) {
    lfm_image page = {0};
    overlay_label *labels = NULL;
    size_t label_count = 0;
    const int long_edge = image->width > image->height ? image->width : image->height;
    const int limit = 960;
    const int edge = long_edge < limit ? long_edge : limit;
    const int stroke = edge >= 600 ? 3 : 2;
    const int scale = edge >= 240 ? edge / 240 : 1;
    for (const char *line = markdown; *line;) {
        const char *nl = strchr(line, '\n');
        const size_t len = nl ? (size_t)(nl - line) : strlen(line);
        int box[4], visual;
        size_t label_len;
        if (grounding_url(line, len, box, NULL, NULL, &visual, &label_len)) {
            if (!page.rgb) {
                int w = (int)(((int64_t)image->width * edge + long_edge - 1) / long_edge);
                int h = (int)(((int64_t)image->height * edge + long_edge - 1) / long_edge);
                size_t lines = 1;
                for (const char *p = line; (p = strchr(p, '\n')); p++) lines++;
                labels = calloc(lines, sizeof *labels);
                if (!labels || lfm_image_resize(image, w, h, &page)) {
                    free(labels);
                    return -1;
                }
            }
            int rect[4];
            crop_rect(&page, box, rect);
            const uint8_t *color = overlay_color(line + 2, label_len, visual);
            int x0 = rect[0], y0 = rect[1], x1 = rect[2], y1 = rect[3];
            int dx = x1 - x0 < stroke ? x1 - x0 : stroke;
            int dy = y1 - y0 < stroke ? y1 - y0 : stroke;
            paint_rect(&page, x0, y0, x1, y0 + dy, color);
            paint_rect(&page, x0, y1 - dy, x1, y1, color);
            paint_rect(&page, x0, y0, x0 + dx, y1, color);
            paint_rect(&page, x1 - dx, y0, x1, y1, color);
            draw_label(&page, x0, y0, line + 2, label_len, color, scale, labels, &label_count);
        }
        line += len + (nl != NULL);
    }
    free(labels);
    if (!page.rgb) return 0;
    const lfm_terminal_image_size size = {
        .max_rows = 32, .magnification = 3, .max_cols = (figure_cols * 3 + 1) / 2,
    };
    int rows = lfm_terminal_image(out, page.rgb, page.width, page.height, page.width * 3, size, NULL);
    lfm_image_free(&page);
    return rows < 0 ? -1 : 0;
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
        if (grounding_url(line, len, box, &start, &end, &visual, NULL) && visual) {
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
