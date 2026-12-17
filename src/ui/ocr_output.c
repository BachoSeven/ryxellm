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

static void crop_rect(const xellm_image *image, const int box[4], int rect[4]) {
    for (int i = 0; i < 4; i++) {
        int dim = i % 2 ? image->height : image->width;
        rect[i] = (int)(((int64_t)box[i] * dim + (i >= 2 ? 999 : 0)) / 1000);
    }
}

static int write_crop(FILE *out, const xellm_image *image, const int box[4]) {
    int rect[4];
    crop_rect(image, box, rect);
    const uint8_t *pixels = image->rgb + ((size_t)rect[1] * image->width + rect[0]) * 3;
    return xellm_png_write(out, pixels, rect[2] - rect[0], rect[3] - rect[1], image->width * 3);
}

static int crop_png(const xellm_image *image, const int box[4], char **data, size_t *size) {
    FILE *png = open_memstream(data, size);
    if (!png) return -1;
    int rc = write_crop(png, image, box);
    if (fclose(png)) rc = -1;
    return rc;
}

static int write_inline_crop(FILE *out, const xellm_image *image, const int box[4]) {
    char *data = NULL;
    size_t size = 0;
    int rc = crop_png(image, box, &data, &size);
    if (!rc && (fputs("data:image/png;base64,", out) < 0 || xellm_base64_write(out, data, size))) rc = -1;
    free(data);
    return rc;
}

static void show_ocr_marker(xellm_ocr_stream *stream) {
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

static int emit_ocr_marker(xellm_ocr_stream *stream) {
    show_ocr_marker(stream);
    const size_t len = stream->marker_len, shown = stream->marker_shown;
    stream->marker[len] = '\0';
    stream->marker_len = stream->marker_shown = 0;
    size_t start, end;
    int box[4], visual;
    chat_streamer *renderer = &stream->renderer;
    if (!grounding_url(stream->marker, len, box, &start, &end, &visual)) {
        streamer_write(renderer, stream->marker + shown, (int)(len - shown));
        return 0;
    }

    if (!visual) return 0;
    stream->skip_space = 1;
    streamer_write(renderer, "\n", 1);
    const xellm_image *image = stream->image;
    int rect[4];
    crop_rect(image, box, rect);
    const uint8_t *pixels = image->rgb + ((size_t)rect[1] * image->width + rect[0]) * 3;
    streamer_clear_footer(renderer);
    const int rows = xellm_terminal_image(renderer->out, pixels, rect[2] - rect[0], rect[3] - rect[1],
                                        image->width * 3, 16, 2);
    if (rows < 0) return -1;
    renderer->total_lines += rows;
    renderer->conv_lines += rows;
    renderer->italic_caption = 1;
    streamer_reapply_styles(renderer);
    return 0;
}

int xellm_ocr_stream_write(xellm_ocr_stream *stream, const char *text, int len) {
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

void xellm_ocr_stream_finish(xellm_ocr_stream *stream) {
    show_ocr_marker(stream);
    if (stream->marker_len > stream->marker_shown)
        streamer_write(&stream->renderer, stream->marker + stream->marker_shown,
                       (int)(stream->marker_len - stream->marker_shown));
    streamer_finish(&stream->renderer);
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

static int write_markdown(FILE *out, int dir, unsigned *figures, const char *markdown, const xellm_image *image) {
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

int xellm_ocr_write_file(const char *markdown, const xellm_image *image, const char *path) {
    FILE *out = create_file(AT_FDCWD, path);
    if (!out) return -1;
    errno = 0;
    int rc = write_markdown(out, -1, NULL, markdown, image);
    int error = errno;
    if (fclose(out) && !rc) {
        rc = -1;
        error = errno;
    }
    if (rc) {
        unlink(path);
        errno = error ? error : EIO;
    }
    return rc;
}

int xellm_ocr_write(const char *markdown, const xellm_image *image, const char *stem) {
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
