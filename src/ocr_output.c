#define _GNU_SOURCE
#include "ocr_output.h"

#include <errno.h>
#include <fcntl.h>
#include <png.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int figure_url(const char *line, size_t len, int box[4], size_t *url_start, size_t *url_end) {
    static const char *labels[] = {"image", "chart", "header_image", "footer_image"};
    if (len < 6 || line[0] != '!' || line[1] != '[') return 0;
    const char *label_end = memchr(line + 2, ']', len - 2);
    if (!label_end || label_end + 1 >= line + len || label_end[1] != '(') return 0;
    size_t label_len = (size_t)(label_end - line - 2);
    if (label_len && label_end[-1] == '+') label_len--;
    int visual = 0;
    for (size_t i = 0; i < sizeof labels / sizeof *labels; i++)
        if (strlen(labels[i]) == label_len && !memcmp(line + 2, labels[i], label_len)) visual = 1;
    if (!visual) return 0;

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

static int write_crop(FILE *out, const lfm_image *image, const int box[4]) {
    const int x0 = (int)((int64_t)box[0] * image->width / 1000);
    const int y0 = (int)((int64_t)box[1] * image->height / 1000);
    const int x1 = (int)(((int64_t)box[2] * image->width + 999) / 1000);
    const int y1 = (int)(((int64_t)box[3] * image->height + 999) / 1000);
    png_image crop = { .version = PNG_IMAGE_VERSION, .width = x1 - x0, .height = y1 - y0,
                       .format = PNG_FORMAT_RGB };
    const uint8_t *pixels = image->rgb + ((size_t)y0 * image->width + x0) * 3;
    int ok = png_image_write_to_stdio(&crop, out, 0, pixels, image->width * 3, NULL);
    if (!ok) fprintf(stderr, "error: cannot encode OCR figure: %s\n", crop.message);
    png_image_free(&crop);
    return ok ? 0 : -1;
}

static int write_inline_crop(FILE *out, const lfm_image *image, const int box[4]) {
    static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char *data = NULL;
    size_t size = 0;
    FILE *png = open_memstream(&data, &size);
    if (!png) return -1;
    int rc = write_crop(png, image, box);
    if (fclose(png)) rc = -1;
    if (!rc && fputs("data:image/png;base64,", out) < 0) rc = -1;
    for (size_t i = 0; !rc && i < size; i += 3) {
        const size_t left = size - i;
        const uint8_t a = (uint8_t)data[i];
        const uint8_t b = left > 1 ? (uint8_t)data[i + 1] : 0;
        const uint8_t c = left > 2 ? (uint8_t)data[i + 2] : 0;
        const char encoded[4] = {alphabet[a >> 2], alphabet[((a & 3) << 4) | (b >> 4)],
                                 left > 1 ? alphabet[((b & 15) << 2) | (c >> 6)] : '=',
                                 left > 2 ? alphabet[c & 63] : '='};
        if (fwrite(encoded, 1, sizeof encoded, out) != sizeof encoded) rc = -1;
    }
    free(data);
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
        int box[4];
        if (figure_url(line, len, box, &start, &end)) {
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
