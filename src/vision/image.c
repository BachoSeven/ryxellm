#define _POSIX_C_SOURCE 200809L
#include "vision.h"
#include <strings.h>
#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNM
#define STBI_NO_STDIO
#define STBI_NO_GIF
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "vendor/stb_image.h"
#pragma GCC diagnostic pop

/* ---------- Image Decoding (PPM/PGM, PNG, JPEG, Base64 Data URL) ---------- */

void xellm_image_free(xellm_image *img) {
    if (!img) return;
    free(img->rgb);
    img->rgb = NULL;
    img->width = img->height = 0;
}

static int skip_ws_comments(const uint8_t *p, size_t len, size_t *pos) {
    while (*pos < len) {
        uint8_t c = p[*pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            (*pos)++;
        } else if (c == '#') {
            while (*pos < len && p[*pos] != '\n') (*pos)++;
        } else {
            break;
        }
    }
    return *pos < len ? 0 : -1;
}

static int read_pnm_int(const uint8_t *p, size_t len, size_t *pos, int *val) {
    if (skip_ws_comments(p, len, pos)) return -1;
    if (p[*pos] < '0' || p[*pos] > '9') return -1;
    long v = 0;
    while (*pos < len && p[*pos] >= '0' && p[*pos] <= '9') {
        v = v * 10 + (p[*pos] - '0');
        if (v > 65535) return -1;
        (*pos)++;
    }
    *val = (int)v;
    return 0;
}

static int decode_pnm(const uint8_t *p, size_t len, xellm_image *out) {
    if (len < 3 || p[0] != 'P') return -1;
    char kind = (char)p[1];
    if (kind != '2' && kind != '3' && kind != '5' && kind != '6') return -1;
    size_t pos = 2;
    int w = 0, h = 0, maxv = 0;
    if (read_pnm_int(p, len, &pos, &w) || read_pnm_int(p, len, &pos, &h) || read_pnm_int(p, len, &pos, &maxv))
        return -1;
    if (w < 1 || h < 1 || w > 32768 || h > 32768 || maxv < 1 || maxv > 255) return -1;
    size_t npix = (size_t)w * (size_t)h;
    uint8_t *rgb = malloc(npix * 3);
    if (!rgb) return -1;

    if (kind == '5' || kind == '6') {
        if (pos >= len || (p[pos] != ' ' && p[pos] != '\t' && p[pos] != '\r' && p[pos] != '\n')) {
            free(rgb); return -1;
        }
        pos++;
        size_t need = (kind == '6') ? npix * 3 : npix;
        if (len - pos < need) { free(rgb); return -1; }
        if (kind == '6') {
            if (maxv == 255) memcpy(rgb, p + pos, npix * 3);
            else for (size_t i = 0; i < npix * 3; i++) rgb[i] = (uint8_t)((p[pos + i] * 255) / maxv);
        } else {
            for (size_t i = 0; i < npix; i++) {
                uint8_t g = (maxv == 255) ? p[pos + i] : (uint8_t)((p[pos + i] * 255) / maxv);
                rgb[3 * i + 0] = g; rgb[3 * i + 1] = g; rgb[3 * i + 2] = g;
            }
        }
    } else {
        for (size_t i = 0; i < npix; i++) {
            if (kind == '3') {
                int r, g, b;
                if (read_pnm_int(p, len, &pos, &r) || read_pnm_int(p, len, &pos, &g) || read_pnm_int(p, len, &pos, &b)) {
                    free(rgb); return -1;
                }
                rgb[3 * i + 0] = (uint8_t)((r * 255) / maxv);
                rgb[3 * i + 1] = (uint8_t)((g * 255) / maxv);
                rgb[3 * i + 2] = (uint8_t)((b * 255) / maxv);
            } else {
                int g;
                if (read_pnm_int(p, len, &pos, &g)) { free(rgb); return -1; }
                uint8_t u = (uint8_t)((g * 255) / maxv);
                rgb[3 * i + 0] = u; rgb[3 * i + 1] = u; rgb[3 * i + 2] = u;
            }
        }
    }
    out->width = w; out->height = h; out->rgb = rgb;
    return 0;
}


int xellm_image_load_mem(const void *data, size_t len, xellm_image *out) {
    if (!data || !len || !out) return -1;
    memset(out, 0, sizeof *out);
    const uint8_t *p = (const uint8_t *)data;
    if (len >= 3 && p[0] == 'P') {
        if (decode_pnm(p, len, out) == 0) return 0;
    }
    int w = 0, h = 0, comp = 0;
    stbi_uc *rgb = stbi_load_from_memory((const stbi_uc *)p, (int)len, &w, &h, &comp, 3);
    if (!rgb || w <= 0 || h <= 0) {
        if (rgb) stbi_image_free(rgb);
        return -1;
    }
    out->width = w;
    out->height = h;
    out->rgb = rgb;
    return 0;
}

int xellm_image_load_file(const char *path, xellm_image *out) {
    if (!path || !out) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 256 * 1024 * 1024) { fclose(f); return -1; }
    rewind(f);
    uint8_t *buf = malloc((size_t)sz);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return -1; }
    fclose(f);
    int rc = xellm_image_load_mem(buf, (size_t)sz, out);
    free(buf);
    return rc;
}

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

int xellm_image_load_data_url(const char *url, xellm_image *out) {
    if (!url || !out) return -1;
    if (strncmp(url, "data:", 5) != 0) return xellm_image_load_file(url, out);
    const char *b64 = strstr(url, ";base64,");
    if (!b64) return -1;
    b64 += 8;
    size_t slen = strlen(b64);
    uint8_t *raw = malloc((slen / 4) * 3 + 4);
    if (!raw) return -1;
    size_t out_len = 0;
    uint32_t acc = 0; int bits = 0;
    for (size_t i = 0; i < slen; i++) {
        unsigned char c = (unsigned char)b64[i];
        if (c == '=' || c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        int v = b64_val(c);
        if (v < 0) { free(raw); return -1; }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            raw[out_len++] = (uint8_t)((acc >> bits) & 0xff);
        }
    }
    int rc = xellm_image_load_mem(raw, out_len, out);
    free(raw);
    return rc;
}

int xellm_image_resize(const xellm_image *src, int dst_w, int dst_h, xellm_image *out) {
    if (!src || !src->rgb || src->width <= 0 || src->height <= 0 || dst_w <= 0 || dst_h <= 0 || !out)
        return -1;
    uint8_t *rgb = malloc((size_t)dst_w * (size_t)dst_h * 3);
    if (!rgb) return -1;
    const int sw = src->width, sh = src->height;
    for (int y = 0; y < dst_h; y++) {
        float sy = ((float)y + 0.5f) * (float)sh / (float)dst_h - 0.5f;
        int y0 = (int)floorf(sy);
        float fy = sy - (float)y0;
        int y1 = y0 + 1;
        if (y0 < 0) { y0 = 0; fy = 0.0f; }
        if (y1 >= sh) y1 = sh - 1;
        for (int x = 0; x < dst_w; x++) {
            float sx = ((float)x + 0.5f) * (float)sw / (float)dst_w - 0.5f;
            int x0 = (int)floorf(sx);
            float fx = sx - (float)x0;
            int x1 = x0 + 1;
            if (x0 < 0) { x0 = 0; fx = 0.0f; }
            if (x1 >= sw) x1 = sw - 1;
            const uint8_t *p00 = src->rgb + ((size_t)y0 * sw + x0) * 3;
            const uint8_t *p10 = src->rgb + ((size_t)y0 * sw + x1) * 3;
            const uint8_t *p01 = src->rgb + ((size_t)y1 * sw + x0) * 3;
            const uint8_t *p11 = src->rgb + ((size_t)y1 * sw + x1) * 3;
            uint8_t *dst = rgb + ((size_t)y * dst_w + x) * 3;
            for (int c = 0; c < 3; c++) {
                float top = (float)p00[c] * (1.0f - fx) + (float)p10[c] * fx;
                float bot = (float)p01[c] * (1.0f - fx) + (float)p11[c] * fx;
                float v = top * (1.0f - fy) + bot * fy + 0.5f;
                dst[c] = (uint8_t)(v < 0.0f ? 0 : (v > 255.0f ? 255 : (int)v));
            }
        }
    }
    out->width = dst_w;
    out->height = dst_h;
    out->rgb = rgb;
    return 0;
}

int xellm_image_write_ppm(const xellm_image *img, const char *path) {
    if (!img || !img->rgb || img->width <= 0 || img->height <= 0 || !path) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    if (fprintf(f, "P6\n%d %d\n255\n", img->width, img->height) < 0) { fclose(f); return -1; }
    size_t nb = (size_t)img->width * (size_t)img->height * 3;
    int rc = (fwrite(img->rgb, 1, nb, f) == nb) ? 0 : -1;
    if (fclose(f) != 0) rc = -1;
    return rc;
}

static int run_pipe_read(const char *cmd, uint8_t **out_buf, size_t *out_len) {
    FILE *fp = popen(cmd, "r");
    if (!fp) return -1;
    size_t cap = 4096, len = 0;
    uint8_t *buf = malloc(cap);
    if (!buf) { pclose(fp); return -1; }
    for (;;) {
        if (len + 4096 > cap) {
            if (cap >= 64 * 1024 * 1024) { free(buf); pclose(fp); return -1; }
            cap *= 2;
            uint8_t *nb = realloc(buf, cap);
            if (!nb) { free(buf); pclose(fp); return -1; }
            buf = nb;
        }
        size_t n = fread(buf + len, 1, 4096, fp);
        len += n;
        if (n < 4096) break;
    }
    int st = pclose(fp);
    if (st != 0 || len == 0) { free(buf); return -1; }
    *out_buf = buf;
    *out_len = len;
    return 0;
}

static int try_clipboard_path_text(const uint8_t *buf, size_t len, xellm_image *out) {
    if (!buf || len == 0 || len > 4096) return -1;
    char tmp[4098];
    size_t n = len;
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ' || buf[n - 1] == '\t')) n--;
    size_t s = 0;
    while (s < n && (buf[s] == ' ' || buf[s] == '\t' || buf[s] == '\r' || buf[s] == '\n')) s++;
    /* For text/uri-list, use the first line */
    for (size_t i = s; i < n; i++) {
        if (buf[i] == '\n' || buf[i] == '\r') { n = i; break; }
    }
    if (n <= s) return -1;
    memcpy(tmp, buf + s, n - s);
    tmp[n - s] = 0;
    const char *p = tmp;
    if (strncmp(p, "file://", 7) == 0) {
        p += 7;
        /* Decode %XX sequences in-place for file:// URIs */
        char *dst = tmp;
        for (const char *q = p; *q; q++) {
            if (q[0] == '%' && q[1] && q[2]) {
                char hx[3] = { q[1], q[2], 0 };
                char *end = NULL;
                long v = strtol(hx, &end, 16);
                if (end == hx + 2) { *dst++ = (char)v; q += 2; continue; }
            }
            *dst++ = *q;
        }
        *dst = 0;
        p = tmp;
    }
    return xellm_image_load_file(p, out);
}

int xellm_image_load_clipboard(xellm_image *out, char *err, size_t err_cap) {
    if (!out) return -1;
    memset(out, 0, sizeof *out);
    int tried_tool = 0;

    if (getenv("WAYLAND_DISPLAY")) {
        uint8_t *types = NULL; size_t tlen = 0;
        if (run_pipe_read("wl-paste --list-types 2>/dev/null", &types, &tlen) == 0) {
            tried_tool = 1;
            char *tstr = malloc(tlen + 1);
            if (tstr) {
                memcpy(tstr, types, tlen); tstr[tlen] = 0;
                const char *mimes[] = {
                    "image/png", "image/jpeg", "image/x-portable-pixmap", "image/x-portable-graymap"
                };
                for (int i = 0; i < 4; i++) {
                    if (strstr(tstr, mimes[i])) {
                        char cmd[128];
                        snprintf(cmd, sizeof cmd, "wl-paste --no-newline --type %s 2>/dev/null", mimes[i]);
                        uint8_t *ibuf = NULL; size_t ilen = 0;
                        if (run_pipe_read(cmd, &ibuf, &ilen) == 0) {
                            int rc = xellm_image_load_mem(ibuf, ilen, out);
                            free(ibuf);
                            if (rc == 0) { free(tstr); free(types); return 0; }
                        }
                    }
                }
                free(tstr);
            }
            free(types);
            uint8_t *txt = NULL; size_t xlen = 0;
            if (run_pipe_read("wl-paste --no-newline 2>/dev/null", &txt, &xlen) == 0) {
                int rc = try_clipboard_path_text(txt, xlen, out);
                free(txt);
                if (rc == 0) return 0;
            }
        }
    }

    if (getenv("DISPLAY")) {
        uint8_t *targets = NULL; size_t tlen = 0;
        if (run_pipe_read("xclip -selection clipboard -t TARGETS -o 2>/dev/null", &targets, &tlen) == 0) {
            tried_tool = 1;
            char *tstr = malloc(tlen + 1);
            if (tstr) {
                memcpy(tstr, targets, tlen); tstr[tlen] = 0;
                const char *mimes[] = { "image/png", "image/jpeg" };
                for (int i = 0; i < 2; i++) {
                    if (strstr(tstr, mimes[i])) {
                        char cmd[128];
                        snprintf(cmd, sizeof cmd, "xclip -selection clipboard -t %s -o 2>/dev/null", mimes[i]);
                        uint8_t *ibuf = NULL; size_t ilen = 0;
                        if (run_pipe_read(cmd, &ibuf, &ilen) == 0) {
                            int rc = xellm_image_load_mem(ibuf, ilen, out);
                            free(ibuf);
                            if (rc == 0) { free(tstr); free(targets); return 0; }
                        }
                    }
                }
                free(tstr);
            }
            free(targets);
            uint8_t *txt = NULL; size_t xlen = 0;
            if (run_pipe_read("xclip -selection clipboard -o 2>/dev/null", &txt, &xlen) == 0) {
                int rc = try_clipboard_path_text(txt, xlen, out);
                free(txt);
                if (rc == 0) return 0;
            }
        } else {
            uint8_t *txt = NULL; size_t xlen = 0;
            if (run_pipe_read("xsel -ob 2>/dev/null", &txt, &xlen) == 0) {
                tried_tool = 1;
                int rc = try_clipboard_path_text(txt, xlen, out);
                free(txt);
                if (rc == 0) return 0;
            }
        }
    }

    if (err && err_cap) {
        if (!tried_tool)
            snprintf(err, err_cap, "[clipboard unavailable (install wl-paste for Wayland or xclip for X11)]");
        else
            snprintf(err, err_cap, "[clipboard does not contain a supported image or image path]");
    }
    return -1;
}
