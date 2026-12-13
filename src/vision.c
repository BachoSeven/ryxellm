#define _POSIX_C_SOURCE 200809L
#include "vision.h"
#include "gguf.h"
#include "gpu.h"
#include "pool.h"
#include "quant.h"
#include <strings.h>
#include <dirent.h>
#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNM
#define STBI_NO_STDIO
#include "vendor/stb_image.h"

/* ---------- Image Decoding (PPM/PGM, PNG, JPEG, Base64 Data URL) ---------- */

void lfm_image_free(lfm_image *img) {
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

static int decode_pnm(const uint8_t *p, size_t len, lfm_image *out) {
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


int lfm_image_load_mem(const void *data, size_t len, lfm_image *out) {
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

int lfm_image_load_file(const char *path, lfm_image *out) {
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
    int rc = lfm_image_load_mem(buf, (size_t)sz, out);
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

int lfm_image_load_data_url(const char *url, lfm_image *out) {
    if (!url || !out) return -1;
    if (strncmp(url, "data:", 5) != 0) return lfm_image_load_file(url, out);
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
    int rc = lfm_image_load_mem(raw, out_len, out);
    free(raw);
    return rc;
}

int lfm_image_resize(const lfm_image *src, int dst_w, int dst_h, lfm_image *out) {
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

int lfm_image_write_ppm(const lfm_image *img, const char *path) {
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

static int try_clipboard_path_text(const uint8_t *buf, size_t len, lfm_image *out) {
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
    return lfm_image_load_file(p, out);
}

int lfm_image_load_clipboard(lfm_image *out, char *err, size_t err_cap) {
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
                            int rc = lfm_image_load_mem(ibuf, ilen, out);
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
                            int rc = lfm_image_load_mem(ibuf, ilen, out);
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

/* ---------- Vision Model Struct & GGUF Binding ---------- */

typedef struct {
    const void *w; /* block_q8_0*, uint16_t* (F16), or float* (F32) */
    int in, out, type;
    qmat qm;       /* GPU repacked descriptor (Q8_0 qs/d or FP16 fp16_b in USM) */
} vis_mat;

typedef struct {
    int is_conv;
    const float *ln1, *ln2, *ln1_b, *ln2_b;
    const float *qkv_b, *o_b, *up_b, *down_b;
    /* conv2d block */
    vis_mat conv_in, conv_out;
    const float *conv_spatial; /* [3 * 3 * E] (F32, ch-major: c*9 + ky*3 + kx) */
    /* attn block */
    vis_mat q, k, v, o;
    const float *q_norm, *k_norm;
    /* ffn */
    vis_mat ffn_gate, ffn_up, ffn_down;
} vis_layer;

struct lfm_vision {
    gguf_file gf;
    int gf_open;
    pool *pool;
    int patch_size, merge_size;
    int n_embd, n_ff, n_layer, n_head, n_kv_head, head_dim;
    int proj_dim, min_pixels, max_pixels, max_dim, use_silu;
    float eps, mean[3], std[3];

    float *patch_w; /* [n_embd][3 * patch_size * patch_size] = w0 + w1 */
    const float *embd_norm, *patch_bias, *positions;
    int qwen, position_side;
    vis_layer *layers;

    const float *mm_in_norm_w, *mm_in_norm_b;
    vis_mat mm0, mm2;
    const float *mm0_b, *mm2_b;
    void (*prog_cb)(void *user, int step, int total);
    void *prog_user;
    const volatile sig_atomic_t *abort_flag;

    /* Optional Intel Level Zero XMX GPU acceleration */
    lfm_gpu *gpu;
    int gpu_force;
    void *gpu_w_buf;   int gpu_w_is_gpu;
    void *gpu_vec_buf; int gpu_vec_is_gpu;
    float *g_x;   int g_x_is_gpu;   size_t g_x_bytes;
    void  *g_ha;  int g_ha_is_gpu;  size_t g_ha_bytes;
    float *g_b0;  int g_b0_is_gpu;  size_t g_b0_bytes;
    float *g_b1;  int g_b1_is_gpu;  size_t g_b1_bytes;
    float *g_b2;  int g_b2_is_gpu;  size_t g_b2_bytes;
    float *g_b3;  int g_b3_is_gpu;  size_t g_b3_bytes;
    float *g_out; int g_out_is_gpu; size_t g_out_bytes;
};

static int bind_vis_mat(const gguf_file *gf, const char *name, int in, int out, vis_mat *m) {
    const gguf_tensor *t = gguf_find_tensor(gf, name);
    if (!t || t->n_dims != 2 || (int)t->ne[0] != in || (int)t->ne[1] != out)
        return -1;
    if (t->type != GT_Q8_0 && t->type != GT_F16 && t->type != GT_F32)
        return -1;
    if (t->type == GT_Q8_0 && (in % QK) != 0)
        return -1;
    m->w = t->data; m->in = in; m->out = out; m->type = (int)t->type;
    return 0;
}

static const float *bind_f32_vec(const gguf_file *gf, const char *name, int len) {
    const gguf_tensor *t = gguf_find_tensor(gf, name);
    if (!t || t->type != GT_F32 || t->n_dims != 1 || (int)t->ne[0] != len) return NULL;
    return (const float *)t->data;
}

static int kv_i32(const gguf_file *gf, const char *k, int def) {
    uint32_t u;
    return gguf_get_u32(gf, k, &u) && u <= INT_MAX ? (int)u : def;
}

static float kv_f32(const gguf_file *gf, const char *k, float def) {
    float f;
    return gguf_get_f32(gf, k, &f) ? f : def;
}

static void vision_gpu_init(lfm_vision *v);
static void vision_gpu_free(lfm_vision *v);

static lfm_vision *vision_open(const char *mmproj_path, int nthreads, int qwen) {
    if (!mmproj_path) return NULL;
    lfm_vision *v = calloc(1, sizeof *v);
    if (!v) return NULL;
    char err[256] = { 0 };
    if (gguf_open(&v->gf, mmproj_path, err, sizeof err) != 0) {
        free(v); return NULL;
    }
    v->gf_open = 1;
    const gguf_file *gf = &v->gf;
    char projector[64];
    v->qwen = gguf_get_str(gf, "clip.projector_type", projector, sizeof projector) &&
              !strcmp(projector, "qwen3vl_merger");
    if (qwen != v->qwen) { lfm_vision_close(v); return NULL; }
    v->patch_size = kv_i32(gf, "clip.vision.patch_size", 16);
    v->merge_size = kv_i32(gf, "clip.vision.spatial_merge_size", 2);
    v->n_embd     = kv_i32(gf, "clip.vision.embedding_length", 1024);
    v->n_ff       = kv_i32(gf, "clip.vision.feed_forward_length", 2560);
    v->n_layer    = kv_i32(gf, "clip.vision.block_count", 14);
    v->n_head     = kv_i32(gf, "clip.vision.attention.head_count", 16);
    v->n_kv_head  = v->qwen ? v->n_head : kv_i32(gf, "clip.vision.attention.head_count_kv", 8);
    v->proj_dim   = kv_i32(gf, "clip.vision.projection_dim", 2048);
    v->min_pixels = kv_i32(gf, "clip.vision.image_min_pixels", 65536);
    v->max_pixels = kv_i32(gf, "clip.vision.image_max_pixels", 16777216);
    v->max_dim    = 512;
    v->eps        = kv_f32(gf, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    const gguf_kv *ksilu = gguf_find_kv(gf, "clip.use_silu");
    v->use_silu   = (ksilu && ksilu->type == GV_BOOL) ? (int)(ksilu->val[0] != 0) : 1;

    for (int i = 0; i < 3; i++) { v->mean[i] = 0.5f; v->std[i] = 0.5f; }
    const gguf_kv *kmean = gguf_find_kv(gf, "clip.vision.image_mean");
    if (kmean && kmean->type == GV_ARR && kmean->arr_type == GV_F32 && kmean->arr_n == 3)
        memcpy(v->mean, kmean->val, 3 * sizeof(float));
    const gguf_kv *kstd = gguf_find_kv(gf, "clip.vision.image_std");
    if (kstd && kstd->type == GV_ARR && kstd->arr_type == GV_F32 && kstd->arr_n == 3)
        memcpy(v->std, kstd->val, 3 * sizeof(float));

    if (v->n_head <= 0 || v->n_embd % v->n_head != 0 || v->n_layer <= 0 || v->patch_size <= 0 || v->patch_size > 32 ||
        v->merge_size <= 0 || v->merge_size > 4 || (v->qwen && v->merge_size != 2)) {
        lfm_vision_close(v); return NULL;
    }
    v->head_dim = v->n_embd / v->n_head;
    if (v->head_dim < 1 || v->head_dim > 128 || v->n_ff <= 0 ||
        v->n_kv_head <= 0 || v->n_head % v->n_kv_head ||
        v->min_pixels <= 0 || v->max_pixels < v->min_pixels) {
        lfm_vision_close(v); return NULL;
    }

    /* Dual patch embedding [16, 16, 3, E] */
    const gguf_tensor *pe0 = gguf_find_tensor(gf, "v.patch_embd.weight");
    const gguf_tensor *pe1 = gguf_find_tensor(gf, "v.patch_embd.weight.1");
    if (!pe0 || (pe0->type != GT_F16 && (!v->qwen || pe0->type != GT_F32)) || pe0->n_dims != 4 ||
        (int)pe0->ne[0] != v->patch_size || (int)pe0->ne[1] != v->patch_size ||
        (int)pe0->ne[2] != 3 || (int)pe0->ne[3] != v->n_embd) {
        lfm_vision_close(v); return NULL;
    }
    size_t pdim = (size_t)3 * v->patch_size * v->patch_size;
    size_t pe_elems = (size_t)v->n_embd * pdim;
    v->patch_w = malloc(pe_elems * sizeof(float));
    if (!v->patch_w) { lfm_vision_close(v); return NULL; }
    const int dual = pe1 && pe1->type == pe0->type && pe1->n_dims == pe0->n_dims &&
                     !memcmp(pe1->ne, pe0->ne, 4 * sizeof pe0->ne[0]) && pe1->nbytes == pe0->nbytes;
    if (v->qwen && !dual) { lfm_vision_close(v); return NULL; }
    for (size_t i = 0; i < pe_elems; i++) {
        if (pe0->type == GT_F32)
            v->patch_w[i] = ((const float *)pe0->data)[i] + ((const float *)pe1->data)[i];
        else
            v->patch_w[i] = lf_f16_to_f32(((const uint16_t *)pe0->data)[i]) +
                           (dual ? lf_f16_to_f32(((const uint16_t *)pe1->data)[i]) : 0.0f);
    }

    if (v->qwen) {
        const gguf_tensor *pos = gguf_find_tensor(gf, "v.position_embd.weight");
        v->patch_bias = bind_f32_vec(gf, "v.patch_embd.bias", v->n_embd);
        if (!v->patch_bias || !pos || pos->type != GT_F32 || pos->n_dims != 2 ||
            pos->ne[0] != v->n_embd || pos->ne[1] <= 0 || pos->ne[1] > INT_MAX ||
            v->head_dim % 4) { lfm_vision_close(v); return NULL; }
        v->position_side = (int)sqrt((double)pos->ne[1]);
        if ((int64_t)v->position_side * v->position_side != pos->ne[1]) {
            lfm_vision_close(v); return NULL;
        }
        v->positions = pos->data;
    } else {
        v->embd_norm = bind_f32_vec(gf, "v.embedding_norm.weight", v->n_embd);
        if (!v->embd_norm) { lfm_vision_close(v); return NULL; }
    }

    v->layers = calloc((size_t)v->n_layer, sizeof(vis_layer));
    if (!v->layers) { lfm_vision_close(v); return NULL; }

    const int E = v->n_embd, FF = v->n_ff, KVD = v->n_kv_head * v->head_dim;
    for (int l = 0; l < v->n_layer; l++) {
        vis_layer *L = &v->layers[l];
        char nm[96];
        snprintf(nm, sizeof nm, "v.blk.%d.ln1.weight", l);
        L->ln1 = bind_f32_vec(gf, nm, E);
        snprintf(nm, sizeof nm, "v.blk.%d.ln2.weight", l);
        L->ln2 = bind_f32_vec(gf, nm, E);
        if (!L->ln1 || !L->ln2) { lfm_vision_close(v); return NULL; }

        if (v->qwen) {
            const char *weights[] = { "attn_qkv", "attn_out", "ffn_up", "ffn_down" };
            vis_mat *matrices[] = { &L->q, &L->o, &L->ffn_up, &L->ffn_down };
            const int in[] = { E, E, E, FF }, out[] = { 3 * E, E, FF, E };
            const float **biases[] = { &L->qkv_b, &L->o_b, &L->up_b, &L->down_b };
            for (int i = 0; i < 4; i++) {
                snprintf(nm, sizeof nm, "v.blk.%d.%s.weight", l, weights[i]);
                if (bind_vis_mat(gf, nm, in[i], out[i], matrices[i])) {
                    lfm_vision_close(v); return NULL;
                }
                snprintf(nm, sizeof nm, "v.blk.%d.%s.bias", l, weights[i]);
                *biases[i] = bind_f32_vec(gf, nm, out[i]);
                if (!*biases[i]) { lfm_vision_close(v); return NULL; }
            }
            snprintf(nm, sizeof nm, "v.blk.%d.ln1.bias", l);
            L->ln1_b = bind_f32_vec(gf, nm, E);
            snprintf(nm, sizeof nm, "v.blk.%d.ln2.bias", l);
            L->ln2_b = bind_f32_vec(gf, nm, E);
            if (!L->ln1_b || !L->ln2_b) { lfm_vision_close(v); return NULL; }
            continue;
        }

        snprintf(nm, sizeof nm, "v.blk.%d.conv2d_in_proj.weight", l);
        if (gguf_find_tensor(gf, nm)) {
            L->is_conv = 1;
            if (bind_vis_mat(gf, nm, E, 3 * E, &L->conv_in)) { lfm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.conv2d_out_proj.weight", l);
            if (bind_vis_mat(gf, nm, E, E, &L->conv_out)) { lfm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.conv2d_spatial.weight", l);
            const gguf_tensor *cs = gguf_find_tensor(gf, nm);
            if (!cs || cs->type != GT_F32 || cs->n_dims != 4 ||
                cs->ne[0] != 3 || cs->ne[1] != 3 || cs->ne[2] != 1 || (int)cs->ne[3] != E) {
                lfm_vision_close(v); return NULL;
            }
            L->conv_spatial = (const float *)cs->data;
        } else {
            L->is_conv = 0;
            snprintf(nm, sizeof nm, "v.blk.%d.attn_q.weight", l);
            if (bind_vis_mat(gf, nm, E, E, &L->q)) { lfm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.attn_k.weight", l);
            if (bind_vis_mat(gf, nm, E, KVD, &L->k)) { lfm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.attn_v.weight", l);
            if (bind_vis_mat(gf, nm, E, KVD, &L->v)) { lfm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.attn_out.weight", l);
            if (bind_vis_mat(gf, nm, E, E, &L->o)) { lfm_vision_close(v); return NULL; }
            snprintf(nm, sizeof nm, "v.blk.%d.attn_q_norm.weight", l);
            L->q_norm = bind_f32_vec(gf, nm, v->head_dim);
            snprintf(nm, sizeof nm, "v.blk.%d.attn_k_norm.weight", l);
            L->k_norm = bind_f32_vec(gf, nm, v->head_dim);
            if (!L->q_norm || !L->k_norm) { lfm_vision_close(v); return NULL; }
        }
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_gate.weight", l);
        if (bind_vis_mat(gf, nm, E, FF, &L->ffn_gate)) { lfm_vision_close(v); return NULL; }
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_up.weight", l);
        if (bind_vis_mat(gf, nm, E, FF, &L->ffn_up)) { lfm_vision_close(v); return NULL; }
        snprintf(nm, sizeof nm, "v.blk.%d.ffn_down.weight", l);
        if (bind_vis_mat(gf, nm, FF, E, &L->ffn_down)) { lfm_vision_close(v); return NULL; }
    }

    int merged_dim = E * v->merge_size * v->merge_size;
    v->mm_in_norm_w = bind_f32_vec(gf, v->qwen ? "v.post_ln.weight" : "mm.input_norm.weight", E);
    v->mm_in_norm_b = bind_f32_vec(gf, v->qwen ? "v.post_ln.bias" : "mm.input_norm.bias", E);
    if (!v->mm_in_norm_w || !v->mm_in_norm_b ||
        bind_vis_mat(gf, "mm.0.weight", merged_dim, merged_dim, &v->mm0) ||
        bind_vis_mat(gf, "mm.2.weight", merged_dim, v->proj_dim, &v->mm2)) {
        lfm_vision_close(v); return NULL;
    }
    v->mm0_b = bind_f32_vec(gf, "mm.0.bias", merged_dim);
    v->mm2_b = bind_f32_vec(gf, "mm.2.bias", v->proj_dim);
    if (!v->mm0_b || !v->mm2_b) { lfm_vision_close(v); return NULL; }

    int nt = nthreads <= 0 ? pool_default_threads() : nthreads;
    v->pool = pool_create(nt, 0);
    if (!v->pool) { lfm_vision_close(v); return NULL; }
    vision_gpu_init(v);
    return v;
}

void lfm_vision_close(lfm_vision *v) {
    if (!v) return;
    vision_gpu_free(v);
    if (v->pool) pool_destroy(v->pool);
    free(v->layers);
    free(v->patch_w);
    if (v->gf_open) gguf_close(&v->gf);
    free(v);
}

static size_t align64(size_t n) { return (n + 63u) & ~(size_t)63u; }

static int vis_gpu_env_mode(void) {
    const char *s = getenv("LFMX_VISION_GPU");
    if (s && *s) {
        if (!strcmp(s, "0") || !strcasecmp(s, "off") || !strcasecmp(s, "false") || !strcasecmp(s, "no")) return 0;
        if (!strcmp(s, "1") || !strcasecmp(s, "on") || !strcasecmp(s, "true") || !strcasecmp(s, "force")) return 2;
    }
    return lfm_gpu_env_mode() > 0 ? 1 : 0;
}

static size_t vis_mat_gpu_bytes(const vis_mat *m) {
    if (!m || !m->w) return 0;
    if (m->type == GT_Q8_0) {
        size_t ng = (size_t)((m->out + 7) / 8);
        size_t nb = (size_t)(m->in / QK);
        return align64(ng * nb * 256u) + align64(ng * nb * 8u * sizeof(uint16_t));
    }
    size_t n_b32 = (size_t)(((m->out + 127) / 128) * 4);
    size_t k_blocks = (size_t)(m->in / 16);
    return align64(n_b32 * k_blocks * 256u * sizeof(uint32_t));
}

static void repack_vis_f16_b(const vis_mat *m, uint32_t *dst_base) {
    const int K = m->in, rows = m->out;
    const int k_blocks = K / 16;
    const size_t n_b32 = (size_t)(((rows + 127) / 128) * 4);
    const size_t b_block_stride = (size_t)k_blocks * 256u;
    memset(dst_base, 0, n_b32 * b_block_stride * sizeof(uint32_t));
    for (int r = 0; r < rows; r++) {
        int b32 = r / 32;
        int sub_g = (r % 32) / 8;
        int lane = r % 8;
        uint32_t *dst = dst_base + (size_t)b32 * b_block_stride + sub_g * 64 + lane;
        if (m->type == GT_F16) {
            const uint16_t *src = (const uint16_t *)m->w + (size_t)r * K;
            for (int kb = 0; kb < k_blocks; kb++) {
                uint32_t *d = dst + (size_t)kb * 256u;
                const uint16_t *s = src + (size_t)kb * 16u;
                for (int i = 0; i < 8; i++)
                    d[i * 8] = (uint32_t)s[2 * i] | ((uint32_t)s[2 * i + 1] << 16);
            }
        } else {
            const float *src = (const float *)m->w + (size_t)r * K;
            for (int kb = 0; kb < k_blocks; kb++) {
                uint32_t *d = dst + (size_t)kb * 256u;
                const float *s = src + (size_t)kb * 16u;
                for (int i = 0; i < 8; i++) {
                    uint16_t h0 = lf_f32_to_f16(s[2 * i]);
                    uint16_t h1 = lf_f32_to_f16(s[2 * i + 1]);
                    d[i * 8] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
            }
        }
    }
}

typedef struct {
    vis_mat **mats;
    int n_mats;
    pool *p;
} vis_repack_job_t;

static void vis_repack_worker(void *arg, int tid, int nt) {
    (void)tid; (void)nt;
    vis_repack_job_t *j = arg;
    int lo, hi;
    while (pool_next(j->p, j->n_mats, 1, &lo, &hi)) {
        for (int i = lo; i < hi; i++) {
            vis_mat *m = j->mats[i];
            if (m->type == GT_Q8_0) {
                repack_q8_0((const block_q8_0 *)m->w, m->in / QK, m->out,
                            (uint8_t *)(void *)m->qm.qs, (uint16_t *)(void *)m->qm.d);
            } else {
                repack_vis_f16_b(m, (uint32_t *)(void *)m->qm.fp16_b);
            }
        }
    }
}

static void vision_gpu_free(lfm_vision *v) {
    if (!v) return;
    lfm_gpu_free_host(v->g_x, v->g_x_is_gpu);       v->g_x = NULL;   v->g_x_bytes = 0;
    lfm_gpu_free_host(v->g_ha, v->g_ha_is_gpu);     v->g_ha = NULL;  v->g_ha_bytes = 0;
    lfm_gpu_free_host(v->g_b0, v->g_b0_is_gpu);     v->g_b0 = NULL;  v->g_b0_bytes = 0;
    lfm_gpu_free_host(v->g_b1, v->g_b1_is_gpu);     v->g_b1 = NULL;  v->g_b1_bytes = 0;
    lfm_gpu_free_host(v->g_b2, v->g_b2_is_gpu);     v->g_b2 = NULL;  v->g_b2_bytes = 0;
    lfm_gpu_free_host(v->g_b3, v->g_b3_is_gpu);     v->g_b3 = NULL;  v->g_b3_bytes = 0;
    lfm_gpu_free_host(v->g_out, v->g_out_is_gpu);   v->g_out = NULL; v->g_out_bytes = 0;
    lfm_gpu_free_host(v->gpu_w_buf, v->gpu_w_is_gpu);     v->gpu_w_buf = NULL;
    lfm_gpu_free_host(v->gpu_vec_buf, v->gpu_vec_is_gpu); v->gpu_vec_buf = NULL;
    if (v->gpu) { lfm_gpu_free(v->gpu); v->gpu = NULL; }
}

static void vision_gpu_init(lfm_vision *v) {
    int mode = vis_gpu_env_mode();
    if (mode <= 0 || !lfm_gpu_available()) return;
    if (v->head_dim <= 0 || v->head_dim > 128 || (v->head_dim % 4) != 0) return;

    int max_mats = v->n_layer * 7 + 2;
    vis_mat **mats = malloc((size_t)max_mats * sizeof(vis_mat *));
    if (!mats) return;
    int nm = 0;
#define ADD_MAT(mp) do { \
    vis_mat *_m = (mp); \
    if (_m && _m->w) { \
        if ((_m->in % 64) != 0 || (_m->out % 8) != 0) { free(mats); return; } \
        mats[nm++] = _m; \
    } \
} while (0)
    for (int l = 0; l < v->n_layer; l++) {
        vis_layer *L = &v->layers[l];
        if (v->qwen) {
            ADD_MAT(&L->q); ADD_MAT(&L->o); ADD_MAT(&L->ffn_up); ADD_MAT(&L->ffn_down);
        } else if (L->is_conv) {
            ADD_MAT(&L->conv_in); ADD_MAT(&L->conv_out);
            ADD_MAT(&L->ffn_gate); ADD_MAT(&L->ffn_up); ADD_MAT(&L->ffn_down);
        } else {
            ADD_MAT(&L->q); ADD_MAT(&L->k); ADD_MAT(&L->v); ADD_MAT(&L->o);
            ADD_MAT(&L->ffn_gate); ADD_MAT(&L->ffn_up); ADD_MAT(&L->ffn_down);
        }
    }
    ADD_MAT(&v->mm0);
    ADD_MAT(&v->mm2);
#undef ADD_MAT

    size_t w_bytes = 0;
    for (int i = 0; i < nm; i++) w_bytes += vis_mat_gpu_bytes(mats[i]);

    const int E = v->n_embd, FF = v->n_ff, D = v->head_dim;
    const int merged_dim = E * v->merge_size * v->merge_size;
    size_t vec_bytes = 0;
#define ACC_VEC(ptr, len) do { if (ptr) vec_bytes += align64((size_t)(len) * sizeof(float)); } while (0)
    for (int l = 0; l < v->n_layer; l++) {
        vis_layer *L = &v->layers[l];
        ACC_VEC(L->ln1, E); ACC_VEC(L->ln2, E);
        ACC_VEC(L->ln1_b, E); ACC_VEC(L->ln2_b, E);
        ACC_VEC(L->qkv_b, 3 * E); ACC_VEC(L->o_b, E);
        ACC_VEC(L->up_b, FF); ACC_VEC(L->down_b, E);
        ACC_VEC(L->q_norm, D); ACC_VEC(L->k_norm, D);
        ACC_VEC(L->conv_spatial, 9 * E);
    }
    ACC_VEC(v->mm_in_norm_w, E); ACC_VEC(v->mm_in_norm_b, E);
    ACC_VEC(v->mm0_b, merged_dim); ACC_VEC(v->mm2_b, v->proj_dim);
#undef ACC_VEC

    lfm_gpu *g = lfm_gpu_new();
    if (!g) { free(mats); return; }
    int w_is_gpu = 0, vec_is_gpu = 0;
    uint8_t *w_buf = lfm_gpu_alloc_host(w_bytes, 4096, &w_is_gpu);
    uint8_t *vec_buf = lfm_gpu_alloc_host(vec_bytes ? vec_bytes : 64, 4096, &vec_is_gpu);
    if (!w_buf || !w_is_gpu || !vec_buf || !vec_is_gpu) {
        lfm_gpu_free_host(w_buf, w_is_gpu);
        lfm_gpu_free_host(vec_buf, vec_is_gpu);
        lfm_gpu_free(g);
        free(mats);
        return;
    }

    size_t off = 0;
    for (int i = 0; i < nm; i++) {
        vis_mat *m = mats[i];
        memset(&m->qm, 0, sizeof m->qm);
        m->qm.w = m->w; m->qm.in = m->in; m->qm.out = m->out; m->qm.type = m->type;
        if (m->type == GT_Q8_0) {
            size_t ng = (size_t)((m->out + 7) / 8);
            size_t nb = (size_t)(m->in / QK);
            size_t qs_b = align64(ng * nb * 256u);
            size_t d_b  = align64(ng * nb * 8u * sizeof(uint16_t));
            m->qm.qs = w_buf + off; off += qs_b;
            m->qm.d  = (uint16_t *)(void *)(w_buf + off); off += d_b;
        } else {
            size_t b = vis_mat_gpu_bytes(m);
            m->qm.fp16_b = (uint32_t *)(void *)(w_buf + off); off += b;
        }
    }

    vis_repack_job_t rj = { mats, nm, v->pool };
    pool_run(v->pool, vis_repack_worker, &rj);
    free(mats);

    size_t voff = 0;
#define STAGE_VEC(ptr, len) do { \
    if (ptr) { \
        size_t _nb = (size_t)(len) * sizeof(float); \
        float *_dst = (float *)(void *)(vec_buf + voff); \
        memcpy(_dst, (ptr), _nb); \
        (ptr) = _dst; \
        voff += align64(_nb); \
    } \
} while (0)
    for (int l = 0; l < v->n_layer; l++) {
        vis_layer *L = &v->layers[l];
        STAGE_VEC(L->ln1, E); STAGE_VEC(L->ln2, E);
        STAGE_VEC(L->ln1_b, E); STAGE_VEC(L->ln2_b, E);
        STAGE_VEC(L->qkv_b, 3 * E); STAGE_VEC(L->o_b, E);
        STAGE_VEC(L->up_b, FF); STAGE_VEC(L->down_b, E);
        STAGE_VEC(L->q_norm, D); STAGE_VEC(L->k_norm, D);
        STAGE_VEC(L->conv_spatial, 9 * E);
    }
    STAGE_VEC(v->mm_in_norm_w, E); STAGE_VEC(v->mm_in_norm_b, E);
    STAGE_VEC(v->mm0_b, merged_dim); STAGE_VEC(v->mm2_b, v->proj_dim);
#undef STAGE_VEC

    v->gpu = g;
    v->gpu_force = (mode == 2);
    v->gpu_w_buf = w_buf;     v->gpu_w_is_gpu = w_is_gpu;
    v->gpu_vec_buf = vec_buf; v->gpu_vec_is_gpu = vec_is_gpu;
}

static int ensure_usm(void **ptr, int *is_gpu, size_t *cap, size_t need) {
    if (need <= *cap && *ptr && *is_gpu) return 0;
    lfm_gpu_free_host(*ptr, *is_gpu);
    *ptr = NULL; *is_gpu = 0; *cap = 0;
    size_t alloc_sz = align64(need < 64 ? 64 : need);
    int ig = 0;
    void *p = lfm_gpu_alloc_host(alloc_sz, 4096, &ig);
    if (!p || !ig) { lfm_gpu_free_host(p, ig); return -1; }
    *ptr = p; *is_gpu = ig; *cap = alloc_sz;
    return 0;
}

static int vis_gpu_mm_tasks(lfm_vision *v, const mm_task *tasks, int nt, const void *ha, int ld_ha, int n_tok) {
    if (tasks[0].m->type == GT_Q8_0)
        return lfm_gpu_mm_q_f16_async(v->gpu, tasks, nt, ha, ld_ha, n_tok);
    return lfm_gpu_mm_f16_async(v->gpu, tasks, nt, ha, ld_ha, n_tok);
}

static int vis_gpu_mm1(lfm_vision *v, const vis_mat *m, const void *ha, int ld_ha, int n_tok, float *dst, int ld_dst) {
    mm_task t = { &m->qm, dst, ld_dst };
    return vis_gpu_mm_tasks(v, &t, 1, ha, ld_ha, n_tok);
}

typedef struct {
    void (*cb)(void *user, int step, int total);
    void *user;
} vis_prog_wrap_t;

static void vis_gpu_prog_cb(void *u, int cur_layer, int n_layers) {
    vis_prog_wrap_t *pw = u;
    if (pw && pw->cb) pw->cb(pw->user, cur_layer + 1, n_layers + 2);
}

static int vision_encode_gpu(lfm_vision *v, const float *rgb, int dw, int wp, int hp, int n_vis, float *out);

void lfm_vision_set_max_size(lfm_vision *v, int max_dim) {
    if (v) v->max_dim = max_dim;
}

void lfm_vision_set_progress(lfm_vision *v, void (*cb)(void *user, int step, int total), void *user) {
    if (!v) return;
    v->prog_cb = cb;
    v->prog_user = user;
}

void lfm_vision_set_abort(lfm_vision *v, const volatile sig_atomic_t *abort_flag) {
    if (v) v->abort_flag = abort_flag;
}

lfm_vision *lfm_vision_open(const char *mmproj_path, int nthreads) {
    return vision_open(mmproj_path, nthreads, 0);
}

lfm_vision *lfm_vision_open_qwen(const char *mmproj_path, int nthreads) {
    return vision_open(mmproj_path, nthreads, 1);
}

int lfm_vision_proj_dim(const lfm_vision *v) { return v ? v->proj_dim : 0; }

void lfm_vision_target_size(const lfm_vision *v, int src_w, int src_h,
                            int *dst_w, int *dst_h, int *n_vis_tokens) {
    int ps = v ? v->patch_size : 16;
    int ms = v ? v->merge_size : 2;
    int align = ps * ms;
    double min_px = v ? (double)v->min_pixels : 65536.0;
    double max_px = v ? (double)v->max_pixels : 16777216.0;
    int max_dim = (v && v->max_dim > 0) ? v->max_dim : 0;
    double w = (double)(src_w > 0 ? src_w : align);
    double h = (double)(src_h > 0 ? src_h : align);
    double px = w * h;
    if (px < min_px) {
        double s = sqrt(min_px / px);
        w *= s; h *= s;
    } else if (px > max_px) {
        double s = sqrt(max_px / px);
        w *= s; h *= s;
    }
    if (max_dim > 0 && (w > max_dim || h > max_dim)) {
        double s = (double)max_dim / (w > h ? w : h);
        w *= s; h *= s;
    }
    int rw = (int)llround(w / align) * align;
    int rh = (int)llround(h / align) * align;
    if (rw < align) rw = align;
    if (rh < align) rh = align;
    if ((double)rw * (double)rh > max_px || (max_dim > 0 && (rw > max_dim || rh > max_dim))) {
        rw = ((int)(w / align)) * align;
        rh = ((int)(h / align)) * align;
        if (rw < align) rw = align;
        if (rh < align) rh = align;
    }
    if (dst_w) *dst_w = rw;
    if (dst_h) *dst_h = rh;
    if (n_vis_tokens) *n_vis_tokens = (rw / align) * (rh / align);
}

/* ---------- Preprocessing: Bicubic Resize & Normalize ---------- */

/* Qwen's RGB processor uses the Catmull–Rom bicubic kernel and antialiases
 * downsampling. Round and clamp to 8 bits after each separable pass. */
static double qwen_cubic_weight(double distance) {
    const double x = fabs(distance);
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

static int resize_qwen_axis(const uint8_t *src, uint8_t *dst, int width, int height,
                            int target, int vertical) {
    const int length = vertical ? height : width;
    const int lines = vertical ? width : height;
    const size_t step = vertical ? (size_t)width * 3 : 3;
    const size_t src_stride = vertical ? 3 : (size_t)width * 3;
    const size_t dst_stride = vertical ? 3 : (size_t)target * 3;
    const double scale = (double)length / target;
    const double filter_scale = fmax(1.0, scale);
    const double support = 2.0 * filter_scale;
    const double inv_filter_scale = 1.0 / filter_scale;
    /* Fixed-point coefficients match the RGB resampling reference. */
    const int32_t unit = 1 << 22;
    double *weights = malloc((size_t)length * sizeof(*weights));
    int32_t *coeffs = malloc((size_t)length * sizeof(*coeffs));
    if (!weights || !coeffs) {
        free(weights);
        free(coeffs);
        return -1;
    }
    for (int pos = 0; pos < target; pos++) {
        const double center = (pos + 0.5) * scale;
        const int lo = (int)fmax(0, center - support + 0.5);
        const int hi = (int)fmin(length, center + support + 0.5);
        double total = 0.0;
        for (int i = lo; i < hi; i++) {
            weights[i] = qwen_cubic_weight((i + 0.5 - center) * inv_filter_scale);
            total += weights[i];
        }
        for (int i = lo; i < hi; i++)
            coeffs[i] = (int32_t)lround((weights[i] / total) * unit);
        for (int line = 0; line < lines; line++) {
            const uint8_t *pixel = src + (size_t)line * src_stride + (size_t)lo * step;
            uint8_t *out = dst + (size_t)line * dst_stride + (size_t)pos * step;
            int64_t sum[3] = {unit / 2, unit / 2, unit / 2};
            for (int i = lo; i < hi; i++) {
                const uint8_t *sample = pixel + (size_t)(i - lo) * step;
                for (int c = 0; c < 3; c++) sum[c] += (int64_t)sample[c] * coeffs[i];
            }
            for (int c = 0; c < 3; c++) {
                int value = (int)(sum[c] / unit);
                out[c] = (uint8_t)(value < 0 ? 0 : (value > 255 ? 255 : value));
            }
        }
    }
    free(weights);
    free(coeffs);
    return 0;
}

int lfm_image_resize_bicubic(const lfm_image *src, int dw, int dh, lfm_image *out) {
    if (!src || !src->rgb || src->width <= 0 || src->height <= 0 || dw <= 0 || dh <= 0 || !out)
        return -1;
    const int sw = src->width, sh = src->height;
    uint8_t *rgb = malloc((size_t)dw * dh * 3);
    if (!rgb) return -1;
    uint8_t *tmp = NULL;
    const uint8_t *pixels = src->rgb;
    if (dw != sw) {
        tmp = dh != sh ? malloc((size_t)dw * sh * 3) : rgb;
        if (!tmp || resize_qwen_axis(pixels, tmp, sw, sh, dw, 0)) goto failed;
        pixels = tmp;
    }
    if (dh != sh) {
        if (resize_qwen_axis(pixels, rgb, dw, sh, dh, 1)) goto failed;
    } else if (dw == sw) {
        memcpy(rgb, src->rgb, (size_t)dw * dh * 3);
    }
    if (tmp != rgb) free(tmp);
    *out = (lfm_image){ .width = dw, .height = dh, .rgb = rgb };
    return 0;

failed:
    if (tmp != rgb) free(tmp);
    free(rgb);
    return -1;
}

static float *preprocess_qwen(const lfm_vision *v, const lfm_image *img, int dw, int dh) {
    lfm_image resized = {0};
    if (lfm_image_resize_bicubic(img, dw, dh, &resized)) return NULL;
    const size_t n = (size_t)dw * dh * 3;
    float *rgb = malloc(n * sizeof(*rgb));
    if (rgb) {
        for (size_t i = 0; i < n; i++) {
            const int c = i % 3;
            rgb[i] = ((float)resized.rgb[i] * (1.0f / 255.0f) - v->mean[c]) / v->std[c];
        }
    }
    lfm_image_free(&resized);
    return rgb;
}

static float bicubic_w(float x) {
    const float a = -0.75f;
    x = fabsf(x);
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f)  return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

static float *preprocess_bicubic(const lfm_vision *v, const lfm_image *img, int dw, int dh) {
    const int sw = img->width, sh = img->height;
    float *tmp = malloc((size_t)sh * dw * 3 * sizeof(float));
    float *dst = malloc((size_t)dh * dw * 3 * sizeof(float));
    if (!tmp || !dst) { free(tmp); free(dst); return NULL; }

    /* Horizontal pass */
    const float sx_scale = (float)sw / (float)dw;
    for (int x = 0; x < dw; x++) {
        float fx = ((float)x + 0.5f) * sx_scale - 0.5f;
        int ix = (int)floorf(fx);
        float t = fx - (float)ix;
        float w[4];
        int xs[4];
        for (int k = 0; k < 4; k++) {
            w[k] = bicubic_w(t - (float)(k - 1));
            int c = ix + (k - 1);
            xs[k] = c < 0 ? 0 : (c >= sw ? sw - 1 : c);
        }
        for (int y = 0; y < sh; y++) {
            const uint8_t *row = img->rgb + (size_t)y * sw * 3;
            float *out = tmp + ((size_t)y * dw + x) * 3;
            for (int ch = 0; ch < 3; ch++) {
                out[ch] = row[xs[0] * 3 + ch] * w[0] + row[xs[1] * 3 + ch] * w[1] +
                          row[xs[2] * 3 + ch] * w[2] + row[xs[3] * 3 + ch] * w[3];
            }
        }
    }

    /* Vertical pass + clamp + normalize */
    const float sy_scale = (float)sh / (float)dh;
    for (int y = 0; y < dh; y++) {
        float fy = ((float)y + 0.5f) * sy_scale - 0.5f;
        int iy = (int)floorf(fy);
        float t = fy - (float)iy;
        float w[4];
        int ys[4];
        for (int k = 0; k < 4; k++) {
            w[k] = bicubic_w(t - (float)(k - 1));
            int r = iy + (k - 1);
            ys[k] = r < 0 ? 0 : (r >= sh ? sh - 1 : r);
        }
        for (int x = 0; x < dw; x++) {
            float *out = dst + ((size_t)y * dw + x) * 3;
            for (int ch = 0; ch < 3; ch++) {
                float val = tmp[((size_t)ys[0] * dw + x) * 3 + ch] * w[0] +
                            tmp[((size_t)ys[1] * dw + x) * 3 + ch] * w[1] +
                            tmp[((size_t)ys[2] * dw + x) * 3 + ch] * w[2] +
                            tmp[((size_t)ys[3] * dw + x) * 3 + ch] * w[3];
                val /= 255.0f;
                if (val < 0.0f) val = 0.0f;
                if (val > 1.0f) val = 1.0f;
                out[ch] = (val - v->mean[ch]) / v->std[ch];
            }
        }
    }
    free(tmp);
    return dst;
}

/* ---------- Parallel Vision Operators ---------- */

static void vis_rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float sc = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * sc * w[i];
}

static void vis_layernorm(const float *x, const float *w, const float *b, float *y, int n, float eps) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += x[i];
    float mean = sum / (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
    float sc = 1.0f / sqrtf(var / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = (x[i] - mean) * sc * w[i] + b[i];
}

typedef struct {
    const lfm_vision *v;
    const float *rgb;
    int dw, wp, hp;
    float *out;
} patch_job_t;

static void patch_embd_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    patch_job_t *j = c;
    const lfm_vision *v = j->v;
    const int ps = v->patch_size, E = v->n_embd, pdim = 3 * ps * ps;
    const int np = j->wp * j->hp;
    float patch[3 * 32 * 32]; /* ps <= 32 */
    int lo, hi;
    while (pool_next(v->pool, np, 1, &lo, &hi)) {
        for (int p = lo; p < hi; p++) {
            int pr = p / j->wp, pc = p % j->wp;
            int y0 = pr * ps, x0 = pc * ps;
            for (int ch = 0; ch < 3; ch++) {
                for (int py = 0; py < ps; py++) {
                    const float *row = j->rgb + ((size_t)(y0 + py) * j->dw + x0) * 3;
                    for (int px = 0; px < ps; px++) {
                        patch[(ch * ps + py) * ps + px] = row[px * 3 + ch];
                    }
                }
            }
            float *dst = j->out + (size_t)p * E;
            for (int oc = 0; oc < E; oc++)
                dst[oc] = dot_f32(v->patch_w + (size_t)oc * pdim, patch, pdim);
            if (v->qwen) {
                const int side = v->position_side;
                const float y = j->hp > 1 ? (float)pr * (side - 1) / (j->hp - 1) : 0;
                const float x = j->wp > 1 ? (float)pc * (side - 1) / (j->wp - 1) : 0;
                const int iy = (int)y, ix = (int)x;
                const int jy = iy + (iy + 1 < side), jx = ix + (ix + 1 < side);
                const float fy = y - iy, fx = x - ix;
                const float *top = v->positions + (size_t)iy * side * E;
                const float *bottom = v->positions + (size_t)jy * side * E;
                for (int d = 0; d < E; d++) {
                    const float a = top[(size_t)ix * E + d] * (1 - fx) + top[(size_t)jx * E + d] * fx;
                    const float b = bottom[(size_t)ix * E + d] * (1 - fx) + bottom[(size_t)jx * E + d] * fx;
                    dst[d] += v->patch_bias[d] + a * (1 - fy) + b * fy;
                }
            } else {
                vis_rmsnorm(dst, v->embd_norm, dst, E, v->eps);
            }
        }
    }
}

typedef struct {
    const vis_mat *m;
    const float *bias;
    const block_q8 *aq;
    int n_tok, nb;
    float *y;
    pool *pool;
} q8_mm_t;

static void q8_mm_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    q8_mm_t *j = c;
    const int total = j->n_tok * j->m->out;
    const int out_dim = j->m->out, nb = j->nb;
    const block_q8_0 *w = (const block_q8_0 *)j->m->w;
    int lo, hi;
    while (pool_next_guided(j->pool, total, 256, 16, &lo, &hi)) {
        for (int idx = lo; idx < hi;) {
            int t = idx / out_dim, r = idx % out_dim;
            int avail = out_dim - r;
            if (hi - idx < avail) avail = hi - idx;
            const block_q8 *a = j->aq + (size_t)t * nb;
            float *yt = j->y + (size_t)t * out_dim + r;
            if (avail >= 4) {
                float o[4];
                dot4_q8_0_q8(nb, w + (size_t)r * nb, nb, a, o);
                if (j->bias) {
                    yt[0] = o[0] + j->bias[r + 0]; yt[1] = o[1] + j->bias[r + 1];
                    yt[2] = o[2] + j->bias[r + 2]; yt[3] = o[3] + j->bias[r + 3];
                } else {
                    yt[0] = o[0]; yt[1] = o[1]; yt[2] = o[2]; yt[3] = o[3];
                }
                idx += 4;
            } else {
                float val = dot_q8_0_q8(nb, w + (size_t)r * nb, a);
                *yt = j->bias ? val + j->bias[r] : val;
                idx += 1;
            }
        }
    }
}

typedef struct {
    const float *x;
    block_q8 *aq;
    int n_tok, dim, nb;
    const float *norm_w;
    float eps;
    float *tmp;
    pool *pool;
} quant_job_t;

static void vis_norm_quant_job(void *c, int tid, int nt) {
    (void)nt;
    quant_job_t *j = c;
    float *buf = j->tmp + (size_t)tid * j->dim;
    int lo, hi;
    while (pool_next(j->pool, j->n_tok, 1, &lo, &hi)) {
        for (int t = lo; t < hi; t++) {
            const float *src = j->x + (size_t)t * j->dim;
            if (j->norm_w) {
                vis_rmsnorm(src, j->norm_w, buf, j->dim, j->eps);
                quantize_q8(buf, j->aq + (size_t)t * j->nb, j->dim);
            } else {
                quantize_q8(src, j->aq + (size_t)t * j->nb, j->dim);
            }
        }
    }
}

typedef struct {
    const vis_mat *m;
    const float *bias;
    const float *ax;
    int n_tok;
    float *y;
    pool *pool;
} f16_mm_t;

static void f16_mm_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    f16_mm_t *j = c;
    const int total = j->n_tok * j->m->out;
    const int in_dim = j->m->in, out_dim = j->m->out;
    const int is_f32 = (j->m->type == GT_F32);
    int lo, hi;
    while (pool_next_guided(j->pool, total, 256, 16, &lo, &hi)) {
        for (int idx = lo; idx < hi;) {
            int t = idx / out_dim, r = idx % out_dim;
            int avail = out_dim - r;
            if (hi - idx < avail) avail = hi - idx;
            const float *a = j->ax + (size_t)t * in_dim;
            float *yt = j->y + (size_t)t * out_dim + r;
            if (!is_f32 && avail >= 4) {
                float o[4];
                dot4_f16_f32(in_dim, (const uint16_t *)j->m->w + (size_t)r * in_dim, in_dim, a, o);
                if (j->bias) {
                    yt[0] = o[0] + j->bias[r + 0]; yt[1] = o[1] + j->bias[r + 1];
                    yt[2] = o[2] + j->bias[r + 2]; yt[3] = o[3] + j->bias[r + 3];
                } else {
                    yt[0] = o[0]; yt[1] = o[1]; yt[2] = o[2]; yt[3] = o[3];
                }
                idx += 4;
            } else {
                float val = is_f32
                    ? dot_f32((const float *)j->m->w + (size_t)r * in_dim, a, in_dim)
                    : dot_f16_f32(in_dim, (const uint16_t *)j->m->w + (size_t)r * in_dim, a);
                *yt = j->bias ? val + j->bias[r] : val;
                idx += 1;
            }
        }
    }
}

typedef struct {
    const float *x;
    float *xf;
    int n_tok, dim;
    const float *norm_w;
    float eps;
    pool *pool;
} norm_f32_job_t;

static void vis_norm_f32_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    norm_f32_job_t *j = c;
    int lo, hi;
    while (pool_next(j->pool, j->n_tok, 1, &lo, &hi)) {
        for (int t = lo; t < hi; t++) {
            vis_rmsnorm(j->x + (size_t)t * j->dim, j->norm_w, j->xf + (size_t)t * j->dim, j->dim, j->eps);
        }
    }
}

static void vis_linear(pool *p, const vis_mat *m, const float *bias,
                       const float *x, const float *norm_w, float eps,
                       block_q8 *aq, float *tmp, int n_tok, float *y) {
    if (m->type == GT_Q8_0) {
        const int nb = m->in / QK;
        quant_job_t qj = { x, aq, n_tok, m->in, nb, norm_w, eps, tmp, p };
        pool_run(p, vis_norm_quant_job, &qj);
        q8_mm_t mj = { m, bias, aq, n_tok, nb, y, p };
        pool_run(p, q8_mm_job, &mj);
    } else {
        const float *ax = x;
        if (norm_w) {
            float *xf = (float *)(void *)aq;
            norm_f32_job_t nj = { x, xf, n_tok, m->in, norm_w, eps, p };
            pool_run(p, vis_norm_f32_job, &nj);
            ax = xf;
        } else if (x == y) {
            float *xf = (float *)(void *)aq;
            memcpy(xf, x, (size_t)n_tok * (size_t)m->in * sizeof(float));
            ax = xf;
        }
        f16_mm_t mj = { m, bias, ax, n_tok, y, p };
        pool_run(p, f16_mm_job, &mj);
    }
}

typedef struct {
    const float *in;   /* [hp * wp, 3 * E] = [B | C | X] */
    const float *w;    /* [E, 3, 3] */
    float *out;        /* [hp * wp, E] */
    int hp, wp, E;
    pool *pool;
} conv2d_job_t;

static void conv2d_spatial_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    conv2d_job_t *j = c;
    const int E = j->E, hp = j->hp, wp = j->wp, np = hp * wp;
    int lo, hi;
    while (pool_next(j->pool, np, 1, &lo, &hi)) {
        for (int p = lo; p < hi; p++) {
            int pr = p / wp, pc = p % wp;
            const float *C = j->in + (size_t)p * 3 * E + E;
            float *dst = j->out + (size_t)p * E;
            for (int ch = 0; ch < E; ch++) {
                float acc = 0.0f;
                const float *wc = j->w + (size_t)ch * 9;
                for (int ky = 0; ky < 3; ky++) {
                    int nr = pr + ky - 1;
                    if (nr < 0 || nr >= hp) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        int nc = pc + kx - 1;
                        if (nc < 0 || nc >= wp) continue;
                        const float *nb = j->in + (size_t)(nr * wp + nc) * 3 * E;
                        float bx = nb[ch] * nb[2 * E + ch];
                        acc += bx * wc[ky * 3 + kx];
                    }
                }
                dst[ch] = C[ch] * acc;
            }
        }
    }
}

typedef struct {
    const lfm_vision *v;
    const vis_layer *L;
    float *q, *k, *v_buf, *out;
    int np, wp;
} vis_attn_t;

static void apply_rope_2d(float *vec, int hd, int y, int x) {
    const int qd = hd / 2; /* 32 */
    const int hq = qd / 2; /* 16 */
    for (int i = 0; i < hq; i++) {
        float freq = powf(10000.0f, -2.0f * (float)i / (float)qd);
        float ay = (float)y * freq, cy = cosf(ay), sy = sinf(ay);
        float y0 = vec[i], y1 = vec[i + qd];
        vec[i]      = y0 * cy - y1 * sy;
        vec[i + qd] = y0 * sy + y1 * cy;

        float ax = (float)x * freq, cx = cosf(ax), sx = sinf(ax);
        float x0 = vec[hq + i], x1 = vec[hq + i + qd];
        vec[hq + i]      = x0 * cx - x1 * sx;
        vec[hq + i + qd] = x0 * sx + x1 * cx;
    }
}

static void vis_qk_prep_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    vis_attn_t *j = c;
    const lfm_vision *v = j->v;
    const int H = v->n_head, KV = v->n_kv_head, D = v->head_dim;
    int lo, hi;
    while (pool_next(v->pool, j->np, 1, &lo, &hi)) {
        for (int p = lo; p < hi; p++) {
            int y = p / j->wp, x = p % j->wp;
            for (int h = 0; h < H; h++) {
                float *qh = j->q + ((size_t)p * H + h) * D;
                if (!v->qwen) vis_rmsnorm(qh, j->L->q_norm, qh, D, v->eps);
                apply_rope_2d(qh, D, y, x);
            }
            for (int kvh = 0; kvh < KV; kvh++) {
                float *kh = j->k + ((size_t)p * KV + kvh) * D;
                if (!v->qwen) vis_rmsnorm(kh, j->L->k_norm, kh, D, v->eps);
                apply_rope_2d(kh, D, y, x);
            }
        }
    }
}

static void vis_attn_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    vis_attn_t *j = c;
    const lfm_vision *v = j->v;
    const int H = v->n_head, KV = v->n_kv_head, D = v->head_dim, grp = H / KV;
    const int np = j->np;
    const float sc = 1.0f / sqrtf((float)D);
    int lo, hi;
    while (pool_next(v->pool, np * H, 1, &lo, &hi)) {
        for (int idx = lo; idx < hi; idx++) {
            int p = idx / H, h = idx % H, kvh = h / grp;
            const float *qh = j->q + ((size_t)p * H + h) * D;
            float m = -INFINITY, l = 0.0f;
            float acc[128] = { 0 };
            for (int kp = 0; kp < np; kp++) {
                const float *kh = j->k + ((size_t)kp * KV + kvh) * D;
                const float *vh = j->v_buf + ((size_t)kp * KV + kvh) * D;
                float s = dot_f32(qh, kh, D) * sc;
                if (s > m) {
                    float alpha = expf(m - s);
                    l = l * alpha + 1.0f;
                    m = s;
                    for (int d = 0; d < D; d++) acc[d] = acc[d] * alpha + vh[d];
                } else {
                    float beta = expf(s - m);
                    l += beta;
                    for (int d = 0; d < D; d++) acc[d] += beta * vh[d];
                }
            }
            float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
            float *oh = j->out + ((size_t)p * H + h) * D;
            for (int d = 0; d < D; d++) oh[d] = acc[d] * inv_l;
        }
    }
}

static int vision_encode_gpu(lfm_vision *v, const float *rgb, int dw, int wp, int hp, int n_vis, float *out) {
    const int np = wp * hp;
    const int E = v->n_embd, FF = v->n_ff, KVD = v->n_kv_head * v->head_dim;
    const int merged_dim = E * v->merge_size * v->merge_size;
    const int max_in = FF > E ? FF : E;
    size_t ha_elems = (size_t)np * (size_t)max_in;
    if ((size_t)n_vis * (size_t)merged_dim > ha_elems) ha_elems = (size_t)n_vis * (size_t)merged_dim;
    size_t b0_elems = (size_t)np * (size_t)(3 * E > FF ? 3 * E : FF);
    if ((size_t)n_vis * (size_t)merged_dim > b0_elems) b0_elems = (size_t)n_vis * (size_t)merged_dim;

    if (ensure_usm((void **)&v->g_x,   &v->g_x_is_gpu,   &v->g_x_bytes,   (size_t)np * E * sizeof(float)) ||
        ensure_usm(&v->g_ha,           &v->g_ha_is_gpu,  &v->g_ha_bytes,  ha_elems * sizeof(uint16_t)) ||
        ensure_usm((void **)&v->g_b0,  &v->g_b0_is_gpu,  &v->g_b0_bytes,  b0_elems * sizeof(float)) ||
        ensure_usm((void **)&v->g_b1,  &v->g_b1_is_gpu,  &v->g_b1_bytes,  (size_t)np * (FF > E ? FF : E) * sizeof(float)) ||
        ensure_usm((void **)&v->g_b2,  &v->g_b2_is_gpu,  &v->g_b2_bytes,  (size_t)np * E * sizeof(float)) ||
        ensure_usm((void **)&v->g_b3,  &v->g_b3_is_gpu,  &v->g_b3_bytes,  (size_t)np * KVD * sizeof(float)) ||
        ensure_usm((void **)&v->g_out, &v->g_out_is_gpu, &v->g_out_bytes, (size_t)n_vis * v->proj_dim * sizeof(float)))
        return -1;

    const int prog_total = v->n_layer + 2;
    if (v->prog_cb) v->prog_cb(v->prog_user, 0, prog_total);

    patch_job_t pj = { v, rgb, dw, wp, hp, v->g_x };
    pool_enter(v->pool);
    pool_run(v->pool, patch_embd_job, &pj);
    pool_leave(v->pool);
    if (v->prog_cb) v->prog_cb(v->prog_user, 1, prog_total);

    lfm_gpu *g = v->gpu;
    lfm_gpu_events_reset(g, v->n_layer);
    const float attn_scale = 1.0f / sqrtf((float)v->head_dim);

    for (int l = 0; l < v->n_layer; l++) {
        if (v->abort_flag && *v->abort_flag) {
            (void)lfm_gpu_sync(g);
            return -3;
        }
        const vis_layer *L = &v->layers[l];
        if (v->qwen) {
            if (lfm_gpu_vis_layernorm_f16(g, v->g_x, L->ln1, L->ln1_b, v->g_ha, np, E, v->eps)) goto gpu_fail;
            if (vis_gpu_mm1(v, &L->q, v->g_ha, E, np, v->g_b0, 3 * E)) goto gpu_fail;
            if (lfm_gpu_vis_qkv_prep_rope(g, v->g_b0, L->qkv_b, v->g_b1, v->g_b2, v->g_b3,
                                          NULL, NULL, np, wp, v->n_head, v->n_kv_head, v->head_dim, v->eps, 1))
                goto gpu_fail;
            if (lfm_gpu_vis_attn_bidir_f16(g, v->g_b1, v->g_b2, v->g_b3, v->g_ha,
                                           np, v->n_head, v->n_kv_head, v->head_dim, attn_scale))
                goto gpu_fail;
            if (vis_gpu_mm1(v, &L->o, v->g_ha, E, np, v->g_b2, E)) goto gpu_fail;
            if (lfm_gpu_vis_bias_add_res(g, v->g_x, v->g_b2, L->o_b, np, E)) goto gpu_fail;

            if (lfm_gpu_vis_layernorm_f16(g, v->g_x, L->ln2, L->ln2_b, v->g_ha, np, E, v->eps)) goto gpu_fail;
            if (vis_gpu_mm1(v, &L->ffn_up, v->g_ha, E, np, v->g_b0, FF)) goto gpu_fail;
            if (lfm_gpu_vis_bias_gelu_f16(g, v->g_b0, L->up_b, v->g_ha, np, FF, 0)) goto gpu_fail;
            if (vis_gpu_mm1(v, &L->ffn_down, v->g_ha, FF, np, v->g_b2, E)) goto gpu_fail;
            if (lfm_gpu_vis_bias_add_res(g, v->g_x, v->g_b2, L->down_b, np, E)) goto gpu_fail;
        } else {
            if (lfm_gpu_rmsnorm_f16(g, v->g_x, E, L->ln1, v->g_ha, E, np, E, v->eps)) goto gpu_fail;
            if (L->is_conv) {
                if (vis_gpu_mm1(v, &L->conv_in, v->g_ha, E, np, v->g_b0, 3 * E)) goto gpu_fail;
                if (lfm_gpu_vis_conv2d_spatial_f16(g, v->g_b0, L->conv_spatial, v->g_ha, hp, wp, E)) goto gpu_fail;
                if (vis_gpu_mm1(v, &L->conv_out, v->g_ha, E, np, v->g_b2, E)) goto gpu_fail;
            } else {
                mm_task tqkv[3] = {
                    { &L->q.qm, v->g_b0, E },
                    { &L->k.qm, v->g_b1, KVD },
                    { &L->v.qm, v->g_b3, KVD }
                };
                if (vis_gpu_mm_tasks(v, tqkv, 3, v->g_ha, E, np)) goto gpu_fail;
                if (lfm_gpu_vis_qkv_prep_rope(g, NULL, NULL, v->g_b0, v->g_b1, v->g_b3,
                                              L->q_norm, L->k_norm, np, wp, v->n_head, v->n_kv_head,
                                              v->head_dim, v->eps, 0))
                    goto gpu_fail;
                if (lfm_gpu_vis_attn_bidir_f16(g, v->g_b0, v->g_b1, v->g_b3, v->g_ha,
                                               np, v->n_head, v->n_kv_head, v->head_dim, attn_scale))
                    goto gpu_fail;
                if (vis_gpu_mm1(v, &L->o, v->g_ha, E, np, v->g_b2, E)) goto gpu_fail;
            }
            if (lfm_gpu_vis_bias_add_res(g, v->g_x, v->g_b2, NULL, np, E)) goto gpu_fail;

            if (lfm_gpu_rmsnorm_f16(g, v->g_x, E, L->ln2, v->g_ha, E, np, E, v->eps)) goto gpu_fail;
            void *ffn_in_f16 = v->g_ha;
            int fused_ok = 0;
            if (L->ffn_gate.type == GT_Q8_0 && L->ffn_up.type == GT_Q8_0 && lfm_gpu_gu_2d_enabled(g) && np >= 16) {
                if (lfm_gpu_mm_q4_f16_gate_up_act_async(g, &L->ffn_gate.qm, &L->ffn_up.qm,
                                                        v->g_ha, E, (void *)v->g_b0, FF, np, LFM_ACT_SILU) == 0) {
                    ffn_in_f16 = (void *)v->g_b0;
                    fused_ok = 1;
                }
            } else if (L->ffn_gate.qm.fp16_b && L->ffn_up.qm.fp16_b && (FF % 64) == 0) {
                if (lfm_gpu_gemm_gate_up_act_f16_async(g, v->g_ha, E, L->ffn_gate.qm.fp16_b, L->ffn_up.qm.fp16_b,
                                                       (void *)v->g_b0, FF, np, E, FF, LFM_ACT_SILU) == 0) {
                    ffn_in_f16 = (void *)v->g_b0;
                    fused_ok = 1;
                }
            }
            if (!fused_ok) {
                mm_task tgu[2] = { { &L->ffn_gate.qm, v->g_b0, FF }, { &L->ffn_up.qm, v->g_b1, FF } };
                if (vis_gpu_mm_tasks(v, tgu, 2, v->g_ha, E, np)) goto gpu_fail;
                if (lfm_gpu_silu_mul_f16(g, v->g_b0, FF, v->g_b1, FF, v->g_ha, FF, np, FF)) goto gpu_fail;
            }
            if (vis_gpu_mm1(v, &L->ffn_down, ffn_in_f16, FF, np, v->g_b2, E)) goto gpu_fail;
            if (lfm_gpu_vis_bias_add_res(g, v->g_x, v->g_b2, NULL, np, E)) goto gpu_fail;
        }
        lfm_gpu_signal_layer(g, l);
    }

    /* Projector: input LayerNorm + ms x ms merge -> mm0 + GELU(erf) -> mm2 + bias */
    if (lfm_gpu_vis_merge_norm_f16(g, v->g_x, v->mm_in_norm_w, v->mm_in_norm_b, v->g_ha,
                                   hp, wp, E, v->merge_size, v->qwen ? v->eps : 1e-6f))
        goto gpu_fail;
    if (vis_gpu_mm1(v, &v->mm0, v->g_ha, merged_dim, n_vis, v->g_b0, merged_dim)) goto gpu_fail;
    if (lfm_gpu_vis_bias_gelu_f16(g, v->g_b0, v->mm0_b, v->g_ha, n_vis, merged_dim, 1)) goto gpu_fail;
    if (vis_gpu_mm1(v, &v->mm2, v->g_ha, merged_dim, n_vis, v->g_out, v->proj_dim)) goto gpu_fail;
    if (lfm_gpu_vis_add_bias_f32(g, v->g_out, v->mm2_b, n_vis, v->proj_dim)) goto gpu_fail;

    vis_prog_wrap_t pw = { v->prog_cb, v->prog_user };
    int rc = lfm_gpu_sync_cb(g, v->prog_cb ? vis_gpu_prog_cb : NULL, &pw, v->abort_flag);
    if (rc == -2) return -3;
    if (rc != 0) return -1;
    memcpy(out, v->g_out, (size_t)n_vis * (size_t)v->proj_dim * sizeof(float));
    return 0;

gpu_fail:
    (void)lfm_gpu_sync(g);
    return -1;
}

int lfm_vision_encode(lfm_vision *v, const lfm_image *img,
                      float **embd_out, int *n_tokens_out,
                      int *grid_w_out, int *grid_h_out) {
    if (!v || !img || !img->rgb || !embd_out) return -1;
    int dw = 0, dh = 0, n_vis = 0;
    lfm_vision_target_size(v, img->width, img->height, &dw, &dh, &n_vis);
    const int wp = dw / v->patch_size, hp = dh / v->patch_size, np = wp * hp;
    const int E = v->n_embd, FF = v->n_ff, KVD = v->n_kv_head * v->head_dim;
    const int merged_dim = E * v->merge_size * v->merge_size;

    float *rgb = v->qwen ? preprocess_qwen(v, img, dw, dh) : preprocess_bicubic(v, img, dw, dh);
    if (!rgb) return -1;

    if (v->gpu && (v->gpu_force || np >= 16)) {
        float *out_gpu = malloc((size_t)n_vis * (size_t)v->proj_dim * sizeof(float));
        if (out_gpu) {
            int grc = vision_encode_gpu(v, rgb, dw, wp, hp, n_vis, out_gpu);
            if (grc == 0) {
                free(rgb);
                *embd_out = out_gpu;
                if (n_tokens_out) *n_tokens_out = n_vis;
                if (grid_w_out) *grid_w_out = wp / v->merge_size;
                if (grid_h_out) *grid_h_out = hp / v->merge_size;
                return 0;
            }
            free(out_gpu);
            if (grc == -3) { free(rgb); return -3; }
        }
    }

    int max_in = FF > merged_dim ? FF : merged_dim;
    if (E > max_in) max_in = E;

    float *x      = malloc((size_t)np * E * sizeof(float));
    float *b0     = malloc((size_t)np * (3 * E > FF ? 3 * E : FF) * sizeof(float));
    float *b1     = malloc((size_t)np * (FF > E ? FF : E) * sizeof(float));
    float *b2     = malloc((size_t)np * E * sizeof(float));
    float *b3     = malloc((size_t)np * KVD * sizeof(float));
    float *merged = malloc((size_t)n_vis * merged_dim * sizeof(float));
    float *mm_h   = malloc((size_t)n_vis * merged_dim * sizeof(float));
    float *out    = malloc((size_t)n_vis * v->proj_dim * sizeof(float));
    size_t aq_bytes = (size_t)(np > n_vis ? np : n_vis) * (size_t)max_in * sizeof(float);
    block_q8 *aq  = malloc(aq_bytes);
    float *tmp    = malloc((size_t)64 * max_in * sizeof(float));

    if (!x || !b0 || !b1 || !b2 || !b3 || !merged || !mm_h || !out || !aq || !tmp) {
        free(rgb); free(x); free(b0); free(b1); free(b2); free(b3);
        free(merged); free(mm_h); free(out); free(aq); free(tmp);
        return -1;
    }

    pool_enter(v->pool);
    const int prog_total = v->n_layer + 2;
    if (v->prog_cb) v->prog_cb(v->prog_user, 0, prog_total);

    patch_job_t pj = { v, rgb, dw, wp, hp, x };
    pool_run(v->pool, patch_embd_job, &pj);
    free(rgb);
    if (v->prog_cb) v->prog_cb(v->prog_user, 1, prog_total);

    for (int l = 0; l < v->n_layer; l++) {
        if (v->abort_flag && *v->abort_flag) {
            pool_leave(v->pool);
            free(x); free(b0); free(b1); free(b2); free(b3);
            free(merged); free(mm_h); free(out); free(aq); free(tmp);
            return -3;
        }
        const vis_layer *L = &v->layers[l];
        if (v->qwen) {
            for (int p = 0; p < np; p++)
                vis_layernorm(x + (size_t)p * E, L->ln1, L->ln1_b, b2 + (size_t)p * E, E, v->eps);
            vis_linear(v->pool, &L->q, L->qkv_b, b2, NULL, v->eps, aq, tmp, np, b0);
            for (int p = 0; p < np; p++) {
                const float *qkv = b0 + (size_t)p * 3 * E;
                memcpy(b1 + (size_t)p * E, qkv, (size_t)E * sizeof(float));
                memcpy(b2 + (size_t)p * E, qkv + E, (size_t)E * sizeof(float));
                memcpy(b3 + (size_t)p * E, qkv + 2 * E, (size_t)E * sizeof(float));
            }
            vis_attn_t aj = { v, L, b1, b2, b3, b0, np, wp };
            pool_run(v->pool, vis_qk_prep_job, &aj);
            pool_run(v->pool, vis_attn_job, &aj);
            vis_linear(v->pool, &L->o, L->o_b, b0, NULL, v->eps, aq, tmp, np, b2);
        } else if (L->is_conv) {
            vis_linear(v->pool, &L->conv_in, NULL, x, L->ln1, v->eps, aq, tmp, np, b0);
            conv2d_job_t cj = { b0, L->conv_spatial, b1, hp, wp, E, v->pool };
            pool_run(v->pool, conv2d_spatial_job, &cj);
            vis_linear(v->pool, &L->conv_out, NULL, b1, NULL, v->eps, aq, tmp, np, b2);
        } else {
            vis_linear(v->pool, &L->q, NULL, x, L->ln1, v->eps, aq, tmp, np, b0);
            vis_linear(v->pool, &L->k, NULL, x, L->ln1, v->eps, aq, tmp, np, b1);
            vis_linear(v->pool, &L->v, NULL, x, L->ln1, v->eps, aq, tmp, np, b3);
            vis_attn_t aj = { v, L, b0, b1, b3, b2, np, wp };
            pool_run(v->pool, vis_qk_prep_job, &aj);
            pool_run(v->pool, vis_attn_job, &aj);
            vis_linear(v->pool, &L->o, NULL, b2, NULL, v->eps, aq, tmp, np, b2);
        }
        for (size_t i = 0; i < (size_t)np * E; i++) x[i] += b2[i];

        if (v->qwen) {
            for (int p = 0; p < np; p++)
                vis_layernorm(x + (size_t)p * E, L->ln2, L->ln2_b, b2 + (size_t)p * E, E, v->eps);
            vis_linear(v->pool, &L->ffn_up, L->up_b, b2, NULL, v->eps, aq, tmp, np, b0);
            for (size_t i = 0; i < (size_t)np * FF; i++) {
                const float g = b0[i];
                b0[i] = 0.5f * g * (1.0f + tanhf(0.79788456f * g * (1.0f + 0.044715f * g * g)));
            }
            vis_linear(v->pool, &L->ffn_down, L->down_b, b0, NULL, v->eps, aq, tmp, np, b2);
        } else {
            vis_linear(v->pool, &L->ffn_gate, NULL, x, L->ln2, v->eps, aq, tmp, np, b0);
            vis_linear(v->pool, &L->ffn_up,   NULL, x, L->ln2, v->eps, aq, tmp, np, b1);
            for (size_t i = 0; i < (size_t)np * FF; i++) {
                float g = b0[i];
                b0[i] = (g / (1.0f + expf(-g))) * b1[i];
            }
            vis_linear(v->pool, &L->ffn_down, NULL, b0, NULL, v->eps, aq, tmp, np, b2);
        }
        for (size_t i = 0; i < (size_t)np * E; i++) x[i] += b2[i];
        if (v->prog_cb) v->prog_cb(v->prog_user, l + 2, prog_total);
    }

    /* Projector: input LayerNorm (eps=1e-6) + 2x2 spatial merge + 2-layer GELU MLP */
    for (int p = 0; p < np; p++)
        vis_layernorm(x + (size_t)p * E, v->mm_in_norm_w, v->mm_in_norm_b, x + (size_t)p * E, E, v->qwen ? v->eps : 1e-6f);

    const int ms = v->merge_size, mh = hp / ms, mw = wp / ms;
    for (int mr = 0; mr < mh; mr++) {
        for (int mc = 0; mc < mw; mc++) {
            float *dst = merged + ((size_t)mr * mw + mc) * merged_dim;
            int idx = 0;
            for (int dr = 0; dr < ms; dr++) {
                for (int dc = 0; dc < ms; dc++) {
                    int p = (mr * ms + dr) * wp + (mc * ms + dc);
                    memcpy(dst + (size_t)idx * E, x + (size_t)p * E, (size_t)E * sizeof(float));
                    idx++;
                }
            }
        }
    }

    vis_linear(v->pool, &v->mm0, v->mm0_b, merged, NULL, v->eps, aq, tmp, n_vis, mm_h);
    for (size_t i = 0; i < (size_t)n_vis * merged_dim; i++) {
        float g = mm_h[i];
        mm_h[i] = 0.5f * g * (1.0f + erff(g * 0.7071067811865475f));
    }
    vis_linear(v->pool, &v->mm2, v->mm2_b, mm_h, NULL, v->eps, aq, tmp, n_vis, out);
    pool_leave(v->pool);

    free(x); free(b0); free(b1); free(b2); free(b3);
    free(merged); free(mm_h); free(aq); free(tmp);

    *embd_out = out;
    if (n_tokens_out) *n_tokens_out = n_vis;
    if (grid_w_out) *grid_w_out = mw;
    if (grid_h_out) *grid_h_out = mh;
    return 0;
}

int lfm_vision_find_mmproj(const char *model_path, char *out, size_t cap) {
    if (!model_path || !out || cap == 0) return -1;
    const char *sl = strrchr(model_path, '/');
    char dir[1024];
    if (sl) {
        size_t dlen = (size_t)(sl - model_path);
        if (dlen == 0) dlen = 1;
        if (dlen >= sizeof dir) return -1;
        memcpy(dir, model_path, dlen);
        dir[dlen] = '\0';
    } else {
        strcpy(dir, ".");
    }
    DIR *d = opendir(dir);
    if (!d) return -1;
    const char *mbase = sl ? sl + 1 : model_path;
    struct dirent *de;
    char best[512] = { 0 };
    int best_score = -1;
    while ((de = readdir(d)) != NULL) {
        const char *projector = strstr(de->d_name, ".mmproj");
        if (!strncmp(de->d_name, "mmproj", 6) || projector) {
            size_t nl = strlen(de->d_name);
            if (nl > 5 && strcmp(de->d_name + nl - 5, ".gguf") == 0) {
                int score = 0;
                if (projector && !strncmp(de->d_name, mbase, (size_t)(projector - de->d_name)))
                    score += 8;
                if (strstr(de->d_name, "Q8") || strstr(de->d_name, "q8")) score += 4;
                /* Prefer mmproj sharing the model family prefix (e.g. LFM3-VL-2B) */
                const char *dash = strchr(mbase, '-');
                if (dash) {
                    size_t plen = (size_t)(dash - mbase);
                    if (plen >= 3 && nl >= 7 + plen && strncmp(de->d_name + 7, mbase, plen) == 0) score += 2;
                }
                if (score > best_score || (score == best_score && strcmp(de->d_name, best) < 0)) {
                    best_score = score;
                    snprintf(best, sizeof best, "%s", de->d_name);
                }
            }
        }
    }
    closedir(d);
    if (best_score < 0) return -1;
    int n = snprintf(out, cap, "%s/%s", dir, best);
    return n >= 0 && (size_t)n < cap ? 0 : -1;
}
