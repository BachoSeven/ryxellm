#define _GNU_SOURCE
#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { const uint8_t *p, *end; int bad; } cur_t;

static int need(cur_t *c, uint64_t n) {
    if (c->bad || n > (uint64_t)(c->end - c->p)) { c->bad = 1; return 0; }
    return 1;
}
static uint32_t rd32(cur_t *c) { uint32_t v = 0; if (need(c, 4)) { memcpy(&v, c->p, 4); c->p += 4; } return v; }
static uint64_t rd64(cur_t *c) { uint64_t v = 0; if (need(c, 8)) { memcpy(&v, c->p, 8); c->p += 8; } return v; }

static int scalar_size(int t) {
    switch (t) {
    case GV_U8: case GV_I8: case GV_BOOL: return 1;
    case GV_U16: case GV_I16: return 2;
    case GV_U32: case GV_I32: case GV_F32: return 4;
    case GV_U64: case GV_I64: case GV_F64: return 8;
    default: return 0;
    }
}

/* skips one value of type t (payload only) */
static void skip_value(cur_t *c, int t) {
    if (t == GV_STR) { uint64_t n = rd64(c); if (need(c, n)) c->p += n; return; }
    int sz = scalar_size(t);
    if (!sz) { c->bad = 1; return; }
    if (need(c, (uint64_t)sz)) c->p += sz;
}

int gguf_type_block(int t) {
    switch (t) {
    case GT_F32: case GT_F16: case GT_BF16: return 1;
    case GT_Q4_0: case GT_Q4_1: case GT_Q8_0: case GT_IQ4_NL: return 32;
    case GT_Q4_K: case GT_Q5_K: case GT_Q6_K: return 256;
    case GT_NVFP4: return 64;
    case GT_PTQ1_0: return 128;
    }
    return 0;
}
static size_t type_bytes(int t) {
    switch (t) {
    case GT_F32: return 4; case GT_F16: case GT_BF16: return 2;
    case GT_Q4_0: case GT_IQ4_NL: return 18; case GT_Q4_1: return 20; case GT_Q8_0: return 34;
    case GT_Q4_K: return 144; case GT_Q5_K: return 176; case GT_Q6_K: return 210;
    case GT_NVFP4: return 36;
    case GT_PTQ1_0: return 28;
    }
    return 0;
}
size_t gguf_row_bytes(int t, int64_t n) {
    int b = gguf_type_block(t);
    if (!b || n < 0 || n % b) return 0;
    return (size_t)(n / b) * type_bytes(t);
}
const char *gguf_type_name(int t) {
    switch (t) {
    case GT_F32: return "F32"; case GT_F16: return "F16"; case GT_BF16: return "BF16";
    case GT_Q4_0: return "Q4_0"; case GT_Q4_1: return "Q4_1"; case GT_Q8_0: return "Q8_0";
    case GT_Q4_K: return "Q4_K"; case GT_Q5_K: return "Q5_K"; case GT_Q6_K: return "Q6_K";
    case GT_IQ4_NL: return "IQ4_NL";
    case GT_NVFP4: return "NVFP4";
    case GT_PTQ1_0: return "PTQ1_0";
    }
    return "?";
}

#define FAIL(...) do { snprintf(err, errcap, __VA_ARGS__); gguf_close(g); return 1; } while (0)

void gguf_close(gguf_file *g) {
    if (g->map && g->size) munmap((void *)g->map, g->size);
    if (g->fd >= 0) close(g->fd);
    free(g->kv); free(g->tensors);
    memset(g, 0, sizeof *g); g->fd = -1;
}

/* reads a length-prefixed string, returns pointer into the map */
static const char *rd_str(cur_t *c, uint32_t *len) {
    uint64_t n = rd64(c);
    if (!need(c, n)) { *len = 0; return NULL; }
    const char *s = (const char *)c->p; c->p += n; *len = (uint32_t)n;
    return s;
}

int gguf_open(gguf_file *g, const char *path, char *err, size_t errcap) {
    memset(g, 0, sizeof *g); g->fd = -1;
    g->fd = open(path, O_RDONLY);
    if (g->fd < 0) FAIL("open %s failed", path);
    struct stat st;
    if (fstat(g->fd, &st) || st.st_size < 24) FAIL("file too small or unreadable");
    g->size = (size_t)st.st_size;
    void *m = mmap(NULL, g->size, PROT_READ, MAP_PRIVATE, g->fd, 0);
    if (m == MAP_FAILED) { g->size = 0; FAIL("mmap failed"); }
    g->map = m;

    cur_t c = { g->map, g->map + g->size, 0 };
    if (memcmp(c.p, "GGUF", 4)) FAIL("bad magic");
    c.p += 4;
    g->version = rd32(&c);
    if (g->version != 3) FAIL("unsupported GGUF version %u (need 3)", g->version);
    g->n_tensors = rd64(&c);
    g->n_kv = rd64(&c);
    /* each kv needs >= 12 bytes, each tensor >= 24 */
    if (g->n_kv > g->size / 12 || g->n_tensors > g->size / 24) FAIL("implausible counts");

    g->kv = calloc(g->n_kv ? g->n_kv : 1, sizeof(gguf_kv));
    g->tensors = calloc(g->n_tensors ? g->n_tensors : 1, sizeof(gguf_tensor));
    if (!g->kv || !g->tensors) FAIL("out of memory");
    g->alignment = 32;

    for (uint64_t i = 0; i < g->n_kv; i++) {
        gguf_kv *kv = &g->kv[i];
        kv->key = rd_str(&c, &kv->key_len);
        kv->type = (int)rd32(&c);
        if (c.bad || !kv->key) FAIL("truncated metadata at kv %llu", (unsigned long long)i);
        if (kv->type == GV_ARR) {
            kv->arr_type = (int)rd32(&c);
            kv->arr_n = rd64(&c);
            kv->val = c.p;
            if (c.bad) FAIL("truncated array header at kv %llu", (unsigned long long)i);
            int sz = scalar_size(kv->arr_type);
            if (sz) {
                if (kv->arr_n > (uint64_t)(c.end - c.p) / (uint64_t)sz) FAIL("array overruns file");
                c.p += kv->arr_n * (uint64_t)sz;
            } else if (kv->arr_type == GV_STR) {
                for (uint64_t k = 0; k < kv->arr_n && !c.bad; k++) skip_value(&c, GV_STR);
            } else FAIL("unsupported array element type %d", kv->arr_type);
        } else {
            kv->val = c.p;
            skip_value(&c, kv->type);
        }
        if (c.bad) FAIL("truncated metadata value at kv %llu", (unsigned long long)i);
    }
    const gguf_kv *al = gguf_find_kv(g, "general.alignment");
    if (al && al->type == GV_U32) {
        memcpy(&g->alignment, al->val, 4);
        if (!g->alignment || (g->alignment & (g->alignment - 1)) || g->alignment > 4096) FAIL("bad alignment");
    }

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        uint32_t nl; const char *nm = rd_str(&c, &nl);
        uint32_t nd = rd32(&c);
        if (c.bad || !nm || nl >= sizeof t->name || nd < 1 || nd > GGUF_MAX_DIMS) FAIL("bad tensor header %llu", (unsigned long long)i);
        memcpy(t->name, nm, nl); t->name[nl] = 0;
        t->n_dims = (int)nd;
        for (int d = 0; d < GGUF_MAX_DIMS; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t v = rd64(&c);
            if (v == 0 || v > (1ull << 40)) FAIL("bad dim in %s", t->name);
            t->ne[d] = (int64_t)v;
        }
        t->type = (int)rd32(&c);
        t->offset = rd64(&c);
        if (c.bad) FAIL("truncated tensor info");
    }
    size_t hdr = (size_t)(c.p - g->map);
    g->data_off = (hdr + g->alignment - 1) / g->alignment * g->alignment;
    if (g->data_off > g->size) FAIL("data section beyond EOF");

    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        size_t rb = gguf_row_bytes(t->type, t->ne[0]);
        if (!rb) FAIL("tensor %s: unsupported type %d or ne0=%lld not block-aligned", t->name, t->type, (long long)t->ne[0]);
        unsigned __int128 total = (unsigned __int128)rb * (unsigned __int128)t->ne[1];
        total *= (unsigned __int128)t->ne[2];
        if (total > g->size) FAIL("tensor %s larger than file", t->name);
        total *= (unsigned __int128)t->ne[3];
        if (total > g->size) FAIL("tensor %s larger than file", t->name);
        t->nbytes = (size_t)total;
        if (t->offset % g->alignment) FAIL("tensor %s misaligned", t->name);
        if (t->offset > g->size - g->data_off || t->nbytes > g->size - g->data_off - t->offset)
            FAIL("tensor %s extends past EOF", t->name);
        t->data = g->map + g->data_off + t->offset;
    }
    return 0;
}

const gguf_kv *gguf_find_kv(const gguf_file *g, const char *key) {
    size_t kl = strlen(key);
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (g->kv[i].key_len == kl && !memcmp(g->kv[i].key, key, kl)) return &g->kv[i];
    return NULL;
}
int gguf_get_u32(const gguf_file *g, const char *key, uint32_t *out) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv || kv->type == GV_ARR) return 0;
    if (kv->type == GV_U32 || kv->type == GV_I32) { memcpy(out, kv->val, 4); return 1; }
    if (kv->type == GV_U64 || kv->type == GV_I64) { uint64_t v; memcpy(&v, kv->val, 8); *out = (uint32_t)v; return 1; }
    return 0;
}
int gguf_get_bool(const gguf_file *g, const char *key, int *out) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv || kv->type == GV_ARR) return 0;
    if (kv->type == GV_BOOL || kv->type == GV_U8 || kv->type == GV_I8) { *out = kv->val[0] != 0; return 1; }
    if (kv->type == GV_U32 || kv->type == GV_I32) { uint32_t v; memcpy(&v, kv->val, 4); *out = v != 0; return 1; }
    return 0;
}
int gguf_get_f32(const gguf_file *g, const char *key, float *out) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != GV_F32) return 0;
    memcpy(out, kv->val, 4); return 1;
}
int gguf_get_str(const gguf_file *g, const char *key, char *out, size_t cap) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != GV_STR || !cap) return 0;
    uint64_t n; memcpy(&n, kv->val, 8);
    if (n >= cap) n = cap - 1;
    memcpy(out, kv->val + 8, n); out[n] = 0; return 1;
}
int gguf_get_i32_arr(const gguf_file *g, const char *key, int32_t *out, int max_n) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != GV_ARR) return -1;
    int esz = scalar_size(kv->arr_type);
    if (!esz) return -1;
    int n = (int)kv->arr_n;
    int take = out && max_n > 0 ? (n < max_n ? n : max_n) : 0;
    const uint8_t *p = kv->val;
    for (int i = 0; i < take; i++) {
        switch (kv->arr_type) {
        case GV_I32: { int32_t v; memcpy(&v, p + (size_t)i * 4, 4); out[i] = v; break; }
        case GV_U32: { uint32_t v; memcpy(&v, p + (size_t)i * 4, 4); out[i] = (int32_t)v; break; }
        case GV_BOOL: case GV_U8: out[i] = (int32_t)p[i]; break;
        case GV_I8: out[i] = (int32_t)(int8_t)p[i]; break;
        case GV_I16: { int16_t v; memcpy(&v, p + (size_t)i * 2, 2); out[i] = (int32_t)v; break; }
        case GV_U16: { uint16_t v; memcpy(&v, p + (size_t)i * 2, 2); out[i] = (int32_t)v; break; }
        case GV_I64: { int64_t v; memcpy(&v, p + (size_t)i * 8, 8); out[i] = (int32_t)v; break; }
        case GV_U64: { uint64_t v; memcpy(&v, p + (size_t)i * 8, 8); out[i] = (int32_t)v; break; }
        default: return -1;
        }
    }
    return n;
}
const gguf_tensor *gguf_find_tensor(const gguf_file *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (!strcmp(g->tensors[i].name, name)) return &g->tensors[i];
    return NULL;
}
