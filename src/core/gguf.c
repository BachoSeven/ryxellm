#define _GNU_SOURCE
#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { const uint8_t *p, *end; int bad; } gguf_cursor;

static int need(gguf_cursor *c, uint64_t n) {
    if (c->bad || n > (uint64_t)(c->end - c->p)) { c->bad = 1; return 0; }
    return 1;
}
static uint32_t rd32(gguf_cursor *c) { uint32_t v = 0; if (need(c, 4)) { memcpy(&v, c->p, 4); c->p += 4; } return v; }
static uint64_t rd64(gguf_cursor *c) { uint64_t v = 0; if (need(c, 8)) { memcpy(&v, c->p, 8); c->p += 8; } return v; }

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
static void skip_value(gguf_cursor *c, int t) {
    if (t == GV_STR) { uint64_t n = rd64(c); if (need(c, n)) c->p += n; return; }
    int sz = scalar_size(t);
    if (!sz) { c->bad = 1; return; }
    if (need(c, (uint64_t)sz)) c->p += sz;
}

int gguf_type_block(int t) {
    switch (t) {
    case GT_F32: case GT_F16: case GT_BF16: return 1;
    case GT_Q4_0: case GT_Q4_1: case GT_Q8_0: case GT_IQ4_NL: return 32;
    case GT_Q4_K: case GT_Q5_K: case GT_Q6_K: case GT_IQ4_XS: return 256;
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
    case GT_IQ4_XS: return 136;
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
    case GT_IQ4_NL: return "IQ4_NL"; case GT_IQ4_XS: return "IQ4_XS";
    case GT_NVFP4: return "NVFP4";
    case GT_PTQ1_0: return "PTQ1_0";
    }
    return "?";
}

#define FAIL(...) do { snprintf(err, errcap, __VA_ARGS__); gguf_close(g); return 1; } while (0)

void gguf_close(gguf_file *g) {
    if (g->shards) {
        for (int i = 0; i < g->n_shards; i++) {
            if (g->shards[i].map && g->shards[i].size)
                munmap((void *)g->shards[i].map, g->shards[i].size);
            if (g->shards[i].fd >= 0)
                close(g->shards[i].fd);
        }
        free(g->shards);
    } else {
        if (g->map && g->size) munmap((void *)g->map, g->size);
        if (g->fd >= 0) close(g->fd);
    }
    free(g->kv); free(g->tensors);
    memset(g, 0, sizeof *g); g->fd = -1;
}

/* reads a length-prefixed string, returns pointer into the map */
static const char *rd_str(gguf_cursor *c, uint32_t *len) {
    uint64_t n = rd64(c);
    if (!need(c, n)) { *len = 0; return NULL; }
    const char *s = (const char *)c->p; c->p += n; *len = (uint32_t)n;
    return s;
}

static int parse_digits5(const char *s) {
    int v = 0;
    for (int i = 0; i < 5; i++) {
        if (s[i] < '0' || s[i] > '9') return -1;
        v = v * 10 + (s[i] - '0');
    }
    return v;
}

/* Detects *-IIIII-of-NNNNN.gguf; returns 1 if matched with valid counts, 0 otherwise. */
static int parse_split_path(const char *path, size_t *prefix_len, int *shard_no, int *shard_count) {
    size_t len = strlen(path);
    /* "-00001-of-00002.gguf" is 20 chars */
    if (len <= 20) return 0;
    const char *suf = path + len - 20;
    if (suf[0] != '-' || memcmp(suf + 6, "-of-", 4) != 0 || strcmp(suf + 15, ".gguf") != 0)
        return 0;
    int no  = parse_digits5(suf + 1);
    int cnt = parse_digits5(suf + 10);
    if (no < 1 || cnt < 1 || no > cnt) return 0;
    *prefix_len = len - 20;
    *shard_no = no;
    *shard_count = cnt;
    return 1;
}

static int mmap_shard(const char *path, gguf_shard *sh, char *err, size_t errcap) {
    sh->map = NULL; sh->size = 0; sh->fd = -1; sh->data_off = 0;
    sh->fd = open(path, O_RDONLY);
    if (sh->fd < 0) { snprintf(err, errcap, "open %s failed", path); return 1; }
    struct stat st;
    if (fstat(sh->fd, &st) || st.st_size < 24) {
        snprintf(err, errcap, "file %s too small or unreadable", path);
        return 1;
    }
    sh->size = (size_t)st.st_size;
    void *m = mmap(NULL, sh->size, PROT_READ, MAP_PRIVATE, sh->fd, 0);
    if (m == MAP_FAILED) {
        sh->size = 0;
        snprintf(err, errcap, "mmap %s failed", path);
        return 1;
    }
    sh->map = m;
    return 0;
}

static int parse_tensors_section(gguf_cursor *c, gguf_tensor *tensors, uint64_t n_tensors,
                                 const gguf_shard *sh, uint16_t shard_idx,
                                 uint32_t alignment, size_t *out_data_off,
                                 char *err, size_t errcap) {
    for (uint64_t i = 0; i < n_tensors; i++) {
        gguf_tensor *t = &tensors[i];
        uint32_t nl; const char *nm = rd_str(c, &nl);
        uint32_t nd = rd32(c);
        if (c->bad || !nm || nl >= sizeof t->name || nd < 1 || nd > GGUF_MAX_DIMS) {
            snprintf(err, errcap, "bad tensor header %llu", (unsigned long long)i);
            return 1;
        }
        memcpy(t->name, nm, nl); t->name[nl] = 0;
        t->n_dims = (int)nd;
        for (int d = 0; d < GGUF_MAX_DIMS; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t v = rd64(c);
            if (v == 0 || v > (1ull << 40)) {
                snprintf(err, errcap, "bad dim in %s", t->name);
                return 1;
            }
            t->ne[d] = (int64_t)v;
        }
        t->type = (int)rd32(c);
        t->offset = rd64(c);
        t->shard = shard_idx;
        if (c->bad) { snprintf(err, errcap, "truncated tensor info"); return 1; }
    }
    size_t hdr = (size_t)(c->p - sh->map);
    size_t data_off = (hdr + alignment - 1) / alignment * alignment;
    if (data_off > sh->size) { snprintf(err, errcap, "data section beyond EOF"); return 1; }
    *out_data_off = data_off;

    for (uint64_t i = 0; i < n_tensors; i++) {
        gguf_tensor *t = &tensors[i];
        size_t rb = gguf_row_bytes(t->type, t->ne[0]);
        if (!rb) {
            snprintf(err, errcap, "tensor %s: unsupported type %d or ne0=%lld not block-aligned",
                     t->name, t->type, (long long)t->ne[0]);
            return 1;
        }
        unsigned __int128 total = (unsigned __int128)rb * (unsigned __int128)t->ne[1];
        total *= (unsigned __int128)t->ne[2];
        if (total > sh->size) { snprintf(err, errcap, "tensor %s larger than file", t->name); return 1; }
        total *= (unsigned __int128)t->ne[3];
        if (total > sh->size) { snprintf(err, errcap, "tensor %s larger than file", t->name); return 1; }
        t->nbytes = (size_t)total;
        if (t->offset % alignment) { snprintf(err, errcap, "tensor %s misaligned", t->name); return 1; }
        if (t->offset > sh->size - data_off || t->nbytes > sh->size - data_off - t->offset) {
            snprintf(err, errcap, "tensor %s extends past EOF", t->name);
            return 1;
        }
        t->data = sh->map + data_off + t->offset;
    }
    return 0;
}

int gguf_open(gguf_file *g, const char *path, char *err, size_t errcap) {
    memset(g, 0, sizeof *g); g->fd = -1;

    size_t prefix_len = 0;
    int split_no = 1, split_cnt = 1;
    int is_split_name = parse_split_path(path, &prefix_len, &split_no, &split_cnt);

    char *shard_path = NULL;
    const char *path0 = path;
    if (is_split_name && split_cnt > 1) {
        shard_path = malloc(prefix_len + 32);
        if (!shard_path) FAIL("out of memory");
        snprintf(shard_path, prefix_len + 32, "%.*s-%05d-of-%05d.gguf",
                 (int)prefix_len, path, 1, split_cnt);
        path0 = shard_path;
    }

    g->shards = calloc((size_t)split_cnt, sizeof(gguf_shard));
    if (!g->shards) { free(shard_path); FAIL("out of memory"); }
    for (int i = 0; i < split_cnt; i++) g->shards[i].fd = -1;
    g->n_shards = split_cnt;

    if (mmap_shard(path0, &g->shards[0], err, errcap) != 0) {
        free(shard_path); gguf_close(g); return 1;
    }
    g->map = g->shards[0].map;
    g->size = g->shards[0].size;
    g->fd = g->shards[0].fd;

    gguf_cursor c = { g->shards[0].map, g->shards[0].map + g->shards[0].size, 0 };
    if (memcmp(c.p, "GGUF", 4)) { free(shard_path); FAIL("bad magic"); }
    c.p += 4;
    g->version = rd32(&c);
    if (g->version != 3) { free(shard_path); FAIL("unsupported GGUF version %u (need 3)", g->version); }
    g->n_tensors = rd64(&c);
    g->n_kv = rd64(&c);
    /* each kv needs >= 12 bytes, each tensor >= 24 */
    if (g->n_kv > g->shards[0].size / 12 || g->n_tensors > g->shards[0].size / 24) {
        free(shard_path); FAIL("implausible counts");
    }

    g->kv = calloc(g->n_kv ? g->n_kv : 1, sizeof(gguf_kv));
    g->tensors = calloc(g->n_tensors ? g->n_tensors : 1, sizeof(gguf_tensor));
    if (!g->kv || !g->tensors) { free(shard_path); FAIL("out of memory"); }
    g->alignment = 32;

    for (uint64_t i = 0; i < g->n_kv; i++) {
        gguf_kv *kv = &g->kv[i];
        kv->key = rd_str(&c, &kv->key_len);
        kv->type = (int)rd32(&c);
        if (c.bad || !kv->key) { free(shard_path); FAIL("truncated metadata at kv %llu", (unsigned long long)i); }
        if (kv->type == GV_ARR) {
            kv->arr_type = (int)rd32(&c);
            kv->arr_n = rd64(&c);
            kv->val = c.p;
            if (c.bad) { free(shard_path); FAIL("truncated array header at kv %llu", (unsigned long long)i); }
            int sz = scalar_size(kv->arr_type);
            if (sz) {
                if (kv->arr_n > (uint64_t)(c.end - c.p) / (uint64_t)sz) { free(shard_path); FAIL("array overruns file"); }
                c.p += kv->arr_n * (uint64_t)sz;
            } else if (kv->arr_type == GV_STR) {
                for (uint64_t k = 0; k < kv->arr_n && !c.bad; k++) skip_value(&c, GV_STR);
            } else { free(shard_path); FAIL("unsupported array element type %d", kv->arr_type); }
        } else {
            kv->val = c.p;
            skip_value(&c, kv->type);
        }
        if (c.bad) { free(shard_path); FAIL("truncated metadata value at kv %llu", (unsigned long long)i); }
    }
    const gguf_kv *al = gguf_find_kv(g, "general.alignment");
    if (al && al->type == GV_U32) {
        memcpy(&g->alignment, al->val, 4);
        if (!g->alignment || (g->alignment & (g->alignment - 1)) || g->alignment > 4096) {
            free(shard_path); FAIL("bad alignment");
        }
    }

    if (parse_tensors_section(&c, g->tensors, g->n_tensors, &g->shards[0], 0,
                              g->alignment, &g->shards[0].data_off, err, errcap) != 0) {
        free(shard_path); gguf_close(g); return 1;
    }
    g->data_off = g->shards[0].data_off;

    uint32_t meta_split_cnt = 0;
    if (gguf_get_u32(g, "split.count", &meta_split_cnt) && meta_split_cnt > 1) {
        if (!is_split_name || split_cnt <= 1) {
            free(shard_path);
            FAIL("split GGUF (split.count=%u) requires -IIIII-of-NNNNN.gguf filename", meta_split_cnt);
        }
        if (meta_split_cnt != (uint32_t)split_cnt) {
            free(shard_path);
            FAIL("split.count %u does not match filename shard count %d", meta_split_cnt, split_cnt);
        }
    }

    for (int s = 1; s < split_cnt; s++) {
        snprintf(shard_path, prefix_len + 32, "%.*s-%05d-of-%05d.gguf",
                 (int)prefix_len, path, s + 1, split_cnt);
        gguf_shard *sh = &g->shards[s];
        if (mmap_shard(shard_path, sh, err, errcap) != 0) {
            free(shard_path); gguf_close(g); return 1;
        }
        gguf_cursor sc = { sh->map, sh->map + sh->size, 0 };
        if (memcmp(sc.p, "GGUF", 4)) { free(shard_path); FAIL("bad magic in shard %d", s + 1); }
        sc.p += 4;
        uint32_t s_ver = rd32(&sc);
        if (s_ver != 3) { free(shard_path); FAIL("unsupported GGUF version %u in shard %d", s_ver, s + 1); }
        uint64_t s_nt = rd64(&sc);
        uint64_t s_nkv = rd64(&sc);
        if (s_nkv > sh->size / 12 || s_nt > sh->size / 24) {
            free(shard_path); FAIL("implausible counts in shard %d", s + 1);
        }
        uint32_t s_align = 32;
        for (uint64_t i = 0; i < s_nkv; i++) {
            uint32_t kl = 0;
            const char *k = rd_str(&sc, &kl);
            int vt = (int)rd32(&sc);
            if (sc.bad || !k) { free(shard_path); FAIL("truncated metadata in shard %d", s + 1); }
            if (vt == GV_ARR) {
                int at = (int)rd32(&sc);
                uint64_t an = rd64(&sc);
                if (sc.bad) { free(shard_path); FAIL("truncated array header in shard %d", s + 1); }
                int sz = scalar_size(at);
                if (sz) {
                    if (an > (uint64_t)(sc.end - sc.p) / (uint64_t)sz) {
                        free(shard_path); FAIL("array overruns shard %d", s + 1);
                    }
                    sc.p += an * (uint64_t)sz;
                } else if (at == GV_STR) {
                    for (uint64_t k2 = 0; k2 < an && !sc.bad; k2++) skip_value(&sc, GV_STR);
                } else { free(shard_path); FAIL("unsupported array element type %d in shard %d", at, s + 1); }
            } else {
                if (kl == 17 && !memcmp(k, "general.alignment", 17) && vt == GV_U32 && need(&sc, 4)) {
                    memcpy(&s_align, sc.p, 4);
                    sc.p += 4;
                    if (!s_align || (s_align & (s_align - 1)) || s_align > 4096) {
                        free(shard_path); FAIL("bad alignment in shard %d", s + 1);
                    }
                } else {
                    skip_value(&sc, vt);
                }
            }
            if (sc.bad) { free(shard_path); FAIL("truncated metadata value in shard %d", s + 1); }
        }
        if (s_nt > 0) {
            gguf_tensor *grown = realloc(g->tensors, (g->n_tensors + s_nt) * sizeof(gguf_tensor));
            if (!grown) { free(shard_path); FAIL("out of memory"); }
            g->tensors = grown;
            if (parse_tensors_section(&sc, g->tensors + g->n_tensors, s_nt, sh, (uint16_t)s,
                                      s_align, &sh->data_off, err, errcap) != 0) {
                free(shard_path); gguf_close(g); return 1;
            }
            g->n_tensors += s_nt;
        } else {
            size_t hdr = (size_t)(sc.p - sh->map);
            sh->data_off = (hdr + s_align - 1) / s_align * s_align;
            if (sh->data_off > sh->size) { free(shard_path); FAIL("data section beyond EOF in shard %d", s + 1); }
        }
        g->size += sh->size;
    }

    free(shard_path);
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
int gguf_get_u64_arr(const gguf_file *g, const char *key, uint64_t *out, int max_n) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != GV_ARR) return -1;
    int esz = scalar_size(kv->arr_type);
    if (!esz) return -1;
    int n = (int)kv->arr_n;
    int take = out && max_n > 0 ? (n < max_n ? n : max_n) : 0;
    const uint8_t *p = kv->val;
    for (int i = 0; i < take; i++) {
        switch (kv->arr_type) {
        case GV_U64: { uint64_t v; memcpy(&v, p + (size_t)i * 8, 8); out[i] = v; break; }
        case GV_I64: { int64_t v; memcpy(&v, p + (size_t)i * 8, 8); out[i] = (uint64_t)v; break; }
        case GV_U32: { uint32_t v; memcpy(&v, p + (size_t)i * 4, 4); out[i] = (uint64_t)v; break; }
        case GV_I32: { int32_t v; memcpy(&v, p + (size_t)i * 4, 4); out[i] = (uint64_t)v; break; }
        case GV_U16: { uint16_t v; memcpy(&v, p + (size_t)i * 2, 2); out[i] = (uint64_t)v; break; }
        case GV_I16: { int16_t v; memcpy(&v, p + (size_t)i * 2, 2); out[i] = (uint64_t)v; break; }
        case GV_BOOL: case GV_U8: out[i] = (uint64_t)p[i]; break;
        case GV_I8: out[i] = (uint64_t)(int64_t)(int8_t)p[i]; break;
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
