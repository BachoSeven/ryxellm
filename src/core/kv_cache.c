#define _POSIX_C_SOURCE 200809L
#include "kv_cache.h"
#include "engine_int.h"
#include "mtp_nextn.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define XELLM_KV_INDEX_MAGIC   0x31584449564B4558ull /* "XEKVIDX1" */
#define XELLM_KV_NODE_MAGIC    0x31444E564B455831ull /* "1XEKVND1" */
#define XELLM_KV_CACHE_VERSION 3u

#ifndef XELLM_KV_CODE_HASH
#define XELLM_KV_CODE_HASH 0ULL
#endif

uint64_t xellm_kv_cache_code_hash(void) {
    return (uint64_t)XELLM_KV_CODE_HASH;
}

struct xellm_kv_cache {
    char *root_dir;
    char *nodes_dir;
    char *index_path;
    char *lock_path;
    uint64_t max_bytes;
    uint64_t model_fingerprint;
    xellm_kv_fmt kv_format;
    char model_name[64];
};

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t entry_count;
    uint64_t total_bytes;
    uint64_t kv_code_hash;
} xellm_kv_index_header;

typedef xellm_kv_cache_entry_info xellm_kv_index_entry;

static void drop_file_page_cache(FILE *fp) {
    if (!fp) return;
#ifdef POSIX_FADV_DONTNEED
    fflush(fp);
    int fd = fileno(fp);
    if (fd >= 0) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
}

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t kv_format;
    uint64_t kv_code_hash;
    uint64_t model_fingerprint;
    uint64_t parent_hash;
    uint64_t node_hash;
    uint32_t pos_start;
    uint32_t pos_end;
    uint32_t n_attn;
    uint32_t has_qsa;
    uint64_t conv_bytes;
    uint64_t gdn_conv_bytes;
    uint64_t gdn_mat_bytes;
    uint64_t ple_conv_bytes;
    uint64_t swa_bytes;
    uint64_t global_kv_bytes;
    uint64_t qsa_bytes;
    uint64_t mtp_h_bytes;
    uint64_t mtp_kv_bytes;
    uint64_t mtp_qsa_bytes;
    int32_t  mtp_pos;
    int32_t  mtp_has_pending;
    int32_t  mtp_kv_eb;
    int32_t  image_start;
    int32_t  image_width;
    int32_t  image_height;
} xellm_kv_node_header;

typedef struct {
    xellm_kv_index_entry *entries;
    uint32_t count;
    uint32_t capacity;
    uint64_t total_bytes;
} xellm_kv_manifest;

static uint64_t now_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t fnv1a_mix(uint64_t hash, const void *data, size_t len) {
    const uint8_t *bytes = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)bytes[i];
        hash *= 0x100000001b3ull;
    }
    return hash;
}

/* Canonical prefix hash over tokens[0..pos_end): invariant under radix splits of pos_start. */
static uint64_t compute_node_hash(uint64_t model_fp, xellm_kv_fmt fmt,
                                  uint32_t pos_end, const int32_t *all_tokens) {
    uint64_t hash = 0xcbf29ce484222325ull;
    uint32_t fmt_u32 = (uint32_t)fmt;
    hash = fnv1a_mix(hash, &model_fp, sizeof(model_fp));
    hash = fnv1a_mix(hash, &fmt_u32, sizeof(fmt_u32));
    hash = fnv1a_mix(hash, &pos_end, sizeof(pos_end));
    hash = fnv1a_mix(hash, all_tokens, (size_t)pos_end * sizeof(int32_t));
    if (hash == 0) hash = 1;
    return hash;
}

static int mkdir_recursive(const char *path) {
    if (!path || !*path) return -1;
    size_t len = strlen(path);
    char *tmp = malloc(len + 1);
    if (!tmp) return -1;
    memcpy(tmp, path, len + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) { free(tmp); return -1; }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) { free(tmp); return -1; }
    free(tmp);
    return 0;
}

int xellm_kv_cache_parse_size(const char *str, uint64_t *bytes_out) {
    if (!str || !*str || !bytes_out) return -1;
    char *end = NULL;
    double val = strtod(str, &end);
    if (end == str || val < 0.0) return -1;
    while (*end && isspace((unsigned char)*end)) end++;
    uint64_t mult = 1;
    if (*end) {
        char unit = (char)toupper((unsigned char)*end);
        if (unit == 'K') mult = 1024ull;
        else if (unit == 'M') mult = 1024ull * 1024ull;
        else if (unit == 'G') mult = 1024ull * 1024ull * 1024ull;
        else if (unit == 'T') mult = 1024ull * 1024ull * 1024ull * 1024ull;
        else if (unit == 'B') mult = 1;
        else return -1;
        end++;
        if (*end == 'i' || *end == 'I') end++;
        if (*end == 'b' || *end == 'B') end++;
        while (*end && isspace((unsigned char)*end)) end++;
        if (*end != '\0') return -1;
    }
    *bytes_out = (uint64_t)(val * (double)mult);
    return 0;
}

int xellm_kv_cache_default_dir(char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && *xdg) {
        int n = snprintf(out, cap, "%s/xellm/kv", xdg);
        return (n > 0 && (size_t)n < cap) ? 0 : -1;
    }
    const char *home = getenv("HOME");
    if (home && *home) {
        int n = snprintf(out, cap, "%s/.cache/xellm/kv", home);
        return (n > 0 && (size_t)n < cap) ? 0 : -1;
    }
    int n = snprintf(out, cap, "/tmp/xellm-kv");
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

uint64_t xellm_kv_cache_model_fingerprint(const xellm_model *model) {
    if (!model) return 0;
    const xellm_config *cfg = &model->cfg;
    uint64_t hash = 0xcbf29ce484222325ull;
    hash = fnv1a_mix(hash, &cfg->arch, sizeof(cfg->arch));
    hash = fnv1a_mix(hash, &cfg->n_embd, sizeof(cfg->n_embd));
    hash = fnv1a_mix(hash, &cfg->n_vocab, sizeof(cfg->n_vocab));
    hash = fnv1a_mix(hash, &cfg->n_ff, sizeof(cfg->n_ff));
    hash = fnv1a_mix(hash, &cfg->n_layer, sizeof(cfg->n_layer));
    hash = fnv1a_mix(hash, &cfg->n_head, sizeof(cfg->n_head));
    hash = fnv1a_mix(hash, &cfg->n_kv_head, sizeof(cfg->n_kv_head));
    hash = fnv1a_mix(hash, &cfg->head_dim, sizeof(cfg->head_dim));
    hash = fnv1a_mix(hash, &cfg->head_dim_swa, sizeof(cfg->head_dim_swa));
    hash = fnv1a_mix(hash, &cfg->rope_dim, sizeof(cfg->rope_dim));
    hash = fnv1a_mix(hash, &cfg->rope_dim_swa, sizeof(cfg->rope_dim_swa));
    hash = fnv1a_mix(hash, &cfg->conv_k, sizeof(cfg->conv_k));
    hash = fnv1a_mix(hash, &cfg->eps, sizeof(cfg->eps));
    hash = fnv1a_mix(hash, &cfg->rope_base, sizeof(cfg->rope_base));
    hash = fnv1a_mix(hash, &cfg->rope_base_swa, sizeof(cfg->rope_base_swa));
    hash = fnv1a_mix(hash, cfg->kind, (size_t)cfg->n_layer * sizeof(cfg->kind[0]));
    hash = fnv1a_mix(hash, cfg->window, (size_t)cfg->n_layer * sizeof(cfg->window[0]));
    hash = fnv1a_mix(hash, cfg->kv_head, (size_t)cfg->n_layer * sizeof(cfg->kv_head[0]));
    hash = fnv1a_mix(hash, cfg->head_dim_l, (size_t)cfg->n_layer * sizeof(cfg->head_dim_l[0]));
    hash = fnv1a_mix(hash, &model->gguf.size, sizeof(model->gguf.size));
    hash = fnv1a_mix(hash, &model->gguf.n_tensors, sizeof(model->gguf.n_tensors));
    for (uint64_t i = 0; i < model->gguf.n_tensors; i++) {
        const gguf_tensor *t = &model->gguf.tensors[i];
        if (t->name[0]) hash = fnv1a_mix(hash, t->name, strlen(t->name));
        hash = fnv1a_mix(hash, &t->type, sizeof(t->type));
        hash = fnv1a_mix(hash, &t->n_dims, sizeof(t->n_dims));
        hash = fnv1a_mix(hash, t->ne, sizeof(t->ne));
        hash = fnv1a_mix(hash, &t->offset, sizeof(t->offset));
    }
    return hash;
}

static void node_file_path(const xellm_kv_cache *cache, uint64_t node_hash, char *out, size_t cap) {
    snprintf(out, cap, "%s/%016llx.kvnode", cache->nodes_dir, (unsigned long long)node_hash);
}

static int acquire_lock(const xellm_kv_cache *cache) {
    int fd = open(cache->lock_path, O_CREAT | O_RDWR, 0644);
    if (fd < 0) return -1;
    while (flock(fd, LOCK_EX) != 0) {
        if (errno != EINTR) { close(fd); return -1; }
    }
    return fd;
}

static void release_lock(int fd) {
    if (fd >= 0) {
        flock(fd, LOCK_UN);
        close(fd);
    }
}

static void purge_stale_nodes_unlocked(const xellm_kv_cache *cache) {
    DIR *dp = opendir(cache->nodes_dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char p[4200];
        snprintf(p, sizeof(p), "%s/%s", cache->nodes_dir, de->d_name);
        unlink(p);
    }
    closedir(dp);
}

static int manifest_save_atomic(const xellm_kv_cache *cache, const xellm_kv_manifest *manifest);

static int manifest_load(const xellm_kv_cache *cache, xellm_kv_manifest *manifest) {
    memset(manifest, 0, sizeof(*manifest));
    FILE *fp = fopen(cache->index_path, "rb");
    if (!fp) return 0; /* empty manifest on first run */
    xellm_kv_index_header hdr;
    int valid = (fread(&hdr, sizeof(hdr), 1, fp) == 1 &&
                 hdr.magic == XELLM_KV_INDEX_MAGIC &&
                 hdr.version == XELLM_KV_CACHE_VERSION &&
                 hdr.kv_code_hash == (uint64_t)XELLM_KV_CODE_HASH);
    if (!valid) {
        fclose(fp);
        /* Auto-invalidate stale cache from an older version or modified KV/TQ4 code. */
        purge_stale_nodes_unlocked(cache);
        manifest_save_atomic(cache, manifest);
        return 0;
    }
    if (hdr.entry_count > 0) {
        manifest->entries = malloc((size_t)hdr.entry_count * sizeof(xellm_kv_index_entry));
        if (!manifest->entries) { fclose(fp); return -1; }
        size_t got = fread(manifest->entries, sizeof(xellm_kv_index_entry), hdr.entry_count, fp);
        manifest->count = (uint32_t)got;
        manifest->capacity = hdr.entry_count;
        for (uint32_t i = 0; i < manifest->count; i++) {
            manifest->total_bytes += manifest->entries[i].file_bytes;
        }
    }
    fclose(fp);
    return 0;
}

static void manifest_free(xellm_kv_manifest *manifest) {
    free(manifest->entries);
    memset(manifest, 0, sizeof(*manifest));
}

static int manifest_save_atomic(const xellm_kv_cache *cache, const xellm_kv_manifest *manifest) {
    char tmp_path[4128];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", cache->index_path, (long)getpid());
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) return -1;
    xellm_kv_index_header hdr = {
        .magic = XELLM_KV_INDEX_MAGIC,
        .version = XELLM_KV_CACHE_VERSION,
        .entry_count = manifest->count,
        .total_bytes = manifest->total_bytes,
        .kv_code_hash = (uint64_t)XELLM_KV_CODE_HASH
    };
    int ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    if (ok && manifest->count > 0) {
        ok = (fwrite(manifest->entries, sizeof(xellm_kv_index_entry), manifest->count, fp) == manifest->count);
    }
    if (ok) ok = (fflush(fp) == 0);
    fclose(fp);
    if (!ok || rename(tmp_path, cache->index_path) != 0) {
        unlink(tmp_path);
        return -1;
    }
    return 0;
}

static void manifest_evict_lru_leaves(const xellm_kv_cache *cache, xellm_kv_manifest *manifest, uint64_t max_bytes) {
    while (manifest->total_bytes > max_bytes && manifest->count > 0) {
        uint32_t victim_idx = UINT32_MAX;
        uint64_t oldest_ns = UINT64_MAX;
        for (uint32_t i = 0; i < manifest->count; i++) {
            uint64_t nh = manifest->entries[i].node_hash;
            int has_child = 0;
            for (uint32_t j = 0; j < manifest->count; j++) {
                if (i != j && manifest->entries[j].parent_hash == nh) {
                    has_child = 1;
                    break;
                }
            }
            if (!has_child && manifest->entries[i].last_used_ns <= oldest_ns) {
                oldest_ns = manifest->entries[i].last_used_ns;
                victim_idx = i;
            }
        }
        if (victim_idx == UINT32_MAX) break;
        char path[4096];
        node_file_path(cache, manifest->entries[victim_idx].node_hash, path, sizeof(path));
        unlink(path);
        manifest->total_bytes -= manifest->entries[victim_idx].file_bytes;
        manifest->entries[victim_idx] = manifest->entries[manifest->count - 1];
        manifest->count--;
    }
}

static int manifest_find_entry(const xellm_kv_manifest *manifest, uint64_t node_hash) {
    for (uint32_t i = 0; i < manifest->count; i++) {
        if (manifest->entries[i].node_hash == node_hash) return (int)i;
    }
    return -1;
}

static int verify_node_tokens(const xellm_kv_cache *cache, const xellm_kv_index_entry *entry,
                              const int32_t *tokens, xellm_kv_node_header *hdr_out) {
    char path[4096];
    node_file_path(cache, entry->node_hash, path, sizeof(path));
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    xellm_kv_node_header hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
        hdr.magic != XELLM_KV_NODE_MAGIC ||
        hdr.version != XELLM_KV_CACHE_VERSION ||
        hdr.kv_code_hash != (uint64_t)XELLM_KV_CODE_HASH ||
        hdr.node_hash != entry->node_hash ||
        hdr.model_fingerprint != cache->model_fingerprint ||
        hdr.kv_format != (uint32_t)cache->kv_format ||
        hdr.pos_start != entry->pos_start ||
        hdr.pos_end != entry->pos_end ||
        hdr.pos_end <= hdr.pos_start) {
        fclose(fp);
        return 0;
    }
    uint32_t seg_len = hdr.pos_end - hdr.pos_start;
    int32_t *disk_toks = malloc((size_t)seg_len * sizeof(int32_t));
    if (!disk_toks) { fclose(fp); return 0; }
    int match = (fread(disk_toks, sizeof(int32_t), seg_len, fp) == seg_len) &&
                (memcmp(disk_toks, tokens + hdr.pos_start, (size_t)seg_len * sizeof(int32_t)) == 0);
    free(disk_toks);
    fclose(fp);
    if (match && hdr_out) *hdr_out = hdr;
    return match;
}

static void extract_model_name(const xellm_model *model, char *out, size_t cap) {
    out[0] = '\0';
    if (!model) return;
    if (gguf_get_str(&model->gguf, "general.name", out, cap) && out[0]) return;
    if (gguf_get_str(&model->gguf, "general.basename", out, cap) && out[0]) return;
    if (gguf_get_str(&model->gguf, "general.architecture", out, cap) && out[0]) return;
    static const char *const arch_names[] = { "lfm2", "gemma4", "qwen35", "inkling2", "inkling2_loop", "qwen4exp" };
    int a = model->cfg.arch;
    const char *an = (a >= 0 && a < (int)(sizeof(arch_names) / sizeof(arch_names[0]))) ? arch_names[a] : "model";
    snprintf(out, cap, "%s-%dL", an, model->cfg.n_layer);
}

static void make_segment_preview(const xellm_tok *tok, const int32_t *tokens, uint32_t seg_len,
                                 char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!tok || !tokens || seg_len == 0) return;
    size_t max_body = (cap > 4u) ? (cap - 4u) : 0u;
    size_t pos = 0;
    int prev_space = 0;
    int truncated = 0;
    uint32_t limit = seg_len < 64u ? seg_len : 64u;
    if (seg_len > limit) truncated = 1;
    for (uint32_t i = 0; i < limit; i++) {
        char piece[256];
        int plen_i = xellm_tok_decode(tok, tokens[i], 0, piece, sizeof(piece));
        if (plen_i <= 0) continue;
        size_t plen = (size_t)plen_i;
        if (plen >= sizeof(piece)) plen = sizeof(piece) - 1;
        for (size_t k = 0; k < plen; k++) {
            unsigned char ch = (unsigned char)piece[k];
            if (ch == '\r') continue;
            if (ch == '\n') {
                if (pos > 0) {
                    if (pos + 3u > max_body) { truncated = 1; goto done; }
                    /* UTF-8 '↵' (E2 86 B5) */
                    out[pos++] = (char)0xE2;
                    out[pos++] = (char)0x86;
                    out[pos++] = (char)0xB5;
                    prev_space = 0;
                }
                continue;
            }
            if (ch == '\t' || ch == ' ') {
                if (pos > 0 && !prev_space) {
                    if (pos + 1u > max_body) { truncated = 1; goto done; }
                    out[pos++] = ' ';
                    prev_space = 1;
                }
                continue;
            }
            if (ch < 0x20 || ch == 0x7F) continue;
            if (pos + 1u > max_body) { truncated = 1; goto done; }
            out[pos++] = (char)ch;
            prev_space = 0;
        }
    }
done:
    /* Trim trailing incomplete UTF-8 sequence */
    while (pos > 0 && ((unsigned char)out[pos - 1] & 0xC0u) == 0x80u) pos--;
    if (pos > 0 && ((unsigned char)out[pos - 1] & 0x80u)) {
        unsigned char lead = (unsigned char)out[pos - 1];
        if ((lead & 0xE0u) == 0xC0u || (lead & 0xF0u) == 0xE0u || (lead & 0xF8u) == 0xF0u) pos--;
    }
    while (pos > 0 && out[pos - 1] == ' ') pos--;
    if (truncated && pos + 3u < cap) {
        out[pos++] = '.';
        out[pos++] = '.';
        out[pos++] = '.';
    }
    out[pos] = '\0';
}

xellm_kv_cache *xellm_kv_cache_open(const xellm_model *model, xellm_kv_fmt kv_format,
                                uint32_t precision_flags,
                                const char *dir_override, uint64_t max_bytes) {
    if (!model || max_bytes == 0) return NULL;
    char dir_buf[4096];
    const char *dir = dir_override;
    if (!dir || !*dir) {
        if (xellm_kv_cache_default_dir(dir_buf, sizeof(dir_buf)) != 0) return NULL;
        dir = dir_buf;
    }
    xellm_kv_cache *cache = calloc(1, sizeof(*cache));
    if (!cache) return NULL;
    size_t dlen = strlen(dir);
    cache->root_dir   = malloc(dlen + 1);
    cache->nodes_dir  = malloc(dlen + 32);
    cache->index_path = malloc(dlen + 32);
    cache->lock_path  = malloc(dlen + 32);
    if (!cache->root_dir || !cache->nodes_dir || !cache->index_path || !cache->lock_path) {
        xellm_kv_cache_close(cache);
        return NULL;
    }
    memcpy(cache->root_dir, dir, dlen + 1);
    snprintf(cache->nodes_dir, dlen + 32, "%s/nodes", dir);
    snprintf(cache->index_path, dlen + 32, "%s/index.bin", dir);
    snprintf(cache->lock_path, dlen + 32, "%s/index.lock", dir);
    if (mkdir_recursive(cache->nodes_dir) != 0) {
        xellm_kv_cache_close(cache);
        return NULL;
    }
    cache->max_bytes = max_bytes;
    uint64_t fp = xellm_kv_cache_model_fingerprint(model);
    if (precision_flags != 0u) {
        fp = fnv1a_mix(fp, &precision_flags, sizeof(precision_flags));
    }
    cache->model_fingerprint = fp;
    cache->kv_format = kv_format;
    extract_model_name(model, cache->model_name, sizeof(cache->model_name));
    return cache;
}

void xellm_kv_cache_close(xellm_kv_cache *cache) {
    if (!cache) return;
    free(cache->root_dir);
    free(cache->nodes_dir);
    free(cache->index_path);
    free(cache->lock_path);
    free(cache);
}

static void find_deepest_chain(const xellm_kv_cache *cache, const xellm_kv_manifest *manifest,
                               const int32_t *tokens, int n_tokens,
                               int *chain_indices, int max_chain, int *chain_len_out) {
    uint64_t parent_hash = 0;
    uint32_t cur_pos = 0;
    int depth = 0;
    while (depth < max_chain && cur_pos < (uint32_t)n_tokens) {
        int best_idx = -1;
        uint32_t best_end = cur_pos;
        for (uint32_t i = 0; i < manifest->count; i++) {
            const xellm_kv_index_entry *e = &manifest->entries[i];
            if (e->model_fingerprint == cache->model_fingerprint &&
                e->kv_format == (uint32_t)cache->kv_format &&
                e->parent_hash == parent_hash &&
                e->pos_start == cur_pos &&
                e->pos_end <= (uint32_t)n_tokens &&
                e->pos_end > best_end) {
                if (verify_node_tokens(cache, e, tokens, NULL)) {
                    best_idx = (int)i;
                    best_end = e->pos_end;
                }
            }
        }
        if (best_idx < 0) break;
        chain_indices[depth++] = best_idx;
        parent_hash = manifest->entries[best_idx].node_hash;
        cur_pos = best_end;
    }
    *chain_len_out = depth;
}

static size_t compute_global_kv_slice_bytes(const xellm_session *s, uint32_t pos_start, uint32_t pos_end) {
    size_t len = (size_t)(pos_end - pos_start);
    size_t total = 0;
    for (int a = 0; a < s->n_attn; a++) {
        if (s->win_a[a] == 0) total += 2u * len * s->kv_row_bytes_a[a];
    }
    return total;
}

static size_t compute_swa_snap_bytes(const xellm_session *s, uint32_t pos_end) {
    size_t total = 0;
    for (int a = 0; a < s->n_attn; a++) {
        if (s->win_a[a] > 0) {
            uint32_t cnt = pos_end < (uint32_t)s->win_a[a] ? pos_end : (uint32_t)s->win_a[a];
            total += 2u * (size_t)cnt * s->kv_row_bytes_a[a];
        }
    }
    return total;
}

static size_t compute_qsa_slice_bytes(const xellm_session *s, uint32_t pos_start, uint32_t pos_end) {
    const xellm_config *c = &s->engine->model->cfg;
    if (c->arch != ARCH_QWEN4EXP || c->indexer_kpool <= 0 || !s->idx_k_raw || !s->idx_k_pool) return 0;
    size_t hd = (size_t)c->indexer_head_dim * sizeof(float);
    size_t raw_cnt = (size_t)(pos_end - pos_start);
    uint32_t p0 = pos_start / (uint32_t)c->indexer_kpool;
    uint32_t p1 = pos_end / (uint32_t)c->indexer_kpool;
    size_t pool_cnt = (size_t)(p1 - p0 + 1u);
    return (size_t)s->n_attn * (raw_cnt + pool_cnt) * hd;
}

static int copy_stream_bytes(FILE *src, FILE *dst, size_t nbytes) {
    uint8_t buf[16384];
    size_t rem = nbytes;
    while (rem > 0) {
        size_t chunk = rem < sizeof(buf) ? rem : sizeof(buf);
        if (fread(buf, 1, chunk, src) != chunk || fwrite(buf, 1, chunk, dst) != chunk) return -1;
        rem -= chunk;
    }
    return 0;
}

static uint32_t node_common_prefix_len(const xellm_kv_cache *cache, const xellm_kv_index_entry *entry,
                                       const int32_t *tokens, uint32_t n_tokens,
                                       xellm_kv_node_header *hdr_out) {
    if (n_tokens <= entry->pos_start || entry->pos_end <= entry->pos_start) return 0;
    char path[4096];
    node_file_path(cache, entry->node_hash, path, sizeof(path));
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    xellm_kv_node_header hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
        hdr.magic != XELLM_KV_NODE_MAGIC ||
        hdr.version != XELLM_KV_CACHE_VERSION ||
        hdr.kv_code_hash != (uint64_t)XELLM_KV_CODE_HASH ||
        hdr.node_hash != entry->node_hash ||
        hdr.model_fingerprint != cache->model_fingerprint ||
        hdr.kv_format != (uint32_t)cache->kv_format ||
        hdr.pos_start != entry->pos_start ||
        hdr.pos_end != entry->pos_end) {
        fclose(fp);
        return 0;
    }
    uint32_t seg_len = hdr.pos_end - hdr.pos_start;
    uint32_t max_cmp = n_tokens - hdr.pos_start;
    if (max_cmp > seg_len) max_cmp = seg_len;
    int32_t *disk_toks = malloc((size_t)max_cmp * sizeof(int32_t));
    if (!disk_toks) { fclose(fp); return 0; }
    uint32_t lcp = 0;
    if (fread(disk_toks, sizeof(int32_t), max_cmp, fp) == max_cmp) {
        const int32_t *want = tokens + hdr.pos_start;
        while (lcp < max_cmp && disk_toks[lcp] == want[lcp]) lcp++;
    }
    free(disk_toks);
    fclose(fp);
    if (lcp > 0 && hdr_out) *hdr_out = hdr;
    return lcp;
}

/* Rewrite an existing trie node E ([old_start..pos_end)) in-place into trimmed child [split_pos..pos_end)
 * under new_parent_hash, keeping E's canonical node_hash so all descendants remain valid untouched. */
static int trim_existing_node_in_place(const xellm_kv_cache *cache, const xellm_session *session,
                                       xellm_kv_manifest *manifest, int entry_idx,
                                       uint64_t new_parent_hash, uint32_t split_pos,
                                       const xellm_tok *tok) {
    xellm_kv_index_entry *entry = &manifest->entries[entry_idx];
    if (split_pos <= entry->pos_start || split_pos >= entry->pos_end) return -1;

    char path[4096], tmp_path[4128];
    node_file_path(cache, entry->node_hash, path, sizeof(path));
    snprintf(tmp_path, sizeof(tmp_path), "%s.trim.%ld", path, (long)getpid());
    FILE *in = fopen(path, "rb");
    if (!in) return -1;
    xellm_kv_node_header hdr;
    if (fread(&hdr, sizeof(hdr), 1, in) != 1 ||
        hdr.magic != XELLM_KV_NODE_MAGIC || hdr.version != XELLM_KV_CACHE_VERSION ||
        hdr.kv_code_hash != (uint64_t)XELLM_KV_CODE_HASH ||
        hdr.n_attn != (uint32_t)session->n_attn ||
        hdr.pos_start != entry->pos_start || hdr.pos_end != entry->pos_end) {
        fclose(in);
        return -1;
    }

    uint32_t old_start = hdr.pos_start, pos_end = hdr.pos_end;
    uint32_t old_len = pos_end - old_start;
    uint32_t lcp = split_pos - old_start;
    uint32_t new_len = pos_end - split_pos;

    int32_t *old_toks = malloc((size_t)old_len * sizeof(int32_t));
    if (!old_toks || fread(old_toks, sizeof(int32_t), old_len, in) != old_len) {
        free(old_toks);
        fclose(in);
        return -1;
    }

    const xellm_config *c = &session->engine->model->cfg;
    xellm_kv_node_header new_hdr = hdr;
    new_hdr.parent_hash = new_parent_hash;
    new_hdr.pos_start = split_pos;
    new_hdr.global_kv_bytes = compute_global_kv_slice_bytes(session, split_pos, pos_end);
    new_hdr.qsa_bytes = hdr.has_qsa ? compute_qsa_slice_bytes(session, split_pos, pos_end) : 0;

    FILE *out = fopen(tmp_path, "wb");
    if (!out) { free(old_toks); fclose(in); return -1; }
    int ok = (fwrite(&new_hdr, sizeof(new_hdr), 1, out) == 1) &&
             (fwrite(old_toks + lcp, sizeof(int32_t), new_len, out) == new_len);

    /* 1. Slice global KV layers to [split_pos..pos_end) */
    for (int a = 0; ok && a < session->n_attn; a++) {
        if (session->win_a[a] == 0) {
            size_t row_b = session->kv_row_bytes_a[a];
            size_t skip_b = (size_t)lcp * row_b;
            size_t keep_b = (size_t)new_len * row_b;
            if (fseek(in, (long)skip_b, SEEK_CUR) != 0 || copy_stream_bytes(in, out, keep_b) != 0 ||
                fseek(in, (long)skip_b, SEEK_CUR) != 0 || copy_stream_bytes(in, out, keep_b) != 0)
                ok = 0;
        }
    }

    /* 2. Copy SWA snapshot verbatim (snapshot is at pos_end) */
    if (ok && hdr.swa_bytes > 0 && copy_stream_bytes(in, out, (size_t)hdr.swa_bytes) != 0) ok = 0;

    /* 3. Slice QSA indexer delta to [split_pos..pos_end) */
    if (ok && hdr.has_qsa && hdr.qsa_bytes > 0 && c->indexer_kpool > 0) {
        size_t hd = (size_t)c->indexer_head_dim * sizeof(float);
        uint32_t old_p0 = old_start / (uint32_t)c->indexer_kpool;
        uint32_t new_p0 = split_pos / (uint32_t)c->indexer_kpool;
        uint32_t p1 = pos_end / (uint32_t)c->indexer_kpool;
        size_t skip_raw = (size_t)lcp * hd, keep_raw = (size_t)new_len * hd;
        size_t skip_pool = (size_t)(new_p0 - old_p0) * hd;
        size_t keep_pool = (size_t)(p1 - new_p0 + 1u) * hd;
        for (int a = 0; ok && a < session->n_attn; a++) {
            if (fseek(in, (long)skip_raw, SEEK_CUR) != 0 || copy_stream_bytes(in, out, keep_raw) != 0 ||
                fseek(in, (long)skip_pool, SEEK_CUR) != 0 || copy_stream_bytes(in, out, keep_pool) != 0)
                ok = 0;
        }
    }

    /* 4. Copy recurrent + MTP tail verbatim to EOF */
    if (ok) {
        size_t tail_bytes = (size_t)(hdr.conv_bytes + hdr.gdn_conv_bytes + hdr.gdn_mat_bytes +
                                     hdr.ple_conv_bytes + hdr.mtp_h_bytes + hdr.mtp_kv_bytes + hdr.mtp_qsa_bytes);
        if (tail_bytes > 0 && copy_stream_bytes(in, out, tail_bytes) != 0) ok = 0;
    }

    long new_sz = ok ? ftell(out) : -1;
    if (ok) ok = (fflush(out) == 0);
    fclose(out);
    fclose(in);

    if (!ok || new_sz <= 0 || rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        free(old_toks);
        return -1;
    }

    manifest->total_bytes -= entry->file_bytes;
    entry->parent_hash = new_parent_hash;
    entry->pos_start = split_pos;
    entry->file_bytes = (uint64_t)new_sz;
    manifest->total_bytes += (uint64_t)new_sz;
    if (tok) {
        make_segment_preview(tok, old_toks + lcp, new_len, entry->preview, sizeof(entry->preview));
    } else {
        entry->preview[0] = '\0';
    }
    free(old_toks);
    return 0;
}

/* Zero-recompute radix split on restore for pure-attention models (0 recurrent state & SWA covers split). */
static int try_pure_attn_radix_split(const xellm_kv_cache *cache, const xellm_session *session,
                                     xellm_kv_manifest *manifest, uint64_t parent_hash,
                                     uint32_t cur_pos, const int32_t *tokens, int n_tokens) {
    if (xellm_conv_state_bytes(session) > 0 || xellm_gdn_conv_bytes(session) > 0 ||
        xellm_gdn_mat_bytes(session) > 0 || xellm_ple_conv_bytes(session) > 0)
        return -1;
    if (session->engine->model->cfg.arch == ARCH_QWEN4EXP) return -1;

    int best_idx = -1;
    uint32_t best_lcp = 0;
    xellm_kv_node_header best_hdr;
    for (uint32_t i = 0; i < manifest->count; i++) {
        const xellm_kv_index_entry *e = &manifest->entries[i];
        if (e->model_fingerprint != cache->model_fingerprint ||
            e->kv_format != (uint32_t)cache->kv_format ||
            e->parent_hash != parent_hash ||
            e->pos_start != cur_pos)
            continue;
        /* Verify SWA windows cover [0..e->pos_end) so slicing to split_pos needs no evicted tokens */
        int swa_ok = 1;
        for (int a = 0; a < session->n_attn; a++) {
            if (session->win_a[a] > 0 && e->pos_end > (uint32_t)session->win_a[a]) { swa_ok = 0; break; }
        }
        if (!swa_ok) continue;
        xellm_kv_node_header h;
        uint32_t lcp = node_common_prefix_len(cache, e, tokens, (uint32_t)n_tokens, &h);
        if (lcp > best_lcp && lcp < (e->pos_end - e->pos_start)) {
            best_lcp = lcp;
            best_idx = (int)i;
            best_hdr = h;
        }
    }
    if (best_idx < 0 || best_lcp == 0) return -1;

    uint32_t split_pos = cur_pos + best_lcp;
    uint64_t new_hash = compute_node_hash(cache->model_fingerprint, cache->kv_format, split_pos, tokens);
    if (manifest_find_entry(manifest, new_hash) >= 0) return -1;

    char src_path[4096], dst_path[4096], tmp_path[4128];
    node_file_path(cache, manifest->entries[best_idx].node_hash, src_path, sizeof(src_path));
    node_file_path(cache, new_hash, dst_path, sizeof(dst_path));
    snprintf(tmp_path, sizeof(tmp_path), "%s.split.%ld", dst_path, (long)getpid());

    FILE *in = fopen(src_path, "rb");
    if (!in) return -1;
    uint32_t old_len = best_hdr.pos_end - cur_pos;
    if (fseek(in, (long)(sizeof(xellm_kv_node_header) + (size_t)old_len * sizeof(int32_t)), SEEK_SET) != 0) {
        fclose(in);
        return -1;
    }

    xellm_kv_node_header p_hdr = best_hdr;
    p_hdr.parent_hash = parent_hash;
    p_hdr.node_hash = new_hash;
    p_hdr.pos_start = cur_pos;
    p_hdr.pos_end = split_pos;
    p_hdr.global_kv_bytes = compute_global_kv_slice_bytes(session, cur_pos, split_pos);
    p_hdr.swa_bytes = compute_swa_snap_bytes(session, split_pos);
    p_hdr.qsa_bytes = 0; p_hdr.has_qsa = 0;
    p_hdr.mtp_h_bytes = 0; p_hdr.mtp_kv_bytes = 0; p_hdr.mtp_qsa_bytes = 0;
    p_hdr.mtp_has_pending = 0; p_hdr.mtp_pos = 0;

    FILE *out = fopen(tmp_path, "wb");
    if (!out) { fclose(in); return -1; }
    int ok = (fwrite(&p_hdr, sizeof(p_hdr), 1, out) == 1) &&
             (fwrite(tokens + cur_pos, sizeof(int32_t), best_lcp, out) == best_lcp);

    /* 1. Copy prefix [cur_pos..split_pos) of each global KV layer */
    for (int a = 0; ok && a < session->n_attn; a++) {
        if (session->win_a[a] == 0) {
            size_t row_b = session->kv_row_bytes_a[a];
            size_t take_b = (size_t)best_lcp * row_b;
            size_t skip_b = (size_t)(old_len - best_lcp) * row_b;
            if (copy_stream_bytes(in, out, take_b) != 0 || fseek(in, (long)skip_b, SEEK_CUR) != 0 ||
                copy_stream_bytes(in, out, take_b) != 0 || fseek(in, (long)skip_b, SEEK_CUR) != 0)
                ok = 0;
        }
    }
    /* 2. Copy prefix [0..split_pos) of each SWA layer (guaranteed pos_end <= win_a[a]) */
    for (int a = 0; ok && a < session->n_attn; a++) {
        if (session->win_a[a] > 0) {
            size_t row_b = session->kv_row_bytes_a[a];
            size_t take_b = 2u * (size_t)split_pos * row_b;
            size_t skip_b = 2u * (size_t)(best_hdr.pos_end - split_pos) * row_b;
            if (copy_stream_bytes(in, out, take_b) != 0 || fseek(in, (long)skip_b, SEEK_CUR) != 0)
                ok = 0;
        }
    }

    long p_sz = ok ? ftell(out) : -1;
    if (ok) ok = (fflush(out) == 0);
    fclose(out);
    fclose(in);
    if (!ok || p_sz <= 0 || rename(tmp_path, dst_path) != 0) {
        unlink(tmp_path);
        return -1;
    }

    /* Trim existing child E in-place under new_hash; preserve its preview on the new parent */
    char old_preview[96];
    snprintf(old_preview, sizeof(old_preview), "%s", manifest->entries[best_idx].preview);
    if (trim_existing_node_in_place(cache, session, manifest, best_idx, new_hash, split_pos, NULL) != 0) {
        unlink(dst_path);
        return -1;
    }

    if (manifest->count == manifest->capacity) {
        uint32_t ncap = manifest->capacity ? manifest->capacity * 2u : 64u;
        xellm_kv_index_entry *ne = realloc(manifest->entries, (size_t)ncap * sizeof(xellm_kv_index_entry));
        if (!ne) return -1;
        manifest->entries = ne;
        manifest->capacity = ncap;
    }
    int new_idx = (int)manifest->count++;
    xellm_kv_index_entry ent;
    memset(&ent, 0, sizeof(ent));
    ent.node_hash = new_hash;
    ent.parent_hash = parent_hash;
    ent.model_fingerprint = cache->model_fingerprint;
    ent.kv_format = (uint32_t)cache->kv_format;
    ent.pos_start = cur_pos;
    ent.pos_end = split_pos;
    ent.file_bytes = (uint64_t)p_sz;
    ent.last_used_ns = now_monotonic_ns();
    snprintf(ent.model_name, sizeof(ent.model_name), "%s", cache->model_name);
    snprintf(ent.preview, sizeof(ent.preview), "%s", old_preview);
    manifest->entries[new_idx] = ent;
    manifest->total_bytes += (uint64_t)p_sz;
    return new_idx;
}

int xellm_kv_cache_split_hint(xellm_kv_cache *cache, const xellm_session *session,
                            const int32_t *tokens, int n_tokens, int matched_pos) {
    if (!cache || !session || !tokens || n_tokens <= 0 || matched_pos < 0 || matched_pos >= n_tokens) return 0;
    if (session->kv_fmt != cache->kv_format) return 0;

    size_t rec_bytes = xellm_conv_state_bytes(session) + xellm_gdn_conv_bytes(session) +
                       xellm_gdn_mat_bytes(session) + xellm_ple_conv_bytes(session);
    uint32_t min_split = (rec_bytes == 0) ? 1u : (rec_bytes <= 4u * 1024u * 1024u ? 32u : 128u);

    int lock_fd = acquire_lock(cache);
    if (lock_fd < 0) return 0;
    xellm_kv_manifest manifest;
    if (manifest_load(cache, &manifest) != 0) { release_lock(lock_fd); return 0; }

    int chain[256];
    int depth = 0;
    find_deepest_chain(cache, &manifest, tokens, n_tokens, chain, 256, &depth);
    uint32_t cur_pos = depth > 0 ? manifest.entries[chain[depth - 1]].pos_end : 0;
    uint64_t parent_hash = depth > 0 ? manifest.entries[chain[depth - 1]].node_hash : 0;

    uint32_t best_split = 0;
    if ((int)cur_pos == matched_pos) {
        for (uint32_t i = 0; i < manifest.count; i++) {
            const xellm_kv_index_entry *e = &manifest.entries[i];
            if (e->model_fingerprint != cache->model_fingerprint ||
                e->kv_format != (uint32_t)cache->kv_format ||
                e->parent_hash != parent_hash ||
                e->pos_start != cur_pos)
                continue;
            uint32_t lcp = node_common_prefix_len(cache, e, tokens, (uint32_t)n_tokens, NULL);
            if (lcp >= min_split && lcp < (e->pos_end - e->pos_start) &&
                cur_pos + lcp < (uint32_t)n_tokens && cur_pos + lcp > best_split) {
                best_split = cur_pos + lcp;
            }
        }
    }
    manifest_free(&manifest);
    release_lock(lock_fd);
    return (int)best_split;
}

int xellm_kv_cache_restore(xellm_kv_cache *cache, xellm_session *session,
                         const int32_t *tokens, int n_tokens) {
    if (!cache || !session || !tokens || n_tokens <= 0) return 0;
    if (session->kv_fmt != cache->kv_format) return 0;
    if (n_tokens > session->ctx) n_tokens = session->ctx;

    int lock_fd = acquire_lock(cache);
    if (lock_fd < 0) return -1;

    xellm_kv_manifest manifest;
    if (manifest_load(cache, &manifest) != 0) {
        release_lock(lock_fd);
        return -1;
    }

    int chain[256];
    int depth = 0;
    find_deepest_chain(cache, &manifest, tokens, n_tokens, chain, 256, &depth);

    /* For pure-attention models, attempt zero-recompute radix split on the deepest partial edge */
    uint32_t cur_pos = depth > 0 ? manifest.entries[chain[depth - 1]].pos_end : 0;
    uint64_t cur_parent = depth > 0 ? manifest.entries[chain[depth - 1]].node_hash : 0;
    if (depth < 256 && cur_pos < (uint32_t)n_tokens) {
        int split_idx = try_pure_attn_radix_split(cache, session, &manifest, cur_parent, cur_pos, tokens, n_tokens);
        if (split_idx >= 0) {
            chain[depth++] = split_idx;
            manifest_evict_lru_leaves(cache, &manifest, cache->max_bytes);
        }
    }
    if (depth == 0) {
        manifest_free(&manifest);
        release_lock(lock_fd);
        return 0;
    }

    uint32_t matched_pos = manifest.entries[chain[depth - 1]].pos_end;
    if (xellm_session_reserve(session, (int)matched_pos) != 0) {
        manifest_free(&manifest);
        release_lock(lock_fd);
        return -1;
    }
    xellm_session_reset(session);
    if (session->engine && session->engine->gpu) xellm_gpu_sync(session->engine->gpu);

    const xellm_config *c = &session->engine->model->cfg;
    const size_t conv_bytes = xellm_conv_state_bytes(session);
    const size_t gc_bytes = xellm_gdn_conv_bytes(session);
    const size_t gm_bytes = xellm_gdn_mat_bytes(session);
    const size_t pc_bytes = xellm_ple_conv_bytes(session);

    for (int ci = 0; ci < depth; ci++) {
        const xellm_kv_index_entry *entry = &manifest.entries[chain[ci]];
        char path[4096];
        node_file_path(cache, entry->node_hash, path, sizeof(path));
        FILE *fp = fopen(path, "rb");
        if (!fp) { manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1; }

        xellm_kv_node_header hdr;
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != XELLM_KV_NODE_MAGIC || hdr.n_attn != (uint32_t)session->n_attn) {
            fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
        }
        uint32_t seg_len = hdr.pos_end - hdr.pos_start;
        if (fseek(fp, (long)((size_t)seg_len * sizeof(int32_t)), SEEK_CUR) != 0) {
            fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
        }
        for (uint32_t p = hdr.pos_start; p < hdr.pos_end; p++) {
            session->prefix_hash[p + 1] = (session->prefix_hash[p] ^ (uint64_t)(tokens[p] + 1)) * FNV_PRIME;
            if (session->tok_hist) session->tok_hist[p] = tokens[p];
        }

        /* 1. Global KV slice [pos_start..pos_end) */
        for (int a = 0; a < session->n_attn; a++) {
            if (session->win_a[a] == 0) {
                size_t row_b = session->kv_row_bytes_a[a];
                size_t slice_b = (size_t)seg_len * row_b;
                uint8_t *kd = (uint8_t *)session->k_cache[a] + (size_t)hdr.pos_start * row_b;
                uint8_t *vd = (uint8_t *)session->v_cache[a] + (size_t)hdr.pos_start * row_b;
                if (fread(kd, 1, slice_b, fp) != slice_b || fread(vd, 1, slice_b, fp) != slice_b) {
                    fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
                }
            }
        }

        /* 2. SWA ring window snapshot (only apply from leaf) */
        if (ci == depth - 1) {
            for (int a = 0; a < session->n_attn; a++) {
                if (session->win_a[a] > 0) {
                    size_t row_b = session->kv_row_bytes_a[a];
                    uint32_t cnt = hdr.pos_end < (uint32_t)session->win_a[a] ? hdr.pos_end : (uint32_t)session->win_a[a];
                    uint32_t q0 = hdr.pos_end - cnt;
                    int cap_a = session->cap_a[a];
                    uint8_t *kc = (uint8_t *)session->k_cache[a];
                    uint8_t *vc = (uint8_t *)session->v_cache[a];
                    for (uint32_t q = q0; q < hdr.pos_end; q++) {
                        size_t off = (size_t)(q % (uint32_t)cap_a) * row_b;
                        if (fread(kc + off, 1, row_b, fp) != row_b || fread(vc + off, 1, row_b, fp) != row_b) {
                            fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
                        }
                    }
                }
            }
        } else if (hdr.swa_bytes > 0) {
            if (fseek(fp, (long)hdr.swa_bytes, SEEK_CUR) != 0) {
                fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
            }
        }

        /* 3. QSA indexer delta */
        if (hdr.has_qsa && hdr.qsa_bytes > 0 && session->idx_k_raw && session->idx_k_pool && c->indexer_kpool > 0) {
            size_t hd = (size_t)c->indexer_head_dim * sizeof(float);
            uint32_t p0 = hdr.pos_start / (uint32_t)c->indexer_kpool;
            uint32_t p1 = hdr.pos_end / (uint32_t)c->indexer_kpool;
            size_t raw_b = (size_t)seg_len * hd;
            size_t pool_b = (size_t)(p1 - p0 + 1u) * hd;
            for (int a = 0; a < session->n_attn; a++) {
                uint8_t *kr = (uint8_t *)session->idx_k_raw[a] + (size_t)hdr.pos_start * hd;
                uint8_t *kp = (uint8_t *)session->idx_k_pool[a] + (size_t)p0 * hd;
                if (fread(kr, 1, raw_b, fp) != raw_b || fread(kp, 1, pool_b, fp) != pool_b) {
                    fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
                }
            }
        } else if (hdr.qsa_bytes > 0) {
            if (fseek(fp, (long)hdr.qsa_bytes, SEEK_CUR) != 0) {
                fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
            }
        }

        /* 4. Leaf recurrent state */
        if (ci == depth - 1) {
            if (conv_bytes > 0 && hdr.conv_bytes == conv_bytes && session->conv) {
                if (fread(session->conv, 1, conv_bytes, fp) != conv_bytes) {
                    fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
                }
            }
            if (gc_bytes > 0 && hdr.gdn_conv_bytes == gc_bytes && session->gdn_conv) {
                if (fread(session->gdn_conv, 1, gc_bytes, fp) != gc_bytes) {
                    fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
                }
            }
            if (gm_bytes > 0 && hdr.gdn_mat_bytes == gm_bytes && session->gdn) {
                if (fread(session->gdn, 1, gm_bytes, fp) != gm_bytes) {
                    fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
                }
            }
            if (pc_bytes > 0 && hdr.ple_conv_bytes == pc_bytes && session->ple_conv) {
                if (fread(session->ple_conv, 1, pc_bytes, fp) != pc_bytes) {
                    fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
                }
            }
            if (hdr.mtp_h_bytes > 0 && session->mtp_on && session->mtp_pending_h &&
                hdr.mtp_h_bytes == (size_t)xellm_mtp_h_dim(session->engine->model) * sizeof(float)) {
                if (fread(session->mtp_pending_h, 1, hdr.mtp_h_bytes, fp) != hdr.mtp_h_bytes) {
                    fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
                }
                if (hdr.mtp_kv_bytes > 0 && xellm_mtp_is_nextn(session->engine->model)) {
                    const xellm_mtp *mtp = &session->engine->model->mtp;
                    int meb = hdr.mtp_kv_eb == 4 ? 4 : 2;
                    size_t m_kvd = (size_t)mtp->kv_head[0] * (size_t)mtp->head_dim[0];
                    size_t expect_kv = 2u * (size_t)hdr.mtp_pos * m_kvd * (size_t)meb;
                    if (hdr.mtp_pos > 0 && xellm_mtp_reserve_kv(session, hdr.mtp_pos) == 0 &&
                        session->mtp_kc && session->mtp_vc && session->mtp_kv_eb == meb &&
                        hdr.mtp_kv_bytes == expect_kv) {
                        size_t half_kv = expect_kv / 2u;
                        if (fread(session->mtp_kc, 1, half_kv, fp) != half_kv ||
                            fread(session->mtp_vc, 1, half_kv, fp) != half_kv) {
                            fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
                        }
                        if (hdr.mtp_qsa_bytes > 0 && session->mtp_idx_k_raw && session->mtp_idx_k_pool && c->indexer_kpool > 0) {
                            size_t ihd = (size_t)c->indexer_head_dim * sizeof(float);
                            size_t r_b = (size_t)hdr.mtp_pos * ihd;
                            size_t p_b = (size_t)((uint32_t)hdr.mtp_pos / (uint32_t)c->indexer_kpool + 1u) * ihd;
                            if (hdr.mtp_qsa_bytes == r_b + p_b) {
                                if (fread(session->mtp_idx_k_raw, 1, r_b, fp) != r_b ||
                                    fread(session->mtp_idx_k_pool, 1, p_b, fp) != p_b) {
                                    fclose(fp); manifest_free(&manifest); release_lock(lock_fd); xellm_session_reset(session); return -1;
                                }
                            }
                        }
                        session->mtp_has_pending = hdr.mtp_has_pending;
                        session->mtp_pos = hdr.mtp_pos;
                    } else {
                        session->mtp_has_pending = 0;
                        session->mtp_pos = 0;
                    }
                } else if (!xellm_mtp_is_nextn(session->engine->model)) {
                    session->mtp_has_pending = hdr.mtp_has_pending;
                    session->mtp_pos = hdr.mtp_pos;
                } else {
                    session->mtp_has_pending = 0;
                    session->mtp_pos = 0;
                }
            } else {
                session->mtp_has_pending = 0;
                session->mtp_pos = 0;
            }
            session->mtp_pend_n = 0;
            session->mtp_draft0_tok = -1;
            session->mtp_draft0_pos = -1;
            session->image_start  = hdr.image_start;
            session->image_width  = hdr.image_width;
            session->image_height = hdr.image_height;
        }
        drop_file_page_cache(fp);
        fclose(fp);
    }

    session->pos = (int)matched_pos;
    uint64_t ts = now_monotonic_ns();
    for (int ci = 0; ci < depth; ci++) {
        manifest.entries[chain[ci]].last_used_ns = ts;
    }
    manifest_save_atomic(cache, &manifest);
    manifest_free(&manifest);
    release_lock(lock_fd);
    return (int)matched_pos;
}

static int has_nonfinite_f32(const float *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(p[i])) return 1;
    }
    return 0;
}

static int has_nonfinite_f16(const uint16_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if ((p[i] & 0x7C00u) == 0x7C00u) return 1;
    }
    return 0;
}

static int kv_slice_has_nonfinite(const void *data, size_t n_bytes, xellm_kv_fmt fmt) {
    if (!data || n_bytes == 0) return 0;
    if (fmt == XELLM_KV_FMT_F32) return has_nonfinite_f32((const float *)data, n_bytes / sizeof(float));
    if (fmt == XELLM_KV_FMT_F16) return has_nonfinite_f16((const uint16_t *)data, n_bytes / sizeof(uint16_t));
    return 0;
}

static int session_state_has_nonfinite(const xellm_session *session, uint32_t pos_start, uint32_t pos_end,
                                       size_t conv_bytes, size_t gc_bytes, size_t gm_bytes, size_t pc_bytes,
                                       size_t qsa_bytes, size_t mtp_h_bytes, size_t mtp_kv_bytes,
                                       size_t mtp_qsa_bytes, int mtp_kv_eb) {
    const xellm_config *c = &session->engine->model->cfg;
    uint32_t seg_len = pos_end - pos_start;
    xellm_kv_fmt fmt = session->kv_fmt;

    for (int a = 0; a < session->n_attn; a++) {
        size_t row_b = session->kv_row_bytes_a[a];
        if (session->win_a[a] == 0) {
            size_t slice_b = (size_t)seg_len * row_b;
            const uint8_t *ks = (const uint8_t *)session->k_cache[a] + (size_t)pos_start * row_b;
            const uint8_t *vs = (const uint8_t *)session->v_cache[a] + (size_t)pos_start * row_b;
            if (kv_slice_has_nonfinite(ks, slice_b, fmt) || kv_slice_has_nonfinite(vs, slice_b, fmt))
                return 1;
        } else {
            uint32_t cnt = pos_end < (uint32_t)session->win_a[a] ? pos_end : (uint32_t)session->win_a[a];
            uint32_t q0 = pos_end - cnt;
            int cap_a = session->cap_a[a];
            const uint8_t *kc = (const uint8_t *)session->k_cache[a];
            const uint8_t *vc = (const uint8_t *)session->v_cache[a];
            for (uint32_t q = q0; q < pos_end; q++) {
                size_t off = (size_t)(q % (uint32_t)cap_a) * row_b;
                if (kv_slice_has_nonfinite(kc + off, row_b, fmt) || kv_slice_has_nonfinite(vc + off, row_b, fmt))
                    return 1;
            }
        }
    }

    if (qsa_bytes > 0) {
        size_t hd = (size_t)c->indexer_head_dim * sizeof(float);
        uint32_t p0 = pos_start / (uint32_t)c->indexer_kpool;
        uint32_t p1 = pos_end / (uint32_t)c->indexer_kpool;
        size_t raw_b = (size_t)seg_len * hd;
        size_t pool_b = (size_t)(p1 - p0 + 1u) * hd;
        for (int a = 0; a < session->n_attn; a++) {
            const float *kr = (const float *)((const uint8_t *)session->idx_k_raw[a] + (size_t)pos_start * hd);
            const float *kp = (const float *)((const uint8_t *)session->idx_k_pool[a] + (size_t)p0 * hd);
            if (has_nonfinite_f32(kr, raw_b / sizeof(float)) || has_nonfinite_f32(kp, pool_b / sizeof(float)))
                return 1;
        }
    }

    if (conv_bytes > 0 && session->conv && has_nonfinite_f32(session->conv, conv_bytes / sizeof(float)))
        return 1;
    if (gc_bytes > 0 && session->gdn_conv && has_nonfinite_f32(session->gdn_conv, gc_bytes / sizeof(float)))
        return 1;
    const float *gdn_src = (session->gdn_verify_pending && session->engine && session->engine->gdn_verify)
                               ? session->engine->gdn_verify : session->gdn;
    if (gm_bytes > 0 && gdn_src && has_nonfinite_f32(gdn_src, gm_bytes / sizeof(float)))
        return 1;
    if (pc_bytes > 0 && session->ple_conv && has_nonfinite_f32(session->ple_conv, pc_bytes / sizeof(float)))
        return 1;
    if (mtp_h_bytes > 0 && session->mtp_pending_h && has_nonfinite_f32(session->mtp_pending_h, mtp_h_bytes / sizeof(float)))
        return 1;
    if (mtp_kv_bytes > 0) {
        size_t half_kv = mtp_kv_bytes / 2u;
        xellm_kv_fmt mfmt = (mtp_kv_eb == 4) ? XELLM_KV_FMT_F32 : XELLM_KV_FMT_F16;
        if (kv_slice_has_nonfinite(session->mtp_kc, half_kv, mfmt) ||
            kv_slice_has_nonfinite(session->mtp_vc, half_kv, mfmt))
            return 1;
        if (mtp_qsa_bytes > 0) {
            size_t ihd = (size_t)c->indexer_head_dim * sizeof(float);
            size_t r_b = (size_t)session->mtp_pos * ihd;
            size_t p_b = (size_t)((uint32_t)session->mtp_pos / (uint32_t)c->indexer_kpool + 1u) * ihd;
            if (has_nonfinite_f32(session->mtp_idx_k_raw, r_b / sizeof(float)) ||
                has_nonfinite_f32(session->mtp_idx_k_pool, p_b / sizeof(float)))
                return 1;
        }
    }
    return 0;
}

int xellm_kv_cache_save_tok(xellm_kv_cache *cache, const xellm_session *session, const xellm_tok *tok,
                          const int32_t *tokens, int n_tokens) {
    if (!cache || !session || !tokens || n_tokens <= 0) return -1;
    if (n_tokens != session->pos || session->kv_fmt != cache->kv_format) return -1;

    if (session->engine && session->engine->gpu) xellm_gpu_sync(session->engine->gpu);

    int lock_fd = acquire_lock(cache);
    if (lock_fd < 0) return -1;

    xellm_kv_manifest manifest;
    if (manifest_load(cache, &manifest) != 0) {
        release_lock(lock_fd);
        return -1;
    }

    int chain[256];
    int depth = 0;
    find_deepest_chain(cache, &manifest, tokens, n_tokens, chain, 256, &depth);
    uint32_t pos_start = depth > 0 ? manifest.entries[chain[depth - 1]].pos_end : 0;
    uint64_t parent_hash = depth > 0 ? manifest.entries[chain[depth - 1]].node_hash : 0;
    uint64_t ts = now_monotonic_ns();
    for (int ci = 0; ci < depth; ci++) {
        manifest.entries[chain[ci]].last_used_ns = ts;
    }

    if (pos_start == (uint32_t)n_tokens) {
        manifest_save_atomic(cache, &manifest);
        manifest_free(&manifest);
        release_lock(lock_fd);
        return 0;
    }

    uint32_t pos_end = (uint32_t)n_tokens;
    uint64_t node_hash = compute_node_hash(cache->model_fingerprint, cache->kv_format,
                                           pos_end, tokens);

    const xellm_config *c = &session->engine->model->cfg;
    const size_t conv_bytes = xellm_conv_state_bytes(session);
    const size_t gc_bytes = xellm_gdn_conv_bytes(session);
    const size_t gm_bytes = xellm_gdn_mat_bytes(session);
    const size_t pc_bytes = xellm_ple_conv_bytes(session);
    const size_t swa_bytes = compute_swa_snap_bytes(session, pos_end);
    const size_t global_kv_bytes = compute_global_kv_slice_bytes(session, pos_start, pos_end);
    const size_t qsa_bytes = compute_qsa_slice_bytes(session, pos_start, pos_end);
    const size_t mtp_h_bytes = (session->mtp_on && session->mtp_has_pending && session->mtp_pending_h)
                                   ? (size_t)xellm_mtp_h_dim(session->engine->model) * sizeof(float) : 0;
    size_t mtp_kv_bytes = 0, mtp_qsa_bytes = 0;
    int mtp_kv_eb = session->mtp_kv_eb == 4 ? 4 : 2;
    if (mtp_h_bytes > 0 && xellm_mtp_is_nextn(session->engine->model) &&
        session->mtp_pos > 0 && session->mtp_kc && session->mtp_vc && session->mtp_pend_n == 0) {
        const xellm_mtp *mtp = &session->engine->model->mtp;
        size_t m_kvd = (size_t)mtp->kv_head[0] * (size_t)mtp->head_dim[0];
        mtp_kv_bytes = 2u * (size_t)session->mtp_pos * m_kvd * (size_t)mtp_kv_eb;
        if (session->mtp_idx_k_raw && session->mtp_idx_k_pool && c->indexer_kpool > 0) {
            size_t ihd = (size_t)c->indexer_head_dim * sizeof(float);
            size_t r_b = (size_t)session->mtp_pos * ihd;
            size_t p_b = (size_t)((uint32_t)session->mtp_pos / (uint32_t)c->indexer_kpool + 1u) * ihd;
            mtp_qsa_bytes = r_b + p_b;
        }
    }

    if (session_state_has_nonfinite(session, pos_start, pos_end, conv_bytes, gc_bytes, gm_bytes,
                                    pc_bytes, qsa_bytes, mtp_h_bytes, mtp_kv_bytes, mtp_qsa_bytes, mtp_kv_eb)) {
        manifest_free(&manifest);
        release_lock(lock_fd);
        return -1;
    }

    xellm_kv_node_header hdr = {
        .magic = XELLM_KV_NODE_MAGIC,
        .version = XELLM_KV_CACHE_VERSION,
        .kv_format = (uint32_t)cache->kv_format,
        .kv_code_hash = (uint64_t)XELLM_KV_CODE_HASH,
        .model_fingerprint = cache->model_fingerprint,
        .parent_hash = parent_hash,
        .node_hash = node_hash,
        .pos_start = pos_start,
        .pos_end = pos_end,
        .n_attn = (uint32_t)session->n_attn,
        .has_qsa = qsa_bytes > 0 ? 1u : 0u,
        .conv_bytes = conv_bytes,
        .gdn_conv_bytes = gc_bytes,
        .gdn_mat_bytes = gm_bytes,
        .ple_conv_bytes = pc_bytes,
        .swa_bytes = swa_bytes,
        .global_kv_bytes = global_kv_bytes,
        .qsa_bytes = qsa_bytes,
        .mtp_h_bytes = mtp_h_bytes,
        .mtp_kv_bytes = mtp_kv_bytes,
        .mtp_qsa_bytes = mtp_qsa_bytes,
        .mtp_pos = session->mtp_pos,
        .mtp_has_pending = session->mtp_has_pending,
        .mtp_kv_eb = mtp_kv_eb,
        .image_start = session->image_start,
        .image_width = session->image_width,
        .image_height = session->image_height
    };

    char node_path[4096], tmp_path[4128];
    node_file_path(cache, node_hash, node_path, sizeof(node_path));
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", node_path, (long)getpid());
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        manifest_free(&manifest);
        release_lock(lock_fd);
        return -1;
    }

    int ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    uint32_t seg_len = pos_end - pos_start;
    if (ok) ok = (fwrite(tokens + pos_start, sizeof(int32_t), seg_len, fp) == seg_len);

    /* 1. Global KV slice */
    for (int a = 0; ok && a < session->n_attn; a++) {
        if (session->win_a[a] == 0) {
            size_t row_b = session->kv_row_bytes_a[a];
            size_t slice_b = (size_t)seg_len * row_b;
            const uint8_t *ks = (const uint8_t *)session->k_cache[a] + (size_t)pos_start * row_b;
            const uint8_t *vs = (const uint8_t *)session->v_cache[a] + (size_t)pos_start * row_b;
            ok = (fwrite(ks, 1, slice_b, fp) == slice_b) && (fwrite(vs, 1, slice_b, fp) == slice_b);
        }
    }

    /* 2. SWA ring window snapshot */
    for (int a = 0; ok && a < session->n_attn; a++) {
        if (session->win_a[a] > 0) {
            size_t row_b = session->kv_row_bytes_a[a];
            uint32_t cnt = pos_end < (uint32_t)session->win_a[a] ? pos_end : (uint32_t)session->win_a[a];
            uint32_t q0 = pos_end - cnt;
            int cap_a = session->cap_a[a];
            const uint8_t *kc = (const uint8_t *)session->k_cache[a];
            const uint8_t *vc = (const uint8_t *)session->v_cache[a];
            for (uint32_t q = q0; ok && q < pos_end; q++) {
                size_t off = (size_t)(q % (uint32_t)cap_a) * row_b;
                ok = (fwrite(kc + off, 1, row_b, fp) == row_b) && (fwrite(vc + off, 1, row_b, fp) == row_b);
            }
        }
    }

    /* 3. QSA indexer delta */
    if (ok && qsa_bytes > 0) {
        size_t hd = (size_t)c->indexer_head_dim * sizeof(float);
        uint32_t p0 = pos_start / (uint32_t)c->indexer_kpool;
        uint32_t p1 = pos_end / (uint32_t)c->indexer_kpool;
        size_t raw_b = (size_t)seg_len * hd;
        size_t pool_b = (size_t)(p1 - p0 + 1u) * hd;
        for (int a = 0; ok && a < session->n_attn; a++) {
            const uint8_t *kr = (const uint8_t *)session->idx_k_raw[a] + (size_t)pos_start * hd;
            const uint8_t *kp = (const uint8_t *)session->idx_k_pool[a] + (size_t)p0 * hd;
            ok = (fwrite(kr, 1, raw_b, fp) == raw_b) && (fwrite(kp, 1, pool_b, fp) == pool_b);
        }
    }

    /* 4. Recurrent states + MTP */
    if (ok && conv_bytes > 0 && session->conv) ok = (fwrite(session->conv, 1, conv_bytes, fp) == conv_bytes);
    if (ok && gc_bytes > 0 && session->gdn_conv) ok = (fwrite(session->gdn_conv, 1, gc_bytes, fp) == gc_bytes);
    const float *gdn_src = (session->gdn_verify_pending && session->engine && session->engine->gdn_verify)
                               ? session->engine->gdn_verify : session->gdn;
    if (ok && gm_bytes > 0 && gdn_src) ok = (fwrite(gdn_src, 1, gm_bytes, fp) == gm_bytes);
    if (ok && pc_bytes > 0 && session->ple_conv) ok = (fwrite(session->ple_conv, 1, pc_bytes, fp) == pc_bytes);
    if (ok && mtp_h_bytes > 0) ok = (fwrite(session->mtp_pending_h, 1, mtp_h_bytes, fp) == mtp_h_bytes);
    if (ok && mtp_kv_bytes > 0) {
        size_t half_kv = mtp_kv_bytes / 2u;
        ok = (fwrite(session->mtp_kc, 1, half_kv, fp) == half_kv) &&
             (fwrite(session->mtp_vc, 1, half_kv, fp) == half_kv);
        if (ok && mtp_qsa_bytes > 0) {
            size_t ihd = (size_t)c->indexer_head_dim * sizeof(float);
            size_t r_b = (size_t)session->mtp_pos * ihd;
            size_t p_b = (size_t)((uint32_t)session->mtp_pos / (uint32_t)c->indexer_kpool + 1u) * ihd;
            ok = (fwrite(session->mtp_idx_k_raw, 1, r_b, fp) == r_b) &&
                 (fwrite(session->mtp_idx_k_pool, 1, p_b, fp) == p_b);
        }
    }

    long file_sz = ok ? ftell(fp) : -1;
    if (ok) ok = (fflush(fp) == 0);
    drop_file_page_cache(fp);
    fclose(fp);
    if (!ok || file_sz <= 0 || rename(tmp_path, node_path) != 0) {
        unlink(tmp_path);
        manifest_free(&manifest);
        release_lock(lock_fd);
        return -1;
    }

    char preview[96];
    make_segment_preview(tok, tokens + pos_start, seg_len, preview, sizeof(preview));

    uint64_t fbytes = (uint64_t)file_sz;
    int existing = manifest_find_entry(&manifest, node_hash);
    if (existing >= 0) {
        manifest.total_bytes -= manifest.entries[existing].file_bytes;
        manifest.entries[existing].file_bytes = fbytes;
        manifest.entries[existing].last_used_ns = ts;
        if (preview[0]) snprintf(manifest.entries[existing].preview, sizeof(manifest.entries[existing].preview), "%s", preview);
        manifest.total_bytes += fbytes;
    } else {
        if (manifest.count == manifest.capacity) {
            uint32_t ncap = manifest.capacity ? manifest.capacity * 2u : 64u;
            xellm_kv_index_entry *ne = realloc(manifest.entries, (size_t)ncap * sizeof(xellm_kv_index_entry));
            if (!ne) { manifest_free(&manifest); release_lock(lock_fd); return -1; }
            manifest.entries = ne;
            manifest.capacity = ncap;
        }
        xellm_kv_index_entry ent;
        memset(&ent, 0, sizeof(ent));
        ent.node_hash = node_hash;
        ent.parent_hash = parent_hash;
        ent.model_fingerprint = cache->model_fingerprint;
        ent.kv_format = (uint32_t)cache->kv_format;
        ent.pos_start = pos_start;
        ent.pos_end = pos_end;
        ent.flags = mtp_kv_bytes > 0 ? 1u : 0u;
        ent.file_bytes = fbytes;
        ent.last_used_ns = ts;
        snprintf(ent.model_name, sizeof(ent.model_name), "%s", cache->model_name);
        snprintf(ent.preview, sizeof(ent.preview), "%s", preview);
        manifest.entries[manifest.count++] = ent;
        manifest.total_bytes += fbytes;
    }

    /* Radix-trim any longer sibling under parent_hash that starts with tokens[pos_start..pos_end) */
    for (uint32_t i = 0; i < manifest.count; i++) {
        const xellm_kv_index_entry *sib = &manifest.entries[i];
        if (sib->node_hash == node_hash ||
            sib->model_fingerprint != cache->model_fingerprint ||
            sib->kv_format != (uint32_t)cache->kv_format ||
            sib->parent_hash != parent_hash ||
            sib->pos_start != pos_start ||
            sib->pos_end <= pos_end)
            continue;
        if (node_common_prefix_len(cache, sib, tokens, pos_end, NULL) == (pos_end - pos_start)) {
            trim_existing_node_in_place(cache, session, &manifest, (int)i, node_hash, pos_end, tok);
        }
    }

    manifest_evict_lru_leaves(cache, &manifest, cache->max_bytes);
    int rc = manifest_save_atomic(cache, &manifest);
    manifest_free(&manifest);
    release_lock(lock_fd);
    return rc;
}

int xellm_kv_cache_save(xellm_kv_cache *cache, const xellm_session *session,
                      const int32_t *tokens, int n_tokens) {
    return xellm_kv_cache_save_tok(cache, session, NULL, tokens, n_tokens);
}

static xellm_kv_cache *kv_cache_open_dir_only(const char *dir_override) {
    char dir_buf[4096];
    const char *dir = dir_override;
    if (!dir || !*dir) {
        if (xellm_kv_cache_default_dir(dir_buf, sizeof(dir_buf)) != 0) return NULL;
        dir = dir_buf;
    }
    xellm_kv_cache *cache = calloc(1, sizeof(*cache));
    if (!cache) return NULL;
    size_t dlen = strlen(dir);
    cache->root_dir   = malloc(dlen + 1);
    cache->nodes_dir  = malloc(dlen + 32);
    cache->index_path = malloc(dlen + 32);
    cache->lock_path  = malloc(dlen + 32);
    if (!cache->root_dir || !cache->nodes_dir || !cache->index_path || !cache->lock_path) {
        xellm_kv_cache_close(cache);
        return NULL;
    }
    memcpy(cache->root_dir, dir, dlen + 1);
    snprintf(cache->nodes_dir, dlen + 32, "%s/nodes", dir);
    snprintf(cache->index_path, dlen + 32, "%s/index.bin", dir);
    snprintf(cache->lock_path, dlen + 32, "%s/index.lock", dir);
    return cache;
}

int xellm_kv_cache_list(const char *dir_override, xellm_kv_cache_entry_info **entries_out,
                      uint32_t *count_out, uint64_t *total_bytes_out) {
    if (entries_out) *entries_out = NULL;
    if (count_out) *count_out = 0;
    if (total_bytes_out) *total_bytes_out = 0;
    xellm_kv_cache *cache = kv_cache_open_dir_only(dir_override);
    if (!cache) return -1;
    struct stat st;
    if (stat(cache->root_dir, &st) != 0) {
        xellm_kv_cache_close(cache);
        return 0; /* non-existent dir simply means empty cache */
    }
    int lock_fd = acquire_lock(cache);
    if (lock_fd < 0) { xellm_kv_cache_close(cache); return 0; }
    xellm_kv_manifest manifest;
    int rc = manifest_load(cache, &manifest);
    release_lock(lock_fd);
    xellm_kv_cache_close(cache);
    if (rc != 0) return -1;
    if (entries_out) {
        *entries_out = manifest.entries;
        manifest.entries = NULL;
    }
    if (count_out) *count_out = manifest.count;
    if (total_bytes_out) *total_bytes_out = manifest.total_bytes;
    manifest_free(&manifest);
    return 0;
}

int xellm_kv_cache_clear(const char *dir_override, uint32_t *removed_nodes_out,
                       uint64_t *freed_bytes_out) {
    if (removed_nodes_out) *removed_nodes_out = 0;
    if (freed_bytes_out) *freed_bytes_out = 0;
    xellm_kv_cache *cache = kv_cache_open_dir_only(dir_override);
    if (!cache) return -1;
    struct stat st;
    if (stat(cache->root_dir, &st) != 0) {
        xellm_kv_cache_close(cache);
        return 0;
    }
    int lock_fd = acquire_lock(cache);
    if (lock_fd < 0) { xellm_kv_cache_close(cache); return -1; }
    uint32_t removed = 0;
    uint64_t freed = 0;
    DIR *dp = opendir(cache->nodes_dir);
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (de->d_name[0] == '.') continue;
            char p[4200];
            snprintf(p, sizeof(p), "%s/%s", cache->nodes_dir, de->d_name);
            struct stat fst;
            if (stat(p, &fst) == 0 && S_ISREG(fst.st_mode)) {
                if (unlink(p) == 0) { removed++; freed += (uint64_t)fst.st_size; }
            }
        }
        closedir(dp);
    }
    xellm_kv_manifest empty;
    memset(&empty, 0, sizeof(empty));
    int rc = manifest_save_atomic(cache, &empty);
    release_lock(lock_fd);
    xellm_kv_cache_close(cache);
    if (removed_nodes_out) *removed_nodes_out = removed;
    if (freed_bytes_out) *freed_bytes_out = freed;
    return rc;
}

int xellm_kv_cache_stats(xellm_kv_cache *cache, uint32_t *n_nodes_out, uint64_t *total_bytes_out) {
    if (!cache) return -1;
    int lock_fd = acquire_lock(cache);
    if (lock_fd < 0) return -1;
    xellm_kv_manifest manifest;
    if (manifest_load(cache, &manifest) != 0) {
        release_lock(lock_fd);
        return -1;
    }
    if (n_nodes_out) *n_nodes_out = manifest.count;
    if (total_bytes_out) *total_bytes_out = manifest.total_bytes;
    manifest_free(&manifest);
    release_lock(lock_fd);
    return 0;
}
