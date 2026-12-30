#define _POSIX_C_SOURCE 200809L
#include "kv_cache_int.h"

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
#include <unistd.h>

#define XELLM_KV_INDEX_VERSION 4u
#define XELLM_KV_INDEX_MAGIC 0x31584449564B4558ull /* "XEKVIDX1" */

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t entry_count;
    uint64_t total_bytes;
    uint64_t kv_code_hash;
    uint64_t max_bytes;
} xellm_kv_index_header;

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
    errno = 0;
    double val = strtod(str, &end);
    if (end == str || errno == ERANGE || !isfinite(val) || val < 0.0) return -1;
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
    double bytes = val * (double)mult;
    if (bytes >= 0x1p64) return -1;
    *bytes_out = (uint64_t)bytes;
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
    hash = xellm_kv_hash_mix(hash, &cfg->arch, sizeof(cfg->arch));
    hash = xellm_kv_hash_mix(hash, &cfg->n_embd, sizeof(cfg->n_embd));
    hash = xellm_kv_hash_mix(hash, &cfg->n_vocab, sizeof(cfg->n_vocab));
    hash = xellm_kv_hash_mix(hash, &cfg->n_ff, sizeof(cfg->n_ff));
    hash = xellm_kv_hash_mix(hash, &cfg->n_layer, sizeof(cfg->n_layer));
    hash = xellm_kv_hash_mix(hash, &cfg->n_head, sizeof(cfg->n_head));
    hash = xellm_kv_hash_mix(hash, &cfg->n_kv_head, sizeof(cfg->n_kv_head));
    hash = xellm_kv_hash_mix(hash, &cfg->head_dim, sizeof(cfg->head_dim));
    hash = xellm_kv_hash_mix(hash, &cfg->head_dim_swa, sizeof(cfg->head_dim_swa));
    hash = xellm_kv_hash_mix(hash, &cfg->rope_dim, sizeof(cfg->rope_dim));
    hash = xellm_kv_hash_mix(hash, &cfg->rope_dim_swa, sizeof(cfg->rope_dim_swa));
    hash = xellm_kv_hash_mix(hash, &cfg->conv_k, sizeof(cfg->conv_k));
    hash = xellm_kv_hash_mix(hash, &cfg->eps, sizeof(cfg->eps));
    hash = xellm_kv_hash_mix(hash, &cfg->rope_base, sizeof(cfg->rope_base));
    hash = xellm_kv_hash_mix(hash, &cfg->rope_base_swa, sizeof(cfg->rope_base_swa));
    hash = xellm_kv_hash_mix(hash, cfg->kind, (size_t)cfg->n_layer * sizeof(cfg->kind[0]));
    hash = xellm_kv_hash_mix(hash, cfg->window, (size_t)cfg->n_layer * sizeof(cfg->window[0]));
    hash = xellm_kv_hash_mix(hash, cfg->kv_head, (size_t)cfg->n_layer * sizeof(cfg->kv_head[0]));
    hash = xellm_kv_hash_mix(hash, cfg->head_dim_l, (size_t)cfg->n_layer * sizeof(cfg->head_dim_l[0]));
    hash = xellm_kv_hash_mix(hash, &model->gguf.size, sizeof(model->gguf.size));
    hash = xellm_kv_hash_mix(hash, &model->gguf.n_tensors, sizeof(model->gguf.n_tensors));
    for (uint64_t i = 0; i < model->gguf.n_tensors; i++) {
        const gguf_tensor *t = &model->gguf.tensors[i];
        if (t->name[0]) hash = xellm_kv_hash_mix(hash, t->name, strlen(t->name));
        hash = xellm_kv_hash_mix(hash, &t->type, sizeof(t->type));
        hash = xellm_kv_hash_mix(hash, &t->n_dims, sizeof(t->n_dims));
        hash = xellm_kv_hash_mix(hash, t->ne, sizeof(t->ne));
        hash = xellm_kv_hash_mix(hash, &t->offset, sizeof(t->offset));
    }
    return hash;
}

void xellm_kv_node_path(const xellm_kv_cache *cache, uint64_t node_hash, char *out, size_t cap) {
    snprintf(out, cap, "%s/%016llx.kvnode", cache->nodes_dir, (unsigned long long)node_hash);
}

int xellm_kv_store_lock(const xellm_kv_cache *cache) {
    int fd = open(cache->lock_path, O_CREAT | O_RDWR, 0644);
    if (fd < 0) return -1;
    while (flock(fd, LOCK_EX) != 0) {
        if (errno != EINTR) { close(fd); return -1; }
    }
    return fd;
}

void xellm_kv_store_unlock(int fd) {
    if (fd >= 0) {
        flock(fd, LOCK_UN);
        close(fd);
    }
}

void xellm_kv_node_remove(const xellm_kv_cache *cache, uint64_t node_hash) {
    char path[4096];
    xellm_kv_node_path(cache, node_hash, path, sizeof(path));
    unlink(path);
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

int xellm_kv_manifest_load(const xellm_kv_cache *cache, xellm_kv_manifest *manifest) {
    memset(manifest, 0, sizeof(*manifest));
    manifest->max_bytes = XELLM_KV_CACHE_DEFAULT_MAX_BYTES;
    FILE *fp = fopen(cache->index_path, "rb");
    if (!fp) return errno == ENOENT ? 0 : -1;
    xellm_kv_index_header hdr;
    int valid = (fread(&hdr, sizeof(hdr), 1, fp) == 1 &&
                 hdr.magic == XELLM_KV_INDEX_MAGIC &&
                 hdr.version == XELLM_KV_INDEX_VERSION);
    /* A code change invalidates node data, but the directory budget is independent. */
    if (valid && hdr.max_bytes) manifest->max_bytes = hdr.max_bytes;
    if (!valid || hdr.kv_code_hash != xellm_kv_cache_code_hash()) {
        fclose(fp);
        /* Auto-invalidate stale cache from an older version or modified KV/TQ4 code. */
        purge_stale_nodes_unlocked(cache);
        return xellm_kv_manifest_save(cache, manifest);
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

void xellm_kv_manifest_free(xellm_kv_manifest *manifest) {
    free(manifest->entries);
    memset(manifest, 0, sizeof(*manifest));
}

int xellm_kv_manifest_save(const xellm_kv_cache *cache, const xellm_kv_manifest *manifest) {
    char tmp_path[4128];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", cache->index_path, (long)getpid());
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) return -1;
    xellm_kv_index_header hdr = {
        .magic = XELLM_KV_INDEX_MAGIC,
        .version = XELLM_KV_INDEX_VERSION,
        .entry_count = manifest->count,
        .total_bytes = manifest->total_bytes,
        .kv_code_hash = xellm_kv_cache_code_hash(),
        .max_bytes = manifest->max_bytes
    };
    int ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    if (ok && manifest->count > 0) {
        ok = (fwrite(manifest->entries, sizeof(xellm_kv_index_entry), manifest->count, fp) == manifest->count);
    }
    if (fclose(fp) != 0) ok = 0;
    if (!ok || rename(tmp_path, cache->index_path) != 0) {
        unlink(tmp_path);
        return -1;
    }
    return 0;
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

static int cache_budget(xellm_kv_cache *cache, uint64_t *bytes) {
    int fd = xellm_kv_store_lock(cache);
    if (fd < 0) return -1;
    xellm_kv_manifest manifest;
    int rc = xellm_kv_manifest_load(cache, &manifest);
    if (rc == 0) {
        if (*bytes && *bytes != manifest.max_bytes) {
            manifest.max_bytes = *bytes;
            rc = xellm_kv_manifest_save(cache, &manifest);
        }
        *bytes = manifest.max_bytes;
        xellm_kv_manifest_free(&manifest);
    }
    xellm_kv_store_unlock(fd);
    return rc;
}

int xellm_kv_cache_budget(const char *dir_override, uint64_t *bytes) {
    if (!bytes) return -1;
    xellm_kv_cache *cache = kv_cache_open_dir_only(dir_override);
    if (!cache) return -1;
    int rc;
    if (*bytes && mkdir_recursive(cache->root_dir) != 0) rc = -1;
    else if (!*bytes && access(cache->root_dir, F_OK) != 0 && errno == ENOENT) {
        *bytes = XELLM_KV_CACHE_DEFAULT_MAX_BYTES;
        rc = 0;
    } else rc = cache_budget(cache, bytes);
    xellm_kv_cache_close(cache);
    return rc;
}

static xellm_kv_cache *open_cache(const xellm_model *model, xellm_kv_fmt kv_format,
                                  uint32_t precision_flags, const char *dir_override, uint64_t max_bytes) {
    if (!model || model->amd_only) return NULL;      /* the AMD backend keeps its state on the GPU */
    xellm_kv_cache *cache = kv_cache_open_dir_only(dir_override);
    if (!cache) return NULL;
    if (mkdir_recursive(cache->nodes_dir) != 0 ||
        (max_bytes && cache_budget(cache, &max_bytes) != 0)) {
        xellm_kv_cache_close(cache);
        return NULL;
    }
    uint64_t fp = xellm_kv_cache_model_fingerprint(model);
    if (precision_flags != 0u) {
        fp = xellm_kv_hash_mix(fp, &precision_flags, sizeof(precision_flags));
    }
    cache->model_fingerprint = fp;
    cache->kv_format = kv_format;
    extract_model_name(model, cache->model_name, sizeof(cache->model_name));
    return cache;
}

xellm_kv_cache *xellm_kv_cache_open(const xellm_model *model, xellm_kv_fmt kv_format,
                                    uint32_t precision_flags, const char *dir_override, uint64_t max_bytes) {
    return max_bytes ? open_cache(model, kv_format, precision_flags, dir_override, max_bytes) : NULL;
}

xellm_kv_cache *xellm_kv_cache_open_configured(const xellm_model *model, xellm_kv_fmt kv_format,
                                              uint32_t precision_flags, const char *dir_override,
                                              const char *size) {
    uint64_t bytes = 0;
    if (size && (xellm_kv_cache_parse_size(size, &bytes) != 0 || !bytes)) return NULL;
    return open_cache(model, kv_format, precision_flags, dir_override, bytes);
}

void xellm_kv_cache_close(xellm_kv_cache *cache) {
    if (!cache) return;
    free(cache->root_dir);
    free(cache->nodes_dir);
    free(cache->index_path);
    free(cache->lock_path);
    free(cache);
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
    int lock_fd = xellm_kv_store_lock(cache);
    if (lock_fd < 0) { xellm_kv_cache_close(cache); return 0; }
    xellm_kv_manifest manifest;
    int rc = xellm_kv_manifest_load(cache, &manifest);
    xellm_kv_store_unlock(lock_fd);
    xellm_kv_cache_close(cache);
    if (rc != 0) return -1;
    if (entries_out) {
        *entries_out = manifest.entries;
        manifest.entries = NULL;
    }
    if (count_out) *count_out = manifest.count;
    if (total_bytes_out) *total_bytes_out = manifest.total_bytes;
    xellm_kv_manifest_free(&manifest);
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
    int lock_fd = xellm_kv_store_lock(cache);
    if (lock_fd < 0) { xellm_kv_cache_close(cache); return -1; }
    xellm_kv_manifest manifest;
    if (xellm_kv_manifest_load(cache, &manifest) != 0) {
        xellm_kv_store_unlock(lock_fd);
        xellm_kv_cache_close(cache);
        return -1;
    }
    xellm_kv_manifest empty = { .max_bytes = manifest.max_bytes };
    xellm_kv_manifest_free(&manifest);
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
    int rc = xellm_kv_manifest_save(cache, &empty);
    xellm_kv_store_unlock(lock_fd);
    xellm_kv_cache_close(cache);
    if (removed_nodes_out) *removed_nodes_out = removed;
    if (freed_bytes_out) *freed_bytes_out = freed;
    return rc;
}

int xellm_kv_cache_stats(xellm_kv_cache *cache, uint32_t *n_nodes_out, uint64_t *total_bytes_out) {
    if (!cache) return -1;
    int lock_fd = xellm_kv_store_lock(cache);
    if (lock_fd < 0) return -1;
    xellm_kv_manifest manifest;
    if (xellm_kv_manifest_load(cache, &manifest) != 0) {
        xellm_kv_store_unlock(lock_fd);
        return -1;
    }
    if (n_nodes_out) *n_nodes_out = manifest.count;
    if (total_bytes_out) *total_bytes_out = manifest.total_bytes;
    xellm_kv_manifest_free(&manifest);
    xellm_kv_store_unlock(lock_fd);
    return 0;
}
