#ifndef XELLM_KV_CACHE_INT_H
#define XELLM_KV_CACHE_INT_H

#include "kv_cache.h"

#define XELLM_KV_CACHE_VERSION 3u

struct xellm_kv_cache {
    char *root_dir;
    char *nodes_dir;
    char *index_path;
    char *lock_path;
    uint64_t model_fingerprint;
    xellm_kv_fmt kv_format;
    char model_name[64];
};

typedef xellm_kv_cache_entry_info xellm_kv_index_entry;

typedef struct {
    xellm_kv_index_entry *entries;
    uint32_t count;
    uint32_t capacity;
    uint64_t total_bytes;
    uint64_t max_bytes;
} xellm_kv_manifest;

static inline uint64_t xellm_kv_hash_mix(uint64_t hash, const void *data, size_t len) {
    const uint8_t *bytes = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)bytes[i];
        hash *= 0x100000001b3ull;
    }
    return hash;
}

/* The caller holds the store lock while loading or modifying files. */
int xellm_kv_store_lock(const xellm_kv_cache *cache);
void xellm_kv_store_unlock(int fd);
int xellm_kv_manifest_load(const xellm_kv_cache *cache, xellm_kv_manifest *manifest);
void xellm_kv_manifest_free(xellm_kv_manifest *manifest);
int xellm_kv_manifest_save(const xellm_kv_cache *cache, const xellm_kv_manifest *manifest);
void xellm_kv_node_path(const xellm_kv_cache *cache, uint64_t node_hash, char *out, size_t cap);
void xellm_kv_node_remove(const xellm_kv_cache *cache, uint64_t node_hash);

uint32_t xellm_kv_node_common_prefix(const xellm_kv_cache *cache, const xellm_kv_index_entry *entry,
                                     const int32_t *tokens, uint32_t n_tokens);
int xellm_kv_node_restore(const xellm_kv_cache *cache, xellm_session *session,
                          const xellm_kv_index_entry *entry, const int32_t *tokens, int leaf);
long xellm_kv_node_save(const xellm_kv_cache *cache, const xellm_session *session,
                       const xellm_kv_index_entry *entry, const int32_t *tokens, uint32_t *flags);
long xellm_kv_node_trim(const xellm_kv_cache *cache, const xellm_session *session,
                       const xellm_kv_index_entry *entry, uint64_t new_parent_hash,
                       uint32_t split_pos, const xellm_tok *tok, char *preview, size_t preview_cap);
long xellm_kv_node_save_prefix(const xellm_kv_cache *cache, const xellm_session *session,
                              const xellm_kv_index_entry *source, const xellm_kv_index_entry *prefix,
                              const int32_t *tokens);
void xellm_kv_segment_preview(const xellm_tok *tok, const int32_t *tokens, uint32_t seg_len,
                              char *out, size_t cap);

#endif
