/* Global On-Disk Prefix-Trie LRU KV Cache.
 * Stores exact-prefix trie nodes across all models and KV formats under a single
 * global byte budget (default 1 GiB) with flock + atomic rename concurrency safety.
 */
#ifndef LFMX_KV_CACHE_H
#define LFMX_KV_CACHE_H

#include "engine.h"
#include <stdint.h>
#include <stddef.h>

#define LFM_KV_CACHE_CHUNK 256
#define LFM_KV_CACHE_DEFAULT_MAX_BYTES (1024ULL * 1024ULL * 1024ULL)

typedef struct lfm_kv_cache lfm_kv_cache;

/* Parse human-readable byte sizes ("512M", "1G", "2.5G", "0", raw bytes). Returns 0 or -1. */
int lfm_kv_cache_parse_size(const char *str, uint64_t *bytes_out);

/* Resolve default cache directory ($XDG_CACHE_HOME/lfmolith/kv or $HOME/.cache/lfmolith/kv). */
int lfm_kv_cache_default_dir(char *out, size_t cap);

/* Compute collision-resistant 64-bit model fingerprint from GGUF + architectural config. */
uint64_t lfm_kv_cache_model_fingerprint(const lfm_model *model);

/* Open/attach to a global KV cache directory. Returns NULL if max_bytes == 0 or on error. */
lfm_kv_cache *lfm_kv_cache_open(const lfm_model *model, lfm_kv_fmt kv_format,
                                const char *dir_override, uint64_t max_bytes);

void lfm_kv_cache_close(lfm_kv_cache *cache);

/* Walk the prefix trie from token 0 and restore the deepest exact-matching prefix into session.
 * Returns matched_pos (0 if no prefix hit, < 0 on error). */
int lfm_kv_cache_restore(lfm_kv_cache *cache, lfm_session *session,
                         const int32_t *tokens, int n_tokens);

/* Save the current session prefix tokens[0..n_tokens) (must equal lfm_session_pos(session)),
 * creating a child node from the deepest already-cached prefix and enforcing global LRU cap. */
int lfm_kv_cache_save(lfm_kv_cache *cache, const lfm_session *session,
                      const int32_t *tokens, int n_tokens);

/* Query current global manifest node count and total bytes on disk. */
int lfm_kv_cache_stats(lfm_kv_cache *cache, uint32_t *n_nodes_out, uint64_t *total_bytes_out);

#endif
