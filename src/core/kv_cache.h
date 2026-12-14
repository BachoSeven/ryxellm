/* Global On-Disk Prefix-Trie LRU KV Cache.
 * Stores exact-prefix trie nodes across all models and KV formats under a single
 * global byte budget (default 1 GiB) with flock + atomic rename concurrency safety.
 */
#ifndef LFMX_KV_CACHE_H
#define LFMX_KV_CACHE_H

#include "engine.h"
#include "tok.h"
#include <stdint.h>
#include <stddef.h>

#define LFM_KV_CACHE_CHUNK 256
#define LFM_KV_CACHE_DEFAULT_MAX_BYTES (1024ULL * 1024ULL * 1024ULL)

typedef struct lfm_kv_cache lfm_kv_cache;

typedef struct {
    uint64_t node_hash;
    uint64_t parent_hash;
    uint64_t model_fingerprint;
    uint32_t kv_format;
    uint32_t pos_start;
    uint32_t pos_end;
    uint32_t flags;
    uint64_t file_bytes;
    uint64_t last_used_ns;
    char     model_name[64];
    char     preview[96];
} lfm_kv_cache_entry_info;

/* Parse human-readable byte sizes ("512M", "1G", "2.5G", "0", raw bytes). Returns 0 or -1. */
int lfm_kv_cache_parse_size(const char *str, uint64_t *bytes_out);

/* Resolve default cache directory ($XDG_CACHE_HOME/lfmolith/kv or $HOME/.cache/lfmolith/kv). */
int lfm_kv_cache_default_dir(char *out, size_t cap);

/* Compute collision-resistant 64-bit model fingerprint from GGUF + architectural config. */
uint64_t lfm_kv_cache_model_fingerprint(const lfm_model *model);

/* Compile-time 64-bit fingerprint of KV/attention/TQ4 code; mismatches auto-purge stale cache. */
uint64_t lfm_kv_cache_code_hash(void);

/* Open/attach to a global KV cache directory. Returns NULL if max_bytes == 0 or on error.
 * precision_flags (from lfm_engine_kv_cache_flags) isolates buckets across numerical precision modes. */
lfm_kv_cache *lfm_kv_cache_open(const lfm_model *model, lfm_kv_fmt kv_format,
                                uint32_t precision_flags,
                                const char *dir_override, uint64_t max_bytes);

void lfm_kv_cache_close(lfm_kv_cache *cache);

/* Walk the prefix trie from token 0 and restore the deepest exact-matching prefix into session.
 * For attention-only models, may also radix-split a partially matching node with zero recompute.
 * Returns matched_pos (0 if no prefix hit, < 0 on error). */
int lfm_kv_cache_restore(lfm_kv_cache *cache, lfm_session *session,
                         const int32_t *tokens, int n_tokens);

/* After restore returned matched_pos < n_tokens, inspect sibling child nodes under matched_pos
 * for a shared prefix worth radix-splitting during prefill. Returns split_pos (matched_pos < split_pos < n_tokens)
 * if the caller should prefill up to split_pos and save first, or 0 if no split is worthwhile. */
int lfm_kv_cache_split_hint(lfm_kv_cache *cache, const lfm_session *session,
                            const int32_t *tokens, int n_tokens, int matched_pos);

/* Save the current session prefix tokens[0..n_tokens) (must equal lfm_session_pos(session)),
 * creating a child node from the deepest already-cached prefix and enforcing global LRU cap.
 * If tok != NULL, records a short sanitized UTF-8 starting preview of the new segment. */
int lfm_kv_cache_save_tok(lfm_kv_cache *cache, const lfm_session *session, const lfm_tok *tok,
                          const int32_t *tokens, int n_tokens);

int lfm_kv_cache_save(lfm_kv_cache *cache, const lfm_session *session,
                      const int32_t *tokens, int n_tokens);

/* Query current global manifest node count and total bytes on disk. */
int lfm_kv_cache_stats(lfm_kv_cache *cache, uint32_t *n_nodes_out, uint64_t *total_bytes_out);

/* Inspect global manifest without loading any GGUF. Caller frees *entries_out. */
int lfm_kv_cache_list(const char *dir_override, lfm_kv_cache_entry_info **entries_out,
                      uint32_t *count_out, uint64_t *total_bytes_out);

/* Remove all cached node files and reset the global manifest. */
int lfm_kv_cache_clear(const char *dir_override, uint32_t *removed_nodes_out,
                       uint64_t *freed_bytes_out);

#endif
