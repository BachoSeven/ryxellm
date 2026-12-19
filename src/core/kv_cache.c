#define _POSIX_C_SOURCE 200809L
#include "kv_cache_int.h"
#include "engine_int.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef XELLM_KV_CODE_HASH
#define XELLM_KV_CODE_HASH 0ULL
#endif

uint64_t xellm_kv_cache_code_hash(void) {
    return (uint64_t)XELLM_KV_CODE_HASH;
}

static uint64_t now_realtime_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* Hash the full prefix so splitting a node leaves its descendants valid. */
static uint64_t compute_node_hash(uint64_t model_fp, xellm_kv_fmt fmt,
                                  uint32_t pos_end, const int32_t *all_tokens) {
    uint64_t hash = 0xcbf29ce484222325ull;
    uint32_t fmt_u32 = (uint32_t)fmt;
    hash = xellm_kv_hash_mix(hash, &model_fp, sizeof(model_fp));
    hash = xellm_kv_hash_mix(hash, &fmt_u32, sizeof(fmt_u32));
    hash = xellm_kv_hash_mix(hash, &pos_end, sizeof(pos_end));
    hash = xellm_kv_hash_mix(hash, all_tokens, (size_t)pos_end * sizeof(int32_t));
    if (hash == 0) hash = 1;
    return hash;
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
        xellm_kv_node_remove(cache, manifest->entries[victim_idx].node_hash);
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

static int manifest_reserve_entry(xellm_kv_manifest *manifest) {
    if (manifest->count < manifest->capacity) return 0;
    uint32_t capacity = manifest->capacity ? manifest->capacity * 2u : 64u;
    xellm_kv_index_entry *entries = realloc(manifest->entries, (size_t)capacity * sizeof(*entries));
    if (!entries) return -1;
    manifest->entries = entries;
    manifest->capacity = capacity;
    return 0;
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
                if (xellm_kv_node_common_prefix(cache, e, tokens, e->pos_end) == e->pos_end - e->pos_start) {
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

/* Rewrite an existing trie node E ([old_start..pos_end)) in-place into trimmed child [split_pos..pos_end)
 * under new_parent_hash, keeping E's canonical node_hash so all descendants remain valid untouched. */
static int trim_existing_node_in_place(const xellm_kv_cache *cache, const xellm_session *session,
                                       xellm_kv_manifest *manifest, int entry_idx,
                                       uint64_t new_parent_hash, uint32_t split_pos,
                                       const xellm_tok *tok) {
    xellm_kv_index_entry *entry = &manifest->entries[entry_idx];
    long file_size = xellm_kv_node_trim(cache, session, entry, new_parent_hash, split_pos,
                                        tok, entry->preview, sizeof(entry->preview));
    if (file_size < 0) return -1;
    manifest->total_bytes -= entry->file_bytes;
    entry->parent_hash = new_parent_hash;
    entry->pos_start = split_pos;
    entry->file_bytes = (uint64_t)file_size;
    manifest->total_bytes += (uint64_t)file_size;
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
        uint32_t lcp = xellm_kv_node_common_prefix(cache, e, tokens, (uint32_t)n_tokens);
        if (lcp > best_lcp && lcp < (e->pos_end - e->pos_start)) {
            best_lcp = lcp;
            best_idx = (int)i;
        }
    }
    if (best_idx < 0 || best_lcp == 0) return -1;

    uint32_t split_pos = cur_pos + best_lcp;
    uint64_t new_hash = compute_node_hash(cache->model_fingerprint, cache->kv_format, split_pos, tokens);
    if (manifest_find_entry(manifest, new_hash) >= 0) return -1;

    if (manifest_reserve_entry(manifest) != 0) return -1;
    const xellm_kv_index_entry *source = &manifest->entries[best_idx];
    xellm_kv_index_entry ent = {
        .node_hash = new_hash,
        .parent_hash = parent_hash,
        .model_fingerprint = cache->model_fingerprint,
        .kv_format = (uint32_t)cache->kv_format,
        .pos_start = cur_pos,
        .pos_end = split_pos,
        .last_used_ns = now_realtime_ns(),
    };
    snprintf(ent.model_name, sizeof(ent.model_name), "%s", cache->model_name);
    snprintf(ent.preview, sizeof(ent.preview), "%s", source->preview);
    long file_size = xellm_kv_node_save_prefix(cache, session, source, &ent, tokens);
    if (file_size < 0) return -1;

    if (trim_existing_node_in_place(cache, session, manifest, best_idx, new_hash, split_pos, NULL) != 0) {
        xellm_kv_node_remove(cache, new_hash);
        return -1;
    }
    ent.file_bytes = (uint64_t)file_size;
    int new_idx = (int)manifest->count++;
    manifest->entries[new_idx] = ent;
    manifest->total_bytes += ent.file_bytes;
    return new_idx;
}

int xellm_kv_cache_split_hint(xellm_kv_cache *cache, const xellm_session *session,
                            const int32_t *tokens, int n_tokens, int matched_pos) {
    if (!cache || !session || !tokens || n_tokens <= 0 || matched_pos < 0 || matched_pos >= n_tokens) return 0;
    if (session->kv_fmt != cache->kv_format) return 0;

    size_t rec_bytes = xellm_conv_state_bytes(session) + xellm_gdn_conv_bytes(session) +
                       xellm_gdn_mat_bytes(session) + xellm_ple_conv_bytes(session);
    uint32_t min_split = (rec_bytes == 0) ? 1u : (rec_bytes <= 4u * 1024u * 1024u ? 32u : 128u);

    int lock_fd = xellm_kv_store_lock(cache);
    if (lock_fd < 0) return 0;
    xellm_kv_manifest manifest;
    if (xellm_kv_manifest_load(cache, &manifest) != 0) { xellm_kv_store_unlock(lock_fd); return 0; }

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
            uint32_t lcp = xellm_kv_node_common_prefix(cache, e, tokens, (uint32_t)n_tokens);
            if (lcp >= min_split && lcp < (e->pos_end - e->pos_start) &&
                cur_pos + lcp < (uint32_t)n_tokens && cur_pos + lcp > best_split) {
                best_split = cur_pos + lcp;
            }
        }
    }
    xellm_kv_manifest_free(&manifest);
    xellm_kv_store_unlock(lock_fd);
    return (int)best_split;
}

int xellm_kv_cache_restore(xellm_kv_cache *cache, xellm_session *session,
                         const int32_t *tokens, int n_tokens) {
    if (!cache || !session || !tokens || n_tokens <= 0) return 0;
    if (session->kv_fmt != cache->kv_format) return 0;
    if (n_tokens > session->ctx) n_tokens = session->ctx;

    int lock_fd = xellm_kv_store_lock(cache);
    if (lock_fd < 0) return -1;

    xellm_kv_manifest manifest;
    if (xellm_kv_manifest_load(cache, &manifest) != 0) {
        xellm_kv_store_unlock(lock_fd);
        return -1;
    }

    int chain[256];
    int depth = 0;
    find_deepest_chain(cache, &manifest, tokens, n_tokens, chain, 256, &depth);

    /* For pure-attention models, attempt zero-recompute radix split on the deepest partial edge */
    uint32_t cur_pos = depth > 0 ? manifest.entries[chain[depth - 1]].pos_end : 0;
    uint64_t cur_parent = depth > 0 ? manifest.entries[chain[depth - 1]].node_hash : 0;
    int split_idx = -1;
    if (depth < 256 && cur_pos < (uint32_t)n_tokens) {
        split_idx = try_pure_attn_radix_split(cache, session, &manifest, cur_parent, cur_pos, tokens, n_tokens);
        if (split_idx >= 0) chain[depth++] = split_idx;
    }
    if (depth == 0) {
        xellm_kv_manifest_free(&manifest);
        xellm_kv_store_unlock(lock_fd);
        return 0;
    }

    uint32_t matched_pos = manifest.entries[chain[depth - 1]].pos_end;
    if (xellm_session_reserve(session, (int)matched_pos) != 0) {
        xellm_kv_manifest_free(&manifest);
        xellm_kv_store_unlock(lock_fd);
        return -1;
    }
    xellm_session_reset(session);
    if (session->engine && session->engine->gpu) xellm_gpu_sync(session->engine->gpu);

    for (int ci = 0; ci < depth; ci++) {
        const xellm_kv_index_entry *entry = &manifest.entries[chain[ci]];
        if (xellm_kv_node_restore(cache, session, entry, tokens, ci == depth - 1) != 0) {
            xellm_session_reset(session);
            xellm_kv_manifest_free(&manifest);
            xellm_kv_store_unlock(lock_fd);
            return -1;
        }
    }

    session->pos = (int)matched_pos;
    uint64_t ts = now_realtime_ns();
    for (int ci = 0; ci < depth; ci++) {
        manifest.entries[chain[ci]].last_used_ns = ts;
    }
    /* Eviction can move entries, so wait until the chain indices are no longer needed. */
    if (split_idx >= 0) manifest_evict_lru_leaves(cache, &manifest, cache->max_bytes);
    xellm_kv_manifest_save(cache, &manifest);
    xellm_kv_manifest_free(&manifest);
    xellm_kv_store_unlock(lock_fd);
    return (int)matched_pos;
}

int xellm_kv_cache_save_tok(xellm_kv_cache *cache, const xellm_session *session, const xellm_tok *tok,
                          const int32_t *tokens, int n_tokens) {
    if (!cache || !session || !tokens || n_tokens <= 0) return -1;
    if (n_tokens != session->pos || session->kv_fmt != cache->kv_format) return -1;

    if (session->engine && session->engine->gpu) xellm_gpu_sync(session->engine->gpu);

    int lock_fd = xellm_kv_store_lock(cache);
    if (lock_fd < 0) return -1;

    xellm_kv_manifest manifest;
    if (xellm_kv_manifest_load(cache, &manifest) != 0) {
        xellm_kv_store_unlock(lock_fd);
        return -1;
    }

    int chain[256];
    int depth = 0;
    find_deepest_chain(cache, &manifest, tokens, n_tokens, chain, 256, &depth);
    uint32_t pos_start = depth > 0 ? manifest.entries[chain[depth - 1]].pos_end : 0;
    uint64_t parent_hash = depth > 0 ? manifest.entries[chain[depth - 1]].node_hash : 0;
    uint64_t ts = now_realtime_ns();
    for (int ci = 0; ci < depth; ci++) {
        manifest.entries[chain[ci]].last_used_ns = ts;
    }

    if (pos_start == (uint32_t)n_tokens) {
        xellm_kv_manifest_save(cache, &manifest);
        xellm_kv_manifest_free(&manifest);
        xellm_kv_store_unlock(lock_fd);
        return 0;
    }

    uint32_t pos_end = (uint32_t)n_tokens;
    uint64_t node_hash = compute_node_hash(cache->model_fingerprint, cache->kv_format,
                                           pos_end, tokens);

    int existing = manifest_find_entry(&manifest, node_hash);
    xellm_kv_index_entry ent = {
        .node_hash = node_hash,
        .parent_hash = parent_hash,
        .model_fingerprint = cache->model_fingerprint,
        .kv_format = (uint32_t)cache->kv_format,
        .pos_start = pos_start,
        .pos_end = pos_end,
        .last_used_ns = ts,
    };
    if (existing < 0 && manifest_reserve_entry(&manifest) != 0) {
        xellm_kv_manifest_free(&manifest);
        xellm_kv_store_unlock(lock_fd);
        return -1;
    }
    long file_size = xellm_kv_node_save(cache, session, &ent, tokens, &ent.flags);
    if (file_size < 0) {
        xellm_kv_manifest_free(&manifest);
        xellm_kv_store_unlock(lock_fd);
        return -1;
    }
    ent.file_bytes = (uint64_t)file_size;
    xellm_kv_segment_preview(tok, tokens + pos_start, pos_end - pos_start, ent.preview, sizeof(ent.preview));
    if (existing >= 0) {
        xellm_kv_index_entry *old = &manifest.entries[existing];
        manifest.total_bytes -= old->file_bytes;
        old->file_bytes = ent.file_bytes;
        old->last_used_ns = ts;
        if (ent.preview[0]) snprintf(old->preview, sizeof(old->preview), "%s", ent.preview);
    } else {
        snprintf(ent.model_name, sizeof(ent.model_name), "%s", cache->model_name);
        manifest.entries[manifest.count++] = ent;
    }
    manifest.total_bytes += ent.file_bytes;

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
        if (xellm_kv_node_common_prefix(cache, sib, tokens, pos_end) == (pos_end - pos_start)) {
            trim_existing_node_in_place(cache, session, &manifest, (int)i, node_hash, pos_end, tok);
        }
    }

    manifest_evict_lru_leaves(cache, &manifest, cache->max_bytes);
    int rc = xellm_kv_manifest_save(cache, &manifest);
    xellm_kv_manifest_free(&manifest);
    xellm_kv_store_unlock(lock_fd);
    return rc;
}

int xellm_kv_cache_save(xellm_kv_cache *cache, const xellm_session *session,
                      const int32_t *tokens, int n_tokens) {
    return xellm_kv_cache_save_tok(cache, session, NULL, tokens, n_tokens);
}
