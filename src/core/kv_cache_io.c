#define _POSIX_C_SOURCE 200809L
#include "kv_cache_int.h"
#include "engine_int.h"
#include "mtp.h"

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define XELLM_KV_NODE_MAGIC 0x31444E564B455831ull /* "1XEKVND1" */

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

static int read_node_header(FILE *fp, const xellm_kv_cache *cache,
                            const xellm_kv_index_entry *entry, xellm_kv_node_header *hdr) {
    return fread(hdr, sizeof(*hdr), 1, fp) == 1 &&
           hdr->magic == XELLM_KV_NODE_MAGIC &&
           hdr->version == XELLM_KV_CACHE_VERSION &&
           hdr->kv_code_hash == xellm_kv_cache_code_hash() &&
           hdr->node_hash == entry->node_hash &&
           hdr->model_fingerprint == cache->model_fingerprint &&
           hdr->kv_format == (uint32_t)cache->kv_format &&
           hdr->pos_start == entry->pos_start && hdr->pos_end == entry->pos_end &&
           hdr->pos_start < hdr->pos_end;
}

static long publish_node(FILE *fp, const char *temp_path, const char *path, int ok, int drop_cache) {
    long size = ok ? ftell(fp) : -1;
    if (ok) ok = fflush(fp) == 0;
    if (drop_cache) drop_file_page_cache(fp);
    if (fclose(fp) != 0 || !ok || size <= 0 || rename(temp_path, path) != 0) {
        unlink(temp_path);
        return -1;
    }
    return size;
}

void xellm_kv_segment_preview(const xellm_tok *tok, const int32_t *tokens, uint32_t seg_len,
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

uint32_t xellm_kv_node_common_prefix(const xellm_kv_cache *cache, const xellm_kv_index_entry *entry,
                                       const int32_t *tokens, uint32_t n_tokens) {
    if (n_tokens <= entry->pos_start || entry->pos_end <= entry->pos_start) return 0;
    char path[4096];
    xellm_kv_node_path(cache, entry->node_hash, path, sizeof(path));
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    xellm_kv_node_header hdr;
    if (!read_node_header(fp, cache, entry, &hdr)) {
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
        if (memcmp(disk_toks, want, (size_t)max_cmp * sizeof(*want)) == 0) lcp = max_cmp;
        else while (lcp < max_cmp && disk_toks[lcp] == want[lcp]) lcp++;
    }
    free(disk_toks);
    fclose(fp);
    return lcp;
}

long xellm_kv_node_trim(const xellm_kv_cache *cache, const xellm_session *session,
                       const xellm_kv_index_entry *entry, uint64_t new_parent_hash,
                       uint32_t split_pos, const xellm_tok *tok, char *preview, size_t preview_cap) {
    if (split_pos <= entry->pos_start || split_pos >= entry->pos_end) return -1;

    char path[4096], tmp_path[4128];
    xellm_kv_node_path(cache, entry->node_hash, path, sizeof(path));
    snprintf(tmp_path, sizeof(tmp_path), "%s.trim.%ld", path, (long)getpid());
    FILE *in = fopen(path, "rb");
    if (!in) return -1;
    xellm_kv_node_header hdr;
    if (!read_node_header(in, cache, entry, &hdr) || hdr.n_attn != (uint32_t)session->n_attn) {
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

    fclose(in);
    long new_sz = publish_node(out, tmp_path, path, ok, 0);
    if (new_sz < 0) {
        free(old_toks);
        return -1;
    }
    xellm_kv_segment_preview(tok, old_toks + lcp, new_len, preview, preview_cap);
    free(old_toks);
    return new_sz;
}

long xellm_kv_node_save_prefix(const xellm_kv_cache *cache, const xellm_session *session,
                              const xellm_kv_index_entry *source, const xellm_kv_index_entry *prefix,
                              const int32_t *tokens) {
    uint32_t cur_pos = prefix->pos_start, split_pos = prefix->pos_end;
    uint32_t best_lcp = split_pos - cur_pos;
    char src_path[4096], dst_path[4096], tmp_path[4128];
    xellm_kv_node_path(cache, source->node_hash, src_path, sizeof(src_path));
    xellm_kv_node_path(cache, prefix->node_hash, dst_path, sizeof(dst_path));
    snprintf(tmp_path, sizeof(tmp_path), "%s.split.%ld", dst_path, (long)getpid());

    FILE *in = fopen(src_path, "rb");
    if (!in) return -1;
    xellm_kv_node_header best_hdr;
    uint32_t old_len = source->pos_end - cur_pos;
    if (!read_node_header(in, cache, source, &best_hdr) ||
        fseek(in, (long)((size_t)old_len * sizeof(int32_t)), SEEK_CUR) != 0) {
        fclose(in);
        return -1;
    }

    xellm_kv_node_header p_hdr = best_hdr;
    p_hdr.parent_hash = prefix->parent_hash;
    p_hdr.node_hash = prefix->node_hash;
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

    fclose(in);
    return publish_node(out, tmp_path, dst_path, ok, 0);
}

int xellm_kv_node_restore(const xellm_kv_cache *cache, xellm_session *session,
                          const xellm_kv_index_entry *entry, const int32_t *tokens, int leaf) {
    const xellm_config *c = &session->engine->model->cfg;
    const size_t conv_bytes = xellm_conv_state_bytes(session);
    const size_t gc_bytes = xellm_gdn_conv_bytes(session);
    const size_t gm_bytes = xellm_gdn_mat_bytes(session);
    const size_t pc_bytes = xellm_ple_conv_bytes(session);
    char path[4096];
    xellm_kv_node_path(cache, entry->node_hash, path, sizeof(path));
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    xellm_kv_node_header hdr;
    if (!read_node_header(fp, cache, entry, &hdr) || hdr.n_attn != (uint32_t)session->n_attn) {
        goto fail;
    }
    uint32_t seg_len = hdr.pos_end - hdr.pos_start;
    if (fseek(fp, (long)((size_t)seg_len * sizeof(int32_t)), SEEK_CUR) != 0) {
        goto fail;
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
                goto fail;
            }
        }
    }

    /* 2. SWA ring window snapshot (only apply from leaf) */
    if (leaf) {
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
                        goto fail;
                    }
                }
            }
        }
    } else if (hdr.swa_bytes > 0) {
        if (fseek(fp, (long)hdr.swa_bytes, SEEK_CUR) != 0) {
            goto fail;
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
                goto fail;
            }
        }
    } else if (hdr.qsa_bytes > 0) {
        if (fseek(fp, (long)hdr.qsa_bytes, SEEK_CUR) != 0) {
            goto fail;
        }
    }

    /* 4. Leaf recurrent state */
    if (leaf) {
        if (conv_bytes > 0 && hdr.conv_bytes == conv_bytes && session->conv) {
            if (fread(session->conv, 1, conv_bytes, fp) != conv_bytes) {
                goto fail;
            }
        }
        if (gc_bytes > 0 && hdr.gdn_conv_bytes == gc_bytes && session->gdn_conv) {
            if (fread(session->gdn_conv, 1, gc_bytes, fp) != gc_bytes) {
                goto fail;
            }
        }
        if (gm_bytes > 0 && hdr.gdn_mat_bytes == gm_bytes && session->gdn) {
            if (fread(session->gdn, 1, gm_bytes, fp) != gm_bytes) {
                goto fail;
            }
        }
        if (pc_bytes > 0 && hdr.ple_conv_bytes == pc_bytes && session->ple_conv) {
            if (fread(session->ple_conv, 1, pc_bytes, fp) != pc_bytes) {
                goto fail;
            }
        }
        if (hdr.mtp_h_bytes > 0 && session->mtp_on && session->mtp_pending_h &&
            hdr.mtp_h_bytes == (size_t)xellm_mtp_h_dim(session->engine->model) * sizeof(float)) {
            if (fread(session->mtp_pending_h, 1, hdr.mtp_h_bytes, fp) != hdr.mtp_h_bytes) {
                goto fail;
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
                        goto fail;
                    }
                    if (hdr.mtp_qsa_bytes > 0 && session->mtp_idx_k_raw && session->mtp_idx_k_pool && c->indexer_kpool > 0) {
                        size_t ihd = (size_t)c->indexer_head_dim * sizeof(float);
                        size_t r_b = (size_t)hdr.mtp_pos * ihd;
                        size_t p_b = (size_t)((uint32_t)hdr.mtp_pos / (uint32_t)c->indexer_kpool + 1u) * ihd;
                        if (hdr.mtp_qsa_bytes == r_b + p_b) {
                            if (fread(session->mtp_idx_k_raw, 1, r_b, fp) != r_b ||
                                fread(session->mtp_idx_k_pool, 1, p_b, fp) != p_b) {
                                goto fail;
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
        if (hdr.image_width > 0 && hdr.image_height > 0) {
            session->n_images = 1;
            session->images[0].start  = hdr.image_start;
            session->images[0].width  = hdr.image_width;
            session->images[0].height = hdr.image_height;
        } else {
            session->n_images = 0;
        }
    }
    drop_file_page_cache(fp);
    fclose(fp);
    return 0;

fail:
    fclose(fp);
    return -1;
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

long xellm_kv_node_save(const xellm_kv_cache *cache, const xellm_session *session,
                       const xellm_kv_index_entry *entry, const int32_t *tokens, uint32_t *flags) {
    uint32_t pos_start = entry->pos_start, pos_end = entry->pos_end;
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
                                    pc_bytes, qsa_bytes, mtp_h_bytes, mtp_kv_bytes, mtp_qsa_bytes, mtp_kv_eb))
        return -1;

    xellm_kv_node_header hdr = {
        .magic = XELLM_KV_NODE_MAGIC,
        .version = XELLM_KV_CACHE_VERSION,
        .kv_format = (uint32_t)cache->kv_format,
        .kv_code_hash = xellm_kv_cache_code_hash(),
        .model_fingerprint = cache->model_fingerprint,
        .parent_hash = entry->parent_hash,
        .node_hash = entry->node_hash,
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
        .image_start = session->n_images > 0 ? session->images[0].start : 0,
        .image_width = session->n_images > 0 ? session->images[0].width : 0,
        .image_height = session->n_images > 0 ? session->images[0].height : 0
    };

    char node_path[4096], tmp_path[4128];
    xellm_kv_node_path(cache, entry->node_hash, node_path, sizeof(node_path));
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", node_path, (long)getpid());
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) return -1;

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

    long file_sz = publish_node(fp, tmp_path, node_path, ok, 1);
    if (file_sz < 0) return -1;
    *flags = mtp_kv_bytes > 0 ? 1u : 0u;
    return file_sz;
}
