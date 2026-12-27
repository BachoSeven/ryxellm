#include "gen_stream.h"
#include <stdlib.h>
#include <string.h>

void xellm_think_tail_init(xellm_think_tail_state *st, int initial_in_think) {
    if (!st) return;
    st->in_think = initial_in_think;
    st->tail[0] = '\0';
    st->tail_len = 0;
}

void xellm_think_tail_update(xellm_think_tail_state *st, const char *buf, int bl, const xellm_chat_fmt *fmt) {
    if (!st || !buf || bl <= 0 || !fmt) return;
    int tlen = st->tail_len;
    for (int i = 0; i < bl; i++) {
        if (tlen < 63) {
            st->tail[tlen++] = buf[i];
        } else {
            memmove(st->tail, st->tail + 1, 62);
            st->tail[62] = buf[i];
        }
        st->tail[tlen] = '\0';
        if (st->in_think && fmt->think_close && fmt->think_close[0] && strstr(st->tail, fmt->think_close)) {
            st->in_think = 0;
            tlen = 0;
            st->tail[0] = '\0';
        } else if (!st->in_think && fmt->think_open && fmt->think_open[0] && strstr(st->tail, fmt->think_open)) {
            st->in_think = 1;
            tlen = 0;
            st->tail[0] = '\0';
        }
    }
    st->tail_len = tlen;
}


/* ---------------- Pure Composable Stream Parser ---------------- */

void xellm_stream_parser_init(xellm_stream_parser *p, const xellm_chat_fmt *fmt,
                            int initial_in_think, xellm_parse_sink sink, void *sink_ctx) {
    if (!p) return;
    memset(p, 0, sizeof *p);
    if (fmt) {
        p->fmt = *fmt;
    } else {
        xellm_get_chat_fmt(XELLM_CHAT_CHATML, &p->fmt);
    }
    p->parse_think = 1;
    p->parse_tools = 1;
    p->strip_inkling_tags = (p->fmt.style == XELLM_CHAT_INKLING2);
    p->hold_incomplete_utf8 = 1;
    p->in_think = initial_in_think ? 1 : 0;
    p->sink = sink;
    p->sink_ctx = sink_ctx;
}

static void sp_emit(xellm_stream_parser *p, xellm_parse_ev_kind kind,
                    const char *text, const uint8_t *src, int len) {
    if (!p->sink || len < 0) return;
    xellm_parse_event ev = { kind, text, src, len };
    p->sink(p->sink_ctx, &ev);
}

static void sp_consume(xellm_stream_parser *p, int n) {
    if (n <= 0) return;
    if (n >= p->pending_len) {
        p->pending_len = 0;
        p->pending[0] = '\0';
        return;
    }
    int rem = p->pending_len - n;
    memmove(p->pending, p->pending + n, (size_t)rem);
    memmove(p->pending_src, p->pending_src + n, (size_t)rem);
    p->pending_len = rem;
    p->pending[rem] = '\0';
}

static int sp_prefix_hold(const char *buf, int len, const char *tag) {
    if (!tag || !tag[0] || len <= 0) return 0;
    int tlen = (int)strlen(tag);
    int max_k = (tlen - 1 < len) ? (tlen - 1) : len;
    for (int k = max_k; k >= 1; k--) {
        if (memcmp(buf + len - k, tag, (size_t)k) == 0) return k;
    }
    return 0;
}

static int sp_utf8_hold(const char *buf, int len) {
    for (int k = 1; k <= 3 && k <= len; k++) {
        unsigned char b = (unsigned char)buf[len - k];
        if ((b & 0x80) == 0) return 0;
        if ((b & 0xc0) == 0xc0) {
            int expected = ((b & 0xe0) == 0xc0) ? 2 : (((b & 0xf0) == 0xe0) ? 3 : 4);
            return (k < expected) ? k : 0;
        }
    }
    return 0;
}

static const char *sp_find_earliest(const char *buf, const char *const *tags,
                                    const int *enabled, int n_tags, int *which_out) {
    const char *best = NULL;
    int best_i = -1;
    for (int i = 0; i < n_tags; i++) {
        if (!enabled[i] || !tags[i] || !tags[i][0]) continue;
        const char *hit = strstr(buf, tags[i]);
        if (hit && (!best || hit < best)) {
            best = hit;
            best_i = i;
        }
    }
    if (which_out) *which_out = best_i;
    return best;
}

static void sp_process(xellm_stream_parser *p) {
    static const char *const ink_tags[4] = {
        "<|message_model|>", "<|content_text|>", "<|end_message|>", "<|content_model_end_sampling|>"
    };
    const char *topen  = p->fmt.think_open;
    const char *tclose = p->fmt.think_close;
    const char *copen  = p->fmt.tool_open;
    const char *cclose = p->fmt.tool_close;
    const char *cyield = p->fmt.tool_resp_yield;

    while (p->pending_len > 0) {
        if (p->in_think) {
            if (p->parse_think && tclose && tclose[0]) {
                const char *hit = strstr(p->pending, tclose);
                int clen = (int)strlen(tclose);
                if (hit) {
                    int pre = (int)(hit - p->pending);
                    if (pre > 0) sp_emit(p, XELLM_PEV_THINK_TEXT, p->pending, p->pending_src, pre);
                    sp_emit(p, XELLM_PEV_THINK_END, hit, p->pending_src + pre, clen);
                    p->in_think = 0;
                    sp_consume(p, pre + clen);
                    continue;
                }
                int hold = sp_prefix_hold(p->pending, p->pending_len, tclose);
                int safe = p->pending_len - hold;
                if (safe > 0 && p->hold_incomplete_utf8) safe -= sp_utf8_hold(p->pending, safe);
                if (safe > 0) {
                    sp_emit(p, XELLM_PEV_THINK_TEXT, p->pending, p->pending_src, safe);
                    sp_consume(p, safe);
                    continue;
                }
                break;
            }
            int safe = p->pending_len;
            if (safe > 0 && p->hold_incomplete_utf8) safe -= sp_utf8_hold(p->pending, safe);
            if (safe > 0) {
                sp_emit(p, XELLM_PEV_THINK_TEXT, p->pending, p->pending_src, safe);
                sp_consume(p, safe);
            }
            break;
        }

        if (p->in_tool) {
            if (p->parse_tools && cclose && cclose[0]) {
                const char *hit = strstr(p->pending, cclose);
                int clen = (int)strlen(cclose);
                if (hit) {
                    int pre = (int)(hit - p->pending);
                    if (pre > 0) sp_emit(p, XELLM_PEV_TOOL_TEXT, p->pending, p->pending_src, pre);
                    sp_emit(p, XELLM_PEV_TOOL_END, hit, p->pending_src + pre, clen);
                    p->in_tool = 0;
                    sp_consume(p, pre + clen);
                    continue;
                }
                int hold = sp_prefix_hold(p->pending, p->pending_len, cclose);
                int safe = p->pending_len - hold;
                if (safe > 0 && p->hold_incomplete_utf8) safe -= sp_utf8_hold(p->pending, safe);
                if (safe > 0) {
                    sp_emit(p, XELLM_PEV_TOOL_TEXT, p->pending, p->pending_src, safe);
                    sp_consume(p, safe);
                    continue;
                }
                break;
            }
            int safe = p->pending_len;
            if (safe > 0 && p->hold_incomplete_utf8) safe -= sp_utf8_hold(p->pending, safe);
            if (safe > 0) {
                sp_emit(p, XELLM_PEV_TOOL_TEXT, p->pending, p->pending_src, safe);
                sp_consume(p, safe);
            }
            break;
        }

        /* Normal text state: check earliest tag match */
        const char *tags[8] = {
            topen, copen, cyield, tclose,
            ink_tags[0], ink_tags[1], ink_tags[2], ink_tags[3]
        };
        int en[8] = {
            p->parse_think, p->parse_tools, p->parse_tools, p->parse_think,
            p->strip_inkling_tags, p->strip_inkling_tags, p->strip_inkling_tags, p->strip_inkling_tags
        };
        int which = -1;
        const char *hit = sp_find_earliest(p->pending, tags, en, 8, &which);
        if (hit) {
            int pre = (int)(hit - p->pending);
            int tlen = (int)strlen(tags[which]);
            if (pre > 0) sp_emit(p, XELLM_PEV_TEXT, p->pending, p->pending_src, pre);
            if (which == 0) {
                sp_emit(p, XELLM_PEV_THINK_START, hit, p->pending_src + pre, tlen);
                p->in_think = 1;
            } else if (which == 1) {
                sp_emit(p, XELLM_PEV_TOOL_START, hit, p->pending_src + pre, tlen);
                p->in_tool = 1;
            } else if (which == 3) {
                sp_emit(p, XELLM_PEV_THINK_END, hit, p->pending_src + pre, tlen);
            } else {
                sp_emit(p, XELLM_PEV_RAW, hit, p->pending_src + pre, tlen);
            }
            sp_consume(p, pre + tlen);
            continue;
        }

        /* Hold back any partial tag prefix at end of pending */
        int hold = 0;
        for (int i = 0; i < 8; i++) {
            if (!en[i]) continue;
            int h = sp_prefix_hold(p->pending, p->pending_len, tags[i]);
            if (h > hold) hold = h;
        }
        int safe = p->pending_len - hold;
        if (safe > 0 && p->hold_incomplete_utf8) safe -= sp_utf8_hold(p->pending, safe);
        if (safe > 0) {
            sp_emit(p, XELLM_PEV_TEXT, p->pending, p->pending_src, safe);
            sp_consume(p, safe);
            continue;
        }
        break;
    }
}

void xellm_stream_parser_feed(xellm_stream_parser *p, const char *data, const uint8_t *src, int len) {
    if (!p || !data || len <= 0) return;
    int off = 0;
    while (off < len) {
        int space = (int)sizeof(p->pending) - 1 - p->pending_len;
        if (space <= 0) {
            /* Safety flush if a pathological buffer fills pending */
            xellm_stream_parser_flush(p);
            space = (int)sizeof(p->pending) - 1 - p->pending_len;
        }
        int take = len - off;
        if (take > space) take = space;
        memcpy(p->pending + p->pending_len, data + off, (size_t)take);
        if (src) memcpy(p->pending_src + p->pending_len, src + off, (size_t)take);
        else     memset(p->pending_src + p->pending_len, 0, (size_t)take);
        p->pending_len += take;
        p->pending[p->pending_len] = '\0';
        off += take;
        sp_process(p);
    }
}

void xellm_stream_parser_flush(xellm_stream_parser *p) {
    if (!p || p->pending_len <= 0) return;
    xellm_parse_ev_kind kind = p->in_think ? XELLM_PEV_THINK_TEXT
                           : (p->in_tool ? XELLM_PEV_TOOL_TEXT : XELLM_PEV_TEXT);
    sp_emit(p, kind, p->pending, p->pending_src, p->pending_len);
    p->pending_len = 0;
    p->pending[0] = '\0';
}

/* ---------------- Prompt-Lookup N-Gram Speculation ---------------- */

int xellm_prompt_lookup_draft(const int32_t *tokens, int n, int ngram, int max_draft, int32_t *draft_out) {
    if (n < ngram + 1 || ngram <= 0 || max_draft <= 0 || !tokens || !draft_out) return 0;
    const int32_t *target = tokens + n - ngram;
    int best_match = -1;
    for (int i = n - ngram - 1; i >= 0; i--) {
        int match = 1;
        for (int k = 0; k < ngram; k++) {
            if (tokens[i + k] != target[k]) { match = 0; break; }
        }
        if (match) { best_match = i + ngram; break; }
    }
    if (best_match < 0) return 0;
    int avail = n - best_match;
    int cnt = avail < max_draft ? avail : max_draft;
    for (int k = 0; k < cnt; k++) draft_out[k] = tokens[best_match + k];
    return cnt;
}

/* Default (ngram_n, ngram_draft) pairs indexed by neural drafter window spec_k.
 * Entries are matched in order on spec_k <= max_spec_k. */
typedef struct {
    int max_spec_k;
    int ngram_n;
    int ngram_draft;
} ngram_window_row;

static const ngram_window_row g_ngram_window_table[] = {
    {  0,  4,  4 }, /* n-gram only (no neural drafter)                    */
    {  2,  4,  4 }, /* short MTP (k=1..2: Qwen4 / Qwen3.5 / Gemma-4)      */
    {  3,  6,  4 }, /* medium MTP (k=3)                                   */
    {  4,  8,  6 }, /* multi-token MTP / NextN (Bonsai-2.5-27B, k=4)      */
    { 15,  8,  8 }, /* DSpark / long-block drafters (LFM3 / Inkling, k=8) */
};

void xellm_resolve_spec_windows(int spec_k, int opt_ngram_n, int opt_ngram_draft,
                              int *ngram_n_out, int *ngram_draft_out) {
    if (spec_k < 0) spec_k = 0;
    if (spec_k > 15) spec_k = 15;
    int def_n = 4, def_d = 4;
    for (size_t i = 0; i < sizeof(g_ngram_window_table) / sizeof(g_ngram_window_table[0]); i++) {
        if (spec_k <= g_ngram_window_table[i].max_spec_k) {
            def_n = g_ngram_window_table[i].ngram_n;
            def_d = g_ngram_window_table[i].ngram_draft;
            break;
        }
    }
    int ngram_n = opt_ngram_n > 0 ? opt_ngram_n : def_n;
    if (ngram_n < 2) ngram_n = 2;
    int ngram_draft = opt_ngram_draft > 0 ? opt_ngram_draft : def_d;
    if (ngram_draft < 1) ngram_draft = 1;
    if (ngram_draft > 15) ngram_draft = 15;
    if (ngram_n_out) *ngram_n_out = ngram_n;
    if (ngram_draft_out) *ngram_draft_out = ngram_draft;
}

/* ---------------- Composable Generation Runner ---------------- */

static void runner_ensure_hist_cap(xellm_gen_runner *r, int need) {
    if (!r->cfg.ngram_on || need <= r->hist_cap) return;
    int new_cap = r->hist_cap ? r->hist_cap : 256;
    while (new_cap < need) new_cap *= 2;
    int32_t *nh = realloc(r->hist, sizeof(int32_t) * (size_t)new_cap);
    if (!nh) return;
    r->hist = nh;
    r->hist_cap = new_cap;
}

void xellm_gen_runner_set_hist(xellm_gen_runner *r, const int32_t *ids, int n) {
    if (!r) return;
    r->hist_len = 0;
    if (!r->cfg.ngram_on || !ids || n <= 0) return;
    runner_ensure_hist_cap(r, n + 64);
    if (r->hist && r->hist_cap >= n) {
        memcpy(r->hist, ids, sizeof(int32_t) * (size_t)n);
        r->hist_len = n;
    }
}

void xellm_gen_runner_push_hist(xellm_gen_runner *r, const int32_t *ids, int n) {
    if (!r || !r->cfg.ngram_on || !ids || n <= 0) return;
    runner_ensure_hist_cap(r, r->hist_len + n);
    if (r->hist && r->hist_cap >= r->hist_len + n) {
        memcpy(r->hist + r->hist_len, ids, sizeof(int32_t) * (size_t)n);
        r->hist_len += n;
    }
}

void xellm_gen_runner_init(xellm_gen_runner *r, const xellm_gen_cfg *cfg) {
    if (!r) return;
    memset(r, 0, sizeof *r);
    if (cfg) r->cfg = *cfg;
    xellm_resolve_spec_windows(r->cfg.max_mtp, r->cfg.ngram_n, r->cfg.ngram_draft,
                             &r->ngram, &r->max_draft);
    if (r->cfg.ngram_on && r->cfg.init_hist && r->cfg.init_hist_len > 0) {
        xellm_gen_runner_set_hist(r, r->cfg.init_hist, r->cfg.init_hist_len);
    }
}

void xellm_gen_runner_free(xellm_gen_runner *r) {
    if (!r) return;
    free(r->hist);
    r->hist = NULL;
    r->hist_len = 0;
    r->hist_cap = 0;
}

static int runner_emit_stop(xellm_gen_runner *r, xellm_gen_stop_reason reason) {
    r->stopped = 1;
    r->stop_reason = reason;
    if (r->cfg.on_ev) {
        xellm_gen_ev ev = { .kind = XELLM_GEN_EV_STOP };
        ev.u.stop.reason = reason;
        r->cfg.on_ev(r->cfg.ctx, &ev);
    }
    return 1;
}

static int runner_emit_tok(xellm_gen_runner *r, int32_t tok, int spec_src) {
    char buf[256];
    const char *piece = NULL;
    int plen = 0;
    if (r->cfg.tok && !xellm_tok_is_eos(r->cfg.tok, tok)) {
        plen = xellm_tok_decode(r->cfg.tok, tok, 0, buf, sizeof buf);
        if (plen < 0) plen = 0;
        buf[plen] = '\0';
        piece = buf;
    }
    int act = XELLM_GEN_CONT;
    if (r->cfg.on_ev) {
        xellm_gen_ev ev = { .kind = XELLM_GEN_EV_TOKEN };
        ev.u.tok.id = tok;
        ev.u.tok.spec_src = spec_src;
        ev.u.tok.piece = piece;
        ev.u.tok.piece_len = plen;
        ev.u.tok.gen_idx = r->gen;
        act = r->cfg.on_ev(r->cfg.ctx, &ev);
    }
    r->gen++;
    if (act == XELLM_GEN_CONT && r->cfg.stop_on_eos && r->cfg.tok && xellm_tok_is_eos(r->cfg.tok, tok)) {
        return XELLM_GEN_STOP_EOS_ACT;
    }
    return act;
}

int xellm_gen_runner_step(xellm_gen_runner *r) {
    if (!r || r->stopped) return 1;
    const xellm_gen_cfg *c = &r->cfg;
    if (c->abort_flag && *c->abort_flag) return runner_emit_stop(r, XELLM_GEN_STOP_ABORT);
    if (c->max_tokens > 0 && r->gen >= c->max_tokens) return runner_emit_stop(r, XELLM_GEN_STOP_MAX_TOKENS);

    int32_t tok;
    if (r->have_next_tok) {
        tok = r->next_tok;
        r->have_next_tok = 0;
    } else {
        if (c->pre_sample) c->pre_sample(c->ctx, c->logits, c->vocab_size);
        tok = xellm_sample(c->sampler, c->logits, c->vocab_size);
    }

    int act = runner_emit_tok(r, tok, XELLM_GEN_SRC_NONE);
    if (act == XELLM_GEN_STOP_EOS_ACT) return runner_emit_stop(r, XELLM_GEN_STOP_EOS);
    if (act == XELLM_GEN_STOP_NOW)     return runner_emit_stop(r, XELLM_GEN_STOP_USER);
    if (act == XELLM_GEN_TURN_RESET) {
        r->have_next_tok = 0;
        return 0;
    }
    if (c->max_tokens > 0 && r->gen >= c->max_tokens) {
        return runner_emit_stop(r, XELLM_GEN_STOP_MAX_TOKENS);
    }

    xellm_gen_runner_push_hist(r, &tok, 1);

    const int use_dspark = c->dspark_on && xellm_session_has_dspark(c->session);
    const int use_mtp    = c->mtp_on && xellm_session_has_mtp(c->session);
    if ((!c->ngram_on && !use_mtp && !use_dspark) || !c->spec_lg || !c->conv_snaps) {
        if (xellm_forward(c->session, &tok, 1, c->logits) != 0) return runner_emit_stop(r, XELLM_GEN_STOP_FORWARD_ERR);
        return 0;
    }

    int32_t drafts[16];
    int K = 0;
    int src = XELLM_GEN_SRC_NONE;
    int rem = (c->max_tokens > 0) ? (c->max_tokens - r->gen) : 16;

    if (c->ngram_on && r->hist) {
        K = xellm_prompt_lookup_draft(r->hist, r->hist_len, r->ngram, r->max_draft, drafts);
        if (K > 0) src = XELLM_GEN_SRC_NGRAM;
    }
    if (K <= 0 && use_dspark) {
        int lim = c->max_mtp < rem ? c->max_mtp : rem;
        K = xellm_dspark_draft(c->session, tok, lim, drafts);
        if (K > 0) src = XELLM_GEN_SRC_DSPARK;
    }
    if (K <= 0 && use_mtp) {
        int lim = c->max_mtp < rem ? c->max_mtp : rem;
        float p_min = c->mtp_p_min >= 0.0f ? c->mtp_p_min : xellm_mtp_auto_p_min(c->max_mtp);
        K = xellm_mtp_draft(c->session, tok, lim, p_min, drafts);
        if (K > 0) src = XELLM_GEN_SRC_MTP;
    }
    if (K > rem) K = rem;
    if (K > 0 && c->filter_draft) K = c->filter_draft(c->ctx, drafts, K);

    if (K <= 0) {
        r->fallback_cycles++;
        if (xellm_forward(c->session, &tok, 1, c->logits) != 0) return runner_emit_stop(r, XELLM_GEN_STOP_FORWARD_ERR);
        return 0;
    }

    int32_t batch[20];
    batch[0] = tok;
    for (int k = 0; k < K; k++) batch[k + 1] = drafts[k];
    int batch_n = K + 1;
    int pos_before = xellm_session_pos(c->session);

    if (xellm_forward_spec(c->session, batch, batch_n, c->spec_lg, c->conv_snaps) != 0) {
        return runner_emit_stop(r, XELLM_GEN_STOP_FORWARD_ERR);
    }

    r->cycles++;
    const int is_ngram = (src == XELLM_GEN_SRC_NGRAM);
    if (is_ngram) r->spec_draft += K;
    else          r->mtp_draft += K;

    int accepted = 0, rolled_back = 0;
    int stop_reason = XELLM_GEN_STOP_NONE;
    const size_t conv_stride = c->conv_bytes / sizeof(float);

    for (int i = 0; i < K; i++) {
        float *cur_lg = c->spec_lg + (size_t)i * c->vocab_size;
        int32_t pred = xellm_sample(c->sampler, cur_lg, c->vocab_size);
        if (pred == drafts[i]) {
            accepted++;
            if (is_ngram) r->spec_accept++;
            else          r->mtp_accept++;

            int sact = runner_emit_tok(r, pred, src);
            if (sact == XELLM_GEN_STOP_EOS_ACT) {
                xellm_session_rollback(c->session, pos_before + accepted,
                                     c->conv_snaps + (size_t)(accepted - 1) * conv_stride);
                xellm_mtp_on_accept(c->session, batch, accepted);
                xellm_dspark_on_accept(c->session, accepted);
                rolled_back = 1;
                stop_reason = XELLM_GEN_STOP_EOS;
                break;
            }
            if (sact == XELLM_GEN_STOP_NOW || (c->max_tokens > 0 && r->gen >= c->max_tokens)) {
                if (accepted < K) {
                    xellm_session_rollback(c->session, pos_before + accepted + 1,
                                         c->conv_snaps + (size_t)accepted * conv_stride);
                    xellm_mtp_on_accept(c->session, batch, accepted + 1);
                    xellm_dspark_on_accept(c->session, accepted + 1);
                } else {
                    xellm_mtp_on_accept(c->session, batch, K + 1);
                    xellm_dspark_on_accept(c->session, K + 1);
                }
                rolled_back = 1;
                stop_reason = (sact == XELLM_GEN_STOP_NOW) ? XELLM_GEN_STOP_USER : XELLM_GEN_STOP_MAX_TOKENS;
                break;
            }
            if (sact == XELLM_GEN_BREAK_SPEC) {
                if (accepted < K) {
                    xellm_session_rollback(c->session, pos_before + accepted + 1,
                                         c->conv_snaps + (size_t)accepted * conv_stride);
                    xellm_mtp_on_accept(c->session, batch, accepted + 1);
                    xellm_dspark_on_accept(c->session, accepted + 1);
                    r->next_tok = xellm_sample(c->sampler, c->spec_lg + (size_t)accepted * c->vocab_size, c->vocab_size);
                } else {
                    xellm_mtp_on_accept(c->session, batch, K + 1);
                    xellm_dspark_on_accept(c->session, K + 1);
                    r->next_tok = xellm_sample(c->sampler, c->spec_lg + (size_t)K * c->vocab_size, c->vocab_size);
                }
                r->have_next_tok = 1;
                rolled_back = 1;
                break;
            }
            if (sact == XELLM_GEN_TURN_RESET) {
                r->have_next_tok = 0;
                rolled_back = 1;
                break;
            }
            xellm_gen_runner_push_hist(r, &pred, 1);
        } else {
            xellm_session_rollback(c->session, pos_before + accepted + 1,
                                 c->conv_snaps + (size_t)accepted * conv_stride);
            xellm_mtp_on_accept(c->session, batch, accepted + 1);
            xellm_dspark_on_accept(c->session, accepted + 1);
            r->next_tok = pred;
            r->have_next_tok = 1;
            rolled_back = 1;
            break;
        }
    }

    if (accepted <= 16) r->accepted_hist[accepted]++;
    if (accepted == K) r->full_cycles++;
    else               r->reject_cycles++;

    if (c->on_ev) {
        xellm_gen_ev sev = { .kind = XELLM_GEN_EV_SPEC_ACCEPT };
        sev.u.spec.drafted = K;
        sev.u.spec.accepted = accepted;
        sev.u.spec.src = src;
        c->on_ev(c->ctx, &sev);
    }

    if (stop_reason != XELLM_GEN_STOP_NONE) {
        return runner_emit_stop(r, (xellm_gen_stop_reason)stop_reason);
    }

    if (!rolled_back && accepted == K) {
        xellm_mtp_on_accept(c->session, batch, K + 1);
        xellm_dspark_on_accept(c->session, K + 1);
        r->next_tok = xellm_sample(c->sampler, c->spec_lg + (size_t)K * c->vocab_size, c->vocab_size);
        r->have_next_tok = 1;
    }
    return 0;
}

int xellm_gen_runner_run(xellm_gen_runner *r) {
    if (!r) return 1;
    while (xellm_gen_runner_step(r) == 0) {}
    return r->stop_reason;
}
