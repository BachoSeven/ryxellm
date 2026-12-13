#include "gen_stream.h"
#include "arch_profile.h"
#include <stdlib.h>
#include <string.h>

void lfm_think_tail_init(lfm_think_tail_state *st, int initial_in_think) {
    if (!st) return;
    st->in_think = initial_in_think;
    st->tail[0] = '\0';
    st->tail_len = 0;
}

void lfm_think_tail_update(lfm_think_tail_state *st, const char *buf, int bl, const lfm_chat_fmt *fmt) {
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

static const char *qwen4_tool_prefix(int first) {
    return first ? "<|im_end|>\n<|im_start|>tool\n" : "<|im_start|>tool\n";
}

static const char *qwen4_tool_suffix(const char *result) {
    const size_t len = strlen(result);
    return len && result[len - 1] == '\n' ? "<|im_end|>\n" : "\n<|im_end|>\n";
}

int lfm_encode_qwen4_tool_result(const lfm_tok *tk, const char *result, int first,
                                 int32_t *out, int cap) {
    if (!result) result = "";
    const char *pieces[] = { qwen4_tool_prefix(first), result, qwen4_tool_suffix(result) };
    int total = 0;
    for (int i = 0; i < 3; i++) {
        int n = lfm_tok_encode(tk, pieces[i], -1, i != 1, out + total, cap - total);
        if (n < 0 || n > cap - total) return -1;
        total += n;
    }
    return total;
}

void lfm_format_tool_response(lfm_sbuf *out, const lfm_chat_fmt *fmt,
                              const char *func_name, const char *result,
                              int idx, int n_total) {
    if (!out || !fmt) return;
    const char *res = result ? result : "";
    if (fmt->style == LFM_CHAT_GEMMA4) {
        lfm_sbuf_printf(out, "<|tool_response>response:%.64s{value:<|\"|>%s<|\"|>}<tool_response|>",
                        func_name ? func_name : "", res);
    } else if (fmt->style == LFM_CHAT_QWEN35) {
        lfm_sbuf_puts(out, (idx == 0) ? "<|im_end|>\n<|im_start|>user\n<tool_response>\n" : "\n<tool_response>\n");
        lfm_sbuf_puts(out, res);
        lfm_sbuf_puts(out, (idx + 1 == n_total) ? "\n</tool_response><|im_end|>\n" : "\n</tool_response>");
    } else if (fmt->style == LFM_CHAT_QWEN4) {
        lfm_sbuf_puts(out, qwen4_tool_prefix(idx == 0));
        lfm_sbuf_puts(out, res);
        lfm_sbuf_puts(out, qwen4_tool_suffix(res));
    } else {
        lfm_sbuf_puts(out, (idx == 0) ? "<|im_end|>\n<|im_start|>tool\n<tool_response>\n"
                                      : "<|im_start|>tool\n<tool_response>\n");
        lfm_sbuf_puts(out, res);
        lfm_sbuf_puts(out, "\n</tool_response><|im_end|>\n");
    }
}

void lfm_format_memtree_turn_only(const lfm_chat_fmt *fmt, const char *marker,
                                  int after_tool_resp, lfm_sbuf *out) {
    if (!fmt || !out) return;
    const char *mk = marker ? marker : "";
    if (fmt->style == LFM_CHAT_INKLING2) {
        lfm_sbuf_printf(out, "<|message_system|><|content_text|>%s<|end_message|>", mk);
    } else if (fmt->style == LFM_CHAT_GEMMA4) {
        if (after_tool_resp) lfm_sbuf_puts(out, "<turn|>\n");
        lfm_sbuf_printf(out, "<|turn>system\n%s<turn|>\n", mk);
    } else if (fmt->style == LFM_CHAT_QWEN4) {
        lfm_sbuf_printf(out, "<|im_start|>system\n%s<|im_end|>\n", mk);
    } else if (fmt->style == LFM_CHAT_QWEN35) {
        lfm_sbuf_printf(out, "<|im_start|>user\n%s\n<|im_end|>\n", mk);
    } else {
        lfm_sbuf_printf(out, "<|im_start|>system\n%s\n<|im_end|>\n", mk);
    }
}

void lfm_format_memtree_turn_prefix(const lfm_chat_fmt *fmt, int think, const char *marker,
                                    int after_tool_resp, const char *asst_cont, lfm_sbuf *out) {
    if (!fmt || !out) return;
    lfm_format_memtree_turn_only(fmt, marker, after_tool_resp, out);
    if (fmt->style == LFM_CHAT_GEMMA4) {
        lfm_sbuf_puts(out, "<|turn>model\n");
        if (!think) lfm_sbuf_puts(out, "<|channel>thought\n<channel|>");
    } else if (asst_cont) {
        lfm_sbuf_puts(out, asst_cont);
    }
}

/* ---------------- Pure Composable Stream Parser ---------------- */

void lfm_stream_parser_init(lfm_stream_parser *p, const lfm_chat_fmt *fmt,
                            int initial_in_think, lfm_parse_sink sink, void *sink_ctx) {
    if (!p) return;
    memset(p, 0, sizeof *p);
    if (fmt) {
        p->fmt = *fmt;
    } else {
        tools_get_chat_fmt(LFM_CHAT_CHATML, &p->fmt);
    }
    p->parse_think = 1;
    p->parse_tools = 1;
    p->strip_inkling_tags = (p->fmt.style == LFM_CHAT_INKLING2);
    p->hold_incomplete_utf8 = 1;
    p->in_think = initial_in_think ? 1 : 0;
    p->sink = sink;
    p->sink_ctx = sink_ctx;
}

static void sp_emit(lfm_stream_parser *p, lfm_parse_ev_kind kind,
                    const char *text, const uint8_t *src, int len) {
    if (!p->sink || len < 0) return;
    lfm_parse_event ev = { kind, text, src, len };
    p->sink(p->sink_ctx, &ev);
}

static void sp_consume(lfm_stream_parser *p, int n) {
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

static void sp_process(lfm_stream_parser *p) {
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
                    if (pre > 0) sp_emit(p, LFM_PEV_THINK_TEXT, p->pending, p->pending_src, pre);
                    sp_emit(p, LFM_PEV_THINK_END, hit, p->pending_src + pre, clen);
                    p->in_think = 0;
                    sp_consume(p, pre + clen);
                    continue;
                }
                int hold = sp_prefix_hold(p->pending, p->pending_len, tclose);
                int safe = p->pending_len - hold;
                if (safe > 0 && p->hold_incomplete_utf8) safe -= sp_utf8_hold(p->pending, safe);
                if (safe > 0) {
                    sp_emit(p, LFM_PEV_THINK_TEXT, p->pending, p->pending_src, safe);
                    sp_consume(p, safe);
                    continue;
                }
                break;
            }
            int safe = p->pending_len;
            if (safe > 0 && p->hold_incomplete_utf8) safe -= sp_utf8_hold(p->pending, safe);
            if (safe > 0) {
                sp_emit(p, LFM_PEV_THINK_TEXT, p->pending, p->pending_src, safe);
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
                    if (pre > 0) sp_emit(p, LFM_PEV_TOOL_TEXT, p->pending, p->pending_src, pre);
                    sp_emit(p, LFM_PEV_TOOL_END, hit, p->pending_src + pre, clen);
                    p->in_tool = 0;
                    sp_consume(p, pre + clen);
                    continue;
                }
                int hold = sp_prefix_hold(p->pending, p->pending_len, cclose);
                int safe = p->pending_len - hold;
                if (safe > 0 && p->hold_incomplete_utf8) safe -= sp_utf8_hold(p->pending, safe);
                if (safe > 0) {
                    sp_emit(p, LFM_PEV_TOOL_TEXT, p->pending, p->pending_src, safe);
                    sp_consume(p, safe);
                    continue;
                }
                break;
            }
            int safe = p->pending_len;
            if (safe > 0 && p->hold_incomplete_utf8) safe -= sp_utf8_hold(p->pending, safe);
            if (safe > 0) {
                sp_emit(p, LFM_PEV_TOOL_TEXT, p->pending, p->pending_src, safe);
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
            if (pre > 0) sp_emit(p, LFM_PEV_TEXT, p->pending, p->pending_src, pre);
            if (which == 0) {
                sp_emit(p, LFM_PEV_THINK_START, hit, p->pending_src + pre, tlen);
                p->in_think = 1;
            } else if (which == 1) {
                sp_emit(p, LFM_PEV_TOOL_START, hit, p->pending_src + pre, tlen);
                p->in_tool = 1;
            } else if (which == 3) {
                sp_emit(p, LFM_PEV_THINK_END, hit, p->pending_src + pre, tlen);
            } else {
                sp_emit(p, LFM_PEV_RAW, hit, p->pending_src + pre, tlen);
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
            sp_emit(p, LFM_PEV_TEXT, p->pending, p->pending_src, safe);
            sp_consume(p, safe);
            continue;
        }
        break;
    }
}

void lfm_stream_parser_feed(lfm_stream_parser *p, const char *data, const uint8_t *src, int len) {
    if (!p || !data || len <= 0) return;
    int off = 0;
    while (off < len) {
        int space = (int)sizeof(p->pending) - 1 - p->pending_len;
        if (space <= 0) {
            /* Safety flush if a pathological buffer fills pending */
            lfm_stream_parser_flush(p);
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

void lfm_stream_parser_flush(lfm_stream_parser *p) {
    if (!p || p->pending_len <= 0) return;
    lfm_parse_ev_kind kind = p->in_think ? LFM_PEV_THINK_TEXT
                           : (p->in_tool ? LFM_PEV_TOOL_TEXT : LFM_PEV_TEXT);
    sp_emit(p, kind, p->pending, p->pending_src, p->pending_len);
    p->pending_len = 0;
    p->pending[0] = '\0';
}

/* ---------------- Composable Generation Runner ---------------- */

static void runner_ensure_hist_cap(lfm_gen_runner *r, int need) {
    if (!r->cfg.ngram_on || need <= r->hist_cap) return;
    int new_cap = r->hist_cap ? r->hist_cap : 256;
    while (new_cap < need) new_cap *= 2;
    int32_t *nh = realloc(r->hist, sizeof(int32_t) * (size_t)new_cap);
    if (!nh) return;
    r->hist = nh;
    r->hist_cap = new_cap;
}

void lfm_gen_runner_set_hist(lfm_gen_runner *r, const int32_t *ids, int n) {
    if (!r) return;
    r->hist_len = 0;
    if (!r->cfg.ngram_on || !ids || n <= 0) return;
    runner_ensure_hist_cap(r, n + 64);
    if (r->hist && r->hist_cap >= n) {
        memcpy(r->hist, ids, sizeof(int32_t) * (size_t)n);
        r->hist_len = n;
    }
}

void lfm_gen_runner_push_hist(lfm_gen_runner *r, const int32_t *ids, int n) {
    if (!r || !r->cfg.ngram_on || !ids || n <= 0) return;
    runner_ensure_hist_cap(r, r->hist_len + n);
    if (r->hist && r->hist_cap >= r->hist_len + n) {
        memcpy(r->hist + r->hist_len, ids, sizeof(int32_t) * (size_t)n);
        r->hist_len += n;
    }
}

void lfm_gen_runner_init(lfm_gen_runner *r, const lfm_gen_cfg *cfg) {
    if (!r) return;
    memset(r, 0, sizeof *r);
    if (cfg) r->cfg = *cfg;
    lfm_resolve_spec_windows(r->cfg.max_mtp, r->cfg.ngram_n, r->cfg.ngram_draft,
                             &r->ngram, &r->max_draft);
    if (r->cfg.ngram_on && r->cfg.init_hist && r->cfg.init_hist_len > 0) {
        lfm_gen_runner_set_hist(r, r->cfg.init_hist, r->cfg.init_hist_len);
    }
}

void lfm_gen_runner_free(lfm_gen_runner *r) {
    if (!r) return;
    free(r->hist);
    r->hist = NULL;
    r->hist_len = 0;
    r->hist_cap = 0;
}

static int runner_emit_stop(lfm_gen_runner *r, lfm_gen_stop_reason reason) {
    r->stopped = 1;
    r->stop_reason = reason;
    if (r->cfg.on_ev) {
        lfm_gen_ev ev = { .kind = LFM_GEN_EV_STOP };
        ev.u.stop.reason = reason;
        r->cfg.on_ev(r->cfg.ctx, &ev);
    }
    return 1;
}

static int runner_emit_tok(lfm_gen_runner *r, int32_t tok, int spec_src) {
    char buf[256];
    const char *piece = NULL;
    int plen = 0;
    if (r->cfg.tk && !lfm_tok_is_eos(r->cfg.tk, tok)) {
        plen = lfm_tok_decode(r->cfg.tk, tok, 0, buf, sizeof buf);
        if (plen < 0) plen = 0;
        buf[plen] = '\0';
        piece = buf;
    }
    int act = LFM_GEN_CONT;
    if (r->cfg.on_ev) {
        lfm_gen_ev ev = { .kind = LFM_GEN_EV_TOKEN };
        ev.u.tok.id = tok;
        ev.u.tok.spec_src = spec_src;
        ev.u.tok.piece = piece;
        ev.u.tok.piece_len = plen;
        ev.u.tok.gen_idx = r->gen;
        act = r->cfg.on_ev(r->cfg.ctx, &ev);
    }
    r->gen++;
    if (act == LFM_GEN_CONT && r->cfg.stop_on_eos && r->cfg.tk && lfm_tok_is_eos(r->cfg.tk, tok)) {
        return LFM_GEN_STOP_EOS_ACT;
    }
    return act;
}

int lfm_gen_runner_step(lfm_gen_runner *r) {
    if (!r || r->stopped) return 1;
    const lfm_gen_cfg *c = &r->cfg;
    if (c->abort_flag && *c->abort_flag) return runner_emit_stop(r, LFM_GEN_STOP_ABORT);
    if (c->max_tokens > 0 && r->gen >= c->max_tokens) return runner_emit_stop(r, LFM_GEN_STOP_MAX_TOKENS);

    int32_t tok;
    if (r->have_next_tok) {
        tok = r->next_tok;
        r->have_next_tok = 0;
    } else {
        if (c->pre_sample) c->pre_sample(c->ctx, c->lg, c->V);
        tok = lfm_sample(c->sp, c->lg, c->V);
    }

    int act = runner_emit_tok(r, tok, LFM_GEN_SRC_NONE);
    if (act == LFM_GEN_STOP_EOS_ACT) return runner_emit_stop(r, LFM_GEN_STOP_EOS);
    if (act == LFM_GEN_STOP_NOW)     return runner_emit_stop(r, LFM_GEN_STOP_USER);
    if (act == LFM_GEN_TURN_RESET) {
        r->have_next_tok = 0;
        return 0;
    }
    if (c->max_tokens > 0 && r->gen >= c->max_tokens) {
        return runner_emit_stop(r, LFM_GEN_STOP_MAX_TOKENS);
    }

    lfm_gen_runner_push_hist(r, &tok, 1);

    const int use_dspark = c->dspark_on && lfm_session_has_dspark(c->s);
    const int use_mtp    = c->mtp_on && lfm_session_has_mtp(c->s);
    if ((!c->ngram_on && !use_mtp && !use_dspark) || !c->spec_lg || !c->conv_snaps) {
        if (lfm_forward(c->s, &tok, 1, c->lg) != 0) return runner_emit_stop(r, LFM_GEN_STOP_FORWARD_ERR);
        return 0;
    }

    int32_t drafts[16];
    int K = 0;
    int src = LFM_GEN_SRC_NONE;
    int rem = (c->max_tokens > 0) ? (c->max_tokens - r->gen) : 16;

    if (c->ngram_on && r->hist) {
        K = lfm_prompt_lookup_draft(r->hist, r->hist_len, r->ngram, r->max_draft, drafts);
        if (K > 0) src = LFM_GEN_SRC_NGRAM;
    }
    if (K <= 0 && use_dspark) {
        int lim = c->max_mtp < rem ? c->max_mtp : rem;
        K = lfm_dspark_draft(c->s, tok, lim, drafts);
        if (K > 0) src = LFM_GEN_SRC_DSPARK;
    }
    if (K <= 0 && use_mtp) {
        int lim = c->max_mtp < rem ? c->max_mtp : rem;
        float p_min = c->mtp_p_min >= 0.0f ? c->mtp_p_min : lfm_mtp_auto_p_min(c->max_mtp);
        K = lfm_mtp_draft(c->s, tok, lim, p_min, drafts);
        if (K > 0) src = LFM_GEN_SRC_MTP;
    }
    if (K > rem) K = rem;
    if (K > 0 && c->filter_draft) K = c->filter_draft(c->ctx, drafts, K);

    if (K <= 0) {
        r->fallback_cycles++;
        if (lfm_forward(c->s, &tok, 1, c->lg) != 0) return runner_emit_stop(r, LFM_GEN_STOP_FORWARD_ERR);
        return 0;
    }

    int32_t batch[20];
    batch[0] = tok;
    for (int k = 0; k < K; k++) batch[k + 1] = drafts[k];
    int batch_n = K + 1;
    int pos_before = lfm_session_pos(c->s);

    if (lfm_forward_spec(c->s, batch, batch_n, c->spec_lg, c->conv_snaps) != 0) {
        return runner_emit_stop(r, LFM_GEN_STOP_FORWARD_ERR);
    }

    r->cycles++;
    const int is_ngram = (src == LFM_GEN_SRC_NGRAM);
    if (is_ngram) r->spec_draft += K;
    else          r->mtp_draft += K;

    int accepted = 0, rolled_back = 0;
    int stop_reason = LFM_GEN_STOP_NONE;
    const size_t conv_stride = c->conv_bytes / sizeof(float);

    for (int i = 0; i < K; i++) {
        float *cur_lg = c->spec_lg + (size_t)i * c->V;
        int32_t pred = lfm_sample(c->sp, cur_lg, c->V);
        if (pred == drafts[i]) {
            accepted++;
            if (is_ngram) r->spec_accept++;
            else          r->mtp_accept++;

            int sact = runner_emit_tok(r, pred, src);
            if (sact == LFM_GEN_STOP_EOS_ACT) {
                lfm_session_rollback(c->s, pos_before + accepted,
                                     c->conv_snaps + (size_t)(accepted - 1) * conv_stride);
                lfm_mtp_on_accept(c->s, batch, accepted);
                lfm_dspark_on_accept(c->s, accepted);
                rolled_back = 1;
                stop_reason = LFM_GEN_STOP_EOS;
                break;
            }
            if (sact == LFM_GEN_STOP_NOW || (c->max_tokens > 0 && r->gen >= c->max_tokens)) {
                if (accepted < K) {
                    lfm_session_rollback(c->s, pos_before + accepted + 1,
                                         c->conv_snaps + (size_t)accepted * conv_stride);
                    lfm_mtp_on_accept(c->s, batch, accepted + 1);
                    lfm_dspark_on_accept(c->s, accepted + 1);
                } else {
                    lfm_mtp_on_accept(c->s, batch, K + 1);
                    lfm_dspark_on_accept(c->s, K + 1);
                }
                rolled_back = 1;
                stop_reason = (sact == LFM_GEN_STOP_NOW) ? LFM_GEN_STOP_USER : LFM_GEN_STOP_MAX_TOKENS;
                break;
            }
            if (sact == LFM_GEN_BREAK_SPEC) {
                if (accepted < K) {
                    lfm_session_rollback(c->s, pos_before + accepted + 1,
                                         c->conv_snaps + (size_t)accepted * conv_stride);
                    lfm_mtp_on_accept(c->s, batch, accepted + 1);
                    lfm_dspark_on_accept(c->s, accepted + 1);
                    r->next_tok = lfm_sample(c->sp, c->spec_lg + (size_t)accepted * c->V, c->V);
                } else {
                    lfm_mtp_on_accept(c->s, batch, K + 1);
                    lfm_dspark_on_accept(c->s, K + 1);
                    r->next_tok = lfm_sample(c->sp, c->spec_lg + (size_t)K * c->V, c->V);
                }
                r->have_next_tok = 1;
                rolled_back = 1;
                break;
            }
            if (sact == LFM_GEN_TURN_RESET) {
                r->have_next_tok = 0;
                rolled_back = 1;
                break;
            }
            lfm_gen_runner_push_hist(r, &pred, 1);
        } else {
            lfm_session_rollback(c->s, pos_before + accepted + 1,
                                 c->conv_snaps + (size_t)accepted * conv_stride);
            lfm_mtp_on_accept(c->s, batch, accepted + 1);
            lfm_dspark_on_accept(c->s, accepted + 1);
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
        lfm_gen_ev sev = { .kind = LFM_GEN_EV_SPEC_ACCEPT };
        sev.u.spec.drafted = K;
        sev.u.spec.accepted = accepted;
        sev.u.spec.src = src;
        c->on_ev(c->ctx, &sev);
    }

    if (stop_reason != LFM_GEN_STOP_NONE) {
        return runner_emit_stop(r, (lfm_gen_stop_reason)stop_reason);
    }

    if (!rolled_back && accepted == K) {
        lfm_mtp_on_accept(c->s, batch, K + 1);
        lfm_dspark_on_accept(c->s, K + 1);
        r->next_tok = lfm_sample(c->sp, c->spec_lg + (size_t)K * c->V, c->V);
        r->have_next_tok = 1;
    }
    return 0;
}

int lfm_gen_runner_run(lfm_gen_runner *r) {
    if (!r) return 1;
    while (lfm_gen_runner_step(r) == 0) {}
    return r->stop_reason;
}
