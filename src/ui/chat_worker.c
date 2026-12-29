#define _POSIX_C_SOURCE 200809L
#include "chat_worker_int.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int chat_decode_tok(const xellm_tok *tk, const xellm_chat_fmt *fmt, int32_t tok, char *buf, size_t cap) {
    if (fmt && fmt->style == XELLM_CHAT_INKLING2) return xellm_tok_decode(tk, tok, 0, buf, (int)cap);
    int bl = xellm_tok_decode(tk, tok, 1, buf, (int)cap);
    if (bl == 0 && fmt) {
        int rbl = xellm_tok_decode(tk, tok, 0, buf, (int)cap);
        if (rbl > 0) {
            if ((fmt->think_open && fmt->think_open[0] && strcmp(buf, fmt->think_open) == 0) ||
                (fmt->think_close && fmt->think_close[0] && strcmp(buf, fmt->think_close) == 0) ||
                (fmt->tool_open && fmt->tool_open[0] && strcmp(buf, fmt->tool_open) == 0) ||
                (fmt->tool_close && fmt->tool_close[0] && strcmp(buf, fmt->tool_close) == 0)) {
                return rbl;
            }
            if (cap > 0) buf[0] = '\0';
            return 0;
        }
    }
    return bl;
}

static int draft_hits_stop_or_tool(const xellm_tok *tk, int32_t tok, int has_tools,
                                   int in_tool_call, int32_t tc_start_tok,
                                   int32_t tc_end_tok, int32_t tc_yield_tok,
                                   const xellm_chat_fmt *fmt) {
    if (xellm_tok_is_eos(tk, tok)) return 1;
    if (!has_tools) return 0;
    if (in_tool_call) {
        if (tc_end_tok >= 0 && tok == tc_end_tok) return 1;
        if (tc_end_tok < 0 && fmt && fmt->tool_close && fmt->tool_close[0]) {
            char tbuf[128];
            int bl = chat_decode_tok(tk, fmt, tok, tbuf, sizeof tbuf);
            if (bl > 0) { tbuf[bl] = 0; if (strstr(tbuf, fmt->tool_close)) return 1; }
        }
        return 0;
    }
    if ((tc_start_tok >= 0 && tok == tc_start_tok) || (tc_yield_tok >= 0 && tok == tc_yield_tok)) return 1;
    if (tc_start_tok < 0 && fmt && fmt->tool_open && fmt->tool_open[0]) {
        char tbuf[128];
        int bl = chat_decode_tok(tk, fmt, tok, tbuf, sizeof tbuf);
        if (bl > 0) {
            tbuf[bl] = 0;
            if (strstr(tbuf, fmt->tool_open) ||
                (fmt->tool_close && fmt->tool_close[0] && strstr(tbuf, fmt->tool_close))) return 1;
        }
    }
    return 0;
}

static const char *think_force_close_str(const xellm_chat_fmt *fmt) {
    if (fmt && fmt->style == XELLM_CHAT_GEMMA4) return "<channel|>";
    if (fmt && fmt->style == XELLM_CHAT_INKLING2) return "<|end_message|><|message_model|><|content_text|>";
    return "</think>\n";
}

static void think_utf8_tail_push(char *tail, int *tail_len, const char *buf, int bl) {
    if (bl <= 0) return;
    if (*tail_len == 0 && bl >= 8) {
        const char *s = buf + (bl - 4);
        int i = 0;
        while (i < 4 && ((unsigned char)s[i] & 0xC0) == 0x80) i++;
        int rem = 4 - i;
        memcpy(tail, s + i, (size_t)rem);
        *tail_len = xellm_utf8_complete(tail, rem) ? 0 : rem;
        return;
    }
    if (*tail_len + bl > 8) {
        int keep = bl >= 4 ? 4 : bl;
        memcpy(tail, buf + (bl - keep), (size_t)keep);
        *tail_len = keep;
    } else {
        memcpy(tail + *tail_len, buf, (size_t)bl);
        *tail_len += bl;
    }
    if (xellm_utf8_complete(tail, *tail_len)) *tail_len = 0;
}

static void memtree_record_tok_text(xellm_memtree *mt, const xellm_chat_fmt *fmt,
                                    const char *buf, int bl,
                                    int prev_in_think, int now_in_think) {
    if (!mt || !buf || bl <= 0) return;
    int cur = memtree_cur_node(mt);
    if (cur < 0) return;
    const char *tags[4] = {
        fmt ? fmt->think_open : NULL, fmt ? fmt->think_close : NULL,
        (fmt && fmt->style == XELLM_CHAT_INKLING2) ? "<|content_thinking|>" : NULL,
        (fmt && fmt->style == XELLM_CHAT_INKLING2) ? "<|content_text|>" : NULL
    };
    const char *p = buf;
    int rem = bl;
    while (rem > 0) {
        int matched = 0;
        for (int ti = 0; ti < 4; ti++) {
            if (!tags[ti] || !tags[ti][0]) continue;
            size_t tlen = strlen(tags[ti]);
            if ((size_t)rem >= tlen && memcmp(p, tags[ti], tlen) == 0) {
                p += tlen; rem -= (int)tlen; matched = 1; break;
            }
        }
        if (matched) continue;
        int chunk = rem;
        for (int ti = 0; ti < 4; ti++) {
            if (!tags[ti] || !tags[ti][0]) continue;
            size_t tlen = strlen(tags[ti]);
            for (int j = 1; j <= rem - (int)tlen; j++) {
                if (memcmp(p + j, tags[ti], tlen) == 0) { if (j < chunk) chunk = j; break; }
            }
        }
        if (now_in_think || (prev_in_think && !now_in_think && chunk < rem))
            memtree_append_think(mt, cur, p, (size_t)chunk);
        else if (!now_in_think)
            memtree_append_answer(mt, cur, p, (size_t)chunk);
        p += chunk;
        rem -= chunk;
    }
}

static void worker_emit_raw_text(chat_ui_gen_ctx *gc, const char *buf, int bl,
                                 int gen, int *force_close_now, spec_src_t spec_src) {
    if (bl <= 0) return;
    chat_turn_worker_args *w = gc->worker;
    int prev_in_think = gc->think_tail.in_think;
    xellm_think_tail_update(&gc->think_tail, buf, bl, w->fmt);
    int in_think = gc->think_tail.in_think;
    if (prev_in_think != in_think) {
        gc->think_toks = 0;
        gc->think_budget_wait = 0;
        gc->think_utf8_tail_len = 0;
    } else if (in_think) {
        gc->think_toks++;
        think_utf8_tail_push(gc->think_utf8_tail, &gc->think_utf8_tail_len, buf, bl);
    }
    if (w->memtree && !gc->in_tool_call)
        memtree_record_tok_text(w->memtree, w->fmt, buf, bl, prev_in_think, in_think);
    if (force_close_now && in_think && w->think_budget >= 0 && gc->think_toks >= w->think_budget) {
        if (xellm_utf8_complete(gc->think_utf8_tail, gc->think_utf8_tail_len) || gc->think_budget_wait >= 3)
            *force_close_now = 1;
        else
            gc->think_budget_wait++;
    }
    push_ev_tok_text(w->ev_queue, buf, bl, gen, gc->in_tool_call, gc->n_pending,
                     w->spec_draft, w->spec_accept, w->mtp_draft, w->mtp_accept,
                     xellm_session_pos(w->session), spec_src);
}

static void worker_emit_text_tok(chat_ui_gen_ctx *gc, const char *buf, int bl,
                                 int gen, int *force_close_now, spec_src_t spec_src) {
    if (bl <= 0) return;
    if (gc->worker->fmt->style != XELLM_CHAT_INKLING2) {
        worker_emit_raw_text(gc, buf, bl, gen, force_close_now, spec_src);
        return;
    }
    inkling_header_state *ink = &gc->ink;
    if (ink->await_content) {
        xellm_sbuf_append(&ink->hdr_buf, buf, (size_t)bl);
        const char *h = ink->hdr_buf.data ? ink->hdr_buf.data : "";
        if (strstr(h, "<|content_thinking|>") || strstr(h, "<|content_text|>") ||
            ink->hdr_buf.len >= 128 || memchr(buf, ' ', (size_t)bl) || memchr(buf, '\n', (size_t)bl)) {
            ink->await_content = 0;
            worker_emit_raw_text(gc, h, (int)ink->hdr_buf.len, gen, force_close_now, spec_src);
            chat_ui_reset_ink(gc, 0);
        }
        return;
    }
    const char *model_header = "<|message_model|>";
    const char *header = strstr(buf, model_header);
    if (header) {
        int pre_len = (int)(header + strlen(model_header) - buf);
        worker_emit_raw_text(gc, buf, pre_len, gen, force_close_now, spec_src);
        if (!gc->think_tail.in_think) {
            chat_ui_reset_ink(gc, 1);
            worker_emit_text_tok(gc, buf + pre_len, bl - pre_len, gen, force_close_now, spec_src);
        }
        return;
    }
    worker_emit_raw_text(gc, buf, bl, gen, force_close_now, spec_src);
}

void chat_ui_reset_think(chat_ui_gen_ctx *gc, int in_think) {
    xellm_think_tail_init(&gc->think_tail, in_think);
    gc->think_toks = 0; gc->think_budget_wait = 0; gc->think_utf8_tail_len = 0;
}

void chat_ui_reset_ink(chat_ui_gen_ctx *gc, int await) {
    gc->ink.await_content = await; gc->ink.hdr_buf.len = 0;
    if (gc->ink.hdr_buf.data) gc->ink.hdr_buf.data[0] = 0;
}

static int chat_ui_filter_draft(void *ctx, const int32_t *drafts, int K) {
    chat_ui_gen_ctx *gc = (chat_ui_gen_ctx *)ctx;
    chat_turn_worker_args *w = gc->worker;
    if (!gc->in_tool_call && gc->n_pending > 0) return 0;
    int max_rem = w->ctx - 1 - xellm_session_pos(w->session);
    if (max_rem <= 0) return 0;
    if (K > max_rem) K = max_rem;
    for (int k = 0; k < K; k++) {
        if (draft_hits_stop_or_tool(w->tok, drafts[k], w->has_tools, gc->in_tool_call,
                                    w->tc_start_tok, w->tc_end_tok, w->tc_yield_tok, w->fmt)) {
            K = k; break;
        }
    }
    if (!gc->in_tool_call && gc->think_tail.in_think && w->think_budget >= 0) {
        int rem = w->think_budget - gc->think_toks - 1;
        if (rem <= 0) return 0;
        if (K > rem) K = rem;
    }
    return K;
}

static void worker_warmup_progress_cb(void *user, const uint8_t *pieces, int n_pieces,
                                      size_t done_bytes, size_t total_bytes) {
    chat_turn_worker_args *w = (chat_turn_worker_args *)user;
    if (!w || !w->tty || !w->ev_queue) return;
    push_ev_warmup(w->ev_queue, pieces, n_pieces, done_bytes, total_bytes);
}

static int worker_check_and_rewarm(chat_turn_worker_args *w) {
    if (!w || !w->mem_watch || !memw_rewarm_allowed(w->mem_watch)) return 0;
    memw_status st;
    memw_result mr = memw_sample(w->mem_watch, &st);
    if (mr == MEMW_OK) return 0;

    memw_rewarm_stats ws;
    memw_rewarm(w->mem_watch, worker_warmup_progress_cb, w, &ws);
    if (mr == MEMW_LOW_HEADROOM) memw_mark_cooldown(w->mem_watch);

    char msg[160];
    char sz[32];
    memw_format_size(ws.warmed_bytes, sz, sizeof sz);
    if (ws.after.res_pct < MEMW_RESIDENT_THRESH_PCT) {
        snprintf(msg, sizeof msg, "[weights warmed: +%s in %.1fs (%d%% resident, low RAM headroom)]",
                 sz, ws.elapsed_sec, ws.after.res_pct);
    } else {
        snprintf(msg, sizeof msg, "[weights warmed: +%s in %.1fs (%d%% resident)]",
                 sz, ws.elapsed_sec, ws.after.res_pct);
    }
    push_ev_notice(w->ev_queue, msg, 1);
    return 1;
}

static int chat_ui_gen_ev_cb(void *ctx, const xellm_gen_ev *ev) {
    chat_ui_gen_ctx *gc = (chat_ui_gen_ctx *)ctx;
    chat_turn_worker_args *w = gc->worker;

    if (ev->kind == XELLM_GEN_EV_SPEC_ACCEPT) {
        w->spec_draft = gc->runner->spec_draft; w->spec_accept = gc->runner->spec_accept;
        w->mtp_draft = gc->runner->mtp_draft; w->mtp_accept = gc->runner->mtp_accept;
        gc->ngram_match_pushed = 0;
        push_ev_stats(w->ev_queue, gc->runner->gen, w->spec_draft, w->spec_accept,
                      w->mtp_draft, w->mtp_accept, xellm_session_pos(w->session));
        return XELLM_GEN_CONT;
    }
    if (ev->kind == XELLM_GEN_EV_STOP) {
        if (ev->u.stop.reason == XELLM_GEN_STOP_FORWARD_ERR && gc->in_tool_call && *w->abort_flag) gc->aborted_mid_tool = 1;
        return XELLM_GEN_CONT;
    }

    int32_t tok = ev->u.tok.id;
    int gen = ev->u.tok.gen_idx;

    if (w->mem_watch) {
        double now = streamer_now();
        int spike = 0;
        if (ev->u.tok.spec_src == XELLM_GEN_SRC_NONE) {
            if (gc->memw_tok_seen > 0 && gc->last_tok_t > 0.0) {
                spike = memw_observe_tok_ms(w->mem_watch, (now - gc->last_tok_t) * 1000.0);
            }
            gc->last_tok_t = now;
        }
        gc->memw_tok_seen++;
        if (spike || (gc->memw_tok_seen % 64) == 0) {
            if (worker_check_and_rewarm(w)) {
                gc->last_tok_t = streamer_now();
            }
        }
    }

    if (ev->u.tok.spec_src != XELLM_GEN_SRC_NONE) {
        chat_push_token(w->state, tok);
        char dbuf[256];
        int dbl = chat_decode_tok(w->tok, w->fmt, tok, dbuf, sizeof dbuf);
        if (dbl < 0) dbl = 0;
        dbuf[dbl] = 0;
        spec_src_t tok_src = (ev->u.tok.spec_src == XELLM_GEN_SRC_NGRAM) ? SPEC_SRC_NGRAM : SPEC_SRC_MTP;
        if (gc->in_tool_call) {
            return chat_ui_consume_tool_token(gc, tok, dbuf, dbl, gen, 0, 0, tok_src);
        } else {
            if (ev->u.tok.spec_src == XELLM_GEN_SRC_NGRAM && !gc->ngram_match_pushed) {
                gc->ngram_match_pushed = 1;
                push_ev_ngram_match(w->ev_queue, w->ngram);
            }
            worker_emit_text_tok(gc, dbuf, dbl, gen, NULL, tok_src);
        }
        return XELLM_GEN_CONT;
    }

    int is_eos = xellm_tok_is_eos(w->tok, tok);
    int is_tool_yield = (w->has_tools && gc->n_pending > 0 && w->tc_yield_tok >= 0 && tok == w->tc_yield_tok);
    if ((is_eos || is_tool_yield) && !gc->in_tool_call) {
        if (is_eos && w->tty && gc->think_tail.in_think) {
            char close_buf[32];
            snprintf(close_buf, sizeof close_buf, "%s\n", w->fmt->think_close);
            push_ev_simple(w->ev_queue, CEV_THINK_FORCE_CLOSE);
            xellm_think_tail_init(&gc->think_tail, 0);
            if (feed_text(w->session, w->tok, close_buf, w->logits, w->sampler, w->state) != 0) {
                if (*w->abort_flag) gc->aborted_mid_tool = 1; else gc->hit_eos = 1;
                return XELLM_GEN_STOP_EOS_ACT;
            }
            xellm_gen_runner_set_hist(gc->runner, w->state->tok_hist, w->state->tok_hist_len);
            return XELLM_GEN_TURN_RESET;
        }
        if (gc->n_pending > 0) return chat_ui_exec_pending_tools(gc);
        if (is_eos && gc->ink.await_content && gc->ink.hdr_buf.len > 0) {
            gc->ink.await_content = 0;
            worker_emit_raw_text(gc, gc->ink.hdr_buf.data, (int)gc->ink.hdr_buf.len, gen, NULL, SPEC_SRC_NONE);
            gc->ink.hdr_buf.len = 0; gc->ink.hdr_buf.data[0] = 0;
        }
        gc->hit_eos = 1;
        return XELLM_GEN_STOP_EOS_ACT;
    }

    char buf[256];
    int bl = chat_decode_tok(w->tok, w->fmt, tok, buf, sizeof buf);
    if (bl < 0) bl = 0;
    buf[bl] = 0;

    int just_started_tool = chat_ui_start_tool(gc, tok, buf, bl, gen);
    chat_push_token(w->state, tok);
    if (gc->in_tool_call)
        return chat_ui_consume_tool_token(gc, tok, buf, bl, gen, just_started_tool, is_eos, SPEC_SRC_NONE);

    int force_close_now = 0;
    worker_emit_text_tok(gc, buf, bl, gen, &force_close_now, SPEC_SRC_NONE);

    if (force_close_now) {
        if (xellm_forward(w->session, &tok, 1, w->logits)) {
            if (gc->in_tool_call && *w->abort_flag) gc->aborted_mid_tool = 1;
            return XELLM_GEN_STOP_NOW;
        }
        const char *tclose = think_force_close_str(w->fmt);
        push_ev_simple(w->ev_queue, CEV_THINK_FORCE_CLOSE);
        chat_ui_reset_think(gc, 0);
        if (feed_text(w->session, w->tok, tclose, w->logits, w->sampler, w->state) != 0) return XELLM_GEN_STOP_NOW;
        xellm_gen_runner_set_hist(gc->runner, w->state->tok_hist, w->state->tok_hist_len);
        return XELLM_GEN_TURN_RESET;
    }
    return XELLM_GEN_CONT;
}

void *chat_worker_fn(void *arg) {
    chat_turn_worker_args *w = (chat_turn_worker_args *)arg;

    sigset_t sigmask;
    sigemptyset(&sigmask);
    sigaddset(&sigmask, SIGINT);
    pthread_sigmask(SIG_BLOCK, &sigmask, NULL);

    xellm_session_set_abort(w->session, w->abort_flag);
    if (w->vision) xellm_vision_set_abort(w->vision, w->abort_flag);
    tools_set_abort(w->abort_flag);

    /* Pre-turn residency check & re-warm before prefill starts. */
    if (!*w->abort_flag) worker_check_and_rewarm(w);

    int pos0 = xellm_session_pos(w->session);
    w->t_start = streamer_now();
    int rc = worker_run_initial_prefill(w);
    if (!w->deferred_user_prompt || rc != 0) { free(w->line); w->line = NULL; }
    w->t_prefill_end = streamer_now();
    w->pp_toks = xellm_session_pos(w->session) - pos0;

    if (rc != 0) {
        int was_abort = (rc == -3 || *w->abort_flag);
        xellm_session_set_abort(w->session, NULL);
        if (w->vision) xellm_vision_set_abort(w->vision, NULL);
        tools_set_abort(NULL);
        xellm_ckpt_restore(w->session, w->turn_ckpt);
        xellm_ckpt_free(w->turn_ckpt); w->turn_ckpt = NULL;
        *w->sampler = w->pre_turn_sampler;
        w->state->tok_hist_len = w->pre_turn_hist_len;
        w->outcome = was_abort ? TURN_OUTCOME_ABORTED_PREFILL : TURN_OUTCOME_ERR_PREFILL;
        w->err_rc = rc;
        w->final_ctx_pos = xellm_session_pos(w->session);
        push_ev_turn_done(w->ev_queue, w->outcome, rc, w->pp_toks, 0, 0, w->final_ctx_pos, w->t_start, w->t_prefill_end);
        return NULL;
    }

    push_ev_gen_begin(w->ev_queue, w->pp_toks, xellm_session_pos(w->session), w->t_start, w->t_prefill_end);

    chat_ui_gen_ctx gc = {
        .worker = w,
        .think_tail.in_think = (w->fmt->style == XELLM_CHAT_GEMMA4 || w->fmt->style == XELLM_CHAT_INKLING2) ? 0 : w->think,
        .last_tok_t = streamer_now(),
    };
    if (w->mem_watch) memw_reset_watchdog(w->mem_watch);
    xellm_sbuf_init(&gc.tc_buf);
    xellm_sbuf_puts(&gc.tc_buf, "");
    gc.ink.await_content = (w->fmt->style == XELLM_CHAT_INKLING2) ? 1 : 0;
    xellm_sbuf_init(&gc.ink.hdr_buf);

    if (w->forced_rewind_active) {
        chat_ui_start_forced_rewind(&gc, 0);
        gc.forced_compact_done = 1;
        w->forced_rewind_active = 0;
    }

    xellm_gen_cfg gcfg = {
        .session = w->session, .tok = w->tok, .sampler = w->sampler, .logits = w->logits, .vocab_size = w->model->cfg.n_vocab,
        .max_tokens = 0, .stop_on_eos = 0,
        .ngram_on = w->ngram_on, .ngram_n = w->ngram, .ngram_draft = w->max_draft,
        .mtp_on = w->mtp_on, .dspark_on = w->dspark_on, .max_mtp = w->max_mtp, .mtp_p_min = w->mtp_p_min,
        .spec_lg = w->spec_logits, .conv_snaps = w->conv_snaps, .conv_bytes = w->conv_bytes,
        .init_hist = w->state->tok_hist, .init_hist_len = w->state->tok_hist_len,
        .abort_flag = w->abort_flag, .filter_draft = chat_ui_filter_draft,
        .on_ev = chat_ui_gen_ev_cb, .ctx = &gc,
    };
    xellm_gen_runner runner;
    gc.runner = &runner;
    xellm_gen_runner_init(&runner, &gcfg);
    xellm_gen_runner_run(&runner);
    int gen = runner.gen, hit_eos = gc.hit_eos;
    int aborted_mid_tool = gc.aborted_mid_tool, tool_prefill_err = gc.tool_prefill_err;
    xellm_gen_runner_free(&runner);

    xellm_sbuf_free(&gc.tc_buf);
    xellm_sbuf_free(&gc.ink.hdr_buf);
    chat_ui_clear_pending_tools(&gc);

    xellm_session_set_abort(w->session, NULL);
    xellm_session_set_layer_cb(w->session, NULL, NULL);
    if (w->vision) xellm_vision_set_abort(w->vision, NULL);
    tools_set_abort(NULL);
    if (*w->abort_flag < 2) feed_text(w->session, w->tok, w->fmt->turn_close, NULL, w->sampler, w->state);
    if (w->memtree && hit_eos && !aborted_mid_tool && tool_prefill_err == 0) {
        int cur = memtree_cur_node(w->memtree);
        const xellm_memtree_node *cn = memtree_get_node(w->memtree, cur);
        memtree_attach_ckpt(w->memtree, cur, xellm_ckpt_save(w->session), w->sampler,
                            w->state->tok_hist_len, xellm_session_pos(w->session),
                            (cn && cn->ckpt_name != NULL) ? 1 : 0);
    }
    if (w->state->kv_cache && !aborted_mid_tool && tool_prefill_err == 0 &&
        w->state->tok_hist && w->state->tok_hist_len == xellm_session_pos(w->session)) {
        xellm_kv_cache_save_tok(w->state->kv_cache, w->session, w->tok, w->state->tok_hist, w->state->tok_hist_len);
    }
    free(w->line); w->line = NULL;
    w->t_gen_end = streamer_now();
    w->gen_toks = gen; w->hit_eos = hit_eos;
    w->final_ctx_pos = xellm_session_pos(w->session);

    if (tool_prefill_err != 0) w->outcome = TURN_OUTCOME_ERR_TOOL_PREFILL;
    else if (aborted_mid_tool || *w->abort_flag) w->outcome = TURN_OUTCOME_ABORTED_GEN;
    else w->outcome = TURN_OUTCOME_OK;

    push_ev_turn_done(w->ev_queue, w->outcome, tool_prefill_err, w->pp_toks, gen, hit_eos,
                      w->final_ctx_pos, w->t_start, w->t_prefill_end);
    return NULL;
}
