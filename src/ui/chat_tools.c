#include "chat_worker_int.h"
#include "vendor/stb_ds.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void worker_finalize_tool_call(chat_ui_gen_ctx *gc) {
    gc->in_tool_call = 0;
    tool_call call = {0};
    const char *text = gc->tc_buf.data ? gc->tc_buf.data : "";
    int parsed = tools_parse_call(text, &call);
    if (!parsed && tools_parse_streaming(text, &call) && call.func_name && call.func_name[0]) parsed = 1;
    push_ev_tool_done(gc->worker->ev_queue, parsed, &call);
    if (parsed) {
        arrput(gc->pending, call);
        gc->n_pending = (int)arrlen(gc->pending);
    } else {
        tool_call_free(&call);
    }
    gc->tc_buf.len = 0;
    if (gc->tc_buf.data) gc->tc_buf.data[0] = 0;
}

void chat_ui_clear_pending_tools(chat_ui_gen_ctx *gc) {
    for (int i = 0; i < gc->n_pending; i++) tool_call_free(&gc->pending[i]);
    arrfree(gc->pending);
    gc->n_pending = 0;
}

static void memtree_format_tool_summary(const tool_call *tc, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = 0;
    if (!tc) return;
    size_t pos = 0;
    for (int i = 0; i < tc->n_params && pos + 8 < cap; i++) {
        const char *k = tc->params[i].name ? tc->params[i].name : "";
        const char *v = tc->params[i].value ? tc->params[i].value : "";
        size_t vlen = strlen(v);
        if (i > 0) {
            int n = snprintf(out + pos, cap - pos, ", ");
            if (n > 0) pos += (size_t)n < cap - pos ? (size_t)n : cap - pos - 1;
        }
        int n = (vlen > 48)
            ? snprintf(out + pos, cap - pos, "%s=\"%.45s...\"", k, v)
            : snprintf(out + pos, cap - pos, "%s=\"%s\"", k, v);
        if (n > 0) pos += (size_t)n < cap - pos ? (size_t)n : cap - pos - 1;
    }
}

static int tc_buf_has_close(const xellm_sbuf *tc_buf, const char *tool_close, size_t tok_len) {
    if (!tc_buf || !tc_buf->data || !tool_close || !tool_close[0]) return 0;
    size_t close_len = strlen(tool_close);
    if (tc_buf->len < close_len) return 0;
    size_t tail = tok_len + close_len;
    size_t start = (tc_buf->len > tail) ? (tc_buf->len - tail) : 0;
    return strstr(tc_buf->data + start, tool_close) != NULL;
}

static void tc_buf_append_or_reset(xellm_sbuf *tc_buf, size_t *tc_raw_sent_len,
                                   const xellm_chat_fmt *fmt, int32_t tc_start_tok,
                                   int32_t tok, const char *buf, int bl) {
    if (fmt->tool_open && fmt->tool_open[0] &&
        ((tc_start_tok >= 0 && tok == tc_start_tok) || strstr(buf, fmt->tool_open) != NULL)) {
        const char *fresh = strstr(buf, fmt->tool_open);
        tc_buf->len = 0;
        if (tc_buf->data) tc_buf->data[0] = 0;
        *tc_raw_sent_len = 0;
        if (fresh) {
            size_t offset = (size_t)(fresh - buf);
            if (bl > (int)offset) xellm_sbuf_append(tc_buf, fresh, (size_t)(bl - (int)offset));
        } else {
            xellm_sbuf_puts(tc_buf, fmt->tool_open);
        }
    } else {
        xellm_sbuf_append(tc_buf, buf, (size_t)bl);
    }
}

static void chat_ui_stream_tool_delta(chat_ui_gen_ctx *gc, int gen, int tool_ended, int force_check, spec_src_t src) {
    chat_turn_worker_args *w = gc->worker;
    double tn = streamer_now();
    if ((tool_ended && gc->tc_buf.len > gc->tc_raw_sent_len) ||
        (force_check && (tool_ended || tn - gc->t_last_tc_stream >= 0.05))) {
        const char *delta_ptr = (gc->tc_buf.data && gc->tc_buf.len > gc->tc_raw_sent_len)
                                ? (gc->tc_buf.data + gc->tc_raw_sent_len) : NULL;
        int delta_len = (gc->tc_buf.len > gc->tc_raw_sent_len) ? (int)(gc->tc_buf.len - gc->tc_raw_sent_len) : 0;
        push_ev_tool_stream(w->ev_queue, gc->tc_buf.data, (int)gc->tc_buf.len, delta_ptr, delta_len, gen + 1, src);
        gc->t_last_tc_stream = tn;
        gc->tc_raw_sent_len = gc->tc_buf.len;
    }
}

typedef struct {
    int call_index, target_node, valid;
    const char *note;
    char error[512];
} chat_tool_rewind;

static chat_tool_rewind chat_find_rewind(chat_ui_gen_ctx *gc) {
    chat_tool_rewind rewind = { .call_index = -1, .target_node = -1 };
    xellm_memtree *mt = gc->worker->memtree;
    if (!mt) return rewind;
    for (int i = 0; i < gc->n_pending; i++) {
        const tool_call *call = &gc->pending[i];
        if (!call->func_name || strcmp(call->func_name, "rewind")) continue;
        rewind.call_index = i;
        rewind.note = tool_get_param(call, "note", "");
        char summary[192];
        memtree_format_tool_summary(call, summary, sizeof summary);
        memtree_add_tool_call(mt, memtree_cur_node(mt), "rewind", summary);
        rewind.valid = memtree_validate_rewind(mt, tool_get_param(call, "target", ""),
                                               &rewind.target_node, rewind.error, sizeof rewind.error) == 0;
        break;
    }
    return rewind;
}

static int chat_apply_tool_rewind(chat_turn_worker_args *w, const chat_tool_rewind *rewind,
                                  int *pp_toks, double *pp_start) {
    const xellm_memtree_node *target = memtree_get_node(w->memtree, rewind->target_node);
    char to_path[64] = {0}, to_ckpt_name[64] = {0}, from_path[64] = {0};
    if (target) {
        snprintf(to_path, sizeof to_path, "%s", target->path_id);
        if (target->ckpt_name) snprintf(to_ckpt_name, sizeof to_ckpt_name, "%s", target->ckpt_name);
    }
    xellm_ckpt *ckpt = NULL;
    xellm_sampler sampler;
    int hist_len = 0, pos_before = xellm_session_pos(w->session);
    *pp_start = streamer_now();
    if (memtree_apply_rewind(w->memtree, rewind->target_node, rewind->note, &ckpt, &sampler, &hist_len,
                             from_path, sizeof from_path) != 0 ||
        !ckpt || xellm_ckpt_restore(w->session, ckpt) != 0) return -1;
    int pos_restored = xellm_session_pos(w->session);
    int saved_toks = pos_before > pos_restored ? pos_before - pos_restored : 0;
    *w->sampler = sampler;
    w->state->tok_hist_len = hist_len;
    int next_node = memtree_push_child(w->memtree);
    if (next_node < 0) return -1;

    char rewind_from[64] = {0};
    char *note = memtree_consume_rewind_info_alloc(w->memtree, rewind_from, sizeof rewind_from);
    char *marker = memtree_format_marker_alloc(w->memtree, next_node, rewind_from, note);
    const char *marker_text = marker ? marker : "";
    const xellm_memtree_node *next = memtree_get_node(w->memtree, next_node);
    xellm_sbuf raw;
    xellm_sbuf_init(&raw);
    xellm_format_memtree_turn_only(w->fmt, marker_text, 0, &raw);
    push_ev_memtree_rewind(w->ev_queue, from_path, to_path, to_ckpt_name,
                           next ? next->path_id : "", saved_toks, pos_restored, raw.data, (int)raw.len);

    xellm_sbuf prefix;
    xellm_sbuf_init(&prefix);
    if (w->deferred_user_prompt) xellm_format_memtree_turn_only(w->fmt, marker_text, 0, &prefix);
    else format_memtree_turn_prefix(w->fmt, w->think, marker_text, 0, &prefix);
    free(marker);
    free(note);
    xellm_sbuf_free(&raw);

    int rc = 0;
    if (prefix.len > 0) {
        const char *text = prefix.data;
        rc = chat_prefill_texts(w, &text, 1, w->deferred_user_prompt ? NULL : w->logits,
                                w->deferred_user_prompt ? 0 : w->tty);
    }
    xellm_sbuf_free(&prefix);
    if (rc == 0 && w->deferred_user_prompt) {
        rc = worker_feed_user_prompt_and_open_asst(w);
        free(w->line);
        w->line = NULL;
        w->deferred_user_prompt = 0;
    }
    *pp_toks += xellm_session_pos(w->session) - pos_restored;
    return rc;
}

static int chat_collect_tool_results(chat_ui_gen_ctx *gc, const chat_tool_rewind *rewind, char ***results) {
    chat_turn_worker_args *w = gc->worker;
    const size_t result_cap = 65536;
    for (int i = 0; i < gc->n_pending; i++) {
        if (*w->abort_flag) return -3;
        const tool_call *call = &gc->pending[i];
        char *result = malloc(result_cap);
        if (!result) return -1;
        arrput(*results, result);
        if (i == rewind->call_index) snprintf(result, result_cap, "%s", rewind->error);
        else tools_execute_ctx(&w->tools_ctx, call, result, result_cap);
        if (*w->abort_flag) return -3;
        if (w->memtree) {
            int cur_node = memtree_cur_node(w->memtree);
            if (i != rewind->call_index) {
                char summary[192];
                memtree_format_tool_summary(call, summary, sizeof summary);
                memtree_add_tool_call(w->memtree, cur_node, call->func_name, summary);
            }
            memtree_add_tool_result(w->memtree, cur_node, call->func_name, result);
        }
    }
    return 0;
}

static int chat_prefill_qwen4_results(chat_turn_worker_args *w, char **results, int count,
                                     const char *asst_start, float *logits) {
    size_t cap = asst_start ? strlen(asst_start) + 1 : 1;
    for (int i = 0; i < count; i++) cap += strlen(results[i]) + 64;
    int32_t *ids = cap <= INT_MAX ? malloc(cap * sizeof(*ids)) : NULL;
    if (!ids) return -1;

    int total = 0, rc = 0;
    for (int i = 0; rc == 0 && i < count; i++) {
        int n = xellm_encode_qwen4_tool_result(w->tok, results[i], i == 0, ids + total, (int)cap - total);
        if (n < 0) rc = -1;
        else total += n;
    }
    if (rc == 0 && asst_start) {
        int n = xellm_tok_encode(w->tok, asst_start, -1, 1, ids + total, (int)cap - total);
        if (n < 0 || n > (int)cap - total) rc = -1;
        else total += n;
    }
    if (rc == 0) rc = chat_prefill_ids(w, ids, total, logits, w->tty);
    free(ids);
    return rc;
}

static int chat_prefill_tool_results(chat_ui_gen_ctx *gc, char **results) {
    chat_turn_worker_args *w = gc->worker;
    const char *asst_start = w->memtree ? NULL : chat_asst_continue(w->fmt, w->think);
    float *logits = w->memtree ? NULL : w->logits;
    if (w->fmt->style == XELLM_CHAT_QWEN4)
        return chat_prefill_qwen4_results(w, results, gc->n_pending, asst_start, logits);

    xellm_sbuf response;
    xellm_sbuf_init(&response);
    for (int i = 0; i < gc->n_pending; i++)
        xellm_format_tool_response(&response, w->fmt, gc->pending[i].func_name, results[i], i, gc->n_pending);
    if (asst_start) xellm_sbuf_puts(&response, asst_start);
    const char *text = response.data;
    int rc = chat_prefill_texts(w, &text, 1, logits, w->tty);
    xellm_sbuf_free(&response);
    return rc;
}

static int chat_prefill_tool_continuation(chat_ui_gen_ctx *gc, int *forced_rewind) {
    chat_turn_worker_args *w = gc->worker;
    int cur_node = memtree_cur_node(w->memtree);
    const xellm_memtree_node *cur = memtree_get_node(w->memtree, cur_node);
    int pos = xellm_session_pos(w->session);
    memtree_attach_ckpt(w->memtree, cur_node, xellm_ckpt_save(w->session), w->sampler,
                        w->state->tok_hist_len, pos, cur && cur->ckpt_name);
    int next_node = memtree_push_child(w->memtree);
    if (next_node < 0) return -1;
    if (w->memtree_max_ctx > 0 && !gc->forced_compact_done && pos >= w->memtree_max_ctx) {
        gc->forced_compact_done = 1;
        *forced_rewind = 1;
        return worker_prefill_forced_rewind(w, 1);
    }

    return chat_prefill_memtree_marker(w, next_node, 1);
}

static void chat_publish_tool_start(chat_ui_gen_ctx *gc, const char *pre, int pre_len, int gen) {
    push_ev_tool_start(gc->worker->ev_queue, pre, pre_len, gc->tc_buf.data, (int)gc->tc_buf.len,
                       gc->tc_buf.data, (int)gc->tc_buf.len, gen);
    gc->t_last_tc_stream = streamer_now();
    gc->tc_raw_sent_len = gc->tc_buf.len;
}

void chat_ui_start_forced_rewind(chat_ui_gen_ctx *gc, int gen) {
    gc->in_tool_call = 1;
    gc->think_tail.in_think = 0;
    gc->tc_buf.len = 0;
    if (gc->tc_buf.data) gc->tc_buf.data[0] = 0;
    xellm_sbuf_puts(&gc->tc_buf, memtree_forced_rewind_call_prefix(gc->worker->fmt->style));
    chat_publish_tool_start(gc, NULL, 0, gen);
}

int chat_ui_exec_pending_tools(chat_ui_gen_ctx *gc) {
    chat_turn_worker_args *w = gc->worker;
    xellm_ckpt *pre_tool_ckpt = xellm_ckpt_save(w->session);
    xellm_sampler pre_tool_sampler = *w->sampler;
    int pre_tool_hist_len = w->state->tok_hist_len;
    chat_tool_rewind rewind = chat_find_rewind(gc);
    char **results = NULL;
    int rc, pp_toks = 0, forced_rewind = 0;
    double pp_start;

    if (rewind.valid) {
        rc = chat_apply_tool_rewind(w, &rewind, &pp_toks, &pp_start);
    } else {
        rc = chat_collect_tool_results(gc, &rewind, &results);
        if (rc == 0) push_ev_tool_prefill_begin(w->ev_queue, gc->n_pending, gc->pending, results, w->memtree != NULL);
        pp_start = streamer_now();
        int start_pos = xellm_session_pos(w->session);
        if (rc == 0) rc = chat_prefill_tool_results(gc, results);
        if (rc == 0 && w->memtree) rc = chat_prefill_tool_continuation(gc, &forced_rewind);
        pp_toks = xellm_session_pos(w->session) - start_pos;
    }

    double pp_dt = streamer_now() - pp_start;
    double pp_speed = pp_dt > 0.0 ? pp_toks / pp_dt : 0.0;
    chat_ui_clear_pending_tools(gc);
    for (ptrdiff_t i = 0; i < arrlen(results); i++) free(results[i]);
    arrfree(results);

    if (rc == -3 || *w->abort_flag) {
        xellm_ckpt_restore(w->session, pre_tool_ckpt);
        xellm_ckpt_free(pre_tool_ckpt);
        *w->sampler = pre_tool_sampler;
        w->state->tok_hist_len = pre_tool_hist_len;
        gc->aborted_mid_tool = 1;
        return XELLM_GEN_STOP_NOW;
    }
    xellm_ckpt_free(pre_tool_ckpt);
    if (rc != 0) {
        gc->tool_prefill_err = rc;
        return XELLM_GEN_STOP_NOW;
    }

    int resume_think = !forced_rewind && w->think && w->think_budget != 0 &&
                       w->fmt->style != XELLM_CHAT_INKLING2 && w->fmt->style != XELLM_CHAT_GEMMA4;
    push_ev_tool_prefill_end(w->ev_queue, resume_think, pp_toks, pp_speed, xellm_session_pos(w->session));
    chat_ui_reset_think(gc, resume_think);
    chat_ui_reset_ink(gc, !forced_rewind && w->fmt->style == XELLM_CHAT_INKLING2);
    if (forced_rewind) chat_ui_start_forced_rewind(gc, gc->runner->gen);
    xellm_gen_runner_set_hist(gc->runner, w->state->tok_hist, w->state->tok_hist_len);
    return XELLM_GEN_TURN_RESET;
}

int chat_ui_start_tool(chat_ui_gen_ctx *gc, int32_t tok, const char *buf, int bl, int gen) {
    chat_turn_worker_args *w = gc->worker;
    if (!w->has_tools || gc->in_tool_call) return 0;
    const char *tc_in_buf = (w->fmt->tool_open && w->fmt->tool_open[0]) ? strstr(buf, w->fmt->tool_open) : NULL;
    int is_tc_tok = (w->tc_start_tok >= 0 && tok == w->tc_start_tok) || tc_in_buf != NULL;
    if (is_tc_tok && gc->think_tail.in_think) {
        const char *th_close = (w->fmt->think_close && w->fmt->think_close[0]) ? strstr(buf, w->fmt->think_close) : NULL;
        if (!(th_close && tc_in_buf && th_close < tc_in_buf)) is_tc_tok = 0;
    }
    if (is_tc_tok) {
        gc->in_tool_call = 1; gc->tc_buf.len = 0;
        if (gc->tc_buf.data) gc->tc_buf.data[0] = 0;
        const char *pre_ptr = NULL; int pre_len = 0;
        if (tc_in_buf) {
            size_t offset = (size_t)(tc_in_buf - buf);
            if (offset > 0 && !gc->ink.await_content) { pre_ptr = buf; pre_len = (int)offset; }
            if (bl > (int)offset) xellm_sbuf_append(&gc->tc_buf, tc_in_buf, (size_t)(bl - (int)offset));
        } else {
            xellm_sbuf_puts(&gc->tc_buf, w->fmt->tool_open);
        }
        if (gc->ink.await_content) chat_ui_reset_ink(gc, 0);
        chat_ui_reset_think(gc, 0);
        chat_publish_tool_start(gc, pre_ptr, pre_len, gen);
        return 1;
    }
    return 0;
}

xellm_gen_action chat_ui_consume_tool_token(chat_ui_gen_ctx *gc, int32_t tok, const char *buf, int bl,
                                            int gen, int just_started, int is_eos, spec_src_t src) {
    chat_turn_worker_args *w = gc->worker;
    int append = !just_started && !is_eos;
    if (append) tc_buf_append_or_reset(&gc->tc_buf, &gc->tc_raw_sent_len, w->fmt, w->tc_start_tok, tok, buf, bl);
    int ended = is_eos || (w->tc_end_tok >= 0 && tok == w->tc_end_tok) ||
                tc_buf_has_close(&gc->tc_buf, w->fmt->tool_close, (size_t)bl);
    if (ended || append) chat_ui_stream_tool_delta(gc, gen, ended, append, src);
    if (!ended) return XELLM_GEN_CONT;
    if (src == SPEC_SRC_NONE && xellm_forward(w->session, &tok, 1, w->logits)) {
        if (*w->abort_flag) gc->aborted_mid_tool = 1;
        return XELLM_GEN_STOP_NOW;
    }
    worker_finalize_tool_call(gc);
    if (src != SPEC_SRC_NONE) return XELLM_GEN_BREAK_SPEC;
    xellm_gen_runner_set_hist(gc->runner, w->state->tok_hist, w->state->tok_hist_len);
    return XELLM_GEN_TURN_RESET;
}
