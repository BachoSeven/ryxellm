#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "ui_int.h"
#include "vendor/stb_ds.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char *dup_slice(const char *s, int len) {
    if (!s || len <= 0) return NULL;
    char *p = malloc((size_t)len + 1);
    if (p) { memcpy(p, s, (size_t)len); p[len] = 0; }
    return p;
}

void chat_ev_node_free(chat_event_node *n) {
    if (!n) return;
    free(n->text);
    free(n->text2);
    tool_call_free(&n->call);
    if (n->tools) {
        for (int i = 0; i < n->n_tools; i++) {
            tool_call_free(&n->tools[i].call);
            free(n->tools[i].resp);
        }
        free(n->tools);
    }
    free(n);
}

void chat_ev_q_init(chat_event_queue *q, int wake_fd) {
    memset(q, 0, sizeof *q);
    pthread_mutex_init(&q->mu, NULL);
    q->wake_fd = wake_fd;
}

void chat_ev_q_destroy(chat_event_queue *q) {
    pthread_mutex_lock(&q->mu);
    chat_event_node *cur = q->head;
    q->head = q->tail = NULL;
    pthread_mutex_unlock(&q->mu);
    while (cur) {
        chat_event_node *nxt = cur->next;
        chat_ev_node_free(cur);
        cur = nxt;
    }
    pthread_mutex_destroy(&q->mu);
}

static void chat_ev_q_push(chat_event_queue *q, chat_event_node *n) {
    if (!q || !n) { chat_ev_node_free(n); return; }
    n->next = NULL;
    pthread_mutex_lock(&q->mu);
    if (q->tail) q->tail->next = n;
    else q->head = n;
    q->tail = n;
    pthread_mutex_unlock(&q->mu);
    if (q->wake_fd >= 0) {
        ssize_t r = write(q->wake_fd, "E", 1);
        (void)r;
    }
}

chat_event_node *chat_ev_q_pop_all(chat_event_queue *q) {
    if (!q) return NULL;
    pthread_mutex_lock(&q->mu);
    chat_event_node *head = q->head;
    q->head = q->tail = NULL;
    pthread_mutex_unlock(&q->mu);
    return head;
}

static chat_event_node *ev_alloc(chat_event_type type) {
    chat_event_node *n = calloc(1, sizeof *n);
    if (n) n->type = type;
    return n;
}

static void ev_set_slice(char **dst, int *dlen, const char *s, int len) {
    *dst = dup_slice(s, len);
    *dlen = *dst ? len : 0;
}

#define PUSH_EV_NEW(q, type) \
    chat_event_node *n = ev_alloc(type); \
    if (!n) return

static void push_ev_pp_prog_ex(chat_event_queue *q, int cur, int total, int ctx_pos, double t0, double exact_cur,
                               int chunk_off, int chunk_n, int cur_layer, int n_layers, double chunk_t0) {
    if (!q) return;
    PUSH_EV_NEW(q, CEV_PP_PROGRESS);
    n->arg0 = cur; n->arg1 = total; n->ctx_pos = ctx_pos; n->fval0 = t0; n->fval1 = exact_cur;
    n->chunk_off = chunk_off; n->chunk_n = chunk_n;
    n->cur_layer = cur_layer; n->n_layers = n_layers; n->chunk_t0 = chunk_t0;
    chat_ev_q_push(q, n);
}

static void push_ev_pp_prog(chat_event_queue *q, int cur, int total, int ctx_pos, double t0) {
    push_ev_pp_prog_ex(q, cur, total, ctx_pos, t0, (double)cur, cur, 0, 0, 0, t0);
}

static void push_ev_pp_prog_chunk(chat_event_queue *q, int cur, int total, int ctx_pos, double t0,
                                  int chunk_off, int chunk_n, double chunk_t0) {
    push_ev_pp_prog_ex(q, cur, total, ctx_pos, t0, (double)cur, chunk_off, chunk_n, 0, 0, chunk_t0);
}

static void push_ev_gen_begin(chat_event_queue *q, int pp_toks, int ctx_pos, double t0, double t1) {
    PUSH_EV_NEW(q, CEV_GEN_BEGIN);
    n->arg0 = pp_toks; n->ctx_pos = ctx_pos; n->fval0 = t0; n->fval1 = t1;
    chat_ev_q_push(q, n);
}

static void push_ev_simple(chat_event_queue *q, chat_event_type type) {
    PUSH_EV_NEW(q, type);
    chat_ev_q_push(q, n);
}

static void push_ev_tok_text(chat_event_queue *q, const char *txt, int len, int gen,
                             int in_tc, int n_pend,
                             int sd, int sa, int md, int ma, int ctx_pos,
                             spec_src_t spec_src) {
    PUSH_EV_NEW(q, CEV_TOKEN_TEXT);
    ev_set_slice(&n->text, &n->text_len, txt, len);
    n->arg0 = gen; n->arg1 = in_tc; n->arg2 = n_pend;
    n->spec_draft = sd; n->spec_accept = sa;
    n->mtp_draft = md; n->mtp_accept = ma;
    n->ctx_pos = ctx_pos; n->spec_src = spec_src;
    chat_ev_q_push(q, n);
}

static void push_ev_stats(chat_event_queue *q, int gen, int sd, int sa, int md, int ma, int ctx_pos) {
    PUSH_EV_NEW(q, CEV_STATS_TICK);
    n->arg0 = gen;
    n->spec_draft = sd; n->spec_accept = sa;
    n->mtp_draft = md; n->mtp_accept = ma;
    n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

static void push_ev_tool_start(chat_event_queue *q, const char *pre, int pre_len,
                               const char *tc_buf, int tc_len,
                               const char *delta, int delta_len, int gen) {
    PUSH_EV_NEW(q, CEV_TOOL_START);
    n->arg0 = gen;
    ev_set_slice(&n->text, &n->text_len, tc_buf, tc_len);
    if (pre && pre_len > 0) { ev_set_slice(&n->text2, &n->text2_len, pre, pre_len); n->arg1 = 1; }
    else if (delta && delta_len > 0) { ev_set_slice(&n->text2, &n->text2_len, delta, delta_len); n->arg1 = 0; }
    chat_ev_q_push(q, n);
}

static void push_ev_tool_stream(chat_event_queue *q, const char *tc_buf, int tc_len,
                                const char *delta, int delta_len, int gen,
                                spec_src_t spec_src) {
    PUSH_EV_NEW(q, CEV_TOOL_STREAM);
    n->arg0 = gen;
    ev_set_slice(&n->text, &n->text_len, tc_buf, tc_len);
    ev_set_slice(&n->text2, &n->text2_len, delta, delta_len);
    n->spec_src = spec_src;
    chat_ev_q_push(q, n);
}

static void push_ev_ngram_match(chat_event_queue *q, int n_toks) {
    PUSH_EV_NEW(q, CEV_NGRAM_MATCH);
    n->arg0 = n_toks;
    chat_ev_q_push(q, n);
}

static void push_ev_tool_done(chat_event_queue *q, int parsed, const tool_call *tc) {
    PUSH_EV_NEW(q, CEV_TOOL_DONE);
    n->arg0 = parsed;
    if (tc) tool_call_copy(&n->call, tc);
    chat_ev_q_push(q, n);
}

static void push_ev_tool_prefill_begin(chat_event_queue *q, int n_tools,
                                       const tool_call *tcs, char **resps, int has_mt) {
    chat_event_node *n = ev_alloc(CEV_TOOL_PREFILL_BEGIN);
    if (!n) return;
    n->arg0 = has_mt ? 1 : 0;
    n->n_tools = n_tools;
    if (n_tools > 0) {
        n->tools = calloc((size_t)n_tools, sizeof(chat_event_tool_result));
        if (n->tools) {
            for (int i = 0; i < n_tools; i++) {
                tool_call_copy(&n->tools[i].call, &tcs[i]);
                n->tools[i].resp = resps[i] ? strdup(resps[i]) : NULL;
            }
        }
    }
    chat_ev_q_push(q, n);
}

static void push_ev_tool_prefill_end(chat_event_queue *q, int think, int pp_toks, double pp_speed, int ctx_pos) {
    chat_event_node *n = ev_alloc(CEV_TOOL_PREFILL_END);
    if (!n) return;
    n->arg0 = think; n->arg1 = pp_toks; n->fval0 = pp_speed; n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

static void push_ev_memtree_rewind(chat_event_queue *q, const char *from_path, const char *to_path,
                                   const char *to_ckpt_name, const char *new_path,
                                   int saved_toks, int ctx_pos,
                                   const char *raw_turn, int raw_turn_len) {
    chat_event_node *n = ev_alloc(CEV_MEMTREE_REWIND);
    if (!n) return;
    lfm_sbuf sb;
    lfm_sbuf_init(&sb);
    if (to_path && !strcmp(to_path, "0")) {
        lfm_sbuf_printf(&sb, "\xe2\x86\xba compact %s \xe2\x86\x92 0 (root)", from_path ? from_path : "");
    } else {
        lfm_sbuf_printf(&sb, "\xe2\x86\xba rewind %s \xe2\x86\x92 %s",
                        from_path ? from_path : "", to_path ? to_path : "");
        if (to_ckpt_name && *to_ckpt_name) lfm_sbuf_printf(&sb, " (%s)", to_ckpt_name);
    }
    lfm_sbuf_printf(&sb, " \xc2\xb7 branch %s", new_path ? new_path : "");
    if (saved_toks > 0) lfm_sbuf_printf(&sb, " (-%d tok saved)", saved_toks);
    n->text = sb.data; n->text_len = (int)sb.len;
    n->text2 = dup_slice(raw_turn, raw_turn_len);
    n->text2_len = n->text2 ? raw_turn_len : 0;
    n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

static void push_ev_memtree_marker(chat_event_queue *q, const char *raw_turn, int len, int emit_asst) {
    chat_event_node *n = ev_alloc(CEV_MEMTREE_MARKER);
    if (!n) return;
    n->text = dup_slice(raw_turn, len);
    n->text_len = n->text ? len : 0;
    n->arg0 = emit_asst;
    chat_ev_q_push(q, n);
}

static void push_ev_turn_done(chat_event_queue *q, turn_outcome outcome, int rc,
                              int pp_toks, int gen, int hit_eos, int ctx_pos,
                              double t0, double t1, double t2) {
    chat_event_node *n = ev_alloc(CEV_TURN_DONE);
    if (!n) return;
    n->arg0 = (int)outcome; n->arg1 = rc; n->arg2 = hit_eos;
    n->spec_draft = pp_toks; n->spec_accept = gen;
    n->ctx_pos = ctx_pos; n->fval0 = t0; n->fval1 = t1;
    (void)t2;
    chat_ev_q_push(q, n);
}

int feed_text(lfm_session *s, const lfm_tok *tk, const char *str, float *lg, lfm_sampler *sp, chat_state *cs) {
    int cap = (int)strlen(str) + 16;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (!ids) return -1;
    int n = lfm_tok_encode(tk, str, -1, 1, ids, cap);
    if (sp && n > 0) lfm_sampler_accept_many(sp, ids, n);
    if (cs && n > 0) chat_push_tokens(cs, ids, n);
    int rc = (n > 0) ? lfm_forward(s, ids, n, lg) : (n == 0 ? 0 : -1);
    free(ids);
    return rc;
}

int append_encoded_text(const lfm_tok *tk, const char *str, int32_t **ids, int *len, int *cap) {
    if (!str || !*str) return 0;
    int need = (int)strlen(str) + 16;
    if (*len + need > *cap) {
        int ncap = *cap ? *cap * 2 : 512;
        while (ncap < *len + need) ncap *= 2;
        int32_t *nb = realloc(*ids, sizeof(int32_t) * (size_t)ncap);
        if (!nb) return -1;
        *ids = nb;
        *cap = ncap;
    }
    int n = lfm_tok_encode(tk, str, -1, 1, *ids + *len, *cap - *len);
    if (n < 0) return -1;
    *len += n;
    return n;
}

typedef struct { chat_event_queue *q; int off, total, chunk_n; double t0, chunk_t0; } layer_prefill_ctx;

static void on_layer_pp_w(void *user, int cur_layer, int n_layers) {
    layer_prefill_ctx *lp = (layer_prefill_ctx *)user;
    if (!lp || !lp->q || n_layers <= 0) return;
    double exact = (double)lp->off + ((double)lp->chunk_n * (double)cur_layer) / (double)n_layers;
    int cur_i = (int)(exact + 0.5);
    if (cur_i > lp->total) cur_i = lp->total;
    push_ev_pp_prog_ex(lp->q, cur_i, lp->total, 0, lp->t0, exact,
                       lp->off, lp->chunk_n, cur_layer, n_layers, lp->chunk_t0);
}

static int feed_ids_progress_w(lfm_session *s, const int32_t *all_ids, int total_toks,
                               float *lg, lfm_sampler *sp, chat_state *cs,
                               const volatile sig_atomic_t *abort_flag, chat_event_queue *q, int emit_pp) {
    if (total_toks <= 0) return 0;
    if (sp) lfm_sampler_accept_many(sp, all_ids, total_toks);
    if (cs && total_toks > 0) chat_push_tokens(cs, all_ids, total_toks);

    int chunk_size = lfm_session_batch(s), pos_start = lfm_session_pos(s);
    double t0 = streamer_now();
    if (emit_pp && total_toks > 0) push_ev_pp_prog(q, 0, total_toks, pos_start, t0);

    int rc = 0;
    for (int off = 0; off < total_toks; off += chunk_size) {
        if (abort_flag && *abort_flag) { rc = -3; break; }
        int cn = (total_toks - off < chunk_size) ? (total_toks - off) : chunk_size;
        float *cur_lg = (off + cn == total_toks) ? lg : NULL;
        double chunk_t0 = streamer_now();
        layer_prefill_ctx lctx = { q, off, total_toks, cn, t0, chunk_t0 };
        if (emit_pp && cn > 1) {
            lfm_session_set_layer_cb(s, on_layer_pp_w, &lctx);
            push_ev_pp_prog_chunk(q, off, total_toks, pos_start + off, t0, off, cn, chunk_t0);
        }
        rc = lfm_forward(s, all_ids + off, cn, cur_lg);
        lfm_session_set_layer_cb(s, NULL, NULL);
        if (rc) break;
        if (emit_pp) push_ev_pp_prog(q, off + cn, total_toks, lfm_session_pos(s), t0);
    }
    if (rc == 0 && total_toks >= 4) chat_update_pp_calibration(cs, total_toks, pos_start, streamer_now() - t0);
    return rc;
}

static int feed_prompt_progress_w(lfm_session *s, const lfm_tok *tk, const char **texts, int n_texts,
                                  float *lg, lfm_sampler *sp, chat_state *cs,
                                  const volatile sig_atomic_t *abort_flag,
                                  chat_event_queue *q, int emit_pp) {
    int total_cap = 64;
    for (int i = 0; i < n_texts; i++) {
        if (texts[i]) total_cap += (int)strlen(texts[i]) + 16;
    }
    int32_t *all_ids = malloc(sizeof(int32_t) * (size_t)total_cap);
    if (!all_ids) return -1;

    int total_toks = 0;
    for (int i = 0; i < n_texts; i++) {
        if (!texts[i] || !*texts[i]) continue;
        int n = lfm_tok_encode(tk, texts[i], -1, 1, all_ids + total_toks, total_cap - total_toks);
        if (n > 0) total_toks += n;
    }
    int rc = feed_ids_progress_w(s, all_ids, total_toks, lg, sp, cs, abort_flag, q, emit_pp);
    free(all_ids);
    return rc;
}

typedef struct { chat_event_queue *q; lfm_session *s; double t0; } vision_progress_ctx;

static void on_vis_progress_w(void *user, int step, int total) {
    vision_progress_ctx *vp = (vision_progress_ctx *)user;
    if (vp && vp->q) push_ev_pp_prog(vp->q, step, total, lfm_session_pos(vp->s), vp->t0);
}

static int chat_decode_tok(const lfm_tok *tk, const lfm_chat_fmt *fmt, int32_t tok, char *buf, size_t cap) {
    if (fmt && fmt->style == LFM_CHAT_INKLING2) return lfm_tok_decode(tk, tok, 0, buf, (int)cap);
    int bl = lfm_tok_decode(tk, tok, 1, buf, (int)cap);
    if (bl == 0 && fmt) {
        int rbl = lfm_tok_decode(tk, tok, 0, buf, (int)cap);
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

static int draft_hits_stop_or_tool(const lfm_tok *tk, int32_t tok, int has_tools,
                                   int in_tool_call, int32_t tc_start_tok,
                                   int32_t tc_end_tok, int32_t tc_yield_tok,
                                   const lfm_chat_fmt *fmt) {
    if (lfm_tok_is_eos(tk, tok)) return 1;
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

void clear_staged_images(staged_image *staged, int *n_staged) {
    for (int i = 0; i < *n_staged; i++) {
        if (staged[i].is_temp && staged[i].path[0]) unlink(staged[i].path);
    }
    *n_staged = 0;
}

static int stage_loaded_image(const lfm_vision *vis, const char *path, const char *label,
                              int is_temp, const lfm_image *im, staged_image *staged,
                              int *n_staged, char *msg, size_t cap) {
    staged_image *si = &staged[*n_staged];
    snprintf(si->path, sizeof si->path, "%s", path);
    snprintf(si->label, sizeof si->label, "%.255s", label);
    si->width = im->width; si->height = im->height; si->is_temp = is_temp;
    lfm_vision_target_size(vis, im->width, im->height, &si->disp_w, &si->disp_h, &si->n_vis);
    (*n_staged)++;
    snprintf(msg, cap, "[image: %s (%dx%d -> %dx%d -> %d tokens)]",
             si->label, si->width, si->height, si->disp_w, si->disp_h, si->n_vis);
    return 0;
}

static const char *expand_tilde_path(const char *path, char *buf, size_t cap) {
    if (!path || !buf || cap == 0) return path;
    if (path[0] == '~' && (path[1] == '/' || path[1] == '\0')) {
        const char *home = getenv("HOME");
        if (home && *home) { snprintf(buf, cap, "%s%s", home, path + 1); return buf; }
    }
    return path;
}

int stage_image_file(const lfm_vision *vis, const char *path, staged_image *staged, int *n_staged,
                     char *msg, size_t cap, lfm_image *out_im) {
    if (!vis) { snprintf(msg, cap, "[this model does not support images (no mmproj loaded)]"); return -1; }
    if (*n_staged >= 16) { snprintf(msg, cap, "[max 16 staged images reached; use /image clear]"); return -1; }
    char exp[1024];
    const char *rpath = expand_tilde_path(path, exp, sizeof exp);
    lfm_image im = { 0 };
    if (lfm_image_load_file(rpath, &im) != 0) { snprintf(msg, cap, "[failed to load image '%s']", path); return -1; }
    const char *base = strrchr(rpath, '/');
    base = base ? base + 1 : rpath;
    stage_loaded_image(vis, rpath, base, 0, &im, staged, n_staged, msg, cap);
    if (out_im) *out_im = im;
    else lfm_image_free(&im);
    return 0;
}

int stage_image_clipboard(const lfm_vision *vis, staged_image *staged, int *n_staged,
                          char *msg, size_t cap, lfm_image *out_im) {
    if (!vis) { snprintf(msg, cap, "[this model does not support images (no mmproj loaded)]"); return -1; }
    if (*n_staged >= 16) { snprintf(msg, cap, "[max 16 staged images reached; use /image clear]"); return -1; }
    lfm_image im = { 0 };
    if (lfm_image_load_clipboard(&im, msg, cap) != 0) return -1;
    static int clip_seq = 0;
    char tpath[1024];
    snprintf(tpath, sizeof tpath, "/tmp/lfmolith-clip-%ld-%d.ppm", (long)getpid(), ++clip_seq);
    if (lfm_image_write_ppm(&im, tpath) != 0) {
        lfm_image_free(&im);
        snprintf(msg, cap, "[failed to stage clipboard image to '%s']", tpath);
        return -1;
    }
    stage_loaded_image(vis, tpath, "clipboard", 1, &im, staged, n_staged, msg, cap);
    if (out_im) *out_im = im;
    else lfm_image_free(&im);
    return 0;
}

const char *chat_user_open(const lfm_chat_fmt *fmt) {
    if (fmt && fmt->style == LFM_CHAT_GEMMA4) return "<|turn>user\n";
    if (fmt && fmt->style == LFM_CHAT_INKLING2) return "<|message_user|><|content_text|>";
    return "<|im_start|>user\n";
}

const char *chat_asst_continue(const lfm_chat_fmt *fmt, int think) {
    if (fmt && fmt->style == LFM_CHAT_GEMMA4) return think ? fmt->think_open : NULL;
    if (fmt && fmt->style == LFM_CHAT_INKLING2) return "<|message_model|>";
    if (fmt && fmt->style == LFM_CHAT_QWEN35) {
        return think ? "<|im_start|>assistant\n<think>\n"
                     : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return think ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>";
}

const char *chat_user_to_asst_suffix(const lfm_chat_fmt *fmt, int think) {
    if (fmt && fmt->style == LFM_CHAT_GEMMA4) {
        return think ? "<turn|>\n<|turn>model\n"
                     : "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    }
    if (fmt && fmt->style == LFM_CHAT_INKLING2) return "<|end_message|><|message_model|>";
    if (fmt && fmt->style == LFM_CHAT_QWEN35) {
        return think ? "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                     : "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return think ? "<|im_end|>\n<|im_start|>assistant\n<think>"
                 : "<|im_end|>\n<|im_start|>assistant\n<think></think>";
}

static void think_tail_update(int *in_think, char *tail, int *tail_len,
                              const char *buf, int bl, const lfm_chat_fmt *fmt) {
    lfm_think_tail_state st = { *in_think, {0}, *tail_len };
    if (*tail_len > 0) memcpy(st.tail, tail, (size_t)*tail_len);
    lfm_think_tail_update(&st, buf, bl, fmt);
    *in_think = st.in_think; *tail_len = st.tail_len;
    if (st.tail_len > 0) memcpy(tail, st.tail, (size_t)st.tail_len + 1);
    else tail[0] = 0;
}

typedef struct { tool_call tc; char *raw_xml; } worker_pending_call;

static void worker_finalize_tool_call(chat_event_queue *q, lfm_sbuf *tc_buf,
                                      worker_pending_call **pending,
                                      int *n_pending, int *in_tool_call) {
    *in_tool_call = 0;
    tool_call tc = { 0 };
    const char *tcd = tc_buf->data ? tc_buf->data : "";
    int parsed = tools_parse_call(tcd, &tc);
    if (!parsed && tools_parse_streaming(tcd, &tc) && tc.func_name && tc.func_name[0]) parsed = 1;
    if (parsed) {
        worker_pending_call p = { 0 };
        tool_call_copy(&p.tc, &tc);
        p.raw_xml = strdup(tcd);
        arrput(*pending, p);
        *n_pending = (int)arrlen(*pending);
    }
    push_ev_tool_done(q, parsed, &tc);
    tool_call_free(&tc);
    tc_buf->len = 0;
    if (tc_buf->data) tc_buf->data[0] = 0;
}

static const char *think_force_close_str(const lfm_chat_fmt *fmt) {
    if (fmt && fmt->style == LFM_CHAT_GEMMA4) return "<channel|>";
    if (fmt && fmt->style == LFM_CHAT_INKLING2) return "<|end_message|><|message_model|><|content_text|>";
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
        *tail_len = lfm_utf8_complete(tail, rem) ? 0 : rem;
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
    if (lfm_utf8_complete(tail, *tail_len)) *tail_len = 0;
}

typedef struct { int await_content; lfm_sbuf hdr_buf; } inkling_header_state;

#define format_memtree_turn_only lfm_format_memtree_turn_only
static void format_memtree_turn_prefix(const lfm_chat_fmt *fmt, int think, const char *marker,
                                       int after_tool_resp, lfm_sbuf *out) {
    lfm_format_memtree_turn_prefix(fmt, think, marker, after_tool_resp,
                                   chat_asst_continue(fmt, think), out);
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

static void memtree_record_tok_text(lfm_memtree *mt, const lfm_chat_fmt *fmt,
                                    const char *buf, int bl,
                                    int prev_in_think, int now_in_think) {
    if (!mt || !buf || bl <= 0) return;
    int cur = memtree_cur_node(mt);
    if (cur < 0) return;
    const char *tags[4] = {
        fmt ? fmt->think_open : NULL, fmt ? fmt->think_close : NULL,
        (fmt && fmt->style == LFM_CHAT_INKLING2) ? "<|content_thinking|>" : NULL,
        (fmt && fmt->style == LFM_CHAT_INKLING2) ? "<|content_text|>" : NULL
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

static void worker_emit_raw_text(chat_turn_worker_args *w, const char *buf, int bl,
                                 int gen, int in_tool_call, int n_pending, int ctx_pos,
                                 int *w_in_think, char *think_tail, int *think_tail_len,
                                 int *think_toks, int *think_budget_wait,
                                 char *think_utf8_tail, int *think_utf8_tail_len,
                                 int *force_close_now, spec_src_t spec_src) {
    if (bl <= 0) return;
    int prev_in_think = *w_in_think;
    think_tail_update(w_in_think, think_tail, think_tail_len, buf, bl, w->fmt);
    if (!prev_in_think && *w_in_think) {
        *think_toks = 0; *think_budget_wait = 0; *think_utf8_tail_len = 0;
    } else if (prev_in_think && *w_in_think) {
        (*think_toks)++;
        think_utf8_tail_push(think_utf8_tail, think_utf8_tail_len, buf, bl);
    } else if (prev_in_think && !*w_in_think) {
        *think_toks = 0; *think_budget_wait = 0; *think_utf8_tail_len = 0;
    }
    if (w->memtree && !in_tool_call) memtree_record_tok_text(w->memtree, w->fmt, buf, bl, prev_in_think, *w_in_think);
    if (force_close_now && *w_in_think && w->think_budget >= 0 && *think_toks >= w->think_budget) {
        if (lfm_utf8_complete(think_utf8_tail, *think_utf8_tail_len) || *think_budget_wait >= 3) *force_close_now = 1;
        else (*think_budget_wait)++;
    }
    push_ev_tok_text(w->ev_queue, buf, bl, gen, in_tool_call, n_pending,
                     w->spec_draft, w->spec_accept, w->mtp_draft, w->mtp_accept, ctx_pos, spec_src);
}

static void worker_emit_text_tok(chat_turn_worker_args *w, const char *buf, int bl,
                                 int gen, int in_tool_call, int n_pending, int ctx_pos,
                                 int *w_in_think, char *think_tail, int *think_tail_len,
                                 int *think_toks, int *think_budget_wait,
                                 char *think_utf8_tail, int *think_utf8_tail_len,
                                 int *force_close_now, inkling_header_state *ink, spec_src_t spec_src) {
    if (bl <= 0) return;
    if (w->fmt->style != LFM_CHAT_INKLING2 || !ink) {
        worker_emit_raw_text(w, buf, bl, gen, in_tool_call, n_pending, ctx_pos,
                             w_in_think, think_tail, think_tail_len, think_toks, think_budget_wait,
                             think_utf8_tail, think_utf8_tail_len, force_close_now, spec_src);
        return;
    }
    if (ink->await_content) {
        lfm_sbuf_append(&ink->hdr_buf, buf, (size_t)bl);
        const char *h = ink->hdr_buf.data ? ink->hdr_buf.data : "";
        if (strstr(h, "<|content_thinking|>") != NULL || strstr(h, "<|content_text|>") != NULL ||
            ink->hdr_buf.len >= 128 || memchr(buf, ' ', (size_t)bl) != NULL || memchr(buf, '\n', (size_t)bl) != NULL) {
            ink->await_content = 0;
            worker_emit_raw_text(w, h, (int)ink->hdr_buf.len, gen, in_tool_call, n_pending, ctx_pos,
                                 w_in_think, think_tail, think_tail_len, think_toks, think_budget_wait,
                                 think_utf8_tail, think_utf8_tail_len, force_close_now, spec_src);
            ink->hdr_buf.len = 0;
            if (ink->hdr_buf.data) ink->hdr_buf.data[0] = 0;
        }
        return;
    }
    const char *mm = strstr(buf, "<|message_model|>");
    if (mm != NULL) {
        int pre_len = (int)(mm + 17 - buf);
        worker_emit_raw_text(w, buf, pre_len, gen, in_tool_call, n_pending, ctx_pos,
                             w_in_think, think_tail, think_tail_len, think_toks, think_budget_wait,
                             think_utf8_tail, think_utf8_tail_len, force_close_now, spec_src);
        if (!*w_in_think) {
            ink->await_content = 1;
            ink->hdr_buf.len = 0;
            if (ink->hdr_buf.data) ink->hdr_buf.data[0] = 0;
            int rest = bl - pre_len;
            if (rest > 0) {
                worker_emit_text_tok(w, buf + pre_len, rest, gen, in_tool_call, n_pending, ctx_pos,
                                     w_in_think, think_tail, think_tail_len, think_toks, think_budget_wait,
                                     think_utf8_tail, think_utf8_tail_len, force_close_now, ink, spec_src);
            }
        }
        return;
    }
    worker_emit_raw_text(w, buf, bl, gen, in_tool_call, n_pending, ctx_pos,
                         w_in_think, think_tail, think_tail_len, think_toks, think_budget_wait,
                         think_utf8_tail, think_utf8_tail_len, force_close_now, spec_src);
}

static int worker_prefill_forced_rewind(chat_turn_worker_args *w, int after_tool_resp, int *out_pp_toks);

static int worker_feed_user_prompt_and_open_asst(chat_turn_worker_args *w) {
    const char *uopen = chat_user_open(w->fmt);
    const char *asst_sfx = w->memtree ? w->fmt->turn_close : chat_user_to_asst_suffix(w->fmt, w->think);
    float *tail_lg = w->memtree ? NULL : w->logits;
    const int has_effort_msg = (w->ink_effort_update[0] != 0);
    int rc = 0;
    if (*w->n_staged > 0 && w->vision) {
        if (has_effort_msg) rc = feed_text(w->session, w->tok, w->ink_effort_update, NULL, w->sampler, w->state);
        if (rc == 0) rc = feed_text(w->session, w->tok, uopen, NULL, w->sampler, w->state);
        int32_t vs_tok = -1, ve_tok = -1;
        lfm_tok_encode(w->tok, "<|vision_start|>", 16, 1, &vs_tok, 1);
        lfm_tok_encode(w->tok, "<|vision_end|>", 14, 1, &ve_tok, 1);
        for (int ii = 0; ii < *w->n_staged && rc == 0; ii++) {
            if (*w->abort_flag) { rc = -3; break; }
            lfm_image im = { 0 };
            float *embd = NULL;
            int nv = 0;
            vision_progress_ctx vp = { w->tty ? w->ev_queue : NULL, w->session, streamer_now() };
            lfm_vision_set_progress(w->vision, w->tty ? on_vis_progress_w : NULL, &vp);
            if (lfm_image_load_file(w->staged_imgs[ii].path, &im) != 0) rc = -1;
            else {
                int vrc = lfm_vision_encode(w->vision, &im, &embd, &nv, NULL, NULL);
                if (vrc != 0) rc = (vrc == -3 || *w->abort_flag) ? -3 : -1;
            }
            lfm_vision_set_progress(w->vision, NULL, NULL);
            lfm_image_free(&im);
            if (rc != 0) { free(embd); break; }
            if (vs_tok >= 0) {
                lfm_sampler_accept(w->sampler, vs_tok); chat_push_token(w->state, vs_tok);
                rc = lfm_forward(w->session, &vs_tok, 1, NULL);
            }
            if (rc == 0 && nv > 0) {
                const int E = w->model->cfg.n_embd, chunk_size = lfm_session_batch(w->session);
                double t_ep = streamer_now();
                if (w->tty) push_ev_pp_prog(w->ev_queue, 0, nv, lfm_session_pos(w->session), t_ep);
                for (int off = 0; off < nv; off += chunk_size) {
                    if (*w->abort_flag) { rc = -3; break; }
                    int cn = (nv - off < chunk_size) ? (nv - off) : chunk_size;
                    rc = lfm_forward_embd(w->session, embd + (size_t)off * E, cn, NULL);
                    if (rc) break;
                    if (w->tty) push_ev_pp_prog(w->ev_queue, off + cn, nv, lfm_session_pos(w->session), t_ep);
                }
            }
            if (rc == 0 && ve_tok >= 0) {
                lfm_sampler_accept(w->sampler, ve_tok); chat_push_token(w->state, ve_tok);
                rc = lfm_forward(w->session, &ve_tok, 1, NULL);
            }
            free(embd);
        }
        if (rc == 0) {
            const char *tail_texts[2] = { w->line, asst_sfx };
            rc = feed_prompt_progress_w(w->session, w->tok, tail_texts, 2, tail_lg, w->sampler, w->state, w->abort_flag, w->ev_queue, w->tty);
        }
        clear_staged_images(w->staged_imgs, w->n_staged);
    } else if (has_effort_msg) {
        const char *p_texts[4] = { w->ink_effort_update, uopen, w->line, asst_sfx };
        rc = feed_prompt_progress_w(w->session, w->tok, p_texts, 4, tail_lg, w->sampler, w->state, w->abort_flag, w->ev_queue, w->tty);
    } else {
        const char *p_texts[3] = { uopen, w->line, asst_sfx };
        rc = feed_prompt_progress_w(w->session, w->tok, p_texts, 3, tail_lg, w->sampler, w->state, w->abort_flag, w->ev_queue, w->tty);
    }
    if (rc == 0 && w->memtree) {
        int u = memtree_push_child(w->memtree);
        if (u < 0) return -1;
        memtree_set_user(w->memtree, u, w->line);
        memtree_attach_ckpt(w->memtree, u, lfm_ckpt_save(w->session), w->sampler, w->state->tok_hist_len, lfm_session_pos(w->session), 0);
        int a = memtree_push_child(w->memtree);
        if (a < 0) return -1;
        char marker[256];
        memtree_format_marker(w->memtree, a, NULL, NULL, marker, sizeof marker);
        lfm_sbuf pfx, raw_mt;
        lfm_sbuf_init(&pfx); lfm_sbuf_init(&raw_mt);
        format_memtree_turn_only(w->fmt, marker, 0, &raw_mt);
        format_memtree_turn_prefix(w->fmt, w->think, marker, 0, &pfx);
        if (raw_mt.len > 0) push_ev_memtree_marker(w->ev_queue, raw_mt.data, (int)raw_mt.len, 0);
        if (pfx.len > 0) {
            const char *seg = pfx.data;
            rc = feed_prompt_progress_w(w->session, w->tok, &seg, 1, w->logits, w->sampler, w->state, w->abort_flag, w->ev_queue, 0);
        }
        lfm_sbuf_free(&raw_mt); lfm_sbuf_free(&pfx);
    }
    return rc;
}

static int worker_prefill_forced_rewind(chat_turn_worker_args *w, int after_tool_resp, int *out_pp_toks) {
    char notice[512];
    memtree_format_forced_rewind_prompt(w->memtree, lfm_session_pos(w->session), w->memtree_max_ctx, notice, sizeof notice);
    lfm_sbuf raw_mt, pfx;
    lfm_sbuf_init(&raw_mt); lfm_sbuf_init(&pfx);
    format_memtree_turn_only(w->fmt, notice, after_tool_resp, &raw_mt);
    format_memtree_turn_prefix(w->fmt, 0, notice, after_tool_resp, &pfx);
    lfm_sbuf_puts(&pfx, memtree_forced_rewind_call_prefix(w->fmt->style));
    if (raw_mt.len > 0) push_ev_memtree_marker(w->ev_queue, raw_mt.data, (int)raw_mt.len, after_tool_resp);
    int rc = 0;
    if (pfx.len > 0) {
        const char *seg = pfx.data;
        int pos0 = lfm_session_pos(w->session);
        rc = feed_prompt_progress_w(w->session, w->tok, &seg, 1, w->logits, w->sampler, w->state, w->abort_flag, w->ev_queue, 0);
        if (out_pp_toks) *out_pp_toks += lfm_session_pos(w->session) - pos0;
    }
    lfm_sbuf_free(&raw_mt); lfm_sbuf_free(&pfx);
    return rc;
}

static int worker_run_initial_prefill(chat_turn_worker_args *w) {
    if (w->memtree) memtree_begin_user_turn(w->memtree);
    if (w->memtree && w->memtree_max_ctx > 0 && lfm_session_pos(w->session) >= w->memtree_max_ctx && memtree_cur_node(w->memtree) > 0) {
        w->forced_rewind_active = 1;
        w->deferred_user_prompt = 1;
        return worker_prefill_forced_rewind(w, 0, NULL);
    }
    return worker_feed_user_prompt_and_open_asst(w);
}

static int tc_buf_has_close(const lfm_sbuf *tc_buf, const char *tool_close, size_t tok_len) {
    if (!tc_buf || !tc_buf->data || !tool_close || !tool_close[0]) return 0;
    size_t close_len = strlen(tool_close);
    if (tc_buf->len < close_len) return 0;
    size_t tail = tok_len + close_len;
    size_t start = (tc_buf->len > tail) ? (tc_buf->len - tail) : 0;
    return strstr(tc_buf->data + start, tool_close) != NULL;
}

static void tc_buf_append_or_reset(lfm_sbuf *tc_buf, size_t *tc_raw_sent_len,
                                   const lfm_chat_fmt *fmt, int32_t tc_start_tok,
                                   int32_t tok, const char *buf, int bl) {
    if (fmt->tool_open && fmt->tool_open[0] &&
        ((tc_start_tok >= 0 && tok == tc_start_tok) || strstr(buf, fmt->tool_open) != NULL)) {
        const char *fresh = strstr(buf, fmt->tool_open);
        tc_buf->len = 0;
        if (tc_buf->data) tc_buf->data[0] = 0;
        *tc_raw_sent_len = 0;
        if (fresh) {
            size_t offset = (size_t)(fresh - buf);
            if (bl > (int)offset) lfm_sbuf_append(tc_buf, fresh, (size_t)(bl - (int)offset));
        } else {
            lfm_sbuf_puts(tc_buf, fmt->tool_open);
        }
    } else {
        lfm_sbuf_append(tc_buf, buf, (size_t)bl);
    }
}

typedef struct {
    chat_turn_worker_args *worker;
    lfm_gen_runner        *runner;
    int                    vocab_size, hit_eos, in_tool_call;
    worker_pending_call *pending;
    int                    n_pending;
    lfm_sbuf               tc_buf;
    int                    w_in_think;
    char                   think_tail[64];
    int                    think_tail_len, think_toks, think_budget_wait;
    char                   think_utf8_tail[8];
    int                    think_utf8_tail_len, aborted_mid_tool, tool_prefill_err;
    inkling_header_state          ink;
    double                 t_last_tc_stream;
    size_t                 tc_raw_sent_len;
    int                    forced_compact_done, ngram_match_pushed;
} chat_ui_gen_ctx;

static void chat_ui_reset_think(chat_ui_gen_ctx *gc, int in_think) {
    gc->w_in_think = in_think; gc->think_tail_len = 0; gc->think_tail[0] = 0;
    gc->think_toks = 0; gc->think_budget_wait = 0; gc->think_utf8_tail_len = 0;
}

static void chat_ui_reset_ink(chat_ui_gen_ctx *gc, int await) {
    gc->ink.await_content = await; gc->ink.hdr_buf.len = 0;
    if (gc->ink.hdr_buf.data) gc->ink.hdr_buf.data[0] = 0;
}

static int chat_ui_filter_draft(void *ctx, const int32_t *drafts, int K) {
    chat_ui_gen_ctx *gc = (chat_ui_gen_ctx *)ctx;
    chat_turn_worker_args *w = gc->worker;
    if (!gc->in_tool_call && gc->n_pending > 0) return 0;
    int max_rem = w->ctx - 1 - lfm_session_pos(w->session);
    if (max_rem <= 0) return 0;
    if (K > max_rem) K = max_rem;
    for (int k = 0; k < K; k++) {
        if (draft_hits_stop_or_tool(w->tok, drafts[k], w->has_tools, gc->in_tool_call,
                                    w->tc_start_tok, w->tc_end_tok, w->tc_yield_tok, w->fmt)) {
            K = k; break;
        }
    }
    if (!gc->in_tool_call && gc->w_in_think && w->think_budget >= 0) {
        int rem = w->think_budget - gc->think_toks - 1;
        if (rem <= 0) return 0;
        if (K > rem) K = rem;
    }
    return K;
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

static int chat_ui_exec_pending_tools(chat_ui_gen_ctx *gc) {
    chat_turn_worker_args *w = gc->worker;
    lfm_ckpt *pre_tool_ck = lfm_ckpt_save(w->session);
    lfm_sampler pre_tool_sp = *w->sampler;
    int pre_tool_hist_len = w->state->tok_hist_len;
    char **pending_res = NULL;
    tool_call *pending_tcs = NULL;
    int trc = 0;

    int rw_idx = -1, rw_valid = 0, rw_target_idx = -1;
    char rw_err[512] = { 0 };
    const char *rw_note = "";
    if (w->memtree) {
        for (int pi = 0; pi < gc->n_pending; pi++) {
            if (gc->pending[pi].tc.func_name && !strcmp(gc->pending[pi].tc.func_name, "rewind")) { rw_idx = pi; break; }
        }
        if (rw_idx >= 0) {
            const char *rw_target = tool_get_param(&gc->pending[rw_idx].tc, "target", "");
            rw_note = tool_get_param(&gc->pending[rw_idx].tc, "note", "");
            int cur_node = memtree_cur_node(w->memtree);
            char sum_buf[192];
            memtree_format_tool_summary(&gc->pending[rw_idx].tc, sum_buf, sizeof sum_buf);
            memtree_add_tool_call(w->memtree, cur_node, "rewind", sum_buf);
            if (memtree_validate_rewind(w->memtree, rw_target, &rw_target_idx, rw_err, sizeof rw_err) == 0) rw_valid = 1;
        }
    }

    int total_pp_toks = 0, triggered_mid_rewind = 0;
    double t_pp_start = streamer_now();

    if (w->memtree && rw_valid) {
        const lfm_memtree_node *tn = memtree_get_node(w->memtree, rw_target_idx);
        char to_path[64] = { 0 }, to_ckpt_name[64] = { 0 }, from_path[64] = { 0 };
        if (tn) {
            snprintf(to_path, sizeof to_path, "%s", tn->path_id);
            if (tn->ckpt_name) snprintf(to_ckpt_name, sizeof to_ckpt_name, "%s", tn->ckpt_name);
        }
        lfm_ckpt *rw_ck = NULL;
        lfm_sampler rw_sp;
        int rw_hist_len = 0, pos_before_rw = lfm_session_pos(w->session);
        t_pp_start = streamer_now();

        if (memtree_apply_rewind(w->memtree, rw_target_idx, rw_note, &rw_ck, &rw_sp, &rw_hist_len,
                                 from_path, sizeof from_path) != 0 ||
            !rw_ck || lfm_ckpt_restore(w->session, rw_ck) != 0) {
            trc = -1;
        } else {
            int saved_toks = pos_before_rw - lfm_session_pos(w->session);
            if (saved_toks < 0) saved_toks = 0;
            *w->sampler = rw_sp;
            w->state->tok_hist_len = rw_hist_len;
            int next_node = memtree_push_child(w->memtree);
            if (next_node < 0) {
                trc = -1;
            } else {
                char rw_from[64] = { 0 };
                char *rw_note_alloc = memtree_consume_rewind_info_alloc(w->memtree, rw_from, sizeof rw_from);
                char *marker = memtree_format_marker_alloc(w->memtree, next_node, rw_from, rw_note_alloc);
                const lfm_memtree_node *nn = memtree_get_node(w->memtree, next_node);
                lfm_sbuf raw_mt, pfx;
                lfm_sbuf_init(&raw_mt); lfm_sbuf_init(&pfx);
                format_memtree_turn_only(w->fmt, marker ? marker : "", 0, &raw_mt);
                push_ev_memtree_rewind(w->ev_queue, from_path, to_path, to_ckpt_name,
                                       nn ? nn->path_id : "", saved_toks, lfm_session_pos(w->session),
                                       raw_mt.data, (int)raw_mt.len);
                lfm_sbuf_free(&raw_mt);
                if (w->deferred_user_prompt) format_memtree_turn_only(w->fmt, marker ? marker : "", 0, &pfx);
                else                         format_memtree_turn_prefix(w->fmt, w->think, marker ? marker : "", 0, &pfx);
                free(marker); free(rw_note_alloc);
                if (pfx.len > 0) {
                    const char *seg = pfx.data;
                    int pos_pp0 = lfm_session_pos(w->session);
                    trc = feed_prompt_progress_w(w->session, w->tok, &seg, 1, w->deferred_user_prompt ? NULL : w->logits,
                                                 w->sampler, w->state, w->abort_flag, w->ev_queue, w->tty);
                    total_pp_toks += lfm_session_pos(w->session) - pos_pp0;
                }
                lfm_sbuf_free(&pfx);
                if (trc == 0 && w->deferred_user_prompt) {
                    int pos_pp0 = lfm_session_pos(w->session);
                    trc = worker_feed_user_prompt_and_open_asst(w);
                    total_pp_toks += lfm_session_pos(w->session) - pos_pp0;
                    free(w->line); w->line = NULL;
                    w->deferred_user_prompt = 0;
                }
            }
        }
        goto finish_exec;
    }

    for (int pi = 0; pi < gc->n_pending; pi++) {
        tool_call tc_copy = { 0 };
        tool_call_copy(&tc_copy, &gc->pending[pi].tc);
        arrput(pending_tcs, tc_copy);
        if (*w->abort_flag) { arrput(pending_res, NULL); trc = -3; break; }
        char *res_buf = malloc(65536);
        arrput(pending_res, res_buf);
        if (!res_buf) { trc = -1; break; }
        if (w->memtree && pi == rw_idx && !rw_valid) {
            snprintf(res_buf, 65536, "%s", rw_err);
        } else if (tools_execute_ctx(&w->tools_ctx, &gc->pending[pi].tc, res_buf, 65536) < 0 && *w->abort_flag) {
            trc = -3; break;
        }
        if (*w->abort_flag) { trc = -3; break; }
        if (w->memtree) {
            int cur_node = memtree_cur_node(w->memtree);
            if (pi != rw_idx) {
                char sum_buf[192];
                memtree_format_tool_summary(&gc->pending[pi].tc, sum_buf, sizeof sum_buf);
                memtree_add_tool_call(w->memtree, cur_node, gc->pending[pi].tc.func_name, sum_buf);
            }
            memtree_add_tool_result(w->memtree, cur_node, gc->pending[pi].tc.func_name, res_buf);
        }
    }

    if (trc == 0) push_ev_tool_prefill_begin(w->ev_queue, gc->n_pending, pending_tcs, pending_res, w->memtree != NULL);

    t_pp_start = streamer_now();
    if (trc == 0) {
        const char *asst_start = w->memtree ? NULL : chat_asst_continue(w->fmt, w->think);
        int pos_pp0 = lfm_session_pos(w->session);
        if (w->fmt->style == LFM_CHAT_QWEN4) {
            size_t cap = asst_start ? strlen(asst_start) + 1 : 1;
            for (int pi = 0; pi < gc->n_pending; pi++) cap += strlen(pending_res[pi]) + 64;
            int32_t *ids = cap <= INT_MAX ? malloc(cap * sizeof(*ids)) : NULL;
            int total = 0;
            if (!ids) trc = -1;
            for (int pi = 0; trc == 0 && pi < gc->n_pending; pi++) {
                int n = lfm_encode_qwen4_tool_result(w->tok, pending_res[pi], pi == 0, ids + total, (int)cap - total);
                if (n < 0) trc = -1; else total += n;
            }
            if (trc == 0 && asst_start) {
                int n = lfm_tok_encode(w->tok, asst_start, -1, 1, ids + total, (int)cap - total);
                if (n < 0 || n > (int)cap - total) trc = -1; else total += n;
            }
            if (trc == 0) trc = feed_ids_progress_w(w->session, ids, total, w->memtree ? NULL : w->logits, w->sampler, w->state, w->abort_flag, w->ev_queue, w->tty);
            free(ids);
        } else {
            lfm_sbuf tr_buf;
            lfm_sbuf_init(&tr_buf);
            for (int pi = 0; pi < gc->n_pending; pi++)
                lfm_format_tool_response(&tr_buf, w->fmt, gc->pending[pi].tc.func_name, pending_res[pi], pi, gc->n_pending);
            if (asst_start) lfm_sbuf_puts(&tr_buf, asst_start);
            const char *seg = tr_buf.data;
            trc = feed_prompt_progress_w(w->session, w->tok, &seg, 1, w->memtree ? NULL : w->logits, w->sampler, w->state, w->abort_flag, w->ev_queue, w->tty);
            lfm_sbuf_free(&tr_buf);
        }
        total_pp_toks += lfm_session_pos(w->session) - pos_pp0;
    }
    if (trc == 0 && w->memtree) {
        int cur_node = memtree_cur_node(w->memtree);
        const lfm_memtree_node *cn = memtree_get_node(w->memtree, cur_node);
        memtree_attach_ckpt(w->memtree, cur_node, lfm_ckpt_save(w->session), w->sampler, w->state->tok_hist_len,
                            lfm_session_pos(w->session), (cn && cn->ckpt_name != NULL) ? 1 : 0);
        int next_node = memtree_push_child(w->memtree);
        if (next_node < 0) {
            trc = -1;
        } else if (w->memtree_max_ctx > 0 && !gc->forced_compact_done && lfm_session_pos(w->session) >= w->memtree_max_ctx) {
            gc->forced_compact_done = 1;
            triggered_mid_rewind = 1;
            trc = worker_prefill_forced_rewind(w, 1, &total_pp_toks);
        } else {
            char marker[256];
            memtree_format_marker(w->memtree, next_node, NULL, NULL, marker, sizeof marker);
            lfm_sbuf raw_mt, tr_buf;
            lfm_sbuf_init(&raw_mt); lfm_sbuf_init(&tr_buf);
            format_memtree_turn_only(w->fmt, marker, 1, &raw_mt);
            if (raw_mt.len > 0) push_ev_memtree_marker(w->ev_queue, raw_mt.data, (int)raw_mt.len, 1);
            lfm_sbuf_free(&raw_mt);
            format_memtree_turn_prefix(w->fmt, w->think, marker, 1, &tr_buf);
            if (tr_buf.len > 0) {
                const char *seg = tr_buf.data;
                int pos_pp0 = lfm_session_pos(w->session);
                trc = feed_prompt_progress_w(w->session, w->tok, &seg, 1, w->logits, w->sampler, w->state, w->abort_flag, w->ev_queue, 0);
                total_pp_toks += lfm_session_pos(w->session) - pos_pp0;
            }
            lfm_sbuf_free(&tr_buf);
        }
    }

finish_exec:;
    double pp_dt = streamer_now() - t_pp_start;
    double pp_speed = (pp_dt > 0.0) ? total_pp_toks / pp_dt : 0.0;

    for (int pi = 0; pi < (int)arrlen(pending_tcs); pi++) tool_call_free(&pending_tcs[pi]);
    arrfree(pending_tcs);
    for (int pi = 0; pi < gc->n_pending; pi++) {
        tool_call_free(&gc->pending[pi].tc);
        free(gc->pending[pi].raw_xml);
        gc->pending[pi].raw_xml = NULL;
    }
    for (int pi = 0; pi < (int)arrlen(pending_res); pi++) free(pending_res[pi]);
    arrfree(pending_res);
    arrsetlen(gc->pending, 0);
    gc->n_pending = 0;

    if (trc == -3 || *w->abort_flag) {
        lfm_ckpt_restore(w->session, pre_tool_ck); lfm_ckpt_free(pre_tool_ck);
        *w->sampler = pre_tool_sp; w->state->tok_hist_len = pre_tool_hist_len;
        gc->aborted_mid_tool = 1;
        return LFM_GEN_STOP_NOW;
    }
    lfm_ckpt_free(pre_tool_ck);
    if (trc != 0) { gc->tool_prefill_err = trc; return LFM_GEN_STOP_NOW; }

    int resume_think = (!triggered_mid_rewind && w->think && w->think_budget != 0 &&
                        w->fmt->style != LFM_CHAT_INKLING2 && w->fmt->style != LFM_CHAT_GEMMA4) ? 1 : 0;
    push_ev_tool_prefill_end(w->ev_queue, resume_think, total_pp_toks, pp_speed, lfm_session_pos(w->session));
    chat_ui_reset_think(gc, resume_think);
    chat_ui_reset_ink(gc, (!triggered_mid_rewind && w->fmt->style == LFM_CHAT_INKLING2) ? 1 : 0);
    if (triggered_mid_rewind) {
        const char *fp = memtree_forced_rewind_call_prefix(w->fmt->style);
        gc->in_tool_call = 1; gc->w_in_think = 0; gc->tc_buf.len = 0;
        if (gc->tc_buf.data) gc->tc_buf.data[0] = 0;
        lfm_sbuf_puts(&gc->tc_buf, fp);
        gc->tc_raw_sent_len = gc->tc_buf.len;
        push_ev_tool_start(w->ev_queue, NULL, 0, gc->tc_buf.data, (int)gc->tc_buf.len,
                           gc->tc_buf.data, (int)gc->tc_buf.len, gc->runner->gen);
        gc->t_last_tc_stream = streamer_now();
    }
    lfm_gen_runner_set_hist(gc->runner, w->state->tok_hist, w->state->tok_hist_len);
    return LFM_GEN_TURN_RESET;
}

static int chat_ui_gen_ev_cb(void *ctx, const lfm_gen_ev *ev) {
    chat_ui_gen_ctx *gc = (chat_ui_gen_ctx *)ctx;
    chat_turn_worker_args *w = gc->worker;

    if (ev->kind == LFM_GEN_EV_SPEC_ACCEPT) {
        w->spec_draft = gc->runner->spec_draft; w->spec_accept = gc->runner->spec_accept;
        w->mtp_draft = gc->runner->mtp_draft; w->mtp_accept = gc->runner->mtp_accept;
        gc->ngram_match_pushed = 0;
        push_ev_stats(w->ev_queue, gc->runner->gen, w->spec_draft, w->spec_accept,
                      w->mtp_draft, w->mtp_accept, lfm_session_pos(w->session));
        return LFM_GEN_CONT;
    }
    if (ev->kind == LFM_GEN_EV_STOP) {
        if (ev->u.stop.reason == LFM_GEN_STOP_FORWARD_ERR && gc->in_tool_call && *w->abort_flag) gc->aborted_mid_tool = 1;
        return LFM_GEN_CONT;
    }

    int32_t tok = ev->u.tok.id;
    int gen = ev->u.tok.gen_idx;

    if (ev->u.tok.spec_src != LFM_GEN_SRC_NONE) {
        chat_push_token(w->state, tok);
        char dbuf[256];
        int dbl = chat_decode_tok(w->tok, w->fmt, tok, dbuf, sizeof dbuf);
        if (dbl < 0) dbl = 0;
        dbuf[dbl] = 0;
        spec_src_t tok_src = (ev->u.tok.spec_src == LFM_GEN_SRC_NGRAM) ? SPEC_SRC_NGRAM : SPEC_SRC_MTP;
        if (gc->in_tool_call) {
            tc_buf_append_or_reset(&gc->tc_buf, &gc->tc_raw_sent_len, w->fmt, w->tc_start_tok, tok, dbuf, dbl);
            int tool_ended_spec = (w->tc_end_tok >= 0 && tok == w->tc_end_tok) ||
                                  tc_buf_has_close(&gc->tc_buf, w->fmt->tool_close, (size_t)dbl);
            chat_ui_stream_tool_delta(gc, gen, tool_ended_spec, 1, tok_src);
            if (tool_ended_spec) {
                worker_finalize_tool_call(w->ev_queue, &gc->tc_buf, &gc->pending, &gc->n_pending, &gc->in_tool_call);
                return LFM_GEN_BREAK_SPEC;
            }
        } else {
            if (ev->u.tok.spec_src == LFM_GEN_SRC_NGRAM && !gc->ngram_match_pushed) {
                gc->ngram_match_pushed = 1;
                push_ev_ngram_match(w->ev_queue, w->ngram);
            }
            worker_emit_text_tok(w, dbuf, dbl, gen, gc->in_tool_call, gc->n_pending, lfm_session_pos(w->session),
                                 &gc->w_in_think, gc->think_tail, &gc->think_tail_len,
                                 &gc->think_toks, &gc->think_budget_wait,
                                 gc->think_utf8_tail, &gc->think_utf8_tail_len, NULL, &gc->ink, tok_src);
        }
        return LFM_GEN_CONT;
    }

    int is_eos = lfm_tok_is_eos(w->tok, tok);
    int is_tool_yield = (w->has_tools && gc->n_pending > 0 && w->tc_yield_tok >= 0 && tok == w->tc_yield_tok);
    if ((is_eos || is_tool_yield) && !gc->in_tool_call) {
        if (is_eos && w->tty && gc->w_in_think) {
            char close_buf[32];
            snprintf(close_buf, sizeof close_buf, "%s\n", w->fmt->think_close);
            push_ev_simple(w->ev_queue, CEV_THINK_FORCE_CLOSE);
            gc->w_in_think = 0; gc->think_tail_len = 0; gc->think_tail[0] = 0;
            if (feed_text(w->session, w->tok, close_buf, w->logits, w->sampler, w->state) != 0) {
                if (*w->abort_flag) gc->aborted_mid_tool = 1; else gc->hit_eos = 1;
                return LFM_GEN_STOP_EOS_ACT;
            }
            lfm_gen_runner_set_hist(gc->runner, w->state->tok_hist, w->state->tok_hist_len);
            return LFM_GEN_TURN_RESET;
        }
        if (gc->n_pending > 0) return chat_ui_exec_pending_tools(gc);
        if (is_eos && gc->ink.await_content && gc->ink.hdr_buf.len > 0) {
            gc->ink.await_content = 0;
            worker_emit_raw_text(w, gc->ink.hdr_buf.data, (int)gc->ink.hdr_buf.len, gen, gc->in_tool_call, gc->n_pending,
                                 lfm_session_pos(w->session), &gc->w_in_think, gc->think_tail, &gc->think_tail_len,
                                 &gc->think_toks, &gc->think_budget_wait, gc->think_utf8_tail, &gc->think_utf8_tail_len,
                                 NULL, SPEC_SRC_NONE);
            gc->ink.hdr_buf.len = 0; gc->ink.hdr_buf.data[0] = 0;
        }
        gc->hit_eos = 1;
        return LFM_GEN_STOP_EOS_ACT;
    }

    char buf[256];
    int bl = chat_decode_tok(w->tok, w->fmt, tok, buf, sizeof buf);
    if (bl < 0) bl = 0;
    buf[bl] = 0;

    int just_started_tool = 0;
    if (w->has_tools && !gc->in_tool_call) {
        const char *tc_in_buf = (w->fmt->tool_open && w->fmt->tool_open[0]) ? strstr(buf, w->fmt->tool_open) : NULL;
        int is_tc_tok = (w->tc_start_tok >= 0 && tok == w->tc_start_tok) || tc_in_buf != NULL;
        if (is_tc_tok && gc->w_in_think) {
            const char *th_close = (w->fmt->think_close && w->fmt->think_close[0]) ? strstr(buf, w->fmt->think_close) : NULL;
            if (!(th_close && tc_in_buf && th_close < tc_in_buf)) is_tc_tok = 0;
        }
        if (is_tc_tok) {
            gc->in_tool_call = 1; just_started_tool = 1; gc->tc_buf.len = 0;
            if (gc->tc_buf.data) gc->tc_buf.data[0] = 0;
            const char *pre_ptr = NULL; int pre_len = 0;
            if (tc_in_buf) {
                size_t offset = (size_t)(tc_in_buf - buf);
                if (offset > 0 && !gc->ink.await_content) { pre_ptr = buf; pre_len = (int)offset; }
                if (bl > (int)offset) lfm_sbuf_append(&gc->tc_buf, tc_in_buf, (size_t)(bl - (int)offset));
            } else {
                lfm_sbuf_puts(&gc->tc_buf, w->fmt->tool_open);
            }
            if (gc->ink.await_content) chat_ui_reset_ink(gc, 0);
            chat_ui_reset_think(gc, 0);
            push_ev_tool_start(w->ev_queue, pre_ptr, pre_len, gc->tc_buf.data, (int)gc->tc_buf.len,
                               gc->tc_buf.data, (int)gc->tc_buf.len, gen);
            gc->t_last_tc_stream = streamer_now();
            gc->tc_raw_sent_len = gc->tc_buf.len;
        }
    }

    int force_close_now = 0;
    if (gc->in_tool_call) {
        if (!just_started_tool && !is_eos) {
            tc_buf_append_or_reset(&gc->tc_buf, &gc->tc_raw_sent_len, w->fmt, w->tc_start_tok, tok, buf, bl);
        }
        chat_push_token(w->state, tok);
        int tool_ended = (is_eos || (w->tc_end_tok >= 0 && tok == w->tc_end_tok) ||
                          tc_buf_has_close(&gc->tc_buf, w->fmt->tool_close, (size_t)bl));
        if (tool_ended || (!just_started_tool && !is_eos)) {
            chat_ui_stream_tool_delta(gc, gen, tool_ended, !just_started_tool && !is_eos, SPEC_SRC_NONE);
        }
        if (tool_ended) {
            if (lfm_forward(w->session, &tok, 1, w->logits)) {
                if (*w->abort_flag) gc->aborted_mid_tool = 1;
                return LFM_GEN_STOP_NOW;
            }
            worker_finalize_tool_call(w->ev_queue, &gc->tc_buf, &gc->pending, &gc->n_pending, &gc->in_tool_call);
            lfm_gen_runner_set_hist(gc->runner, w->state->tok_hist, w->state->tok_hist_len);
            return LFM_GEN_TURN_RESET;
        }
    } else {
        chat_push_token(w->state, tok);
        worker_emit_text_tok(w, buf, bl, gen, gc->in_tool_call, gc->n_pending, lfm_session_pos(w->session),
                             &gc->w_in_think, gc->think_tail, &gc->think_tail_len,
                             &gc->think_toks, &gc->think_budget_wait,
                             gc->think_utf8_tail, &gc->think_utf8_tail_len,
                             &force_close_now, &gc->ink, SPEC_SRC_NONE);
    }

    if (force_close_now) {
        if (lfm_forward(w->session, &tok, 1, w->logits)) {
            if (gc->in_tool_call && *w->abort_flag) gc->aborted_mid_tool = 1;
            return LFM_GEN_STOP_NOW;
        }
        const char *tclose = think_force_close_str(w->fmt);
        push_ev_simple(w->ev_queue, CEV_THINK_FORCE_CLOSE);
        chat_ui_reset_think(gc, 0);
        if (feed_text(w->session, w->tok, tclose, w->logits, w->sampler, w->state) != 0) return LFM_GEN_STOP_NOW;
        lfm_gen_runner_set_hist(gc->runner, w->state->tok_hist, w->state->tok_hist_len);
        return LFM_GEN_TURN_RESET;
    }
    return LFM_GEN_CONT;
}

void *chat_worker_fn(void *arg) {
    chat_turn_worker_args *w = (chat_turn_worker_args *)arg;

    sigset_t sigmask;
    sigemptyset(&sigmask);
    sigaddset(&sigmask, SIGINT);
    pthread_sigmask(SIG_BLOCK, &sigmask, NULL);

    lfm_session_set_abort(w->session, w->abort_flag);
    if (w->vision) lfm_vision_set_abort(w->vision, w->abort_flag);
    tools_set_abort(w->abort_flag);

    int pos0 = lfm_session_pos(w->session);
    w->t_start = streamer_now();
    int rc = worker_run_initial_prefill(w);
    if (!w->deferred_user_prompt || rc != 0) { free(w->line); w->line = NULL; }
    w->t_prefill_end = streamer_now();
    w->pp_toks = lfm_session_pos(w->session) - pos0;

    if (rc != 0) {
        int was_abort = (rc == -3 || *w->abort_flag);
        lfm_session_set_abort(w->session, NULL);
        if (w->vision) lfm_vision_set_abort(w->vision, NULL);
        tools_set_abort(NULL);
        lfm_ckpt_restore(w->session, w->turn_ckpt);
        lfm_ckpt_free(w->turn_ckpt); w->turn_ckpt = NULL;
        *w->sampler = w->pre_turn_sampler;
        w->state->tok_hist_len = w->pre_turn_hist_len;
        w->outcome = was_abort ? TURN_OUTCOME_ABORTED_PREFILL : TURN_OUTCOME_ERR_PREFILL;
        w->err_rc = rc;
        w->final_ctx_pos = lfm_session_pos(w->session);
        push_ev_turn_done(w->ev_queue, w->outcome, rc, w->pp_toks, 0, 0, w->final_ctx_pos, w->t_start, w->t_prefill_end, w->t_prefill_end);
        return NULL;
    }

    push_ev_gen_begin(w->ev_queue, w->pp_toks, lfm_session_pos(w->session), w->t_start, w->t_prefill_end);

    chat_ui_gen_ctx gc = {
        .worker = w, .vocab_size = w->model->cfg.n_vocab,
        .w_in_think = (w->fmt->style == LFM_CHAT_GEMMA4 || w->fmt->style == LFM_CHAT_INKLING2) ? 0 : w->think,
    };
    lfm_sbuf_init(&gc.tc_buf);
    lfm_sbuf_puts(&gc.tc_buf, "");
    gc.ink.await_content = (w->fmt->style == LFM_CHAT_INKLING2) ? 1 : 0;
    lfm_sbuf_init(&gc.ink.hdr_buf);

    if (w->forced_rewind_active) {
        const char *fp = memtree_forced_rewind_call_prefix(w->fmt->style);
        gc.in_tool_call = 1; gc.w_in_think = 0; gc.tc_buf.len = 0;
        if (gc.tc_buf.data) gc.tc_buf.data[0] = 0;
        lfm_sbuf_puts(&gc.tc_buf, fp);
        gc.tc_raw_sent_len = gc.tc_buf.len;
        push_ev_tool_start(w->ev_queue, NULL, 0, gc.tc_buf.data, (int)gc.tc_buf.len, gc.tc_buf.data, (int)gc.tc_buf.len, 0);
        gc.t_last_tc_stream = streamer_now();
        gc.forced_compact_done = 1;
        w->forced_rewind_active = 0;
    }

    lfm_gen_cfg gcfg = {
        .session = w->session, .tok = w->tok, .sampler = w->sampler, .logits = w->logits, .vocab_size = gc.vocab_size,
        .max_tokens = 0, .stop_on_eos = 0,
        .ngram_on = w->ngram_on, .ngram_n = w->ngram, .ngram_draft = w->max_draft,
        .mtp_on = w->mtp_on, .dspark_on = w->dspark_on, .max_mtp = w->max_mtp, .mtp_p_min = w->mtp_p_min,
        .spec_lg = w->spec_logits, .conv_snaps = w->conv_snaps, .conv_bytes = w->conv_bytes,
        .init_hist = w->state->tok_hist, .init_hist_len = w->state->tok_hist_len,
        .abort_flag = w->abort_flag, .filter_draft = chat_ui_filter_draft,
        .on_ev = chat_ui_gen_ev_cb, .ctx = &gc,
    };
    lfm_gen_runner runner;
    gc.runner = &runner;
    lfm_gen_runner_init(&runner, &gcfg);
    lfm_gen_runner_run(&runner);
    int gen = runner.gen, hit_eos = gc.hit_eos;
    int aborted_mid_tool = gc.aborted_mid_tool, tool_prefill_err = gc.tool_prefill_err;
    lfm_gen_runner_free(&runner);

    lfm_sbuf_free(&gc.tc_buf);
    lfm_sbuf_free(&gc.ink.hdr_buf);
    for (int pi = 0; pi < gc.n_pending; pi++) {
        tool_call_free(&gc.pending[pi].tc);
        free(gc.pending[pi].raw_xml);
    }

    lfm_session_set_abort(w->session, NULL);
    lfm_session_set_layer_cb(w->session, NULL, NULL);
    if (w->vision) lfm_vision_set_abort(w->vision, NULL);
    tools_set_abort(NULL);
    if (*w->abort_flag < 2) feed_text(w->session, w->tok, w->fmt->turn_close, NULL, w->sampler, w->state);
    if (w->memtree && hit_eos && !aborted_mid_tool && tool_prefill_err == 0) {
        int cur = memtree_cur_node(w->memtree);
        const lfm_memtree_node *cn = memtree_get_node(w->memtree, cur);
        memtree_attach_ckpt(w->memtree, cur, lfm_ckpt_save(w->session), w->sampler,
                            w->state->tok_hist_len, lfm_session_pos(w->session),
                            (cn && cn->ckpt_name != NULL) ? 1 : 0);
    }
    if (w->state->kv_cache && !aborted_mid_tool && tool_prefill_err == 0 &&
        w->state->tok_hist && w->state->tok_hist_len == lfm_session_pos(w->session)) {
        lfm_kv_cache_save_tok(w->state->kv_cache, w->session, w->tok, w->state->tok_hist, w->state->tok_hist_len);
    }
    free(w->line); w->line = NULL;
    w->t_gen_end = streamer_now();
    w->gen_toks = gen; w->hit_eos = hit_eos;
    w->final_ctx_pos = lfm_session_pos(w->session);

    if (tool_prefill_err != 0) w->outcome = TURN_OUTCOME_ERR_TOOL_PREFILL;
    else if (aborted_mid_tool || *w->abort_flag) w->outcome = TURN_OUTCOME_ABORTED_GEN;
    else w->outcome = TURN_OUTCOME_OK;

    push_ev_turn_done(w->ev_queue, w->outcome, tool_prefill_err, w->pp_toks, gen, hit_eos,
                      w->final_ctx_pos, w->t_start, w->t_prefill_end, w->t_gen_end);
    return NULL;
}
