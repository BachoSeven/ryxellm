#include "chat_worker_int.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void push_ev_pp_prog(chat_event_queue *q, int cur, int total, int ctx_pos, double t0) {
    push_ev_pp_prog_ex(q, cur, total, ctx_pos, t0, (double)cur, cur, 0, 0, 0, t0);
}

static void push_ev_pp_prog_chunk(chat_event_queue *q, int cur, int total, int ctx_pos, double t0,
                                  int chunk_off, int chunk_n, double chunk_t0) {
    push_ev_pp_prog_ex(q, cur, total, ctx_pos, t0, (double)cur, chunk_off, chunk_n, 0, 0, chunk_t0);
}

void chat_update_pp_calibration(chat_state *cs, int toks, int ctx_pos, double dt) {
    if (!cs || !cs->model || toks < 4 || dt <= 0.002) return;
    double measured = (double)toks / dt;
    double pred = xellm_estimate_pp_tps(cs->model, cs->engine, toks, ctx_pos);
    if (pred <= 0.0) return;
    double ratio = measured / pred;
    if (ratio < 0.05) ratio = 0.05;
    if (ratio > 20.0) ratio = 20.0;
    double w = (toks >= 64) ? 0.65 : ((double)toks / 100.0);
    if (w < 0.2) w = 0.2;
    if (cs->pp_speed_scale <= 0.0) cs->pp_speed_scale = 1.0;
    cs->pp_speed_scale = (1.0 - w) * cs->pp_speed_scale + w * ratio;
}

void chat_push_tokens(chat_state *cs, const int32_t *toks, int n) {
    if (!cs || !toks || n <= 0) return;
    XELLM_DA_RESERVE(cs->tok_hist, cs->tok_hist_cap, cs->tok_hist_len + n);
    if (cs->tok_hist && cs->tok_hist_len + n <= cs->tok_hist_cap) {
        memcpy(cs->tok_hist + cs->tok_hist_len, toks, sizeof(int32_t) * (size_t)n);
        cs->tok_hist_len += n;
    }
}

void chat_push_token(chat_state *cs, int32_t tok) {
    chat_push_tokens(cs, &tok, 1);
}

int feed_text(xellm_session *s, const xellm_tok *tk, const char *str, float *lg, xellm_sampler *sp, chat_state *cs) {
    int cap = (int)strlen(str) + 16;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (!ids) return -1;
    int n = xellm_tok_encode(tk, str, -1, 1, ids, cap);
    if (sp && n > 0) xellm_sampler_accept_many(sp, ids, n);
    if (cs && n > 0) chat_push_tokens(cs, ids, n);
    int rc = (n > 0) ? xellm_forward(s, ids, n, lg) : (n == 0 ? 0 : -1);
    free(ids);
    return rc;
}

int append_encoded_text(const xellm_tok *tk, const char *str, int32_t **ids, int *len, int *cap) {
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
    int n = xellm_tok_encode(tk, str, -1, 1, *ids + *len, *cap - *len);
    if (n < 0) return -1;
    *len += n;
    return n;
}

typedef struct {
    chat_event_queue *q;
    int off, total, chunk_n, seg_end, max_sub_chunk, prev_layer, pos_base;
    double t0, chunk_t0;
} layer_prefill_ctx;

typedef struct {
    chat_event_queue *q;
    int off, total, pos_start;
    double t0;
    int emit_pp, started;
} pp_progress_span;

static void on_layer_pp_w(void *user, int cur_layer, int n_layers) {
    layer_prefill_ctx *lp = (layer_prefill_ctx *)user;
    if (!lp || !lp->q || n_layers <= 0) return;
    if (lp->prev_layer > 0 && cur_layer <= lp->prev_layer) {
        lp->off += lp->chunk_n;
        lp->pos_base += lp->chunk_n;
        int rem = lp->seg_end - lp->off;
        if (rem < 0) rem = 0;
        lp->chunk_n = (lp->max_sub_chunk > 0 && rem > lp->max_sub_chunk) ? lp->max_sub_chunk : rem;
        lp->chunk_t0 = streamer_now();
    }
    lp->prev_layer = cur_layer;
    double exact = (double)lp->off + ((double)lp->chunk_n * (double)cur_layer) / (double)n_layers;
    int cur_i = (int)(exact + 0.5);
    if (cur_i > lp->total) cur_i = lp->total;
    push_ev_pp_prog_ex(lp->q, cur_i, lp->total, lp->pos_base, lp->t0, exact,
                       lp->off, lp->chunk_n, cur_layer, n_layers, lp->chunk_t0);
}

static int chat_prefill_ids_span(chat_turn_worker_args *w, pp_progress_span *sp,
                                 const int32_t *all_ids, int n_ids, float *lg) {
    if (n_ids <= 0) return 0;
    xellm_session *s = w->session;
    chat_event_queue *q = sp->q;
    if (w->sampler) xellm_sampler_accept_many(w->sampler, all_ids, n_ids);
    if (w->state) chat_push_tokens(w->state, all_ids, n_ids);

    int chunk_size = xellm_session_ensure_batch(s, n_ids);
    if (chunk_size < 1) chunk_size = 1;

    int rc = 0;
    for (int o = 0; o < n_ids; o += chunk_size) {
        if (w->abort_flag && *w->abort_flag) { rc = -3; break; }
        int cn = (n_ids - o < chunk_size) ? (n_ids - o) : chunk_size;
        float *cur_lg = (o + cn == n_ids) ? lg : NULL;
        int pos_before = xellm_session_pos(s);
        double chunk_t0 = streamer_now();
        if (sp->emit_pp && !sp->started) {
            push_ev_pp_prog_chunk(q, sp->off, sp->total, pos_before, sp->t0,
                                  sp->off, cn > 1 ? cn : 0, chunk_t0);
            sp->started = 1;
        }
        layer_prefill_ctx lctx = {
            q, sp->off, sp->total, cn, sp->off + cn, chunk_size, 0, pos_before, sp->t0, chunk_t0
        };
        if (sp->emit_pp && cn > 1)
            xellm_session_set_layer_cb(s, on_layer_pp_w, &lctx);
        rc = xellm_forward(s, all_ids + o, cn, cur_lg);
        xellm_session_set_layer_cb(s, NULL, NULL);
        if (rc) break;
        sp->off += cn;
        if (sp->emit_pp) push_ev_pp_prog(q, sp->off, sp->total, xellm_session_pos(s), sp->t0);
    }
    return rc;
}

static int chat_prefill_image_span(chat_turn_worker_args *w, pp_progress_span *sp,
                                   const float *embd, int nv, int gw, int gh) {
    if (nv <= 0) return 0;
    if (w->abort_flag && *w->abort_flag) return -3;
    xellm_session *s = w->session;
    chat_event_queue *q = sp->q;
    int sub_batch = xellm_session_ensure_batch(s, nv);
    if (sub_batch < 1) sub_batch = nv;
    int first_cn = (nv > sub_batch) ? sub_batch : nv;
    int pos_before = xellm_session_pos(s);
    double chunk_t0 = streamer_now();
    if (sp->emit_pp && !sp->started) {
        push_ev_pp_prog_chunk(q, sp->off, sp->total, pos_before, sp->t0,
                              sp->off, first_cn > 1 ? first_cn : 0, chunk_t0);
        sp->started = 1;
    }
    layer_prefill_ctx lctx = {
        q, sp->off, sp->total, first_cn, sp->off + nv, sub_batch, 0, pos_before, sp->t0, chunk_t0
    };
    if (sp->emit_pp && first_cn > 1)
        xellm_session_set_layer_cb(s, on_layer_pp_w, &lctx);
    int rc = xellm_session_forward_image(s, embd, nv, gw, gh);
    xellm_session_set_layer_cb(s, NULL, NULL);
    if (rc) return rc;
    sp->off += nv;
    if (sp->emit_pp) push_ev_pp_prog(q, sp->off, sp->total, xellm_session_pos(s), sp->t0);
    return 0;
}

int chat_prefill_ids(chat_turn_worker_args *w, const int32_t *all_ids, int total_toks,
                     float *lg, int emit_pp) {
    if (total_toks <= 0) return 0;
    pp_progress_span sp = {
        w->ev_queue, 0, total_toks, xellm_session_pos(w->session), streamer_now(), emit_pp, 0
    };
    int rc = chat_prefill_ids_span(w, &sp, all_ids, total_toks, lg);
    if (rc == 0 && total_toks >= 4)
        chat_update_pp_calibration(w->state, total_toks, sp.pos_start, streamer_now() - sp.t0);
    return rc;
}

int chat_prefill_texts(chat_turn_worker_args *w, const char **texts, int n_texts,
                       float *lg, int emit_pp) {
    int total_cap = 64;
    for (int i = 0; i < n_texts; i++) {
        if (texts[i]) total_cap += (int)strlen(texts[i]) + 16;
    }
    int32_t *all_ids = malloc(sizeof(int32_t) * (size_t)total_cap);
    if (!all_ids) return -1;

    int total_toks = 0;
    for (int i = 0; i < n_texts; i++) {
        if (!texts[i] || !*texts[i]) continue;
        int n = xellm_tok_encode(w->tok, texts[i], -1, 1, all_ids + total_toks, total_cap - total_toks);
        if (n > 0) total_toks += n;
    }
    int rc = chat_prefill_ids(w, all_ids, total_toks, lg, emit_pp);
    free(all_ids);
    return rc;
}

typedef struct {
    chat_event_queue *q;
    xellm_session *s;
    double t0;
    int img_idx, n_imgs, last_step;
} vision_progress_ctx;

static void on_vis_progress_w(void *user, int step, int total) {
    vision_progress_ctx *vp = (vision_progress_ctx *)user;
    if (!vp || !vp->q || total <= 0) return;
    int n_imgs = vp->n_imgs > 0 ? vp->n_imgs : 1;
    int g_total = total * n_imgs;
    int g_step = vp->img_idx * total + step;
    if (g_step > g_total) g_step = g_total;
    if (g_step < vp->last_step) return;
    if (g_step == vp->last_step && vp->img_idx > 0) return;
    vp->last_step = g_step;
    push_ev_pp_prog_ex(vp->q, g_step, g_total, xellm_session_pos(vp->s), vp->t0,
                       (double)g_step, g_step, 0, 0, -1, vp->t0);
}

void clear_staged_images(staged_image *staged, int *n_staged) {
    for (int i = 0; i < *n_staged; i++) {
        if (staged[i].is_temp && staged[i].path[0]) unlink(staged[i].path);
    }
    *n_staged = 0;
}

static int stage_loaded_image(const xellm_vision *vis, const char *path, const char *label,
                              int is_temp, const xellm_image *im, staged_image *staged,
                              int *n_staged, char *msg, size_t cap) {
    staged_image *si = &staged[*n_staged];
    snprintf(si->path, sizeof si->path, "%s", path);
    snprintf(si->label, sizeof si->label, "%.255s", label);
    si->width = im->width; si->height = im->height; si->is_temp = is_temp;
    xellm_vision_target_size(vis, im->width, im->height, &si->disp_w, &si->disp_h, &si->n_vis);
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

int stage_image_file(const xellm_vision *vis, const char *path, staged_image *staged, int *n_staged,
                     char *msg, size_t cap, xellm_image *out_im) {
    if (!vis) { snprintf(msg, cap, "[this model does not support images (no mmproj loaded)]"); return -1; }
    if (*n_staged >= 16) { snprintf(msg, cap, "[max 16 staged images reached; use /image clear]"); return -1; }
    char exp[1024];
    const char *rpath = expand_tilde_path(path, exp, sizeof exp);
    xellm_image im = { 0 };
    if (xellm_image_load_file(rpath, &im) != 0) { snprintf(msg, cap, "[failed to load image '%s']", path); return -1; }
    const char *base = strrchr(rpath, '/');
    base = base ? base + 1 : rpath;
    stage_loaded_image(vis, rpath, base, 0, &im, staged, n_staged, msg, cap);
    if (out_im) *out_im = im;
    else xellm_image_free(&im);
    return 0;
}

int stage_image_clipboard(const xellm_vision *vis, staged_image *staged, int *n_staged,
                          char *msg, size_t cap, xellm_image *out_im) {
    if (!vis) { snprintf(msg, cap, "[this model does not support images (no mmproj loaded)]"); return -1; }
    if (*n_staged >= 16) { snprintf(msg, cap, "[max 16 staged images reached; use /image clear]"); return -1; }
    xellm_image im = { 0 };
    if (xellm_image_load_clipboard(&im, msg, cap) != 0) return -1;
    static int clip_seq = 0;
    char tpath[1024];
    snprintf(tpath, sizeof tpath, "/tmp/xellm-clip-%ld-%d.ppm", (long)getpid(), ++clip_seq);
    if (xellm_image_write_ppm(&im, tpath) != 0) {
        xellm_image_free(&im);
        snprintf(msg, cap, "[failed to stage clipboard image to '%s']", tpath);
        return -1;
    }
    stage_loaded_image(vis, tpath, "clipboard", 1, &im, staged, n_staged, msg, cap);
    if (out_im) *out_im = im;
    else xellm_image_free(&im);
    return 0;
}

void format_memtree_turn_prefix(const xellm_chat_fmt *fmt, int think, const char *marker,
                                       int after_tool_resp, xellm_sbuf *out) {
    xellm_format_memtree_turn_prefix(fmt, think, marker, after_tool_resp,
                                   chat_asst_continue(fmt, think), out);
}

int worker_feed_user_prompt_and_open_asst(chat_turn_worker_args *w) {
    const char *uopen = chat_user_open(w->fmt);
    const char *asst_sfx = w->memtree ? w->fmt->turn_close : chat_user_to_asst_suffix(w->fmt, w->think);
    float *tail_lg = w->memtree ? NULL : w->logits;
    const int has_effort_msg = (w->ink_effort_update[0] != 0);
    int rc = 0;
    if (*w->n_staged > 0 && w->vision) {
        const xellm_chat_img_fmt *img_fmt = xellm_get_chat_img_fmt(w->fmt->style);
        int n_img = *w->n_staged;
        if (n_img > 16) n_img = 16;
        float *embds[16] = { 0 };
        int nvs[16] = { 0 }, gws[16] = { 0 }, ghs[16] = { 0 };
        int32_t *seg_ids[17] = { 0 };
        int seg_len[17] = { 0 }, seg_cap[17] = { 0 };

        /* Phase 1: encode all staged images under one monotonic [vis] pass. */
        vision_progress_ctx vp = { w->tty ? w->ev_queue : NULL, w->session, streamer_now(), 0, n_img, -1 };
        xellm_vision_set_progress(w->vision, w->tty ? on_vis_progress_w : NULL, &vp);
        for (int ii = 0; ii < n_img && rc == 0; ii++) {
            if (w->abort_flag && *w->abort_flag) { rc = -3; break; }
            vp.img_idx = ii;
            xellm_image im = { 0 };
            if (xellm_image_load_file(w->staged_imgs[ii].path, &im) != 0) rc = -1;
            else {
                int vrc = xellm_vision_encode(w->vision, &im, &embds[ii], &nvs[ii], &gws[ii], &ghs[ii]);
                if (vrc != 0) rc = (vrc == -3 || (w->abort_flag && *w->abort_flag)) ? -3 : -1;
            }
            xellm_image_free(&im);
        }
        xellm_vision_set_progress(w->vision, NULL, NULL);

        /* Phase 2: pre-encode all text segments so total tokens are known upfront. */
        if (rc == 0) {
            if (has_effort_msg && append_encoded_text(w->tok, w->ink_effort_update, &seg_ids[0], &seg_len[0], &seg_cap[0]) < 0) rc = -1;
            if (rc == 0 && !img_fmt->user_img_open &&
                append_encoded_text(w->tok, uopen, &seg_ids[0], &seg_len[0], &seg_cap[0]) < 0) rc = -1;
            for (int ii = 0; ii < n_img && rc == 0; ii++) {
                if (ii > 0 && img_fmt->img_close &&
                    append_encoded_text(w->tok, img_fmt->img_close, &seg_ids[ii], &seg_len[ii], &seg_cap[ii]) < 0) rc = -1;
                if (rc == 0 && img_fmt->user_img_open &&
                    append_encoded_text(w->tok, img_fmt->user_img_open, &seg_ids[ii], &seg_len[ii], &seg_cap[ii]) < 0) rc = -1;
                if (rc == 0 && img_fmt->img_open &&
                    append_encoded_text(w->tok, img_fmt->img_open, &seg_ids[ii], &seg_len[ii], &seg_cap[ii]) < 0) rc = -1;
            }
            if (rc == 0 && img_fmt->img_close &&
                append_encoded_text(w->tok, img_fmt->img_close, &seg_ids[n_img], &seg_len[n_img], &seg_cap[n_img]) < 0) rc = -1;
            if (rc == 0 && img_fmt->user_text_open &&
                append_encoded_text(w->tok, img_fmt->user_text_open, &seg_ids[n_img], &seg_len[n_img], &seg_cap[n_img]) < 0) rc = -1;
            if (rc == 0 && append_encoded_text(w->tok, w->line, &seg_ids[n_img], &seg_len[n_img], &seg_cap[n_img]) < 0) rc = -1;
            if (rc == 0 && append_encoded_text(w->tok, asst_sfx, &seg_ids[n_img], &seg_len[n_img], &seg_cap[n_img]) < 0) rc = -1;
        }

        /* Phase 3: run one unified monotonic [pp] pass across all text + image segments. */
        if (rc == 0) {
            int grand_total = seg_len[n_img];
            for (int ii = 0; ii < n_img; ii++) grand_total += seg_len[ii] + nvs[ii];
            if (grand_total > 0) {
                pp_progress_span sp = {
                    w->ev_queue, 0, grand_total, xellm_session_pos(w->session), streamer_now(), w->tty, 0
                };
                for (int ii = 0; ii < n_img && rc == 0; ii++) {
                    if (seg_len[ii] > 0) rc = chat_prefill_ids_span(w, &sp, seg_ids[ii], seg_len[ii], NULL);
                    if (rc == 0 && nvs[ii] > 0) rc = chat_prefill_image_span(w, &sp, embds[ii], nvs[ii], gws[ii], ghs[ii]);
                }
                if (rc == 0 && seg_len[n_img] > 0)
                    rc = chat_prefill_ids_span(w, &sp, seg_ids[n_img], seg_len[n_img], tail_lg);
                if (rc == 0 && grand_total >= 4)
                    chat_update_pp_calibration(w->state, grand_total, sp.pos_start, streamer_now() - sp.t0);
            }
        }
        for (int ii = 0; ii < n_img; ii++) free(embds[ii]);
        for (int ii = 0; ii <= n_img; ii++) free(seg_ids[ii]);
        clear_staged_images(w->staged_imgs, w->n_staged);
    } else {
        const char *texts[] = { w->ink_effort_update, uopen, w->line, asst_sfx };
        rc = chat_prefill_texts(w, texts + !has_effort_msg, 3 + has_effort_msg, tail_lg, w->tty);
    }
    if (rc == 0 && w->memtree) {
        int u = memtree_push_child(w->memtree);
        if (u < 0) return -1;
        memtree_set_user(w->memtree, u, w->line);
        memtree_attach_ckpt(w->memtree, u, xellm_ckpt_save(w->session), w->sampler, w->state->tok_hist_len, xellm_session_pos(w->session), 0);
        int a = memtree_push_child(w->memtree);
        if (a < 0) return -1;
        return chat_prefill_memtree_marker(w, a, 0);
    }
    return rc;
}

static int chat_prefill_memtree_turn(chat_turn_worker_args *w, const char *marker, int after_tool_resp,
                                     int think, const char *tool_prefix) {
    xellm_sbuf raw, prefix;
    xellm_sbuf_init(&raw);
    xellm_sbuf_init(&prefix);
    xellm_format_memtree_turn_only(w->fmt, marker, after_tool_resp, &raw);
    format_memtree_turn_prefix(w->fmt, think, marker, after_tool_resp, &prefix);
    if (tool_prefix) xellm_sbuf_puts(&prefix, tool_prefix);
    if (raw.len > 0) push_ev_memtree_marker(w->ev_queue, raw.data, (int)raw.len, after_tool_resp);
    const char *text = prefix.data;
    int rc = prefix.len > 0 ? chat_prefill_texts(w, &text, 1, w->logits, 0) : 0;
    xellm_sbuf_free(&raw);
    xellm_sbuf_free(&prefix);
    return rc;
}

int chat_prefill_memtree_marker(chat_turn_worker_args *w, int node, int after_tool_resp) {
    char marker[256];
    memtree_format_marker(w->memtree, node, NULL, NULL, marker, sizeof marker);
    return chat_prefill_memtree_turn(w, marker, after_tool_resp, w->think, NULL);
}

int worker_prefill_forced_rewind(chat_turn_worker_args *w, int after_tool_resp) {
    char notice[512];
    memtree_format_forced_rewind_prompt(w->memtree, xellm_session_pos(w->session), w->memtree_max_ctx, notice, sizeof notice);
    return chat_prefill_memtree_turn(w, notice, after_tool_resp, 0, memtree_forced_rewind_call_prefix(w->fmt->style));
}

int worker_run_initial_prefill(chat_turn_worker_args *w) {
    if (w->memtree) memtree_begin_user_turn(w->memtree);
    if (w->memtree && w->memtree_max_ctx > 0 && xellm_session_pos(w->session) >= w->memtree_max_ctx && memtree_cur_node(w->memtree) > 0) {
        w->forced_rewind_active = 1;
        w->deferred_user_prompt = 1;
        return worker_prefill_forced_rewind(w, 0);
    }
    return worker_feed_user_prompt_and_open_asst(w);
}
