#include "serve_int.h"
#include "serve_openai.h"
#include "vendor/stb_ds.h"
#include <math.h>

static int check_stop_seqs(const char *buf, size_t len, const stop_list *sl,
                           size_t *matched_pos, size_t *safe_len) {
    *matched_pos = len;
    *safe_len = len;
    if (!sl || sl->n == 0 || len == 0) return 0;

    int found = 0;
    size_t earliest = len;
    for (int i = 0; i < sl->n; i++) {
        const char *needle = sl->seqs[i];
        size_t nlen = sl->lens[i];
        if (nlen == 0 || nlen > len) continue;
        const char *hit = memmem(buf, len, needle, nlen);
        if (hit) {
            size_t pos = (size_t)(hit - buf);
            if (!found || pos < earliest) {
                earliest = pos;
                found = 1;
            }
        }
    }
    if (found) {
        *matched_pos = earliest;
        *safe_len = earliest;
        return 1;
    }

    size_t max_hold = 0;
    for (int i = 0; i < sl->n; i++) {
        const char *needle = sl->seqs[i];
        size_t nlen = sl->lens[i];
        size_t max_k = (nlen - 1 < len) ? (nlen - 1) : len;
        for (size_t k = max_k; k >= 1; k--) {
            if (memcmp(buf + len - k, needle, k) == 0) {
                if (k > max_hold) max_hold = k;
                break;
            }
        }
    }
    *safe_len = len - max_hold;
    return 0;
}

/* ---------- prefix cache lookup, vision & unified prefill ---------- */

typedef struct {
    int index;
    int orig_w, orig_h;
    int scaled_w, scaled_h;
    int grid_w, grid_h;
    int n_vis;
    int tok_start;
    int tok_end;
} serve_img_span;

typedef struct {
    xellm_server         *srv;
    int                   fd;
    const char           *req_id;
    const char           *reason;       /* "prompt" or "steer" */
    int                   emit_sse;     /* 1 when stream && xellm_events */
    double                t0;
    double                last_log_t;
    int                   total_pp;
    int                   done_base;
    int                   chunk_n;
    int                   seg_end;
    int                   max_sub_chunk;
    int                   prev_layer;
    int                   last_emitted_done;
    const serve_img_span *imgs;
    int                   n_imgs;
    int                   client_closed;
} serve_pp_ctx;

typedef struct {
    int    fd;
    int    emit_sse;
    int    img_idx;
    int    orig_w, orig_h;
    int    scaled_w, scaled_h;
    int    grid_w, grid_h;
    int    tokens;
    double t0;
    int    last_layer;
    int    client_closed;
} serve_vis_ctx;

static void on_serve_vis_progress(void *user, int step, int total) {
    serve_vis_ctx *vc = (serve_vis_ctx *)user;
    if (!vc || !vc->emit_sse || vc->client_closed || total <= 0) return;
    if (step <= vc->last_layer && step < total) return;
    vc->last_layer = step;
    int elapsed_ms = (int)((xellm_serve_now() - vc->t0) * 1000.0);
    if (elapsed_ms < 0) elapsed_ms = 0;
    if (xellm_serve_send_progress_vis(vc->fd, vc->img_idx,
                                      vc->orig_w, vc->orig_h,
                                      vc->scaled_w, vc->scaled_h,
                                      vc->grid_w, vc->grid_h,
                                      vc->tokens, step, total, elapsed_ms) != 0) {
        vc->client_closed = 1;
    }
}

static const xellm_serve_pp_img_info *serve_pp_find_image(const serve_pp_ctx *pp, int done,
                                                          xellm_serve_pp_img_info *out) {
    if (!pp || !pp->imgs || pp->n_imgs <= 0 || !out) return NULL;
    for (int i = 0; i < pp->n_imgs; i++) {
        const serve_img_span *im = &pp->imgs[i];
        if (im->n_vis <= 0) continue;
        if (done > im->tok_start && done <= im->tok_end) {
            int tiles_done = done - im->tok_start;
            int tiles_total = (im->grid_w > 0 && im->grid_h > 0) ? (im->grid_w * im->grid_h) : im->n_vis;
            if (tiles_done > tiles_total) tiles_done = tiles_total;
            out->index = im->index;
            out->grid_w = im->grid_w;
            out->grid_h = im->grid_h;
            out->tiles_done = tiles_done;
            out->tiles_total = tiles_total;
            return out;
        }
    }
    return NULL;
}

static void serve_pp_emit_progress(serve_pp_ctx *pp, int done, int force) {
    if (!pp || !pp->emit_sse || pp->client_closed || pp->total_pp <= 0) return;
    if (done < 0) done = 0;
    if (done > pp->total_pp) done = pp->total_pp;
    if (!force && done <= pp->last_emitted_done) return;
    pp->last_emitted_done = done;
    double dt = xellm_serve_now() - pp->t0;
    double tok_s = (dt > 1e-6 && done > 0) ? ((double)done / dt) : 0.0;
    xellm_serve_pp_img_info img_info;
    const xellm_serve_pp_img_info *img_ptr = serve_pp_find_image(pp, done, &img_info);
    if (xellm_serve_send_progress_pp(pp->fd, pp->reason, done, pp->total_pp, tok_s, img_ptr) != 0) {
        pp->client_closed = 1;
    }
}

static void serve_pp_maybe_log(serve_pp_ctx *pp, int done, int force) {
    if (!pp || !pp->srv || pp->total_pp <= 0) return;
    double now_t = xellm_serve_now();
    if (pp->last_log_t == 0.0) pp->last_log_t = pp->t0;
    if (!force && (now_t - pp->last_log_t) < 2.0) return;
    double dt = now_t - pp->t0;
    double speed = (dt > 1e-6 && done > 0) ? ((double)done / dt) : 0.0;
    fprintf(stderr, "[serve] %s pp (%s): %d/%d tok (%.0f%%) @ %.1f tok/s [ctx %d/%d]\n",
            pp->req_id ? pp->req_id : "req",
            pp->reason ? pp->reason : "prompt",
            done, pp->total_pp, (100.0 * done) / pp->total_pp, speed,
            xellm_session_pos(pp->srv->session), pp->srv->ctx);
    pp->last_log_t = now_t;
}

static void on_serve_pp_layer(void *user, int cur_layer, int n_layers) {
    serve_pp_ctx *pp = (serve_pp_ctx *)user;
    if (!pp || n_layers <= 0) return;
    if (pp->prev_layer > 0 && cur_layer <= pp->prev_layer) {
        pp->done_base += pp->chunk_n;
        int rem = pp->seg_end - pp->done_base;
        if (rem < 0) rem = 0;
        pp->chunk_n = (pp->max_sub_chunk > 0 && rem > pp->max_sub_chunk) ? pp->max_sub_chunk : rem;
    }
    pp->prev_layer = cur_layer;
    double exact = (double)pp->done_base + ((double)pp->chunk_n * (double)cur_layer) / (double)n_layers;
    int cur_done = (int)(exact + 0.5);
    if (cur_done > pp->seg_end) cur_done = pp->seg_end;
    if (pp->emit_sse && !pp->client_closed) {
        serve_pp_emit_progress(pp, cur_done, cur_layer == n_layers);
    }
    serve_pp_maybe_log(pp, cur_done, 0);
}

int xellm_serve_tokenize_prompt(const xellm_tok *tk, const char *text, size_t text_len,
                           int add_bos, int32_t **ids_out) {
    int cap = (int)text_len + 32;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (!ids) return -1;
    int off = 0;
    int32_t bos = add_bos ? xellm_tok_bos(tk) : -1;
    if (bos >= 0) ids[off++] = bos;
    int n = xellm_tok_encode(tk, text, (int)text_len, 1, ids + off, cap - off);
    if (n < 0) { free(ids); return -1; }
    if (bos >= 0 && n > 0 && ids[off] == bos) {
        memmove(ids, ids + 1, sizeof(int32_t) * (size_t)n);
        off = 0;
    }
    *ids_out = ids;
    return off + n;
}

static int forward_range_chunked(xellm_server *srv, const int32_t *ids, int from, int to,
                                 float *final_logits, serve_pp_ctx *pp) {
    if (from >= to) return 0;
    int chunk_size = xellm_session_batch(srv->session);
    if (chunk_size <= 0) chunk_size = 256;
    for (int off = from; off < to; off += chunk_size) {
        if (xellm_server_is_cancelled(srv)) return -3;
        int cn = (to - off < chunk_size) ? (to - off) : chunk_size;
        float *cur_lg = (off + cn == to) ? final_logits : NULL;
        int base_before = pp ? pp->done_base : 0;
        if (pp && cn > 1) {
            pp->chunk_n = cn;
            pp->seg_end = base_before + cn;
            pp->max_sub_chunk = chunk_size;
            pp->prev_layer = 0;
            xellm_session_set_layer_cb(srv->session, on_serve_pp_layer, pp);
        }
        int rc = xellm_forward(srv->session, ids + off, cn, cur_lg);
        if (pp && cn > 1) {
            xellm_session_set_layer_cb(srv->session, NULL, NULL);
        }
        if (rc != 0) return rc;
        if (pp) {
            pp->done_base = base_before + cn;
            serve_pp_emit_progress(pp, pp->done_base, pp->done_base == pp->total_pp);
            serve_pp_maybe_log(pp, pp->done_base, srv->cfg.verbose && pp->total_pp > chunk_size);
        }
    }
    return 0;
}

static int forward_image_with_pp(xellm_server *srv, const float *embd, int nv, int gw, int gh,
                                 serve_pp_ctx *pp) {
    if (nv <= 0) return 0;
    if (xellm_server_is_cancelled(srv)) return -3;
    int sub_batch = xellm_session_ensure_batch(srv->session, nv);
    if (sub_batch < 1) sub_batch = nv;
    int first_cn = (nv > sub_batch) ? sub_batch : nv;
    int base_before = pp ? pp->done_base : 0;
    if (pp && pp->emit_sse && first_cn > 1) {
        pp->chunk_n = first_cn;
        pp->seg_end = base_before + nv;
        pp->max_sub_chunk = sub_batch;
        pp->prev_layer = 0;
        xellm_session_set_layer_cb(srv->session, on_serve_pp_layer, pp);
    }
    int rc = xellm_session_forward_image(srv->session, embd, nv, gw, gh);
    if (pp && pp->emit_sse && first_cn > 1) {
        xellm_session_set_layer_cb(srv->session, NULL, NULL);
    }
    if (rc != 0) return rc;
    if (pp) {
        pp->done_base = base_before + nv;
        serve_pp_emit_progress(pp, pp->done_base, 1);
    }
    return 0;
}

static int prefill_with_cache(xellm_server *srv, const int32_t *ids, int n_ids,
                              int prefix_tok_len, xellm_sampler *sp, int *reused_out,
                              serve_pp_ctx *pp) {
    int best_slot = -1;
    int best_match = 0;

    for (int i = 0; i < MAX_CACHED_CKPTS; i++) {
        const cached_prefix *cp = &srv->cache[i];
        if (!cp->ckpt || !cp->ids || cp->n_ids <= 0 || cp->n_ids >= n_ids) continue;
        if (memcmp(cp->ids, ids, sizeof(int32_t) * (size_t)cp->n_ids) == 0) {
            if (cp->n_ids > best_match) {
                best_match = cp->n_ids;
                best_slot = i;
            }
        }
    }

    int start_off = 0;
    if (best_slot >= 0) {
        const cached_prefix *cp = &srv->cache[best_slot];
        if (xellm_ckpt_restore(srv->session, cp->ckpt) == 0) {
            start_off = cp->n_ids;
        }
    }
    if (srv->disk_cache && n_ids > 1) {
        int disk_pos = xellm_kv_cache_restore(srv->disk_cache, srv->session, ids, n_ids - 1);
        if (disk_pos > start_off) {
            start_off = disk_pos;
        } else if (disk_pos >= 0 && start_off > 0 && disk_pos < start_off) {
            /* In-RAM checkpoint was deeper; restore it again */
            xellm_ckpt_restore(srv->session, srv->cache[best_slot].ckpt);
        }
    }
    if (start_off == 0) {
        xellm_session_reset(srv->session);
    }

    xellm_sampler_accept_many(sp, ids, n_ids);

    if (pp) {
        pp->total_pp = n_ids - start_off;
        pp->done_base = 0;
        pp->last_emitted_done = -1;
    }

    if (srv->disk_cache && start_off < n_ids - 1) {
        int split = xellm_kv_cache_split_hint(srv->disk_cache, srv->session, ids, n_ids - 1, start_off);
        if (split > start_off && split < n_ids - 1 && split != prefix_tok_len) {
            int rcs = forward_range_chunked(srv, ids, start_off, split, NULL, pp);
            if (rcs != 0) return rcs;
            xellm_kv_cache_save_tok(srv->disk_cache, srv->session, srv->tok, ids, split);
            start_off = split;
        }
    }

    if (prefix_tok_len > start_off && prefix_tok_len < n_ids) {
        int rc0 = forward_range_chunked(srv, ids, start_off, prefix_tok_len, NULL, pp);
        if (rc0 != 0) return rc0;
        int target_slot = (srv->cache[0].ckpt == NULL) ? 0 : 1;
        xellm_serve_cache_slot_save(&srv->cache[target_slot], srv->session, ids, prefix_tok_len, sp);
        if (srv->disk_cache) xellm_kv_cache_save_tok(srv->disk_cache, srv->session, srv->tok, ids, prefix_tok_len);
        int rc1 = forward_range_chunked(srv, ids, prefix_tok_len, n_ids, srv->logits, pp);
        if (rc1 == 0 && srv->disk_cache) xellm_kv_cache_save_tok(srv->disk_cache, srv->session, srv->tok, ids, n_ids);
        if (reused_out) *reused_out = start_off;
        return rc1;
    }

    int rc = forward_range_chunked(srv, ids, start_off, n_ids, srv->logits, pp);
    if (rc == 0 && srv->disk_cache) xellm_kv_cache_save_tok(srv->disk_cache, srv->session, srv->tok, ids, n_ids);
    if (reused_out) *reused_out = start_off;
    return rc;
}

/* ---------- SSE chunk emitters ---------- */


static void parse_sampling_params(const xellm_serve_cfg *cfg, const json_val *root,
                                  xellm_sampler *sp, int *max_tokens_out, int *think_out,
                                  int *stream_out, int *include_usage_out) {
    float temp = (float)j_num(j_get(root, "temperature"), cfg->temp);
    if (temp < 0.0f) temp = 0.0f;
    float top_p = (float)j_num(j_get(root, "top_p"), cfg->top_p);
    int top_k = j_int(j_get(root, "top_k"), cfg->top_k);
    float min_p = (float)j_num(j_get(root, "min_p"), cfg->min_p);
    float repeat_pen = (float)j_num(j_get(root, "repeat_penalty"), cfg->repeat_penalty);
    int pen_last_n = j_int(j_get(root, "repeat_last_n"), cfg->penalty_last_n);
    const json_val *seed_v = j_get(root, "seed");
    uint64_t seed = (seed_v && seed_v->type == json_type_number) ? (uint64_t)j_num(seed_v, 0.0) : cfg->seed;

    xellm_sampler_init(sp, temp, top_k, top_p, min_p, repeat_pen, pen_last_n, seed);

    int max_toks = cfg->max_tokens;
    const json_val *mt = j_get(root, "max_completion_tokens");
    if (!mt) mt = j_get(root, "max_tokens");
    if (mt && mt->type == json_type_number) max_toks = j_int(mt, max_toks);
    *max_tokens_out = max_toks;

    int think = cfg->think;
    const json_val *th_v = j_get(root, "think");
    if (!th_v) th_v = j_get(root, "enable_thinking");
    if (th_v) think = j_bool(th_v, think);
    const char *req_eff = j_str(j_get(root, "reasoning_effort"), NULL);
    if (!req_eff || !*req_eff) {
        const json_val *rv = j_get(root, "reasoning");
        if (rv && rv->type == json_type_object) req_eff = j_str(j_get(rv, "effort"), NULL);
    }
    if (req_eff && *req_eff) {
        if (!strcasecmp(req_eff, "off") || !strcasecmp(req_eff, "none") || !strcmp(req_eff, "0") || !strcmp(req_eff, "0%"))
            think = 0;
        else
            think = 1;
    }
    *think_out = think;

    *stream_out = j_bool(j_get(root, "stream"), 0);

    int inc_usage = 0;
    const json_val *so = j_get(root, "stream_options");
    if (so && so->type == json_type_object) {
        inc_usage = j_bool(j_get(so, "include_usage"), 0);
    }
    if (!inc_usage) {
        inc_usage = j_bool(j_get(root, "include_usage"), 0);
    }
    if (include_usage_out) *include_usage_out = inc_usage;
}

typedef struct {
    xellm_server        *srv;
    int                fd;
    const char        *req_id;
    long               created;
    uint64_t           cur_seq;
    int                is_chat;
    int                stream;
    int                xellm_events;
    int                display_spec;
    int                parse_tags;
    int                limit;
    const json_val        *root;
    xellm_chat_fmt       fmt;
    size_t             tool_yield_len;
    const stop_list   *stops;
    xellm_sampler       *sampler;
    xellm_gen_runner  *runner;
    int32_t           *all_ids;
    int                n_all;
    int                all_cap;
    double             gen_start;
    double             t_first_tok;
    double             last_prog_t;
    int                last_prog_gen;
    int                in_think;
    int                in_tool_call;
    int                strip_post_think_ws;
    int                steer_armed;
    int                steered;
    int                steer_pp_toks;
    tool_stream_state  tc_st;
    int                gen;
    int                think_toks;
    int                content_toks;
    int                tool_call_toks;
    int                ngram_acc, ngram_att;
    int                mtp_acc, mtp_att;
    int                dspark_acc, dspark_att;
    const char        *finish_reason;
    int                client_closed;
    int                hit_eos;
    int                hit_stop_seq;
    parsed_tool_call  *tool_calls;
    int                n_tool_calls;
    sbuf               think_buf;
    sbuf               content_buf;
    sbuf               tool_buf;
    sbuf               stop_buf;
    xellm_stream_parser  parser;
} serve_gen_state;

static const char *serve_spec_src_name(uint8_t src) {
    switch (src) {
    case XELLM_GEN_SRC_NGRAM:  return "ngram";
    case XELLM_GEN_SRC_MTP:    return "mtp";
    case XELLM_GEN_SRC_DSPARK: return "dspark";
    default:                   return NULL;
    }
}

static void serve_emit_content_slice_ex(serve_gen_state *gs, const char *p, size_t len, const char *spec_name) {
    if (len == 0 || gs->client_closed) return;
    sbuf_append(&gs->content_buf, p, len);
    if (gs->stream) {
        const char *sp = (gs->xellm_events && gs->display_spec) ? spec_name : NULL;
        int rc = gs->is_chat
            ? xellm_serve_send_chat_sse_chunk_ex(gs->fd, gs->req_id, gs->created, gs->srv->model_id,
                                                 NULL, NULL, 0, p, len, NULL, sp)
            : xellm_serve_send_text_sse_chunk_ex(gs->fd, gs->req_id, gs->created, gs->srv->model_id,
                                                 p, len, NULL, sp);
        if (rc != 0) gs->client_closed = 1;
    }
}

static void serve_emit_content_slice(serve_gen_state *gs, const char *p, size_t len) {
    serve_emit_content_slice_ex(gs, p, len, NULL);
}

static void serve_emit_content_runs(serve_gen_state *gs, const char *p, const uint8_t *src, size_t len) {
    if (len == 0 || gs->client_closed) return;
    if (!gs->stream || !gs->xellm_events || !gs->display_spec || !src) {
        serve_emit_content_slice_ex(gs, p, len, NULL);
        return;
    }
    size_t i = 0;
    while (i < len && !gs->client_closed) {
        uint8_t cur = src[i];
        size_t j = i + 1;
        while (j < len && src[j] == cur) j++;
        serve_emit_content_slice_ex(gs, p + i, j - i, serve_spec_src_name(cur));
        i = j;
    }
}

static void serve_emit_think_runs(serve_gen_state *gs, const char *p, const uint8_t *src, size_t len) {
    if (len == 0 || gs->client_closed) return;
    sbuf_append(&gs->think_buf, p, len);
    if (!gs->stream) return;
    if (!gs->xellm_events || !gs->display_spec || !src) {
        if (xellm_serve_send_chat_sse_chunk(gs->fd, gs->req_id, gs->created, gs->srv->model_id,
                                            NULL, p, len, NULL, 0, NULL) != 0) {
            gs->client_closed = 1;
        }
        return;
    }
    size_t i = 0;
    while (i < len && !gs->client_closed) {
        uint8_t cur = src[i];
        size_t j = i + 1;
        while (j < len && src[j] == cur) j++;
        if (xellm_serve_send_chat_sse_chunk_ex(gs->fd, gs->req_id, gs->created, gs->srv->model_id,
                                               NULL, p + i, j - i, NULL, 0, NULL,
                                               serve_spec_src_name(cur)) != 0) {
            gs->client_closed = 1;
        }
        i = j;
    }
}

static void serve_finalize_tool_buf(serve_gen_state *gs) {
    xellm_server *srv = gs->srv;
    parsed_tool_call ptc_tmp;
    if (parse_one_tool_call(gs->tool_buf.data ? gs->tool_buf.data : "", gs->tool_buf.len,
                            gs->root, srv->cfg.system_prompt, gs->cur_seq, gs->n_tool_calls, &ptc_tmp)) {
        arrput(gs->tool_calls, ptc_tmp);
        parsed_tool_call *ptc = &gs->tool_calls[gs->n_tool_calls];
        if (gs->stream && !gs->client_closed) {
            if (!gs->tc_st.announced) {
                if (xellm_serve_send_chat_tool_call_start_sse_chunk(gs->fd, gs->req_id, gs->created, srv->model_id,
                                                        gs->n_tool_calls, ptc->id,
                                                        ptc->name.data, ptc->name.len) != 0 ||
                    xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(gs->fd, gs->req_id, gs->created, srv->model_id,
                                                            gs->n_tool_calls, ptc->arguments.data,
                                                            ptc->arguments.len) != 0) {
                    gs->client_closed = 1;
                }
            } else if (!gs->tc_st.args_closed && gs->tc_st.args_opened) {
                if (xellm_serve_send_chat_tool_call_arg_delta_sse_chunk(gs->fd, gs->req_id, gs->created, srv->model_id,
                                                            gs->n_tool_calls, "}", 1) != 0) {
                    gs->client_closed = 1;
                }
            }
        }
        gs->n_tool_calls++;
    }
    gs->tool_buf.len = 0;
    if (gs->tool_buf.data) gs->tool_buf.data[0] = '\0';
}

static void serve_parse_sink(void *ctx, const xellm_parse_event *ev) {
    serve_gen_state *gs = (serve_gen_state *)ctx;
    xellm_server *srv = gs->srv;
    if (gs->client_closed || gs->hit_stop_seq) return;

    switch (ev->kind) {
    case XELLM_PEV_THINK_START:
        gs->in_think = 1;
        break;
    case XELLM_PEV_THINK_TEXT:
        if (ev->len > 0) {
            serve_emit_think_runs(gs, ev->text, ev->src, (size_t)ev->len);
        }
        break;
    case XELLM_PEV_THINK_END:
        gs->in_think = 0;
        gs->strip_post_think_ws = 1;
        break;
    case XELLM_PEV_TOOL_START:
        while (gs->content_buf.len > 0 &&
               (gs->content_buf.data[gs->content_buf.len - 1] == '\n' ||
                gs->content_buf.data[gs->content_buf.len - 1] == '\r' ||
                gs->content_buf.data[gs->content_buf.len - 1] == ' '  ||
                gs->content_buf.data[gs->content_buf.len - 1] == '\t')) {
            gs->content_buf.data[--gs->content_buf.len] = '\0';
        }
        gs->in_tool_call = 1;
        gs->tool_buf.len = 0;
        if (gs->tool_buf.data) gs->tool_buf.data[0] = '\0';
        memset(&gs->tc_st, 0, sizeof gs->tc_st);
        snprintf(gs->tc_st.id, sizeof gs->tc_st.id, "call_%llu_%d",
                 (unsigned long long)gs->cur_seq, gs->n_tool_calls);
        break;
    case XELLM_PEV_TOOL_TEXT:
        if (ev->len > 0) {
            sbuf_append(&gs->tool_buf, ev->text, (size_t)ev->len);
            if (gs->stream) {
                xellm_serve_stream_tool_call_progress(srv, gs->fd, gs->req_id, gs->created, gs->root,
                                          gs->cur_seq, gs->n_tool_calls,
                                          gs->tool_buf.data, gs->tool_buf.len,
                                          &gs->tc_st, &gs->client_closed);
            }
        }
        break;
    case XELLM_PEV_TOOL_END:
        serve_finalize_tool_buf(gs);
        gs->in_tool_call = 0;
        gs->strip_post_think_ws = 1;
        break;
    case XELLM_PEV_RAW:
        if (gs->fmt.tool_resp_yield && gs->n_tool_calls > 0 &&
            ev->len == (int)gs->tool_yield_len &&
            memcmp(ev->text, gs->fmt.tool_resp_yield, (size_t)ev->len) == 0) {
            gs->finish_reason = "stop";
            gs->hit_stop_seq = 1;
        }
        break;
    case XELLM_PEV_TEXT: {
        const char *txt = ev->text;
        const uint8_t *src = ev->src;
        size_t len = (size_t)ev->len;
        if (gs->strip_post_think_ws) {
            size_t ws = 0;
            while (ws < len && (txt[ws] == '\n' || txt[ws] == '\r')) ws++;
            txt += ws;
            if (src) src += ws;
            len -= ws;
            if (len > 0) gs->strip_post_think_ws = 0;
            if (len == 0) break;
        }
        if (gs->stops && gs->stops->n > 0) {
            sbuf_append(&gs->stop_buf, txt, len);
            size_t matched_pos = gs->stop_buf.len, safe_len = gs->stop_buf.len;
            int hit = check_stop_seqs(gs->stop_buf.data, gs->stop_buf.len, gs->stops, &matched_pos, &safe_len);
            if (safe_len > 0) {
                serve_emit_content_slice(gs, gs->stop_buf.data, safe_len);
                size_t rem = gs->stop_buf.len - safe_len;
                memmove(gs->stop_buf.data, gs->stop_buf.data + safe_len, rem + 1);
                gs->stop_buf.len = rem;
            }
            if (hit) {
                gs->finish_reason = "stop";
                gs->hit_stop_seq = 1;
                gs->stop_buf.len = 0;
                if (gs->stop_buf.data) gs->stop_buf.data[0] = '\0';
            }
        } else {
            serve_emit_content_runs(gs, txt, src, len);
        }
        break;
    }
    }
}

static int serve_is_steer_boundary(const char *piece, int len, int in_think) {
    if (!in_think) return 1;
    if (!piece || len <= 0) return 0;
    for (int i = len - 1; i >= 0; i--) {
        char c = piece[i];
        if (c == ' ' || c == '\t' || c == '\r') continue;
        return (c == '\n' || c == '.' || c == '!' || c == '?' || c == ';');
    }
    return 0;
}

static void serve_all_ids_push(serve_gen_state *gs, const int32_t *ids, int n) {
    if (!gs->all_ids || !ids || n <= 0) return;
    if (gs->n_all + n > gs->all_cap) {
        int new_cap = gs->all_cap ? gs->all_cap * 2 : 512;
        while (new_cap < gs->n_all + n) new_cap *= 2;
        int32_t *nb = realloc(gs->all_ids, sizeof(int32_t) * (size_t)new_cap);
        if (!nb) return;
        gs->all_ids = nb;
        gs->all_cap = new_cap;
    }
    memcpy(gs->all_ids + gs->n_all, ids, sizeof(int32_t) * (size_t)n);
    gs->n_all += n;
}

static int serve_gen_ev_cb(void *ctx, const xellm_gen_ev *ev) {
    serve_gen_state *gs = (serve_gen_state *)ctx;
    xellm_server *srv = gs->srv;
    if (ev->kind == XELLM_GEN_EV_SPEC_ACCEPT) {
        if (ev->u.spec.src == XELLM_GEN_SRC_NGRAM) {
            gs->ngram_att += ev->u.spec.drafted;
            gs->ngram_acc += ev->u.spec.accepted;
        } else if (ev->u.spec.src == XELLM_GEN_SRC_MTP) {
            gs->mtp_att += ev->u.spec.drafted;
            gs->mtp_acc += ev->u.spec.accepted;
        } else if (ev->u.spec.src == XELLM_GEN_SRC_DSPARK) {
            gs->dspark_att += ev->u.spec.drafted;
            gs->dspark_acc += ev->u.spec.accepted;
        }
        return XELLM_GEN_CONT;
    }
    if (ev->kind != XELLM_GEN_EV_TOKEN) return XELLM_GEN_CONT;
    if (xellm_server_is_cancelled(srv)) {
        gs->finish_reason = "cancelled";
        return XELLM_GEN_STOP_NOW;
    }
    if (g_xellm_serve_stop) return XELLM_GEN_STOP_NOW;

    int32_t tok = ev->u.tok.id;
    if (gs->t_first_tok == 0.0) gs->t_first_tok = xellm_serve_now();
    if (gs->in_think) gs->think_toks++;
    else if (gs->in_tool_call) gs->tool_call_toks++;
    else gs->content_toks++;

    if (xellm_tok_is_eos(srv->tok, tok)) {
        gs->finish_reason = "stop";
        gs->hit_eos = 1;
        return XELLM_GEN_STOP_EOS_ACT;
    }
    xellm_sampler_accept(gs->sampler, tok);
    serve_all_ids_push(gs, &tok, 1);

    if (ev->u.tok.piece_len > 0) {
        uint8_t src_buf[256];
        int plen = ev->u.tok.piece_len;
        if (plen <= (int)sizeof(src_buf)) {
            memset(src_buf, (uint8_t)ev->u.tok.spec_src, (size_t)plen);
            xellm_stream_parser_feed(&gs->parser, ev->u.tok.piece, src_buf, plen);
        } else {
            xellm_stream_parser_feed(&gs->parser, ev->u.tok.piece, NULL, plen);
        }
    }

    {
        double now_t = xellm_serve_now();
        int cur_gen = ev->u.tok.gen_idx + 1;
        int do_log = (now_t - gs->last_prog_t >= 2.0) ||
                     (srv->cfg.verbose && cur_gen - gs->last_prog_gen >= 32);
        if (do_log) {
            double cur_tg_dt = now_t - gs->gen_start;
            double cur_tps = (cur_tg_dt > 0.0) ? cur_gen / cur_tg_dt : 0.0;
            const char *phase = gs->in_think ? "think" : (gs->in_tool_call ? "tool" : "content");
            fprintf(stderr, "[serve] %s tg: %d tok @ %.1f tok/s (%s, ctx %d/%d)\n",
                    gs->req_id, cur_gen, cur_tps, phase, xellm_session_pos(srv->session), srv->ctx);
            gs->last_prog_t = now_t;
            gs->last_prog_gen = cur_gen;
        }
    }

    if (gs->client_closed || gs->hit_stop_seq) return XELLM_GEN_STOP_NOW;
    if (ev->u.tok.gen_idx + 1 >= gs->limit) {
        gs->finish_reason = "length";
        return XELLM_GEN_STOP_NOW;
    }

    /* Mid-turn thinking-injection steering */
    if (xellm_server_steer_pending(srv) > 0 &&
        (gs->steer_armed || serve_is_steer_boundary(ev->u.tok.piece, ev->u.tok.piece_len, gs->in_think))) {
        if (ev->u.tok.spec_src != XELLM_GEN_SRC_NONE) {
            /* Break out of speculative verify batch so KV/conv roll back cleanly before injection */
            gs->steer_armed = 1;
            return XELLM_GEN_BREAK_SPEC;
        }
        gs->steer_armed = 0;
        char *steer_text = xellm_server_pop_steer(srv);
        if (steer_text) {
            sbuf note;
            sbuf_init(&note);
            sbuf_printf(&note, "\n[User note: %s]\n", steer_text);
            int32_t *steer_ids = NULL;
            int n_steer = xellm_serve_tokenize_prompt(srv->tok, note.data, note.len, 0, &steer_ids);
            sbuf_free(&note);

            int pos_now = xellm_session_pos(srv->session);
            if (n_steer > 0 && pos_now + 1 + n_steer < srv->ctx) {
                int32_t *inject = malloc(sizeof(int32_t) * (size_t)(1 + n_steer));
                if (inject) {
                    inject[0] = tok;
                    memcpy(inject + 1, steer_ids, sizeof(int32_t) * (size_t)n_steer);
                    serve_pp_ctx steer_pp = {
                        .srv = srv,
                        .fd = gs->fd,
                        .req_id = gs->req_id,
                        .reason = "steer",
                        .emit_sse = (gs->stream && gs->xellm_events),
                        .t0 = xellm_serve_now(),
                        .total_pp = 1 + n_steer,
                        .done_base = 0,
                        .last_emitted_done = -1,
                    };
                    int frc = forward_range_chunked(srv, inject, 0, 1 + n_steer, srv->logits, &steer_pp);
                    if (steer_pp.client_closed) gs->client_closed = 1;
                    if (frc == -3 || xellm_server_is_cancelled(srv)) {
                        gs->finish_reason = "cancelled";
                        free(inject);
                        free(steer_ids);
                        free(steer_text);
                        return XELLM_GEN_STOP_NOW;
                    }
                    if (frc != 0) {
                        free(inject);
                        free(steer_ids);
                        free(steer_text);
                        return XELLM_GEN_STOP_NOW;
                    }
                    xellm_sampler_accept_many(gs->sampler, steer_ids, n_steer);
                    serve_all_ids_push(gs, steer_ids, n_steer);
                    if (gs->runner) xellm_gen_runner_push_hist(gs->runner, inject, 1 + n_steer);
                    gs->steered = 1;
                    gs->steer_pp_toks += n_steer;
                    fprintf(stderr, "[serve] %s steer: injected +%d tok (ctx %d/%d)\n",
                            gs->req_id, n_steer, xellm_session_pos(srv->session), srv->ctx);
                    if (gs->stream && gs->xellm_events && !gs->client_closed) {
                        if (xellm_serve_send_steered(gs->fd, steer_text, n_steer) != 0) {
                            gs->client_closed = 1;
                        }
                    }
                    free(inject);
                    free(steer_ids);
                    free(steer_text);
                    return gs->client_closed ? XELLM_GEN_STOP_NOW : XELLM_GEN_TURN_RESET;
                }
            }
            free(steer_ids);
            free(steer_text);
        }
    }

    return XELLM_GEN_CONT;
}

typedef struct {
    int    fd;
    int    emit_sse;
    size_t last_done_mb;
    int    client_closed;
} serve_warmup_ctx;

static void on_serve_warmup_progress(void *user, const uint8_t *pieces, int n_pieces,
                                     size_t done_bytes, size_t total_bytes) {
    (void)pieces; (void)n_pieces;
    serve_warmup_ctx *wc = (serve_warmup_ctx *)user;
    if (!wc || !wc->emit_sse || wc->client_closed) return;
    size_t done_mb = done_bytes / (1024u * 1024u);
    size_t total_mb = (total_bytes + 1024u * 1024u - 1u) / (1024u * 1024u);
    if (done_mb > total_mb) done_mb = total_mb;
    if (done_mb == wc->last_done_mb && done_bytes < total_bytes) return;
    wc->last_done_mb = done_mb;
    if (xellm_serve_send_progress_warmup(wc->fd, done_mb, total_mb) != 0) {
        wc->client_closed = 1;
    }
}

int xellm_serve_handle_completions_common(xellm_server *srv, int fd, const json_val *root,
                                          const xellm_serve_req_meta *meta, int is_chat) {
    xellm_serve_cfg snap_cfg;
    xellm_server_snapshot_cfg(srv, &snap_cfg);
    int xellm_events = (meta && meta->xellm_events) ? 1 : j_bool(j_get(root, "xellm_events"), 0);

    xellm_sampler sp;
    int max_tokens = 0, think = snap_cfg.think, stream = 0, include_usage = 0;
    parse_sampling_params(&snap_cfg, root, &sp, &max_tokens, &think, &stream, &include_usage);

    stop_list stops;
    xellm_serve_parse_stop_list(root, &stops);

    sbuf prompt;
    sbuf_init(&prompt);
    int add_bos = xellm_tok_add_bos(srv->tok);
    size_t prefix_chars = 0;

    xellm_chat_fmt fmt;
    xellm_get_chat_fmt(xellm_model_chat_style(srv->model), &fmt);
    int gen_in_think = think;

    serve_images imgs = { .n = 0 };
    if (is_chat) {
        const json_val *messages = j_get(root, "messages");
        if (build_chatml_prompt_ex(srv->cfg.system_prompt, xellm_model_chat_style(srv->model), root, messages, think, &prompt, &prefix_chars, &imgs, &gen_in_think) != 0) {
            sbuf_free(&prompt);
            return xellm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                   "Missing or invalid 'messages' array");
        }
        if (imgs.n > 0 && !srv->vision) {
            sbuf_free(&prompt);
            return xellm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                   "Image input requires --mmproj vision encoder");
        }
    } else {
        const json_val *p_val = j_get(root, "prompt");
        if (!p_val || p_val->type != json_type_string) {
            sbuf_free(&prompt);
            return xellm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                   "Missing or invalid 'prompt' string");
        }
        sbuf_append(&prompt, j_str(p_val, ""), j_slen(p_val));
    }

    int prefix_tok_len = 0;
    if (prefix_chars > 0 && prefix_chars < prompt.len) {
        int32_t *pids = NULL;
        int np = xellm_serve_tokenize_prompt(srv->tok, prompt.data, prefix_chars, add_bos, &pids);
        if (np > 0) prefix_tok_len = np;
        free(pids);
    }

    int32_t *prompt_ids = NULL;
    int n_prompt = xellm_serve_tokenize_prompt(srv->tok, prompt.data, prompt.len, add_bos, &prompt_ids);
    sbuf_free(&prompt);
    if (n_prompt < 1) {
        free(prompt_ids);
        return xellm_serve_send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                               "Prompt tokenization produced zero tokens");
    }

    if (n_prompt >= srv->ctx) {
        free(prompt_ids);
        return xellm_serve_send_http_error(fd, 400, "Bad Request", "context_length_exceeded",
                               "Prompt length exceeds maximum context length");
    }

    int rem_ctx = srv->ctx - n_prompt;
    int limit = (max_tokens > 0 && max_tokens < rem_ctx) ? max_tokens : rem_ctx;

    long created = (long)time(NULL);
    uint64_t cur_seq = ++srv->req_seq;
    char req_id[64];
    snprintf(req_id, sizeof req_id, "%s-%llu",
             is_chat ? "chatcmpl" : "cmpl",
             (unsigned long long)cur_seq);

    if (srv->cfg.verbose) {
        if (is_chat) {
            int n_msg = 0, n_sys = 0, n_user = 0, n_asst = 0, n_tool = 0;
            const json_val *messages = j_get(root, "messages");
            if (messages && messages->type == json_type_array) {
                n_msg = j_arr_len(messages);
                for (int i = 0; i < n_msg; i++) {
                    const json_val *m = j_arr_get(messages, i);
                    if (!m || m->type != json_type_object) continue;
                    const char *r = j_str(j_get(m, "role"), "");
                    if (!strcmp(r, "system")) n_sys++;
                    else if (!strcmp(r, "user")) n_user++;
                    else if (!strcmp(r, "assistant")) n_asst++;
                    else if (!strcmp(r, "tool")) n_tool++;
                }
            }
            const json_val *tools_val = j_get(root, "tools");
            int n_tools_def = j_arr_len(tools_val);
            fprintf(stderr,
                    "[serve] %s recv chat: %d messages (sys: %d, user: %d, asst: %d, tool: %d; %d tools def) | %d prompt tokens\n",
                    req_id, n_msg, n_sys, n_user, n_asst, n_tool, n_tools_def, n_prompt);
        } else {
            fprintf(stderr, "[serve] %s recv completion: %d prompt tokens\n", req_id, n_prompt);
        }
    } else if (imgs.n > 0) {
        fprintf(stderr, "[serve] %s start: prompt=%d tok, imgs=%d, max_tok=%d, think=%d\n",
                req_id, n_prompt, imgs.n, limit, think);
    } else {
        fprintf(stderr, "[serve] %s start: prompt=%d tok, max_tok=%d, think=%d\n",
                req_id, n_prompt, limit, think);
    }

    int sse_headers_sent = 0;
    if (stream && xellm_events) {
        if (xellm_serve_send_sse_headers(fd) != 0) {
            free(prompt_ids);
            return -1;
        }
        sse_headers_sent = 1;
    }

    if (srv->mem_watch_on && memw_rewarm_allowed(&srv->mem_watch)) {
        memw_status mst;
        memw_result mr = memw_sample(&srv->mem_watch, &mst);
        if (mr == MEMW_EVICTED || mr == MEMW_LOW_HEADROOM) {
            fprintf(stderr, "[serve] weights evicted (%d%% resident) — re-warming…\n", mst.res_pct);
            serve_warmup_ctx wctx = {
                .fd = fd,
                .emit_sse = (stream && xellm_events),
                .last_done_mb = (size_t)-1,
                .client_closed = 0,
            };
            memw_rewarm_stats ws;
            memw_rewarm(&srv->mem_watch, wctx.emit_sse ? on_serve_warmup_progress : NULL, &wctx, &ws);
            char sz[32];
            memw_format_size(ws.warmed_bytes, sz, sizeof sz);
            fprintf(stderr, "[serve] weights warmed: +%s in %.1fs (%d%% resident)\n",
                    sz, ws.elapsed_sec, ws.after.res_pct);
            if (wctx.client_closed) {
                free(prompt_ids);
                return -1;
            }
        }
    }

    double t0 = xellm_serve_now();
    int reused_toks = 0;
    int actual_pp_toks = 0;
    int rc = 0;
    serve_pp_ctx pp_ctx = {
        .srv = srv,
        .fd = fd,
        .req_id = req_id,
        .reason = "prompt",
        .emit_sse = (stream && xellm_events),
        .t0 = t0,
        .total_pp = n_prompt,
        .done_base = 0,
        .last_emitted_done = -1,
    };

    if (imgs.n > 0) {
        xellm_session_reset(srv->session);
        const xellm_chat_img_fmt *img_fmt = xellm_get_chat_img_fmt(xellm_model_chat_style(srv->model));
        int32_t img_tok = -1;
        xellm_tok_encode(srv->tok, img_fmt->img_placeholder, -1, 1, &img_tok, 1);
        float *embds[16] = { 0 };
        serve_img_span spans[16];
        memset(spans, 0, sizeof spans);

        xellm_vision_set_abort(srv->vision, &srv->abort_flag);
        for (int ii = 0; ii < imgs.n; ii++) {
            if (xellm_server_is_cancelled(srv)) { rc = -3; break; }
            xellm_image im = { 0 };
            if (xellm_image_load_data_url(imgs.urls[ii], &im) != 0) {
                xellm_image_free(&im);
                rc = -1;
                break;
            }
            int sw = 0, sh = 0, est_vis = 0;
            xellm_vision_target_size(srv->vision, im.width, im.height, &sw, &sh, &est_vis);
            int est_gw = 0, est_gh = 0;
            if (est_vis > 0 && sw > 0 && sh > 0) {
                int align = (int)llround(sqrt(((double)sw * (double)sh) / (double)est_vis));
                if (align > 0) {
                    est_gw = sw / align;
                    est_gh = sh / align;
                }
            }
            serve_vis_ctx vctx = {
                .fd = fd,
                .emit_sse = (stream && xellm_events),
                .img_idx = ii,
                .orig_w = im.width,
                .orig_h = im.height,
                .scaled_w = sw,
                .scaled_h = sh,
                .grid_w = est_gw,
                .grid_h = est_gh,
                .tokens = est_vis,
                .t0 = xellm_serve_now(),
                .last_layer = -1,
                .client_closed = 0,
            };
            if (vctx.emit_sse) xellm_vision_set_progress(srv->vision, on_serve_vis_progress, &vctx);
            int n_vis = 0, gw = 0, gh = 0;
            int vrc = xellm_vision_encode(srv->vision, &im, &embds[ii], &n_vis, &gw, &gh);
            if (vctx.emit_sse) xellm_vision_set_progress(srv->vision, NULL, NULL);
            spans[ii].index = ii;
            spans[ii].orig_w = im.width;
            spans[ii].orig_h = im.height;
            spans[ii].scaled_w = sw;
            spans[ii].scaled_h = sh;
            spans[ii].grid_w = gw > 0 ? gw : est_gw;
            spans[ii].grid_h = gh > 0 ? gh : est_gh;
            spans[ii].n_vis = n_vis;
            xellm_image_free(&im);
            if (vrc != 0) {
                rc = xellm_server_is_cancelled(srv) ? -3 : -1;
                break;
            }
            if (vctx.client_closed) {
                pp_ctx.client_closed = 1;
                rc = -1;
                break;
            }
        }
        xellm_vision_set_abort(srv->vision, NULL);

        if (rc == 0) {
            /* Pre-compute exact [tok_start, tok_end) spans for tiled image progress */
            int total_pp = 0, img_i = 0;
            for (int k = 0; k < n_prompt; k++) {
                if (prompt_ids[k] == img_tok && img_i < imgs.n) {
                    spans[img_i].tok_start = total_pp;
                    spans[img_i].tok_end = total_pp + spans[img_i].n_vis;
                    total_pp += spans[img_i].n_vis;
                    img_i++;
                } else {
                    total_pp++;
                }
            }
            pp_ctx.t0 = xellm_serve_now();
            t0 = pp_ctx.t0;
            pp_ctx.total_pp = total_pp;
            pp_ctx.imgs = spans;
            pp_ctx.n_imgs = img_i;

            int seg_start = 0;
            img_i = 0;
            for (int k = 0; k < n_prompt && rc == 0; k++) {
                if (prompt_ids[k] == img_tok && img_i < imgs.n) {
                    if (k > seg_start) {
                        xellm_sampler_accept_many(&sp, prompt_ids + seg_start, k - seg_start);
                        rc = forward_range_chunked(srv, prompt_ids, seg_start, k, NULL, &pp_ctx);
                    }
                    if (rc == 0) {
                        rc = forward_image_with_pp(srv, embds[img_i], spans[img_i].n_vis,
                                                   spans[img_i].grid_w, spans[img_i].grid_h, &pp_ctx);
                    }
                    img_i++;
                    seg_start = k + 1;
                }
            }
            if (rc == 0 && seg_start < n_prompt) {
                xellm_sampler_accept_many(&sp, prompt_ids + seg_start, n_prompt - seg_start);
                rc = forward_range_chunked(srv, prompt_ids, seg_start, n_prompt, srv->logits, &pp_ctx);
            }
            actual_pp_toks = total_pp;
        }
        for (int ii = 0; ii < imgs.n; ii++) free(embds[ii]);
    } else {
        rc = prefill_with_cache(srv, prompt_ids, n_prompt, prefix_tok_len, &sp, &reused_toks, &pp_ctx);
        actual_pp_toks = n_prompt - reused_toks;
    }
    double t1 = xellm_serve_now();
    xellm_engine_reset_profile(srv->engine);
    xellm_engine_set_profile(srv->engine, srv->cfg.profile);

    if (rc == -3 || xellm_server_is_cancelled(srv)) {
        free(prompt_ids);
        if (stream) {
            if (!sse_headers_sent) {
                if (xellm_serve_send_sse_headers(fd) != 0) return -1;
            }
            if (is_chat) {
                xellm_serve_send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL, NULL, 0, NULL, 0, "cancelled");
            } else {
                xellm_serve_send_text_sse_chunk(fd, req_id, created, srv->model_id, "", 0, "cancelled");
            }
            xellm_serve_send_all(fd, "data: [DONE]\n\n", 14);
            return 0;
        }
        return xellm_serve_send_http_error(fd, 499, "Client Closed Request", "cancelled",
                               "Generation cancelled");
    }

    if (rc != 0) {
        free(prompt_ids);
        if (sse_headers_sent) {
            if (!pp_ctx.client_closed) {
                if (is_chat) {
                    xellm_serve_send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL, NULL, 0, NULL, 0, "stop");
                } else {
                    xellm_serve_send_text_sse_chunk(fd, req_id, created, srv->model_id, "", 0, "stop");
                }
                xellm_serve_send_all(fd, "data: [DONE]\n\n", 14);
            }
            return -1;
        }
        return xellm_serve_send_http_error(fd, 500, "Internal Server Error", "server_error",
                               "Engine forward pass failed during prompt prefill");
    }

    int pp_toks = actual_pp_toks;

    if (srv->cfg.verbose && reused_toks > 0) {
        fprintf(stderr, "[serve] %s prompt cache hit: %d/%d tokens (%.1f%%) reused, %d prefilled\n",
                req_id, reused_toks, n_prompt, (100.0 * reused_toks) / n_prompt, pp_toks);
    }

    if (stream) {
        if (!sse_headers_sent && xellm_serve_send_sse_headers(fd) != 0) { free(prompt_ids); return -1; }
        if (is_chat) {
            if (xellm_serve_send_chat_sse_chunk(fd, req_id, created, srv->model_id, "assistant", NULL, 0, NULL, 0, NULL) != 0) {
                free(prompt_ids);
                return -1;
            }
        }
    }

    const int V = srv->model->cfg.n_vocab;
    int raw_mode = j_bool(j_get(root, "raw"), snap_cfg.raw);
    int parse_tags = (is_chat && !raw_mode) ? 1 : 0;
    serve_gen_state gs;
    memset(&gs, 0, sizeof gs);
    gs.srv = srv;
    gs.fd = fd;
    gs.req_id = req_id;
    gs.created = created;
    gs.cur_seq = cur_seq;
    gs.is_chat = is_chat;
    gs.stream = stream;
    gs.xellm_events = xellm_events;
    gs.display_spec = snap_cfg.display_spec;
    gs.parse_tags = parse_tags;
    gs.limit = limit;
    gs.root = root;
    gs.fmt = fmt;
    gs.tool_yield_len = fmt.tool_resp_yield ? strlen(fmt.tool_resp_yield) : 0;
    gs.stops = &stops;
    gs.sampler = &sp;
    gs.all_cap = n_prompt + limit + 16;
    gs.all_ids = malloc(sizeof(int32_t) * (size_t)gs.all_cap);
    gs.n_all = n_prompt;
    if (gs.all_ids) memcpy(gs.all_ids, prompt_ids, sizeof(int32_t) * (size_t)n_prompt);
    gs.gen_start = t1;
    gs.last_prog_t = t1;
    gs.in_think = (parse_tags && gen_in_think) ? 1 : 0;
    gs.finish_reason = "length";
    sbuf_init(&gs.think_buf);
    sbuf_init(&gs.content_buf);
    sbuf_init(&gs.tool_buf);
    sbuf_init(&gs.stop_buf);
    sbuf_puts(&gs.think_buf, "");
    sbuf_puts(&gs.content_buf, "");
    xellm_stream_parser_init(&gs.parser, &fmt, gs.in_think, serve_parse_sink, &gs);
    gs.parser.parse_think = parse_tags;
    gs.parser.parse_tools = parse_tags;
    gs.parser.strip_inkling_tags = 0;

    int use_dspark = (snap_cfg.dspark && srv->dspark_on && xellm_session_has_dspark(srv->session) &&
                      srv->max_mtp > 0);
    int use_mtp = use_dspark || (snap_cfg.mtp && srv->mtp_on && xellm_session_has_mtp(srv->session) &&
                                 srv->max_mtp > 0);
    int use_ngram = snap_cfg.ngram ? 1 : 0;
    if (use_ngram || use_mtp || use_dspark) {
        int ng_n = 0, ng_draft = 0;
        xellm_resolve_spec_windows(srv->max_mtp, srv->cfg.ngram_n, srv->cfg.ngram_draft, &ng_n, &ng_draft);
        int max_verify = (use_mtp || use_dspark) ? srv->max_mtp : 0;
        if (use_ngram && ng_draft > max_verify) max_verify = ng_draft;
        if (max_verify > 0 && xellm_server_ensure_spec_bufs(srv, max_verify + 1) != 0) {
            use_ngram = 0;
            use_mtp = 0;
            use_dspark = 0;
        }
    }
    const float mtp_p_min = srv->cfg.mtp_p_min >= 0.0f
        ? srv->cfg.mtp_p_min : xellm_mtp_auto_p_min(srv->max_mtp);

    xellm_gen_cfg gcfg = {
        .session = srv->session,
        .tok = srv->tok,
        .sampler = &sp,
        .logits = srv->logits,
        .vocab_size = V,
        .max_tokens = limit,
        .stop_on_eos = 0,
        .ngram_on = use_ngram,
        .ngram_n = srv->cfg.ngram_n,
        .ngram_draft = srv->cfg.ngram_draft,
        .mtp_on = use_mtp && !use_dspark,
        .dspark_on = use_dspark,
        .max_mtp = srv->max_mtp,
        .mtp_p_min = mtp_p_min,
        .spec_lg = srv->spec_logits,
        .conv_snaps = srv->conv_snaps,
        .conv_bytes = srv->conv_bytes,
        .init_hist = prompt_ids,
        .init_hist_len = n_prompt,
        .abort_flag = &srv->abort_flag,
        .on_ev = serve_gen_ev_cb,
        .ctx = &gs,
    };
    xellm_gen_runner runner;
    xellm_gen_runner_init(&runner, &gcfg);
    gs.runner = &runner;
    xellm_gen_runner_run(&runner);
    gs.runner = NULL;
    if (runner.stop_reason == XELLM_GEN_STOP_ABORT || xellm_server_is_cancelled(srv)) {
        gs.finish_reason = "cancelled";
    }
    gs.gen = runner.gen;
    int mtp_drafted = runner.mtp_draft, mtp_accepted = runner.mtp_accept;
    int cycles = runner.cycles, full_cycles = runner.full_cycles;
    int reject_cycles = runner.reject_cycles, fallback_cycles = runner.fallback_cycles;
    double full_ms = 0, reject_ms = 0, fallback_ms = 0, sampling_ms = 0, emit_ms = 0;
    int accepted_hist[17];
    memcpy(accepted_hist, runner.accepted_hist, sizeof accepted_hist);
    xellm_gen_runner_free(&runner);

    if (!gs.client_closed && !gs.hit_stop_seq) {
        xellm_stream_parser_flush(&gs.parser);
        if (gs.in_tool_call && gs.tool_buf.len > 0) {
            serve_finalize_tool_buf(&gs);
        }
        if (gs.stop_buf.len > 0) {
            serve_emit_content_slice(&gs, gs.stop_buf.data, gs.stop_buf.len);
            gs.stop_buf.len = 0;
        }
    }
    sbuf_free(&gs.tool_buf);
    sbuf_free(&gs.stop_buf);

    int gen = gs.gen;
    const char *finish_reason = gs.finish_reason;
    parsed_tool_call *tool_calls = gs.tool_calls;
    int n_tool_calls = gs.n_tool_calls;
    sbuf think_buf = gs.think_buf;
    sbuf content_buf = gs.content_buf;
    sbuf pending = {0};
    int32_t *all_ids = gs.all_ids;
    int n_all = gs.n_all;
    int client_closed = gs.client_closed;
    int think_toks = gs.think_toks;
    int content_toks = gs.content_toks;
    int tool_call_toks = gs.tool_call_toks;
    double t_first_tok = gs.t_first_tok;

    if (n_tool_calls > 0) {
        finish_reason = "tool_calls";
        while (content_buf.len > 0 &&
               (content_buf.data[content_buf.len - 1] == '\n' || content_buf.data[content_buf.len - 1] == '\r' ||
                content_buf.data[content_buf.len - 1] == ' '  || content_buf.data[content_buf.len - 1] == '\t')) {
            content_buf.data[--content_buf.len] = '\0';
        }
    }

    /* Save post-turn checkpoint in slot 2 so multi-turn follow-ups can reuse KV + Conv state */
    if (!client_closed && all_ids && !strcmp(finish_reason, "stop") && think_buf.len == 0) {
        int32_t end_ids[8];
        int n_end = xellm_tok_encode(srv->tok, fmt.turn_close, (int)strlen(fmt.turn_close), 1, end_ids, 8);
        if (n_end > 0 && xellm_session_pos(srv->session) + n_end < srv->ctx) {
            if (xellm_forward(srv->session, end_ids, n_end, NULL) == 0) {
                for (int i = 0; i < n_end; i++) all_ids[n_all++] = end_ids[i];
                xellm_sampler_accept_many(&sp, end_ids, n_end);
                xellm_serve_cache_slot_save(&srv->cache[2], srv->session, all_ids, n_all, &sp);
            }
        }
    }

    double t2 = xellm_serve_now();
    if (srv->cfg.profile) {
        fprintf(stderr, "  decode window: wall_ms=%.3f emitted=%d cycles=%d full=%d partial=%d\n",
                (t2-t1)*1000, gs.gen, cycles, full_cycles, reject_cycles);
        fprintf(stderr, "  cycle classes: full_ms=%.3f partial_ms=%.3f fallback_ms=%.3f fallback_cycles=%d accepted_prefix:", full_ms, reject_ms, fallback_ms, fallback_cycles);
        for (int i=0;i<=16;i++) if (accepted_hist[i]) fprintf(stderr," %d:%d",i,accepted_hist[i]);
        fprintf(stderr,"\n");
        fprintf(stderr,"  client phases ms: sampling=%.3f emit=%.3f\n",sampling_ms,emit_ms);
        xellm_engine_print_profile(srv->engine, stderr);
    }
    xellm_engine_set_profile(srv->engine, 0);
    double pp_dt = t1 - t0;
    double tg_dt = t2 - t1;
    double total_dt = t2 - t0;
    double ttft = (t_first_tok > 0.0) ? (t_first_tok - t0) : pp_dt;
    double pp_tps = pp_dt > 0.0 ? pp_toks / pp_dt : 0.0;
    double tg_tps = (gen > 1 && tg_dt > 0.0) ? (gen - 1) / tg_dt : (tg_dt > 0.0 ? gen / tg_dt : 0.0);

    if (srv->cfg.verbose) {
        double ctx_pct = (srv->ctx > 0) ? (100.0 * (n_prompt + gen)) / srv->ctx : 0.0;
        if (is_chat) {
            fprintf(stderr,
                    "[serve] %s sizes: prompt=%d (cached=%d, prefill=%d), gen=%d (think=%d, content=%d, tool=%d), total=%d/%d (%.1f%% ctx)\n",
                    req_id, n_prompt, reused_toks, pp_toks, gen, think_toks, content_toks, tool_call_toks,
                    n_prompt + gen, srv->ctx, ctx_pct);
        } else {
            fprintf(stderr,
                    "[serve] %s sizes: prompt=%d (cached=%d, prefill=%d), gen=%d, total=%d/%d (%.1f%% ctx)\n",
                    req_id, n_prompt, reused_toks, pp_toks, gen,
                    n_prompt + gen, srv->ctx, ctx_pct);
        }
        fprintf(stderr,
                "[serve] %s speed: pp=%.1f tok/s (%.3fs), tg=%.1f tok/s (%.3fs, ttft=%.3fs), total=%.3fs, finish=%s\n",
                req_id, pp_tps, pp_dt, tg_tps, tg_dt, ttft, total_dt, finish_reason);
    }

    char spec_log[160] = { 0 };
    size_t slen = 0;
    if (gs.ngram_att > 0) {
        slen += (size_t)snprintf(spec_log + slen, sizeof(spec_log) - slen, ", ngram %d/%d (%.1f%%)",
                                 gs.ngram_acc, gs.ngram_att, (100.0 * gs.ngram_acc) / gs.ngram_att);
    }
    if (use_dspark && gs.dspark_att > 0 && slen < sizeof(spec_log)) {
        slen += (size_t)snprintf(spec_log + slen, sizeof(spec_log) - slen, ", dspark %d/%d (%.1f%%)",
                                 gs.dspark_acc, gs.dspark_att, (100.0 * gs.dspark_acc) / gs.dspark_att);
    } else if (use_mtp && mtp_drafted > 0 && slen < sizeof(spec_log)) {
        slen += (size_t)snprintf(spec_log + slen, sizeof(spec_log) - slen, ", mtp %d/%d (%.1f%%)",
                                 mtp_accepted, mtp_drafted, (100.0 * mtp_accepted) / mtp_drafted);
    }
    if (gs.steer_pp_toks > 0 && slen < sizeof(spec_log)) {
        slen += (size_t)snprintf(spec_log + slen, sizeof(spec_log) - slen, ", steer +%d tok", gs.steer_pp_toks);
    }
    fprintf(stderr,
            "[serve] POST %s 200 (%s, finish=%s%s, pp %d+%d cached @ %.1f tok/s, tg %d @ %.1f tok/s, ctx %d/%d%s)\n",
            is_chat ? "/v1/chat/completions" : "/v1/completions",
            stream ? "stream" : "json",
            finish_reason,
            client_closed ? ", client_closed" : "",
            pp_toks, reused_toks, pp_tps, gen, tg_tps,
            xellm_session_pos(srv->session), srv->ctx, spec_log);

    int out_rc = 0;
    if (stream && !client_closed) {
        if (is_chat) {
            xellm_serve_send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL, NULL, 0, NULL, 0, finish_reason);
        } else {
            xellm_serve_send_text_sse_chunk(fd, req_id, created, srv->model_id, "", 0, finish_reason);
        }
        if (include_usage) {
            xellm_serve_send_usage_sse_chunk(fd, req_id, created, srv->model_id, is_chat,
                                 n_prompt, gen, reused_toks, think_toks,
                                 pp_tps, tg_tps, pp_dt, tg_dt);
        }
        if (xellm_events) {
            xellm_serve_turn_stats st = {
                .pp_tok = pp_toks + gs.steer_pp_toks,
                .pp_tps = pp_tps,
                .tg_tok = gen,
                .tg_tps = tg_tps,
                .ngram_acc = gs.ngram_acc,
                .ngram_att = gs.ngram_att,
                .mtp_acc = gs.mtp_acc,
                .mtp_att = gs.mtp_att,
                .dspark_acc = gs.dspark_acc,
                .dspark_att = gs.dspark_att,
                .ctx_used = xellm_session_pos(srv->session),
                .ctx_max = srv->ctx,
            };
            xellm_serve_send_stats(fd, &st);
        }
        out_rc = xellm_serve_send_all(fd, "data: [DONE]\n\n", 14);
    } else if (!stream) {
        sbuf resp;
        sbuf_init(&resp);
        sbuf_puts(&resp, "{\"id\":");
        sbuf_puts_json_str(&resp, req_id);
        sbuf_printf(&resp, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                    is_chat ? "chat.completion" : "text_completion", created);
        sbuf_puts_json_str(&resp, srv->model_id);
        sbuf_puts(&resp, ",\"choices\":[{\"index\":0,");
        if (is_chat) {
            sbuf_puts(&resp, "\"message\":{\"role\":\"assistant\",\"content\":");
            if (n_tool_calls > 0 && content_buf.len == 0) {
                sbuf_puts(&resp, "null");
            } else {
                sbuf_append_json_str(&resp, content_buf.data ? content_buf.data : "", content_buf.len);
            }
            if (think_buf.len > 0) {
                sbuf_puts(&resp, ",\"reasoning_content\":");
                sbuf_append_json_str(&resp, think_buf.data, think_buf.len);
            }
            if (n_tool_calls > 0) {
                sbuf_puts(&resp, ",\"tool_calls\":[");
                for (int ti = 0; ti < n_tool_calls; ti++) {
                    if (ti > 0) sbuf_puts(&resp, ",");
                    sbuf_puts(&resp, "{\"id\":");
                    sbuf_puts_json_str(&resp, tool_calls[ti].id);
                    sbuf_puts(&resp, ",\"type\":\"function\",\"function\":{\"name\":");
                    sbuf_append_json_str(&resp, tool_calls[ti].name.data ? tool_calls[ti].name.data : "", tool_calls[ti].name.len);
                    sbuf_puts(&resp, ",\"arguments\":");
                    sbuf_append_json_str(&resp, tool_calls[ti].arguments.data ? tool_calls[ti].arguments.data : "{}", tool_calls[ti].arguments.len);
                    sbuf_puts(&resp, "}}");
                }
                sbuf_puts(&resp, "]");
            }
            sbuf_puts(&resp, "},");
        } else {
            sbuf_puts(&resp, "\"text\":");
            sbuf_append_json_str(&resp, content_buf.data ? content_buf.data : "", content_buf.len);
            sbuf_puts(&resp, ",");
        }
        sbuf_puts(&resp, "\"finish_reason\":");
        sbuf_puts_json_str(&resp, finish_reason);
        sbuf_printf(&resp,
                    "}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d"
                    ",\"prompt_tokens_details\":{\"cached_tokens\":%d}"
                    ",\"completion_tokens_details\":{\"reasoning_tokens\":%d}}}\n",
                    n_prompt, gen, n_prompt + gen,
                    reused_toks, think_toks);
        out_rc = xellm_serve_send_http_json(fd, 200, "OK", resp.data, resp.len);
        sbuf_free(&resp);
    }

    for (int ti = 0; ti < n_tool_calls; ti++) {
        parsed_tool_call_free(&tool_calls[ti]);
    }
    arrfree(tool_calls);
    free(all_ids);
    free(prompt_ids);
    sbuf_free(&think_buf);
    sbuf_free(&content_buf);
    sbuf_free(&pending);
    return out_rc;
}

/* ---------- HTTP connection reader & router ---------- */

