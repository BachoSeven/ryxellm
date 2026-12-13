#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "cli_opts.h"
#include "chat_fmt.h"
#include "engine.h"
#include "gen_stream.h"
#include "model.h"
#include "quant.h"
#include "sbuf.h"
#include "streamer.h"
#include "tok.h"
#include "tools.h"
#include "memtree.h"
#include "vendor/stb_ds.h"
#include "vision.h"
#include <limits.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <readline/history.h>
#include <readline/readline.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
#include "cmd_bench.h"

int cmd_bench(lfm_model *m, const opts *o) {
    lfm_engine *e = opts_create_engine(m, o);
    if (!e) { fprintf(stderr, "engine init failed\n"); return 1; }
    const int V = m->cfg.n_vocab;
    float *lg = malloc(sizeof(float) * (size_t)V);
    int32_t *tok = malloc(sizeof(int32_t) * (size_t)(o->pp > 1 ? o->pp : 1));
    for (int i = 0; i < o->pp; i++) tok[i] = (int32_t)((i * 2654435761u) % (unsigned)V);
    if (o->batch > 0)
        printf("kernel=%s threads=%d batch=%d  (synthetic/real weights; throughput only)\n",
               lfm_engine_kernel(e), lfm_engine_threads(e), lfm_engine_batch(e));
    else
        printf("kernel=%s threads=%d batch=auto(<=%d)  (synthetic/real weights; throughput only)\n",
               lfm_engine_kernel(e), lfm_engine_threads(e), lfm_engine_max_batch(e));
    for (const char *p = o->depth; *p;) {
        char *end; int depth = (int)strtol(p, &end, 10);
        if (end == p) break;
        p = *end == ',' ? end + 1 : end;
        int ctx = depth + o->pp + o->tg + 8;
        lfm_session *s = lfm_session_new(e, ctx);
        if (!s) { fprintf(stderr, "session alloc failed for ctx %d\n", ctx); break; }
        lfm_engine_reset_profile(e);
        double pp[16], tg[16]; int reps = o->reps > 16 ? 16 : o->reps < 1 ? 1 : o->reps;
        for (int r = 0; r < reps; r++) {
            lfm_session_reset(s); lfm_session_fake_fill(s, depth, 7);
            double t0 = now();
            if (o->pp > 0) lfm_forward(s, tok, o->pp, lg);
            double t1 = now();
            int32_t nt = 1;
            for (int i = 0; i < o->tg; i++) { lfm_forward(s, &nt, 1, lg); nt = (nt * 1103515245 + 12345) & 0x7fffffff; nt %= V; }
            double t2 = now();
            pp[r] = o->pp > 0 ? o->pp / (t1 - t0) : 0.0;
            tg[r] = o->tg > 0 ? o->tg / (t2 - t1) : 0.0;
        }
        printf("depth %6d: pp%-4d %8.2f tok/s   tg%-3d %7.2f tok/s   (median of %d)\n", depth, o->pp, median(pp, reps), o->tg, median(tg, reps), reps);
        if (o->profile) lfm_engine_print_profile(e, stdout);
        lfm_session_free(s);
    }
    free(lg); free(tok); lfm_engine_free(e);
    return 0;
}

typedef struct {
    double t_run0;
    long total_pp_toks;
    double total_pp_s;
    long total_tg_toks;
    double total_tg_s;
    int max_pos;
} tps_tracker;

static void emit_tps_csv(const char *event, int turn_step, int gen_tok, int ctx_pos,
                         int tokens, double dt_s, double avg_tps, double elapsed_s,
                         const char *phase, const char *detail) {
    char clean_detail[64] = { 0 };
    if (detail && *detail) {
        size_t j = 0;
        for (size_t i = 0; detail[i] && j + 1 < sizeof(clean_detail); i++) {
            char c = detail[i];
            if (c == ',' || c == '\r' || c == '\n') c = '_';
            clean_detail[j++] = c;
        }
        clean_detail[j] = 0;
    }
    double tps = (dt_s > 0.0) ? ((double)tokens / dt_s) : 0.0;
    printf("%s,%d,%d,%d,%d,%.3f,%.2f,%.2f,%.4f,%s,%s\n",
           event, turn_step, gen_tok, ctx_pos, tokens,
           dt_s * 1e3, tps, avg_tps, elapsed_s,
           phase ? phase : "", clean_detail);
    fflush(stdout);
}

static int feed_ids_tps(lfm_session *s, const int32_t *all_ids, int total_toks,
                        float *lg, lfm_sampler *sp, tps_tracker *trk,
                        int turn_step, int gen_tok, const char *phase, const char *detail) {
    int pos0 = lfm_session_pos(s);
    if (trk->max_pos > 0) {
        int rem = trk->max_pos - pos0;
        if (rem <= 0) return 0;
        if (total_toks > rem) total_toks = rem;
    }
    if (total_toks <= 0) return 0;
    if (sp) lfm_sampler_accept_many(sp, all_ids, total_toks);
    int chunk_size = lfm_session_batch(s);
    if (chunk_size < 1) chunk_size = 256;
    double t0 = now();
    int rc = 0;
    for (int off = 0; off < total_toks; off += chunk_size) {
        if (g_stop) { rc = -1; break; }
        int cn = (total_toks - off < chunk_size) ? (total_toks - off) : chunk_size;
        float *cur_lg = (off + cn == total_toks) ? lg : NULL;
        rc = lfm_forward(s, all_ids + off, cn, cur_lg);
        if (rc) break;
    }
    double t1 = now();
    int pp_toks = lfm_session_pos(s) - pos0;
    if (pp_toks > 0) {
        double dt = t1 - t0;
        trk->total_pp_toks += pp_toks;
        trk->total_pp_s += dt;
        double avg_pp = (trk->total_pp_s > 0.0) ? ((double)trk->total_pp_toks / trk->total_pp_s) : 0.0;
        emit_tps_csv("pp", turn_step, gen_tok, lfm_session_pos(s),
                     pp_toks, dt, avg_pp, t1 - trk->t_run0, phase, detail);
    }
    return rc;
}

static int feed_texts_tps(lfm_session *s, const lfm_tok *tk, int32_t prepend_bos,
                          const char **texts, int n_texts, float *lg, lfm_sampler *sp,
                          tps_tracker *trk, int turn_step, int gen_tok,
                          const char *phase, const char *detail) {
    size_t total_chars = 0;
    for (int i = 0; i < n_texts; i++) {
        if (texts[i]) total_chars += strlen(texts[i]);
    }
    int cap = (int)total_chars + 32;
    int32_t *all_ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (!all_ids) return -1;
    int total_toks = 0;
    if (prepend_bos >= 0) {
        all_ids[total_toks++] = prepend_bos;
    }
    for (int i = 0; i < n_texts; i++) {
        if (!texts[i] || !*texts[i]) continue;
        int n = lfm_tok_encode(tk, texts[i], -1, 1, all_ids + total_toks, cap - total_toks);
        if (n > 0) total_toks += n;
    }
    int rc = feed_ids_tps(s, all_ids, total_toks, lg, sp, trk, turn_step, gen_tok, phase, detail);
    free(all_ids);
    return rc;
}

static int feed_tool_tps(lfm_session *s, const lfm_tok *tk, const lfm_chat_fmt *fmt,
                         const char *formatted, const char *result, const char *continuation,
                         float *lg, lfm_sampler *sp, tps_tracker *trk,
                         int turn_step, int gen_tok, const char *name) {
    if (fmt->style != LFM_CHAT_QWEN4) {
        const char *texts[] = { formatted, continuation };
        return feed_texts_tps(s, tk, -1, texts, 2, lg, sp, trk, turn_step, gen_tok, "tool", name);
    }
    size_t cap = strlen(result) + (continuation ? strlen(continuation) : 0) + 64;
    if (cap > INT_MAX) return -1;
    int32_t *ids = malloc(cap * sizeof(*ids));
    if (!ids) return -1;
    int n = lfm_encode_qwen4_tool_result(tk, result, 1, ids, (int)cap);
    if (n >= 0 && continuation) {
        int more = lfm_tok_encode(tk, continuation, -1, 1, ids + n, (int)cap - n);
        n = (more < 0 || more > (int)cap - n) ? -1 : n + more;
    }
    int rc = n < 0 ? -1 : feed_ids_tps(s, ids, n, lg, sp, trk, turn_step, gen_tok, "tool", name);
    free(ids);
    return rc;
}

static void mask_logit_id(float *lg, int V, int32_t id) {
    if (id >= 0 && id < V) lg[id] = -1e30f;
}

static int bench_feed_mt_node(lfm_session *s, const lfm_tok *tk, const lfm_chat_fmt *fmt,
                              int think, const char *marker, int after_tool_resp,
                              float *lg, lfm_sampler *sp, tps_tracker *trk,
                              int turn_step, int gen, const char *phase, const char *tag) {
    lfm_sbuf pfx;
    lfm_sbuf_init(&pfx);
    lfm_format_memtree_turn_prefix(fmt, think, marker, after_tool_resp,
                                   chat_asst_continue(fmt, think), &pfx);
    const char *seg = pfx.data ? pfx.data : "";
    int rc = feed_texts_tps(s, tk, -1, &seg, 1, lg, sp, trk, turn_step, gen, phase, tag);
    lfm_sbuf_free(&pfx);
    return rc;
}

typedef struct {
    const lfm_tok *tk;
    lfm_memtree   *mt;
    lfm_chat_fmt   fmt;
    int            V;
    int            has_tools;
    int            min_think;
    int32_t        tc_start_tok;
    int32_t        tc_end_tok;
    int32_t        tc_yield_tok;
    const int32_t *think_end_ids;
    int            n_think_end;
    int            in_think;
    int            think_toks;
    int            in_tool_call;
    lfm_sbuf       tc_buf;
    lfm_think_tail_state tt;
    const char    *phase;
    int            hit_eos;
    int            tool_ended;
} tps_gen_ctx;

static void tps_pre_sample_cb(void *ctx, float *lg, int V) {
    tps_gen_ctx *tc = (tps_gen_ctx *)ctx;
    if (tc->tk && tc->min_think > 0 && tc->in_think && !tc->in_tool_call && tc->think_toks < tc->min_think) {
        mask_logit_id(lg, V, lfm_tok_eos(tc->tk));
        mask_logit_id(lg, V, lfm_tok_im_end(tc->tk));
        mask_logit_id(lg, V, lfm_tok_eot(tc->tk));
        if (tc->tc_start_tok >= 0) mask_logit_id(lg, V, tc->tc_start_tok);
        if (tc->tc_yield_tok >= 0) mask_logit_id(lg, V, tc->tc_yield_tok);
        if (tc->n_think_end == 1) {
            mask_logit_id(lg, V, tc->think_end_ids[0]);
        } else if (tc->n_think_end > 1 && tc->tt.tail_len >= 2 && strstr(tc->tt.tail, "</") != NULL) {
            for (int k = 0; k < tc->n_think_end; k++) mask_logit_id(lg, V, tc->think_end_ids[k]);
        }
    }
}

static int tps_gen_ev_cb(void *ctx, const lfm_gen_ev *ev) {
    if (ev->kind != LFM_GEN_EV_TOKEN) return LFM_GEN_CONT;
    tps_gen_ctx *tc = (tps_gen_ctx *)ctx;
    int32_t tok = ev->u.tok.id;
    int is_eos = tc->tk ? lfm_tok_is_eos(tc->tk, tok) : 0;
    int is_tool_yield = (tc->tk && tc->has_tools && !tc->in_tool_call && tc->tc_yield_tok >= 0 && tok == tc->tc_yield_tok);
    if ((is_eos || is_tool_yield) && !tc->in_tool_call) {
        tc->hit_eos = 1;
        return LFM_GEN_STOP_EOS_ACT;
    }

    const char *raw_str = ev->u.tok.piece ? ev->u.tok.piece : "";
    int raw_len = ev->u.tok.piece_len;
    char buf[256] = { 0 };
    int bl = 0;
    if (tc->tk && !is_eos) {
        bl = lfm_tok_decode(tc->tk, tok, 1, buf, sizeof buf);
        if (bl < 0) bl = 0;
        buf[bl] = 0;
    }

    if (tc->has_tools && !tc->in_tool_call && !tc->in_think) {
        if ((tc->tc_start_tok >= 0 && tok == tc->tc_start_tok) ||
            strstr(raw_str, tc->fmt.tool_open) != NULL || strstr(buf, tc->fmt.tool_open) != NULL) {
            tc->in_tool_call = 1;
            tc->in_think = 0;
            tc->tc_buf.len = 0;
            if (tc->tc_buf.data) tc->tc_buf.data[0] = 0;
            const char *src = strstr(buf, tc->fmt.tool_open) ? buf : raw_str;
            int src_len = (src == buf) ? bl : raw_len;
            const char *tc_in_src = strstr(src, tc->fmt.tool_open);
            if (tc_in_src) {
                size_t offset = (size_t)(tc_in_src - src);
                if (src_len > (int)offset) lfm_sbuf_append(&tc->tc_buf, tc_in_src, (size_t)(src_len - (int)offset));
            } else {
                lfm_sbuf_puts(&tc->tc_buf, tc->fmt.tool_open);
            }
        }
    } else if (tc->in_tool_call && !is_eos) {
        const char *chunk = (bl > 0) ? buf : raw_str;
        int clen = (bl > 0) ? bl : raw_len;
        if (clen > 0) lfm_sbuf_append(&tc->tc_buf, chunk, (size_t)clen);
    }

    tc->phase = tc->in_tool_call ? "tool_call" : (tc->in_think ? "think" : "text");

    if (tc->tk && !tc->in_tool_call && raw_len > 0) {
        if (tc->in_think) tc->think_toks++;
        tc->tt.in_think = tc->in_think;
        lfm_think_tail_update(&tc->tt, raw_str, raw_len, &tc->fmt);
        if (tc->in_think && ((tc->n_think_end == 1 && tok == tc->think_end_ids[0]) || !tc->tt.in_think)) {
            tc->in_think = 0;
            lfm_think_tail_init(&tc->tt, 0);
        } else if (!tc->in_think && tc->tt.in_think) {
            tc->in_think = 1;
            lfm_think_tail_init(&tc->tt, 1);
        }
    } else if (tc->in_think) {
        tc->think_toks++;
    }

    if (tc->mt && !tc->in_tool_call && bl > 0) {
        int cur_n = memtree_cur_node(tc->mt);
        if (tc->in_think) memtree_append_think(tc->mt, cur_n, buf, (size_t)bl);
        else memtree_append_answer(tc->mt, cur_n, buf, (size_t)bl);
    }

    tc->tool_ended = tc->in_tool_call &&
        (is_eos || (tc->tc_end_tok >= 0 && tok == tc->tc_end_tok) ||
         (tc->tc_buf.data && strstr(tc->tc_buf.data, tc->fmt.tool_close) != NULL));
    if (tc->tool_ended && is_eos) tc->hit_eos = 1;
    return LFM_GEN_CONT;
}

int cmd_debug_tps(lfm_model *m, const opts *o) {
    if (!o->prompt && !o->ids) {
        fprintf(stderr, "error: debug tps requires -p PROMPT or --ids ID,...\n");
        return 2;
    }
    lfm_tok *tk = o->prompt ? lfm_tok_new(&m->gguf) : NULL;
    if (o->prompt && !tk) {
        fprintf(stderr, "error: model has no BPE tokenizer in GGUF metadata (use --ids)\n");
        return 1;
    }

    int ctx, topk, penalty_last_n;
    float temp, topp, minp, repeat_penalty;
    opts_resolve_sampling(m, o, 0.1f, &ctx, &temp, &topk, &topp, &minp, &repeat_penalty, &penalty_last_n);
    int max_tokens = o->has_n ? o->n : (o->ids ? 32 : 0);
    int has_tools = (tk && o->tools_flags != 0);
    lfm_memtree *mt = (has_tools && (o->tools_flags & LFM_TOOLS_MEMTREE)) ? memtree_new() : NULL;
    lfm_tools_ctx tools_ctx = { has_tools ? o->tools_flags : 0, mt };
    const int V = m->cfg.n_vocab;

    lfm_engine *e = opts_create_engine(m, o);
    if (!e) { lfm_tok_free(tk); fprintf(stderr, "error: engine init failed\n"); return 1; }

    lfm_session *s = lfm_session_new(e, ctx);
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!s || !lg) {
        free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
        fprintf(stderr, "error: out of memory allocating session (ctx=%d)\n", ctx);
        return 1;
    }

    lfm_sampler sp;
    lfm_sampler_init(&sp, temp, topk, topp, minp, repeat_penalty, penalty_last_n, o->seed);

    struct sigaction sa = { 0 };
    sa.sa_handler = on_sigint;
    sigaction(SIGINT, &sa, NULL);
    g_stop = 0;
    lfm_session_set_abort(s, &g_stop);

    if (o->header) {
        printf("event,turn_step,gen_tok,ctx_pos,tokens,dt_ms,tps,avg_tps,elapsed_s,phase,detail\n");
        fflush(stdout);
    }

    tps_tracker trk = { .t_run0 = now(), .max_pos = o->max_pos };
    int rc = 0;

    lfm_chat_fmt fmt;
    tools_get_chat_fmt(model_chat_style(m), &fmt);
    lfm_think_cfg think_cfg;
    lfm_think_init(&think_cfg, fmt.style, o->think, o->think_effort, o->think_budget);
    int think = think_cfg.enabled;

    if (o->ids) {
        int32_t *ids = NULL;
        int n_ids = parse_ids(o->ids, &ids);
        if (n_ids < 1) {
            fprintf(stderr, "error: invalid --ids '%s'\n", o->ids);
            if (mt) memtree_free(mt);
            free(ids); free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
            return 2;
        }
        rc = feed_ids_tps(s, ids, n_ids, lg, &sp, &trk, 0, 0, "user", "ids");
        free(ids);
    } else {
        int32_t bos = lfm_tok_add_bos(tk) ? lfm_tok_bos(tk) : -1;
        if ((fmt.think_sys_marker && (think || fmt.style == LFM_CHAT_QWEN4)) || has_tools || (o->system && *o->system)) {
            char sys_open[32];
            snprintf(sys_open, sizeof sys_open, fmt.turn_open_fmt, "system");
            const char *sys_texts[14];
            int ns = 0;
            sys_texts[ns++] = sys_open;
            if (fmt.style == LFM_CHAT_QWEN4) {
                sys_texts[ns++] = lfm_qwen4_effort_marker(think_cfg.effort_val);
                if (has_tools || (o->system && *o->system)) sys_texts[ns++] = "\n\n";
            } else if (fmt.think_sys_marker && think) {
                sys_texts[ns++] = fmt.think_sys_marker;
            }
            if (o->system && *o->system && fmt.style == LFM_CHAT_GEMMA4) sys_texts[ns++] = o->system;
            if (has_tools) {
                sys_texts[ns++] = tools_schema_for_style(fmt.style, o->tools_flags);
                const char *path_guide = tools_file_path_guide(o->tools_flags);
                if (path_guide) {
                    sys_texts[ns++] = "\n\n";
                    sys_texts[ns++] = path_guide;
                }
                if (o->tools_flags & LFM_TOOLS_MEMTREE) {
                    sys_texts[ns++] = "\n";
                    sys_texts[ns++] = tools_memtree_sys_guide_for(o->memtree_mode);
                }
                if (fmt.style == LFM_CHAT_QWEN4) {
                    if (o->system && *o->system) sys_texts[ns++] = "\n\n";
                } else if (fmt.style != LFM_CHAT_GEMMA4) {
                    sys_texts[ns++] = "\n";
                }
            }
            if (o->system && *o->system && fmt.style != LFM_CHAT_GEMMA4) sys_texts[ns++] = o->system;
            sys_texts[ns++] = fmt.turn_close;
            rc = feed_texts_tps(s, tk, bos, sys_texts, ns, NULL, &sp, &trk, 0, 0, "system", "init");
            bos = -1;
        }
        if (!rc && mt) {
            memtree_attach_ckpt(mt, 0, lfm_ckpt_save(s), &sp, 0, lfm_session_pos(s), 1);
        }
        if (!rc) {
            if (mt) {
                memtree_begin_user_turn(mt);
                const char *p_texts[3] = {
                    chat_user_open(&fmt),
                    o->prompts[0],
                    fmt.turn_close
                };
                rc = feed_texts_tps(s, tk, bos, p_texts, 3, NULL, &sp, &trk, 0, 0, "user", "prompt");
                if (!rc) {
                    int u = memtree_push_child(mt);
                    memtree_set_user(mt, u, o->prompts[0]);
                    memtree_attach_ckpt(mt, u, lfm_ckpt_save(s), &sp, 0, lfm_session_pos(s), 0);
                    int a = memtree_push_child(mt);
                    char marker[256];
                    memtree_format_marker(mt, a, NULL, NULL, marker, sizeof marker);
                    rc = bench_feed_mt_node(s, tk, &fmt, think, marker, 0, lg, &sp, &trk, 0, 0, "system", "node");
                }
            } else {
                const char *p_texts[3] = {
                    chat_user_open(&fmt),
                    o->prompts[0],
                    chat_user_to_asst_suffix(&fmt, think)
                };
                rc = feed_texts_tps(s, tk, bos, p_texts, 3, lg, &sp, &trk, 0, 0, "user", "prompt");
            }
        }
    }

    if (rc) {
        fprintf(stderr, "error: prompt prefill failed (%d)\n", rc);
        if (mt) memtree_free(mt);
        free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
        return 1;
    }

    int32_t tc_start_tok = -1, tc_end_tok = -1, tc_yield_tok = -1;
    int32_t think_end_ids[8];
    int n_think_end = 0;
    if (tk) {
        if (has_tools) {
            if (lfm_tok_encode(tk, fmt.tool_open, (int)strlen(fmt.tool_open), 1, &tc_start_tok, 1) != 1) tc_start_tok = -1;
            if (lfm_tok_encode(tk, fmt.tool_close, (int)strlen(fmt.tool_close), 1, &tc_end_tok, 1) != 1) tc_end_tok = -1;
            if (fmt.tool_resp_yield &&
                lfm_tok_encode(tk, fmt.tool_resp_yield, (int)strlen(fmt.tool_resp_yield), 1, &tc_yield_tok, 1) != 1) {
                tc_yield_tok = -1;
            }
        }
        n_think_end = lfm_tok_encode(tk, fmt.think_close, (int)strlen(fmt.think_close), 1, think_end_ids, 8);
    }

    int n_turns = o->ids ? 1 : (o->n_prompts > 0 ? o->n_prompts : 1);
    int turn_step = 0;
    int gen = 0;
    int hit_eos = 0;

    for (int p_idx = 0; p_idx < n_turns; p_idx++) {
        int forced_compact_done = 0;
        int deferred_user_prompt = 0;
        int start_in_tool_call = 0;
        if (p_idx > 0) {
            if (g_stop || !hit_eos) break;
            if (max_tokens > 0 && gen >= max_tokens) break;
            if (o->max_pos > 0 && lfm_session_pos(s) >= o->max_pos) break;
            turn_step++;
            char uopen_next[64];
            snprintf(uopen_next, sizeof uopen_next, "%s%s", fmt.turn_close, chat_user_open(&fmt));
            if (mt && o->memtree_max_ctx > 0 &&
                lfm_session_pos(s) >= o->memtree_max_ctx &&
                memtree_cur_node(mt) > 0) {
                memtree_begin_user_turn(mt);
                char notice[512];
                memtree_format_forced_rewind_prompt(mt, lfm_session_pos(s), o->memtree_max_ctx,
                                                    notice, sizeof notice);
                lfm_sbuf pfx;
                lfm_sbuf_init(&pfx);
                lfm_sbuf_puts(&pfx, fmt.turn_close);
                lfm_format_memtree_turn_prefix(&fmt, 0, notice, 0, chat_asst_continue(&fmt, 0), &pfx);
                lfm_sbuf_puts(&pfx, memtree_forced_rewind_call_prefix(fmt.style));
                const char *seg = pfx.data ? pfx.data : "";
                int prc = feed_texts_tps(s, tk, -1, &seg, 1, lg, &sp, &trk,
                                         turn_step, gen, "system", "forced_rewind");
                lfm_sbuf_free(&pfx);
                if (prc != 0) break;
                forced_compact_done = 1;
                deferred_user_prompt = 1;
                start_in_tool_call = 1;
            } else if (mt) {
                memtree_begin_user_turn(mt);
                const char *p_texts[3] = { uopen_next, o->prompts[p_idx], fmt.turn_close };
                if (feed_texts_tps(s, tk, -1, p_texts, 3, NULL, &sp, &trk,
                                   turn_step, gen, "user", "prompt") != 0) {
                    break;
                }
                int u = memtree_push_child(mt);
                memtree_set_user(mt, u, o->prompts[p_idx]);
                memtree_attach_ckpt(mt, u, lfm_ckpt_save(s), &sp, 0, lfm_session_pos(s), 0);
                int a = memtree_push_child(mt);
                char marker[256];
                memtree_format_marker(mt, a, NULL, NULL, marker, sizeof marker);
                int prc = bench_feed_mt_node(s, tk, &fmt, think, marker, 0, lg, &sp, &trk, turn_step, gen, "system", "node");
                if (prc != 0) break;
            } else {
                const char *p_texts[3] = {
                    uopen_next,
                    o->prompts[p_idx],
                    chat_user_to_asst_suffix(&fmt, think)
                };
                if (feed_texts_tps(s, tk, -1, p_texts, 3, lg, &sp, &trk,
                                   turn_step, gen, "user", "prompt") != 0) {
                    break;
                }
            }
        }

        tps_gen_ctx tctx = {
            .tk = tk, .mt = mt, .fmt = fmt, .V = V,
            .has_tools = has_tools, .min_think = o->min_think,
            .tc_start_tok = tc_start_tok, .tc_end_tok = tc_end_tok, .tc_yield_tok = tc_yield_tok,
            .think_end_ids = think_end_ids, .n_think_end = n_think_end,
            .in_think = (!start_in_tool_call && tk && think && fmt.style != LFM_CHAT_GEMMA4) ? 1 : 0,
            .in_tool_call = start_in_tool_call,
            .phase = "text",
        };
        lfm_sbuf_init(&tctx.tc_buf);
        lfm_sbuf_puts(&tctx.tc_buf, start_in_tool_call ? memtree_forced_rewind_call_prefix(fmt.style) : "");
        lfm_think_tail_init(&tctx.tt, tctx.in_think);
        hit_eos = 0;

        lfm_gen_cfg gcfg = {
            .s = s, .tk = tk, .sp = &sp, .lg = lg, .V = V,
            .max_tokens = max_tokens > 0 ? max_tokens : 0,
            .stop_on_eos = 0,
            .pre_sample = tps_pre_sample_cb,
            .on_ev = tps_gen_ev_cb,
            .ctx = &tctx,
        };
        lfm_gen_runner runner;
        lfm_gen_runner_init(&runner, &gcfg);

        while (!g_stop &&
               (max_tokens <= 0 || gen < max_tokens) &&
               (o->max_pos <= 0 || lfm_session_pos(s) < o->max_pos)) {
            double ts0 = now();
            tctx.tool_ended = 0;
            tctx.hit_eos = 0;
            int step_done = lfm_gen_runner_step(&runner);
            if (tctx.hit_eos) { hit_eos = 1; break; }
            if (step_done && runner.stop_reason == LFM_GEN_STOP_FORWARD_ERR) break;
            double ts1 = now();
            double dt = ts1 - ts0;
            gen++;
            trk.total_tg_toks++;
            trk.total_tg_s += dt;
            double avg_tg = (trk.total_tg_s > 0.0) ? ((double)trk.total_tg_toks / trk.total_tg_s) : 0.0;
            emit_tps_csv("tg", turn_step, gen, lfm_session_pos(s),
                         1, dt, avg_tg, ts1 - trk.t_run0, tctx.phase, "");

            if (tctx.in_tool_call && tctx.tool_ended) {
                tctx.in_tool_call = 0;
                if ((max_tokens > 0 && gen >= max_tokens) ||
                    (o->max_pos > 0 && lfm_session_pos(s) >= o->max_pos)) {
                    break;
                }
                tool_call tc = { 0 };
                const char *tcd = tctx.tc_buf.data ? tctx.tc_buf.data : "";
                int parsed = tools_parse_call(tcd, &tc);
                if (!parsed && tools_parse_streaming(tcd, &tc) && tc.func_name && tc.func_name[0]) {
                    parsed = 1;
                }
                tctx.tc_buf.len = 0;
                if (tctx.tc_buf.data) tctx.tc_buf.data[0] = 0;
                if (parsed) {
                    if (mt && !strcmp(tc.func_name, "rewind")) {
                        const char *rw_target = tool_get_param(&tc, "target", "");
                        const char *rw_note = tool_get_param(&tc, "note", "");
                        int cur_n = memtree_cur_node(mt);
                        memtree_add_tool_call(mt, cur_n, "rewind", rw_target);
                        int target_idx = -1;
                        char rw_err[512] = { 0 };
                        if (memtree_validate_rewind(mt, rw_target, &target_idx, rw_err, sizeof rw_err) == 0) {
                            lfm_ckpt *rw_ck = NULL;
                            lfm_sampler rw_sp;
                            int rw_hist_len = 0;
                            char from_path[64] = { 0 };
                            int trc = -1;
                            if (memtree_apply_rewind(mt, target_idx, rw_note, &rw_ck, &rw_sp,
                                                     &rw_hist_len, from_path, sizeof from_path) == 0 &&
                                rw_ck && lfm_ckpt_restore(s, rw_ck) == 0) {
                                sp = rw_sp;
                                int next_n = memtree_push_child(mt);
                                if (next_n >= 0) {
                                    char rw_from[64] = { 0 };
                                    char *rw_note_alloc = memtree_consume_rewind_info_alloc(mt, rw_from, sizeof rw_from);
                                    char *marker = memtree_format_marker_alloc(mt, next_n, rw_from, rw_note_alloc);
                                    lfm_sbuf pfx;
                                    lfm_sbuf_init(&pfx);
                                    if (deferred_user_prompt) {
                                        lfm_format_memtree_turn_only(&fmt, marker ? marker : "", 0, &pfx);
                                    } else {
                                        lfm_format_memtree_turn_prefix(&fmt, think, marker ? marker : "", 0,
                                                                       chat_asst_continue(&fmt, think), &pfx);
                                    }
                                    free(marker);
                                    free(rw_note_alloc);
                                    const char *seg = pfx.data ? pfx.data : "";
                                    turn_step++;
                                    trc = feed_texts_tps(s, tk, -1, &seg, 1,
                                                         deferred_user_prompt ? NULL : lg,
                                                         &sp, &trk,
                                                         turn_step, gen, "tool", "rewind");
                                    lfm_sbuf_free(&pfx);
                                    if (trc == 0 && deferred_user_prompt) {
                                        const char *p_texts[3] = { chat_user_open(&fmt), o->prompts[p_idx], fmt.turn_close };
                                        trc = feed_texts_tps(s, tk, -1, p_texts, 3, NULL, &sp, &trk,
                                                             turn_step, gen, "user", "prompt");
                                        if (trc == 0) {
                                            int u = memtree_push_child(mt);
                                            memtree_set_user(mt, u, o->prompts[p_idx]);
                                            memtree_attach_ckpt(mt, u, lfm_ckpt_save(s), &sp, 0, lfm_session_pos(s), 0);
                                            int a = memtree_push_child(mt);
                                            char m2[256];
                                            memtree_format_marker(mt, a, NULL, NULL, m2, sizeof m2);
                                            trc = bench_feed_mt_node(s, tk, &fmt, think, m2, 0, lg, &sp, &trk,
                                                                     turn_step, gen, "system", "node");
                                        }
                                        deferred_user_prompt = 0;
                                    }
                                }
                            }
                            tool_call_free(&tc);
                            if (trc) break;
                            tctx.in_think = think ? 1 : 0;
                            lfm_think_tail_init(&tctx.tt, tctx.in_think);
                            continue;
                        }
                        turn_step++;
                        lfm_sbuf tres;
                        lfm_sbuf_init(&tres);
                        lfm_format_tool_response(&tres, &fmt, tc.func_name, rw_err, 0, 1);
                        memtree_add_tool_result(mt, cur_n, tc.func_name, rw_err);
                        int trc = feed_tool_tps(s, tk, &fmt, tres.data, rw_err, NULL, NULL,
                                                &sp, &trk, turn_step, gen, tc.func_name);
                        lfm_sbuf_free(&tres);
                        if (!trc) {
                            const lfm_memtree_node *cn = memtree_get_node(mt, cur_n);
                            memtree_attach_ckpt(mt, cur_n, lfm_ckpt_save(s), &sp, 0,
                                                lfm_session_pos(s), (cn && cn->ckpt_name) ? 1 : 0);
                            int next_n = memtree_push_child(mt);
                            char marker[256];
                            memtree_format_marker(mt, next_n, NULL, NULL, marker, sizeof marker);
                            trc = bench_feed_mt_node(s, tk, &fmt, think, marker, 1, lg, &sp, &trk,
                                                     turn_step, gen, "system", "node");
                        }
                        tool_call_free(&tc);
                        if (trc) break;
                        tctx.in_think = think ? 1 : 0;
                        lfm_think_tail_init(&tctx.tt, tctx.in_think);
                        continue;
                    }
                    char *res = malloc(65536);
                    if (!res) { tool_call_free(&tc); break; }
                    tools_execute_ctx(&tools_ctx, &tc, res, 65536);
                    turn_step++;
                    lfm_sbuf tres;
                    lfm_sbuf_init(&tres);
                    lfm_format_tool_response(&tres, &fmt, tc.func_name, res, 0, 1);
                    int trc = 0;
                    int triggered_mid_rewind = 0;
                    if (mt) {
                        int cur_n = memtree_cur_node(mt);
                        memtree_add_tool_call(mt, cur_n, tc.func_name, "");
                        memtree_add_tool_result(mt, cur_n, tc.func_name, res);
                        trc = feed_tool_tps(s, tk, &fmt, tres.data, res, NULL, NULL,
                                            &sp, &trk, turn_step, gen, tc.func_name);
                        if (!trc) {
                            const lfm_memtree_node *cn = memtree_get_node(mt, cur_n);
                            memtree_attach_ckpt(mt, cur_n, lfm_ckpt_save(s), &sp, 0,
                                                lfm_session_pos(s), (cn && cn->ckpt_name) ? 1 : 0);
                            int next_n = memtree_push_child(mt);
                            lfm_sbuf pfx;
                            lfm_sbuf_init(&pfx);
                            if (o->memtree_max_ctx > 0 && !forced_compact_done &&
                                lfm_session_pos(s) >= o->memtree_max_ctx) {
                                forced_compact_done = 1;
                                triggered_mid_rewind = 1;
                                char notice[512];
                                memtree_format_forced_rewind_prompt(mt, lfm_session_pos(s), o->memtree_max_ctx,
                                                                    notice, sizeof notice);
                                lfm_format_memtree_turn_prefix(&fmt, 0, notice, 1, chat_asst_continue(&fmt, 0), &pfx);
                                lfm_sbuf_puts(&pfx, memtree_forced_rewind_call_prefix(fmt.style));
                            } else {
                                char marker[256];
                                memtree_format_marker(mt, next_n, NULL, NULL, marker, sizeof marker);
                                lfm_format_memtree_turn_prefix(&fmt, think, marker, 1, chat_asst_continue(&fmt, think), &pfx);
                            }
                            const char *seg = pfx.data ? pfx.data : "";
                            trc = feed_texts_tps(s, tk, -1, &seg, 1, lg, &sp, &trk,
                                                 turn_step, gen, "system",
                                                 triggered_mid_rewind ? "forced_rewind" : "node");
                            lfm_sbuf_free(&pfx);
                        }
                    } else {
                        const char *continuation = fmt.style == LFM_CHAT_GEMMA4
                            ? (think ? fmt.think_open : NULL) : chat_asst_continue(&fmt, think);
                        trc = feed_tool_tps(s, tk, &fmt, tres.data, res, continuation, lg,
                                            &sp, &trk, turn_step, gen, tc.func_name);
                    }
                    lfm_sbuf_free(&tres);
                    free(res);
                    tool_call_free(&tc);
                    if (trc) break;
                    if (triggered_mid_rewind) {
                        tctx.in_tool_call = 1;
                        tctx.in_think = 0;
                        tctx.tc_buf.len = 0;
                        if (tctx.tc_buf.data) tctx.tc_buf.data[0] = 0;
                        lfm_sbuf_puts(&tctx.tc_buf, memtree_forced_rewind_call_prefix(fmt.style));
                    } else {
                        tctx.in_think = think ? 1 : 0;
                    }
                    lfm_think_tail_init(&tctx.tt, tctx.in_think);
                } else {
                    tool_call_free(&tc);
                    if (tctx.hit_eos) { hit_eos = 1; break; }
                }
            }
        }
        lfm_gen_runner_free(&runner);
        lfm_sbuf_free(&tctx.tc_buf);
        if (mt && hit_eos) {
            int cur_n = memtree_cur_node(mt);
            const lfm_memtree_node *cn = memtree_get_node(mt, cur_n);
            memtree_attach_ckpt(mt, cur_n, lfm_ckpt_save(s), &sp, 0,
                                lfm_session_pos(s), (cn && cn->ckpt_name) ? 1 : 0);
        }
    }

    if (mt) memtree_free(mt);
    free(lg);
    lfm_session_free(s);
    lfm_engine_free(e);
    lfm_tok_free(tk);
    return 0;
}

