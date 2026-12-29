#define _GNU_SOURCE
#include "cli_commands.h"
#include "tok.h"
#include "gen_stream.h"
#include "kv_cache.h"
#include "mem_watch.h"
#include "model_spec.h"
#include "streamer.h"
#include "vision.h"
#include <string.h>
#include <unistd.h>

static void run_moe_trace_cb(void *user, int pos, int n_tok, int phys_layer, int eff_step,
                             int n_expert, int k_used, const int32_t *ids, const float *weights) {
    FILE *fp = (FILE *)user;
    if (!fp || !ids || !weights) return;
    for (int t = 0; t < n_tok; t++) {
        fprintf(fp, "%d\t%d\t%d\t%d\t%d\t", pos + t, phys_layer, eff_step, n_expert, k_used);
        const int32_t *ti = ids + (size_t)t * k_used;
        const float *tw = weights + (size_t)t * k_used;
        for (int k = 0; k < k_used; k++) fprintf(fp, "%s%d", k ? "," : "", ti[k]);
        fputc('\t', fp);
        for (int k = 0; k < k_used; k++) fprintf(fp, "%s%.6g", k ? "," : "", tw[k]);
        fputc('\n', fp);
    }
}

static void run_emit_tok(const char *buf, int bl, spec_src_t src, int display_spec, int is_tty, int is_light) {
    if (bl <= 0) return;
    if (!display_spec || !is_tty || src == SPEC_SRC_NONE) {
        fwrite(buf, 1, (size_t)bl, stdout);
        return;
    }
    const char *bg = streamer_spec_bg(src, is_light, 0);
    int i = 0;
    while (i < bl) {
        if (buf[i] == '\n') {
            fputc('\n', stdout);
            i++;
            continue;
        }
        int j = i;
        while (j < bl && buf[j] != '\n') j++;
        fputs(bg, stdout);
        fwrite(buf + i, 1, (size_t)(j - i), stdout);
        fputs("\033[49m", stdout);
        i = j;
    }
}

typedef struct {
    const xellm_tok *tk;
    int display_spec;
    int is_tty;
    int is_light;
} run_gen_ctx;

static int run_gen_ev_cb(void *ctx, const xellm_gen_ev *ev) {
    if (ev->kind != XELLM_GEN_EV_TOKEN) return XELLM_GEN_CONT;
    const run_gen_ctx *rc = (const run_gen_ctx *)ctx;
    if (rc->tk) {
        if (xellm_tok_is_eos(rc->tk, ev->u.tok.id)) return XELLM_GEN_STOP_EOS_ACT;
        spec_src_t src = (ev->u.tok.spec_src == XELLM_GEN_SRC_NGRAM) ? SPEC_SRC_NGRAM
                       : (ev->u.tok.spec_src != XELLM_GEN_SRC_NONE ? SPEC_SRC_MTP : SPEC_SRC_NONE);
        run_emit_tok(ev->u.tok.piece, ev->u.tok.piece_len, src, rc->display_spec, rc->is_tty, rc->is_light);
    } else {
        printf(" %d", ev->u.tok.id);
    }
    fflush(stdout);
    return XELLM_GEN_CONT;
}

int cmd_run(xellm_model *m, const xellm_cli_opts *o) {
    if (o->n_images && m->cfg.arch == ARCH_QWEN35 && m->cfg.mrope_sections[0]) {
        chat_load_bar progress;
        chat_load_bar_init(&progress, o->model_path, stderr, "xellm ocr", ocr_terminal(STDERR_FILENO, o));
        return cmd_ocr(m, o, &progress);
    }
    xellm_tok *tk = o->prompt ? xellm_tok_new(&m->gguf) : NULL;
    int32_t *ids = NULL; int n = -1;
    if (o->ids) {
        n = parse_ids(o->ids, &ids);
    } else if (o->prompt && tk) {
        int cap = (int)strlen(o->prompt) + 16;
        ids = malloc(sizeof(int32_t) * (size_t)cap);
        int off = 0;
        int32_t bos = xellm_tok_add_bos(tk) ? xellm_tok_bos(tk) : -1;
        if (bos >= 0) ids[off++] = bos;
        int k = xellm_tok_encode(tk, o->prompt, -1, 1, ids + off, cap - off);
        if (bos >= 0 && k > 0 && ids[off] == bos) {
            memmove(ids, ids + 1, sizeof(int32_t) * (size_t)k);
            off = 0;
        }
        n = k >= 0 ? off + k : -1;
    }
    if (n < 1) { fprintf(stderr, "run needs -p PROMPT or --ids a,b,c\n"); free(ids); xellm_tok_free(tk); return 2; }
    const int V = m->cfg.n_vocab;
    int ctx, topk, penalty_last_n;
    float temp, topp, minp, repeat_penalty;
    opts_resolve_sampling(m, o, 0.0f, &ctx, &temp, &topk, &topp, &minp, &repeat_penalty, &penalty_last_n);
    if (ctx < (int64_t)n + o->n_predict) { fprintf(stderr, "--ctx %d too small for %d prompt + %d new tokens\n", ctx, n, o->n_predict); free(ids); xellm_tok_free(tk); return 2; }
    xellm_engine *e = opts_create_engine(m, o);
    xellm_session *s = e ? xellm_session_new(e, ctx) : NULL;
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!s || !lg) { fprintf(stderr, "out of memory / unsupported model dimensions\n"); return 1; }
    xellm_session_set_abort(s, &g_stop);
    FILE *moe_fp = NULL;
    if (o->moe_trace && *o->moe_trace) {
        moe_fp = !strcmp(o->moe_trace, "-") ? stderr : fopen(o->moe_trace, "w");
        if (!moe_fp) {
            fprintf(stderr, "error: cannot open --moe-trace '%s'\n", o->moe_trace);
            free(ids); free(lg); xellm_session_free(s); xellm_engine_free(e); xellm_tok_free(tk);
            return 1;
        }
        fprintf(moe_fp, "# pos\tphys_layer\teff_step\tn_expert\tk_used\texperts\tweights\n");
        xellm_session_set_moe_trace(s, run_moe_trace_cb, moe_fp);
    }
    xellm_dspark_model *dspark_m = NULL;
    int dspark_on = o->dspark;
    if (init_dspark_for_session(m, s, o, &dspark_m, &dspark_on, o->dspark_explicit) < 0) {
        free(ids); free(lg); xellm_session_free(s); xellm_engine_free(e); xellm_tok_free(tk);
        return 1;
    }
    int mtp_on = (!dspark_on || o->mtp_explicit) ? o->mtp : 0;
    if (init_mtp_for_session(m, s, o, &mtp_on, o->mtp_explicit) < 0) {
        xellm_dspark_free(dspark_m);
        free(ids); free(lg); xellm_session_free(s); xellm_engine_free(e); xellm_tok_free(tk);
        return 1;
    }
    xellm_sampler sp; xellm_sampler_init(&sp, temp, topk, topp, minp, repeat_penalty, penalty_last_n, o->seed);
    if (n > 0) xellm_sampler_accept_many(&sp, ids, n);

    if (o->mem_watch) {
        memw_state mw;
        if (memw_init_model(&mw, m, 0) == 0) {
            mw.nthreads = o->threads;
            memw_status mst;
            memw_result mr = memw_sample(&mw, &mst);
            if (mr == MEMW_EVICTED || mr == MEMW_LOW_HEADROOM) {
                memw_rewarm_stats ws;
                memw_rewarm(&mw, NULL, NULL, &ws);
                if (tk) {
                    char sz[32];
                    memw_format_size(ws.warmed_bytes, sz, sizeof sz);
                    fprintf(stderr, "[weights warmed: +%s in %.1fs (%d%% resident)]\n",
                            sz, ws.elapsed_sec, ws.after.res_pct);
                }
            }
            memw_free(&mw);
        }
    }

    double t0 = cli_now();
    int rc = 0;
    if (o->n_images > 0) {
        char mm_buf[1024] = { 0 };
        const char *mm = resolve_mmproj(o, mm_buf, sizeof mm_buf);
        xellm_vision *vis = mm ? xellm_vision_open(mm, o->threads) : NULL;
        if (!vis) {
            fprintf(stderr, "error: --image requires a valid --mmproj vision encoder\n");
            free(ids); free(lg); xellm_session_free(s); xellm_engine_free(e); xellm_tok_free(tk);
            return 1;
        }
        if (xellm_vision_proj_dim(vis) != m->cfg.n_embd) {
            fprintf(stderr, "error: mmproj '%s' projection dim %d != model n_embd %d\n",
                    mm, xellm_vision_proj_dim(vis), m->cfg.n_embd);
            xellm_vision_close(vis);
            free(ids); free(lg); xellm_session_free(s); xellm_engine_free(e); xellm_tok_free(tk);
            return 1;
        }
        xellm_vision_set_max_size(vis, o->image_max_size);
        int pos = 0;
        if (tk && xellm_tok_bos(tk) >= 0 && ids[0] == xellm_tok_bos(tk)) {
            rc = xellm_forward(s, ids, 1, NULL);
            pos = 1;
        }
        const xellm_chat_img_fmt *img_fmt = xellm_get_chat_img_fmt(xellm_model_chat_style(m));
        int32_t tmp_ids[16];
        for (int ii = 0; ii < o->n_images && rc == 0; ii++) {
            xellm_image im;
            float *embd = NULL; int nv = 0, gw = 0, gh = 0;
            if (xellm_image_load_file(o->images[ii], &im) != 0 ||
                xellm_vision_encode(vis, &im, &embd, &nv, &gw, &gh) != 0) {
                fprintf(stderr, "error: failed to load/encode image '%s'\n", o->images[ii]);
                xellm_image_free(&im); free(embd); rc = 1; break;
            }
            xellm_image_free(&im);
            if (tk && img_fmt->user_img_open) {
                int k = xellm_tok_encode(tk, img_fmt->user_img_open, -1, 1, tmp_ids, 16);
                if (k > 0) rc = xellm_forward(s, tmp_ids, k, NULL);
            }
            if (rc == 0 && tk && img_fmt->img_open) {
                int k = xellm_tok_encode(tk, img_fmt->img_open, -1, 1, tmp_ids, 16);
                if (k > 0) rc = xellm_forward(s, tmp_ids, k, NULL);
            }
            if (rc == 0) rc = xellm_session_forward_image(s, embd, nv, gw, gh);
            if (rc == 0 && tk && img_fmt->img_close) {
                int k = xellm_tok_encode(tk, img_fmt->img_close, -1, 1, tmp_ids, 16);
                if (k > 0) rc = xellm_forward(s, tmp_ids, k, NULL);
            }
            free(embd);
        }
        xellm_vision_close(vis);
        if (rc == 0 && n > pos) {
            if (tk && img_fmt->user_text_open) {
                int k = xellm_tok_encode(tk, img_fmt->user_text_open, -1, 1, tmp_ids, 16);
                if (k > 0) rc = xellm_forward(s, tmp_ids, k, NULL);
            }
            if (rc == 0) rc = xellm_forward(s, ids + pos, n - pos, lg);
        } else if (rc == 0 && n == pos) {
            fprintf(stderr, "error: prompt cannot be empty after images\n"); rc = 1;
        }
    } else {
        xellm_kv_cache *disk_cache = NULL;
        int start_off = 0;
        if (o->kv_cache == 1) {
            disk_cache = xellm_kv_cache_open_configured(m, xellm_session_kv_fmt(s),
                xellm_engine_kv_cache_flags(e), o->kv_cache_dir, o->kv_cache_max);
            if (disk_cache && n > 1) {
                int hit = xellm_kv_cache_restore(disk_cache, s, ids, n - 1);
                if (hit > 0) start_off = hit;
            }
        }
        if (disk_cache && n > 1 && start_off < n - 1) {
            int split = xellm_kv_cache_split_hint(disk_cache, s, ids, n - 1, start_off);
            if (split > start_off && split < n - 1) {
                rc = xellm_forward(s, ids + start_off, split - start_off, NULL);
                if (rc == 0) {
                    xellm_kv_cache_save_tok(disk_cache, s, tk, ids, split);
                    start_off = split;
                }
            }
            if (rc == 0) rc = xellm_forward(s, ids + start_off, (n - 1) - start_off, NULL);
            if (rc == 0) xellm_kv_cache_save_tok(disk_cache, s, tk, ids, n - 1);
            if (rc == 0) rc = xellm_forward(s, ids + (n - 1), 1, lg);
        } else {
            rc = xellm_forward(s, ids + start_off, n - start_off, lg);
        }
        xellm_kv_cache_close(disk_cache);
    }
    double t1 = cli_now();
    if (rc) { fprintf(stderr, "forward failed (%d): token id out of range?\n", rc); return 1; }
    if (!tk) printf("generated:");
    float *spec_lg = NULL;
    float *conv_snaps = NULL;
    size_t conv_bytes = 0;
    int spec_alloc_slots = 0;
    int max_mtp = dspark_on ? (o->dspark_draft > 0 ? o->dspark_draft : xellm_dspark_default_draft(s))
                          : (mtp_on ? (o->mtp_draft > 0 ? o->mtp_draft : xellm_mtp_default_draft(m)) : 0);
    if (dspark_on && mtp_on) {
        int md = o->mtp_draft > 0 ? o->mtp_draft : xellm_mtp_default_draft(m);
        if (md > max_mtp) max_mtp = md;
    }
    if (max_mtp > 15) max_mtp = 15;
    int ngram = 0, max_draft = 0;
    xellm_resolve_spec_windows(max_mtp, o->ngram_n, o->ngram_draft, &ngram, &max_draft);
    int max_verify = max_draft > max_mtp ? max_draft : max_mtp;

    if (o->ngram || mtp_on || dspark_on) {
        ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
    }

    int is_tty = isatty(STDOUT_FILENO);
    int is_light = (o->display_spec && is_tty) ? streamer_detect_light_theme() : 0;
    run_gen_ctx rctx = { tk, o->display_spec, is_tty, is_light };
    xellm_gen_cfg gcfg = {
        .session = s, .tok = tk, .sampler = &sp, .logits = lg, .vocab_size = V,
        .max_tokens = o->n_predict,
        .stop_on_eos = 1,
        .ngram_on = o->ngram,
        .ngram_n = o->ngram_n,
        .ngram_draft = o->ngram_draft,
        .mtp_on = mtp_on,
        .dspark_on = dspark_on,
        .max_mtp = max_mtp,
        .mtp_p_min = o->mtp_p_min,
        .spec_lg = spec_lg,
        .conv_snaps = conv_snaps,
        .conv_bytes = conv_bytes,
        .init_hist = ids,
        .init_hist_len = n,
        .on_ev = run_gen_ev_cb,
        .ctx = &rctx,
    };
    xellm_gen_runner runner;
    xellm_gen_runner_init(&runner, &gcfg);
    xellm_gen_runner_run(&runner);
    int gen = runner.gen;
    int spec_draft = runner.spec_draft, spec_accept = runner.spec_accept;
    int mtp_draft = runner.mtp_draft, mtp_accept = runner.mtp_accept;
    xellm_gen_runner_free(&runner);
    double t2 = cli_now();
    char spec_str[128] = { 0 };
    int slen = 0;
    if (o->ngram) {
        if (spec_draft > 0)
            slen += snprintf(spec_str + slen, sizeof spec_str - (size_t)slen, ", ngram %d/%d (%.1f%%)",
                             spec_accept, spec_draft, (100.0 * spec_accept) / spec_draft);
        else
            slen += snprintf(spec_str + slen, sizeof spec_str - (size_t)slen, ", ngram");
    }
    if (mtp_on || dspark_on) {
        const char *lbl = dspark_on ? "dspark" : "mtp";
        if (mtp_draft > 0)
            snprintf(spec_str + slen, sizeof spec_str - (size_t)slen, ", %s %d/%d (%.1f%%)",
                     lbl, mtp_accept, mtp_draft, (100.0 * mtp_accept) / mtp_draft);
        else
            snprintf(spec_str + slen, sizeof spec_str - (size_t)slen, ", %s", lbl);
    }
    fprintf(tk ? stderr : stdout, "\nprefill %d tok in %.3fs (%.1f tok/s)  decode %d tok in %.3fs (%.2f tok/s)  [%s, %d threads%s]\n",
            n, t1 - t0, n / (t1 - t0), gen, t2 - t1, gen > 1 ? (gen - 1) / (t2 - t1) : 0.0,
            xellm_engine_kernel(e), xellm_engine_threads(e), spec_str);
    if (o->profile) xellm_engine_print_profile(e, stderr);
    if (moe_fp && moe_fp != stderr) fclose(moe_fp);
    free(spec_lg); free(conv_snaps);
    free(lg); free(ids); xellm_tok_free(tk); xellm_session_free(s); xellm_dspark_free(dspark_m); xellm_engine_free(e);
    return 0;
}
