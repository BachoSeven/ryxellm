#define _GNU_SOURCE
#include "engine.h"
#include "pool.h"
#include "registry.h"
#include "tok.h"
#include "chat_fmt.h"
#include "streamer.h"
#include "cli_opts.h"
#include "kv_cache.h"
#include "chat_ui.h"
#include "cmd_bench.h"
#include "cmd_cache.h"
#include "memtree.h"
#include "gen_stream.h"
#include "sbuf.h"
#include "vendor/stb_ds.h"
#include "serve.h"
#include "vision.h"
#include "ocr_output.h"
#include <readline/readline.h>
#include <readline/history.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <locale.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

volatile sig_atomic_t g_stop = 0;
int g_sig_pipe[2] = { -1, -1 };

void on_sigint(int sig) {
    (void)sig;
    g_stop = 1;
    if (g_sig_pipe[1] >= 0) {
        int saved = errno;
        ssize_t r = write(g_sig_pipe[1], "I", 1);
        (void)r;
        errno = saved;
    }
}

int make_nonblock_pipe(int fds[2]) {
    if (pipe(fds) != 0) return -1;
    for (int i = 0; i < 2; i++) {
        int fl = fcntl(fds[i], F_GETFL, 0);
        if (fl >= 0) (void)fcntl(fds[i], F_SETFL, fl | O_NONBLOCK);
        int fdfl = fcntl(fds[i], F_GETFD, 0);
        if (fdfl >= 0) (void)fcntl(fds[i], F_SETFD, fdfl | FD_CLOEXEC);
    }
    return 0;
}

void drain_pipe_fd(int fd) {
    if (fd < 0) return;
    char tmp[64];
    while (read(fd, tmp, sizeof tmp) > 0) {}
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }



xellm_engine *opts_create_engine(const xellm_model *m, const xellm_cli_opts *o) {
    xellm_engine_cfg cfg = xellm_engine_cfg_default();
    cfg.nthreads = o->threads;
    cfg.max_batch = o->batch;
    cfg.pin = o->pin;
    cfg.fp16 = o->fp16;
    cfg.act_f16 = o->act_f16;
    cfg.act_f32 = o->act_f32;
    cfg.kv_f16 = o->kv_f16;
    cfg.kv_tq4 = o->kv_tq4;
    cfg.gpu_mode = o->gpu;
    cfg.gpu_min_n = o->gpu_min_n;
    cfg.gpu_head = o->gpu_head;
    cfg.gpu_tg = o->gpu_tg;
    cfg.profile = o->profile;
    cfg.cpu_list = o->cpu_list;
    return xellm_engine_create(m, &cfg);
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
double median(double *v, int n) { qsort(v, (size_t)n, sizeof *v, cmp_d); return v[n / 2]; }

const char *resolve_mmproj(const xellm_cli_opts *o, char *buf, size_t cap) {
    if (o->mmproj && *o->mmproj) return o->mmproj;
    if (o->model_path && xellm_vision_find_mmproj(o->model_path, buf, cap) == 0) return buf;
    return NULL;
}

static const char *resolve_dspark_file(const xellm_cli_opts *o, char *buf, size_t cap) {
    if (o && o->dspark_file && *o->dspark_file) return o->dspark_file;
    if (o && o->model_path && *o->model_path &&
        xellm_find_spec_gguf(o->model_path, "dspark-", buf, cap) == 0) {
        return buf;
    }
    return NULL;
}

static inline int model_has_embedded_nextn(const xellm_model *m) {
    return m && xellm_arch_profile_for(m)->has_embedded_nextn && m->cfg.nextn_layer >= 0;
}

static const char *resolve_mtp_file(const xellm_model *m, const xellm_cli_opts *o, char *buf, size_t cap) {
    if (o && o->mtp_file && *o->mtp_file) return o->mtp_file;
    if (!m || model_has_embedded_nextn(m)) return NULL;
    if (!o || !o->model_path || !*o->model_path || m->cfg.arch != ARCH_GEMMA4) return NULL;
    if (xellm_find_spec_gguf(o->model_path, "mtp-", buf, cap) == 0) return buf;
    return NULL;
}

int model_has_dspark_available(const xellm_model *m, const xellm_cli_opts *o) {
    (void)m;
    if (!o) return 0;
    char buf[1024];
    return resolve_dspark_file(o, buf, sizeof buf) != NULL;
}

int init_dspark_for_session(xellm_model *m, xellm_session *s, const xellm_cli_opts *o,
                            xellm_dspark_model **dm_out, int *dspark_enabled, int warn_if_missing) {
    (void)m;
    if (!dspark_enabled || !*dspark_enabled) return 0;
    if (xellm_session_has_dspark(s)) return 1;
    if (dm_out && *dm_out) {
        if (xellm_session_attach_dspark(s, *dm_out) != 0) {
            if (o && o->dspark_file && *o->dspark_file) {
                fprintf(stderr, "error: failed to attach DSpark '%s'\n", o->dspark_file);
                return -1;
            }
            if (warn_if_missing)
                fprintf(stderr, "warning: DSpark attach failed; disabling DSpark\n");
            *dspark_enabled = 0;
            return 0;
        }
        return 1;
    }
    char ds_buf[1024] = { 0 }, derr[256] = { 0 };
    const char *dpath = resolve_dspark_file(o, ds_buf, sizeof ds_buf);
    if (!dpath) {
        if (warn_if_missing)
            fprintf(stderr, "warning: --dspark requested but no companion dspark-*.gguf found; disabling DSpark\n");
        *dspark_enabled = 0;
        return 0;
    }
    xellm_dspark_model *dm = xellm_dspark_load(dpath, derr, sizeof derr);
    if (!dm || xellm_session_attach_dspark(s, dm) != 0) {
        xellm_dspark_free(dm);
        if (o && o->dspark_file && *o->dspark_file) {
            fprintf(stderr, "error: failed to load/attach DSpark '%s'%s%s\n",
                    o->dspark_file, derr[0] ? ": " : "", derr);
            return -1;
        }
        if (warn_if_missing)
            fprintf(stderr, "warning: DSpark load/attach failed (%s); disabling DSpark\n",
                    derr[0] ? derr : "incompatible model");
        *dspark_enabled = 0;
        return 0;
    }
    if (dm_out) *dm_out = dm;
    return 1;
}

int model_has_mtp_available(const xellm_model *m, const xellm_cli_opts *o) {
    if (!m) return 0;
    if (m->mtp.kind != XELLM_MTP_NONE) return 1;
    if (model_has_embedded_nextn(m)) return 1;
    char buf[1024];
    if (o && resolve_mtp_file(m, o, buf, sizeof buf) != NULL) return 1;
    return 0;
}

int init_mtp_for_session(xellm_model *m, xellm_session *s, const xellm_cli_opts *o, int *mtp_enabled, int warn_if_missing) {
    if (!*mtp_enabled) return 0;
    if (m->mtp.kind == XELLM_MTP_NONE) {
        char mtp_buf[1024] = { 0 }, err[256] = { 0 };
        const char *mpath = resolve_mtp_file(m, o, mtp_buf, sizeof mtp_buf);
        if (!mpath && !model_has_embedded_nextn(m)) {
            if (o->mtp_file && *o->mtp_file) {
                fprintf(stderr, "error: MTP file '%s' not found\n", o->mtp_file);
                return -1;
            }
            if (warn_if_missing)
                fprintf(stderr, "warning: --mtp requested but no embedded NextN or companion mtp-*.gguf found; disabling MTP\n");
            *mtp_enabled = 0;
            return 0;
        }
        if (xellm_model_load_mtp(m, mpath, err, sizeof err) != 0) {
            if (warn_if_missing)
                fprintf(stderr, "warning: MTP load failed (%s); disabling MTP\n", err);
            *mtp_enabled = 0;
            return 0;
        }
    }
    xellm_session_set_mtp(s, 1);
    if (!xellm_session_has_mtp(s)) { *mtp_enabled = 0; return 0; }
    return 1;
}

int ensure_spec_bufs(const xellm_session *s, int V, int need_slots,
                            float **spec_lg, float **conv_snaps, size_t *conv_bytes, int *alloc_slots) {
    if (*spec_lg && *conv_snaps && *alloc_slots >= need_slots) return 0;
    size_t cb = xellm_session_conv_bytes(s);
    float *n_lg = realloc(*spec_lg, sizeof(float) * (size_t)V * (size_t)need_slots);
    if (!n_lg) return -1;
    *spec_lg = n_lg;
    size_t snap_sz = cb > 0 ? cb * (size_t)need_slots : 64;
    float *n_cs = realloc(*conv_snaps, snap_sz);
    if (!n_cs) return -1;
    *conv_snaps = n_cs;
    *conv_bytes = cb;
    *alloc_slots = need_slots;
    return 0;
}

void opts_resolve_sampling(const xellm_model *m, const xellm_cli_opts *o, float fallback_temp,
                           int *ctx_out, float *temp_out, int *topk_out,
                           float *topp_out, float *minp_out,
                           float *repeat_pen_out, int *penalty_last_n_out) {
    (void)fallback_temp;
    const xellm_config *c = m ? &m->cfg : NULL;
    if (ctx_out) *ctx_out = (o->ctx > 0) ? o->ctx : (c ? c->n_ctx : 0);
    if (temp_out) *temp_out = o->has_temp ? o->temp : ((c && c->has_def_temp) ? c->def_temp : 0.0f);
    if (topk_out) *topk_out = (o->topk >= 0) ? o->topk : ((c && c->has_def_topk) ? c->def_topk : 0);
    if (topp_out) *topp_out = (o->topp >= 0.0f) ? o->topp : ((c && c->has_def_topp) ? c->def_topp : 1.0f);
    if (minp_out) *minp_out = (o->minp >= 0.0f) ? o->minp : ((c && c->has_def_minp) ? c->def_minp : 0.0f);
    if (repeat_pen_out) *repeat_pen_out = (o->repeat_penalty > 0.0f) ? o->repeat_penalty : ((c && c->has_def_repeat_penalty) ? c->def_repeat_penalty : 1.0f);
    if (penalty_last_n_out) *penalty_last_n_out = (o->penalty_last_n >= 0) ? o->penalty_last_n : ((c && c->has_def_penalty_last_n) ? c->def_penalty_last_n : 0);
}

static int cmd_serve(xellm_model *m, const xellm_cli_opts *o) {
    xellm_tok *tk = xellm_tok_new(&m->gguf);
    if (!tk) {
        fprintf(stderr, "error: model has no BPE tokenizer in GGUF metadata\n");
        return 1;
    }
    int ctx, topk, penalty_last_n;
    float temp, topp, minp, repeat_penalty;
    opts_resolve_sampling(m, o, 0.1f, &ctx, &temp, &topk, &topp, &minp, &repeat_penalty, &penalty_last_n);

    xellm_engine *e = opts_create_engine(m, o);
    if (!e) {
        xellm_tok_free(tk);
        fprintf(stderr, "error: engine init failed\n");
        return 1;
    }

    char default_name[256] = { 0 };
    const char *mname = o->model_name;
    if (!mname || !*mname) {
        const char *base = o->model_path ? strrchr(o->model_path, '/') : NULL;
        base = base ? base + 1 : (o->model_path ? o->model_path : "lfm3");
        snprintf(default_name, sizeof default_name, "%s", base);
        size_t len = strlen(default_name);
        if (len > 5 && !strcasecmp(default_name + len - 5, ".gguf")) {
            default_name[len - 5] = '\0';
        }
        mname = default_name;
    }

    char dspark_buf[1024] = { 0 };
    const char *dspark_file = o->dspark ? resolve_dspark_file(o, dspark_buf, sizeof dspark_buf) : o->dspark_file;
    int dspark_on = o->dspark;
    if (dspark_on && !dspark_file) {
        if (o->dspark_explicit)
            fprintf(stderr, "warning: --dspark requested but no companion dspark-*.gguf found; disabling DSpark\n");
        dspark_on = 0;
    }

    char mtp_buf[1024] = { 0 };
    const char *mtp_file = o->mtp ? resolve_mtp_file(m, o, mtp_buf, sizeof mtp_buf) : o->mtp_file;
    int mtp_on = (!dspark_on || o->mtp_explicit) ? o->mtp : 0;
    if (mtp_on && m->mtp.kind == XELLM_MTP_NONE) {
        if (!mtp_file && !model_has_embedded_nextn(m)) {
            if (o->mtp_file && *o->mtp_file) {
                fprintf(stderr, "error: MTP file '%s' not found\n", o->mtp_file);
                xellm_engine_free(e);
                xellm_tok_free(tk);
                return 1;
            }
            if (o->mtp_explicit)
                fprintf(stderr, "warning: --mtp requested but no embedded NextN or companion mtp-*.gguf found; disabling MTP\n");
            mtp_on = 0;
        } else {
            char err[256] = { 0 };
            if (xellm_model_load_mtp(m, mtp_file, err, sizeof err) != 0) {
                if (o->mtp_explicit)
                    fprintf(stderr, "warning: MTP load failed (%s); disabling MTP\n", err);
                mtp_on = 0;
            }
        }
    }

    char mm_buf[1024] = { 0 };
    xellm_serve_cfg cfg = {
        .host = o->host,
        .port = o->port,
        .model_name = mname,
        .mmproj_path = resolve_mmproj(o, mm_buf, sizeof mm_buf),
        .image_max_size = o->image_max_size,
        .system_prompt = o->system,
        .think = o->think,
        .raw = o->raw,
        .verbose = o->verbose,
        .max_tokens = o->has_n ? o->n_predict : 0,
        .temp = temp,
        .top_k = topk,
        .top_p = topp,
        .min_p = minp,
        .repeat_penalty = repeat_penalty,
        .penalty_last_n = penalty_last_n,
        .seed = o->seed,
        .mtp = mtp_on,
        .mtp_explicit = o->mtp_explicit,
        .mtp_draft = o->mtp_draft,
        .mtp_p_min = o->mtp_p_min,
        .dspark = dspark_on,
        .kv_cache = o->kv_cache,
        .kv_cache_dir = o->kv_cache_dir,
        .kv_cache_max = o->kv_cache_max,
        .dspark_explicit = o->dspark_explicit,
        .dspark_draft = o->dspark_draft,
        .profile = o->profile,
        .mtp_file = mtp_file,
        .dspark_file = dspark_file
    };

    int rc = xellm_serve_run(e, m, tk, ctx, &cfg);
    xellm_engine_free(e);
    xellm_tok_free(tk);
    return rc;
}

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

static int ocr_terminal(int fd, const xellm_cli_opts *o) {
    const char *term = getenv("TERM");
    return !o->raw && isatty(fd) && (!term || strcmp(term, "dumb"));
}

static void ocr_vision_progress(void *opaque, int step, int total) {
    chat_load_bar_update_ex(opaque, 66, 24, step, total, "encoding image");
}

static int ocr_session_pos(const void *session) {
    return xellm_session_pos(session);
}

static int cmd_ocr(xellm_model *m, const xellm_cli_opts *o, chat_load_bar *progress) {
    if (m->cfg.arch != ARCH_QWEN35 || !m->cfg.mrope_sections[0] ||
        o->n_images != 1 || o->ids || (o->has_n && o->n_predict < 1)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: OCR requires a Qwen3.5 vision model, one --image, and a positive output limit\n");
        return 2;
    }

    chat_load_bar_update(progress, 66, "loading projector");
    char mm_buf[1024];
    const char *mm = resolve_mmproj(o, mm_buf, sizeof mm_buf);
    xellm_vision *vision = mm ? xellm_vision_open_qwen(mm, o->threads) : NULL;
    xellm_image image = {0};
    xellm_tok *tok = NULL;
    xellm_engine *engine = NULL;
    xellm_session *session = NULL;
    float *embd = NULL, *logits = NULL;
    char *suffix = NULL, *stem = NULL, *output_md = NULL;
    xellm_sbuf markdown = {0};
    xellm_ocr_stream live = { .image = &image };
    int streaming = 0;
    const int tty = ocr_terminal(STDOUT_FILENO, o);
    int32_t *tail = NULL;
    int result = 1;
    if (!vision || xellm_vision_proj_dim(vision) != m->cfg.n_embd) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: OCR requires a matching Qwen vision projector (--mmproj)\n");
        goto done;
    }
    if (o->ocr_dir || o->ocr_output_md) {
        const char *input = o->images[0];
        const char *base = strrchr(input, '/');
        base = base ? base + 1 : input;
        const char *dot = strrchr(base, '.');
        const char *end = dot && dot != base ? dot : base + strlen(base);
        if (end == base || !strcmp(base, ".") || !strcmp(base, "..")) {
            chat_load_bar_clear(progress);
            fprintf(stderr, "error: cannot derive an OCR output path from the image filename\n");
            goto done;
        }
        if (o->ocr_dir) {
            stem = strndup(base, (size_t)(end - base));
            if (!stem) {
                fprintf(stderr, "error: cannot allocate OCR output path\n");
                goto done;
            }
            if (access(stem, F_OK) == 0) {
                chat_load_bar_clear(progress);
                fprintf(stderr, "error: OCR output directory '%s' already exists\n", stem);
                goto done;
            }
        }
        if (o->ocr_output_md) {
            const size_t len = (size_t)(end - input);
            output_md = malloc(len + sizeof ".md");
            if (!output_md) {
                fprintf(stderr, "error: cannot allocate OCR output path\n");
                goto done;
            }
            memcpy(output_md, input, len);
            memcpy(output_md + len, ".md", sizeof ".md");
            struct stat st;
            if (lstat(output_md, &st) == 0) {
                chat_load_bar_clear(progress);
                fprintf(stderr, "error: OCR output file '%s' already exists\n", output_md);
                goto done;
            }
        }
    }
    if (xellm_image_load_file(o->images[0], &image)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot load image '%s'\n", o->images[0]);
        goto done;
    }
    xellm_vision_set_max_size(vision, o->has_image_max_size ? o->image_max_size : 2048);
    xellm_vision_set_abort(vision, &g_stop);
    if (progress->enabled) xellm_vision_set_progress(vision, ocr_vision_progress, progress);

    const char *instruction = o->prompt ? o->prompt : "grounding";
    const char *assistant = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    size_t suffix_size = strlen(instruction) + strlen(assistant) + 1;
    suffix = malloc(suffix_size);
    tail = malloc(suffix_size * sizeof *tail);
    tok = xellm_tok_new(&m->gguf);
    if (!suffix || !tail || !tok) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot initialize OCR prompt\n");
        goto done;
    }
    snprintf(suffix, suffix_size, "%s%s", instruction, assistant);
    int32_t prefix[32], vision_end;
    int np = xellm_tok_encode(tok, "<|im_start|>user\n<|vision_start|>", -1, 1, prefix, 32);
    int ns = xellm_tok_encode(tok, suffix, -1, 1, tail, (int)suffix_size);
    if (np < 1 || ns < 1 || xellm_tok_encode(tok, "<|vision_end|>", -1, 1, &vision_end, 1) != 1) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot tokenize OCR prompt\n");
        goto done;
    }
    int ctx = o->ctx > 0 ? o->ctx : 18000;
    int max_tokens = o->has_n ? o->n_predict : 4096;
    int nv = 0, width, height;
    xellm_vision_target_size(vision, image.width, image.height, NULL, NULL, &nv);
    if ((int64_t)np + nv + 1 + ns + max_tokens > ctx) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: --ctx %d is too small for the OCR prompt and output limit\n", ctx);
        goto done;
    }
    if (xellm_vision_encode(vision, &image, &embd, &nv, &width, &height)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot encode OCR image\n");
        goto done;
    }
    chat_load_bar_update(progress, 91, "preparing decoder");
    engine = opts_create_engine(m, o);
    if (engine) {
        session = xellm_session_new(engine, ctx);
    }
    logits = malloc((size_t)m->cfg.n_vocab * sizeof(float));
    if (!session || !logits) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot allocate OCR session\n");
        goto done;
    }
    xellm_session_set_abort(session, &g_stop);
    chat_load_bar_update(progress, 94, "prefill");
    double prefill_start = now();
    if (xellm_forward(session, prefix, np, NULL) ||
        xellm_forward_qwen_image(session, embd, width, height) ||
        xellm_forward(session, &vision_end, 1, NULL) ||
        xellm_forward(session, tail, ns, logits)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: OCR prefill failed\n");
        goto done;
    }

    double gen_start = now();
    chat_load_bar_update(progress, 100, "ready");
    chat_load_bar_clear(progress);
    if (tty) {
        int prefill_tokens = xellm_session_pos(session);
        streamer_init(&live.renderer, stdout, 1, 0, 0, prefill_tokens,
                      prefill_tokens / (gen_start - prefill_start), ctx, ocr_session_pos, session, gen_start);
        live.renderer.title = "xellm ocr";
        live.renderer.preserve_math = 1;
        streaming = 1;
    }

    xellm_sampler sampler;
    xellm_sampler_init(&sampler, o->has_temp ? o->temp : 0.0f, 0, 1.0f, 0.0f, 1.0f, 0, o->seed);
    for (int i = 0; i < max_tokens && !g_stop; i++) {
        int32_t id = xellm_sample(&sampler, logits, m->cfg.n_vocab);
        if (xellm_tok_is_eos(tok, id)) break;
        char piece[256];
        int len = xellm_tok_decode(tok, id, 0, piece, sizeof piece);
        if (len > 0 && (stem || output_md || !tty) && xellm_sbuf_append(&markdown, piece, (size_t)len)) {
            chat_load_bar_clear(progress);
            fprintf(stderr, "error: cannot buffer OCR output\n");
            goto done;
        }
        if (streaming && len > 0) {
            if (xellm_ocr_stream_write(&live, piece, len)) {
                xellm_ocr_stream_finish(&live);
                streaming = 0;
                fprintf(stderr, "error: cannot render OCR output\n");
                goto done;
            }
            if (now() - live.renderer.t_last_stat >= 0.10) {
                streamer_draw_footer(&live.renderer, i + 1);
                fflush(stdout);
            }
        }
        if (i + 1 < max_tokens && xellm_forward(session, &id, 1, logits)) {
            if (streaming) {
                xellm_ocr_stream_finish(&live);
                streaming = 0;
            }
            fprintf(stderr, "error: OCR decode failed\n");
            goto done;
        }
    }
    if (streaming) {
        xellm_ocr_stream_finish(&live);
        streaming = 0;
    }
    const char *text = markdown.data ? markdown.data : "";
    if ((stem || !tty) && xellm_ocr_write(text, &image, stem)) {
        fprintf(stderr, "error: cannot write OCR output\n");
        goto done;
    }
    if (output_md && xellm_ocr_write_file(text, &image, output_md)) {
        fprintf(stderr, "error: cannot write OCR output '%s': %s\n", output_md, strerror(errno));
        goto done;
    }
    if (output_md) fprintf(stderr, "OCR output: %s\n", output_md);
    result = 0;
done:
    chat_load_bar_clear(progress);
    xellm_sbuf_free(&markdown);
    free(stem);
    free(output_md);
    free(logits);
    xellm_session_free(session);
    xellm_engine_free(engine);
    free(tail);
    free(suffix);
    xellm_tok_free(tok);
    free(embd);
    xellm_image_free(&image);
    xellm_vision_close(vision);
    return result;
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

static int cmd_run(xellm_model *m, const xellm_cli_opts *o) {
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
    if (ctx < n + o->n_predict) { fprintf(stderr, "--ctx %d too small for %d prompt + %d new tokens\n", ctx, n, o->n_predict); free(ids); xellm_tok_free(tk); return 2; }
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
    double t0 = now();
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
        xellm_vision_set_max_size(vis, o->image_max_size);
        int pos = 0;
        if (tk && xellm_tok_bos(tk) >= 0 && ids[0] == xellm_tok_bos(tk)) {
            rc = xellm_forward(s, ids, 1, NULL);
            pos = 1;
        }
        int32_t vs_tok = -1, ve_tok = -1;
        if (tk) {
            xellm_tok_encode(tk, "<|vision_start|>", 16, 1, &vs_tok, 1);
            xellm_tok_encode(tk, "<|vision_end|>", 14, 1, &ve_tok, 1);
        }
        for (int ii = 0; ii < o->n_images && rc == 0; ii++) {
            xellm_image im;
            float *embd = NULL; int nv = 0;
            if (xellm_image_load_file(o->images[ii], &im) != 0 ||
                xellm_vision_encode(vis, &im, &embd, &nv, NULL, NULL) != 0) {
                fprintf(stderr, "error: failed to load/encode image '%s'\n", o->images[ii]);
                xellm_image_free(&im); free(embd); rc = 1; break;
            }
            xellm_image_free(&im);
            if (vs_tok >= 0) rc = xellm_forward(s, &vs_tok, 1, NULL);
            if (rc == 0) rc = xellm_forward_embd(s, embd, nv, NULL);
            if (rc == 0 && ve_tok >= 0) rc = xellm_forward(s, &ve_tok, 1, NULL);
            free(embd);
        }
        xellm_vision_close(vis);
        if (rc == 0 && n > pos) rc = xellm_forward(s, ids + pos, n - pos, lg);
        else if (rc == 0 && n == pos) { fprintf(stderr, "error: prompt cannot be empty after images\n"); rc = 1; }
    } else {
        xellm_kv_cache *disk_cache = NULL;
        int start_off = 0;
        if (o->kv_cache == 1 && n > 1) {
            uint64_t max_b = XELLM_KV_CACHE_DEFAULT_MAX_BYTES;
            if (o->kv_cache_max && *o->kv_cache_max) {
                if (xellm_kv_cache_parse_size(o->kv_cache_max, &max_b) != 0) max_b = XELLM_KV_CACHE_DEFAULT_MAX_BYTES;
            }
            disk_cache = xellm_kv_cache_open(m, xellm_session_kv_fmt(s), xellm_engine_kv_cache_flags(e), o->kv_cache_dir, max_b);
            if (disk_cache) {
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
    double t1 = now();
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
    double t2 = now();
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

static char *read_entire_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[rd] = 0;
    if (len_out) *len_out = rd;
    return buf;
}

static int parse_ids_flex(const char *s, int32_t **out) {
    int cap = 64, n = 0;
    int32_t *v = malloc(sizeof(int32_t) * (size_t)cap);
    if (!v) return -1;
    const char *p = s;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',') p++;
        if (!*p) break;
        char *e = NULL;
        long x = strtol(p, &e, 10);
        if (e == p) { free(v); return -1; }
        if (n == cap) {
            cap *= 2;
            int32_t *nv = realloc(v, sizeof(int32_t) * (size_t)cap);
            if (!nv) { free(v); return -1; }
            v = nv;
        }
        v[n++] = (int32_t)x;
        p = e;
    }
    *out = v;
    return n;
}

static int32_t argmax_f32(const float *v, int n) {
    int32_t best = 0;
    float bv = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    return best;
}

static int cmd_logits(xellm_model *m, const xellm_cli_opts *o) {
    xellm_tok *tk = NULL;
    int32_t *ids = NULL;
    int n = -1;
    char *file_buf = NULL;
    if (o->ids_file) {
        file_buf = read_entire_file(o->ids_file, NULL);
        if (!file_buf) { fprintf(stderr, "error: cannot read --ids-file '%s'\n", o->ids_file); return 1; }
        n = parse_ids_flex(file_buf, &ids);
    } else if (o->ids) {
        n = parse_ids_flex(o->ids, &ids);
    } else if (o->prompt_file || o->prompt) {
        const char *ptxt = o->prompt;
        size_t plen = 0;
        if (o->prompt_file) {
            file_buf = read_entire_file(o->prompt_file, &plen);
            if (!file_buf) { fprintf(stderr, "error: cannot read --prompt-file '%s'\n", o->prompt_file); return 1; }
            ptxt = file_buf;
        } else {
            plen = strlen(ptxt);
        }
        tk = xellm_tok_new(&m->gguf);
        if (!tk) { fprintf(stderr, "error: model has no BPE tokenizer\n"); free(file_buf); return 1; }
        int cap = (int)plen + 16;
        ids = malloc(sizeof(int32_t) * (size_t)cap);
        if (!ids) { free(file_buf); xellm_tok_free(tk); return 1; }
        int off = 0;
        int32_t bos = xellm_tok_add_bos(tk) ? xellm_tok_bos(tk) : -1;
        if (bos >= 0) ids[off++] = bos;
        int k = xellm_tok_encode(tk, ptxt, (int)plen, 1, ids + off, cap - off);
        if (k < 0) {
            n = -1;
        } else {
            if (bos >= 0 && k > 0 && ids[off] == bos) {
                memmove(ids, ids + 1, sizeof(int32_t) * (size_t)k);
                off = 0;
            }
            n = off + k;
        }
    }
    free(file_buf);
    if (n < 1) {
        fprintf(stderr, "error: logits requires -p/--prompt, --prompt-file, --ids, or --ids-file\n");
        free(ids); xellm_tok_free(tk);
        return 2;
    }

    if (o->dump_tokens) {
        FILE *out = o->out_path ? fopen(o->out_path, "wb") : stdout;
        if (!out) { fprintf(stderr, "error: cannot open '%s'\n", o->out_path); free(ids); xellm_tok_free(tk); return 1; }
        fprintf(out, "{\"n_tokens\": %d, \"tokens\": [", n);
        for (int i = 0; i < n; i++) fprintf(out, "%s%d", i ? ", " : "", ids[i]);
        fprintf(out, "]}\n");
        if (o->out_path) fclose(out);
        free(ids); xellm_tok_free(tk);
        return 0;
    }

    if (!o->out_path || o->gen < 0) {
        fprintf(stderr, "error: logits requires -o FILE (and --gen >= 0)\n");
        free(ids); xellm_tok_free(tk);
        return 2;
    }

    const int V = m->cfg.n_vocab;
    int ctx = 0;
    opts_resolve_sampling(m, o, 0.0f, &ctx, NULL, NULL, NULL, NULL, NULL, NULL);
    if (ctx < n + o->gen) {
        fprintf(stderr, "error: --ctx %d too small for %d prompt + %d gen tokens\n", ctx, n, o->gen);
        free(ids); xellm_tok_free(tk);
        return 2;
    }

    xellm_engine *e = opts_create_engine(m, o);
    xellm_session *s = e ? xellm_session_new(e, ctx) : NULL;
    const int n_prompt_out = o->all_pos ? n : 1;
    const int n_pos = n_prompt_out + o->gen;
    float *lg_all = malloc(sizeof(float) * (size_t)n_pos * (size_t)V);
    int32_t *out_ids = malloc(sizeof(int32_t) * (size_t)n_pos);
    if (!s || !lg_all || !out_ids) {
        fprintf(stderr, "error: out of memory allocating %d x %d logits\n", n_pos, V);
        free(out_ids); free(lg_all); free(ids); xellm_tok_free(tk);
        xellm_session_free(s); xellm_engine_free(e);
        return 1;
    }

    int rc;
    if (o->all_pos) {
        for (int i = 0; i < n; i++) out_ids[i] = ids[i];
        rc = xellm_forward_spec(s, ids, n, lg_all, NULL);
    } else {
        out_ids[0] = ids[n - 1];
        rc = xellm_forward(s, ids, n, lg_all);
    }
    for (int g = 0; rc == 0 && g < o->gen; g++) {
        int32_t nxt = argmax_f32(lg_all + (size_t)(n_prompt_out + g - 1) * (size_t)V, V);
        out_ids[n_prompt_out + g] = nxt;
        rc = xellm_forward(s, &nxt, 1, lg_all + (size_t)(n_prompt_out + g) * (size_t)V);
    }

    int write_err = 0;
    if (rc == 0) {
        FILE *f = fopen(o->out_path, "wb");
        if (!f) {
            write_err = 1;
        } else {
            int32_t hdr[4] = { n_pos, V, n_prompt_out, o->gen };
            if (fwrite("XELLMLG1", 1, 8, f) != 8 ||
                fwrite(hdr, sizeof(int32_t), 4, f) != 4 ||
                fwrite(out_ids, sizeof(int32_t), (size_t)n_pos, f) != (size_t)n_pos ||
                fwrite(lg_all, sizeof(float), (size_t)n_pos * (size_t)V, f) != (size_t)n_pos * (size_t)V) {
                write_err = 1;
            }
            if (fclose(f) != 0) write_err = 1;
        }
    }
    if (rc == 0 && !write_err) {
        fprintf(stderr, "[logits] kernel=%s n_prompt=%d n_gen=%d n_pos=%d vocab=%d chunk=%d out=%s\n",
                xellm_engine_kernel(e), n, o->gen, n_pos, V, o->batch, o->out_path);
    } else if (write_err) {
        fprintf(stderr, "error: failed writing '%s'\n", o->out_path);
        rc = 1;
    }

    free(out_ids); free(lg_all); free(ids); xellm_tok_free(tk);
    xellm_session_free(s); xellm_engine_free(e);
    return rc ? 1 : 0;
}

int g_chat_has_vision = 0;
int g_chat_has_mtp = 0;
int g_chat_has_dspark = 0;
int g_chat_has_effort = 0;

static char *chat_cmd_generator(const char *text, int state) {
    static const char *cmds[] = {
        "/reset", "/undo", "/think", "/raw", "/display", "/theme", "/lines",
        "/spec", "/ngram", "/mtp", "/dspark", "/image", "/approve", "/ok", "/diff",
        "/discard", "/tree", "/quit", "/exit", "/help", "/clear", NULL
    };
    static int idx, len;
    if (!state) {
        idx = 0;
        len = (int)strlen(text);
    }
    const int tool_flags = tools_get_flags();
    while (cmds[idx]) {
        const char *name = cmds[idx++];
        if (!(tool_flags & XELLM_TOOLS_WRITE) &&
            (!strcmp(name, "/approve") || !strcmp(name, "/ok") || !strcmp(name, "/diff") ||
             !strcmp(name, "/discard"))) continue;
        if (!(tool_flags & XELLM_TOOLS_MEMTREE) && !strcmp(name, "/tree")) continue;
        if (!g_chat_has_vision && !strcmp(name, "/image")) continue;
        if (!g_chat_has_mtp && !strcmp(name, "/mtp")) continue;
        if (!g_chat_has_dspark && !strcmp(name, "/dspark")) continue;
        if (!g_chat_has_mtp && !g_chat_has_dspark && !strcmp(name, "/spec")) continue;
        if (strncmp(name, text, (size_t)len) == 0) {
            return strdup(name);
        }
    }
    return NULL;
}

static char *think_arg_generator(const char *text, int state) {
    static const char * const ink_effort_opts[] = {
        "off", "none", "minimal", "low", "medium", "high", "xhigh", "max", NULL
    };
    static const char * const q4_effort_opts[] = {
        "off", "low", "high", "xhigh", "on", "256", "512", "1024", NULL
    };
    static const char * const budget_opts[] = {
        "off", "on", "unlimited", "128", "256", "512", "1024", NULL
    };
    static int idx, len;
    const char * const *list = g_chat_has_effort == 1 ? ink_effort_opts :
                               g_chat_has_effort == 2 ? q4_effort_opts : budget_opts;
    if (!state) {
        idx = 0;
        len = (int)strlen(text);
    }
    while (list[idx]) {
        const char *name = list[idx++];
        if (strncmp(name, text, (size_t)len) == 0) {
            return strdup(name);
        }
    }
    return NULL;
}

static char *display_mode_generator(const char *text, int state) {
    static const char *modes[] = { "compact", "standard", "full", NULL };
    static int idx, len;
    if (!state) {
        idx = 0;
        len = (int)strlen(text);
    }
    while (modes[idx]) {
        const char *name = modes[idx++];
        if (strncmp(name, text, (size_t)len) == 0) {
            return strdup(name);
        }
    }
    return NULL;
}

static char *theme_arg_generator(const char *text, int state) {
    static const char *modes[] = { "light", "dark", "auto", NULL };
    static int idx, len;
    if (!state) {
        idx = 0;
        len = (int)strlen(text);
    }
    while (modes[idx]) {
        const char *name = modes[idx++];
        if (strncmp(name, text, (size_t)len) == 0) {
            return strdup(name);
        }
    }
    return NULL;
}

char **chat_completion(const char *text, int start, int end) {
    (void)end;
    if (start == 0 && text[0] == '/') {
        return rl_completion_matches(text, chat_cmd_generator);
    }
    if (start > 0 && rl_line_buffer && !strncmp(rl_line_buffer, "/display ", 9)) {
        return rl_completion_matches(text, display_mode_generator);
    }
    if (start > 0 && rl_line_buffer && !strncmp(rl_line_buffer, "/theme ", 7)) {
        return rl_completion_matches(text, theme_arg_generator);
    }
    if (start > 0 && rl_line_buffer && !strncmp(rl_line_buffer, "/think ", 7)) {
        return rl_completion_matches(text, think_arg_generator);
    }
    return NULL;
}

int main(int argc, char **argv) {
    setlocale(LC_ALL, "");
    if (argc < 2) { usage_main(stderr); return 2; }
    if (is_help(argv[1])) {
        if (argc >= 4 && !strcmp(argv[2], "debug") && (!strcmp(argv[3], "tps") || !strcmp(argv[3], "speed"))) {
            usage_cmd("debug-tps", stdout);
        } else if (argc >= 3) {
            usage_cmd(argv[2], stdout);
        } else {
            usage_main(stdout);
        }
        return 0;
    }
    if (!strcmp(argv[1], "cache")) {
        return cmd_cache(argc, argv);
    }
    if (!strcmp(argv[1], "debug")) {
        if (argc >= 3 && (!strcmp(argv[2], "tps") || !strcmp(argv[2], "speed"))) {
            for (int i = 3; i < argc; i++) {
                if (is_help(argv[i])) {
                    usage_cmd("debug-tps", stdout);
                    return 0;
                }
            }
            if (argc < 4) {
                usage_cmd("debug-tps", stderr);
                return 2;
            }
            xellm_cli_opts o;
            if (parse_opts_from(3, argc, argv, &o)) {
                usage_cmd("debug-tps", stderr);
                return 2;
            }
            if (o.gpu == 0) setenv("XELLM_GPU", "0", 0);
            xellm_model m; char err[512];
            if (xellm_model_open_ex2(&m, o.model_path, err, sizeof err, NULL, NULL, o.repack_exps)) {
                fprintf(stderr, "error: %s\n", err);
                return 1;
            }
            int rc = cmd_debug_tps(&m, &o);
            xellm_model_close(&m);
            return rc;
        }
        const char *sub = NULL;
        display_mode disp = DISPLAY_MODE_STANDARD;
        double tps = 25.0;
        int tps_set = 0;
        int theme_override = -1;
        for (int i = 2; i < argc; i++) {
            const char *a = argv[i];
            if (is_help(a)) {
                usage_cmd("debug", stdout);
                return 0;
            }
            if (!strcmp(a, "--display")) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "error: --display requires a value (compact, standard, full)\n");
                    return 2;
                }
                const char *v = argv[++i];
                if (display_mode_parse(v, &disp) != 0) {
                    fprintf(stderr, "error: unsupported --display mode '%s' (supported: compact, standard, full)\n", v);
                    return 2;
                }
            } else if (!strncmp(a, "--display=", 10)) {
                const char *v = a + 10;
                if (display_mode_parse(v, &disp) != 0) {
                    fprintf(stderr, "error: unsupported --display mode '%s' (supported: compact, standard, full)\n", v);
                    return 2;
                }
            } else if (!strcmp(a, "--theme")) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "error: --theme requires a value (light, dark)\n");
                    return 2;
                }
                const char *v = argv[++i];
                if (!strcmp(v, "light")) theme_override = 1;
                else if (!strcmp(v, "dark")) theme_override = 0;
                else {
                    fprintf(stderr, "error: unsupported --theme '%s' (supported: light, dark)\n", v);
                    return 2;
                }
            } else if (!strncmp(a, "--theme=", 8)) {
                const char *v = a + 8;
                if (!strcmp(v, "light")) theme_override = 1;
                else if (!strcmp(v, "dark")) theme_override = 0;
                else {
                    fprintf(stderr, "error: unsupported --theme '%s' (supported: light, dark)\n", v);
                    return 2;
                }
            } else if (!strcmp(a, "--light")) {
                theme_override = 1;
            } else if (!strcmp(a, "--dark") || !strcmp(a, "--no-light")) {
                theme_override = 0;
            } else if (!strcmp(a, "--tps") || !strcmp(a, "--tg-tps")) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "error: %s requires a value\n", a);
                    return 2;
                }
                tps = atof(argv[++i]);
                if (tps <= 0.0) {
                    fprintf(stderr, "error: invalid tps value '%s'\n", argv[i]);
                    return 2;
                }
                tps_set = 1;
            } else if (!strncmp(a, "--tps=", 6)) {
                tps = atof(a + 6);
                if (tps <= 0.0) {
                    fprintf(stderr, "error: invalid tps value '%s'\n", a + 6);
                    return 2;
                }
                tps_set = 1;
            } else if (!strncmp(a, "--tg-tps=", 9)) {
                tps = atof(a + 9);
                if (tps <= 0.0) {
                    fprintf(stderr, "error: invalid tps value '%s'\n", a + 9);
                    return 2;
                }
                tps_set = 1;
            } else if (a[0] == '-') {
                fprintf(stderr, "error: unknown debug option '%s'\n", a);
                return 2;
            } else {
                if (!sub) sub = a;
                else {
                    fprintf(stderr, "error: unexpected extra argument '%s'\n", a);
                    return 2;
                }
            }
        }
        if (sub && !strcmp(sub, "markdown-renderer")) {
            return cmd_debug_markdown_renderer(tps_set ? tps : 0.0, theme_override);
        }
        if (sub && !strcmp(sub, "tool-renderer")) {
            return cmd_debug_tool_renderer(disp, tps, theme_override);
        }
        if (sub && (!strcmp(sub, "edits") || !strcmp(sub, "diff"))) {
            return cmd_debug_edits(disp, tps, theme_override);
        }
        usage_cmd("debug", stderr);
        return 2;
    }
    for (int i = 2; i < argc; i++) {
        if (is_help(argv[i])) {
            return usage_cmd(argv[1], stdout) == 0 ? 0 : 2;
        }
    }
    if (argc < 3) { usage_cmd(argv[1], stderr); return 2; }
    xellm_cli_opts o;
    if (parse_opts(argc, argv, &o)) { usage_cmd(argv[1], stderr); return 2; }
    if (o.gpu == 0) setenv("XELLM_GPU", "0", 0);
    int is_chat = !strcmp(argv[1], "chat");
    int is_ocr = !strcmp(argv[1], "ocr");
    chat_load_bar lb;
    const int chat_tty = is_chat && !o.raw && isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
    chat_load_bar_init(&lb, o.model_path, is_ocr ? stderr : stdout,
                       is_ocr ? "xellm ocr" : "xellm chat",
                       chat_tty || (is_ocr && ocr_terminal(STDERR_FILENO, &o)));
    if (is_ocr) chat_load_bar_update(&lb, 0, "reading gguf");
    xellm_model m; char err[512];
    if (xellm_model_open_ex2(&m, o.model_path, err, sizeof err,
                          lb.enabled ? chat_load_model_cb : NULL, &lb, o.repack_exps)) {
        chat_load_bar_clear(&lb);
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    int rc;
    if (!strcmp(argv[1], "info")) { xellm_model_describe(&m, stdout); rc = 0; }
    else if (is_ocr) rc = cmd_ocr(&m, &o, &lb);
    else if (!strcmp(argv[1], "run")) {
        if (o.n_images && m.cfg.arch == ARCH_QWEN35 && m.cfg.mrope_sections[0]) {
            chat_load_bar_init(&lb, o.model_path, stderr, "xellm ocr", ocr_terminal(STDERR_FILENO, &o));
            rc = cmd_ocr(&m, &o, &lb);
        } else rc = cmd_run(&m, &o);
    }
    else if (is_chat) rc = cmd_chat(&m, &o, &lb);
    else if (!strcmp(argv[1], "serve")) rc = cmd_serve(&m, &o);
    else if (!strcmp(argv[1], "bench")) rc = cmd_bench(&m, &o);
    else if (!strcmp(argv[1], "logits")) rc = cmd_logits(&m, &o);
    else { usage_main(stderr); rc = 2; }
    xellm_model_close(&m);
    return rc;
}
