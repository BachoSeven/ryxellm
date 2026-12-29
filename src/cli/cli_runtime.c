#define _GNU_SOURCE
#include "cli_opts.h"
#include "chat_ui.h"
#include "dspark.h"
#include "model_spec.h"
#include "vision.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

const char *resolve_mmproj(const xellm_cli_opts *o, char *buf, size_t cap) {
    if (o->mmproj && *o->mmproj) return o->mmproj;
    if (o->model_path && xellm_vision_find_mmproj(o->model_path, buf, cap) == 0) return buf;
    return NULL;
}

#include <dirent.h>

static int find_hf_companion_dspark(const char *model_path, char *buf, size_t cap) {
    /* Map .../models--ORG--NAME-GGUF/snapshots/... -> .../models--ORG--NAME-DSpark-GGUF/snapshots/<rev>/<dspark>.gguf */
    const char *mseg = strstr(model_path, "/models--");
    const char *sseg = mseg ? strstr(mseg, "/snapshots/") : NULL;
    if (!mseg || !sseg) return -1;
    size_t repo_len = (size_t)(sseg - mseg);
    if (repo_len < 6 || strncasecmp(sseg - 5, "-GGUF", 5) != 0) return -1;
    char snaps_dir[1024];
    int n = snprintf(snaps_dir, sizeof snaps_dir, "%.*s-DSpark-GGUF/snapshots",
                     (int)(sseg - 5 - model_path), model_path);
    if (n <= 0 || (size_t)n >= sizeof snaps_dir) return -1;
    DIR *sd = opendir(snaps_dir);
    if (!sd) return -1;
    char best[1024] = { 0 };
    int best_prio = -1;
    struct dirent *sde;
    while ((sde = readdir(sd)) != NULL) {
        if (sde->d_name[0] == '.') continue;
        char rev_dir[1024];
        int rn = snprintf(rev_dir, sizeof rev_dir, "%s/%s", snaps_dir, sde->d_name);
        if (rn <= 0 || (size_t)rn >= sizeof rev_dir) continue;
        DIR *rd = opendir(rev_dir);
        if (!rd) continue;
        struct dirent *fde;
        while ((fde = readdir(rd)) != NULL) {
            size_t fl = strlen(fde->d_name);
            if (fl < 6 || strcasecmp(fde->d_name + fl - 5, ".gguf") != 0) continue;
            if (!strcasestr(fde->d_name, "dspark")) continue;
            int prio = strcasestr(fde->d_name, "q4_0") ? 3 :
                       (strcasestr(fde->d_name, "q4_k") ? 2 :
                       (strcasestr(fde->d_name, "q8_0") ? 1 : 0));
            if (prio > best_prio) {
                int fn = snprintf(best, sizeof best, "%s/%s", rev_dir, fde->d_name);
                if (fn > 0 && (size_t)fn < sizeof best) best_prio = prio;
            }
        }
        closedir(rd);
    }
    closedir(sd);
    if (best_prio < 0) return -1;
    if (strlen(best) + 1 > cap) return -1;
    strcpy(buf, best);
    return 0;
}

const char *resolve_dspark_file(const xellm_cli_opts *o, char *buf, size_t cap) {
    if (o && o->dspark_file && *o->dspark_file) return o->dspark_file;
    if (o && o->model_path && *o->model_path) {
        if (xellm_find_spec_gguf(o->model_path, "dspark-", buf, cap) == 0) return buf;
        if (find_hf_companion_dspark(o->model_path, buf, cap) == 0) return buf;
    }
    return NULL;
}

int model_has_embedded_nextn(const xellm_model *m) {
    return m && xellm_arch_profile_for(m)->has_embedded_nextn && m->cfg.nextn_layer >= 0;
}

const char *resolve_mtp_file(const xellm_model *m, const xellm_cli_opts *o, char *buf, size_t cap) {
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
    if (!dspark_enabled || !*dspark_enabled) return 0;
    if (!warn_if_missing && !(o && o->dspark_file && *o->dspark_file) &&
        m && !xellm_arch_profile_for(m)->prefer_dspark) {
        *dspark_enabled = 0;
        return 0;
    }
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

static xellm_engine *chat_create_engine_cb(const xellm_model *m, const void *host_ctx) {
    return opts_create_engine(m, (const xellm_cli_opts *)host_ctx);
}

static void chat_resolve_sampling_cb(const xellm_model *m, const void *host_ctx, float fallback_temp,
                                     int *ctx_out, float *temp_out, int *topk_out,
                                     float *topp_out, float *minp_out,
                                     float *repeat_pen_out, int *penalty_last_n_out) {
    opts_resolve_sampling(m, (const xellm_cli_opts *)host_ctx, fallback_temp,
                          ctx_out, temp_out, topk_out, topp_out, minp_out,
                          repeat_pen_out, penalty_last_n_out);
}

static const char *chat_resolve_mmproj_cb(const void *host_ctx, char *buf, size_t cap) {
    return resolve_mmproj((const xellm_cli_opts *)host_ctx, buf, cap);
}

static int chat_has_mtp_cb(const xellm_model *m, const void *host_ctx) {
    return model_has_mtp_available(m, (const xellm_cli_opts *)host_ctx);
}

static int chat_init_mtp_cb(xellm_model *m, xellm_session *s, const void *host_ctx,
                            int *mtp_enabled, int warn_if_missing) {
    return init_mtp_for_session(m, s, (const xellm_cli_opts *)host_ctx, mtp_enabled, warn_if_missing);
}

static int chat_has_dspark_cb(const xellm_model *m, const void *host_ctx) {
    return model_has_dspark_available(m, (const xellm_cli_opts *)host_ctx);
}

static int chat_init_dspark_cb(xellm_model *m, xellm_session *s, const void *host_ctx,
                               xellm_dspark_model **dm_out, int *dspark_enabled, int warn_if_missing) {
    return init_dspark_for_session(m, s, (const xellm_cli_opts *)host_ctx, dm_out, dspark_enabled, warn_if_missing);
}

void cli_build_chat_cfg(const xellm_cli_opts *o, xellm_chat_cfg *cfg) {
    memset(cfg, 0, sizeof *cfg);
    cfg->threads = o->threads;
    cfg->think = o->think;
    cfg->think_budget = o->think_budget;
    cfg->raw = o->raw;
    cfg->display_spec = o->display_spec;
    cfg->ngram = o->ngram;
    cfg->ngram_n = o->ngram_n;
    cfg->ngram_draft = o->ngram_draft;
    cfg->mtp = o->mtp;
    cfg->mtp_explicit = o->mtp_explicit;
    cfg->mtp_draft = o->mtp_draft;
    cfg->dspark = o->dspark;
    cfg->dspark_explicit = o->dspark_explicit;
    cfg->dspark_draft = o->dspark_draft;
    cfg->tools_flags = o->tools_flags;
    cfg->memtree_mode = o->memtree_mode;
    cfg->memtree_max_ctx = o->memtree_max_ctx;
    cfg->kv_cache = o->kv_cache;
    cfg->mem_watch = o->mem_watch;
    cfg->image_max_size = o->image_max_size;
    cfg->n_images = o->n_images;
    cfg->seed = o->seed;
    cfg->mtp_p_min = o->mtp_p_min;
    cfg->model_path = o->model_path;
    cfg->resume_model = o->resume_model;
    cfg->resume_vision = o->resume_vision;
    cfg->resume_argc = o->resume_argc;
    cfg->resume_argv = o->resume_argv;
    cfg->system = o->system;
    cfg->display = o->display;
    cfg->mmproj = o->mmproj;
    cfg->think_effort = o->think_effort;
    cfg->kv_cache_dir = o->kv_cache_dir;
    cfg->kv_cache_max = o->kv_cache_max;
    for (int i = 0; i < 16; i++) cfg->images[i] = o->images[i];

    cfg->host_ctx = (void *)o;
    cfg->stop_flag = &g_stop;
    cfg->sig_pipe = g_sig_pipe;
    cfg->on_sigint = on_sigint;
    cfg->make_nonblock_pipe = make_nonblock_pipe;
    cfg->drain_pipe_fd = drain_pipe_fd;
    cfg->create_engine = chat_create_engine_cb;
    cfg->resolve_sampling = chat_resolve_sampling_cb;
    cfg->resolve_mmproj = chat_resolve_mmproj_cb;
    cfg->has_mtp = chat_has_mtp_cb;
    cfg->init_mtp = chat_init_mtp_cb;
    cfg->has_dspark = chat_has_dspark_cb;
    cfg->init_dspark = chat_init_dspark_cb;
    cfg->ensure_spec_bufs = ensure_spec_bufs;
}
