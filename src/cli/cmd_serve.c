#define _GNU_SOURCE
#include "cli_commands.h"
#include "model_spec.h"
#include "tok.h"
#include "serve.h"
#include <string.h>

int cmd_serve(xellm_model *m, const xellm_cli_opts *o) {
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
        base = base ? base + 1 : (o->model_path ? o->model_path : "xellm");
        snprintf(default_name, sizeof default_name, "%s", base);
        size_t len = strlen(default_name);
        if (len > 5 && !strcasecmp(default_name + len - 5, ".gguf")) {
            default_name[len - 5] = '\0';
        }
        mname = default_name;
    }

    char dspark_buf[1024] = { 0 };
    int dspark_on = o->dspark;
    if (dspark_on && !o->dspark_explicit && !(o->dspark_file && *o->dspark_file) &&
        !xellm_arch_profile_for(m)->prefer_dspark) {
        dspark_on = 0;
    }
    const char *dspark_file = dspark_on ? resolve_dspark_file(o, dspark_buf, sizeof dspark_buf) : o->dspark_file;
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
        .unix_socket = o->unix_socket,
        .model_name = mname,
        .mmproj_path = resolve_mmproj(o, mm_buf, sizeof mm_buf),
        .image_max_size = o->image_max_size,
        .system_prompt = o->system,
        .think = o->think,
        .reasoning_budget = o->think_budget,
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
        .ngram = o->ngram,
        .ngram_n = o->ngram_n,
        .ngram_draft = o->ngram_draft,
        .display_spec = o->display_spec,
        .mtp = mtp_on,
        .mtp_explicit = o->mtp_explicit,
        .mtp_draft = o->mtp_draft,
        .mtp_p_min = o->mtp_p_min,
        .dspark = dspark_on,
        .kv_cache = o->kv_cache,
        .kv_cache_dir = o->kv_cache_dir,
        .kv_cache_max = o->kv_cache_max,
        .mem_watch = o->mem_watch,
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
