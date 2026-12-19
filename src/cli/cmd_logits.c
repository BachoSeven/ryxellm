#define _GNU_SOURCE
#include "cli_commands.h"
#include "tok.h"
#include <errno.h>
#include <limits.h>
#include <string.h>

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

static int32_t argmax_f32(const float *v, int n) {
    int32_t best = 0;
    float bv = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    return best;
}

int cmd_logits(xellm_model *m, const xellm_cli_opts *o) {
    xellm_tok *tk = NULL;
    int32_t *ids = NULL;
    int n = -1;
    char *file_buf = NULL;
    if (o->ids_file) {
        file_buf = read_entire_file(o->ids_file, NULL);
        if (!file_buf) { fprintf(stderr, "error: cannot read --ids-file '%s'\n", o->ids_file); return 1; }
        n = cli_parse_ids(file_buf, 1, &ids);
    } else if (o->ids) {
        n = cli_parse_ids(o->ids, 1, &ids);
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
    if (ctx < (int64_t)n + o->gen) {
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
