/*
 * Minimal standalone oracle runner that calls llama.cpp's public llama.h API
 * to tokenize prompts or dump full-vocabulary float32 logits in XELLMLG1 format.
 * Built on demand against user-provided --sycl build/include directories.
 */
#include "llama.h"
#include "ggml-backend.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *read_entire_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[rd] = 0;
    if (len_out) *len_out = rd;
    return buf;
}

static int parse_ids_flex(const char *s, int32_t **out) {
    int cap = 64, n = 0;
    int32_t *v = (int32_t *)malloc(sizeof(int32_t) * (size_t)cap);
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
            int32_t *nv = (int32_t *)realloc(v, sizeof(int32_t) * (size_t)cap);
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

static void quiet_log(enum ggml_log_level level, const char *text, void *user_data) {
    (void)user_data;
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *backend_dir = NULL;
    const char *prompt_file = NULL;
    const char *ids_file = NULL;
    const char *out_path = NULL;
    int dump_tokens = 0, all_pos = 1, gen = 0;
    int ctx_len = 4096, chunk_size = 512, ngl = 999, threads = 14;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--dump-tokens")) { dump_tokens = 1; continue; }
        if (!strcmp(a, "--all-pos")) { all_pos = 1; continue; }
        if (!strcmp(a, "--no-all-pos")) { all_pos = 0; continue; }
        if (!strcmp(a, "--backend-dir") && i + 1 < argc) { backend_dir = argv[++i]; continue; }
        if (!strcmp(a, "--prompt-file") && i + 1 < argc) { prompt_file = argv[++i]; continue; }
        if (!strcmp(a, "--ids-file") && i + 1 < argc) { ids_file = argv[++i]; continue; }
        if ((!strcmp(a, "-o") || !strcmp(a, "--out")) && i + 1 < argc) { out_path = argv[++i]; continue; }
        if (!strcmp(a, "--gen") && i + 1 < argc) { gen = atoi(argv[++i]); continue; }
        if (!strcmp(a, "--ctx") && i + 1 < argc) { ctx_len = atoi(argv[++i]); continue; }
        if (!strcmp(a, "--chunk-size") && i + 1 < argc) { chunk_size = atoi(argv[++i]); continue; }
        if (!strcmp(a, "--ngl") && i + 1 < argc) { ngl = atoi(argv[++i]); continue; }
        if (!strcmp(a, "-t") && i + 1 < argc) { threads = atoi(argv[++i]); continue; }
        if (a[0] != '-' && !model_path) { model_path = a; continue; }
        fprintf(stderr, "sycl_oracle: unknown/incomplete option '%s'\n", a);
        return 2;
    }

    if (!model_path || (!prompt_file && !ids_file)) {
        fprintf(stderr, "usage: sycl_oracle MODEL.gguf (--prompt-file F | --ids-file F) [--dump-tokens | -o OUT]\n");
        return 2;
    }

    llama_log_set(quiet_log, NULL);
    if (backend_dir && *backend_dir) ggml_backend_load_all_from_path(backend_dir);
    else ggml_backend_load_all();
    llama_backend_init();

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = dump_tokens ? 0 : ngl;
    mp.vocab_only = dump_tokens ? true : false;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        fprintf(stderr, "sycl_oracle: failed to load model '%s'\n", model_path);
        return 1;
    }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);

    int32_t *ids = NULL;
    int n = 0;
    if (ids_file) {
        char *buf = read_entire_file(ids_file, NULL);
        if (!buf) { fprintf(stderr, "sycl_oracle: cannot read '%s'\n", ids_file); return 1; }
        n = parse_ids_flex(buf, &ids);
        free(buf);
    } else {
        size_t plen = 0;
        char *ptxt = read_entire_file(prompt_file, &plen);
        if (!ptxt) { fprintf(stderr, "sycl_oracle: cannot read '%s'\n", prompt_file); return 1; }
        int cap = (int)plen + 64;
        ids = (int32_t *)malloc(sizeof(int32_t) * (size_t)cap);
        int k = llama_tokenize(vocab, ptxt, (int32_t)plen, ids, cap, true, true);
        if (k < 0) {
            cap = -k + 8;
            ids = (int32_t *)realloc(ids, sizeof(int32_t) * (size_t)cap);
            k = llama_tokenize(vocab, ptxt, (int32_t)plen, ids, cap, true, true);
        }
        free(ptxt);
        n = k;
    }
    if (n < 1) {
        fprintf(stderr, "sycl_oracle: failed to obtain input tokens\n");
        free(ids); llama_model_free(model); llama_backend_free();
        return 1;
    }

    if (dump_tokens) {
        FILE *out = out_path ? fopen(out_path, "wb") : stdout;
        if (!out) return 1;
        fprintf(out, "{\"n_tokens\": %d, \"tokens\": [", n);
        for (int i = 0; i < n; i++) fprintf(out, "%s%d", i ? ", " : "", ids[i]);
        fprintf(out, "]}\n");
        if (out_path) fclose(out);
        free(ids); llama_model_free(model); llama_backend_free();
        return 0;
    }

    if (!out_path || gen < 0) {
        fprintf(stderr, "sycl_oracle: -o OUT required\n");
        free(ids); llama_model_free(model); llama_backend_free();
        return 2;
    }

    if (ctx_len < n + gen) ctx_len = n + gen + 64;
    if (chunk_size < 1) chunk_size = 512;

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)ctx_len;
    cp.n_batch = (uint32_t)chunk_size;
    cp.n_ubatch = (uint32_t)chunk_size;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "sycl_oracle: failed to create context\n");
        free(ids); llama_model_free(model); llama_backend_free();
        return 1;
    }

    const int n_prompt_out = all_pos ? n : 1;
    const int n_pos = n_prompt_out + gen;
    float *lg_all = (float *)malloc(sizeof(float) * (size_t)n_pos * (size_t)V);
    int32_t *out_ids = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_pos);
    if (!lg_all || !out_ids) {
        fprintf(stderr, "sycl_oracle: OOM allocating logits\n");
        return 1;
    }

    struct llama_batch batch = llama_batch_init(chunk_size, 0, 1);
    int rc = 0;
    for (int off = 0; off < n && rc == 0; off += chunk_size) {
        int cn = (n - off < chunk_size) ? (n - off) : chunk_size;
        batch.n_tokens = cn;
        for (int i = 0; i < cn; i++) {
            batch.token[i] = ids[off + i];
            batch.pos[i] = off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = all_pos ? 1 : (off + i == n - 1 ? 1 : 0);
            if (all_pos) out_ids[off + i] = ids[off + i];
        }
        if (llama_decode(ctx, batch) != 0) { rc = 1; break; }
        for (int i = 0; i < cn; i++) {
            if (!batch.logits[i]) continue;
            const float *src = llama_get_logits_ith(ctx, i);
            if (!src) { rc = 1; break; }
            int dst_idx = all_pos ? (off + i) : 0;
            if (!all_pos) out_ids[0] = ids[n - 1];
            memcpy(lg_all + (size_t)dst_idx * (size_t)V, src, sizeof(float) * (size_t)V);
        }
    }

    for (int g = 0; g < gen && rc == 0; g++) {
        int prev_idx = n_prompt_out + g - 1;
        int32_t nxt = argmax_f32(lg_all + (size_t)prev_idx * (size_t)V, V);
        out_ids[n_prompt_out + g] = nxt;
        batch.n_tokens = 1;
        batch.token[0] = nxt;
        batch.pos[0] = n + g;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        if (llama_decode(ctx, batch) != 0) { rc = 1; break; }
        const float *src = llama_get_logits_ith(ctx, 0);
        if (!src) { rc = 1; break; }
        memcpy(lg_all + (size_t)(n_prompt_out + g) * (size_t)V, src, sizeof(float) * (size_t)V);
    }

    int write_err = 0;
    if (rc == 0) {
        FILE *f = fopen(out_path, "wb");
        if (!f) write_err = 1;
        else {
            int32_t hdr[4] = { n_pos, V, n_prompt_out, gen };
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
        fprintf(stderr, "[sycl_oracle] ngl=%d n_prompt=%d n_gen=%d n_pos=%d vocab=%d chunk=%d out=%s\n",
                ngl, n, gen, n_pos, V, chunk_size, out_path);
    } else {
        fprintf(stderr, "sycl_oracle: failed (rc=%d write_err=%d)\n", rc, write_err);
        rc = 1;
    }

    llama_batch_free(batch);
    free(out_ids); free(lg_all); free(ids);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return rc;
}
