/*
 * Single-process divergence finder: runs llama.cpp SYCL (via public llama.h API)
 * and xellm in lockstep chunk-by-chunk on identical token IDs, halting at
 * the first position whose KL / cosine / top-1 diverges beyond threshold.
 */
#define _GNU_SOURCE
#include "engine.h"
#include "model.h"
#include "tok.h"
#include "tools.h"
struct gguf_context;
#include "llama.h"
#include "ggml-backend.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(FILE *f) {
    fprintf(f,
        "Usage: sycl_diverge [options] MODEL.gguf\n\n"
        "Run llama.cpp SYCL and xellm in lockstep and stop at the first logit divergence.\n\n"
        "Options:\n"
        "  -h, --help                Show this help message\n"
        "      --backend-dir DIR     Directory containing libggml-sycl.so (optional if in LD_LIBRARY_PATH)\n"
        "  -p, --prompt TEXT         Prompt string (tokenized via llama_tokenize)\n"
        "      --prompt-file FILE    Read prompt UTF-8 text from FILE\n"
        "      --ids-file FILE       Read whitespace/comma-separated token IDs from FILE\n"
        "      --suite short|medium  Built-in conversation prompt for model arch (default: medium)\n"
        "      --chunk N             Lockstep chunk size for both engines; 1 = step token-by-token (default: 64)\n"
        "      --lfm-chunk N         Override xellm batch size (0 = auto, default: same as --chunk)\n"
        "      --gen N               Greedy decode steps after prefill (default: 16)\n"
        "      --ctx N               Context length (default: 4096)\n"
        "  -t N                      CPU thread count (default: 14)\n"
        "      --ngl N               llama.cpp n_gpu_layers (default: 999; 0 = CPU)\n"
        "      --gpu | --no-gpu      Enable or disable xellm XMX GPU (default: on)\n"
        "      --fp16 | --no-fp16    Enable or disable xellm FP16 reference mode (default: off)\n"
        "      --act-f16 | --no-act-f16 Enable or disable GPU XMX FP16 activation path (default: env/on)\n"
        "      --act-q8 | --no-act-q8   Use quantized INT8 Q8_0 GPU XMX DPAS activations instead of FP16 (default: off)\n"
        "      --act-f32 | --no-act-f32 Enable or disable GPU XMX F32 split-FP16 path (default: env/off)\n"
        "      --kl-thresh F         Stop when KL(oracle || lfm) > F (default: 0.50)\n"
        "      --cos-thresh F        Stop when cosine < F (default: 0.95)\n"
        "      --stop-on-top1 | --no-stop-on-top1  Also stop on any top-1 mismatch (default: off)\n"
        "      --stop-on-div  | --no-stop-on-div   Stop at first divergence (default: on)\n"
        "      --trace-pos N         Run intra-layer self-trace at prefill token pos N (gpu vs ref)\n"
        "      --trace-ref cpu|fp16  Reference mode for --trace-pos (default: cpu if --gpu, else fp16)\n");
}

static char *read_file_str(const char *path, size_t *len_out) {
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

static const char *default_prompt_for_arch(xellm_arch arch, const char *suite) {
    const int is_short = suite && !strcmp(suite, "short");
    if (arch == ARCH_GEMMA4) {
        if (is_short) {
            return "<|turn>system\n<|think|>\n"
                   "<|tool>declaration:read_file{description:<|\"|>Read file lines.<|\"|>,"
                   "parameters:{properties:{path:{description:<|\"|>File path<|\"|>,type:<|\"|>STRING<|\"|>}},"
                   "required:[<|\"|>path<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><turn|>\n"
                   "<|turn>user\nWhat tools do you have and what is 19 * 23? Think briefly and answer.<turn|>\n"
                   "<|turn>model\n<|channel>thought\n";
        }
        return "<|turn>system\n<|think|>\n"
               "<|tool>declaration:read_file{description:<|\"|>Read file contents with line range support.<|\"|>,"
               "parameters:{properties:{end_line:{description:<|\"|>1-based end line<|\"|>,type:<|\"|>INTEGER<|\"|>},"
               "path:{description:<|\"|>File path<|\"|>,type:<|\"|>STRING<|\"|>},"
               "start_line:{description:<|\"|>1-based start line<|\"|>,type:<|\"|>INTEGER<|\"|>}},"
               "required:[<|\"|>path<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
               "<|tool>declaration:glob_files{description:<|\"|>Find files matching a glob pattern.<|\"|>,"
               "parameters:{properties:{limit:{description:<|\"|>Max files<|\"|>,type:<|\"|>INTEGER<|\"|>},"
               "path:{description:<|\"|>Base dir<|\"|>,type:<|\"|>STRING<|\"|>},"
               "pattern:{description:<|\"|>Glob pattern<|\"|>,type:<|\"|>STRING<|\"|>}},"
               "required:[<|\"|>pattern<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
               "<|tool>declaration:grep_files{description:<|\"|>Search regex pattern across files.<|\"|>,"
               "parameters:{properties:{path:{description:<|\"|>Target path<|\"|>,type:<|\"|>STRING<|\"|>},"
               "pattern:{description:<|\"|>Regex pattern<|\"|>,type:<|\"|>STRING<|\"|>}},"
               "required:[<|\"|>pattern<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><turn|>\n"
               "<|turn>user\nInspect src/engine.h around xellm_forward and check what batch size xellm uses.<turn|>\n"
               "<|turn>model\n<|channel>thought\nI should read src/engine.h first using read_file.<channel|>"
               "<|tool_call>call:read_file{end_line:60,path:<|\"|>src/engine.h<|\"|>,start_line:30}<tool_call|>"
               "<|tool_response>response:read_file{value:<|\"|>35: /* Feeds n >= 1 tokens at current position. */\n"
               "42: int xellm_forward(xellm_session *s, const int32_t *tokens, int n, float *logits);\n"
               "49: int xellm_forward_spec(xellm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps);<|\"|>}<tool_response|>"
               "<|channel>thought\nLet me also grep for engine_max_pow2_batch in src/engine.c to explain dynamic chunk sizing.<channel|>"
               "<|tool_call>call:grep_files{path:<|\"|>src/engine.c<|\"|>,pattern:<|\"|>engine_max_pow2_batch<|\"|>}<tool_call|>"
               "<|tool_response>response:grep_files{value:<|\"|>src/engine.c:105: static int engine_max_pow2_batch(void)<|\"|>}<tool_response|>"
               "<|channel>thought\nNow I have both APIs.<channel|>"
               "In `src/engine.h`, `xellm_forward` feeds `n` tokens, and `xellm_forward_spec` outputs logits for every token.<turn|>\n"
               "<|turn>user\nNow summarize why checking SWA windows, RoPE frequencies, GDN decay rates, and FP16 KV caches across prefill chunk boundaries prevents subtle drift.<turn|>\n"
               "<|turn>model\n<|channel>thought\n";
    }
    if (arch == ARCH_QWEN35) {
        if (is_short) {
            return "<|im_start|>system\nYou have tools: read_file, glob_files, grep_files.<|im_end|>\n"
                   "<|im_start|>user\nWhat tools do you have and what is 19 * 23?<|im_end|>\n"
                   "<|im_start|>assistant\n<think>\n";
        }
        return "<|im_start|>system\nYou have access to: read_file(path, start_line, end_line), glob_files(pattern), grep_files(pattern, path).<|im_end|>\n"
               "<|im_start|>user\nInspect src/engine.h around xellm_forward and check multi-position logits.<|im_end|>\n"
               "<|im_start|>assistant\n<think>\nLet me read src/engine.h.\n</think>\n"
               "<tool_call>\n<function=read_file>\n<parameter=path>src/engine.h</parameter>\n"
               "<parameter=start_line>30</parameter>\n<parameter=end_line>60</parameter>\n</function>\n</tool_call><|im_end|>\n"
               "<|im_start|>user\n<tool_response>\n42: int xellm_forward(xellm_session *s, const int32_t *tokens, int n, float *logits);\n"
               "49: int xellm_forward_spec(xellm_session *s, const int32_t *tokens, int n, float *logits, float *conv_snaps);\n"
               "</tool_response><|im_end|>\n"
               "<|im_start|>assistant\n<think>\nLet me check GDN recurrence and verify scaling across sequence positions.\n</think>\n"
               "`xellm_forward_spec` returns logits for all tokens when `logits != NULL`.<|im_end|>\n"
               "<|im_start|>user\nAdditional context note: verify that SWA windows, RoPE frequencies, GDN decay rates, and FP16 KV caches stay numerically aligned across prefill chunk boundaries and single-token decode steps. "
               "Additional context note: verify that SWA windows, RoPE frequencies, GDN decay rates, and FP16 KV caches stay numerically aligned across prefill chunk boundaries and single-token decode steps. "
               "Additional context note: verify that SWA windows, RoPE frequencies, GDN decay rates, and FP16 KV caches stay numerically aligned across prefill chunk boundaries and single-token decode steps. "
               "Additional context note: verify that SWA windows, RoPE frequencies, GDN decay rates, and FP16 KV caches stay numerically aligned across prefill chunk boundaries and single-token decode steps. "
               "Summarize why all-position KL catches drift better than greedy argmax alone.<|im_end|>\n"
               "<|im_start|>assistant\n<think>\n";
    }
    return "<|im_start|>system\nYou have tools: read_file, glob_files, grep_files.<|im_end|>\n"
           "<|im_start|>user\nInspect src/engine.h around xellm_forward and summarize KL divergence.<|im_end|>\n"
           "<|im_start|>assistant\n";
}

typedef struct {
    double kl;
    double cos;
    double max_abs;
    int32_t top1_a, top1_b;
} cmp_res_t;

static cmp_res_t compare_vec(const float *a, const float *b, int V) {
    double max_a = -INFINITY, max_b = -INFINITY;
    double dot = 0.0, na2 = 0.0, nb2 = 0.0, max_abs = 0.0;
    int32_t t1a = 0, t1b = 0;
    float bv_a = -INFINITY, bv_b = -INFINITY;

    for (int i = 0; i < V; i++) {
        double va = (double)a[i], vb = (double)b[i];
        if (va > max_a) max_a = va;
        if (vb > max_b) max_b = vb;
        if (a[i] > bv_a) { bv_a = a[i]; t1a = i; }
        if (b[i] > bv_b) { bv_b = b[i]; t1b = i; }
        dot += va * vb;
        na2 += va * va;
        nb2 += vb * vb;
        double d = fabs(va - vb);
        if (d > max_abs) max_abs = d;
    }

    double sum_a = 0.0, sum_b = 0.0;
    for (int i = 0; i < V; i++) {
        sum_a += exp((double)a[i] - max_a);
        sum_b += exp((double)b[i] - max_b);
    }
    double lza = max_a + log(sum_a);
    double lzb = max_b + log(sum_b);
    double kl = 0.0;
    for (int i = 0; i < V; i++) {
        double lpa = (double)a[i] - lza;
        double lpb = (double)b[i] - lzb;
        double pa = exp(lpa);
        if (pa > 1e-30) kl += pa * (lpa - lpb);
    }
    if (kl < 0.0 && kl > -1e-9) kl = 0.0;

    double denom = sqrt(na2 * nb2);
    cmp_res_t r = {
        .kl = kl,
        .cos = denom > 1e-12 ? dot / denom : 0.0,
        .max_abs = max_abs,
        .top1_a = t1a,
        .top1_b = t1b
    };
    return r;
}

static void print_top5(const char *tag, const xellm_tok *tk, const float *v, int V) {
    int32_t idx[5] = { -1, -1, -1, -1, -1 };
    float val[5] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    for (int i = 0; i < V; i++) {
        float x = v[i];
        if (x <= val[4]) continue;
        int k = 4;
        while (k > 0 && x > val[k - 1]) {
            val[k] = val[k - 1];
            idx[k] = idx[k - 1];
            k--;
        }
        val[k] = x;
        idx[k] = i;
    }
    fprintf(stderr, "    %s top5:", tag);
    for (int k = 0; k < 5 && idx[k] >= 0; k++) {
        char piece[64] = "?";
        if (tk) {
            int pl = xellm_tok_decode(tk, idx[k], 0, piece, sizeof piece);
            if (pl >= 0 && pl < (int)sizeof piece) piece[pl] = 0;
            for (char *p = piece; *p; p++) if (*p == '\n' || *p == '\r' || *p == '\t') *p = ' ';
        }
        fprintf(stderr, " (%d:'%s' %.2f)", idx[k], piece, val[k]);
    }
    fprintf(stderr, "\n");
}

typedef struct {
    int layer;
    char tag[32];
    int len;
    float *vec;
} trace_rec_t;

typedef struct {
    trace_rec_t *recs;
    int n, cap;
    int cur;
    int stop_printed;
} trace_buf_t;

static void trace_rec_cb(void *user, int layer, const char *tag, const float *v, int len) {
    trace_buf_t *tb = (trace_buf_t *)user;
    if (tb->n == tb->cap) {
        tb->cap = tb->cap ? tb->cap * 2 : 512;
        tb->recs = realloc(tb->recs, sizeof(trace_rec_t) * (size_t)tb->cap);
    }
    trace_rec_t *r = &tb->recs[tb->n++];
    r->layer = layer;
    snprintf(r->tag, sizeof r->tag, "%s", tag);
    r->len = len;
    r->vec = malloc(sizeof(float) * (size_t)len);
    memcpy(r->vec, v, sizeof(float) * (size_t)len);
}

static void trace_cmp_cb(void *user, int layer, const char *tag, const float *v, int len) {
    trace_buf_t *tb = (trace_buf_t *)user;
    while (tb->cur < tb->n &&
           (tb->recs[tb->cur].layer < layer ||
            (tb->recs[tb->cur].layer == layer && strcmp(tb->recs[tb->cur].tag, tag) != 0))) {
        tb->cur++;
    }
    if (tb->cur >= tb->n || tb->recs[tb->cur].layer != layer || strcmp(tb->recs[tb->cur].tag, tag) != 0) {
        fprintf(stderr, "  [trace] L%02d %-14s len=%d (no ref match)\n", layer, tag, len);
        return;
    }
    const trace_rec_t *ref = &tb->recs[tb->cur++];
    int n = len < ref->len ? len : ref->len;
    double dot = 0.0, na2 = 0.0, nb2 = 0.0, max_abs = 0.0, se = 0.0;
    int max_idx = 0, bad_nan = 0;
    for (int i = 0; i < n; i++) {
        double a = ref->vec[i], b = v[i];
        if (!isfinite(b)) bad_nan++;
        dot += a * b; na2 += a * a; nb2 += b * b;
        double d = fabs(a - b);
        se += d * d;
        if (d > max_abs) { max_abs = d; max_idx = i; }
    }
    double denom = sqrt(na2 * nb2);
    double cos = denom > 1e-12 ? dot / denom : (na2 == 0.0 && nb2 == 0.0 ? 1.0 : 0.0);
    double rmse = sqrt(se / (n > 0 ? n : 1));
    int diverged = bad_nan || cos < 0.99;
    fprintf(stderr, "  L%02d %-13s len=%-5d cos=%.6f max=%.4f(@%d: ref=%.4f got=%.4f) rmse=%.4f nrm=%.2f/%.2f%s\n",
            layer, tag, len, cos, max_abs, max_idx,
            max_idx < n ? ref->vec[max_idx] : 0.0f, max_idx < n ? v[max_idx] : 0.0f,
            rmse, sqrt(na2), sqrt(nb2), diverged ? "  <-- DIVERGE" : "");
}

static void quiet_llama_log(enum ggml_log_level level, const char *text, void *user_data) {
    (void)user_data;
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *backend_dir = NULL;
    const char *prompt = NULL;
    const char *prompt_file = NULL;
    const char *ids_file = NULL;
    const char *suite = "medium";
    int chunk = 64, xellm_chunk = -1, gen = 16, ctx_len = 4096, threads = 14, ngl = 999;
    int use_gpu = 1, fp16 = 0, act_f16 = -1, act_f32 = -1, stop_on_top1 = 0, stop_on_div = 1;
    int trace_pos = -1, trace_ref_fp16 = -1;
    double kl_thresh = 0.50, cos_thresh = 0.95;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(stdout); return 0; }
        if (!strcmp(a, "--gpu")) { use_gpu = 1; continue; }
        if (!strcmp(a, "--no-gpu")) { use_gpu = 0; continue; }
        if (!strcmp(a, "--fp16")) { fp16 = 1; continue; }
        if (!strcmp(a, "--no-fp16")) { fp16 = 0; continue; }
        if (!strcmp(a, "--act-f16")) { act_f16 = 1; act_f32 = 0; continue; }
        if (!strcmp(a, "--no-act-f16")) { act_f16 = 0; continue; }
        if (!strcmp(a, "--act-q8")) { act_f16 = 0; act_f32 = 0; continue; }
        if (!strcmp(a, "--no-act-q8")) { act_f16 = 1; continue; }
        if (!strcmp(a, "--act-f32")) { act_f32 = 1; continue; }
        if (!strcmp(a, "--no-act-f32")) { act_f32 = 0; continue; }
        if (!strcmp(a, "--stop-on-top1")) { stop_on_top1 = 1; continue; }
        if (!strcmp(a, "--no-stop-on-top1")) { stop_on_top1 = 0; continue; }
        if (!strcmp(a, "--stop-on-div")) { stop_on_div = 1; continue; }
        if (!strcmp(a, "--no-stop-on-div")) { stop_on_div = 0; continue; }
        if (!strcmp(a, "--backend-dir") && i + 1 < argc) { backend_dir = argv[++i]; continue; }
        if ((!strcmp(a, "-p") || !strcmp(a, "--prompt")) && i + 1 < argc) { prompt = argv[++i]; continue; }
        if (!strcmp(a, "--prompt-file") && i + 1 < argc) { prompt_file = argv[++i]; continue; }
        if (!strcmp(a, "--ids-file") && i + 1 < argc) { ids_file = argv[++i]; continue; }
        if (!strcmp(a, "--suite") && i + 1 < argc) { suite = argv[++i]; continue; }
        if (!strcmp(a, "--chunk") && i + 1 < argc) { chunk = atoi(argv[++i]); continue; }
        if (!strcmp(a, "--lfm-chunk") && i + 1 < argc) { xellm_chunk = atoi(argv[++i]); continue; }
        if (!strcmp(a, "--gen") && i + 1 < argc) { gen = atoi(argv[++i]); continue; }
        if (!strcmp(a, "--ctx") && i + 1 < argc) { ctx_len = atoi(argv[++i]); continue; }
        if (!strcmp(a, "-t") && i + 1 < argc) { threads = atoi(argv[++i]); continue; }
        if (!strcmp(a, "--ngl") && i + 1 < argc) { ngl = atoi(argv[++i]); continue; }
        if (!strcmp(a, "--kl-thresh") && i + 1 < argc) { kl_thresh = atof(argv[++i]); continue; }
        if (!strcmp(a, "--cos-thresh") && i + 1 < argc) { cos_thresh = atof(argv[++i]); continue; }
        if (!strcmp(a, "--trace-pos") && i + 1 < argc) { trace_pos = atoi(argv[++i]); continue; }
        if (!strcmp(a, "--trace-ref") && i + 1 < argc) {
            const char *rv = argv[++i];
            if (!strcmp(rv, "fp16")) trace_ref_fp16 = 1;
            else if (!strcmp(rv, "cpu")) trace_ref_fp16 = 0;
            else { fprintf(stderr, "error: invalid --trace-ref '%s'\n", rv); return 2; }
            continue;
        }
        if (a[0] != '-' && !model_path) { model_path = a; continue; }
        fprintf(stderr, "error: unknown/incomplete option '%s'\n", a);
        usage(stderr);
        return 2;
    }

    if (!model_path || chunk < 1 || gen < 0) {
        usage(stderr);
        return 2;
    }
    if (xellm_chunk < 0) xellm_chunk = chunk;
    if (!use_gpu) setenv("XELLM_GPU", "0", 1);

    /* 1. Open xellm model & optional tokenizer */
    xellm_model m;
    char err[512];
    if (xellm_model_open(&m, model_path, err, sizeof err) != 0) {
        fprintf(stderr, "error: xellm_model_open: %s\n", err);
        return 1;
    }
    xellm_tok *tk = xellm_tok_new(&m.gguf);

    /* 2. Init llama.cpp SYCL backend + model */
    llama_log_set(quiet_llama_log, NULL);
    if (backend_dir && *backend_dir) ggml_backend_load_all_from_path(backend_dir);
    else ggml_backend_load_all();
    llama_backend_init();

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = (trace_pos >= 0) ? 0 : ngl;
    mp.vocab_only = (trace_pos >= 0);
    struct llama_model *lm = llama_model_load_from_file(model_path, mp);
    if (!lm) {
        fprintf(stderr, "error: llama_model_load_from_file failed\n");
        xellm_tok_free(tk); xellm_model_close(&m); llama_backend_free();
        return 1;
    }
    const struct llama_vocab *vocab = llama_model_get_vocab(lm);
    const int V = m.cfg.n_vocab;
    if (llama_vocab_n_tokens(vocab) != V) {
        fprintf(stderr, "error: vocab size mismatch %d vs %d\n", llama_vocab_n_tokens(vocab), V);
        return 1;
    }

    /* 3. Prepare identical token IDs */
    int32_t *ids = NULL;
    int n_prompt = 0;
    if (ids_file) {
        char *buf = read_file_str(ids_file, NULL);
        if (!buf) { fprintf(stderr, "error: cannot read '%s'\n", ids_file); return 1; }
        n_prompt = parse_ids_flex(buf, &ids);
        free(buf);
    } else {
        char *fbuf = NULL;
        const char *ptxt = prompt;
        if (prompt_file) {
            fbuf = read_file_str(prompt_file, NULL);
            if (!fbuf) { fprintf(stderr, "error: cannot read '%s'\n", prompt_file); return 1; }
            ptxt = fbuf;
        } else if (!ptxt) {
            ptxt = default_prompt_for_arch(m.cfg.arch, suite);
        }
        size_t plen = strlen(ptxt);
        int cap = (int)plen + 64;
        ids = malloc(sizeof(int32_t) * (size_t)cap);
        int k = llama_tokenize(vocab, ptxt, (int32_t)plen, ids, cap, true, true);
        if (k < 0) {
            cap = -k + 8;
            ids = realloc(ids, sizeof(int32_t) * (size_t)cap);
            k = llama_tokenize(vocab, ptxt, (int32_t)plen, ids, cap, true, true);
        }
        n_prompt = k;
        free(fbuf);
    }
    if (n_prompt < 1) {
        fprintf(stderr, "error: empty token sequence\n");
        return 1;
    }
    if (ctx_len < n_prompt + gen) ctx_len = n_prompt + gen + 64;

    /* 4. Self-trace mode when --trace-pos >= 0 (compares target vs CPU/FP16 reference intra-layer) */
    if (trace_pos >= 0) {
        if (trace_pos >= n_prompt) {
            fprintf(stderr, "error: --trace-pos %d >= n_prompt %d\n", trace_pos, n_prompt);
            return 2;
        }
        int ref_fp16 = (trace_ref_fp16 >= 0) ? trace_ref_fp16 : (use_gpu ? 0 : 1);
        xellm_engine *eng_ref = xellm_engine_new(&m, threads, xellm_chunk, 1);
        xellm_engine *eng_tgt = xellm_engine_new(&m, threads, xellm_chunk, 1);
        if (eng_ref) { xellm_engine_set_gpu(eng_ref, 0); xellm_engine_set_fp16(eng_ref, ref_fp16); }
        if (eng_tgt) { xellm_engine_set_gpu(eng_tgt, use_gpu ? 1 : 0); xellm_engine_set_fp16(eng_tgt, fp16); }
        xellm_session *ls_ref = eng_ref ? xellm_session_new(eng_ref, ctx_len) : NULL;
        xellm_session *ls_tgt = eng_tgt ? xellm_session_new(eng_tgt, ctx_len) : NULL;
        if (!ls_ref || !ls_tgt) { fprintf(stderr, "error: trace session init failed\n"); return 1; }

        char piece[64] = "?";
        if (tk) {
            int pl = xellm_tok_decode(tk, ids[trace_pos], 0, piece, sizeof piece);
            if (pl >= 0 && pl < (int)sizeof piece) piece[pl] = 0;
        }
        fprintf(stderr, "[sycl_diverge --trace-pos] pos=%d tok=%d ('%s') chunk=%d target=%s ref=%s\n",
                trace_pos, ids[trace_pos], piece, chunk, xellm_engine_kernel(eng_tgt), xellm_engine_kernel(eng_ref));

        trace_buf_t tb = { 0 };
        xellm_session_set_trace(ls_ref, trace_pos, trace_rec_cb, &tb);
        xellm_session_set_trace(ls_tgt, trace_pos, trace_cmp_cb, &tb);

        float *lg_ref = malloc(sizeof(float) * (size_t)chunk * (size_t)V);
        float *lg_tgt = malloc(sizeof(float) * (size_t)chunk * (size_t)V);
        for (int off = 0; off <= trace_pos; off += chunk) {
            int cn = (n_prompt - off < chunk) ? (n_prompt - off) : chunk;
            int need_lg = (trace_pos >= off && trace_pos < off + cn);
            if (need_lg) {
                xellm_forward_spec(ls_ref, ids + off, cn, lg_ref, NULL);
                xellm_forward_spec(ls_tgt, ids + off, cn, lg_tgt, NULL);
                int ti = trace_pos - off;
                cmp_res_t r = compare_vec(lg_ref + (size_t)ti * V, lg_tgt + (size_t)ti * V, V);
                fprintf(stderr, "  [logits pos=%d] KL=%.5f cos=%.5f max_abs=%.3f top1=%d vs %d\n",
                        trace_pos, r.kl, r.cos, r.max_abs, r.top1_a, r.top1_b);
                print_top5("trace_ref", tk, lg_ref + (size_t)ti * V, V);
                print_top5("trace_tgt", tk, lg_tgt + (size_t)ti * V, V);
                break;
            }
            xellm_forward(ls_ref, ids + off, cn, NULL);
            xellm_forward(ls_tgt, ids + off, cn, NULL);
        }
        for (int i = 0; i < tb.n; i++) free(tb.recs[i].vec);
        free(tb.recs);
        free(lg_ref); free(lg_tgt);
        free(ids);
        xellm_session_free(ls_ref); xellm_session_free(ls_tgt);
        xellm_engine_free(eng_ref); xellm_engine_free(eng_tgt);
        xellm_tok_free(tk); xellm_model_close(&m);
        llama_model_free(lm); llama_backend_free();
        return 0;
    }

    /* 4. Create contexts on both engines */
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)ctx_len;
    cp.n_batch = (uint32_t)chunk;
    cp.n_ubatch = (uint32_t)chunk;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    struct llama_context *lctx = llama_init_from_model(lm, cp);

    xellm_engine *eng = xellm_engine_new(&m, threads, xellm_chunk, 1);
    if (eng) {
        xellm_engine_set_fp16(eng, fp16);
        xellm_engine_set_act_f16(eng, act_f16);
        xellm_engine_set_act_f32(eng, act_f32);
        xellm_engine_set_gpu(eng, use_gpu ? 1 : 0);
    }
    xellm_session *ls = eng ? xellm_session_new(eng, ctx_len) : NULL;
    if (!lctx || !ls) {
        fprintf(stderr, "error: failed to initialize engine contexts\n");
        return 1;
    }

    fprintf(stderr, "[sycl_diverge] model=%s n_prompt=%d gen=%d chunk=%d xellm_chunk=%d kernel=%s ngl=%d\n",
            model_path, n_prompt, gen, chunk, xellm_engine_batch(eng), xellm_engine_kernel(eng), ngl);

    float *xellm_lg = malloc(sizeof(float) * (size_t)chunk * (size_t)V);
    struct llama_batch batch = llama_batch_init(chunk, 0, 1);
    if (!xellm_lg) { fprintf(stderr, "error: OOM\n"); return 1; }

    int diverged = 0;
    double worst_kl = 0.0, worst_cos = 1.0, worst_abs = 0.0, sum_kl = 0.0;
    int worst_pos = 0, top1_matches = 0, total_checked = 0;
    int32_t next_orc_tok = 0;

    /* 5. Lockstep prefill chunk-by-chunk */
    for (int off = 0; off < n_prompt; off += chunk) {
        int cn = (n_prompt - off < chunk) ? (n_prompt - off) : chunk;
        batch.n_tokens = cn;
        for (int i = 0; i < cn; i++) {
            batch.token[i] = ids[off + i];
            batch.pos[i] = off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        if (llama_decode(lctx, batch) != 0) {
            fprintf(stderr, "error: llama_decode failed at off=%d\n", off);
            return 1;
        }
        if (xellm_forward_spec(ls, ids + off, cn, xellm_lg, NULL) != 0) {
            fprintf(stderr, "error: xellm_forward_spec failed at off=%d\n", off);
            return 1;
        }
        for (int i = 0; i < cn; i++) {
            int pos = off + i;
            const float *olg = llama_get_logits_ith(lctx, i);
            const float *flg = xellm_lg + (size_t)i * (size_t)V;
            cmp_res_t r = compare_vec(olg, flg, V);
            sum_kl += r.kl;
            total_checked++;
            if (r.top1_a == r.top1_b) top1_matches++;
            if (r.kl > worst_kl) { worst_kl = r.kl; worst_pos = pos; }
            if (r.cos < worst_cos) worst_cos = r.cos;
            if (r.max_abs > worst_abs) worst_abs = r.max_abs;
            next_orc_tok = r.top1_a;

            int bad = (r.kl > kl_thresh) || (r.cos < cos_thresh) || (stop_on_top1 && r.top1_a != r.top1_b);
            if (bad) {
                char piece[64] = "?";
                if (tk) {
                    int pl = xellm_tok_decode(tk, ids[pos], 0, piece, sizeof piece);
                    if (pl >= 0 && pl < (int)sizeof piece) piece[pl] = 0;
                }
                fprintf(stderr,
                        "DIVERGENCE at pos=%d (prefill) tok=%d ('%s'): KL=%.5f cos=%.5f max_abs=%.3f top1=%d vs %d\n",
                        pos, ids[pos], piece, r.kl, r.cos, r.max_abs, r.top1_a, r.top1_b);
                print_top5("sycl_oracle", tk, olg, V);
                print_top5("xellm   ", tk, flg, V);
                diverged = 1;
                if (stop_on_div) break;
            }
        }
        if (diverged && stop_on_div) break;
    }

    /* 6. Lockstep greedy decode steps (following oracle greedy token) */
    for (int g = 0; g < gen && !(diverged && stop_on_div); g++) {
        int pos = n_prompt + g;
        int32_t cur_tok = next_orc_tok;
        batch.n_tokens = 1;
        batch.token[0] = cur_tok;
        batch.pos[0] = pos;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        if (llama_decode(lctx, batch) != 0 || xellm_forward(ls, &cur_tok, 1, xellm_lg) != 0) {
            fprintf(stderr, "error: decode step failed at pos=%d\n", pos);
            return 1;
        }
        const float *olg = llama_get_logits_ith(lctx, 0);
        cmp_res_t r = compare_vec(olg, xellm_lg, V);
        sum_kl += r.kl;
        total_checked++;
        if (r.top1_a == r.top1_b) top1_matches++;
        if (r.kl > worst_kl) { worst_kl = r.kl; worst_pos = pos; }
        if (r.cos < worst_cos) worst_cos = r.cos;
        if (r.max_abs > worst_abs) worst_abs = r.max_abs;
        next_orc_tok = r.top1_a;

        int bad = (r.kl > kl_thresh) || (r.cos < cos_thresh) || (stop_on_top1 && r.top1_a != r.top1_b);
        if (bad) {
            char piece[64] = "?";
            if (tk) {
                int pl = xellm_tok_decode(tk, cur_tok, 0, piece, sizeof piece);
                if (pl >= 0 && pl < (int)sizeof piece) piece[pl] = 0;
            }
            fprintf(stderr,
                    "DIVERGENCE at pos=%d (decode) tok=%d ('%s'): KL=%.5f cos=%.5f max_abs=%.3f top1=%d vs %d\n",
                    pos, cur_tok, piece, r.kl, r.cos, r.max_abs, r.top1_a, r.top1_b);
            print_top5("sycl_oracle", tk, olg, V);
            print_top5("xellm   ", tk, xellm_lg, V);
            diverged = 1;
            if (stop_on_div) break;
        }
    }

    printf("[summary] checked=%d/%d mean_kl=%.5f worst_kl=%.5f (pos=%d) min_cos=%.5f max_abs=%.3f top1=%.1f%% status=%s\n",
           total_checked, n_prompt + gen, total_checked ? sum_kl / total_checked : 0.0,
           worst_kl, worst_pos, worst_cos, worst_abs,
           total_checked ? (100.0 * top1_matches / total_checked) : 0.0,
           diverged ? "FAIL" : "PASS");

    llama_batch_free(batch);
    free(xellm_lg);
    free(ids);
    xellm_session_free(ls);
    xellm_engine_free(eng);
    xellm_tok_free(tk);
    xellm_model_close(&m);
    llama_free(lctx);
    llama_model_free(lm);
    llama_backend_free();
    return diverged ? 1 : 0;
}
