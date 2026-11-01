#define _GNU_SOURCE
#include "engine.h"
#include "tok.h"
#include "tools.h"
#include "streamer.h"
#include <readline/readline.h>
#include <readline/history.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static void on_sigint(int sig) { (void)sig; g_stop = 1; }

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void usage_main(FILE *f) {
    fprintf(f,
        "lfmolith - minimal CPU inference engine for LiquidAI LFM3 GGUF models\n\n"
        "Usage:\n"
        "  lfmolith <command> [options] MODEL.gguf\n"
        "  lfmolith <command> MODEL.gguf [options]\n"
        "  lfmolith <command> -h | --help\n\n"
        "Commands:\n"
        "  info    Inspect GGUF architecture, layer schedule, and tensor summary\n"
        "  run     Single-shot text or token-ID completion\n"
        "  chat    Interactive multi-turn ChatML REPL with /undo, /reset, /think\n"
        "  bench   Measure prompt processing (pp) and token generation (tg) speed\n"
        "  debug   Development/debug tools (e.g. debug markdown-renderer)\n\n"
        "Environment:\n"
        "  LFMX_KERNEL=ref|avx2|vnni   Override quantized dot-product kernel\n");
}

static void usage_info(FILE *f) {
    fprintf(f,
        "Usage: lfmolith info [options] MODEL.gguf\n\n"
        "Print model hyperparameters, hybrid conv/attention layer schedule, and tensor sizes.\n");
}

static void usage_run(FILE *f) {
    fprintf(f,
        "Usage: lfmolith run [options] MODEL.gguf (-p PROMPT | --ids ID,...)\n\n"
        "Run single-shot completion from a text prompt or raw comma-separated token IDs.\n\n"
        "Prompt Options:\n"
        "  -p, --prompt TEXT    Input prompt string (tokenized with GGUF BPE vocabulary)\n"
        "      --ids 1,2,3      Input raw token IDs (bypasses BPE tokenizer)\n"
        "  -n TOKENS            Number of tokens to generate (default: 32)\n\n"
        "Sampling Options:\n"
        "      --temp FLOAT     Sampling temperature; 0 = greedy argmax (default: 0.0)\n"
        "      --topk INT       Top-K sampling cutoff; 0 = disabled (default: 50)\n"
        "      --topp FLOAT     Top-P (nucleus) cumulative probability (default: 0.95)\n"
        "      --seed UINT64    RNG seed for stochastic sampling (default: 1)\n\n"
        "Engine Options:\n"
        "      --ctx TOKENS     Max context length; 0 = full model context (default: 0)\n"
        "  -t THREADS           Worker thread count; 0 = auto fast cores (default: 14)\n"
        "      --batch TOKENS   Prefill micro-batch chunk size (default: 128)\n"
        "      --pin, --no-pin  Pin worker threads to logical CPUs (default: --pin)\n"
        "      --fp16, --no-fp16 Use unquantized float activations instead of Q8_0/Q8_K (default: --no-fp16)\n");
}

static void usage_chat(FILE *f) {
    fprintf(f,
        "Usage: lfmolith chat [options] MODEL.gguf\n\n"
        "Start an interactive multi-turn ChatML REPL session.\n\n"
        "Chat Options:\n"
        "  -s, --system TEXT    Optional system prompt prepended to conversation\n"
        "      --tools read     Enable read-only tool calling (read_file, glob_files, grep_files)\n"
        "      --think, --no-think Enable <think> reasoning traces by default (default: --think)\n"
        "      --raw, --no-raw  Output raw tool calls and responses without minimal UI (default: --no-raw)\n\n"
        "Sampling Options:\n"
        "      --temp FLOAT     Sampling temperature; 0 = greedy argmax (default: 0.1)\n"
        "      --topk INT       Top-K sampling cutoff; 0 = disabled (default: 50)\n"
        "      --topp FLOAT     Top-P (nucleus) cumulative probability (default: 0.95)\n"
        "      --seed UINT64    RNG seed for stochastic sampling (default: 1)\n\n"
        "Engine Options:\n"
        "      --ctx TOKENS     Max context length; 0 = full model context (default: 0)\n"
        "  -t THREADS           Worker thread count; 0 = auto fast cores (default: 14)\n"
        "      --batch TOKENS   Prefill micro-batch chunk size (default: 128)\n"
        "      --pin, --no-pin  Pin worker threads to logical CPUs (default: --pin)\n"
        "      --fp16, --no-fp16 Use unquantized float activations instead of Q8_0/Q8_K (default: --no-fp16)\n\n"
        "REPL Slash Commands:\n"
        "  /reset, /clear       Clear conversation history back to system prompt\n"
        "  /undo                Rewind last turn (exact conv + KV checkpoint restore)\n"
        "  /think [on|off]      Toggle or set <think> reasoning mode\n"
        "  /raw [on|off]        Toggle raw tool calling / thinking output\n"
        "  /help                Show REPL commands\n"
        "  /exit, /quit         Exit REPL (Ctrl+C interrupts current generation)\n");
}

static void usage_bench(FILE *f) {
    fprintf(f,
        "Usage: lfmolith bench [options] MODEL.gguf\n\n"
        "Benchmark prompt processing (pp) and token generation (tg) throughput.\n\n"
        "Benchmark Options:\n"
        "      --pp TOKENS      Prompt tokens per prefill pass; 0 = skip (default: 128)\n"
        "      --tg TOKENS      Generated tokens per decode pass; 0 = skip (default: 32)\n"
        "      --depth D1,D2    Comma-separated prior KV cache depths (default: 0)\n"
        "      --reps N         Repetitions per depth; reports median (default: 3)\n\n"
        "Engine Options:\n"
        "  -t THREADS           Worker thread count; 0 = auto fast cores (default: 14)\n"
        "      --batch TOKENS   Prefill micro-batch chunk size (default: 128)\n"
        "      --pin, --no-pin  Pin worker threads to logical CPUs (default: --pin)\n"
        "      --fp16, --no-fp16 Use unquantized float activations instead of Q8_0/Q8_K (default: --no-fp16)\n");
}

static int usage_cmd(const char *cmd, FILE *f) {
    if (!cmd) { usage_main(f); return 0; }
    if (!strcmp(cmd, "info"))  { usage_info(f);  return 0; }
    if (!strcmp(cmd, "run"))   { usage_run(f);   return 0; }
    if (!strcmp(cmd, "chat"))  { usage_chat(f);  return 0; }
    if (!strcmp(cmd, "bench")) { usage_bench(f); return 0; }
    if (!strcmp(cmd, "debug")) {
        fprintf(f,
            "Usage: lfmolith debug (markdown-renderer | tool-renderer)\n\n"
            "Display sample markdown or tool calls through the streaming terminal renderer.\n");
        return 0;
    }
    usage_main(f);
    return -1;
}

static int is_help(const char *s) { return s && (!strcmp(s, "-h") || !strcmp(s, "--help") || !strcmp(s, "help")); }

static int parse_ids(const char *s, int32_t **out) {
    int cap = 16, n = 0; int32_t *v = malloc(sizeof(int32_t) * cap);
    for (const char *p = s; *p;) {
        char *e; long x = strtol(p, &e, 10);
        if (e == p) { free(v); return -1; }
        if (n == cap) v = realloc(v, sizeof(int32_t) * (cap *= 2));
        v[n++] = (int32_t)x;
        p = *e == ',' ? e + 1 : e;
        if (*e && *e != ',') { free(v); return -1; }
    }
    *out = v; return n;
}

typedef struct {
    int threads, ctx, n, batch, pp, tg, reps, topk, pin, think, raw, fp16, has_temp;
    float temp, topp; uint64_t seed;
    const char *ids, *prompt, *system, *depth, *tools, *model_path;
} opts;

static int parse_bool(const char *v) {
    if (!v) return 1;
    if (!strcmp(v, "1") || !strcasecmp(v, "true") || !strcasecmp(v, "yes") || !strcasecmp(v, "on")) return 1;
    if (!strcmp(v, "0") || !strcasecmp(v, "false") || !strcasecmp(v, "no") || !strcasecmp(v, "off")) return 0;
    return atoi(v) != 0;
}

static int parse_opts(int argc, char **argv, opts *o) {
    *o = (opts){
        .threads = 14,
        .ctx = 0,
        .n = 32,
        .batch = 128,
        .pp = 128,
        .tg = 32,
        .reps = 3,
        .topk = 50,
        .pin = 1,
        .think = 1,
        .raw = 0,
        .fp16 = 0,
        .has_temp = 0,
        .temp = 0.0f,
        .topp = 0.95f,
        .seed = 1,
        .ids = NULL,
        .prompt = NULL,
        .system = NULL,
        .depth = "0",
        .tools = NULL,
        .model_path = NULL
    };
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (a[0] != '-') {
            if (!o->model_path) {
                o->model_path = a;
                continue;
            } else {
                fprintf(stderr, "error: unexpected extra argument '%s'\n", a);
                return -1;
            }
        }
        if (!strcmp(a, "--pin")) { o->pin = 1; continue; }
        if (!strcmp(a, "--no-pin")) { o->pin = 0; continue; }
        if (!strcmp(a, "--think")) { o->think = 1; continue; }
        if (!strcmp(a, "--no-think")) { o->think = 0; continue; }
        if (!strcmp(a, "--raw")) { o->raw = 1; continue; }
        if (!strcmp(a, "--no-raw")) { o->raw = 0; continue; }
        if (!strcmp(a, "--fp16")) { o->fp16 = 1; continue; }
        if (!strcmp(a, "--no-fp16")) { o->fp16 = 0; continue; }

        const char *eq = strchr(a, '=');
        char opt_buf[64];
        const char *opt = a;
        const char *v = NULL;
        if (eq) {
            size_t n = (size_t)(eq - a);
            if (n >= sizeof(opt_buf)) n = sizeof(opt_buf) - 1;
            memcpy(opt_buf, a, n);
            opt_buf[n] = 0;
            opt = opt_buf;
            v = eq + 1;
        } else {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: option '%s' requires a value\n", a);
                return -1;
            }
            v = argv[++i];
        }

        if (!strcmp(opt, "--pin")) o->pin = parse_bool(v);
        else if (!strcmp(opt, "--no-pin")) o->pin = !parse_bool(v);
        else if (!strcmp(opt, "--think")) o->think = parse_bool(v);
        else if (!strcmp(opt, "--no-think")) o->think = !parse_bool(v);
        else if (!strcmp(opt, "--raw")) o->raw = parse_bool(v);
        else if (!strcmp(opt, "--no-raw")) o->raw = !parse_bool(v);
        else if (!strcmp(opt, "--fp16")) o->fp16 = parse_bool(v);
        else if (!strcmp(opt, "--no-fp16")) o->fp16 = !parse_bool(v);
        else if (!strcmp(opt, "--tools")) {
            if (strcmp(v, "read") != 0) {
                fprintf(stderr, "error: unsupported --tools mode '%s' (supported: read)\n", v);
                return -1;
            }
            o->tools = v;
        }
        else if (!strcmp(opt, "--ids")) o->ids = v;
        else if (!strcmp(opt, "-p") || !strcmp(opt, "--prompt")) o->prompt = v;
        else if (!strcmp(opt, "-s") || !strcmp(opt, "--system")) o->system = v;
        else if (!strcmp(opt, "-n")) o->n = atoi(v);
        else if (!strcmp(opt, "--ctx")) o->ctx = atoi(v);
        else if (!strcmp(opt, "-t")) o->threads = atoi(v);
        else if (!strcmp(opt, "--batch")) o->batch = atoi(v);
        else if (!strcmp(opt, "--pp")) o->pp = atoi(v);
        else if (!strcmp(opt, "--tg")) o->tg = atoi(v);
        else if (!strcmp(opt, "--reps")) o->reps = atoi(v);
        else if (!strcmp(opt, "--depth")) o->depth = v;
        else if (!strcmp(opt, "--temp")) { o->temp = (float)atof(v); o->has_temp = 1; }
        else if (!strcmp(opt, "--topk")) o->topk = atoi(v);
        else if (!strcmp(opt, "--topp")) o->topp = (float)atof(v);
        else if (!strcmp(opt, "--seed")) o->seed = strtoull(v, NULL, 10);
        else {
            fprintf(stderr, "error: unknown option '%s'\n", opt);
            return -1;
        }
    }
    if (!o->model_path) {
        fprintf(stderr, "error: missing required MODEL.gguf argument\n");
        return -1;
    }
    return 0;
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double median(double *v, int n) { qsort(v, (size_t)n, sizeof *v, cmp_d); return v[n / 2]; }

static int cmd_run(lfm_model *m, const opts *o) {
    lfm_tok *tk = o->prompt ? lfm_tok_new(&m->gguf) : NULL;
    int32_t *ids = NULL; int n = -1;
    if (o->ids) {
        n = parse_ids(o->ids, &ids);
    } else if (o->prompt && tk) {
        int cap = (int)strlen(o->prompt) + 16;
        ids = malloc(sizeof(int32_t) * (size_t)cap);
        int off = 0;
        if (lfm_tok_bos(tk) >= 0) ids[off++] = lfm_tok_bos(tk);
        int k = lfm_tok_encode(tk, o->prompt, -1, 1, ids + off, cap - off);
        n = k >= 0 ? off + k : -1;
    }
    if (n < 1) { fprintf(stderr, "run needs -p PROMPT or --ids a,b,c\n"); free(ids); lfm_tok_free(tk); return 2; }
    const int V = m->cfg.n_vocab;
    int ctx = o->ctx > 0 ? o->ctx : m->cfg.n_ctx;
    if (ctx < n + o->n) { fprintf(stderr, "--ctx %d too small for %d prompt + %d new tokens\n", ctx, n, o->n); free(ids); lfm_tok_free(tk); return 2; }
    lfm_engine *e = lfm_engine_new(m, o->threads, o->batch, o->pin);
    lfm_engine_set_fp16(e, o->fp16);
    lfm_session *s = e ? lfm_session_new(e, ctx) : NULL;
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!s || !lg) { fprintf(stderr, "out of memory / unsupported model dimensions\n"); return 1; }
    lfm_sampler sp; lfm_sampler_init(&sp, o->temp, o->topk, o->topp, o->seed);
    double t0 = now();
    int rc = lfm_forward(s, ids, n, lg);
    double t1 = now();
    if (rc) { fprintf(stderr, "forward failed (%d): token id out of range?\n", rc); return 1; }
    if (!tk) printf("generated:");
    int gen = 0;
    for (; gen < o->n; gen++) {
        int32_t tok = lfm_sample(&sp, lg, V);
        if (tk) {
            if (lfm_tok_is_eos(tk, tok)) { gen++; break; }
            char buf[256];
            int bl = lfm_tok_decode(tk, tok, 0, buf, sizeof buf);
            if (bl > 0) fwrite(buf, 1, (size_t)bl, stdout);
        } else {
            printf(" %d", tok);
        }
        fflush(stdout);
        if (gen + 1 == o->n) { gen++; break; }
        if (lfm_forward(s, &tok, 1, lg)) break;
    }
    double t2 = now();
    fprintf(tk ? stderr : stdout, "\nprefill %d tok in %.3fs (%.1f tok/s)  decode %d tok in %.3fs (%.2f tok/s)  [%s, %d threads]\n",
            n, t1 - t0, n / (t1 - t0), gen, t2 - t1, gen > 1 ? (gen - 1) / (t2 - t1) : 0.0,
            lfm_engine_kernel(e), lfm_engine_threads(e));
    free(lg); free(ids); lfm_tok_free(tk); lfm_session_free(s); lfm_engine_free(e);
    return 0;
}

static int feed_text(lfm_session *s, const lfm_tok *tk, const char *str, float *lg) {
    int cap = (int)strlen(str) + 16;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (!ids) return -1;
    int n = lfm_tok_encode(tk, str, -1, 1, ids, cap);
    int rc = (n > 0) ? lfm_forward(s, ids, n, lg) : (n == 0 ? 0 : -1);
    free(ids);
    return rc;
}

static int feed_prompt_progress(lfm_session *s, const lfm_tok *tk, const char **texts, int n_texts,
                                float *lg, chat_streamer *st, int max_ctx) {
    int total_cap = 64;
    for (int i = 0; i < n_texts; i++) {
        if (texts[i]) total_cap += (int)strlen(texts[i]) + 16;
    }
    int32_t *all_ids = malloc(sizeof(int32_t) * (size_t)total_cap);
    if (!all_ids) return -1;

    int total_toks = 0;
    for (int i = 0; i < n_texts; i++) {
        if (!texts[i] || !*texts[i]) continue;
        int n = lfm_tok_encode(tk, texts[i], -1, 1, all_ids + total_toks, total_cap - total_toks);
        if (n > 0) total_toks += n;
    }

    if (total_toks <= 0) {
        free(all_ids);
        return 0;
    }

    int chunk_size = lfm_session_batch(s);
    double t0 = streamer_now();

    if (st && st->tty && total_toks > chunk_size) {
        streamer_draw_pp_progress(st, 0, total_toks, t0, lfm_session_pos(s), max_ctx);
    }

    int rc = 0;
    for (int off = 0; off < total_toks; off += chunk_size) {
        if (g_stop) { rc = -1; break; }
        int cn = (total_toks - off < chunk_size) ? (total_toks - off) : chunk_size;
        float *cur_lg = (off + cn == total_toks) ? lg : NULL;
        rc = lfm_forward(s, all_ids + off, cn, cur_lg);
        if (rc) break;

        if (st && st->tty) {
            int cur = off + cn;
            streamer_draw_pp_progress(st, cur, total_toks, t0, lfm_session_pos(s), max_ctx);
        }
    }
    free(all_ids);
    return rc;
}

static char *chat_cmd_generator(const char *text, int state) {
    static const char *cmds[] = {
        "/reset", "/undo", "/think", "/raw", "/quit", "/exit", "/help", "/clear", NULL
    };
    static int idx, len;
    if (!state) {
        idx = 0;
        len = (int)strlen(text);
    }
    while (cmds[idx]) {
        const char *name = cmds[idx++];
        if (strncmp(name, text, (size_t)len) == 0) {
            return strdup(name);
        }
    }
    return NULL;
}

static char **chat_completion(const char *text, int start, int end) {
    (void)end;
    if (start == 0 && text[0] == '/') {
        return rl_completion_matches(text, chat_cmd_generator);
    }
    return NULL;
}

static int check_sigint(void) {
    if (g_stop) {
        rl_done = 1;
    }
    return 0;
}

static int cmd_chat(lfm_model *m, const opts *o) {
    lfm_tok *tk = lfm_tok_new(&m->gguf);
    if (!tk) { fprintf(stderr, "model has no BPE tokenizer in GGUF metadata\n"); return 1; }
    int ctx = o->ctx > 0 ? o->ctx : m->cfg.n_ctx;
    float temp = o->has_temp ? o->temp : 0.1f;
    int think = o->think;
    int raw = o->raw;
    const int V = m->cfg.n_vocab;

    lfm_engine *e = lfm_engine_new(m, o->threads, o->batch, o->pin);
    lfm_engine_set_fp16(e, o->fp16);
    lfm_session *s = e ? lfm_session_new(e, ctx) : NULL;
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!s || !lg) { fprintf(stderr, "out of memory\n"); return 1; }
    lfm_sampler sp; lfm_sampler_init(&sp, temp, o->topk, o->topp, o->seed);

    int tty = isatty(STDIN_FILENO);
    struct sigaction sa = { 0 }; sa.sa_handler = on_sigint; sigaction(SIGINT, &sa, NULL);

    lfm_ckpt * history[128] = { 0 };
    int n_hist = 0;

    int32_t bos = lfm_tok_bos(tk);
    if (bos >= 0) lfm_forward(s, &bos, 1, NULL);
    int has_tools = (o->tools && !strcmp(o->tools, "read"));
    if (has_tools || (o->system && *o->system)) {
        feed_text(s, tk, "<|im_start|>system\n", NULL);
        if (has_tools) {
            feed_text(s, tk, tools_read_schema(), NULL);
            feed_text(s, tk, "\n", NULL);
        }
        if (o->system && *o->system) {
            feed_text(s, tk, o->system, NULL);
        }
        feed_text(s, tk, "<|im_end|>\n", NULL);
    }
    lfm_ckpt *base_ckpt = lfm_ckpt_save(s);

    if (tty) {
        fprintf(stderr, "lfmolith chat [%s, %d threads, ctx %d, temp %g, think %s%s] — /undo /reset /think /quit\n",
                lfm_engine_kernel(e), lfm_engine_threads(e), ctx, temp, think ? "on" : "off",
                has_tools ? ", tools: read" : "");
    }

    int32_t tc_start_tok = -1, tc_end_tok = -1;
    if (has_tools) {
        lfm_tok_encode(tk, "<tool_call>", 11, 1, &tc_start_tok, 1);
        lfm_tok_encode(tk, "</tool_call>", 12, 1, &tc_end_tok, 1);
    }

    char hist_path[1024] = { 0 };
    const char *home = getenv("HOME");
    if (tty && home && *home) {
        snprintf(hist_path, sizeof hist_path, "%s/.lfmolith_history", home);
        read_history(hist_path);
    }
    if (tty) {
        rl_attempted_completion_function = chat_completion;
        rl_event_hook = check_sigint;
    }

    for (;;) {
        g_stop = 0;
        char *line = NULL;
        if (tty) {
            line = readline("\001\033[1;32m\002▶ \001\033[0m\002");
            if (g_stop || !line) {
                free(line);
                fputc('\n', stdout);
                break;
            }
        } else {
            size_t lcap = 0;
            ssize_t ll = getline(&line, &lcap, stdin);
            if (g_stop || ll < 0) { free(line); break; }
            while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = 0;
        }
        if (line[0] == 0) { free(line); continue; }
        if (tty) add_history(line);

        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) { free(line); break; }
        if (!strcmp(line, "/reset") || !strcmp(line, "/clear")) {
            free(line);
            while (n_hist > 0) lfm_ckpt_free(history[--n_hist]);
            lfm_ckpt_restore(s, base_ckpt);
            if (tty) fprintf(stderr, "[reset to pos %d]\n", lfm_session_pos(s));
            continue;
        }
        if (!strcmp(line, "/undo")) {
            free(line);
            if (n_hist > 0) {
                lfm_ckpt *ck = history[--n_hist];
                lfm_ckpt_restore(s, ck);
                lfm_ckpt_free(ck);
                if (tty) fprintf(stderr, "[rewound to pos %d]\n", lfm_session_pos(s));
            } else if (tty) fprintf(stderr, "[nothing to undo]\n");
            continue;
        }
        if (!strcmp(line, "/think")) {
            free(line);
            think = !think;
            if (tty) fprintf(stderr, "[thinking %s]\n", think ? "on" : "off");
            continue;
        }
        if (!strcmp(line, "/raw")) {
            free(line);
            raw = !raw;
            if (tty) fprintf(stderr, "[raw output %s]\n", raw ? "on" : "off");
            continue;
        }
        if (!strncmp(line, "/raw ", 5)) {
            int val = parse_bool(line + 5);
            free(line);
            raw = val;
            if (tty) fprintf(stderr, "[raw output %s]\n", raw ? "on" : "off");
            continue;
        }
        if (!strcmp(line, "/help")) {
            free(line);
            if (tty) {
                fprintf(stderr,
                    "REPL Commands:\n"
                    "  /reset, /clear       Clear conversation history back to system prompt\n"
                    "  /undo                Rewind last turn (exact conv + KV checkpoint restore)\n"
                    "  /think [on|off]      Toggle or set <think> reasoning mode\n"
                    "  /raw [on|off]        Toggle raw tool calling / thinking output\n"
                    "  /help                Show REPL commands\n"
                    "  /exit, /quit         Exit REPL (Ctrl+C interrupts current generation)\n");
            }
            continue;
        }

        lfm_ckpt *turn_ck = lfm_ckpt_save(s);
        int pos0 = lfm_session_pos(s);
        chat_streamer st_pp;
        memset(&st_pp, 0, sizeof st_pp);
        st_pp.out = stdout;
        st_pp.tty = tty;
        st_pp.raw = raw;
        if (tty) { fputs("\r\n\033[A\r", stdout); fflush(stdout); }
        const char *p_texts[3] = {
            "<|im_start|>user\n",
            line,
            think ? "<|im_end|>\n<|im_start|>assistant\n<think>"
                  : "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        };
        double t0 = now();
        int rc = feed_prompt_progress(s, tk, p_texts, 3, lg, &st_pp, ctx);
        free(line);
        double t1 = now();
        int pp_toks = lfm_session_pos(s) - pos0;
        if (rc) {
            if (tty) fputs("\0337\r\n\033[2K\0338", stdout);
            fprintf(stderr, "[context overflow or error (%d); use /reset or /undo]\n", rc);
            lfm_ckpt_restore(s, turn_ck); lfm_ckpt_free(turn_ck);
            continue;
        }
        if (n_hist < 128) history[n_hist++] = turn_ck; else lfm_ckpt_free(turn_ck);

        chat_streamer st;
        double pp_speed0 = (t1 > t0) ? (pp_toks / (t1 - t0)) : 0.0;
        streamer_init(&st, stdout, tty, think, raw, pp_toks, pp_speed0, ctx, (int (*)(const void *))lfm_session_pos, s, t1);

        int gen = 0, hit_eos = 0;
        int in_tool_call = 0;
        char tc_buf[4096];
        int tc_len = 0;
        tc_buf[0] = 0;
        int n_tool_calls = 0;
        tool_renderer tr;
        if (!st.raw && tty) tool_renderer_init(&tr, &st);
        for (; !g_stop; gen++) {
            st.gen = gen;
            int32_t tok = lfm_sample(&sp, lg, V);
            if (lfm_tok_is_eos(tk, tok)) {
                if (in_tool_call) {
                    in_tool_call = 0;
                } else {
                    gen++; hit_eos = 1; break;
                }
            }
            char buf[256];
            int bl = lfm_tok_decode(tk, tok, 1, buf, sizeof buf);
            if (bl < 0) bl = 0;
            buf[bl] = 0;

            if (has_tools && !in_tool_call) {
                if (tok == tc_start_tok || strstr(buf, "<tool_call>") != NULL) {
                    in_tool_call = 1;
                    tc_len = 0;
                    tc_buf[0] = 0;
                    if (st.in_think) {
                        streamer_finish_think(&st);
                    }
                    streamer_on_tool_call_start(&st);
                    if (!st.raw && tty) {
                        tool_renderer_init(&tr, &st);
                        tr.in_flight = 1;
                    }
                }
            }

            if (in_tool_call) {
                if (tc_len + bl < (int)sizeof(tc_buf) - 1) {
                    memcpy(tc_buf + tc_len, buf, (size_t)bl);
                    tc_len += bl;
                    tc_buf[tc_len] = 0;
                }
                if (!st.raw && tty) {
                    tool_renderer_update_stream(&tr, tc_buf);
                } else if (tty) {
                    fputs("\033[36m", stdout);
                    fwrite(buf, 1, (size_t)bl, stdout);
                    fputs("\033[0m", stdout);
                    fflush(stdout);
                } else {
                    fwrite(buf, 1, (size_t)bl, stdout);
                    fflush(stdout);
                }
                if (lfm_forward(s, &tok, 1, lg)) break;

                if (tok == tc_end_tok || strstr(tc_buf, "</tool_call>") != NULL) {
                    in_tool_call = 0;
                    tool_call tc;
                    if (tools_parse_call(tc_buf, &tc) && n_tool_calls < 16) {
                        n_tool_calls++;
                        char *res = malloc(65536);
                        if (res) {
                            tools_execute(&tc, res, 65536);
                            if (st.raw || !tty) {
                                if (tc_len > 0 && tc_buf[tc_len - 1] != '\n') fputc('\n', stdout);
                                fputs(res, stdout);
                                size_t rlen = strlen(res);
                                if (rlen == 0 || res[rlen - 1] != '\n') fputc('\n', stdout);
                                fflush(stdout);
                            } else {
                                tool_renderer_set_response(&tr, res);
                            }

                            if (tty && (st.raw || !tty)) { fputs("\r\n\033[A\r", stdout); fflush(stdout); }
                            const char *t_texts[4] = {
                                "<|im_end|>\n<|im_start|>tool\n<tool_response>\n",
                                res,
                                "\n</tool_response><|im_end|>\n",
                                think ? "<|im_start|>assistant\n<think>"
                                      : "<|im_start|>assistant\n<think></think>"
                            };
                            if (!st.raw && tty) {
                                st.pp_cb = tool_call_pp_callback;
                                st.pp_user = &tr;
                            }
                            double t_pp0 = now();
                            int pos_pp0 = lfm_session_pos(s);
                            int trc = feed_prompt_progress(s, tk, t_texts, 4, lg, &st, ctx);
                            st.pp_cb = NULL;
                            st.pp_user = NULL;
                            double t_pp1 = now();
                            int pp_res_toks = lfm_session_pos(s) - pos_pp0;
                            double pp_dt = t_pp1 - t_pp0;
                            double pp_speed = (pp_dt > 0.0) ? pp_res_toks / pp_dt : 0.0;

                            if (st.raw || !tty) {
                                if (tty) {
                                    fputs("\0337\r\n\033[2K\0338", stdout);
                                    printf("\033[2m[pp %d @ %.1f tok/s]\033[0m\n", pp_res_toks, pp_speed);
                                } else {
                                    printf("[pp %d @ %.1f tok/s]\n", pp_res_toks, pp_speed);
                                }
                                fflush(stdout);
                            } else {
                                tool_renderer_finish(&tr, pp_res_toks, pp_speed);
                            }

                            free(res);
                            if (trc) {
                                if (tty) {
                                    fputs("\0337\r\n\033[2K\0338", stdout);
                                    fprintf(stderr, "[context overflow during tool response]\n");
                                }
                                break;
                            }
                            streamer_on_tool_call_end(&st, think, pp_res_toks, pp_speed);
                            tc_len = 0;
                            tc_buf[0] = 0;
                            continue;
                        }
                    }
                }
                continue;
            }

            if (bl > 0) {
                streamer_write(&st, buf, bl);
                fflush(stdout);
            }
            if (lfm_forward(s, &tok, 1, lg)) break;
            if (tty) {
                double tn = now();
                if (gen == 0 || tn - st.t_last_stat >= 0.08) {
                    streamer_draw_footer(&st, gen + 1);
                }
            }
        }
        double t2 = now();
        streamer_finish(&st);
        if (g_stop && tty) fprintf(stderr, "[interrupted]\n");
        else if (!hit_eos && tty) fprintf(stderr, "[stopped: context full (%d)]\n", ctx);
        feed_text(s, tk, "<|im_end|>\n", NULL);
        if (tty) {
            fprintf(stderr, "\033[2m[pp %d @ %.1f tok/s | tg %d @ %.1f tok/s | ctx %d/%d]\033[0m\n",
                    pp_toks, pp_toks / (t1 - t0), gen, gen > 0 ? gen / (t2 - t1) : 0.0,
                    lfm_session_pos(s), ctx);
        }
        if (g_stop) break;
    }

    if (hist_path[0]) {
        write_history(hist_path);
        history_truncate_file(hist_path, 1000);
    }
    while (n_hist > 0) lfm_ckpt_free(history[--n_hist]);
    lfm_ckpt_free(base_ckpt);
    if (tty) fprintf(stderr, "\033]0;\007");
    free(lg); lfm_tok_free(tk); lfm_session_free(s); lfm_engine_free(e);
    return 0;
}

static int cmd_bench(lfm_model *m, const opts *o) {
    lfm_engine *e = lfm_engine_new(m, o->threads, o->batch, o->pin);
    lfm_engine_set_fp16(e, o->fp16);
    if (!e) { fprintf(stderr, "engine init failed\n"); return 1; }
    const int V = m->cfg.n_vocab;
    float *lg = malloc(sizeof(float) * (size_t)V);
    int32_t *tok = malloc(sizeof(int32_t) * (size_t)(o->pp > 1 ? o->pp : 1));
    for (int i = 0; i < o->pp; i++) tok[i] = (int32_t)((i * 2654435761u) % (unsigned)V);
    printf("kernel=%s threads=%d batch=%d  (synthetic/real weights; throughput only)\n", lfm_engine_kernel(e), lfm_engine_threads(e), o->batch);
    for (const char *p = o->depth; *p;) {
        char *end; int depth = (int)strtol(p, &end, 10);
        if (end == p) break;
        p = *end == ',' ? end + 1 : end;
        int ctx = depth + o->pp + o->tg + 8;
        lfm_session *s = lfm_session_new(e, ctx);
        if (!s) { fprintf(stderr, "session alloc failed for ctx %d\n", ctx); break; }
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
        lfm_session_free(s);
    }
    free(lg); free(tok); lfm_engine_free(e);
    return 0;
}

static int cmd_debug_markdown_renderer(void) {
    int tty = isatty(STDOUT_FILENO);
    chat_streamer st;
    streamer_init(&st, stdout, tty, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());

    const char *sample =
        "# Overview of lfmolith\n\n"
        "This is a demonstration of the streaming **markdown renderer** with *italic emphasis*, "
        "and inline code `lfm_forward(session, tokens, n, logits)`.\n\n"
        "## C Inference Kernel\n\n"
        "```c\n"
        "#include <stdio.h>\n"
        "#include \"engine.h\"\n\n"
        "int main(void) {\n"
        "    printf(\"Fast quantized inference ready!\\n\");\n"
        "    return 0;\n"
        "}\n"
        "```\n\n"
        "And a Python example:\n\n"
        "```python\n"
        "def benchmark(model, tokens=64):\n"
        "    print(f\"Running decode benchmark for {tokens} tokens...\")\n"
        "    return 62.04\n"
        "```\n\n"
        "### Key Capabilities\n\n"
        "* AVX2 and AVX-VNNI quantized matrix multiplication\n"
        "* Automatic light/dark terminal detection via OSC 11 and COLORFGBG\n"
        "* Full-width code block rectangles with right-aligned language badges\n"
        "* Blue background with pure white text for headings\n\n";

    size_t slen = strlen(sample);
    for (size_t i = 0; i < slen; ) {
        size_t chunk = 1 + (rand() % 4);
        if (i + chunk > slen) chunk = slen - i;
        streamer_write(&st, sample + i, (int)chunk);
        i += chunk;
        if (tty) {
            fflush(stdout);
            struct timespec ts = { 0, 3000000 }; /* 3ms per chunk */
            nanosleep(&ts, NULL);
        }
    }
    streamer_finish(&st);
    return 0;
}

static int cmd_debug_tool_renderer(void) {
    int tty = isatty(STDOUT_FILENO);
    chat_streamer st;
    streamer_init(&st, stdout, tty, 1, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());

    /* Phase 1: Reasoning before tool call */
    const char *think1 =
        "Let me see what tools are available to inspect the files.\n"
        "We have read_file, glob_files, and grep_files.\n"
        "I need to read the streamer header to check function prototypes.\n"
        "Let me call read_file with path src/streamer.h and line range 1 to 25.\n";

    size_t tlen1 = strlen(think1);
    for (size_t i = 0; i < tlen1; ) {
        size_t c = 1 + (rand() % 5);
        if (i + c > tlen1) c = tlen1 - i;
        st.gen++;
        streamer_write(&st, think1 + i, (int)c);
        i += c;
        streamer_draw_footer(&st, st.gen);
        if (tty) { struct timespec ts = { 0, 6000000 }; nanosleep(&ts, NULL); }
    }

    /* Phase 2: In-flight tool call */
    tool_renderer tr;
    tool_renderer_init(&tr, &st);
    tr.in_flight = 1;

    const char *streamed_chunks[] = {
        "<tool_call>\n<function=read",
        "_file>\n<parameter=path>src/st",
        "reamer.h</parameter>\n<parameter=start_line>1</parameter>\n",
        "<parameter=end_line>25</parameter>\n</tool_call>"
    };
    char tc_buf[512] = { 0 };
    for (size_t i = 0; i < sizeof(streamed_chunks) / sizeof(streamed_chunks[0]); i++) {
        strcat(tc_buf, streamed_chunks[i]);
        if (tty) {
            tool_renderer_update_stream(&tr, tc_buf);
            struct timespec ts = { 0, 40000000 }; /* 40ms */
            nanosleep(&ts, NULL);
        }
    }

    /* Phase 3: Tool response preview */
    const char *mock_res =
        "1: /* Minimal streaming markdown renderer and live status line */\n"
        "2: #ifndef LFMX_STREAMER_H\n"
        "3: #define LFMX_STREAMER_H\n"
        "4: #include <stdio.h>\n"
        "5: #include <stdlib.h>\n"
        "6: #include \"tools.h\"\n"
        "7: #include <string.h>\n"
        "8: #include <time.h>\n"
        "9: #include <unistd.h>\n"
        "10: #include <sys/ioctl.h>\n"
        "22: static inline void tool_renderer_init(...) {\n"
        "23: typedef struct {\n"
        "24:     FILE *out;\n"
        "25:     int tty;\n"
        "26: } tool_renderer;\n";
    tool_renderer_set_response(&tr, mock_res);
    if (tty) { struct timespec ts = { 0, 50000000 }; nanosleep(&ts, NULL); }

    /* Phase 4: Prefill progress bar */
    if (tty) {
        for (int p = 1; p <= 4; p++) {
            tool_call_pp_callback(&tr, p * 64, 256, streamer_now() - 0.1, 0, 4096);
            struct timespec ts = { 0, 40000000 };
            nanosleep(&ts, NULL);
        }
    }

    /* Phase 5: Tool call completed */
    tool_renderer_finish(&tr, 256, 1920.4);

    /* Phase 6: Post-tool reasoning */
    streamer_on_tool_call_end(&st, 1, 256, 1920.4);
    const char *think2 =
        "Now that I inspected src/streamer.h, I see the chat_streamer struct\n"
        "and the functions for streaming markdown and tool calling.\n"
        "I can answer the user's question clearly.\n"
        "</think>\n";
    size_t tlen2 = strlen(think2);
    for (size_t i = 0; i < tlen2; ) {
        size_t c = 1 + (rand() % 5);
        if (i + c > tlen2) c = tlen2 - i;
        st.gen++;
        streamer_write(&st, think2 + i, (int)c);
        i += c;
        streamer_draw_footer(&st, st.gen);
        if (tty) { struct timespec ts = { 0, 6000000 }; nanosleep(&ts, NULL); }
    }

    /* Phase 7: Final markdown output */
    const char *resp =
        "# Analysis of streamer.h\n\n"
        "The file defines the streaming markdown renderer:\n"
        "* Minimal tool call display with `○` in flight and `●` completed\n"
        "* Hourglass `⧖` displaying the latest reasoning lines\n\n";
    size_t rlen = strlen(resp);
    for (size_t i = 0; i < rlen; ) {
        size_t c = 1 + (rand() % 4);
        if (i + c > rlen) c = rlen - i;
        st.gen++;
        streamer_write(&st, resp + i, (int)c);
        i += c;
        streamer_draw_footer(&st, st.gen);
        if (tty) { struct timespec ts = { 0, 4000000 }; nanosleep(&ts, NULL); }
    }
    streamer_finish(&st);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { usage_main(stderr); return 2; }
    if (is_help(argv[1])) {
        if (argc >= 3) usage_cmd(argv[2], stdout);
        else usage_main(stdout);
        return 0;
    }
    if (!strcmp(argv[1], "debug")) {
        if (argc >= 3 && !strcmp(argv[2], "markdown-renderer")) {
            return cmd_debug_markdown_renderer();
        }
        if (argc >= 3 && !strcmp(argv[2], "tool-renderer")) {
            return cmd_debug_tool_renderer();
        }
        fprintf(stderr, "Usage: lfmolith debug (markdown-renderer | tool-renderer)\n");
        return 2;
    }
    for (int i = 2; i < argc; i++) {
        if (is_help(argv[i])) {
            return usage_cmd(argv[1], stdout) == 0 ? 0 : 2;
        }
    }
    if (argc < 3) { usage_cmd(argv[1], stderr); return 2; }
    opts o;
    if (parse_opts(argc, argv, &o)) { usage_cmd(argv[1], stderr); return 2; }
    lfm_model m; char err[512];
    if (lfm_model_open(&m, o.model_path, err, sizeof err)) { fprintf(stderr, "error: %s\n", err); return 1; }
    int rc;
    if (!strcmp(argv[1], "info")) { lfm_model_describe(&m, stdout); rc = 0; }
    else if (!strcmp(argv[1], "run")) rc = cmd_run(&m, &o);
    else if (!strcmp(argv[1], "chat")) rc = cmd_chat(&m, &o);
    else if (!strcmp(argv[1], "bench")) rc = cmd_bench(&m, &o);
    else { usage_main(stderr); rc = 2; }
    lfm_model_close(&m);
    return rc;
}
