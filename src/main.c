#define _GNU_SOURCE
#include "engine.h"
#include "tok.h"
#include "tools.h"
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
        "  lfmolith <command> MODEL.gguf [options]\n"
        "  lfmolith <command> -h | --help\n\n"
        "Commands:\n"
        "  info    Inspect GGUF architecture, layer schedule, and tensor summary\n"
        "  run     Single-shot text or token-ID completion\n"
        "  chat    Interactive multi-turn ChatML REPL with /undo, /reset, /think\n"
        "  bench   Measure prompt processing (pp) and token generation (tg) speed\n\n"
        "Environment:\n"
        "  LFMX_KERNEL=ref|avx2|vnni   Override quantized dot-product kernel\n");
}

static void usage_info(FILE *f) {
    fprintf(f,
        "Usage: lfmolith info MODEL.gguf\n\n"
        "Print model hyperparameters, hybrid conv/attention layer schedule, and tensor sizes.\n");
}

static void usage_run(FILE *f) {
    fprintf(f,
        "Usage: lfmolith run MODEL.gguf (-p PROMPT | --ids ID,ID,...) [options]\n\n"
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
        "  -t THREADS           Worker thread count; 0 = auto fast cores (default: 0)\n"
        "      --batch TOKENS   Prefill micro-batch chunk size (default: 128)\n"
        "      --pin            Pin worker threads to logical CPUs\n"
        "      --fp16           Use unquantized float activations instead of Q8_0/Q8_K\n");
}

static void usage_chat(FILE *f) {
    fprintf(f,
        "Usage: lfmolith chat MODEL.gguf [options]\n\n"
        "Start an interactive multi-turn ChatML REPL session.\n\n"
        "Chat Options:\n"
        "  -s, --system TEXT    Optional system prompt prepended to conversation\n"
        "      --tools read     Enable read-only tool calling (read_file, glob_files, grep_files)\n"
        "      --think          Enable <think>...</think> reasoning traces by default\n\n"
        "Sampling Options:\n"
        "      --temp FLOAT     Sampling temperature; 0 = greedy argmax (default: 0.1)\n"
        "      --topk INT       Top-K sampling cutoff; 0 = disabled (default: 50)\n"
        "      --topp FLOAT     Top-P (nucleus) cumulative probability (default: 0.95)\n"
        "      --seed UINT64    RNG seed for stochastic sampling (default: 1)\n\n"
        "Engine Options:\n"
        "      --ctx TOKENS     Max context length; 0 = full model context (default: 0)\n"
        "  -t THREADS           Worker thread count; 0 = auto fast cores (default: 0)\n"
        "      --batch TOKENS   Prefill micro-batch chunk size (default: 128)\n"
        "      --pin            Pin worker threads to logical CPUs\n"
        "      --fp16           Use unquantized float activations instead of Q8_0/Q8_K\n\n"
        "REPL Slash Commands:\n"
        "  /reset               Clear conversation history back to system prompt\n"
        "  /undo                Rewind last turn (exact conv + KV checkpoint restore)\n"
        "  /think [on|off]      Toggle or set <think> reasoning mode\n"
        "  /help                Show REPL commands\n"
        "  /exit, /quit         Exit REPL (Ctrl+C interrupts current generation)\n");
}

static void usage_bench(FILE *f) {
    fprintf(f,
        "Usage: lfmolith bench MODEL.gguf [options]\n\n"
        "Benchmark prompt processing (pp) and token generation (tg) throughput.\n\n"
        "Benchmark Options:\n"
        "      --pp TOKENS      Prompt tokens per prefill pass; 0 = skip (default: 128)\n"
        "      --tg TOKENS      Generated tokens per decode pass; 0 = skip (default: 32)\n"
        "      --depth D1,D2    Comma-separated prior KV cache depths (default: 0)\n"
        "      --reps N         Repetitions per depth; reports median (default: 3)\n\n"
        "Engine Options:\n"
        "  -t THREADS           Worker thread count; 0 = auto fast cores (default: 0)\n"
        "      --batch TOKENS   Prefill micro-batch chunk size (default: 128)\n"
        "      --pin            Pin worker threads to logical CPUs\n"
        "      --fp16           Use unquantized float activations instead of Q8_0/Q8_K\n");
}

static int usage_cmd(const char *cmd, FILE *f) {
    if (!cmd) { usage_main(f); return 0; }
    if (!strcmp(cmd, "info"))  { usage_info(f);  return 0; }
    if (!strcmp(cmd, "run"))   { usage_run(f);   return 0; }
    if (!strcmp(cmd, "chat"))  { usage_chat(f);  return 0; }
    if (!strcmp(cmd, "bench")) { usage_bench(f); return 0; }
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
    int threads, ctx, n, batch, pp, tg, reps, topk, pin, think, fp16, has_temp;
    float temp, topp; uint64_t seed;
    const char *ids, *prompt, *system, *depth, *tools;
} opts;

static int parse_opts(int argc, char **argv, opts *o) {
    *o = (opts){ 0, 0, 32, 128, 128, 32, 3, 50, 0, 0, 0, 0, 0.0f, 0.95f, 1, NULL, NULL, NULL, "0", NULL };
    for (int i = 3; i < argc; i++) {
        const char *a = argv[i]; const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--pin")) { o->pin = 1; continue; }
        if (!strcmp(a, "--think")) { o->think = 1; continue; }
        if (!strcmp(a, "--fp16")) { o->fp16 = 1; continue; }
        if (!v) return -1;
        if (!strcmp(a, "--tools")) {
            if (strcmp(v, "read") != 0) {
                fprintf(stderr, "error: unsupported --tools mode '%s' (supported: read)\n", v);
                return -1;
            }
            o->tools = v;
        }
        else if (!strcmp(a, "--ids")) o->ids = v;
        else if (!strcmp(a, "-p") || !strcmp(a, "--prompt")) o->prompt = v;
        else if (!strcmp(a, "-s") || !strcmp(a, "--system")) o->system = v;
        else if (!strcmp(a, "-n")) o->n = atoi(v);
        else if (!strcmp(a, "--ctx")) o->ctx = atoi(v);
        else if (!strcmp(a, "-t")) o->threads = atoi(v);
        else if (!strcmp(a, "--batch")) o->batch = atoi(v);
        else if (!strcmp(a, "--pp")) o->pp = atoi(v);
        else if (!strcmp(a, "--tg")) o->tg = atoi(v);
        else if (!strcmp(a, "--reps")) o->reps = atoi(v);
        else if (!strcmp(a, "--depth")) o->depth = v;
        else if (!strcmp(a, "--temp")) { o->temp = (float)atof(v); o->has_temp = 1; }
        else if (!strcmp(a, "--topk")) o->topk = atoi(v);
        else if (!strcmp(a, "--topp")) o->topp = (float)atof(v);
        else if (!strcmp(a, "--seed")) o->seed = strtoull(v, NULL, 10);
        else return -1;
        i++;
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

static int cmd_chat(lfm_model *m, const opts *o) {
    lfm_tok *tk = lfm_tok_new(&m->gguf);
    if (!tk) { fprintf(stderr, "model has no BPE tokenizer in GGUF metadata\n"); return 1; }
    int ctx = o->ctx > 0 ? o->ctx : m->cfg.n_ctx;
    float temp = o->has_temp ? o->temp : 0.1f;
    int think = o->think;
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

    char *line = NULL; size_t lcap = 0;
    for (;;) {
        g_stop = 0;
        if (tty) { printf("\033[1;32m> \033[0m"); fflush(stdout); }
        ssize_t ll = getline(&line, &lcap, stdin);
        if (ll < 0) { if (tty) fputc('\n', stdout); break; }
        while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = 0;
        if (ll == 0) continue;

        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
        if (!strcmp(line, "/reset") || !strcmp(line, "/clear")) {
            while (n_hist > 0) lfm_ckpt_free(history[--n_hist]);
            lfm_ckpt_restore(s, base_ckpt);
            if (tty) fprintf(stderr, "[reset to pos %d]\n", lfm_session_pos(s));
            continue;
        }
        if (!strcmp(line, "/undo")) {
            if (n_hist > 0) {
                lfm_ckpt *ck = history[--n_hist];
                lfm_ckpt_restore(s, ck);
                lfm_ckpt_free(ck);
                if (tty) fprintf(stderr, "[rewound to pos %d]\n", lfm_session_pos(s));
            } else if (tty) fprintf(stderr, "[nothing to undo]\n");
            continue;
        }
        if (!strcmp(line, "/think")) {
            think = !think;
            if (tty) fprintf(stderr, "[thinking %s]\n", think ? "on" : "off");
            continue;
        }

        lfm_ckpt *turn_ck = lfm_ckpt_save(s);
        int pos0 = lfm_session_pos(s);
        double t0 = now();
        int rc = feed_text(s, tk, "<|im_start|>user\n", NULL);
        if (!rc) rc = feed_text(s, tk, line, NULL);
        if (!rc) rc = feed_text(s, tk, think ? "<|im_end|>\n<|im_start|>assistant\n<think>"
                                             : "<|im_end|>\n<|im_start|>assistant\n<think></think>", lg);
        double t1 = now();
        int pp_toks = lfm_session_pos(s) - pos0;
        if (rc) {
            fprintf(stderr, "[context overflow or error (%d); use /reset or /undo]\n", rc);
            lfm_ckpt_restore(s, turn_ck); lfm_ckpt_free(turn_ck);
            continue;
        }
        if (n_hist < 128) history[n_hist++] = turn_ck; else lfm_ckpt_free(turn_ck);

        struct winsize ws;
        int cols = (tty && ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 1) ? (int)ws.ws_col : 80;
        int col = 0;
        if (tty) {
            fputs("\n\033[A", stdout);
            if (think) { fputs("\033[2m<think>", stdout); col = 7; }
        }
        int gen = 0, in_think = think, hit_eos = 0;
        double t_last_stat = 0.0;
        int in_tool_call = 0;
        char tc_buf[4096];
        int tc_len = 0;
        tc_buf[0] = 0;
        int n_tool_calls = 0;
        for (; !g_stop; gen++) {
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
                }
            }

            if (in_tool_call) {
                if (tc_len + bl < (int)sizeof(tc_buf) - 1) {
                    memcpy(tc_buf + tc_len, buf, (size_t)bl);
                    tc_len += bl;
                    tc_buf[tc_len] = 0;
                }
                if (lfm_forward(s, &tok, 1, lg)) break;

                if (tok == tc_end_tok || strstr(tc_buf, "</tool_call>") != NULL) {
                    in_tool_call = 0;
                    tool_call tc;
                    if (tools_parse_call(tc_buf, &tc) && n_tool_calls < 16) {
                        n_tool_calls++;
                        if (tty) {
                            if (in_think) { fputs("\033[0m\n", stdout); in_think = 0; }
                            else if (col > 0) { fputc('\n', stdout); col = 0; }
                            fprintf(stderr, "\033[36m[tool: %s", tc.func_name);
                            for (int p = 0; p < tc.n_params; p++) {
                                fprintf(stderr, " %s=\"%s\"", tc.params[p].name, tc.params[p].value);
                            }
                            fprintf(stderr, "]\033[0m\n");
                            fflush(stderr);
                        } else {
                            fprintf(stderr, "[tool: %s", tc.func_name);
                            for (int p = 0; p < tc.n_params; p++) {
                                fprintf(stderr, " %s=\"%s\"", tc.params[p].name, tc.params[p].value);
                            }
                            fprintf(stderr, "]\n");
                            fflush(stderr);
                        }
                        char *res = malloc(65536);
                        if (res) {
                            tools_execute(&tc, res, 65536);
                            if (tty) {
                                size_t rlen = strlen(res);
                                int rlines = 0;
                                for (size_t k = 0; k < rlen; k++) if (res[k] == '\n') rlines++;
                                fprintf(stderr, "\033[2m[tool returned %d lines, %zu bytes]\033[0m\n", rlines, rlen);
                                fflush(stderr);
                            }
                            int trc = feed_text(s, tk, "<|im_end|>\n", NULL);
                            if (!trc) trc = feed_text(s, tk, "<|im_start|>tool\n<tool_response>\n", NULL);
                            if (!trc) trc = feed_text(s, tk, res, NULL);
                            if (!trc) trc = feed_text(s, tk, "\n</tool_response><|im_end|>\n", NULL);
                            if (!trc) trc = feed_text(s, tk, think ? "<|im_start|>assistant\n<think>"
                                                                   : "<|im_start|>assistant\n<think></think>", lg);
                            free(res);
                            if (trc) {
                                if (tty) fprintf(stderr, "[context overflow during tool response]\n");
                                break;
                            }
                            if (think) {
                                in_think = 1;
                                if (tty) { fputs("\033[2m<think>", stdout); col = 7; fflush(stdout); }
                            }
                            tc_len = 0;
                            tc_buf[0] = 0;
                            continue;
                        }
                    }
                }
                continue;
            }

            if (bl > 0) {
                if (!tty) {
                    fwrite(buf, 1, (size_t)bl, stdout);
                } else {
                    for (int i = 0; i < bl; i++) {
                        unsigned char c = (unsigned char)buf[i];
                        if (c == '\n') {
                            fputs("\033[0m\n\033[2K\n\033[A", stdout);
                            if (in_think) fputs("\033[2m", stdout);
                            col = 0;
                        } else {
                            fputc(c, stdout);
                            if (c >= 0x20 && (c & 0xc0) != 0x80 && ++col >= cols - 1) {
                                fputs("\033[0m\n\033[2K\n\033[A", stdout);
                                if (in_think) fputs("\033[2m", stdout);
                                col = 0;
                            }
                        }
                    }
                    if (in_think && strstr(buf, "</think>")) { fputs("\033[0m", stdout); in_think = 0; }
                }
                fflush(stdout);
            }
            if (lfm_forward(s, &tok, 1, lg)) break;
            if (tty) {
                double tn = now();
                if (gen == 0 || tn - t_last_stat >= 0.05) {
                    int ntg = gen + 1;
                    printf("\0337\033[0m\n\033[2K\033[2m[pp %d @ %.1f tok/s | tg %d @ %.1f tok/s | ctx %d/%d]\033[0m\0338%s",
                           pp_toks, pp_toks / (t1 - t0), ntg, tn > t1 ? ntg / (tn - t1) : 0.0,
                           lfm_session_pos(s), ctx, in_think ? "\033[2m" : "");
                    fflush(stdout);
                    t_last_stat = tn;
                }
            }
        }
        double t2 = now();
        if (tty) {
            fputs("\033[0m\n\033[2K", stdout);
            fflush(stdout);
        } else {
            fputc('\n', stdout);
        }
        if (g_stop && tty) fprintf(stderr, "[interrupted]\n");
        else if (!hit_eos && tty) fprintf(stderr, "[stopped: context full (%d)]\n", ctx);
        feed_text(s, tk, "<|im_end|>\n", NULL);
        if (tty) {
            fprintf(stderr, "\033[2m[pp %d @ %.1f tok/s | tg %d @ %.1f tok/s | ctx %d/%d]\033[0m\n",
                    pp_toks, pp_toks / (t1 - t0), gen, gen > 0 ? gen / (t2 - t1) : 0.0,
                    lfm_session_pos(s), ctx);
        }
    }

    free(line);
    while (n_hist > 0) lfm_ckpt_free(history[--n_hist]);
    lfm_ckpt_free(base_ckpt);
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

int main(int argc, char **argv) {
    if (argc < 2) { usage_main(stderr); return 2; }
    if (is_help(argv[1])) {
        if (argc >= 3) usage_cmd(argv[2], stdout);
        else usage_main(stdout);
        return 0;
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
    if (lfm_model_open(&m, argv[2], err, sizeof err)) { fprintf(stderr, "error: %s\n", err); return 1; }
    int rc;
    if (!strcmp(argv[1], "info")) { lfm_model_describe(&m, stdout); rc = 0; }
    else if (!strcmp(argv[1], "run")) rc = cmd_run(&m, &o);
    else if (!strcmp(argv[1], "chat")) rc = cmd_chat(&m, &o);
    else if (!strcmp(argv[1], "bench")) rc = cmd_bench(&m, &o);
    else { usage_main(stderr); rc = 2; }
    lfm_model_close(&m);
    return rc;
}
