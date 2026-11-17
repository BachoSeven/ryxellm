#define _GNU_SOURCE
#include "engine.h"
#include "tok.h"
#include "chat_fmt.h"
#include "streamer.h"
#include "sbuf.h"
#include "vendor/stb_ds.h"
#include "serve.h"
#include "vision.h"
#include <readline/readline.h>
#include <readline/history.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <locale.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static int g_sig_pipe[2] = { -1, -1 };

static void on_sigint(int sig) {
    (void)sig;
    g_stop = 1;
    if (g_sig_pipe[1] >= 0) {
        int saved = errno;
        ssize_t r = write(g_sig_pipe[1], "I", 1);
        (void)r;
        errno = saved;
    }
}

static int make_nonblock_pipe(int fds[2]) {
    if (pipe(fds) != 0) return -1;
    for (int i = 0; i < 2; i++) {
        int fl = fcntl(fds[i], F_GETFL, 0);
        if (fl >= 0) (void)fcntl(fds[i], F_SETFL, fl | O_NONBLOCK);
        int fdfl = fcntl(fds[i], F_GETFD, 0);
        if (fdfl >= 0) (void)fcntl(fds[i], F_SETFD, fdfl | FD_CLOEXEC);
    }
    return 0;
}

static void drain_pipe_fd(int fd) {
    if (fd < 0) return;
    char tmp[64];
    while (read(fd, tmp, sizeof tmp) > 0) {}
}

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
        "  serve   Start an OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models)\n"
        "  bench   Measure prompt processing (pp) and token generation (tg) speed\n"
        "  debug   Development/debug tools (e.g. debug markdown-renderer)\n\n"
        "Environment:\n"
        "  LFMX_KERNEL=ref|avx2|vnni   Override quantized CPU dot-product kernel\n"
        "  LFMX_GPU=auto|0|1|force     Control Intel Level Zero XMX GPU acceleration\n");
}

static void usage_info(FILE *f) {
    fprintf(f,
        "Usage: lfmolith info [options] MODEL.gguf\n\n"
        "Print model hyperparameters, hybrid conv/attention layer schedule, and tensor sizes.\n");
}

static void usage_run(FILE *f) {
    fprintf(f,
        "Usage: lfmolith run [options] MODEL.gguf [MMPROJ.gguf] (-p PROMPT | --ids ID,...)\n\n"
        "Run single-shot completion from a text prompt or raw comma-separated token IDs.\n\n"
        "Prompt Options:\n"
        "  -p, --prompt TEXT    Input prompt string (tokenized with GGUF BPE vocabulary)\n"
        "      --ids 1,2,3      Input raw token IDs (bypasses BPE tokenizer)\n"
        "      --mmproj FILE    Vision encoder GGUF (auto-detected next to MODEL if omitted)\n"
        "      --image FILE     Attach image file (repeatable; requires vision encoder)\n"
        "      --image-max-size N|none Resize images to fit NxN preserving ratio (default: 512)\n"
        "  -n TOKENS            Number of tokens to generate (default: 32)\n\n"
        "Sampling Options:\n"
        "      --temp FLOAT          Sampling temperature; 0 = greedy argmax (default: 0.0)\n"
        "      --top-k, --topk INT   Top-K sampling cutoff; 0 = disabled (default: 50)\n"
        "      --top-p, --topp FLOAT Top-P cumulative probability; 1.0 = disabled (default: 1.0)\n"
        "      --min-p, --minp FLOAT Min-P probability threshold; 0.0 = disabled (default: 0.0)\n"
        "      --repeat-penalty FLOAT Repetition penalty; 1.0 = disabled (default: 1.1)\n"
        "      --repeat-last-n INT   Window of recent tokens to penalize (default: 64)\n"
        "      --seed UINT64         RNG seed for stochastic sampling (default: 1)\n\n"
        "Engine Options:\n"
        "      --ctx TOKENS     Max context length; 0 = full model context (default: 0)\n"
        "  -t THREADS           Worker thread count; 0 = auto fast cores (default: 14)\n"
        "      --batch TOKENS   Prefill micro-batch chunk size; 0 = auto (default: 0)\n"
        "      --pin, --no-pin  Pin worker threads to logical CPUs (default: --pin)\n"
        "      --gpu, --no-gpu  Enable Intel Level Zero XMX GPU hybrid acceleration (default: --gpu)\n"
        "      --kv-f16, --no-kv-f16 Store attention KV cache in FP16 (default: --kv-f16)\n"
        "      --fp16, --no-fp16 Use unquantized float activations instead of Q8_0/Q8_K (default: --no-fp16)\n\n"
        "Speculative Decoding Options:\n"
        "      --spec, --no-spec     Enable all speculative decoding (--ngram and --mtp) (default: --no-spec)\n"
        "      --ngram, --no-ngram   Enable prompt-lookup n-gram speculative decoding (default: --no-ngram)\n"
        "      --ngram-n INT         N-gram length for prompt-lookup matching (default: 5)\n"
        "      --ngram-draft INT     Max prompt-lookup draft tokens per step (default: 6)\n"
        "      --mtp, --no-mtp       Enable Multi-Token Prediction speculative decoding (default: --no-mtp)\n"
        "      --mtp-file FILE       Companion MTP GGUF (e.g. mtp-*.gguf; auto-detected if omitted)\n"
        "      --mtp-draft INT       Max MTP draft tokens; 0 = model default (default: 0)\n"
        "      --mtp-p-min FLOAT     Min top-1 prob to continue MTP drafting; -1 = auto (default: -1)\n");
}

static void usage_chat(FILE *f) {
    fprintf(f,
        "Usage: lfmolith chat [options] MODEL.gguf [MMPROJ.gguf]\n\n"
        "Start an interactive multi-turn ChatML REPL session.\n\n"
        "Chat Options:\n"
        "  -s, --system TEXT    Optional system prompt prepended to conversation\n"
        "      --mmproj FILE    Vision encoder GGUF (auto-detected next to MODEL if omitted)\n"
        "      --image FILE     Pre-stage an image for the first message (repeatable)\n"
        "      --image-max-size N|none Resize images to fit NxN preserving ratio (default: 512)\n"
        "      --tools read     Enable read-only tool calling (read_file, glob_files, grep_files)\n"
        "      --display MODE   Tool call display mode: compact, standard, full (default: standard)\n"
        "      --think, --no-think Enable <think> reasoning traces by default (default: --think)\n"
        "      --raw, --no-raw  Output raw tool calls and responses without minimal UI (default: --no-raw)\n\n"
        "Sampling Options:\n"
        "      --temp FLOAT          Sampling temperature; 0 = greedy argmax (default: 0.1)\n"
        "      --top-k, --topk INT   Top-K sampling cutoff; 0 = disabled (default: 50)\n"
        "      --top-p, --topp FLOAT Top-P cumulative probability; 1.0 = disabled (default: 1.0)\n"
        "      --min-p, --minp FLOAT Min-P probability threshold; 0.0 = disabled (default: 0.0)\n"
        "      --repeat-penalty FLOAT Repetition penalty; 1.0 = disabled (default: 1.1)\n"
        "      --repeat-last-n INT   Window of recent tokens to penalize (default: 64)\n"
        "      --seed UINT64         RNG seed for stochastic sampling (default: 1)\n\n"
        "Engine Options:\n"
        "      --ctx TOKENS     Max context length; 0 = full model context (default: 0)\n"
        "  -t THREADS           Worker thread count; 0 = auto fast cores (default: 14)\n"
        "      --batch TOKENS   Prefill micro-batch chunk size; 0 = auto (default: 0)\n"
        "      --pin, --no-pin  Pin worker threads to logical CPUs (default: --pin)\n"
        "      --gpu, --no-gpu  Enable Intel Level Zero XMX GPU hybrid acceleration (default: --gpu)\n"
        "      --kv-f16, --no-kv-f16 Store attention KV cache in FP16 (default: --kv-f16)\n"
        "      --fp16, --no-fp16 Use unquantized float activations instead of Q8_0/Q8_K (default: --no-fp16)\n\n"
        "Speculative Decoding Options:\n"
        "      --spec, --no-spec     Enable all speculative decoding (--ngram and --mtp) (default: --no-spec)\n"
        "      --ngram, --no-ngram   Enable prompt-lookup n-gram speculative decoding (default: --no-ngram)\n"
        "      --ngram-n INT         N-gram length for prompt-lookup matching (default: 5)\n"
        "      --ngram-draft INT     Max prompt-lookup draft tokens per step (default: 6)\n"
        "      --mtp, --no-mtp       Enable Multi-Token Prediction speculative decoding (default: --no-mtp)\n"
        "      --mtp-file FILE       Companion MTP GGUF (e.g. mtp-*.gguf; auto-detected if omitted)\n"
        "      --mtp-draft INT       Max MTP draft tokens; 0 = model default (default: 0)\n"
        "      --mtp-p-min FLOAT     Min top-1 prob to continue MTP drafting; -1 = auto (default: -1)\n\n"
        "REPL Slash Commands:\n"
        "  /reset, /clear       Clear conversation history back to system prompt\n"
        "  /undo                Rewind last turn (exact conv + KV checkpoint restore)\n"
        "  /think [on|off]      Toggle or set <think> reasoning mode\n"
        "  /spec [on|off]       Toggle all speculative decoding (/ngram and /mtp)\n"
        "  /ngram [on|off]      Toggle prompt-lookup n-gram speculative decoding\n"
        "  /mtp [on|off]        Toggle Multi-Token Prediction speculative decoding\n"
        "  /raw [on|off]        Toggle raw tool calling / thinking output\n"
        "  /image <path|clipboard|list|clear> Stage image(s) for next message [Ctrl-V]\n"
        "  /help                Show REPL commands\n"
        "  /exit, /quit         Exit REPL (Ctrl+C interrupts current generation)\n");
}

static void usage_serve(FILE *f) {
    fprintf(f,
        "Usage: lfmolith serve [options] MODEL.gguf [MMPROJ.gguf]\n\n"
        "Start a minimal OpenAI-compatible HTTP server serving the given GGUF model.\n\n"
        "Endpoints:\n"
        "  GET  /v1/models             List the loaded model ID\n"
        "  POST /v1/chat/completions   Chat completions (JSON & SSE stream=true)\n"
        "  POST /v1/completions        Raw text completions (JSON & SSE stream=true)\n"
        "  POST /v1/responses/input_tokens Count input tokens (OpenAI standard)\n"
        "  POST /tokenize, /count_tokens Tokenize text or calculate token counts\n"
        "  GET  /health, /v1/health    Health check endpoint\n\n"
        "Server Options:\n"
        "      --host ADDR             Bind address (default: 127.0.0.1)\n"
        "  -P, --port PORT             Listen TCP port (default: 8080)\n"
        "      --model-name, --alias N Override served model ID (default: MODEL filename stem)\n"
        "  -s, --system TEXT           Default system prompt when none is in messages\n"
        "      --mmproj FILE           Vision encoder GGUF (auto-detected next to MODEL if omitted)\n"
    "      --image-max-size N|none Resize images to fit NxN preserving ratio (default: 512)\n"
        "      --think, --no-think     Enable <think> reasoning trace by default (default: --think)\n"
        "      --raw, --no-raw         Keep raw <think> tags inside content instead of reasoning_content (default: --no-raw)\n"
        "  -n, --max-tokens TOKENS     Default max completion tokens; 0 = up to context (default: 0)\n"
        "  -v, --verbose, --no-verbose Detailed conversation sizes, speeds, and live progress (default: --no-verbose)\n\n"
        "Default Sampling Options:\n"
        "      --temp FLOAT            Sampling temperature; 0 = greedy argmax (default: 0.1)\n"
        "      --top-k, --topk INT     Top-K sampling cutoff; 0 = disabled (default: 50)\n"
        "      --top-p, --topp FLOAT   Top-P cumulative probability; 1.0 = disabled (default: 1.0)\n"
        "      --min-p, --minp FLOAT   Min-P probability threshold; 0.0 = disabled (default: 0.0)\n"
        "      --repeat-penalty FLOAT  Repetition penalty; 1.0 = disabled (default: 1.1)\n"
        "      --repeat-last-n INT     Window of recent tokens to penalize (default: 64)\n"
        "      --seed UINT64           RNG seed for stochastic sampling (default: 1)\n\n"
        "Engine Options:\n"
        "      --ctx TOKENS            Max context length; 0 = full model context (default: 0)\n"
        "  -t THREADS                  Worker thread count; 0 = auto fast cores (default: 14)\n"
        "      --batch TOKENS          Prefill micro-batch chunk size; 0 = auto (default: 0)\n"
        "      --pin, --no-pin         Pin worker threads to logical CPUs (default: --pin)\n"
        "      --gpu, --no-gpu         Enable Intel Level Zero XMX GPU hybrid acceleration (default: --gpu)\n"
        "      --kv-f16, --no-kv-f16   Store attention KV cache in FP16 (default: --kv-f16)\n"
        "      --fp16, --no-fp16       Use unquantized float activations instead of Q8_0/Q8_K (default: --no-fp16)\n");
}

static void usage_bench(FILE *f) {
    fprintf(f,
        "Usage: lfmolith bench [options] MODEL.gguf\n\n"
        "Benchmark prompt processing (pp) and token generation (tg) throughput.\n\n"
        "Benchmark Options:\n"
        "      --pp TOKENS      Prompt tokens per prefill pass; 0 = skip (default: 128)\n"
        "      --tg TOKENS      Generated tokens per decode pass; 0 = skip (default: 32)\n"
        "      --depth D1,D2    Comma-separated prior KV cache depths (default: 0)\n"
        "      --reps N         Repetitions per depth; reports median (default: 3)\n"
        "      --profile, --no-profile Print per-operator timing breakdown (default: --no-profile)\n\n"
        "Engine Options:\n"
        "  -t THREADS           Worker thread count; 0 = auto fast cores (default: 14)\n"
        "      --batch TOKENS   Prefill micro-batch chunk size; 0 = auto (default: 0)\n"
        "      --pin, --no-pin  Pin worker threads to logical CPUs (default: --pin)\n"
        "      --gpu, --no-gpu  Enable Intel Level Zero XMX GPU hybrid acceleration (default: --gpu)\n"
        "      --kv-f16, --no-kv-f16 Store attention KV cache in FP16 (default: --kv-f16)\n"
        "      --fp16, --no-fp16 Use unquantized float activations instead of Q8_0/Q8_K (default: --no-fp16)\n");
}

static void usage_debug(FILE *f) {
    fprintf(f,
        "Usage:\n"
        "  lfmolith debug markdown-renderer [--tps N] [--theme THEME]\n"
        "  lfmolith debug tool-renderer [--display MODE] [--tps N] [--theme THEME]\n"
        "  lfmolith debug tps [options] MODEL.gguf (-p PROMPT | --ids ID,...)\n\n"
        "Subcommands:\n"
        "  markdown-renderer  Stream sample markdown through the terminal renderer\n"
        "  tool-renderer      Stream sample thinking + tool calls through the renderer\n"
        "  tps                Run inference/agentic loop printing only pp and tg CSV speed data\n\n"
        "Renderer Options:\n"
        "      --display MODE   Display mode: compact, standard, full (default: standard)\n"
        "      --tps, --tg-tps N Token generation speed in tokens/s (default: 25)\n"
        "      --theme THEME    Theme override: light, dark (default: auto-detected)\n"
        "      --light, --dark  Shorthand for --theme light / --theme dark\n"
        "      --no-light       Shorthand for --theme dark\n\n"
        "Run 'lfmolith debug tps --help' for tps telemetry options.\n");
}

static void usage_debug_tps(FILE *f) {
    fprintf(f,
        "Usage: lfmolith debug tps [options] MODEL.gguf (-p PROMPT | --ids ID,...)\n\n"
        "Run single-turn or agentic (--tools read) generation while printing ONLY CSV\n"
        "prompt-processing (pp) and token-generation (tg) throughput telemetry to stdout.\n\n"
        "Prompt & Task Options:\n"
        "  -p, --prompt TEXT        User prompt string (repeatable for multi-turn sessions)\n"
        "  -s, --system TEXT        Optional system prompt prepended to conversation\n"
        "      --ids 1,2,3          Raw comma-separated token IDs (bypasses ChatML/BPE)\n"
        "      --tools read         Enable read-only agentic tool loop (read_file, glob_files, grep_files)\n"
        "      --think, --no-think  Enable <think> reasoning trace (default: --think)\n"
        "  -n, --max-tokens TOKENS  Max generated tokens; 0 = until EOS/completion (default: 0)\n"
        "      --max-pos TOKENS     Stop once KV context position reaches TOKENS; 0 = disabled (default: 0)\n"
        "      --no-max-pos         Disable KV context position stop limit\n"
        "      --min-think TOKENS   Minimum <think> tokens before allowing </think> or EOS (default: 0)\n"
        "      --no-min-think       Disable minimum thinking token floor\n"
        "      --header, --no-header Print CSV header row on stdout (default: --header)\n\n"
        "Sampling Options:\n"
        "      --temp FLOAT          Sampling temperature; 0 = greedy argmax (default: 0.1)\n"
        "      --top-k, --topk INT   Top-K sampling cutoff; 0 = disabled (default: 50)\n"
        "      --top-p, --topp FLOAT Top-P cumulative probability; 1.0 = disabled (default: 1.0)\n"
        "      --min-p, --minp FLOAT Min-P probability threshold; 0.0 = disabled (default: 0.0)\n"
        "      --repeat-penalty FLOAT Repetition penalty; 1.0 = disabled (default: 1.1)\n"
        "      --repeat-last-n INT   Window of recent tokens to penalize (default: 64)\n"
        "      --seed UINT64         RNG seed for stochastic sampling (default: 1)\n\n"
        "Engine Options:\n"
        "      --ctx TOKENS         Max context length; 0 = full model context (default: 0)\n"
        "  -t THREADS               Worker thread count; 0 = auto fast cores (default: 14)\n"
        "      --batch TOKENS       Prefill micro-batch chunk size; 0 = auto (default: 0)\n"
        "      --pin, --no-pin      Pin worker threads to logical CPUs (default: --pin)\n"
        "      --gpu, --no-gpu      Enable Intel Level Zero XMX GPU hybrid acceleration (default: --gpu)\n"
        "      --kv-f16, --no-kv-f16 Store attention KV cache in FP16 (default: --kv-f16)\n"
        "      --fp16, --no-fp16    Use unquantized float activations instead of Q8_0/Q8_K (default: --no-fp16)\n");
}

static int usage_cmd(const char *cmd, FILE *f) {
    if (!cmd) { usage_main(f); return 0; }
    if (!strcmp(cmd, "info"))  { usage_info(f);  return 0; }
    if (!strcmp(cmd, "run"))   { usage_run(f);   return 0; }
    if (!strcmp(cmd, "chat"))  { usage_chat(f);  return 0; }
    if (!strcmp(cmd, "serve")) { usage_serve(f); return 0; }
    if (!strcmp(cmd, "bench")) { usage_bench(f); return 0; }
    if (!strcmp(cmd, "debug")) { usage_debug(f); return 0; }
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
    int threads, ctx, n, has_n, max_pos, min_think, header, batch, pp, tg, reps, topk, pin, gpu, think, raw, verbose, fp16, kv_f16, profile, has_temp, penalty_last_n, n_prompts, port;
    int ngram, ngram_n, ngram_draft, mtp, mtp_explicit, mtp_draft, n_images, image_max_size;
    float temp, topp, minp, repeat_penalty, mtp_p_min; uint64_t seed;
    const char *ids, *prompt, *prompts[64], *system, *depth, *tools, *model_path, *display, *host, *model_name, *mmproj, *mtp_file, *images[16];
} opts;

static int parse_bool(const char *v) {
    if (!v) return 1;
    if (!strcmp(v, "1") || !strcasecmp(v, "true") || !strcasecmp(v, "yes") || !strcasecmp(v, "on")) return 1;
    if (!strcmp(v, "0") || !strcasecmp(v, "false") || !strcasecmp(v, "no") || !strcasecmp(v, "off")) return 0;
    return atoi(v) != 0;
}

static int parse_gpu_mode(const char *v) {
    if (!v || !*v || !strcasecmp(v, "auto")) return 1;
    if (!strcasecmp(v, "pipeline") || !strcmp(v, "3")) return 3;
    if (!strcasecmp(v, "force") || !strcasecmp(v, "always") || !strcmp(v, "2")) return 2;
    return parse_bool(v);
}

static int parse_opts_from(int start_idx, int argc, char **argv, opts *o) {
    *o = (opts){
        .threads = 14,
        .ctx = 0,
        .n = 32,
        .has_n = 0,
        .min_think = 0,
        .header = 1,
        .batch = 0,
        .pp = 128,
        .tg = 32,
        .reps = 3,
        .topk = 50,
        .pin = 1,
        .gpu = -1,
        .think = 1,
        .raw = 0,
        .verbose = 0,
        .fp16 = 0,
        .kv_f16 = -1,
        .has_temp = 0,
        .temp = 0.1f,
        .topp = 1.0f,
        .minp = 0.0f,
        .repeat_penalty = 1.1f,
        .penalty_last_n = 64,
        .seed = 1,
        .image_max_size = 512,
        .ids = NULL,
        .prompt = NULL,
        .system = NULL,
        .depth = "0",
        .tools = NULL,
        .display = NULL,
        .model_path = NULL,
        .host = "127.0.0.1",
        .port = 8080,
        .model_name = NULL,
        .ngram = 0,
        .ngram_n = 5,
        .ngram_draft = 6,
        .mtp = 0,
        .mtp_explicit = 0,
        .mtp_draft = 0,
        .mtp_p_min = -1.0f,
        .mtp_file = NULL
    };
    for (int i = start_idx; i < argc; i++) {
        const char *a = argv[i];
        if (a[0] != '-') {
            if (!o->model_path) {
                o->model_path = a;
                continue;
            } else if (!o->mmproj) {
                o->mmproj = a;
                continue;
            } else {
                fprintf(stderr, "error: unexpected extra argument '%s'\n", a);
                return -1;
            }
        }
        if (!strcmp(a, "--pin")) { o->pin = 1; continue; }
        if (!strcmp(a, "--no-pin")) { o->pin = 0; continue; }
        if (!strcmp(a, "--gpu")) { o->gpu = 1; continue; }
        if (!strcmp(a, "--no-gpu")) { o->gpu = 0; continue; }
        if (!strcmp(a, "--think")) { o->think = 1; continue; }
        if (!strcmp(a, "--no-think")) { o->think = 0; continue; }
        if (!strcmp(a, "--raw")) { o->raw = 1; continue; }
        if (!strcmp(a, "--no-raw")) { o->raw = 0; continue; }
        if (!strcmp(a, "-v") || !strcmp(a, "--verbose")) { o->verbose = 1; continue; }
        if (!strcmp(a, "--no-verbose")) { o->verbose = 0; continue; }
        if (!strcmp(a, "--fp16")) { o->fp16 = 1; continue; }
        if (!strcmp(a, "--no-fp16")) { o->fp16 = 0; continue; }
        if (!strcmp(a, "--kv-f16")) { o->kv_f16 = 1; continue; }
        if (!strcmp(a, "--no-kv-f16")) { o->kv_f16 = 0; continue; }
        if (!strcmp(a, "--profile")) { o->profile = 1; continue; }
        if (!strcmp(a, "--no-profile")) { o->profile = 0; continue; }
        if (!strcmp(a, "--header")) { o->header = 1; continue; }
        if (!strcmp(a, "--no-header")) { o->header = 0; continue; }
        if (!strcmp(a, "--no-min-think")) { o->min_think = 0; continue; }
        if (!strcmp(a, "--no-max-pos")) { o->max_pos = 0; continue; }
        if (!strcmp(a, "--spec")) { o->ngram = 1; o->mtp = 1; continue; }
        if (!strcmp(a, "--no-spec")) { o->ngram = 0; o->mtp = 0; o->mtp_explicit = 0; continue; }
        if (!strcmp(a, "--ngram")) { o->ngram = 1; continue; }
        if (!strcmp(a, "--no-ngram")) { o->ngram = 0; continue; }
        if (!strcmp(a, "--mtp")) { o->mtp = 1; o->mtp_explicit = 1; continue; }
        if (!strcmp(a, "--no-mtp")) { o->mtp = 0; o->mtp_explicit = 0; continue; }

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
        else if (!strcmp(opt, "--gpu")) o->gpu = parse_gpu_mode(v);
        else if (!strcmp(opt, "--no-gpu")) o->gpu = !parse_bool(v);
        else if (!strcmp(opt, "--think")) o->think = parse_bool(v);
        else if (!strcmp(opt, "--no-think")) o->think = !parse_bool(v);
        else if (!strcmp(opt, "--raw")) o->raw = parse_bool(v);
        else if (!strcmp(opt, "--no-raw")) o->raw = !parse_bool(v);
        else if (!strcmp(opt, "-v") || !strcmp(opt, "--verbose")) o->verbose = parse_bool(v);
        else if (!strcmp(opt, "--no-verbose")) o->verbose = !parse_bool(v);
        else if (!strcmp(opt, "--fp16")) o->fp16 = parse_bool(v);
        else if (!strcmp(opt, "--no-fp16")) o->fp16 = !parse_bool(v);
        else if (!strcmp(opt, "--kv-f16")) o->kv_f16 = parse_bool(v);
        else if (!strcmp(opt, "--no-kv-f16")) o->kv_f16 = !parse_bool(v);
        else if (!strcmp(opt, "--profile")) o->profile = parse_bool(v);
        else if (!strcmp(opt, "--no-profile")) o->profile = !parse_bool(v);
        else if (!strcmp(opt, "--header")) o->header = parse_bool(v);
        else if (!strcmp(opt, "--no-header")) o->header = !parse_bool(v);
        else if (!strcmp(opt, "--min-think")) o->min_think = atoi(v);
        else if (!strcmp(opt, "--no-min-think")) { if (parse_bool(v)) o->min_think = 0; }
        else if (!strcmp(opt, "--max-pos")) o->max_pos = atoi(v);
        else if (!strcmp(opt, "--no-max-pos")) { if (parse_bool(v)) o->max_pos = 0; }
        else if (!strcmp(opt, "--spec")) { int b = parse_bool(v); o->ngram = b; o->mtp = b; if (!b) o->mtp_explicit = 0; }
        else if (!strcmp(opt, "--no-spec")) { int b = !parse_bool(v); o->ngram = b; o->mtp = b; if (!b) o->mtp_explicit = 0; }
        else if (!strcmp(opt, "--ngram")) o->ngram = parse_bool(v);
        else if (!strcmp(opt, "--no-ngram")) o->ngram = !parse_bool(v);
        else if (!strcmp(opt, "--ngram-n")) o->ngram_n = atoi(v);
        else if (!strcmp(opt, "--ngram-draft")) o->ngram_draft = atoi(v);
        else if (!strcmp(opt, "--mtp")) { int b = parse_bool(v); o->mtp = b; o->mtp_explicit = b; }
        else if (!strcmp(opt, "--no-mtp")) { int b = !parse_bool(v); o->mtp = b; o->mtp_explicit = b; }
        else if (!strcmp(opt, "--mtp-file")) { o->mtp_file = v; o->mtp = 1; o->mtp_explicit = 1; }
        else if (!strcmp(opt, "--mtp-draft")) o->mtp_draft = atoi(v);
        else if (!strcmp(opt, "--mtp-p-min")) o->mtp_p_min = (float)atof(v);
        else if (!strcmp(opt, "--tools")) {
            if (strcmp(v, "read") != 0) {
                fprintf(stderr, "error: unsupported --tools mode '%s' (supported: read)\n", v);
                return -1;
            }
            o->tools = v;
        }
        else if (!strcmp(opt, "--display")) {
            display_mode dm;
            if (display_mode_parse(v, &dm) != 0) {
                fprintf(stderr, "error: unsupported --display mode '%s' (supported: compact, standard, full)\n", v);
                return -1;
            }
            o->display = v;
        }
        else if (!strcmp(opt, "--ids")) o->ids = v;
        else if (!strcmp(opt, "-p") || !strcmp(opt, "--prompt")) {
            o->prompt = v;
            if (o->n_prompts < 64) o->prompts[o->n_prompts++] = v;
        }
        else if (!strcmp(opt, "-s") || !strcmp(opt, "--system")) o->system = v;
        else if (!strcmp(opt, "-n") || !strcmp(opt, "--max-tokens")) { o->n = atoi(v); o->has_n = 1; }
        else if (!strcmp(opt, "--ctx")) o->ctx = atoi(v);
        else if (!strcmp(opt, "-t")) o->threads = atoi(v);
        else if (!strcmp(opt, "--batch")) o->batch = !strcmp(v, "auto") ? 0 : atoi(v);
        else if (!strcmp(opt, "--pp")) o->pp = atoi(v);
        else if (!strcmp(opt, "--tg")) o->tg = atoi(v);
        else if (!strcmp(opt, "--reps")) o->reps = atoi(v);
        else if (!strcmp(opt, "--depth")) o->depth = v;
        else if (!strcmp(opt, "--temp")) { o->temp = (float)atof(v); o->has_temp = 1; }
        else if (!strcmp(opt, "--top-k") || !strcmp(opt, "--topk")) o->topk = atoi(v);
        else if (!strcmp(opt, "--top-p") || !strcmp(opt, "--topp")) o->topp = (float)atof(v);
        else if (!strcmp(opt, "--min-p") || !strcmp(opt, "--minp")) o->minp = (float)atof(v);
        else if (!strcmp(opt, "--repeat-penalty") || !strcmp(opt, "--repeat_penalty") || !strcmp(opt, "--repeat-pen")) o->repeat_penalty = (float)atof(v);
        else if (!strcmp(opt, "--repeat-last-n") || !strcmp(opt, "--repeat_last_n") || !strcmp(opt, "--penalty-last-n")) o->penalty_last_n = atoi(v);
        else if (!strcmp(opt, "--seed")) o->seed = strtoull(v, NULL, 10);
        else if (!strcmp(opt, "--host")) o->host = v;
        else if (!strcmp(opt, "-P") || !strcmp(opt, "--port")) o->port = atoi(v);
        else if (!strcmp(opt, "--model-name") || !strcmp(opt, "--alias")) o->model_name = v;
        else if (!strcmp(opt, "--mmproj")) o->mmproj = v;
        else if (!strcmp(opt, "--image")) {
            if (o->n_images < 16) o->images[o->n_images++] = v;
        }
        else if (!strcmp(opt, "--image-max-size")) {
            if (!strcasecmp(v, "none") || !strcmp(v, "0")) {
                o->image_max_size = -1;
            } else {
                char *end = NULL;
                long sz = strtol(v, &end, 10);
                if (!*v || (end && *end) || sz <= 0 || sz > 32768) {
                    fprintf(stderr, "error: invalid --image-max-size '%s' (expected N or 'none')\n", v);
                    return -1;
                }
                o->image_max_size = (int)sz;
            }
        }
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

static int parse_opts(int argc, char **argv, opts *o) {
    return parse_opts_from(2, argc, argv, o);
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double median(double *v, int n) { qsort(v, (size_t)n, sizeof *v, cmp_d); return v[n / 2]; }

static const char *resolve_mmproj(const opts *o, char *buf, size_t cap) {
    if (o->mmproj && *o->mmproj) return o->mmproj;
    if (o->model_path && lfm_vision_find_mmproj(o->model_path, buf, cap) == 0) return buf;
    return NULL;
}

static const char *resolve_mtp_file(const lfm_model *m, const opts *o, char *buf, size_t cap) {
    if (o->mtp_file && *o->mtp_file) return o->mtp_file;
    if (m->cfg.arch == ARCH_QWEN35 && m->cfg.nextn_layer >= 0) return NULL;
    if (!o->model_path || !*o->model_path || m->cfg.arch != ARCH_GEMMA4) return NULL;
    const char *slash = strrchr(o->model_path, '/');
    size_t dlen = slash ? (size_t)(slash - o->model_path) : 0;
    char dir[1024];
    if (dlen >= sizeof dir) return NULL;
    if (dlen > 0) { memcpy(dir, o->model_path, dlen); dir[dlen] = 0; }
    else strcpy(dir, ".");
    DIR *dp = opendir(dir);
    if (!dp) return NULL;
    struct dirent *de;
    const char *res = NULL;
    while ((de = readdir(dp)) != NULL) {
        size_t nlen = strlen(de->d_name);
        if (nlen > 9 && !strncmp(de->d_name, "mtp-", 4) && !strcasecmp(de->d_name + nlen - 5, ".gguf")) {
            snprintf(buf, cap, "%s/%s", dir, de->d_name);
            if (access(buf, R_OK) == 0) { res = buf; break; }
        }
    }
    closedir(dp);
    return res;
}

static int init_mtp_for_session(lfm_model *m, lfm_session *s, const opts *o, int *mtp_enabled, int warn_if_missing) {
    if (!*mtp_enabled) return 0;
    if (m->mtp.kind == LFM_MTP_NONE) {
        char mtp_buf[1024] = { 0 }, err[256] = { 0 };
        const char *mpath = resolve_mtp_file(m, o, mtp_buf, sizeof mtp_buf);
        if (!mpath && !(m->cfg.arch == ARCH_QWEN35 && m->cfg.nextn_layer >= 0)) {
            if (o->mtp_file && *o->mtp_file) {
                fprintf(stderr, "error: MTP file '%s' not found\n", o->mtp_file);
                return -1;
            }
            if (warn_if_missing)
                fprintf(stderr, "warning: --mtp requested but no embedded NextN or companion mtp-*.gguf found; disabling MTP\n");
            *mtp_enabled = 0;
            return 0;
        }
        if (lfm_model_load_mtp(m, mpath, err, sizeof err) != 0) {
            if (warn_if_missing)
                fprintf(stderr, "warning: MTP load failed (%s); disabling MTP\n", err);
            *mtp_enabled = 0;
            return 0;
        }
    }
    lfm_session_set_mtp(s, 1);
    if (!lfm_session_has_mtp(s)) { *mtp_enabled = 0; return 0; }
    return 1;
}

static int ensure_spec_bufs(const lfm_session *s, int V, int need_slots,
                            float **spec_lg, float **conv_snaps, size_t *conv_bytes, int *alloc_slots) {
    if (*spec_lg && *conv_snaps && *alloc_slots >= need_slots) return 0;
    size_t cb = lfm_session_conv_bytes(s);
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

static int cmd_serve(lfm_model *m, const opts *o) {
    lfm_tok *tk = lfm_tok_new(&m->gguf);
    if (!tk) {
        fprintf(stderr, "error: model has no BPE tokenizer in GGUF metadata\n");
        return 1;
    }
    int ctx = o->ctx > 0 ? o->ctx : m->cfg.n_ctx;
    float temp = o->has_temp ? o->temp : 0.1f;

    lfm_engine *e = lfm_engine_new(m, o->threads, o->batch, o->pin);
    if (!e) {
        lfm_tok_free(tk);
        fprintf(stderr, "error: engine init failed\n");
        return 1;
    }
    lfm_engine_set_fp16(e, o->fp16);
    lfm_engine_set_kv_f16(e, o->kv_f16);
    if (o->gpu >= 0) lfm_engine_set_gpu(e, o->gpu);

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

    char mm_buf[1024] = { 0 };
    lfm_serve_cfg cfg = {
        .host = o->host,
        .port = o->port,
        .model_name = mname,
        .mmproj_path = resolve_mmproj(o, mm_buf, sizeof mm_buf),
        .image_max_size = o->image_max_size,
        .system_prompt = o->system,
        .think = o->think,
        .raw = o->raw,
        .verbose = o->verbose,
        .max_tokens = o->has_n ? o->n : 0,
        .temp = temp,
        .top_k = o->topk,
        .top_p = o->topp,
        .min_p = o->minp,
        .repeat_penalty = o->repeat_penalty,
        .penalty_last_n = o->penalty_last_n,
        .seed = o->seed
    };

    int rc = lfm_serve_run(e, m, tk, ctx, &cfg);
    lfm_engine_free(e);
    lfm_tok_free(tk);
    return rc;
}

static int cmd_run(lfm_model *m, const opts *o) {
    lfm_tok *tk = o->prompt ? lfm_tok_new(&m->gguf) : NULL;
    int32_t *ids = NULL; int n = -1;
    if (o->ids) {
        n = parse_ids(o->ids, &ids);
    } else if (o->prompt && tk) {
        int cap = (int)strlen(o->prompt) + 16;
        ids = malloc(sizeof(int32_t) * (size_t)cap);
        int off = 0;
        int32_t bos = lfm_tok_add_bos(tk) ? lfm_tok_bos(tk) : -1;
        if (bos >= 0) ids[off++] = bos;
        int k = lfm_tok_encode(tk, o->prompt, -1, 1, ids + off, cap - off);
        if (bos >= 0 && k > 0 && ids[off] == bos) {
            memmove(ids, ids + 1, sizeof(int32_t) * (size_t)k);
            off = 0;
        }
        n = k >= 0 ? off + k : -1;
    }
    if (n < 1) { fprintf(stderr, "run needs -p PROMPT or --ids a,b,c\n"); free(ids); lfm_tok_free(tk); return 2; }
    const int V = m->cfg.n_vocab;
    int ctx = o->ctx > 0 ? o->ctx : m->cfg.n_ctx;
    if (ctx < n + o->n) { fprintf(stderr, "--ctx %d too small for %d prompt + %d new tokens\n", ctx, n, o->n); free(ids); lfm_tok_free(tk); return 2; }
    lfm_engine *e = lfm_engine_new(m, o->threads, o->batch, o->pin);
    lfm_engine_set_fp16(e, o->fp16);
    lfm_engine_set_kv_f16(e, o->kv_f16);
    if (o->gpu >= 0) lfm_engine_set_gpu(e, o->gpu);
    lfm_session *s = e ? lfm_session_new(e, ctx) : NULL;
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!s || !lg) { fprintf(stderr, "out of memory / unsupported model dimensions\n"); return 1; }
    lfm_session_set_abort(s, &g_stop);
    int mtp_on = o->mtp;
    if (init_mtp_for_session(m, s, o, &mtp_on, o->mtp_explicit) < 0) {
        free(ids); free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
        return 1;
    }
    float temp = o->has_temp ? o->temp : 0.0f;
    lfm_sampler sp; lfm_sampler_init(&sp, temp, o->topk, o->topp, o->minp, o->repeat_penalty, o->penalty_last_n, o->seed);
    if (n > 0) lfm_sampler_accept_many(&sp, ids, n);
    double t0 = now();
    int rc = 0;
    if (o->n_images > 0) {
        char mm_buf[1024] = { 0 };
        const char *mm = resolve_mmproj(o, mm_buf, sizeof mm_buf);
        lfm_vision *vis = mm ? lfm_vision_open(mm, o->threads) : NULL;
        if (!vis) {
            fprintf(stderr, "error: --image requires a valid --mmproj vision encoder\n");
            free(ids); free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
            return 1;
        }
        lfm_vision_set_max_size(vis, o->image_max_size);
        int pos = 0;
        if (tk && lfm_tok_bos(tk) >= 0 && ids[0] == lfm_tok_bos(tk)) {
            rc = lfm_forward(s, ids, 1, NULL);
            pos = 1;
        }
        int32_t vs_tok = -1, ve_tok = -1;
        if (tk) {
            lfm_tok_encode(tk, "<|vision_start|>", 16, 1, &vs_tok, 1);
            lfm_tok_encode(tk, "<|vision_end|>", 14, 1, &ve_tok, 1);
        }
        for (int ii = 0; ii < o->n_images && rc == 0; ii++) {
            lfm_image im;
            float *embd = NULL; int nv = 0;
            if (lfm_image_load_file(o->images[ii], &im) != 0 ||
                lfm_vision_encode(vis, &im, &embd, &nv, NULL, NULL) != 0) {
                fprintf(stderr, "error: failed to load/encode image '%s'\n", o->images[ii]);
                lfm_image_free(&im); free(embd); rc = 1; break;
            }
            lfm_image_free(&im);
            if (vs_tok >= 0) rc = lfm_forward(s, &vs_tok, 1, NULL);
            if (rc == 0) rc = lfm_forward_embd(s, embd, nv, NULL);
            if (rc == 0 && ve_tok >= 0) rc = lfm_forward(s, &ve_tok, 1, NULL);
            free(embd);
        }
        lfm_vision_close(vis);
        if (rc == 0 && n > pos) rc = lfm_forward(s, ids + pos, n - pos, lg);
        else if (rc == 0 && n == pos) { fprintf(stderr, "error: prompt cannot be empty after images\n"); rc = 1; }
    } else {
        rc = lfm_forward(s, ids, n, lg);
    }
    double t1 = now();
    if (rc) { fprintf(stderr, "forward failed (%d): token id out of range?\n", rc); return 1; }
    if (!tk) printf("generated:");
    int gen = 0;
    int spec_draft = 0, spec_accept = 0;
    int mtp_draft = 0, mtp_accept = 0;
    int32_t *hist = NULL;
    int hist_len = 0;
    float *spec_lg = NULL;
    float *conv_snaps = NULL;
    size_t conv_bytes = 0;
    int spec_alloc_slots = 0;
    int max_draft = o->ngram_draft > 0 ? o->ngram_draft : 6;
    if (max_draft > 15) max_draft = 15;
    int max_mtp = mtp_on ? (o->mtp_draft > 0 ? o->mtp_draft : lfm_mtp_default_draft(m)) : 0;
    if (max_mtp > 15) max_mtp = 15;
    int max_verify = max_draft > max_mtp ? max_draft : max_mtp;
    int ngram = o->ngram_n > 0 ? o->ngram_n : 5;

    if (o->ngram) {
        int cap_hist = n + o->n + 32;
        hist = malloc(sizeof(int32_t) * (size_t)cap_hist);
        if (hist && ids && n > 0) {
            memcpy(hist, ids, sizeof(int32_t) * (size_t)n);
            hist_len = n;
        }
    }
    if (o->ngram || mtp_on) {
        ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
    }

    while (gen < o->n) {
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
        gen++;
        if (gen >= o->n) break;

        if ((!o->ngram && !mtp_on) || !spec_lg || !conv_snaps) {
            if (lfm_forward(s, &tok, 1, lg)) break;
            continue;
        }

        if (hist) hist[hist_len++] = tok;
        int32_t drafts[16];
        int K = 0, used_mtp = 0;
        if (o->ngram && hist) {
            K = lfm_prompt_lookup_draft(hist, hist_len, ngram, max_draft, drafts);
        }
        if (K <= 0 && mtp_on) {
            int rem = o->n - gen;
            int lim = max_mtp < rem ? max_mtp : rem;
            float p_min = o->mtp_p_min >= 0.0f ? o->mtp_p_min : (max_mtp > 1 ? 0.5f : 0.0f);
            K = lfm_mtp_draft(s, tok, lim, p_min, drafts);
            used_mtp = 1;
        }
        if (K <= 0) {
            if (lfm_forward(s, &tok, 1, lg)) break;
            continue;
        }

        int rem = o->n - gen;
        if (K > rem) K = rem;

        int32_t batch[20];
        batch[0] = tok;
        for (int k = 0; k < K; k++) batch[k + 1] = drafts[k];
        int batch_n = K + 1;
        int pos_before = lfm_session_pos(s);

        if (lfm_forward_spec(s, batch, batch_n, spec_lg, conv_snaps)) break;
        if (used_mtp) mtp_draft += K;
        else spec_draft += K;

        int accepted = 0, hit_eos_spec = 0;
        for (int i = 0; i < K; i++) {
            float *cur_lg = spec_lg + (size_t)i * V;
            int32_t pred = lfm_sample(&sp, cur_lg, V);
            if (pred == drafts[i]) {
                if (tk && lfm_tok_is_eos(tk, pred)) {
                    accepted++;
                    if (used_mtp) mtp_accept++;
                    else spec_accept++;
                    gen++;
                    int last_idx = accepted;
                    lfm_session_rollback(s, pos_before + last_idx,
                                         conv_snaps + (size_t)(last_idx - 1) * (conv_bytes / sizeof(float)));
                    lfm_mtp_on_accept(s, batch, last_idx);
                    hit_eos_spec = 1;
                    break;
                }
                accepted++;
                if (used_mtp) mtp_accept++;
                else spec_accept++;
                if (hist) hist[hist_len++] = pred;
                if (tk) {
                    char buf[256];
                    int bl = lfm_tok_decode(tk, pred, 0, buf, sizeof buf);
                    if (bl > 0) fwrite(buf, 1, (size_t)bl, stdout);
                } else {
                    printf(" %d", pred);
                }
                fflush(stdout);
                gen++;
                if (gen >= o->n) {
                    lfm_session_rollback(s, pos_before + accepted + 1,
                                         conv_snaps + (size_t)accepted * (conv_bytes / sizeof(float)));
                    lfm_mtp_on_accept(s, batch, accepted + 1);
                    hit_eos_spec = 1;
                    break;
                }
            } else {
                int last_idx = accepted;
                lfm_session_rollback(s, pos_before + last_idx + 1,
                                     conv_snaps + (size_t)last_idx * (conv_bytes / sizeof(float)));
                lfm_mtp_on_accept(s, batch, last_idx + 1);
                memcpy(lg, cur_lg, sizeof(float) * (size_t)V);
                break;
            }
        }
        if (hit_eos_spec) {
            if (gen >= o->n || (tk && lfm_tok_is_eos(tk, drafts[accepted - 1]))) break;
        }
        if (accepted == K && !hit_eos_spec) {
            lfm_mtp_on_accept(s, batch, K + 1);
            memcpy(lg, spec_lg + (size_t)K * V, sizeof(float) * (size_t)V);
        }
    }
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
    if (mtp_on) {
        if (mtp_draft > 0)
            snprintf(spec_str + slen, sizeof spec_str - (size_t)slen, ", mtp %d/%d (%.1f%%)",
                     mtp_accept, mtp_draft, (100.0 * mtp_accept) / mtp_draft);
        else
            snprintf(spec_str + slen, sizeof spec_str - (size_t)slen, ", mtp");
    }
    fprintf(tk ? stderr : stdout, "\nprefill %d tok in %.3fs (%.1f tok/s)  decode %d tok in %.3fs (%.2f tok/s)  [%s, %d threads%s]\n",
            n, t1 - t0, n / (t1 - t0), gen, t2 - t1, gen > 1 ? (gen - 1) / (t2 - t1) : 0.0,
            lfm_engine_kernel(e), lfm_engine_threads(e), spec_str);
    free(hist); free(spec_lg); free(conv_snaps);
    free(lg); free(ids); lfm_tok_free(tk); lfm_session_free(s); lfm_engine_free(e);
    return 0;
}

static int g_chat_has_vision = 0;

static char *chat_cmd_generator(const char *text, int state) {
    static const char *cmds[] = {
        "/reset", "/undo", "/think", "/raw", "/display", "/lines", "/spec", "/ngram", "/mtp", "/image", "/quit", "/exit", "/help", "/clear", NULL
    };
    static int idx, len;
    if (!state) {
        idx = 0;
        len = (int)strlen(text);
    }
    while (cmds[idx]) {
        const char *name = cmds[idx++];
        if (!g_chat_has_vision && !strcmp(name, "/image")) continue;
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

static char **chat_completion(const char *text, int start, int end) {
    (void)end;
    if (start == 0 && text[0] == '/') {
        return rl_completion_matches(text, chat_cmd_generator);
    }
    if (start > 0 && rl_line_buffer && !strncmp(rl_line_buffer, "/display ", 9)) {
        return rl_completion_matches(text, display_mode_generator);
    }
    return NULL;
}

#define LFM_DA_RESERVE(arr, cap, need) do { \
    int _need = (need); \
    if (_need > (cap)) { \
        int _ncap = (cap) ? (cap) * 2 : 8; \
        while (_ncap < _need) _ncap *= 2; \
        void *_np = realloc((arr), sizeof(*(arr)) * (size_t)_ncap); \
        if (_np) { (arr) = _np; (cap) = _ncap; } \
    } \
} while (0)

typedef enum {
    BLK_USER,
    BLK_THINK,
    BLK_TOOL,
    BLK_TEXT,
    BLK_NOTICE,
    BLK_STATS
} chat_block_type;

typedef struct {
    chat_block_type type;
    union {
        struct {
            char *text;
        } user;
        struct {
            char *text;
            int len;
            int cap;
            double duration;
        } think;
        struct {
            tool_call tc;
            char *resp;
            int in_flight;
            tool_renderer tr;
        } tool;
        struct {
            char *text;
            int len;
            int cap;
        } text;
        struct {
            char *text;
            int dim;
        } notice;
        struct {
            int pp_toks;
            double pp_speed;
            int gen_toks;
            double tg_speed;
            int spec_draft;
            int spec_accept;
            int mtp_draft;
            int mtp_accept;
            int ctx_pos;
            int max_ctx;
        } stats;
    } u;
} chat_block;

typedef struct {
    chat_block *blocks;
    int n_blocks;
    int cap_blocks;
    int *turn_starts;
    int n_turns;
    int cap_turns;
} chat_log;

static void chat_block_free(chat_block *b) {
    if (!b) return;
    switch (b->type) {
    case BLK_USER:   free(b->u.user.text); break;
    case BLK_THINK:  free(b->u.think.text); break;
    case BLK_TOOL:
        tool_call_free(&b->u.tool.tc);
        tool_call_free(&b->u.tool.tr.tc);
        free(b->u.tool.resp);
        break;
    case BLK_TEXT:   free(b->u.text.text); break;
    case BLK_NOTICE: free(b->u.notice.text); break;
    case BLK_STATS:  break;
    }
    memset(b, 0, sizeof *b);
}

static void chat_log_clear(chat_log *log) {
    if (!log) return;
    for (int i = 0; i < log->n_blocks; i++) chat_block_free(&log->blocks[i]);
    log->n_blocks = 0;
    log->n_turns = 0;
}

static void chat_log_free(chat_log *log) {
    if (!log) return;
    chat_log_clear(log);
    free(log->blocks);
    free(log->turn_starts);
    memset(log, 0, sizeof *log);
}

static void chat_log_truncate(chat_log *log, int n_blocks) {
    if (!log || n_blocks < 0 || n_blocks >= log->n_blocks) return;
    for (int i = n_blocks; i < log->n_blocks; i++) chat_block_free(&log->blocks[i]);
    log->n_blocks = n_blocks;
}

static void chat_log_push_turn(chat_log *log, int start_idx) {
    if (!log) return;
    LFM_DA_RESERVE(log->turn_starts, log->cap_turns, log->n_turns + 1);
    if (log->n_turns < log->cap_turns) {
        log->turn_starts[log->n_turns++] = start_idx;
    }
}

static chat_block *chat_log_alloc_block(chat_log *log, chat_block_type type) {
    if (!log) return NULL;
    LFM_DA_RESERVE(log->blocks, log->cap_blocks, log->n_blocks + 1);
    if (log->n_blocks >= log->cap_blocks) return NULL;
    chat_block *b = &log->blocks[log->n_blocks++];
    memset(b, 0, sizeof *b);
    b->type = type;
    return b;
}

static void log_add_user(chat_log *log, const char *text) {
    chat_block *b = chat_log_alloc_block(log, BLK_USER);
    if (b) b->u.user.text = text ? strdup(text) : strdup("");
}

static void log_add_think(chat_log *log, const char *text, int len, double duration) {
    chat_block *b = chat_log_alloc_block(log, BLK_THINK);
    if (!b) return;
    b->u.think.text = malloc((size_t)len + 1);
    if (b->u.think.text) {
        if (len > 0 && text) memcpy(b->u.think.text, text, (size_t)len);
        b->u.think.text[len] = 0;
        b->u.think.len = len;
        b->u.think.cap = len + 1;
    }
    b->u.think.duration = duration;
}

static chat_block *log_add_tool(chat_log *log, int in_flight) {
    chat_block *b = chat_log_alloc_block(log, BLK_TOOL);
    if (b) b->u.tool.in_flight = in_flight;
    return b;
}

static int is_all_whitespace(const char *s, int len) {
    for (int i = 0; i < len; i++) {
        if (!isspace((unsigned char)s[i])) return 0;
    }
    return 1;
}

static void log_add_text(chat_log *log, const char *text, int len) {
    if (!log || len <= 0) return;
    if (log->n_blocks > 0 && log->blocks[log->n_blocks - 1].type == BLK_TEXT) {
        chat_block *prev = &log->blocks[log->n_blocks - 1];
        if (prev->u.text.len + len + 1 > prev->u.text.cap) {
            int ncap = prev->u.text.cap ? prev->u.text.cap * 2 : 256;
            while (ncap < prev->u.text.len + len + 1) ncap *= 2;
            char *nb = realloc(prev->u.text.text, (size_t)ncap);
            if (!nb) return;
            prev->u.text.text = nb;
            prev->u.text.cap = ncap;
        }
        memcpy(prev->u.text.text + prev->u.text.len, text, (size_t)len);
        prev->u.text.len += len;
        prev->u.text.text[prev->u.text.len] = 0;
        return;
    }
    chat_block *b = chat_log_alloc_block(log, BLK_TEXT);
    if (!b) return;
    int cap = len + 64;
    b->u.text.text = malloc((size_t)cap);
    if (b->u.text.text) {
        memcpy(b->u.text.text, text, (size_t)len);
        b->u.text.text[len] = 0;
        b->u.text.len = len;
        b->u.text.cap = cap;
    }
}

static void log_add_notice(chat_log *log, const char *text, int dim) {
    if (!log || !text) return;
    chat_block *b = chat_log_alloc_block(log, BLK_NOTICE);
    if (b) {
        b->u.notice.text = strdup(text);
        b->u.notice.dim = dim;
    }
}

static void log_add_stats(chat_log *log, int pp_toks, double pp_speed, int gen_toks, double tg_speed,
                          int spec_draft, int spec_accept, int mtp_draft, int mtp_accept,
                          int ctx_pos, int max_ctx) {
    chat_block *b = chat_log_alloc_block(log, BLK_STATS);
    if (!b) return;
    b->u.stats.pp_toks = pp_toks;
    b->u.stats.pp_speed = pp_speed;
    b->u.stats.gen_toks = gen_toks;
    b->u.stats.tg_speed = tg_speed;
    b->u.stats.spec_draft = spec_draft;
    b->u.stats.spec_accept = spec_accept;
    b->u.stats.mtp_draft = mtp_draft;
    b->u.stats.mtp_accept = mtp_accept;
    b->u.stats.ctx_pos = ctx_pos;
    b->u.stats.max_ctx = max_ctx;
}

typedef enum {
    FOOTER_NONE = 0,
    FOOTER_PP,
    FOOTER_GEN
} live_footer_type;

typedef struct {
    live_footer_type type;
    union {
        struct {
            int cur;
            int total;
            double t0;
            int ctx_pos;
            int max_ctx;
            int drawn;
        } pp;
        struct {
            int pp_toks;
            double pp_speed;
            int gen;
            double t_start;
            int spec_draft;
            int spec_accept;
            int mtp_draft;
            int mtp_accept;
            int ctx_pos;
            int max_ctx;
            int on_cur_line;
        } gen;
    } u;
} live_footer;

static void live_footer_render(const live_footer *lf, chat_streamer *st) {
    if (!lf || !st || !st->tty || lf->type == FOOTER_NONE) return;
    if (lf->type == FOOTER_PP) {
        streamer_draw_pp_progress(st, lf->u.pp.cur, lf->u.pp.total, lf->u.pp.t0,
                                  lf->u.pp.ctx_pos, lf->u.pp.max_ctx);
        return;
    }
    st->pp_toks = lf->u.gen.pp_toks;
    st->pp_speed = lf->u.gen.pp_speed;
    st->t_start = lf->u.gen.t_start;
    st->spec_draft = lf->u.gen.spec_draft;
    st->spec_accept = lf->u.gen.spec_accept;
    st->mtp_draft = lf->u.gen.mtp_draft;
    st->mtp_accept = lf->u.gen.mtp_accept;
    st->ctx = lf->u.gen.max_ctx;
    streamer_draw_footer_ex(st, lf->u.gen.gen, lf->u.gen.on_cur_line);
}

static void chat_emit_token_text(chat_streamer *st, chat_log *log, const char *buf, int bl,
                                 int in_tool_call, int n_pending_tools) {
    if (bl <= 0) return;
    int was_in_think = st->in_think;
    int skip_ws = (!st->in_think && !in_tool_call && n_pending_tools > 0 && is_all_whitespace(buf, bl));
    if (!skip_ws) {
        if (!st->on_text_cb && !was_in_think && !in_tool_call) {
            log_add_text(log, buf, bl);
        }
        streamer_write(st, buf, bl);
        if (!st->on_text_cb && was_in_think && !st->in_think && !in_tool_call) {
            const char *tclose = streamer_think_close(st);
            size_t tclose_len = strlen(tclose);
            const char *ct = strstr(buf, tclose);
            const char *after = ct ? (ct + tclose_len) : NULL;
            if (!after) {
                const char *gt = memchr(buf, '>', (size_t)bl);
                if (gt) after = gt + 1;
            }
            if (after && after < buf + bl) {
                log_add_text(log, after, (int)(buf + bl - after));
            }
        }
        fflush(stdout);
    }
}

typedef struct {
    display_mode mode;
    int is_light;
    int sync_output;
    int cols;
    int tty;
    int raw;
    int think;
    int has_tools;
    int conv_lines;
    int scrolled_viewport;
    int extra_up;
    int show_mode_msg;
    term_line_tracker lines;
    char banner_prefix[512];
    int ngram, mtp;
    const lfm_chat_fmt *fmt;
    chat_streamer st;
} chat_renderer;

typedef struct {
    chat_log log;
    chat_renderer r;
    int ngram, mtp;
    int32_t *tok_hist;
    int tok_hist_len;
    int tok_hist_cap;
} chat_state;

typedef struct {
    chat_state *cs;
    const lfm_chat_fmt *fmt;
    int tty, raw, think, ctx;
    live_footer lf;
    int in_gen_phase;
    int in_tool_call;
    int turn_block0;
    int n_pending_tools;
    int pp_toks;
    double t0, t1;
    int ui_ctx_pos;
    int worker_done;
} chat_ui_turn_state;

static int ui_get_pos(const void *p) { return p ? *(const int *)p : 0; }

static void chat_push_tokens(chat_state *cs, const int32_t *toks, int n) {
    if (!cs || !toks || n <= 0) return;
    LFM_DA_RESERVE(cs->tok_hist, cs->tok_hist_cap, cs->tok_hist_len + n);
    if (cs->tok_hist && cs->tok_hist_len + n <= cs->tok_hist_cap) {
        memcpy(cs->tok_hist + cs->tok_hist_len, toks, sizeof(int32_t) * (size_t)n);
        cs->tok_hist_len += n;
    }
}

static void chat_push_token(chat_state *cs, int32_t tok) {
    chat_push_tokens(cs, &tok, 1);
}

static chat_state *g_chat_ctx = NULL;

static void chat_print_banner(chat_renderer *r, int cols) {
    if (!r || !r->tty || !r->banner_prefix[0]) return;
    (void)cols;
    char buf[640];
    snprintf(buf, sizeof buf, "%s, think %s%s%s%s, display %s] — /undo /reset /display /think /spec /ngram /mtp /quit",
             r->banner_prefix, r->think ? "on" : "off",
             r->ngram ? ", ngram on" : "",
             r->mtp ? ", mtp on" : "",
             r->has_tools ? ", tools: read" : "", display_mode_name(r->mode));
    fprintf(stdout, "%s\n", buf);
    line_tracker_push(&r->lines, utf8_visible_cols(buf, (int)strlen(buf)));
}

static void chat_replay_text_block(chat_renderer *r, int cols, const char *text) {
    chat_streamer st_r;
    streamer_init(&st_r, stdout, 1, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
    if (r && r->fmt) streamer_set_think_tags(&st_r, r->fmt->think_open, r->fmt->think_close);
    st_r.disp_mode = r->mode;
    st_r.cols = cols;
    st_r.is_light = r->is_light;
    st_r.lt = &r->lines;
    if (text) {
        streamer_write(&st_r, text, (int)strlen(text));
    }
    streamer_finish(&st_r);
}

static void chat_emit_notice(chat_state *cs, const char *msg, int dim, int record_in_log) {
    if (!cs || !msg) return;
    if (record_in_log) log_add_notice(&cs->log, msg, dim);
    if (cs->r.tty) {
        if (dim) fprintf(stderr, "\033[2m%s\033[0m\n", msg);
        else fprintf(stderr, "%s\n", msg);
        line_tracker_add_text(&cs->r.lines, msg, 0, cs->r.cols);
        cs->r.conv_lines = line_tracker_phys_rows(&cs->r.lines, cs->r.cols);
    }
}

static chat_block *chat_log_active_tool(chat_log *log) {
    if (!log || log->n_blocks <= 0) return NULL;
    chat_block *tail = &log->blocks[log->n_blocks - 1];
    return (tail->type == BLK_TOOL && tail->u.tool.in_flight) ? tail : NULL;
}

static void chat_renderer_redraw(chat_state *cs, chat_ui_turn_state *ui) {
    if (!cs || !cs->r.tty) return;
    chat_renderer *r = &cs->r;
    if (ui && r->raw) return;

    int prev_cols = r->cols > 0 ? r->cols : 80;
    int cols = streamer_get_terminal_cols();
    if (cols < 10) cols = 80;
    r->cols = cols;
    int term_rows = streamer_get_terminal_rows();

    int active_rows = 0;
    int cur_line_extra = 0;
    if (ui && ui->in_gen_phase) {
        if (r->st.in_think && !r->st.raw) {
            active_rows = r->st.think_rendered_lines;
        } else if (ui->in_tool_call && !r->st.raw) {
            chat_block *ab = chat_log_active_tool(&cs->log);
            if (ab) active_rows = ab->u.tool.tr.rendered_lines;
        } else if (r->st.col > 0 && cols > 0) {
            cur_line_extra = (r->st.col - 1) / cols;
        }
    }
    int active_prev_rows = active_rows;
    if (cols != prev_cols && active_rows > 0 && cols < prev_cols) {
        active_rows = (active_rows * prev_cols + cols - 1) / cols;
    }

    int phys_lines = line_tracker_phys_rows(&r->lines, cols) + r->extra_up + active_rows + cur_line_extra;
    int prev_phys_lines = line_tracker_phys_rows(&r->lines, prev_cols) + r->extra_up + active_prev_rows;
    r->extra_up = 0;
    if (term_rows > 1 && (phys_lines >= term_rows - 1 || prev_phys_lines >= term_rows - 1)) {
        r->scrolled_viewport = 1;
    }

    int tail_text_idx = -1;
    if (ui && ui->in_gen_phase && !r->st.in_think && !ui->in_tool_call &&
        cs->log.n_blocks > ui->turn_block0 &&
        cs->log.blocks[cs->log.n_blocks - 1].type == BLK_TEXT) {
        tail_text_idx = cs->log.n_blocks - 1;
    }

    term_sync_begin(stdout, r->sync_output);
    streamer_clear_for_redraw(stdout, phys_lines, r->scrolled_viewport);
    line_tracker_reset(&r->lines);

    /* 0. Startup banner */
    chat_print_banner(r, cols);

    /* 1. Render all blocks in the flat conversation log */
    chat_block *active_tool = (ui && ui->in_gen_phase && ui->in_tool_call && !r->st.raw)
                              ? chat_log_active_tool(&cs->log) : NULL;
    for (int i = 0; i < cs->log.n_blocks; i++) {
        if (i == tail_text_idx) continue;
        chat_block *b = &cs->log.blocks[i];
        switch (b->type) {
        case BLK_USER:
            fputs("\033[1;32m▶ \033[0m", stdout);
            if (b->u.user.text) fputs(b->u.user.text, stdout);
            fputc('\n', stdout);
            line_tracker_add_text(&r->lines, b->u.user.text, 2, cols);
            break;
        case BLK_THINK: {
            int tlen = b->u.think.text ? b->u.think.len : 0;
            streamer_render_think_block_ex(stdout, cols, r->is_light, r->mode,
                                           b->u.think.text, tlen, b->u.think.duration, &r->lines);
            break;
        }
        case BLK_TOOL:
            if (!b->u.tool.in_flight) {
                streamer_render_tool_call_ex(stdout, cols, r->mode, &b->u.tool.tc, b->u.tool.resp, &r->lines);
            } else {
                r->st.disp_mode = r->mode;
                r->st.cols = cols;
                b->u.tool.tr.st = &r->st;
                b->u.tool.tr.rendered_lines = 0;
                int tlines = tool_renderer_render(&b->u.tool.tr);
                if (b != active_tool) {
                    b->u.tool.tr.rendered_lines = 0;
                    for (int k = 0; k < tlines; k++) {
                        line_tracker_push(&r->lines, cols > 4 ? cols / 2 : 40);
                    }
                }
            }
            break;
        case BLK_TEXT:
            if (i > 0 && i + 1 < cs->log.n_blocks &&
                cs->log.blocks[i - 1].type == BLK_THINK &&
                cs->log.blocks[i + 1].type == BLK_TOOL &&
                b->u.text.text && is_all_whitespace(b->u.text.text, b->u.text.len)) {
                break;
            }
            chat_replay_text_block(r, cols, b->u.text.text);
            break;
        case BLK_NOTICE:
            if (b->u.notice.text) {
                if (b->u.notice.dim) fprintf(stdout, "\033[2m%s\033[0m\n", b->u.notice.text);
                else fprintf(stdout, "%s\n", b->u.notice.text);
                line_tracker_add_text(&r->lines, b->u.notice.text, 0, cols);
            }
            break;
        case BLK_STATS: {
            char sbuf[256];
            streamer_format_footer(sbuf, sizeof sbuf, b->u.stats.pp_toks, b->u.stats.pp_speed,
                                   b->u.stats.gen_toks, b->u.stats.tg_speed,
                                   b->u.stats.spec_accept, b->u.stats.spec_draft,
                                   b->u.stats.mtp_accept, b->u.stats.mtp_draft,
                                   b->u.stats.ctx_pos, b->u.stats.max_ctx);
            fprintf(stdout, "\033[2m%s\033[0m\n", sbuf);
            line_tracker_push(&r->lines, utf8_visible_cols(sbuf, (int)strlen(sbuf)));
            break;
        }
        }
    }

    /* 2. Transient Ctrl-O / /display banner when idle */
    if (!ui && r->show_mode_msg) {
        char mbuf[96];
        snprintf(mbuf, sizeof mbuf, "⚙ display mode changed to %s", display_mode_name(r->mode));
        fprintf(stdout, "\033[2m%s\033[0m\n", mbuf);
        line_tracker_push(&r->lines, utf8_visible_cols(mbuf, (int)strlen(mbuf)));
        r->show_mode_msg = 0;
    }

    /* 3. Active live tail + live footer during a turn */
    if (ui && ui->in_gen_phase) {
        if (r->st.in_think && !r->st.raw) {
            r->st.disp_mode = r->mode;
            r->st.cols = cols;
            r->st.is_light = r->is_light;
            r->st.lt = &r->lines;
            r->st.conv_lines = line_tracker_phys_rows(&r->lines, cols);
            r->st.think_rendered_lines = 0;
            if (ui->lf.type == FOOTER_GEN) {
                r->st.pp_toks = ui->lf.u.gen.pp_toks;
                r->st.pp_speed = ui->lf.u.gen.pp_speed;
                r->st.gen = ui->lf.u.gen.gen;
                r->st.spec_draft = ui->lf.u.gen.spec_draft;
                r->st.spec_accept = ui->lf.u.gen.spec_accept;
                r->st.mtp_draft = ui->lf.u.gen.mtp_draft;
                r->st.mtp_accept = ui->lf.u.gen.mtp_accept;
            }
            streamer_render_think(&r->st);
        } else if (active_tool) {
            r->st.disp_mode = r->mode;
            r->st.cols = cols;
            r->st.is_light = r->is_light;
            r->st.lt = &r->lines;
            r->st.conv_lines = line_tracker_phys_rows(&r->lines, cols);
            live_footer_render(&ui->lf, &r->st);
        } else {
            if (r->st.think_buf) {
                free(r->st.think_buf);
                r->st.think_buf = NULL;
            }
            double pp_speed = (ui->t1 > ui->t0) ? (ui->pp_toks / (ui->t1 - ui->t0)) : 0.0;
            chat_streamer new_st;
            streamer_init(&new_st, stdout, 1, 0, r->raw, ui->pp_toks, pp_speed, ui->ctx,
                          ui_get_pos, &ui->ui_ctx_pos, ui->t1);
            streamer_set_think_tags(&new_st,
                                    r->st.think_open ? r->st.think_open : (r->fmt ? r->fmt->think_open : NULL),
                                    r->st.think_close ? r->st.think_close : (r->fmt ? r->fmt->think_close : NULL));
            new_st.disp_mode = r->mode;
            new_st.cols = cols;
            new_st.is_light = r->is_light;
            new_st.lt = &r->lines;
            new_st.conv_lines = line_tracker_phys_rows(&r->lines, cols);
            new_st.total_lines = 0;
            new_st.gen = (ui->lf.type == FOOTER_GEN) ? ui->lf.u.gen.gen : 0;
            new_st.spec_draft = r->st.spec_draft;
            new_st.spec_accept = r->st.spec_accept;
            new_st.mtp_draft = r->st.mtp_draft;
            new_st.mtp_accept = r->st.mtp_accept;
            new_st.on_think_finish_cb = r->st.on_think_finish_cb;
            new_st.think_finish_user = r->st.think_finish_user;
            fputs("\r\n\033[A\r", stdout);
            if (tail_text_idx >= 0 && cs->log.blocks[tail_text_idx].u.text.text) {
                streamer_write(&new_st, cs->log.blocks[tail_text_idx].u.text.text,
                               cs->log.blocks[tail_text_idx].u.text.len);
            }
            new_st.on_text_cb = r->st.on_text_cb;
            new_st.text_user = r->st.text_user;
            r->st = new_st;
            live_footer_render(&ui->lf, &r->st);
        }
    } else if (ui && ui->lf.type == FOOTER_PP && ui->lf.u.pp.drawn) {
        live_footer_render(&ui->lf, &r->st);
    }

    term_sync_end(stdout, r->sync_output);

    r->conv_lines = line_tracker_phys_rows(&r->lines, cols);
    int new_active = 0;
    if (ui && ui->in_gen_phase) {
        if (r->st.in_think && !r->st.raw) new_active = r->st.think_rendered_lines;
        else if (active_tool) new_active = active_tool->u.tool.tr.rendered_lines;
    }
    r->scrolled_viewport = (term_rows > 1 && (r->conv_lines + new_active) >= term_rows - 1) ? 1 : 0;
}

static int on_ctrl_o(int count, int key) {
    (void)count; (void)key;
    if (g_chat_ctx) {
        int cols = streamer_get_terminal_cols();
        if (cols < 10) cols = 80;
        g_chat_ctx->r.mode = (g_chat_ctx->r.mode + 1) % DISPLAY_MODE_COUNT;
        g_chat_ctx->r.extra_up = (rl_line_buffer && cols > 0) ? (2 + rl_point) / cols : 0;
        g_chat_ctx->r.show_mode_msg = 1;
        chat_renderer_redraw(g_chat_ctx, NULL);
        rl_on_new_line();
        rl_redisplay();
    }
    return 0;
}

static int on_ctrl_v(int count, int key) {
    (void)count; (void)key;
    rl_replace_line("/image clipboard", 0);
    rl_point = rl_end;
    rl_redisplay();
    return rl_newline(1, '\n');
}

static void on_log_think_finish(void *user, const char *think_text, int len, double duration) {
    chat_log *log = (chat_log *)user;
    if (log) log_add_think(log, think_text, len, duration);
}

static void on_log_text_append(void *user, const char *text, int len) {
    chat_log *log = (chat_log *)user;
    if (log) log_add_text(log, text, len);
}

static int check_sigint(void) {
    if (g_stop) {
        rl_done = 1;
        return 0;
    }
    if (g_chat_ctx && g_chat_ctx->r.tty) {
        int cur_cols = streamer_get_terminal_cols();
        if (cur_cols >= 10 && cur_cols != g_chat_ctx->r.cols) {
            g_chat_ctx->r.extra_up = (rl_line_buffer && cur_cols > 0) ? (2 + rl_point) / cur_cols : 0;
            g_chat_ctx->r.show_mode_msg = 0;
            chat_renderer_redraw(g_chat_ctx, NULL);
            rl_on_new_line();
            rl_redisplay();
        }
    }
    return 0;
}

static struct termios g_orig_termios;
static int g_term_raw_active = 0;

static void chat_term_restore(void) {
    int *d = streamer_global_sync_depth();
    if (*d > 0) {
        *d = 0;
        if (g_chat_ctx && g_chat_ctx->r.sync_output) {
            fputs(SYNC_END_SEQ, stdout);
            fflush(stdout);
        }
    }
    if (g_term_raw_active) {
        tcsetattr(STDIN_FILENO, TCSANOW, &g_orig_termios);
        g_term_raw_active = 0;
    }
}

static void chat_term_enter_raw(void) {
    if (!isatty(STDIN_FILENO)) return;
    if (g_term_raw_active) return;
    if (tcgetattr(STDIN_FILENO, &g_orig_termios) == 0) {
        struct termios raw_t = g_orig_termios;
        raw_t.c_lflag &= ~(ICANON | ECHO);
        raw_t.c_cc[VMIN] = 0;
        raw_t.c_cc[VTIME] = 0;
        if (tcsetattr(STDIN_FILENO, TCSANOW, &raw_t) == 0) {
            g_term_raw_active = 1;
        }
    }
}

static int feed_text(lfm_session *s, const lfm_tok *tk, const char *str, float *lg, lfm_sampler *sp, chat_state *cs) {
    int cap = (int)strlen(str) + 16;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (!ids) return -1;
    int n = lfm_tok_encode(tk, str, -1, 1, ids, cap);
    if (sp && n > 0) lfm_sampler_accept_many(sp, ids, n);
    if (cs && n > 0) chat_push_tokens(cs, ids, n);
    int rc = (n > 0) ? lfm_forward(s, ids, n, lg) : (n == 0 ? 0 : -1);
    free(ids);
    return rc;
}

typedef enum {
    CEV_PP_PROGRESS = 0,
    CEV_GEN_BEGIN,
    CEV_THINK_FORCE_CLOSE,
    CEV_TOKEN_TEXT,
    CEV_STATS_TICK,
    CEV_TOOL_START,
    CEV_TOOL_STREAM,
    CEV_TOOL_DONE,
    CEV_TOOL_PREFILL_BEGIN,
    CEV_TOOL_PREFILL_END,
    CEV_TURN_DONE
} chat_ev_type;

typedef struct {
    tool_call tc;
    char *resp;
} chat_ev_tool_res;

typedef struct chat_ev_node {
    chat_ev_type type;
    int a, b, c;
    int spec_draft, spec_accept, mtp_draft, mtp_accept;
    int ctx_pos;
    double d0, d1;
    char *text;
    int text_len;
    char *text2;
    int text2_len;
    tool_call tc;
    chat_ev_tool_res *tools;
    int n_tools;
    struct chat_ev_node *next;
} chat_ev_node;

typedef struct {
    pthread_mutex_t mu;
    chat_ev_node *head, *tail;
    int wake_fd;
} chat_ev_q;

static char *dup_slice(const char *s, int len) {
    if (!s || len <= 0) return NULL;
    char *p = malloc((size_t)len + 1);
    if (p) {
        memcpy(p, s, (size_t)len);
        p[len] = 0;
    }
    return p;
}

static void chat_ev_node_free(chat_ev_node *n) {
    if (!n) return;
    free(n->text);
    free(n->text2);
    tool_call_free(&n->tc);
    if (n->tools) {
        for (int i = 0; i < n->n_tools; i++) {
            tool_call_free(&n->tools[i].tc);
            free(n->tools[i].resp);
        }
        free(n->tools);
    }
    free(n);
}

static void chat_ev_q_init(chat_ev_q *q, int wake_fd) {
    memset(q, 0, sizeof *q);
    pthread_mutex_init(&q->mu, NULL);
    q->wake_fd = wake_fd;
}

static void chat_ev_q_destroy(chat_ev_q *q) {
    pthread_mutex_lock(&q->mu);
    chat_ev_node *cur = q->head;
    q->head = q->tail = NULL;
    pthread_mutex_unlock(&q->mu);
    while (cur) {
        chat_ev_node *nxt = cur->next;
        chat_ev_node_free(cur);
        cur = nxt;
    }
    pthread_mutex_destroy(&q->mu);
}

static void chat_ev_q_push(chat_ev_q *q, chat_ev_node *n) {
    if (!q || !n) { chat_ev_node_free(n); return; }
    n->next = NULL;
    pthread_mutex_lock(&q->mu);
    if (q->tail) q->tail->next = n;
    else q->head = n;
    q->tail = n;
    pthread_mutex_unlock(&q->mu);
    if (q->wake_fd >= 0) {
        ssize_t r = write(q->wake_fd, "E", 1);
        (void)r;
    }
}

static chat_ev_node *chat_ev_q_pop_all(chat_ev_q *q) {
    if (!q) return NULL;
    pthread_mutex_lock(&q->mu);
    chat_ev_node *head = q->head;
    q->head = q->tail = NULL;
    pthread_mutex_unlock(&q->mu);
    return head;
}

static chat_ev_node *ev_alloc(chat_ev_type type) {
    chat_ev_node *n = calloc(1, sizeof *n);
    if (n) n->type = type;
    return n;
}

static void push_ev_pp_prog(chat_ev_q *q, int cur, int total, int ctx_pos, double t0) {
    if (!q) return;
    chat_ev_node *n = ev_alloc(CEV_PP_PROGRESS);
    if (!n) return;
    n->a = cur; n->b = total; n->ctx_pos = ctx_pos; n->d0 = t0;
    chat_ev_q_push(q, n);
}

static void push_ev_gen_begin(chat_ev_q *q, int pp_toks, int ctx_pos, double t0, double t1) {
    chat_ev_node *n = ev_alloc(CEV_GEN_BEGIN);
    if (!n) return;
    n->a = pp_toks; n->ctx_pos = ctx_pos; n->d0 = t0; n->d1 = t1;
    chat_ev_q_push(q, n);
}

static void push_ev_simple(chat_ev_q *q, chat_ev_type type) {
    chat_ev_node *n = ev_alloc(type);
    if (n) chat_ev_q_push(q, n);
}

static void push_ev_tok_text(chat_ev_q *q, const char *txt, int len, int gen,
                               int in_tc, int n_pend,
                               int sd, int sa, int md, int ma, int ctx_pos) {
    chat_ev_node *n = ev_alloc(CEV_TOKEN_TEXT);
    if (!n) return;
    n->text = dup_slice(txt, len);
    n->text_len = n->text ? len : 0;
    n->a = gen; n->b = in_tc; n->c = n_pend;
    n->spec_draft = sd; n->spec_accept = sa;
    n->mtp_draft = md; n->mtp_accept = ma;
    n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

static void push_ev_stats(chat_ev_q *q, int gen, int sd, int sa, int md, int ma, int ctx_pos) {
    chat_ev_node *n = ev_alloc(CEV_STATS_TICK);
    if (!n) return;
    n->a = gen;
    n->spec_draft = sd; n->spec_accept = sa;
    n->mtp_draft = md; n->mtp_accept = ma;
    n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

static void push_ev_tool_start(chat_ev_q *q, const char *pre, int pre_len,
                                 const char *tc_buf, int tc_len,
                                 const char *delta, int delta_len, int gen) {
    chat_ev_node *n = ev_alloc(CEV_TOOL_START);
    if (!n) return;
    n->a = gen;
    n->text = dup_slice(tc_buf, tc_len);
    n->text_len = n->text ? tc_len : 0;
    /* Pack optional pre_text when present in pre_len; otherwise delta is sent in text2 */
    if (pre && pre_len > 0) {
        n->text2 = dup_slice(pre, pre_len);
        n->text2_len = n->text2 ? pre_len : 0;
        n->b = 1;
    } else if (delta && delta_len > 0) {
        n->text2 = dup_slice(delta, delta_len);
        n->text2_len = n->text2 ? delta_len : 0;
        n->b = 0;
    }
    chat_ev_q_push(q, n);
}

static void push_ev_tool_stream(chat_ev_q *q, const char *tc_buf, int tc_len,
                                  const char *delta, int delta_len) {
    chat_ev_node *n = ev_alloc(CEV_TOOL_STREAM);
    if (!n) return;
    n->text = dup_slice(tc_buf, tc_len);
    n->text_len = n->text ? tc_len : 0;
    n->text2 = dup_slice(delta, delta_len);
    n->text2_len = n->text2 ? delta_len : 0;
    chat_ev_q_push(q, n);
}

static void push_ev_tool_done(chat_ev_q *q, int parsed, const tool_call *tc) {
    chat_ev_node *n = ev_alloc(CEV_TOOL_DONE);
    if (!n) return;
    n->a = parsed;
    if (tc) tool_call_copy(&n->tc, tc);
    chat_ev_q_push(q, n);
}

static void push_ev_tool_prefill_begin(chat_ev_q *q, int n_tools,
                                         const tool_call *tcs, char **resps) {
    chat_ev_node *n = ev_alloc(CEV_TOOL_PREFILL_BEGIN);
    if (!n) return;
    n->n_tools = n_tools;
    if (n_tools > 0) {
        n->tools = calloc((size_t)n_tools, sizeof(chat_ev_tool_res));
        if (n->tools) {
            for (int i = 0; i < n_tools; i++) {
                tool_call_copy(&n->tools[i].tc, &tcs[i]);
                n->tools[i].resp = resps[i] ? strdup(resps[i]) : NULL;
            }
        }
    }
    chat_ev_q_push(q, n);
}

static void push_ev_tool_prefill_end(chat_ev_q *q, int think, int pp_toks, double pp_speed, int ctx_pos) {
    chat_ev_node *n = ev_alloc(CEV_TOOL_PREFILL_END);
    if (!n) return;
    n->a = think; n->b = pp_toks; n->d0 = pp_speed; n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

typedef enum {
    TURN_OUTCOME_OK = 0,
    TURN_OUTCOME_ABORTED_PREFILL,
    TURN_OUTCOME_ERR_PREFILL,
    TURN_OUTCOME_ABORTED_GEN,
    TURN_OUTCOME_ERR_TOOL_PREFILL
} turn_outcome_t;

static void push_ev_turn_done(chat_ev_q *q, turn_outcome_t outcome, int rc,
                              int pp_toks, int gen, int hit_eos, int ctx_pos,
                              double t0, double t1, double t2) {
    chat_ev_node *n = ev_alloc(CEV_TURN_DONE);
    if (!n) return;
    n->a = (int)outcome;
    n->b = rc;
    n->c = hit_eos;
    n->spec_draft = pp_toks;
    n->spec_accept = gen;
    n->ctx_pos = ctx_pos;
    n->d0 = t0; n->d1 = t1;
    /* store t2 cleanly in mtp_draft/mtp_accept? No, UI can also read wargs directly after join */
    (void)t2;
    chat_ev_q_push(q, n);
}

static int feed_prompt_progress_w(lfm_session *s, const lfm_tok *tk, const char **texts, int n_texts,
                                  float *lg, lfm_sampler *sp, chat_state *cs,
                                  const volatile sig_atomic_t *abort_flag,
                                  chat_ev_q *q, int emit_pp) {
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

    if (sp) lfm_sampler_accept_many(sp, all_ids, total_toks);
    if (cs && total_toks > 0) chat_push_tokens(cs, all_ids, total_toks);

    int chunk_size = lfm_session_batch(s);
    double t0 = streamer_now();

    if (emit_pp && total_toks > 0) {
        push_ev_pp_prog(q, 0, total_toks, lfm_session_pos(s), t0);
    }

    int rc = 0;
    for (int off = 0; off < total_toks; off += chunk_size) {
        if (abort_flag && *abort_flag) { rc = -3; break; }
        int cn = (total_toks - off < chunk_size) ? (total_toks - off) : chunk_size;
        float *cur_lg = (off + cn == total_toks) ? lg : NULL;
        rc = lfm_forward(s, all_ids + off, cn, cur_lg);
        if (rc) break;
        if (emit_pp) {
            push_ev_pp_prog(q, off + cn, total_toks, lfm_session_pos(s), t0);
        }
    }
    free(all_ids);
    return rc;
}

typedef struct {
    chat_ev_q *q;
    lfm_session *s;
    double t0;
} vis_prog_ctx;

static void on_vis_progress_w(void *user, int step, int total) {
    vis_prog_ctx *vp = (vis_prog_ctx *)user;
    if (vp && vp->q) {
        push_ev_pp_prog(vp->q, step, total, lfm_session_pos(vp->s), vp->t0);
    }
}

static int draft_hits_stop_or_tool(const lfm_tok *tk, int32_t tok, int has_tools,
                                   int32_t tc_start_tok, int32_t tc_yield_tok,
                                   const lfm_chat_fmt *fmt) {
    if (lfm_tok_is_eos(tk, tok)) return 1;
    if (!has_tools) return 0;
    if ((tc_start_tok >= 0 && tok == tc_start_tok) ||
        (tc_yield_tok >= 0 && tok == tc_yield_tok)) return 1;
    if (tc_start_tok < 0 && fmt && fmt->tool_open && fmt->tool_open[0]) {
        char tbuf[128];
        int bl = lfm_tok_decode(tk, tok, 1, tbuf, sizeof tbuf);
        if (bl > 0) {
            tbuf[bl] = 0;
            if (strstr(tbuf, fmt->tool_open) ||
                (fmt->tool_close && fmt->tool_close[0] && strstr(tbuf, fmt->tool_close))) {
                return 1;
            }
        }
    }
    return 0;
}

typedef struct {
    char path[1024];
    char label[256];
    int w, h, dw, dh, n_vis;
    int is_temp;
} staged_img_t;

static void clear_staged_images(staged_img_t *staged, int *n_staged) {
    for (int i = 0; i < *n_staged; i++) {
        if (staged[i].is_temp && staged[i].path[0]) unlink(staged[i].path);
    }
    *n_staged = 0;
}

static int term_show_image(const lfm_image *img, int term_cols) {
    if (!img || !img->rgb || img->width <= 0 || img->height <= 0) return 0;
    lfm_image thumb = { 0 };
    const lfm_image *src = img;
    const int max_w = 480, max_h = 320;
    if (img->width > max_w || img->height > max_h) {
        double sx = (double)max_w / (double)img->width;
        double sy = (double)max_h / (double)img->height;
        double sc = sx < sy ? sx : sy;
        int tw = (int)(img->width * sc + 0.5); if (tw < 1) tw = 1;
        int th = (int)(img->height * sc + 0.5); if (th < 1) th = 1;
        if (lfm_image_resize(img, tw, th, &thumb) == 0) src = &thumb;
    }

    int rows = 10;
    if (src->height < 96) rows = 6;
    if (term_cols > 4) {
        int est_cols = (int)((double)src->width / (double)src->height * rows * 2.0 + 0.5);
        if (est_cols > term_cols - 2) {
            rows = (int)((double)(term_cols - 2) * src->height / (2.0 * src->width));
            if (rows < 2) rows = 2;
        }
    }

    static const char b64t[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t raw_len = (size_t)src->width * (size_t)src->height * 3;
    size_t b64_cap = ((raw_len + 2) / 3) * 4 + 4;
    char *b64 = malloc(b64_cap);
    if (!b64) { lfm_image_free(&thumb); return 0; }
    size_t b64_len = 0;
    for (size_t i = 0; i < raw_len; i += 3) {
        uint32_t v = ((uint32_t)src->rgb[i]) << 16;
        if (i + 1 < raw_len) v |= ((uint32_t)src->rgb[i + 1]) << 8;
        if (i + 2 < raw_len) v |= (uint32_t)src->rgb[i + 2];
        b64[b64_len++] = b64t[(v >> 18) & 63];
        b64[b64_len++] = b64t[(v >> 12) & 63];
        b64[b64_len++] = (i + 1 < raw_len) ? b64t[(v >> 6) & 63] : '=';
        b64[b64_len++] = (i + 2 < raw_len) ? b64t[v & 63] : '=';
    }

    const size_t chunk = 4096;
    for (size_t off = 0; off < b64_len; off += chunk) {
        size_t n = b64_len - off;
        if (n > chunk) n = chunk;
        int more = (off + n < b64_len) ? 1 : 0;
        if (off == 0) {
            fprintf(stderr, "\033_Ga=T,f=24,s=%d,v=%d,r=%d,q=2,m=%d;%.*s\033\\",
                    src->width, src->height, rows, more, (int)n, b64 + off);
        } else {
            fprintf(stderr, "\033_Gm=%d;%.*s\033\\", more, (int)n, b64 + off);
        }
    }
    fputc('\n', stderr);
    fflush(stderr);
    free(b64);
    lfm_image_free(&thumb);
    return rows;
}

static int stage_loaded_image(const lfm_vision *vis, const char *path, const char *label,
                              int is_temp, const lfm_image *im, staged_img_t *staged,
                              int *n_staged, char *msg, size_t cap) {
    staged_img_t *si = &staged[*n_staged];
    snprintf(si->path, sizeof si->path, "%s", path);
    snprintf(si->label, sizeof si->label, "%.255s", label);
    si->w = im->width; si->h = im->height;
    si->is_temp = is_temp;
    lfm_vision_target_size(vis, im->width, im->height, &si->dw, &si->dh, &si->n_vis);
    (*n_staged)++;
    snprintf(msg, cap, "[image: %s (%dx%d -> %dx%d -> %d tokens)]",
             si->label, si->w, si->h, si->dw, si->dh, si->n_vis);
    return 0;
}

static const char *expand_tilde_path(const char *path, char *buf, size_t cap) {
    if (!path || !buf || cap == 0) return path;
    if (path[0] == '~' && (path[1] == '/' || path[1] == '\0')) {
        const char *home = getenv("HOME");
        if (home && *home) {
            snprintf(buf, cap, "%s%s", home, path + 1);
            return buf;
        }
    }
    return path;
}

static int stage_image_file(const lfm_vision *vis, const char *path, staged_img_t *staged, int *n_staged,
                            char *msg, size_t cap, lfm_image *out_im) {
    if (!vis) {
        snprintf(msg, cap, "[this model does not support images (no mmproj loaded)]");
        return -1;
    }
    if (*n_staged >= 16) {
        snprintf(msg, cap, "[max 16 staged images reached; use /image clear]");
        return -1;
    }
    char exp[1024];
    const char *rpath = expand_tilde_path(path, exp, sizeof exp);
    lfm_image im = { 0 };
    if (lfm_image_load_file(rpath, &im) != 0) {
        snprintf(msg, cap, "[failed to load image '%s']", path);
        return -1;
    }
    const char *base = strrchr(rpath, '/');
    base = base ? base + 1 : rpath;
    stage_loaded_image(vis, rpath, base, 0, &im, staged, n_staged, msg, cap);
    if (out_im) *out_im = im;
    else lfm_image_free(&im);
    return 0;
}

static int stage_image_clipboard(const lfm_vision *vis, staged_img_t *staged, int *n_staged,
                                 char *msg, size_t cap, lfm_image *out_im) {
    if (!vis) {
        snprintf(msg, cap, "[this model does not support images (no mmproj loaded)]");
        return -1;
    }
    if (*n_staged >= 16) {
        snprintf(msg, cap, "[max 16 staged images reached; use /image clear]");
        return -1;
    }
    lfm_image im = { 0 };
    if (lfm_image_load_clipboard(&im, msg, cap) != 0) return -1;
    static int clip_seq = 0;
    char tpath[1024];
    snprintf(tpath, sizeof tpath, "/tmp/lfmolith-clip-%ld-%d.ppm", (long)getpid(), ++clip_seq);
    if (lfm_image_write_ppm(&im, tpath) != 0) {
        lfm_image_free(&im);
        snprintf(msg, cap, "[failed to stage clipboard image to '%s']", tpath);
        return -1;
    }
    stage_loaded_image(vis, tpath, "clipboard", 1, &im, staged, n_staged, msg, cap);
    if (out_im) *out_im = im;
    else lfm_image_free(&im);
    return 0;
}

static lfm_chat_style model_chat_style(const lfm_model *m) {
    if (!m) return LFM_CHAT_CHATML;
    if (m->cfg.arch == ARCH_GEMMA4) return LFM_CHAT_GEMMA4;
    if (m->cfg.arch == ARCH_QWEN35) return LFM_CHAT_QWEN35;
    return LFM_CHAT_CHATML;
}

static const char *chat_user_open(const lfm_chat_fmt *fmt) {
    return (fmt && fmt->style == LFM_CHAT_GEMMA4) ? "<|turn>user\n" : "<|im_start|>user\n";
}

static const char *chat_asst_continue(const lfm_chat_fmt *fmt, int think) {
    if (fmt && fmt->style == LFM_CHAT_GEMMA4) {
        return think ? fmt->think_open : NULL;
    }
    if (fmt && fmt->style == LFM_CHAT_QWEN35) {
        return think ? "<|im_start|>assistant\n<think>\n"
                     : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return think ? "<|im_start|>assistant\n<think>"
                 : "<|im_start|>assistant\n<think></think>";
}

static const char *chat_user_to_asst_suffix(const lfm_chat_fmt *fmt, int think) {
    if (fmt && fmt->style == LFM_CHAT_GEMMA4) {
        return think ? "<turn|>\n<|turn>model\n"
                     : "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    }
    if (fmt && fmt->style == LFM_CHAT_QWEN35) {
        return think ? "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                     : "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return think ? "<|im_end|>\n<|im_start|>assistant\n<think>"
                 : "<|im_end|>\n<|im_start|>assistant\n<think></think>";
}

static void think_tail_update(int *in_think, char *tail, int *tail_len,
                              const char *buf, int bl, const lfm_chat_fmt *fmt) {
    if (!buf || bl <= 0 || !fmt) return;
    int tlen = *tail_len;
    for (int i = 0; i < bl; i++) {
        if (tlen < 63) {
            tail[tlen++] = buf[i];
        } else {
            memmove(tail, tail + 1, 62);
            tail[62] = buf[i];
        }
        tail[tlen] = 0;
        if (*in_think && fmt->think_close && fmt->think_close[0] && strstr(tail, fmt->think_close)) {
            *in_think = 0;
            tlen = 0;
            tail[0] = 0;
        } else if (!*in_think && fmt->think_open && fmt->think_open[0] && strstr(tail, fmt->think_open)) {
            *in_think = 1;
            tlen = 0;
            tail[0] = 0;
        }
    }
    *tail_len = tlen;
}

typedef struct {
    tool_call tc;
    char *raw_xml;
} worker_pending_call_t;

typedef struct {
    const lfm_model *m;
    lfm_session *s;
    const lfm_tok *tk;
    lfm_vision *vis;
    lfm_sampler *sp;
    float *lg;
    float *spec_lg;
    float *conv_snaps;
    size_t conv_bytes;
    chat_state *cs;
    const lfm_chat_fmt *fmt;
    int ctx;
    int think;
    int tty;
    int has_tools;
    int32_t tc_start_tok, tc_end_tok, tc_yield_tok;
    int ngram_on, mtp_on;
    int ngram, max_draft, max_mtp;
    float mtp_p_min;

    char *line;
    staged_img_t *staged_imgs;
    int *n_staged;
    lfm_ckpt *turn_ck;
    lfm_sampler pre_turn_sp;
    int pre_turn_hist_len;

    const volatile sig_atomic_t *abort_flag;
    chat_ev_q *q;

    turn_outcome_t outcome;
    int err_rc;
    int pp_toks;
    int gen_toks;
    int hit_eos;
    double t0, t1, t2;
    int spec_draft, spec_accept, mtp_draft, mtp_accept;
    int final_ctx_pos;
} chat_turn_worker_args;

static int worker_run_initial_prefill(chat_turn_worker_args *w) {
    const char *uopen = chat_user_open(w->fmt);
    const char *p_texts[3] = {
        uopen,
        w->line,
        chat_user_to_asst_suffix(w->fmt, w->think)
    };
    int rc = 0;
    if (*w->n_staged > 0 && w->vis) {
        rc = feed_text(w->s, w->tk, uopen, NULL, w->sp, w->cs);
        int32_t vs_tok = -1, ve_tok = -1;
        lfm_tok_encode(w->tk, "<|vision_start|>", 16, 1, &vs_tok, 1);
        lfm_tok_encode(w->tk, "<|vision_end|>", 14, 1, &ve_tok, 1);
        for (int ii = 0; ii < *w->n_staged && rc == 0; ii++) {
            if (*w->abort_flag) { rc = -3; break; }
            lfm_image im = { 0 };
            float *embd = NULL;
            int nv = 0;
            vis_prog_ctx vp = { w->tty ? w->q : NULL, w->s, streamer_now() };
            lfm_vision_set_progress(w->vis, w->tty ? on_vis_progress_w : NULL, &vp);
            if (lfm_image_load_file(w->staged_imgs[ii].path, &im) != 0) {
                rc = -1;
            } else {
                int vrc = lfm_vision_encode(w->vis, &im, &embd, &nv, NULL, NULL);
                if (vrc != 0) rc = (vrc == -3 || *w->abort_flag) ? -3 : -1;
            }
            lfm_vision_set_progress(w->vis, NULL, NULL);
            lfm_image_free(&im);
            if (rc != 0) { free(embd); break; }
            if (vs_tok >= 0) {
                lfm_sampler_accept(w->sp, vs_tok);
                chat_push_token(w->cs, vs_tok);
                rc = lfm_forward(w->s, &vs_tok, 1, NULL);
            }
            if (rc == 0 && nv > 0) {
                const int E = w->m->cfg.n_embd;
                const int chunk_size = lfm_session_batch(w->s);
                double t_ep = streamer_now();
                if (w->tty) push_ev_pp_prog(w->q, 0, nv, lfm_session_pos(w->s), t_ep);
                for (int off = 0; off < nv; off += chunk_size) {
                    if (*w->abort_flag) { rc = -3; break; }
                    int cn = (nv - off < chunk_size) ? (nv - off) : chunk_size;
                    rc = lfm_forward_embd(w->s, embd + (size_t)off * E, cn, NULL);
                    if (rc) break;
                    if (w->tty) push_ev_pp_prog(w->q, off + cn, nv, lfm_session_pos(w->s), t_ep);
                }
            }
            if (rc == 0 && ve_tok >= 0) {
                lfm_sampler_accept(w->sp, ve_tok);
                chat_push_token(w->cs, ve_tok);
                rc = lfm_forward(w->s, &ve_tok, 1, NULL);
            }
            free(embd);
        }
        if (rc == 0) {
            const char *tail_texts[2] = { w->line, p_texts[2] };
            rc = feed_prompt_progress_w(w->s, w->tk, tail_texts, 2, w->lg, w->sp, w->cs,
                                        w->abort_flag, w->q, w->tty);
        }
        clear_staged_images(w->staged_imgs, w->n_staged);
    } else {
        rc = feed_prompt_progress_w(w->s, w->tk, p_texts, 3, w->lg, w->sp, w->cs,
                                    w->abort_flag, w->q, w->tty);
    }
    return rc;
}

static void *chat_worker_fn(void *arg) {
    chat_turn_worker_args *w = (chat_turn_worker_args *)arg;

    /* Ensure SIGINT is always delivered to the UI/main thread rather than this worker */
    sigset_t sigmask;
    sigemptyset(&sigmask);
    sigaddset(&sigmask, SIGINT);
    pthread_sigmask(SIG_BLOCK, &sigmask, NULL);

    lfm_session_set_abort(w->s, w->abort_flag);
    if (w->vis) lfm_vision_set_abort(w->vis, w->abort_flag);
    tools_set_abort(w->abort_flag);

    int pos0 = lfm_session_pos(w->s);
    w->t0 = now();
    int rc = worker_run_initial_prefill(w);
    free(w->line);
    w->line = NULL;
    w->t1 = now();
    w->pp_toks = lfm_session_pos(w->s) - pos0;

    if (rc != 0) {
        int was_abort = (rc == -3 || *w->abort_flag);
        lfm_session_set_abort(w->s, NULL);
        if (w->vis) lfm_vision_set_abort(w->vis, NULL);
        tools_set_abort(NULL);
        lfm_ckpt_restore(w->s, w->turn_ck);
        lfm_ckpt_free(w->turn_ck);
        w->turn_ck = NULL;
        *w->sp = w->pre_turn_sp;
        w->cs->tok_hist_len = w->pre_turn_hist_len;
        w->outcome = was_abort ? TURN_OUTCOME_ABORTED_PREFILL : TURN_OUTCOME_ERR_PREFILL;
        w->err_rc = rc;
        w->final_ctx_pos = lfm_session_pos(w->s);
        push_ev_turn_done(w->q, w->outcome, rc, w->pp_toks, 0, 0, w->final_ctx_pos, w->t0, w->t1, w->t1);
        return NULL;
    }

    push_ev_gen_begin(w->q, w->pp_toks, lfm_session_pos(w->s), w->t0, w->t1);

    const int V = w->m->cfg.n_vocab;
    int gen = 0, hit_eos = 0;
    int in_tool_call = 0;
    worker_pending_call_t *pending = NULL;
    int n_pending = 0;
    lfm_sbuf tc_buf;
    lfm_sbuf_init(&tc_buf);
    lfm_sbuf_puts(&tc_buf, "");
    int w_in_think = (w->fmt->style == LFM_CHAT_GEMMA4) ? 0 : w->think;
    char think_tail[64] = { 0 };
    int think_tail_len = 0;
    int aborted_mid_tool = 0;
    int tool_prefill_err = 0;

    for (; !(*w->abort_flag); gen++) {
        int32_t tok = lfm_sample(w->sp, w->lg, V);
        int is_eos = lfm_tok_is_eos(w->tk, tok);
        int is_tool_yield = (w->has_tools && n_pending > 0 && w->tc_yield_tok >= 0 && tok == w->tc_yield_tok);
        if ((is_eos || is_tool_yield) && !in_tool_call) {
            if (is_eos && w->tty && w_in_think) {
                char close_buf[32];
                snprintf(close_buf, sizeof close_buf, "%s\n", w->fmt->think_close);
                push_ev_simple(w->q, CEV_THINK_FORCE_CLOSE);
                w_in_think = 0;
                think_tail_len = 0;
                think_tail[0] = 0;
                if (feed_text(w->s, w->tk, close_buf, w->lg, w->sp, w->cs) != 0) {
                    if (*w->abort_flag) aborted_mid_tool = 1;
                    else { gen++; hit_eos = 1; }
                    break;
                }
                continue;
            }
            if (n_pending > 0) {
                lfm_ckpt *pre_tool_ck = lfm_ckpt_save(w->s);
                lfm_sampler pre_tool_sp = *w->sp;
                int pre_tool_hist_len = w->cs->tok_hist_len;
                char **pending_res = NULL;
                tool_call *pending_tcs = NULL;
                int trc = 0;

                for (int pi = 0; pi < n_pending; pi++) {
                    tool_call tc_copy = { 0 };
                    tool_call_copy(&tc_copy, &pending[pi].tc);
                    arrput(pending_tcs, tc_copy);
                    if (*w->abort_flag) { arrput(pending_res, NULL); trc = -3; break; }
                    char *res_buf = malloc(65536);
                    arrput(pending_res, res_buf);
                    if (!res_buf) { trc = -1; break; }
                    if (tools_execute(&pending[pi].tc, res_buf, 65536) < 0 && *w->abort_flag) {
                        trc = -3;
                        break;
                    }
                    if (*w->abort_flag) { trc = -3; break; }
                }

                if (trc == 0) {
                    push_ev_tool_prefill_begin(w->q, n_pending, pending_tcs, pending_res);
                }

                const char **pp_segs = NULL;
                char **gemma_thdrs = NULL;
                for (int pi = 0; pi < n_pending; pi++) {
                    if (w->fmt->style == LFM_CHAT_GEMMA4) {
                        char *hdr = malloc(160);
                        snprintf(hdr, 160,
                                 "<|tool_response>response:%.64s{value:<|\"|>",
                                 pending[pi].tc.func_name ? pending[pi].tc.func_name : "");
                        arrput(gemma_thdrs, hdr);
                        arrput(pp_segs, hdr);
                        arrput(pp_segs, pending_res[pi] ? pending_res[pi] : "");
                        arrput(pp_segs, "<|\"|>}<tool_response|>");
                    } else if (w->fmt->style == LFM_CHAT_QWEN35) {
                        arrput(pp_segs, (pi == 0) ? "<|im_end|>\n<|im_start|>user\n<tool_response>\n"
                                                  : "\n<tool_response>\n");
                        arrput(pp_segs, pending_res[pi] ? pending_res[pi] : "");
                        arrput(pp_segs, (pi + 1 == n_pending) ? "\n</tool_response><|im_end|>\n"
                                                              : "\n</tool_response>");
                    } else {
                        arrput(pp_segs, (pi == 0) ? "<|im_end|>\n<|im_start|>tool\n<tool_response>\n"
                                                  : "<|im_start|>tool\n<tool_response>\n");
                        arrput(pp_segs, pending_res[pi] ? pending_res[pi] : "");
                        arrput(pp_segs, "\n</tool_response><|im_end|>\n");
                    }
                }
                const char *asst_start = chat_asst_continue(w->fmt, w->think);
                if (asst_start) {
                    arrput(pp_segs, asst_start);
                }

                int total_pp_toks = 0;
                double t_pp_start = now();
                int n_pp_segs = (int)arrlen(pp_segs);
                if (trc == 0 && n_pp_segs > 0) {
                    int pos_pp0 = lfm_session_pos(w->s);
                    trc = feed_prompt_progress_w(w->s, w->tk, pp_segs, n_pp_segs, w->lg, w->sp, w->cs,
                                                 w->abort_flag, w->q, w->tty);
                    total_pp_toks = lfm_session_pos(w->s) - pos_pp0;
                }
                arrfree(pp_segs);
                for (int gi = 0; gi < (int)arrlen(gemma_thdrs); gi++) free(gemma_thdrs[gi]);
                arrfree(gemma_thdrs);

                double t_pp_end = now();
                double pp_dt = t_pp_end - t_pp_start;
                double pp_speed = (pp_dt > 0.0) ? total_pp_toks / pp_dt : 0.0;

                for (int pi = 0; pi < (int)arrlen(pending_tcs); pi++) {
                    tool_call_free(&pending_tcs[pi]);
                }
                arrfree(pending_tcs);
                for (int pi = 0; pi < n_pending; pi++) {
                    tool_call_free(&pending[pi].tc);
                    free(pending[pi].raw_xml);
                    pending[pi].raw_xml = NULL;
                }
                for (int pi = 0; pi < (int)arrlen(pending_res); pi++) {
                    free(pending_res[pi]);
                }
                arrfree(pending_res);
                arrsetlen(pending, 0);
                n_pending = 0;

                if (trc == -3 || *w->abort_flag) {
                    lfm_ckpt_restore(w->s, pre_tool_ck);
                    lfm_ckpt_free(pre_tool_ck);
                    *w->sp = pre_tool_sp;
                    w->cs->tok_hist_len = pre_tool_hist_len;
                    aborted_mid_tool = 1;
                    break;
                }
                lfm_ckpt_free(pre_tool_ck);
                if (trc != 0) {
                    tool_prefill_err = trc;
                    break;
                }

                push_ev_tool_prefill_end(w->q, w->think, total_pp_toks, pp_speed, lfm_session_pos(w->s));
                w_in_think = (w->tty && w->think) ? 1 : 0;
                think_tail_len = 0;
                think_tail[0] = 0;
                continue;
            }
            gen++;
            hit_eos = 1;
            break;
        }

        char buf[256];
        int bl = lfm_tok_decode(w->tk, tok, 1, buf, sizeof buf);
        if (bl < 0) bl = 0;
        buf[bl] = 0;

        int just_started_tool = 0;
        if (w->has_tools && !in_tool_call) {
            const char *tc_in_buf = strstr(buf, w->fmt->tool_open);
            if ((w->tc_start_tok >= 0 && tok == w->tc_start_tok) || tc_in_buf != NULL) {
                in_tool_call = 1;
                just_started_tool = 1;
                tc_buf.len = 0;
                if (tc_buf.data) tc_buf.data[0] = 0;
                const char *pre_ptr = NULL;
                int pre_len = 0;
                if (tc_in_buf) {
                    size_t offset = (size_t)(tc_in_buf - buf);
                    if (offset > 0) {
                        pre_ptr = buf;
                        pre_len = (int)offset;
                    }
                    if (bl > (int)offset) {
                        lfm_sbuf_append(&tc_buf, tc_in_buf, (size_t)(bl - (int)offset));
                    }
                } else {
                    lfm_sbuf_puts(&tc_buf, w->fmt->tool_open);
                }
                w_in_think = 0;
                think_tail_len = 0;
                think_tail[0] = 0;
                push_ev_tool_start(w->q, pre_ptr, pre_len, tc_buf.data, (int)tc_buf.len, tc_buf.data, (int)tc_buf.len, gen);
            }
        }

        if (in_tool_call) {
            if (!just_started_tool && !is_eos) {
                lfm_sbuf_append(&tc_buf, buf, (size_t)bl);
                push_ev_tool_stream(w->q, tc_buf.data, (int)tc_buf.len, buf, bl);
            }
            chat_push_token(w->cs, tok);
            if (lfm_forward(w->s, &tok, 1, w->lg)) {
                if (*w->abort_flag) aborted_mid_tool = 1;
                break;
            }

            int tool_ended = (is_eos || (w->tc_end_tok >= 0 && tok == w->tc_end_tok) ||
                              (tc_buf.data && strstr(tc_buf.data, w->fmt->tool_close) != NULL));
            if (tool_ended) {
                in_tool_call = 0;
                tool_call tc = { 0 };
                const char *tcd = tc_buf.data ? tc_buf.data : "";
                int parsed = tools_parse_call(tcd, &tc);
                if (!parsed && tools_parse_streaming(tcd, &tc) && tc.func_name && tc.func_name[0]) {
                    parsed = 1;
                }
                if (parsed) {
                    worker_pending_call_t p = { 0 };
                    tool_call_copy(&p.tc, &tc);
                    p.raw_xml = strdup(tcd);
                    arrput(pending, p);
                    n_pending = (int)arrlen(pending);
                }
                push_ev_tool_done(w->q, parsed, &tc);
                tool_call_free(&tc);
                tc_buf.len = 0;
                if (tc_buf.data) tc_buf.data[0] = 0;
            }
            continue;
        }

        think_tail_update(&w_in_think, think_tail, &think_tail_len, buf, bl, w->fmt);
        chat_push_token(w->cs, tok);
        push_ev_tok_text(w->q, buf, bl, gen, in_tool_call, n_pending,
                         w->spec_draft, w->spec_accept, w->mtp_draft, w->mtp_accept,
                         lfm_session_pos(w->s));

        if ((!w->ngram_on && !w->mtp_on) || in_tool_call || n_pending > 0 || !w->spec_lg || !w->conv_snaps) {
            if (lfm_forward(w->s, &tok, 1, w->lg)) break;
            continue;
        }

        int max_rem = w->ctx - 1 - lfm_session_pos(w->s);
        if (max_rem <= 0) {
            if (lfm_forward(w->s, &tok, 1, w->lg)) break;
            continue;
        }

        int32_t drafts[16];
        int K = 0, used_mtp = 0;
        if (w->ngram_on) {
            K = lfm_prompt_lookup_draft(w->cs->tok_hist, w->cs->tok_hist_len, w->ngram, w->max_draft, drafts);
        }
        if (K <= 0 && w->mtp_on && lfm_session_has_mtp(w->s)) {
            int lim = w->max_mtp < max_rem ? w->max_mtp : max_rem;
            K = lfm_mtp_draft(w->s, tok, lim, w->mtp_p_min, drafts);
            if (K > 0) used_mtp = 1;
        }
        if (K > max_rem) K = max_rem;
        for (int k = 0; k < K; k++) {
            if (draft_hits_stop_or_tool(w->tk, drafts[k], w->has_tools,
                                        w->tc_start_tok, w->tc_yield_tok, w->fmt)) {
                K = k;
                break;
            }
        }
        if (K <= 0) {
            if (lfm_forward(w->s, &tok, 1, w->lg)) break;
            continue;
        }

        int32_t batch[20];
        batch[0] = tok;
        for (int k = 0; k < K; k++) batch[k + 1] = drafts[k];
        int batch_n = K + 1;
        int pos_before = lfm_session_pos(w->s);

        if (lfm_forward_spec(w->s, batch, batch_n, w->spec_lg, w->conv_snaps)) break;
        if (used_mtp) w->mtp_draft += K;
        else w->spec_draft += K;

        int accepted = 0, rolled_back = 0;
        for (int i = 0; i < K; i++) {
            float *cur_lg = w->spec_lg + (size_t)i * V;
            lfm_sampler sp_snap = *w->sp;
            float saved_vals[LFM_SAMPLER_MAX_PREV];
            int saved_toks[LFM_SAMPLER_MAX_PREV];
            int n_saved = 0;
            if (w->sp->repeat_penalty != 1.0f && w->sp->penalty_last_n > 0 && w->sp->n_prev > 0) {
                int n_check = w->sp->n_prev < w->sp->penalty_last_n ? w->sp->n_prev : w->sp->penalty_last_n;
                for (int p = 0; p < n_check; p++) {
                    int pidx = (w->sp->prev_head - 1 - p + LFM_SAMPLER_MAX_PREV) % LFM_SAMPLER_MAX_PREV;
                    int32_t pt = w->sp->prev[pidx];
                    if (pt >= 0 && pt < V) {
                        saved_toks[n_saved] = pt;
                        saved_vals[n_saved] = cur_lg[pt];
                        n_saved++;
                    }
                }
            }

            int32_t pred = lfm_sample(w->sp, cur_lg, V);
            if (pred == drafts[i]) {
                accepted++;
                if (used_mtp) w->mtp_accept++;
                else w->spec_accept++;
                gen++;
                chat_push_token(w->cs, pred);
                char dbuf[256];
                int dbl = lfm_tok_decode(w->tk, pred, 1, dbuf, sizeof dbuf);
                if (dbl < 0) dbl = 0;
                dbuf[dbl] = 0;
                think_tail_update(&w_in_think, think_tail, &think_tail_len, dbuf, dbl, w->fmt);
                push_ev_tok_text(w->q, dbuf, dbl, gen, in_tool_call, n_pending,
                                 w->spec_draft, w->spec_accept, w->mtp_draft, w->mtp_accept,
                                 pos_before + accepted + 1);
            } else {
                *w->sp = sp_snap;
                for (int p = 0; p < n_saved; p++) {
                    cur_lg[saved_toks[p]] = saved_vals[p];
                }
                int last_idx = accepted;
                lfm_session_rollback(w->s, pos_before + last_idx + 1,
                                     w->conv_snaps + (size_t)last_idx * (w->conv_bytes / sizeof(float)));
                lfm_mtp_on_accept(w->s, batch, last_idx + 1);
                rolled_back = 1;
                memcpy(w->lg, cur_lg, sizeof(float) * (size_t)V);
                break;
            }
        }
        if (!rolled_back && accepted == K) {
            lfm_mtp_on_accept(w->s, batch, K + 1);
            memcpy(w->lg, w->spec_lg + (size_t)K * V, sizeof(float) * (size_t)V);
        }
        push_ev_stats(w->q, gen, w->spec_draft, w->spec_accept, w->mtp_draft, w->mtp_accept, lfm_session_pos(w->s));
    }

    for (int pi = 0; pi < n_pending; pi++) {
        tool_call_free(&pending[pi].tc);
        free(pending[pi].raw_xml);
    }

    lfm_session_set_abort(w->s, NULL);
    if (w->vis) lfm_vision_set_abort(w->vis, NULL);
    tools_set_abort(NULL);
    feed_text(w->s, w->tk, w->fmt->turn_close, NULL, w->sp, w->cs);
    w->t2 = now();
    w->gen_toks = gen;
    w->hit_eos = hit_eos;
    w->final_ctx_pos = lfm_session_pos(w->s);

    if (tool_prefill_err != 0) w->outcome = TURN_OUTCOME_ERR_TOOL_PREFILL;
    else if (aborted_mid_tool || *w->abort_flag) w->outcome = TURN_OUTCOME_ABORTED_GEN;
    else w->outcome = TURN_OUTCOME_OK;

    push_ev_turn_done(w->q, w->outcome, tool_prefill_err, w->pp_toks, gen, hit_eos,
                      w->final_ctx_pos, w->t0, w->t1, w->t2);
    return NULL;
}

static void ui_emit_raw_tool_chunk(chat_ui_turn_state *ui, const char *s, int len) {
    if (!s || len <= 0) return;
    chat_renderer *r = &ui->cs->r;
    if (ui->tty) {
        for (int i = 0; i < len; i++) {
            if (s[i] == '\n') {
                r->st.total_lines++;
                r->st.conv_lines++;
                line_tracker_push(&r->lines, 40);
            }
        }
        fputs("\033[36m", stdout);
        fwrite(s, 1, (size_t)len, stdout);
        fputs("\033[0m", stdout);
        fflush(stdout);
    } else {
        for (int i = 0; i < len; i++) {
            if (s[i] == '\n') { r->st.total_lines++; r->st.conv_lines++; }
        }
        fwrite(s, 1, (size_t)len, stdout);
        fflush(stdout);
    }
}

static void ui_emit_raw_tool_responses(chat_ui_turn_state *ui, const chat_ev_node *ev) {
    const lfm_chat_fmt *fmt = ui->fmt;
    if (fmt->style == LFM_CHAT_GEMMA4) {
        for (int pi = 0; pi < ev->n_tools; pi++) {
            fprintf(stdout, "<|tool_response>response:%s{value:<|\"|>%s<|\"|>}<tool_response|>",
                    ev->tools[pi].tc.func_name ? ev->tools[pi].tc.func_name : "",
                    ev->tools[pi].resp ? ev->tools[pi].resp : "");
        }
        if (ui->think) {
            fputs("\033[2m", stdout);
            fputs(fmt->think_open, stdout);
        }
    } else if (fmt->style == LFM_CHAT_QWEN35) {
        fputs("<|im_end|>\n<|im_start|>user\n", stdout);
        for (int pi = 0; pi < ev->n_tools; pi++) {
            fputs(pi == 0 ? "<tool_response>\n" : "\n<tool_response>\n", stdout);
            if (ev->tools[pi].resp) {
                fputs(ev->tools[pi].resp, stdout);
                size_t rlen = strlen(ev->tools[pi].resp);
                if (rlen == 0 || ev->tools[pi].resp[rlen - 1] != '\n') fputc('\n', stdout);
            }
            fputs("</tool_response>", stdout);
        }
        fputs("<|im_end|>\n", stdout);
        if (ui->think) fputs("<|im_start|>assistant\n\033[2m<think>\n", stdout);
        else fputs("<|im_start|>assistant\n<think>\n\n</think>\n\n", stdout);
    } else {
        for (int pi = 0; pi < ev->n_tools; pi++) {
            fputs(pi == 0 ? "<|im_end|>\n<|im_start|>tool\n<tool_response>\n"
                          : "<|im_start|>tool\n<tool_response>\n", stdout);
            if (ev->tools[pi].resp) {
                fputs(ev->tools[pi].resp, stdout);
                size_t rlen = strlen(ev->tools[pi].resp);
                if (rlen == 0 || ev->tools[pi].resp[rlen - 1] != '\n') fputc('\n', stdout);
            }
            fputs("</tool_response><|im_end|>\n", stdout);
        }
        if (ui->think) fputs("<|im_start|>assistant\n\033[2m<think>", stdout);
        else fputs("<|im_start|>assistant\n<think></think>", stdout);
    }
    fflush(stdout);
}

static void ui_handle_event(chat_ui_turn_state *ui, const chat_ev_node *ev) {
    chat_renderer *r = &ui->cs->r;
    chat_log *log = &ui->cs->log;
    switch (ev->type) {
    case CEV_PP_PROGRESS:
        ui->ui_ctx_pos = ev->ctx_pos;
        ui->lf.type = FOOTER_PP;
        ui->lf.u.pp.cur = ev->a;
        ui->lf.u.pp.total = ev->b;
        ui->lf.u.pp.t0 = ev->d0;
        ui->lf.u.pp.ctx_pos = ev->ctx_pos;
        ui->lf.u.pp.max_ctx = ui->ctx;
        ui->lf.u.pp.drawn = 1;
        live_footer_render(&ui->lf, &r->st);
        break;
    case CEV_GEN_BEGIN: {
        ui->pp_toks = ev->a;
        ui->ui_ctx_pos = ev->ctx_pos;
        ui->t0 = ev->d0;
        ui->t1 = ev->d1;
        double pp_speed0 = (ui->t1 > ui->t0) ? (ui->pp_toks / (ui->t1 - ui->t0)) : 0.0;
        int init_think = (ui->fmt->style == LFM_CHAT_GEMMA4) ? 0 : ui->think;
        streamer_init(&r->st, stdout, ui->tty, init_think, ui->raw, ui->pp_toks, pp_speed0,
                      ui->ctx, ui_get_pos, &ui->ui_ctx_pos, ui->t1);
        streamer_set_think_tags(&r->st, ui->fmt->think_open, ui->fmt->think_close);
        r->st.disp_mode = r->mode;
        r->st.lt = &r->lines;
        r->st.conv_lines = r->conv_lines;
        r->st.on_think_finish_cb = on_log_think_finish;
        r->st.think_finish_user = log;
        if (ui->tty && !ui->raw) {
            r->st.on_text_cb = on_log_text_append;
            r->st.text_user = log;
        }
        ui->in_gen_phase = 1;
        ui->n_pending_tools = 0;
        ui->lf.type = FOOTER_GEN;
        memset(&ui->lf.u.gen, 0, sizeof ui->lf.u.gen);
        ui->lf.u.gen.pp_toks = ui->pp_toks;
        ui->lf.u.gen.pp_speed = pp_speed0;
        ui->lf.u.gen.t_start = ui->t1;
        ui->lf.u.gen.ctx_pos = ui->ui_ctx_pos;
        ui->lf.u.gen.max_ctx = ui->ctx;
        break;
    }
    case CEV_THINK_FORCE_CLOSE:
        if (ui->in_gen_phase) streamer_finish_think(&r->st);
        break;
    case CEV_TOKEN_TEXT:
        if (!ui->in_gen_phase) break;
        ui->ui_ctx_pos = ev->ctx_pos;
        ui->lf.type = FOOTER_GEN;
        ui->lf.u.gen.gen = ev->a + 1;
        ui->lf.u.gen.spec_draft = ev->spec_draft;
        ui->lf.u.gen.spec_accept = ev->spec_accept;
        ui->lf.u.gen.mtp_draft = ev->mtp_draft;
        ui->lf.u.gen.mtp_accept = ev->mtp_accept;
        ui->lf.u.gen.ctx_pos = ev->ctx_pos;
        r->st.gen = ev->a;
        r->st.spec_draft = ev->spec_draft;
        r->st.spec_accept = ev->spec_accept;
        r->st.mtp_draft = ev->mtp_draft;
        r->st.mtp_accept = ev->mtp_accept;
        chat_emit_token_text(&r->st, log, ev->text, ev->text_len, ev->b, ev->c);
        if (!ev->b && !(ui->n_pending_tools > 0 && is_all_whitespace(ev->text, ev->text_len))) {
            ui->lf.u.gen.on_cur_line = 0;
        }
        if (ui->tty) {
            double tn = now();
            if (ev->a == 0 || tn - r->st.t_last_stat >= 0.08) {
                live_footer_render(&ui->lf, &r->st);
            }
        }
        break;
    case CEV_STATS_TICK:
        if (!ui->in_gen_phase) break;
        ui->ui_ctx_pos = ev->ctx_pos;
        if (ui->lf.type == FOOTER_GEN) {
            ui->lf.u.gen.gen = ev->a;
            ui->lf.u.gen.spec_draft = ev->spec_draft;
            ui->lf.u.gen.spec_accept = ev->spec_accept;
            ui->lf.u.gen.mtp_draft = ev->mtp_draft;
            ui->lf.u.gen.mtp_accept = ev->mtp_accept;
            ui->lf.u.gen.ctx_pos = ev->ctx_pos;
        }
        r->st.gen = ev->a;
        r->st.spec_draft = ev->spec_draft;
        r->st.spec_accept = ev->spec_accept;
        r->st.mtp_draft = ev->mtp_draft;
        r->st.mtp_accept = ev->mtp_accept;
        break;
    case CEV_TOOL_START: {
        if (!ui->in_gen_phase) break;
        ui->in_tool_call = 1;
        r->st.gen = ev->a;
        if (ev->b == 1 && ev->text2 && ev->text2_len > 0 && !r->st.in_think) {
            if (!(r->st.just_finished_think && is_all_whitespace(ev->text2, ev->text2_len))) {
                if (!r->st.on_text_cb) log_add_text(log, ev->text2, ev->text2_len);
                streamer_write(&r->st, ev->text2, ev->text2_len);
            }
        }
        if (r->st.in_think) {
            if (r->st.raw || !ui->tty) {
                fprintf(stdout, "%s\033[0m\n", ui->fmt->think_close);
                fflush(stdout);
            }
            streamer_finish_think(&r->st);
        }
        streamer_on_tool_call_start(&r->st);
        chat_block *tb = log_add_tool(log, 1);
        if (!r->st.raw && ui->tty) {
            ui->lf.u.gen.on_cur_line = 1;
            if (tb) {
                tool_renderer_init(&tb->u.tool.tr, &r->st);
                tb->u.tool.tr.in_flight = 1;
                if (ev->text && ev->text_len > 0) {
                    tool_renderer_update_stream(&tb->u.tool.tr, ev->text);
                }
                if (ui->lf.type == FOOTER_GEN) {
                    live_footer_render(&ui->lf, &r->st);
                }
            }
        } else {
            ui_emit_raw_tool_chunk(ui, ev->text, ev->text_len);
        }
        break;
    }
    case CEV_TOOL_STREAM: {
        if (!ui->in_gen_phase) break;
        chat_block *tb = chat_log_active_tool(log);
        if (!r->st.raw && ui->tty) {
            if (tb && ev->text) {
                tool_renderer_update_stream(&tb->u.tool.tr, ev->text);
                if (ui->lf.type == FOOTER_GEN) {
                    live_footer_render(&ui->lf, &r->st);
                }
            }
        } else {
            ui_emit_raw_tool_chunk(ui, ev->text2, ev->text2_len);
        }
        break;
    }
    case CEV_TOOL_DONE: {
        if (!ui->in_gen_phase) break;
        ui->in_tool_call = 0;
        chat_block *tb = chat_log_active_tool(log);
        if (ev->a && tb) {
            tool_call_copy(&tb->u.tool.tc, &ev->tc);
            tool_call_copy(&tb->u.tool.tr.tc, &ev->tc);
            if (!r->st.raw && ui->tty) {
                int tlines = tool_renderer_render(&tb->u.tool.tr);
                r->st.total_lines += tlines;
                r->st.conv_lines += tlines;
                for (int k = 0; k < tlines; k++) {
                    line_tracker_push(&r->lines, r->cols > 4 ? r->cols / 2 : 40);
                }
                tb->u.tool.tr.rendered_lines = 0;
                if (ui->lf.type == FOOTER_GEN) {
                    live_footer_render(&ui->lf, &r->st);
                }
            }
            ui->n_pending_tools++;
        } else {
            if (tb && !r->st.raw && ui->tty) {
                tool_renderer_finish(&tb->u.tool.tr);
            }
            if (tb && log->n_blocks > 0) {
                chat_block_free(&log->blocks[--log->n_blocks]);
            }
        }
        break;
    }
    case CEV_TOOL_PREFILL_BEGIN: {
        if (!ui->in_gen_phase) break;
        int matched = 0;
        for (int i = log->n_blocks - 1; i >= ui->turn_block0 && matched < ev->n_tools; i--) {
            if (log->blocks[i].type == BLK_TOOL && log->blocks[i].u.tool.in_flight) {
                int pi = ev->n_tools - 1 - matched;
                tool_call_copy(&log->blocks[i].u.tool.tc, &ev->tools[pi].tc);
                tool_call_copy(&log->blocks[i].u.tool.tr.tc, &ev->tools[pi].tc);
                free(log->blocks[i].u.tool.resp);
                log->blocks[i].u.tool.resp = ev->tools[pi].resp ? strdup(ev->tools[pi].resp) : NULL;
                log->blocks[i].u.tool.in_flight = 0;
                matched++;
            }
        }
        ui->n_pending_tools = 0;
        ui->lf.type = FOOTER_PP;
        memset(&ui->lf.u.pp, 0, sizeof ui->lf.u.pp);
        if (ui->tty && !ui->raw) {
            chat_renderer_redraw(ui->cs, ui);
        } else if (r->st.raw || !ui->tty) {
            ui_emit_raw_tool_responses(ui, ev);
        }
        break;
    }
    case CEV_TOOL_PREFILL_END:
        if (!ui->in_gen_phase) break;
        ui->ui_ctx_pos = ev->ctx_pos;
        ui->lf.type = FOOTER_GEN;
        ui->lf.u.gen.on_cur_line = 0;
        ui->lf.u.gen.pp_toks = ev->b;
        ui->lf.u.gen.pp_speed = ev->d0;
        ui->lf.u.gen.ctx_pos = ev->ctx_pos;
        streamer_on_tool_call_end(&r->st, ev->a, ev->b, ev->d0);
        break;
    case CEV_TURN_DONE:
        ui->worker_done = 1;
        break;
    }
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
    lfm_engine_set_kv_f16(e, o->kv_f16);
    if (o->gpu >= 0) lfm_engine_set_gpu(e, o->gpu);
    lfm_session *s = e ? lfm_session_new(e, ctx) : NULL;
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!s || !lg) { fprintf(stderr, "out of memory\n"); return 1; }
    int mtp_on = o->mtp;
    if (init_mtp_for_session(m, s, o, &mtp_on, o->mtp_explicit) < 0) {
        free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
        return 1;
    }
    char mm_buf[1024] = { 0 };
    const char *mm_path = resolve_mmproj(o, mm_buf, sizeof mm_buf);
    lfm_vision *vis = mm_path ? lfm_vision_open(mm_path, o->threads) : NULL;
    if (mm_path && !vis && o->mmproj) fprintf(stderr, "warning: failed to load mmproj '%s'\n", mm_path);
    if (vis) lfm_vision_set_max_size(vis, o->image_max_size);
    g_chat_has_vision = (vis != NULL);
    staged_img_t staged_imgs[16];
    int n_staged = 0;
    for (int ii = 0; ii < o->n_images; ii++) {
        char imsg[256];
        if (stage_image_file(vis, o->images[ii], staged_imgs, &n_staged, imsg, sizeof imsg, NULL) != 0)
            fprintf(stderr, "%s\n", imsg);
    }
    lfm_sampler sp;
    lfm_sampler_init(&sp, temp, o->topk, o->topp, o->minp, o->repeat_penalty, o->penalty_last_n, o->seed);

    int tty = isatty(STDIN_FILENO);
    make_nonblock_pipe(g_sig_pipe);
    struct sigaction sa = { 0 }; sa.sa_handler = on_sigint; sigaction(SIGINT, &sa, NULL);
    lfm_session_set_abort(s, &g_stop);

    chat_state cs;
    memset(&cs, 0, sizeof cs);
    cs.r.mode = DISPLAY_MODE_STANDARD;
    if (o->display) {
        display_mode_parse(o->display, &cs.r.mode);
    }
    cs.r.tty = tty;
    cs.r.raw = raw;
    cs.r.think = think;
    cs.ngram = o->ngram;
    cs.mtp = mtp_on;
    cs.r.ngram = cs.ngram;
    cs.r.mtp = cs.mtp;
    cs.r.is_light = streamer_detect_light_theme();
    cs.r.sync_output = tty ? streamer_detect_sync_output() : 0;
    cs.r.cols = streamer_get_terminal_cols();
    g_chat_ctx = &cs;
    atexit(chat_term_restore);

    typedef struct {
        lfm_ckpt *ck;
        int tok_hist_len;
    } chat_ckpt_entry;
    chat_ckpt_entry *history = NULL;
    int n_hist = 0, cap_hist = 0;

    int max_draft = o->ngram_draft > 0 ? o->ngram_draft : 6;
    if (max_draft > 15) max_draft = 15;
    int ngram = o->ngram_n > 0 ? o->ngram_n : 5;
    int max_mtp = mtp_on ? (o->mtp_draft > 0 ? o->mtp_draft : lfm_mtp_default_draft(m)) : 0;
    if (max_mtp > 15) max_mtp = 15;
    int max_verify = max_draft > max_mtp ? max_draft : max_mtp;
    size_t conv_bytes = 0;
    float *spec_lg = NULL;
    float *conv_snaps = NULL;
    int spec_alloc_slots = 0;
    if (cs.ngram || cs.mtp) {
        ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
    }

    lfm_chat_fmt fmt;
    tools_get_chat_fmt(model_chat_style(m), &fmt);
    cs.r.fmt = &fmt;

    int32_t bos = lfm_tok_add_bos(tk) ? lfm_tok_bos(tk) : -1;
    if (bos >= 0) {
        lfm_sampler_accept(&sp, bos);
        chat_push_token(&cs, bos);
        lfm_forward(s, &bos, 1, NULL);
    }
    int has_tools = (o->tools && !strcmp(o->tools, "read"));
    cs.r.has_tools = has_tools;
    if ((fmt.think_sys_marker && think) || has_tools || (o->system && *o->system)) {
        char sys_open[32];
        snprintf(sys_open, sizeof sys_open, fmt.turn_open_fmt, "system");
        feed_text(s, tk, sys_open, NULL, &sp, &cs);
        if (fmt.think_sys_marker && think) {
            feed_text(s, tk, fmt.think_sys_marker, NULL, &sp, &cs);
        }
        if (o->system && *o->system && fmt.style == LFM_CHAT_GEMMA4) {
            feed_text(s, tk, o->system, NULL, &sp, &cs);
        }
        if (has_tools) {
            feed_text(s, tk, tools_read_schema_for_style(fmt.style), NULL, &sp, &cs);
            if (fmt.style != LFM_CHAT_GEMMA4) feed_text(s, tk, "\n", NULL, &sp, &cs);
        }
        if (o->system && *o->system && fmt.style != LFM_CHAT_GEMMA4) {
            feed_text(s, tk, o->system, NULL, &sp, &cs);
        }
        feed_text(s, tk, fmt.turn_close, NULL, &sp, &cs);
    }
    lfm_ckpt *base_ckpt = lfm_ckpt_save(s);
    lfm_sampler base_sp = sp;
    int base_hist_len = cs.tok_hist_len;

    if (tty) {
        snprintf(cs.r.banner_prefix, sizeof cs.r.banner_prefix,
                 "lfmolith chat [%s, %d threads, ctx %d, temp %g, top-p %g, top-k %d, repeat-pen %g",
                 lfm_engine_kernel(e), lfm_engine_threads(e), ctx, temp, o->topp, o->topk, o->repeat_penalty);
        chat_print_banner(&cs.r, cs.r.cols);
        fflush(stdout);
        cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, cs.r.cols);
    }

    int32_t tc_start_tok = -1, tc_end_tok = -1, tc_yield_tok = -1;
    if (has_tools) {
        if (lfm_tok_encode(tk, fmt.tool_open, (int)strlen(fmt.tool_open), 1, &tc_start_tok, 1) != 1) tc_start_tok = -1;
        if (lfm_tok_encode(tk, fmt.tool_close, (int)strlen(fmt.tool_close), 1, &tc_end_tok, 1) != 1) tc_end_tok = -1;
        if (fmt.tool_resp_yield &&
            lfm_tok_encode(tk, fmt.tool_resp_yield, (int)strlen(fmt.tool_resp_yield), 1, &tc_yield_tok, 1) != 1) {
            tc_yield_tok = -1;
        }
    }

    char hist_path[1024] = { 0 };
    const char *home = getenv("HOME");
    if (tty && home && *home) {
        snprintf(hist_path, sizeof hist_path, "%s/.lfmolith_history", home);
        read_history(hist_path);
    }
    if (tty) {
        rl_initialize();
        rl_attempted_completion_function = chat_completion;
        rl_event_hook = check_sigint;
        rl_bind_key(15, on_ctrl_o); /* Ctrl-O (0x0F) cycles display mode */
        if (vis) {
            rl_variable_bind("bind-tty-special-chars", "off");
            rl_bind_key(22, on_ctrl_v); /* Ctrl-V (0x16) pastes image via /image clipboard */
            rl_bind_keyseq("\033[118;5u", on_ctrl_v); /* Kitty keyboard protocol Ctrl-V */
        }
    }

    for (;;) {
        g_stop = 0;
        drain_pipe_fd(g_sig_pipe[0]);
        char *line = NULL;
        if (tty) {
            if (n_staged > 0) {
                for (int ii = 0; ii < n_staged; ii++) {
                    fprintf(stderr, "\033[2m[image %d: %s (%dx%d -> %dx%d -> %d tokens)]\033[0m\n",
                            ii + 1, staged_imgs[ii].label, staged_imgs[ii].w, staged_imgs[ii].h,
                            staged_imgs[ii].dw, staged_imgs[ii].dh, staged_imgs[ii].n_vis);
                }
            }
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
        int term_cols = streamer_get_terminal_cols();
        if (term_cols < 10) term_cols = 80;
        cs.r.cols = term_cols;
        if (line[0] == 0) {
            if (tty) {
                line_tracker_push(&cs.r.lines, 2);
                cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
            }
            free(line);
            continue;
        }
        if (tty) add_history(line);

        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) { free(line); break; }

        int lines_count_pre = cs.r.lines.count;
        int conv_lines_pre = cs.r.conv_lines;
        if (tty) {
            line_tracker_add_text(&cs.r.lines, line, 2, term_cols);
            cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
        }

        if (!strcmp(line, "/display") || !strncmp(line, "/display ", 9)) {
            if (!strcmp(line, "/display") || !strcmp(line, "/display next") || !strcmp(line, "/display cycle")) {
                cs.r.mode = (cs.r.mode + 1) % DISPLAY_MODE_COUNT;
            } else {
                const char *arg = line + 9;
                while (*arg == ' ') arg++;
                if (!strcmp(arg, "compact")) cs.r.mode = DISPLAY_MODE_COMPACT;
                else if (!strcmp(arg, "standard")) cs.r.mode = DISPLAY_MODE_STANDARD;
                else if (!strcmp(arg, "full")) cs.r.mode = DISPLAY_MODE_FULL;
                else {
                    if (tty) {
                        char ebuf[160];
                        snprintf(ebuf, sizeof ebuf, "[unknown display mode '%s'; use compact, standard, or full]", arg);
                        chat_emit_notice(&cs, ebuf, 0, 1);
                    }
                    free(line);
                    continue;
                }
            }
            free(line);
            cs.r.show_mode_msg = 1;
            chat_renderer_redraw(&cs, NULL);
            continue;
        }
        if (!strcmp(line, "/lines")) {
            free(line);
            if (tty) {
                char lbuf[96];
                snprintf(lbuf, sizeof lbuf, "[conversation lines: %d]", cs.r.conv_lines);
                chat_emit_notice(&cs, lbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/reset") || !strcmp(line, "/clear")) {
            free(line);
            clear_staged_images(staged_imgs, &n_staged);
            while (n_hist > 0) lfm_ckpt_free(history[--n_hist].ck);
            chat_log_clear(&cs.log);
            cs.tok_hist_len = base_hist_len;
            lfm_ckpt_restore(s, base_ckpt);
            sp = base_sp;
            if (tty) {
                cs.r.show_mode_msg = 0;
                chat_renderer_redraw(&cs, NULL);
                char rbuf[96];
                snprintf(rbuf, sizeof rbuf, "[reset to pos %d]", lfm_session_pos(s));
                chat_emit_notice(&cs, rbuf, 0, 1);
            } else {
                cs.r.conv_lines = 0;
            }
            continue;
        }
        if (!strcmp(line, "/undo")) {
            free(line);
            if (n_hist > 0) {
                n_hist--;
                lfm_ckpt *ck = history[n_hist].ck;
                if (cs.log.n_turns > 0) {
                    chat_log_truncate(&cs.log, cs.log.turn_starts[--cs.log.n_turns]);
                }
                cs.tok_hist_len = history[n_hist].tok_hist_len;
                lfm_ckpt_restore(s, ck);
                lfm_ckpt_free(ck);
                lfm_sampler_reset(&sp);
                if (tty) {
                    cs.r.show_mode_msg = 0;
                    chat_renderer_redraw(&cs, NULL);
                    char ubuf[96];
                    snprintf(ubuf, sizeof ubuf, "[rewound to pos %d | lines %d]", lfm_session_pos(s), cs.r.conv_lines);
                    chat_emit_notice(&cs, ubuf, 0, 1);
                }
            } else if (tty) {
                chat_emit_notice(&cs, "[nothing to undo]", 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/think")) {
            free(line);
            think = !think;
            cs.r.think = think;
            if (tty) {
                char tbuf[64];
                snprintf(tbuf, sizeof tbuf, "[thinking %s]", think ? "on" : "off");
                chat_emit_notice(&cs, tbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/raw")) {
            free(line);
            raw = !raw;
            cs.r.raw = raw;
            if (tty) {
                char rbuf[64];
                snprintf(rbuf, sizeof rbuf, "[raw output %s]", raw ? "on" : "off");
                chat_emit_notice(&cs, rbuf, 0, 1);
            }
            continue;
        }
        if (!strncmp(line, "/raw ", 5)) {
            int val = parse_bool(line + 5);
            free(line);
            raw = val;
            cs.r.raw = raw;
            if (tty) {
                char rbuf[64];
                snprintf(rbuf, sizeof rbuf, "[raw output %s]", raw ? "on" : "off");
                chat_emit_notice(&cs, rbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/spec") || !strncmp(line, "/spec ", 6)) {
            int val = !strcmp(line, "/spec") ? !(cs.ngram || cs.mtp) : parse_bool(line + 6);
            free(line);
            cs.ngram = val;
            cs.r.ngram = val;
            if (val) {
                int req = 1;
                if (init_mtp_for_session(m, s, o, &req, 0) >= 0) {
                    cs.mtp = req;
                    cs.r.mtp = req;
                    if (cs.mtp) {
                        max_mtp = o->mtp_draft > 0 ? o->mtp_draft : lfm_mtp_default_draft(m);
                        if (max_mtp > 15) max_mtp = 15;
                        if (max_mtp > max_verify) max_verify = max_mtp;
                    }
                }
                ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
            } else {
                lfm_session_set_mtp(s, 0);
                cs.mtp = 0;
                cs.r.mtp = 0;
            }
            if (tty) {
                char sbuf[96];
                snprintf(sbuf, sizeof sbuf, "[speculative decoding: ngram %s, mtp %s]",
                         cs.ngram ? "on" : "off", cs.mtp ? "on" : "off");
                chat_emit_notice(&cs, sbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/ngram") || !strncmp(line, "/ngram ", 7)) {
            int val = !strcmp(line, "/ngram") ? !cs.ngram : parse_bool(line + 7);
            free(line);
            cs.ngram = val;
            cs.r.ngram = val;
            if (cs.ngram)
                ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
            if (tty) {
                char sbuf[64];
                snprintf(sbuf, sizeof sbuf, "[ngram speculative decoding %s]", cs.ngram ? "on" : "off");
                chat_emit_notice(&cs, sbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/mtp") || !strncmp(line, "/mtp ", 5)) {
            int val = !strcmp(line, "/mtp") ? !cs.mtp : parse_bool(line + 5);
            free(line);
            if (val) {
                int req = 1;
                init_mtp_for_session(m, s, o, &req, 1);
                cs.mtp = req;
                cs.r.mtp = req;
                if (cs.mtp) {
                    max_mtp = o->mtp_draft > 0 ? o->mtp_draft : lfm_mtp_default_draft(m);
                    if (max_mtp > 15) max_mtp = 15;
                    if (max_mtp > max_verify) max_verify = max_mtp;
                    ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
                }
            } else {
                lfm_session_set_mtp(s, 0);
                cs.mtp = 0;
                cs.r.mtp = 0;
            }
            if (tty) {
                char sbuf[96];
                snprintf(sbuf, sizeof sbuf, "[MTP speculative decoding %s]", cs.mtp ? "on" : "off");
                chat_emit_notice(&cs, sbuf, 0, 1);
            }
            continue;
        }
        if (!strcmp(line, "/image") || !strncmp(line, "/image ", 7)) {
            const char *arg = (!strcmp(line, "/image")) ? "" : line + 7;
            while (*arg == ' ') arg++;
            char ibuf[1280] = { 0 };
            lfm_image preview = { 0 };
            int show_preview = 0;
            if (!*arg || !strcmp(arg, "list")) {
                if (!vis) {
                    snprintf(ibuf, sizeof ibuf, "[this model does not support images (no mmproj loaded)]");
                } else if (n_staged == 0) {
                    snprintf(ibuf, sizeof ibuf, "[no images staged; usage: /image <path|clipboard>]");
                } else {
                    snprintf(ibuf, sizeof ibuf, "[%d staged image(s); use /image clear to remove]", n_staged);
                }
            } else if (!strcmp(arg, "clear")) {
                clear_staged_images(staged_imgs, &n_staged);
                snprintf(ibuf, sizeof ibuf, "[staged images cleared]");
            } else if (!strcmp(arg, "clipboard")) {
                if (stage_image_clipboard(vis, staged_imgs, &n_staged, ibuf, sizeof ibuf, tty ? &preview : NULL) == 0)
                    show_preview = tty;
            } else {
                if (stage_image_file(vis, arg, staged_imgs, &n_staged, ibuf, sizeof ibuf, tty ? &preview : NULL) == 0)
                    show_preview = tty;
            }
            free(line);
            if (tty && *ibuf) {
                chat_emit_notice(&cs, ibuf, 0, 1);
                if (show_preview) {
                    int img_rows = term_show_image(&preview, term_cols);
                    for (int r = 0; r < img_rows; r++) line_tracker_push(&cs.r.lines, 1);
                }
                cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
            }
            lfm_image_free(&preview);
            continue;
        }
        if (!strcmp(line, "/help")) {
            free(line);
            if (tty) {
                const char *hmsg =
                    "REPL Commands:\n"
                    "  /reset, /clear       Clear conversation history back to system prompt\n"
                    "  /undo                Rewind last turn (exact conv + KV checkpoint restore)\n"
                    "  /display [mode]      Set/cycle display mode (compact, standard, full) [Ctrl-O]\n"
                    "  /lines               Show line count of rendered conversation\n"
                    "  /think [on|off]      Toggle or set <think> reasoning mode\n"
                    "  /spec [on|off]       Toggle all speculative decoding (/ngram and /mtp)\n"
                    "  /ngram [on|off]      Toggle prompt-lookup n-gram speculative decoding\n"
                    "  /mtp [on|off]        Toggle Multi-Token Prediction speculative decoding\n"
                    "  /raw [on|off]        Toggle raw tool calling / thinking output\n"
                    "  /image <path|clipboard|list|clear> Stage image(s) for next message [Ctrl-V]\n"
                    "  /help                Show REPL commands\n"
                    "  /exit, /quit         Exit REPL (Ctrl+C interrupts current generation)";
                chat_emit_notice(&cs, hmsg, 0, 1);
            }
            continue;
        }

        int turn_start_idx = cs.log.n_blocks;
        log_add_user(&cs.log, line);

        lfm_ckpt *turn_ck = lfm_ckpt_save(s);

        int ev_pipe[2] = { -1, -1 };
        if (make_nonblock_pipe(ev_pipe) != 0) {
            free(line);
            chat_log_truncate(&cs.log, turn_start_idx);
            lfm_ckpt_free(turn_ck);
            fprintf(stderr, "error: pipe allocation failed\n");
            break;
        }
        chat_ev_q evq;
        chat_ev_q_init(&evq, ev_pipe[1]);

        volatile sig_atomic_t turn_abort = 0;
        chat_ui_turn_state ui;
        memset(&ui, 0, sizeof ui);
        ui.cs = &cs;
        ui.fmt = &fmt;
        ui.tty = tty;
        ui.raw = raw;
        ui.think = think;
        ui.ctx = ctx;
        ui.turn_block0 = cs.log.n_blocks;
        ui.lf.type = FOOTER_PP;
        ui.ui_ctx_pos = lfm_session_pos(s);
        cs.r.st.out = stdout;
        cs.r.st.tty = tty;
        cs.r.st.raw = raw;
        cs.r.st.disp_mode = cs.r.mode;
        cs.r.st.cols = cs.r.cols;
        cs.r.st.is_light = cs.r.is_light;
        cs.r.st.sync_output = cs.r.sync_output;

        if (tty) { fputs("\r\n\033[A\r", stdout); fflush(stdout); }
        if (tty) chat_term_enter_raw();

        chat_turn_worker_args wargs;
        memset(&wargs, 0, sizeof wargs);
        wargs.m = m;
        wargs.s = s;
        wargs.tk = tk;
        wargs.vis = vis;
        wargs.sp = &sp;
        wargs.lg = lg;
        wargs.spec_lg = spec_lg;
        wargs.conv_snaps = conv_snaps;
        wargs.conv_bytes = conv_bytes;
        wargs.cs = &cs;
        wargs.fmt = &fmt;
        wargs.ctx = ctx;
        wargs.think = think;
        wargs.tty = tty;
        wargs.has_tools = has_tools;
        wargs.tc_start_tok = tc_start_tok;
        wargs.tc_end_tok = tc_end_tok;
        wargs.tc_yield_tok = tc_yield_tok;
        wargs.ngram_on = cs.ngram;
        wargs.mtp_on = cs.mtp;
        wargs.ngram = ngram;
        wargs.max_draft = max_draft;
        wargs.max_mtp = max_mtp;
        wargs.mtp_p_min = o->mtp_p_min >= 0.0f ? o->mtp_p_min : (max_mtp > 1 ? 0.5f : 0.0f);
        wargs.line = line;
        wargs.staged_imgs = staged_imgs;
        wargs.n_staged = &n_staged;
        wargs.turn_ck = turn_ck;
        wargs.pre_turn_sp = sp;
        wargs.pre_turn_hist_len = cs.tok_hist_len;
        wargs.abort_flag = &turn_abort;
        wargs.q = &evq;

        pthread_t worker_thr;
        int thr_err = pthread_create(&worker_thr, NULL, chat_worker_fn, &wargs);
        if (thr_err != 0) {
            if (tty) chat_term_restore();
            chat_ev_q_destroy(&evq);
            close(ev_pipe[0]); close(ev_pipe[1]);
            free(line);
            chat_log_truncate(&cs.log, turn_start_idx);
            lfm_ckpt_free(turn_ck);
            fprintf(stderr, "error: pthread_create failed (%d)\n", thr_err);
            break;
        }

        int ui_interrupted = 0;
        int tty_in_closed = 0;
        while (!ui.worker_done) {
            struct pollfd pfds[3];
            int nfds = 0;
            int idx_ev = nfds++;
            pfds[idx_ev].fd = ev_pipe[0];
            pfds[idx_ev].events = POLLIN;
            pfds[idx_ev].revents = 0;

            int idx_sig = -1;
            if (!ui_interrupted && g_sig_pipe[0] >= 0) {
                idx_sig = nfds++;
                pfds[idx_sig].fd = g_sig_pipe[0];
                pfds[idx_sig].events = POLLIN;
                pfds[idx_sig].revents = 0;
            }
            int idx_in = -1;
            if (tty && !ui_interrupted && !tty_in_closed) {
                idx_in = nfds++;
                pfds[idx_in].fd = STDIN_FILENO;
                pfds[idx_in].events = POLLIN;
                pfds[idx_in].revents = 0;
            }

            int prc = poll(pfds, (nfds_t)nfds, 50);
            if (prc < 0 && errno == EINTR) {
                /* Wait-free check of g_stop below handles SIGINT immediately */
            }

            int got_interrupt = (g_stop != 0);
            if (idx_sig >= 0 && (pfds[idx_sig].revents & POLLIN)) {
                drain_pipe_fd(g_sig_pipe[0]);
                got_interrupt = 1;
            }
            int n_toggle = 0;
            if (idx_in >= 0) {
                if (pfds[idx_in].revents & POLLIN) {
                    unsigned char ch = 0;
                    ssize_t nr;
                    while ((nr = read(STDIN_FILENO, &ch, 1)) > 0) {
                        if (ch == 3) { /* Ctrl-C byte */
                            got_interrupt = 1;
                            g_stop = 1;
                        } else if (ch == 15) { /* Ctrl-O byte */
                            n_toggle++;
                        }
                    }
                    if (nr == 0) tty_in_closed = 1;
                }
                if (pfds[idx_in].revents & (POLLERR | POLLHUP | POLLNVAL)) {
                    tty_in_closed = 1;
                }
            }

            if (got_interrupt && !ui_interrupted) {
                turn_abort = 1;
                ui_interrupted = 1;
                if (ui.in_gen_phase) {
                    chat_block *ab = (!cs.r.st.raw && tty && ui.in_tool_call) ? chat_log_active_tool(&cs.log) : NULL;
                    if (ab && ab->u.tool.tr.in_flight) {
                        tool_renderer_finish(&ab->u.tool.tr);
                        ab->u.tool.in_flight = 0;
                    }
                    streamer_finish(&cs.r.st);
                    if (tty) chat_term_restore();
                    if (tty) chat_emit_notice(&cs, "[interrupted]", 0, 1);
                } else {
                    if (tty) chat_term_restore();
                    if (tty) {
                        fputs("\0337\r\n\033[2K\0338", stdout);
                        fflush(stdout);
                        chat_emit_notice(&cs, "[interrupted]", 0, 1);
                    }
                }
                continue;
            }

            if (pfds[idx_ev].revents & (POLLIN | POLLHUP)) {
                drain_pipe_fd(ev_pipe[0]);
                chat_ev_node *batch = chat_ev_q_pop_all(&evq);
                while (batch) {
                    chat_ev_node *nxt = batch->next;
                    if (!ui_interrupted || batch->type == CEV_TURN_DONE) {
                        ui_handle_event(&ui, batch);
                    }
                    chat_ev_node_free(batch);
                    batch = nxt;
                }
            }

            if (!ui_interrupted && tty) {
                int cur_cols = streamer_get_terminal_cols();
                int resized = (!raw && cur_cols >= 10 && cur_cols != cs.r.cols);
                if (!ui.in_gen_phase) {
                    if (n_toggle > 0) {
                        for (int k = 0; k < n_toggle; k++) cs.r.mode = (cs.r.mode + 1) % DISPLAY_MODE_COUNT;
                        cs.r.st.disp_mode = cs.r.mode;
                        live_footer_render(&ui.lf, &cs.r.st);
                    }
                } else if (!raw && (n_toggle > 0 || resized)) {
                    for (int k = 0; k < n_toggle; k++) cs.r.mode = (cs.r.mode + 1) % DISPLAY_MODE_COUNT;
                    cs.r.st.disp_mode = cs.r.mode;
                    chat_renderer_redraw(&cs, &ui);
                } else if (ui.lf.type == FOOTER_GEN) {
                    double tn = now();
                    if (tn - cs.r.st.t_last_stat >= 0.08) {
                        live_footer_render(&ui.lf, &cs.r.st);
                    }
                }
            }
        }

        pthread_join(worker_thr, NULL);
        lfm_session_set_abort(s, &g_stop);
        chat_ev_q_destroy(&evq);
        close(ev_pipe[0]);
        close(ev_pipe[1]);
        if (tty) chat_term_restore();

        if (wargs.outcome == TURN_OUTCOME_ABORTED_PREFILL || wargs.outcome == TURN_OUTCOME_ERR_PREFILL) {
            if (!ui_interrupted && tty) fputs("\0337\r\n\033[2K\0338", stdout);
            if (wargs.outcome == TURN_OUTCOME_ERR_PREFILL) {
                char ebuf[128];
                snprintf(ebuf, sizeof ebuf, "[context overflow or error (%d); use /reset or /undo]", wargs.err_rc);
                chat_emit_notice(&cs, ebuf, 0, tty);
                if (!tty) {
                    chat_log_truncate(&cs.log, turn_start_idx);
                    cs.r.lines.count = lines_count_pre;
                    cs.r.conv_lines = conv_lines_pre;
                }
            } else {
                if (tty) cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, term_cols);
                else {
                    chat_log_truncate(&cs.log, turn_start_idx);
                    cs.r.lines.count = lines_count_pre;
                    cs.r.conv_lines = conv_lines_pre;
                }
            }
            if (wargs.outcome == TURN_OUTCOME_ABORTED_PREFILL && g_stop && !tty) break;
            continue;
        }

        chat_log_push_turn(&cs.log, turn_start_idx);
        LFM_DA_RESERVE(history, cap_hist, n_hist + 1);
        if (n_hist < cap_hist && history) {
            history[n_hist].tok_hist_len = wargs.pre_turn_hist_len;
            history[n_hist++].ck = wargs.turn_ck;
        } else {
            lfm_ckpt_free(wargs.turn_ck);
        }

        if (!ui_interrupted) {
            if (ui.in_gen_phase) streamer_finish(&cs.r.st);
            if (wargs.outcome == TURN_OUTCOME_ERR_TOOL_PREFILL && tty) {
                fputs("\0337\r\n\033[2K\0338", stdout);
                chat_emit_notice(&cs, "[context overflow during tool response]", 0, 1);
            } else if (wargs.outcome == TURN_OUTCOME_ABORTED_GEN && tty) {
                chat_emit_notice(&cs, "[interrupted]", 0, 1);
            } else if (wargs.outcome == TURN_OUTCOME_OK && !wargs.hit_eos && tty) {
                char smsg[96];
                snprintf(smsg, sizeof smsg, "[stopped: context full (%d)]", ctx);
                chat_emit_notice(&cs, smsg, 0, 1);
            }
        }

        if (ui.in_gen_phase) {
            int has_text = 0;
            for (int i = ui.turn_block0; i < cs.log.n_blocks; i++) {
                if (cs.log.blocks[i].type == BLK_TEXT && cs.log.blocks[i].u.text.len > 0) {
                    has_text = 1;
                    break;
                }
            }
            if (!has_text && cs.log.n_blocks > ui.turn_block0 &&
                cs.log.blocks[cs.log.n_blocks - 1].type == BLK_THINK) {
                chat_block *last_b = &cs.log.blocks[cs.log.n_blocks - 1];
                if (last_b->u.think.text && last_b->u.think.len > 0) {
                    char *txt = last_b->u.think.text;
                    int tlen = last_b->u.think.len;
                    int tcap = last_b->u.think.cap;
                    last_b->type = BLK_TEXT;
                    last_b->u.text.text = txt;
                    last_b->u.text.len = tlen;
                    last_b->u.text.cap = tcap;
                    if (tty && !raw && !ui_interrupted) {
                        cs.r.show_mode_msg = 0;
                        chat_renderer_redraw(&cs, NULL);
                        cs.r.st.conv_lines = cs.r.conv_lines;
                    }
                }
            }
        }

        double t2 = wargs.t2;
        int stat_pp_toks = (ui.in_gen_phase && cs.r.st.pp_toks > 0) ? cs.r.st.pp_toks : wargs.pp_toks;
        double stat_pp_speed = (ui.in_gen_phase && cs.r.st.pp_toks > 0)
                                   ? cs.r.st.pp_speed
                                   : ((wargs.t1 > wargs.t0) ? (wargs.pp_toks / (wargs.t1 - wargs.t0)) : 0.0);
        int final_gen = wargs.gen_toks;
        double tg_spd = final_gen > 0 ? final_gen / (t2 - wargs.t1) : 0.0;
        if (tty && (ui.in_gen_phase || final_gen > 0)) {
            char sbuf[256];
            streamer_format_footer(sbuf, sizeof sbuf, stat_pp_toks, stat_pp_speed,
                                   final_gen, tg_spd,
                                   wargs.spec_accept, wargs.spec_draft,
                                   wargs.mtp_accept, wargs.mtp_draft,
                                   wargs.final_ctx_pos, ctx);
            fprintf(stdout, "\033[2m%s\033[0m\n", sbuf);
            fflush(stdout);
            line_tracker_push(&cs.r.lines, utf8_visible_cols(sbuf, (int)strlen(sbuf)));
            log_add_stats(&cs.log, stat_pp_toks, stat_pp_speed, final_gen, tg_spd,
                          wargs.spec_draft, wargs.spec_accept,
                          wargs.mtp_draft, wargs.mtp_accept,
                          wargs.final_ctx_pos, ctx);
        }
        cs.r.conv_lines = line_tracker_phys_rows(&cs.r.lines, cs.r.cols);
        int term_rows = streamer_get_terminal_rows();
        if (term_rows > 1 && cs.r.conv_lines >= term_rows - 1) {
            cs.r.scrolled_viewport = 1;
        }
        if (g_stop && !tty) break;
    }

    chat_log_free(&cs.log);
    line_tracker_free(&cs.r.lines);
    g_chat_ctx = NULL;
    if (g_sig_pipe[0] >= 0) { close(g_sig_pipe[0]); g_sig_pipe[0] = -1; }
    if (g_sig_pipe[1] >= 0) { close(g_sig_pipe[1]); g_sig_pipe[1] = -1; }

    if (hist_path[0]) {
        write_history(hist_path);
        history_truncate_file(hist_path, 1000);
    }
    while (n_hist > 0) lfm_ckpt_free(history[--n_hist].ck);
    free(history);
    lfm_ckpt_free(base_ckpt);
    if (tty) fprintf(stderr, "\033]0;\007");
    clear_staged_images(staged_imgs, &n_staged);
    lfm_vision_close(vis);
    free(spec_lg); free(conv_snaps); free(cs.tok_hist);
    free(lg); lfm_tok_free(tk); lfm_session_free(s); lfm_engine_free(e);
    return 0;
}

static int cmd_bench(lfm_model *m, const opts *o) {
    lfm_engine *e = lfm_engine_new(m, o->threads, o->batch, o->pin);
    lfm_engine_set_fp16(e, o->fp16);
    lfm_engine_set_kv_f16(e, o->kv_f16);
    if (o->gpu >= 0) lfm_engine_set_gpu(e, o->gpu);
    lfm_engine_set_profile(e, o->profile);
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

static int cmd_debug_markdown_renderer(double tps, int theme_override) {
    int tty = isatty(STDOUT_FILENO);
    chat_streamer st;
    streamer_init(&st, stdout, tty, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
    if (theme_override >= 0) st.is_light = theme_override;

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

    long delay_ns = (tps > 0.1) ? (long)(1e9 / tps) : 3000000;
    size_t slen = strlen(sample);
    for (size_t i = 0; i < slen; ) {
        size_t chunk = 1 + (rand() % 4);
        if (i + chunk > slen) chunk = slen - i;
        while (i + chunk < slen && ((unsigned char)sample[i + chunk] & 0xc0) == 0x80) chunk++;
        streamer_write(&st, sample + i, (int)chunk);
        i += chunk;
        if (tty) {
            fflush(stdout);
            struct timespec ts = { 0, delay_ns };
            nanosleep(&ts, NULL);
        }
    }
    streamer_finish(&st);
    return 0;
}

static void debug_stream_text(chat_streamer *st, const char *text, int chunk_max, long delay_ns) {
    int tty = st->tty;
    size_t len = strlen(text);
    for (size_t i = 0; i < len; ) {
        size_t c = 1 + (rand() % (chunk_max > 1 ? chunk_max : 1));
        if (i + c > len) c = len - i;
        /* Never split a multibyte UTF-8 codepoint across streaming chunks */
        while (i + c < len && ((unsigned char)text[i + c] & 0xc0) == 0x80) c++;
        st->gen++;
        streamer_write(st, text + i, (int)c);
        i += c;
        streamer_draw_footer(st, st->gen);
        if (tty && delay_ns > 0) { struct timespec ts = { 0, delay_ns }; nanosleep(&ts, NULL); }
    }
}

static int cmd_debug_tool_renderer(display_mode mode, double tps, int theme_override) {
    int tty = isatty(STDOUT_FILENO);
    chat_streamer st;
    streamer_init(&st, stdout, tty, 1, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
    st.disp_mode = mode;
    if (theme_override >= 0) st.is_light = theme_override;

    if (tps <= 0.1) tps = 25.0;
    long delay_tok = (long)(1e9 / tps);
    long delay_tc = delay_tok / 2;
    if (delay_tc > 40000000) delay_tc = 40000000;
    if (delay_tc < 5000000) delay_tc = 5000000;
    long delay_pp = delay_tok / 2;
    if (delay_pp > 30000000) delay_pp = 30000000;
    if (delay_pp < 5000000) delay_pp = 5000000;

    /* Step 1: Reasoning before first tool call */
    const char *think1 =
        "The user is asking to inspect the streamer implementation and verify tool calling behavior.\n"
        "First, let's explore the repository structure to locate where tool rendering is handled.\n"
        "We have several tools at our disposal:\n"
        "- glob_files: find matching source files across subdirectories\n"
        "- grep_files: search for identifiers and pattern occurrences\n"
        "- read_file: inspect specific file contents within bounded line ranges\n"
        "Before reading function bodies, let's list the relevant header files in src/.\n"
        "Let's invoke glob_files for pattern 'src/*.h' to discover the available interfaces.\n";
    debug_stream_text(&st, think1, 5, delay_tok);

    /* Step 2: First tool call (glob_files) */
    streamer_on_tool_call_start(&st);
    tool_renderer tr1;
    tool_renderer_init(&tr1, &st);
    tr1.in_flight = 1;

    const char *chunks1[] = {
        "<tool_call>\n<function=glob",
        "_files>\n<parameter=pattern>src/*.h",
        "</parameter>\n</tool_call>"
    };
    char tc_buf1[512] = { 0 };
    for (size_t i = 0; i < sizeof(chunks1) / sizeof(chunks1[0]); i++) {
        strcat(tc_buf1, chunks1[i]);
        if (tty) {
            tool_renderer_update_stream(&tr1, tc_buf1);
            struct timespec ts = { 0, delay_tc };
            nanosleep(&ts, NULL);
        }
    }
    if (!tty) tool_renderer_update_stream(&tr1, tc_buf1);

    const char *res1 =
        "src/engine.h\n"
        "src/gguf.h\n"
        "src/model.h\n"
        "src/ops.h\n"
        "src/pool.h\n"
        "src/quant.h\n"
        "src/streamer.h\n"
        "src/synth.h\n"
        "src/tok.h\n"
        "src/tools.h\n";
    tool_renderer_set_response(&tr1, res1);
    if (tty) { struct timespec ts = { 0, delay_tok }; nanosleep(&ts, NULL); }

    if (tty) {
        for (int p = 1; p <= 3; p++) {
            tool_call_pp_callback(&tr1, p * 32, 96, streamer_now() - 0.05, 0, 4096);
            struct timespec ts = { 0, delay_pp };
            nanosleep(&ts, NULL);
        }
    }
    tool_renderer_finish(&tr1);

    /* Step 3: Reasoning before second tool call */
    streamer_on_tool_call_end(&st, 1, 96, 2150.0);
    const char *think2 =
        "From the header list, src/streamer.h and src/tools.h are the core components.\n"
        "Let's inspect src/streamer.h to see how tool call rendering and display modes are implemented.\n"
        "Specifically, I want to verify:\n"
        "1. The display_mode enumeration (compact, standard, full)\n"
        "2. How tool parameters are extracted and formatted inline\n"
        "3. The progress callback and status line integration\n"
        "Let's read lines 1 through 35 of src/streamer.h to examine the definitions.\n";
    debug_stream_text(&st, think2, 5, delay_tok);

    /* Step 4: Second tool call (read_file) */
    streamer_on_tool_call_start(&st);
    tool_renderer tr2;
    tool_renderer_init(&tr2, &st);
    tr2.in_flight = 1;

    const char *chunks2[] = {
        "<tool_call>\n<function=read",
        "_file>\n<parameter=path>src/st",
        "reamer.h</parameter>\n<parameter=start_line>1</parameter>\n",
        "<parameter=end_line>35</parameter>\n</tool_call>"
    };
    char tc_buf2[512] = { 0 };
    for (size_t i = 0; i < sizeof(chunks2) / sizeof(chunks2[0]); i++) {
        strcat(tc_buf2, chunks2[i]);
        if (tty) {
            tool_renderer_update_stream(&tr2, tc_buf2);
            struct timespec ts = { 0, delay_tc };
            nanosleep(&ts, NULL);
        }
    }
    if (!tty) tool_renderer_update_stream(&tr2, tc_buf2);

    const char *res2 =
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
        "24: typedef enum {\n"
        "25:     DISPLAY_MODE_STANDARD = 0,\n"
        "26:     DISPLAY_MODE_FULL,\n"
        "27:     DISPLAY_MODE_COMPACT,\n"
        "28:     DISPLAY_MODE_COUNT\n"
        "29: } display_mode;\n"
        "30: \n"
        "31: static inline const char *display_mode_name(display_mode mode);\n"
        "32: static inline int display_mode_parse(const char *str, display_mode *out);\n";
    tool_renderer_set_response(&tr2, res2);
    if (tty) { struct timespec ts = { 0, delay_tok }; nanosleep(&ts, NULL); }

    if (tty) {
        for (int p = 1; p <= 4; p++) {
            tool_call_pp_callback(&tr2, p * 64, 256, streamer_now() - 0.1, 0, 4096);
            struct timespec ts = { 0, delay_pp };
            nanosleep(&ts, NULL);
        }
    }
    tool_renderer_finish(&tr2);

    /* Step 5: Reasoning before third tool call */
    streamer_on_tool_call_end(&st, 1, 256, 1920.4);
    const char *think3 =
        "Now that we see the display_mode definitions and structs, let's search for\n"
        "where tool_param_val_color is implemented and how short parameters are handled.\n"
        "I need to locate the definition of tool_param_val_color and all its call sites.\n"
        "Let's use grep_files with pattern 'tool_param_val_color' in src/.\n"
        "This will confirm whether numbers and strings are styled consistently.\n";
    debug_stream_text(&st, think3, 5, delay_tok);

    /* Step 6: Third tool call (grep_files) */
    streamer_on_tool_call_start(&st);
    tool_renderer tr3;
    tool_renderer_init(&tr3, &st);
    tr3.in_flight = 1;

    const char *chunks3[] = {
        "<tool_call>\n<function=grep",
        "_files>\n<parameter=pattern>tool_param_val_color",
        "</parameter>\n<parameter=path>src",
        "</parameter>\n</tool_call>"
    };
    char tc_buf3[512] = { 0 };
    for (size_t i = 0; i < sizeof(chunks3) / sizeof(chunks3[0]); i++) {
        strcat(tc_buf3, chunks3[i]);
        if (tty) {
            tool_renderer_update_stream(&tr3, tc_buf3);
            struct timespec ts = { 0, delay_tc };
            nanosleep(&ts, NULL);
        }
    }
    if (!tty) tool_renderer_update_stream(&tr3, tc_buf3);

    const char *res3 =
        "src/streamer.h:880: static inline const char *tool_param_val_color(const char *val)\n"
        "src/streamer.h:933:                 tool_param_val_color(val_buf),\n"
        "src/streamer.h:1037:                 tool_param_val_color(val_buf),\n";
    tool_renderer_set_response(&tr3, res3);
    if (tty) { struct timespec ts = { 0, delay_tok }; nanosleep(&ts, NULL); }

    if (tty) {
        for (int p = 1; p <= 3; p++) {
            tool_call_pp_callback(&tr3, p * 42, 128, streamer_now() - 0.1, 0, 4096);
            struct timespec ts = { 0, delay_pp };
            nanosleep(&ts, NULL);
        }
    }
    tool_renderer_finish(&tr3);

    /* Step 7: Reasoning before fourth tool call */
    streamer_on_tool_call_end(&st, 1, 128, 2240.0);
    const char *think4 =
        "The grep results show that tool_param_val_color is defined at line 880 of src/streamer.h\n"
        "and referenced in tool_renderer_render and streamer_render_tool_call.\n"
        "Let's read the implementation around line 880 to verify color codes.\n"
        "Specifically, numbers should use blue escape sequences (\\033[34m).\n"
        "Let's call read_file on src/streamer.h with line range 878 to 898.\n";
    debug_stream_text(&st, think4, 5, delay_tok);

    /* Step 8: Fourth tool call (read_file) */
    streamer_on_tool_call_start(&st);
    tool_renderer tr4;
    tool_renderer_init(&tr4, &st);
    tr4.in_flight = 1;

    const char *chunks4[] = {
        "<tool_call>\n<function=read",
        "_file>\n<parameter=path>src/streamer.h",
        "</parameter>\n<parameter=start_line>878</parameter>\n",
        "<parameter=end_line>898</parameter>\n</tool_call>"
    };
    char tc_buf4[512] = { 0 };
    for (size_t i = 0; i < sizeof(chunks4) / sizeof(chunks4[0]); i++) {
        strcat(tc_buf4, chunks4[i]);
        if (tty) {
            tool_renderer_update_stream(&tr4, tc_buf4);
            struct timespec ts = { 0, delay_tc };
            nanosleep(&ts, NULL);
        }
    }
    if (!tty) tool_renderer_update_stream(&tr4, tc_buf4);

    const char *res4 =
        "878: static inline const char *tool_param_val_color(const char *val) {\n"
        "879:     if (!val || !*val) return \"\\033[0m\";\n"
        "880:     char *end = NULL;\n"
        "881:     (void)strtod(val, &end);\n"
        "882:     if (end && *end == '\\0') return \"\\033[34m\"; /* numbers in blue */\n"
        "883:     return \"\\033[32m\"; /* default strings in green */\n"
        "884: }\n";
    tool_renderer_set_response(&tr4, res4);
    if (tty) { struct timespec ts = { 0, delay_tok }; nanosleep(&ts, NULL); }

    if (tty) {
        for (int p = 1; p <= 3; p++) {
            tool_call_pp_callback(&tr4, p * 40, 120, streamer_now() - 0.05, 0, 4096);
            struct timespec ts = { 0, delay_pp };
            nanosleep(&ts, NULL);
        }
    }
    tool_renderer_finish(&tr4);

    /* Step 9: Final reasoning */
    streamer_on_tool_call_end(&st, 1, 120, 2400.0);
    const char *think5 =
        "All components have been thoroughly inspected and verified:\n"
        "- glob_files revealed all available header files in src/\n"
        "- read_file confirmed display_mode enum and structure declarations\n"
        "- grep_files tracked down all parameter styling call sites\n"
        "- Second read_file confirmed numbers are highlighted in blue (\\033[34m)\n"
        "I have sufficient information to provide a comprehensive response.\n"
        "</think>\n";
    debug_stream_text(&st, think5, 5, delay_tok);

    /* Step 10: Final markdown output */
    const char *resp =
        "# Analysis of streamer.h\n\n"
        "The streaming tool renderer is configured with the following characteristics:\n\n"
        "* **Display Modes**: Supports `compact`, `standard`, and `full` rendering.\n"
        "* **Thinking Traces**: Rendered with black hourglass icons `⧖`/`⧗`, with rolling 5-line previews.\n"
        "* **Tool Calling**: `○` in flight and `●` completed, with inline short parameters and blue numbers.\n"
        "* **Verification**: Verified across `glob_files`, `grep_files`, and `read_file`.\n\n"
        "```c\n"
        "/* tool_param_val_color: returns blue for numbers, green for strings */\n"
        "if (end && *end == '\\0') return \"\\033[34m\";\n"
        "```\n";
    debug_stream_text(&st, resp, 4, delay_tok);

    streamer_finish(&st);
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

static void mask_logit_id(float *lg, int V, int32_t id) {
    if (id >= 0 && id < V) lg[id] = -1e30f;
}

static int cmd_debug_tps(lfm_model *m, const opts *o) {
    if (!o->prompt && !o->ids) {
        fprintf(stderr, "error: debug tps requires -p PROMPT or --ids ID,...\n");
        return 2;
    }
    lfm_tok *tk = o->prompt ? lfm_tok_new(&m->gguf) : NULL;
    if (o->prompt && !tk) {
        fprintf(stderr, "error: model has no BPE tokenizer in GGUF metadata (use --ids)\n");
        return 1;
    }

    int ctx = o->ctx > 0 ? o->ctx : m->cfg.n_ctx;
    int max_tokens = o->has_n ? o->n : (o->ids ? 32 : 0);
    float temp = o->has_temp ? o->temp : 0.1f;
    int think = o->think;
    int has_tools = (tk && o->tools && !strcmp(o->tools, "read"));
    const int V = m->cfg.n_vocab;

    lfm_engine *e = lfm_engine_new(m, o->threads, o->batch, o->pin);
    if (!e) { lfm_tok_free(tk); fprintf(stderr, "error: engine init failed\n"); return 1; }
    lfm_engine_set_fp16(e, o->fp16);
    lfm_engine_set_kv_f16(e, o->kv_f16);
    if (o->gpu >= 0) lfm_engine_set_gpu(e, o->gpu);

    lfm_session *s = lfm_session_new(e, ctx);
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!s || !lg) {
        free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
        fprintf(stderr, "error: out of memory allocating session (ctx=%d)\n", ctx);
        return 1;
    }

    lfm_sampler sp;
    lfm_sampler_init(&sp, temp, o->topk, o->topp, o->minp, o->repeat_penalty, o->penalty_last_n, o->seed);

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

    if (o->ids) {
        int32_t *ids = NULL;
        int n_ids = parse_ids(o->ids, &ids);
        if (n_ids < 1) {
            fprintf(stderr, "error: invalid --ids '%s'\n", o->ids);
            free(ids); free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
            return 2;
        }
        rc = feed_ids_tps(s, ids, n_ids, lg, &sp, &trk, 0, 0, "user", "ids");
        free(ids);
    } else {
        int32_t bos = lfm_tok_add_bos(tk) ? lfm_tok_bos(tk) : -1;
        if ((fmt.think_sys_marker && think) || has_tools || (o->system && *o->system)) {
            char sys_open[32];
            snprintf(sys_open, sizeof sys_open, fmt.turn_open_fmt, "system");
            const char *sys_texts[7];
            int ns = 0;
            sys_texts[ns++] = sys_open;
            if (fmt.think_sys_marker && think) sys_texts[ns++] = fmt.think_sys_marker;
            if (o->system && *o->system && fmt.style == LFM_CHAT_GEMMA4) sys_texts[ns++] = o->system;
            if (has_tools) {
                sys_texts[ns++] = tools_read_schema_for_style(fmt.style);
                if (fmt.style != LFM_CHAT_GEMMA4) sys_texts[ns++] = "\n";
            }
            if (o->system && *o->system && fmt.style != LFM_CHAT_GEMMA4) sys_texts[ns++] = o->system;
            sys_texts[ns++] = fmt.turn_close;
            rc = feed_texts_tps(s, tk, bos, sys_texts, ns, NULL, &sp, &trk, 0, 0, "system", "init");
            bos = -1;
        }
        if (!rc) {
            const char *p_texts[3] = {
                chat_user_open(&fmt),
                o->prompts[0],
                chat_user_to_asst_suffix(&fmt, think)
            };
            rc = feed_texts_tps(s, tk, bos, p_texts, 3, lg, &sp, &trk, 0, 0, "user", "prompt");
        }
    }

    if (rc) {
        fprintf(stderr, "error: prompt prefill failed (%d)\n", rc);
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
        if (p_idx > 0) {
            if (g_stop || !hit_eos) break;
            if (max_tokens > 0 && gen >= max_tokens) break;
            if (o->max_pos > 0 && lfm_session_pos(s) >= o->max_pos) break;
            turn_step++;
            char uopen_next[64];
            snprintf(uopen_next, sizeof uopen_next, "%s%s", fmt.turn_close, chat_user_open(&fmt));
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

        int in_think = (tk && think && fmt.style != LFM_CHAT_GEMMA4) ? 1 : 0;
        int think_toks = 0;
        int in_tool_call = 0;
        char tc_buf[4096];
        int tc_len = 0;
        tc_buf[0] = 0;
        char think_tail[96];
        int tail_len = 0;
        think_tail[0] = 0;
        hit_eos = 0;

        while (!g_stop &&
               (max_tokens <= 0 || gen < max_tokens) &&
               (o->max_pos <= 0 || lfm_session_pos(s) < o->max_pos)) {
            double ts0 = now();

            if (tk && o->min_think > 0 && in_think && !in_tool_call && think_toks < o->min_think) {
                mask_logit_id(lg, V, lfm_tok_eos(tk));
                mask_logit_id(lg, V, lfm_tok_im_end(tk));
                mask_logit_id(lg, V, lfm_tok_eot(tk));
                if (tc_start_tok >= 0) mask_logit_id(lg, V, tc_start_tok);
                if (tc_yield_tok >= 0) mask_logit_id(lg, V, tc_yield_tok);
                if (n_think_end == 1) {
                    mask_logit_id(lg, V, think_end_ids[0]);
                } else if (n_think_end > 1 && tail_len >= 2 && strstr(think_tail, "</") != NULL) {
                    for (int k = 0; k < n_think_end; k++) mask_logit_id(lg, V, think_end_ids[k]);
                }
            }

            int32_t tok = lfm_sample(&sp, lg, V);
            int is_eos = tk ? lfm_tok_is_eos(tk, tok) : 0;
            int is_tool_yield = (tk && has_tools && !in_tool_call && tc_yield_tok >= 0 && tok == tc_yield_tok);
            if ((is_eos || is_tool_yield) && !in_tool_call) {
                hit_eos = 1;
                break;
            }

            char raw_str[256] = { 0 };
            int raw_len = 0;
            char buf[256] = { 0 };
            int bl = 0;
            if (tk) {
                raw_len = lfm_tok_decode(tk, tok, 0, raw_str, sizeof raw_str);
                if (raw_len < 0) raw_len = 0;
                raw_str[raw_len] = 0;
                bl = lfm_tok_decode(tk, tok, 1, buf, sizeof buf);
                if (bl < 0) bl = 0;
                buf[bl] = 0;
            }

            if (has_tools && !in_tool_call) {
                if ((tc_start_tok >= 0 && tok == tc_start_tok) ||
                    strstr(raw_str, fmt.tool_open) != NULL || strstr(buf, fmt.tool_open) != NULL) {
                    in_tool_call = 1;
                    in_think = 0;
                    tc_len = 0;
                    tc_buf[0] = 0;
                    const char *src = strstr(buf, fmt.tool_open) ? buf : raw_str;
                    int src_len = (src == buf) ? bl : raw_len;
                    const char *tc_in_src = strstr(src, fmt.tool_open);
                    if (tc_in_src) {
                        size_t offset = (size_t)(tc_in_src - src);
                        if (src_len > (int)offset) {
                            memcpy(tc_buf, tc_in_src, (size_t)(src_len - (int)offset));
                            tc_len = src_len - (int)offset;
                            tc_buf[tc_len] = 0;
                        }
                    } else {
                        size_t olen = strlen(fmt.tool_open);
                        if (olen >= sizeof(tc_buf)) olen = sizeof(tc_buf) - 1;
                        memcpy(tc_buf, fmt.tool_open, olen);
                        tc_len = (int)olen;
                        tc_buf[tc_len] = 0;
                    }
                }
            } else if (in_tool_call && !is_eos) {
                const char *chunk = (bl > 0) ? buf : raw_str;
                int clen = (bl > 0) ? bl : raw_len;
                if (clen > 0 && tc_len + clen < (int)sizeof(tc_buf) - 1) {
                    memcpy(tc_buf + tc_len, chunk, (size_t)clen);
                    tc_len += clen;
                    tc_buf[tc_len] = 0;
                }
            }

            const char *phase = in_tool_call ? "tool_call" : (in_think ? "think" : "text");

            if (tk && !in_tool_call && raw_len > 0) {
                if (tail_len + raw_len >= (int)sizeof(think_tail)) {
                    int keep = 24;
                    if (keep > tail_len) keep = tail_len;
                    memmove(think_tail, think_tail + tail_len - keep, (size_t)keep);
                    tail_len = keep;
                }
                int copy_n = raw_len;
                if (tail_len + copy_n >= (int)sizeof(think_tail)) {
                    copy_n = (int)sizeof(think_tail) - tail_len - 1;
                }
                if (copy_n > 0) {
                    memcpy(think_tail + tail_len, raw_str, (size_t)copy_n);
                    tail_len += copy_n;
                    think_tail[tail_len] = 0;
                }
                if (in_think) {
                    think_toks++;
                    if ((n_think_end == 1 && tok == think_end_ids[0]) || strstr(think_tail, fmt.think_close) != NULL) {
                        in_think = 0;
                        tail_len = 0;
                        think_tail[0] = 0;
                    }
                } else if (strstr(think_tail, fmt.think_open) != NULL) {
                    in_think = 1;
                    tail_len = 0;
                    think_tail[0] = 0;
                }
            } else if (in_think) {
                think_toks++;
            }

            if (lfm_forward(s, &tok, 1, lg)) break;
            double ts1 = now();
            double dt = ts1 - ts0;
            gen++;
            trk.total_tg_toks++;
            trk.total_tg_s += dt;
            double avg_tg = (trk.total_tg_s > 0.0) ? ((double)trk.total_tg_toks / trk.total_tg_s) : 0.0;
            emit_tps_csv("tg", turn_step, gen, lfm_session_pos(s),
                         1, dt, avg_tg, ts1 - trk.t_run0, phase, "");

            if (in_tool_call) {
                int tool_ended = (is_eos || (tc_end_tok >= 0 && tok == tc_end_tok) || strstr(tc_buf, fmt.tool_close) != NULL);
                if (tool_ended) {
                    in_tool_call = 0;
                    if ((max_tokens > 0 && gen >= max_tokens) ||
                        (o->max_pos > 0 && lfm_session_pos(s) >= o->max_pos)) {
                        break;
                    }
                    tool_call tc = { 0 };
                    int parsed = tools_parse_call(tc_buf, &tc);
                    if (!parsed && tools_parse_streaming(tc_buf, &tc) && tc.func_name && tc.func_name[0]) {
                        parsed = 1;
                    }
                    tc_len = 0;
                    tc_buf[0] = 0;
                    if (parsed) {
                        char *res = malloc(65536);
                        if (!res) { tool_call_free(&tc); break; }
                        tools_execute(&tc, res, 65536);
                        turn_step++;
                        int trc = 0;
                        if (fmt.style == LFM_CHAT_GEMMA4) {
                            char thdr[128];
                            snprintf(thdr, sizeof thdr, "<|tool_response>response:%s{value:<|\"|>",
                                     tc.func_name ? tc.func_name : "");
                            const char *t_texts[4] = {
                                thdr, res, "<|\"|>}<tool_response|>",
                                think ? fmt.think_open : ""
                            };
                            int nt = think ? 4 : 3;
                            trc = feed_texts_tps(s, tk, -1, t_texts, nt, lg, &sp, &trk,
                                                 turn_step, gen, "tool", tc.func_name);
                        } else if (fmt.style == LFM_CHAT_QWEN35) {
                            const char *t_texts[4] = {
                                "<|im_end|>\n<|im_start|>user\n<tool_response>\n",
                                res,
                                "\n</tool_response><|im_end|>\n",
                                chat_asst_continue(&fmt, think)
                            };
                            trc = feed_texts_tps(s, tk, -1, t_texts, 4, lg, &sp, &trk,
                                                 turn_step, gen, "tool", tc.func_name);
                        } else {
                            const char *t_texts[4] = {
                                "<|im_end|>\n<|im_start|>tool\n<tool_response>\n",
                                res,
                                "\n</tool_response><|im_end|>\n",
                                chat_asst_continue(&fmt, think)
                            };
                            trc = feed_texts_tps(s, tk, -1, t_texts, 4, lg, &sp, &trk,
                                                 turn_step, gen, "tool", tc.func_name);
                        }
                        free(res);
                        tool_call_free(&tc);
                        if (trc) break;
                        in_think = think ? 1 : 0;
                        tail_len = 0;
                        think_tail[0] = 0;
                    } else {
                        tool_call_free(&tc);
                        if (is_eos) {
                            hit_eos = 1;
                            break;
                        }
                    }
                }
            }
        }
    }

    free(lg);
    lfm_session_free(s);
    lfm_engine_free(e);
    lfm_tok_free(tk);
    return 0;
}

int main(int argc, char **argv) {
    setlocale(LC_ALL, "");
    if (argc < 2) { usage_main(stderr); return 2; }
    if (is_help(argv[1])) {
        if (argc >= 4 && !strcmp(argv[2], "debug") && (!strcmp(argv[3], "tps") || !strcmp(argv[3], "speed"))) {
            usage_debug_tps(stdout);
        } else if (argc >= 3) {
            usage_cmd(argv[2], stdout);
        } else {
            usage_main(stdout);
        }
        return 0;
    }
    if (!strcmp(argv[1], "debug")) {
        if (argc >= 3 && (!strcmp(argv[2], "tps") || !strcmp(argv[2], "speed"))) {
            for (int i = 3; i < argc; i++) {
                if (is_help(argv[i])) {
                    usage_debug_tps(stdout);
                    return 0;
                }
            }
            if (argc < 4) {
                usage_debug_tps(stderr);
                return 2;
            }
            opts o;
            if (parse_opts_from(3, argc, argv, &o)) {
                usage_debug_tps(stderr);
                return 2;
            }
            if (o.gpu == 0) setenv("LFMX_GPU", "0", 0);
            lfm_model m; char err[512];
            if (lfm_model_open(&m, o.model_path, err, sizeof err)) {
                fprintf(stderr, "error: %s\n", err);
                return 1;
            }
            int rc = cmd_debug_tps(&m, &o);
            lfm_model_close(&m);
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
        usage_cmd("debug", stderr);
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
    if (o.gpu == 0) setenv("LFMX_GPU", "0", 0);
    lfm_model m; char err[512];
    if (lfm_model_open(&m, o.model_path, err, sizeof err)) { fprintf(stderr, "error: %s\n", err); return 1; }
    int rc;
    if (!strcmp(argv[1], "info")) { lfm_model_describe(&m, stdout); rc = 0; }
    else if (!strcmp(argv[1], "run")) rc = cmd_run(&m, &o);
    else if (!strcmp(argv[1], "chat")) rc = cmd_chat(&m, &o);
    else if (!strcmp(argv[1], "serve")) rc = cmd_serve(&m, &o);
    else if (!strcmp(argv[1], "bench")) rc = cmd_bench(&m, &o);
    else { usage_main(stderr); rc = 2; }
    lfm_model_close(&m);
    return rc;
}
