#define _GNU_SOURCE
#include "engine.h"
#include "tok.h"
#include "chat_fmt.h"
#include "streamer.h"
#include "serve.h"
#include "vision.h"
#include <readline/readline.h>
#include <readline/history.h>
#include <dirent.h>
#include <locale.h>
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
        else if (!strcmp(opt, "--ngram-draft") || !strcmp(opt, "--draft-max")) o->ngram_draft = atoi(v);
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

typedef enum {
    ITEM_THINK,
    ITEM_TOOL,
    ITEM_TEXT
} turn_item_type;

typedef struct {
    turn_item_type type;
    char *text;
    double duration;
    int toks;
    tool_call tc;
    char *tool_resp;
    int pp_toks;
    double pp_speed;
} turn_item;

typedef struct {
    char *user_prompt;
    turn_item *items;
    int n_items;
    int cap_items;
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
    int valid_stats;
} chat_turn;

static void turn_free(chat_turn *t) {
    if (!t) return;
    free(t->user_prompt);
    for (int i = 0; i < t->n_items; i++) {
        free(t->items[i].text);
        free(t->items[i].tool_resp);
    }
    free(t->items);
    memset(t, 0, sizeof *t);
}

static void turn_add_think(chat_turn *t, const char *text, int len, double duration, int toks) {
    if (t->n_items >= t->cap_items) {
        t->cap_items = t->cap_items ? t->cap_items * 2 : 8;
        t->items = realloc(t->items, sizeof(turn_item) * (size_t)t->cap_items);
    }
    turn_item *it = &t->items[t->n_items++];
    memset(it, 0, sizeof *it);
    it->type = ITEM_THINK;
    it->text = malloc((size_t)len + 1);
    if (it->text) {
        memcpy(it->text, text, (size_t)len);
        it->text[len] = 0;
    }
    it->duration = duration;
    it->toks = toks;
}

static void turn_add_tool(chat_turn *t, const tool_call *tc, const char *resp, int pp_toks, double pp_speed) {
    if (t->n_items >= t->cap_items) {
        t->cap_items = t->cap_items ? t->cap_items * 2 : 8;
        t->items = realloc(t->items, sizeof(turn_item) * (size_t)t->cap_items);
    }
    turn_item *it = &t->items[t->n_items++];
    memset(it, 0, sizeof *it);
    it->type = ITEM_TOOL;
    it->tc = *tc;
    it->tool_resp = resp ? strdup(resp) : NULL;
    it->pp_toks = pp_toks;
    it->pp_speed = pp_speed;
}

static int is_all_whitespace(const char *s, int len) {
    for (int i = 0; i < len; i++) {
        if (!isspace((unsigned char)s[i])) return 0;
    }
    return 1;
}

static void turn_add_text(chat_turn *t, const char *text, int len) {
    if (len <= 0) return;
    if (t->n_items > 0 && t->items[t->n_items - 1].type == ITEM_TEXT) {
        turn_item *prev = &t->items[t->n_items - 1];
        size_t prev_len = prev->text ? strlen(prev->text) : 0;
        char *nb = realloc(prev->text, prev_len + (size_t)len + 1);
        if (nb) {
            memcpy(nb + prev_len, text, (size_t)len);
            nb[prev_len + len] = 0;
            prev->text = nb;
        }
        return;
    }
    if (t->n_items >= t->cap_items) {
        t->cap_items = t->cap_items ? t->cap_items * 2 : 8;
        t->items = realloc(t->items, sizeof(turn_item) * (size_t)t->cap_items);
    }
    turn_item *it = &t->items[t->n_items++];
    memset(it, 0, sizeof *it);
    it->type = ITEM_TEXT;
    it->text = malloc((size_t)len + 1);
    if (it->text) {
        memcpy(it->text, text, (size_t)len);
        it->text[len] = 0;
    }
}

static void chat_emit_token_text(chat_streamer *st, chat_turn *cur_turn, const char *buf, int bl,
                                 int in_tool_call, int n_pending_calls) {
    if (bl <= 0) return;
    int was_in_think = st->in_think;
    int skip_ws = (!st->in_think && !in_tool_call && n_pending_calls > 0 && is_all_whitespace(buf, bl));
    if (!skip_ws) {
        if (!st->on_text_cb && !was_in_think && !in_tool_call) {
            turn_add_text(cur_turn, buf, bl);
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
                turn_add_text(cur_turn, after, (int)(buf + bl - after));
            }
        }
        fflush(stdout);
    }
}

typedef struct {
    chat_turn turns[128];
    int n_turns;
    int conv_lines;
    display_mode mode;
    int is_light;
    int sync_output;
    int cols;
    int tty;
    int think;
    int has_tools;
    int scrolled_viewport;
    int extra_up;
    int show_mode_msg;
    term_line_tracker lines;
    char banner_prefix[512];
    int ngram, mtp;
    const lfm_chat_fmt *fmt;
    int32_t *tok_hist;
    int tok_hist_len;
    int tok_hist_cap;
} chat_state;

static void chat_push_tokens(chat_state *cs, const int32_t *toks, int n) {
    if (!cs || !toks || n <= 0) return;
    if (cs->tok_hist_len + n > cs->tok_hist_cap) {
        cs->tok_hist_cap = cs->tok_hist_cap ? (cs->tok_hist_cap * 2 + n) : (n + 1024);
        cs->tok_hist = realloc(cs->tok_hist, sizeof(int32_t) * (size_t)cs->tok_hist_cap);
    }
    if (cs->tok_hist) {
        memcpy(cs->tok_hist + cs->tok_hist_len, toks, sizeof(int32_t) * (size_t)n);
        cs->tok_hist_len += n;
    }
}

static void chat_push_token(chat_state *cs, int32_t tok) {
    chat_push_tokens(cs, &tok, 1);
}

typedef struct {
    tool_call tc;
    char *raw_xml;
    tool_renderer tr;
} pending_call_t;

static chat_state *g_chat_ctx = NULL;

static void chat_print_banner(chat_state *cs, int cols) {
    if (!cs || !cs->tty || !cs->banner_prefix[0]) return;
    (void)cols;
    char buf[640];
    snprintf(buf, sizeof buf, "%s, think %s%s%s%s, display %s] — /undo /reset /display /think /spec /ngram /mtp /quit",
             cs->banner_prefix, cs->think ? "on" : "off",
             cs->ngram ? ", ngram on" : "",
             cs->mtp ? ", mtp on" : "",
             cs->has_tools ? ", tools: read" : "", display_mode_name(cs->mode));
    fprintf(stdout, "%s\n", buf);
    line_tracker_push(&cs->lines, utf8_visible_cols(buf, (int)strlen(buf)));
}

static void chat_replay_text_item(chat_state *cs, int cols, const char *text) {
    chat_streamer st_r;
    streamer_init(&st_r, stdout, 1, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
    if (cs && cs->fmt) streamer_set_think_tags(&st_r, cs->fmt->think_open, cs->fmt->think_close);
    st_r.disp_mode = cs->mode;
    st_r.cols = cols;
    st_r.is_light = cs->is_light;
    st_r.lt = &cs->lines;
    if (text) {
        streamer_write(&st_r, text, (int)strlen(text));
    }
    streamer_finish(&st_r);
}

static void chat_redraw_conversation(chat_state *cs) {
    if (!cs) return;
    int prev_cols = cs->cols > 0 ? cs->cols : 80;
    int cols = streamer_get_terminal_cols();
    if (cols < 10) cols = 80;
    cs->cols = cols;
    int term_rows = streamer_get_terminal_rows();

    int phys_lines = line_tracker_phys_rows(&cs->lines, cols) + cs->extra_up;
    int prev_phys_lines = line_tracker_phys_rows(&cs->lines, prev_cols) + cs->extra_up;
    cs->extra_up = 0;
    if (term_rows > 1 && (phys_lines >= term_rows - 1 || prev_phys_lines >= term_rows - 1)) {
        cs->scrolled_viewport = 1;
    }

    /* Buffer entire multi-line clear and conversation redraw inside DEC Mode 2026 */
    term_sync_begin(stdout, cs->sync_output);
    streamer_clear_for_redraw(stdout, phys_lines, cs->scrolled_viewport);
    line_tracker_reset(&cs->lines);

    /* 0. Startup banner */
    chat_print_banner(cs, cols);

    for (int t = 0; t < cs->n_turns; t++) {
        chat_turn *turn = &cs->turns[t];

        /* 1. Prompt */
        fputs("\033[1;32m▶ \033[0m", stdout);
        if (turn->user_prompt) fputs(turn->user_prompt, stdout);
        fputc('\n', stdout);
        line_tracker_add_text(&cs->lines, turn->user_prompt, 2, cols);

        /* 2. Items */
        for (int i = 0; i < turn->n_items; i++) {
            turn_item *it = &turn->items[i];
            if (it->type == ITEM_THINK) {
                int tlen = it->text ? (int)strlen(it->text) : 0;
                streamer_render_think_block_ex(stdout, cols, cs->is_light, cs->mode, it->text, tlen, it->duration, &cs->lines);
            } else if (it->type == ITEM_TOOL) {
                streamer_render_tool_call_ex(stdout, cols, cs->mode, &it->tc, it->tool_resp, &cs->lines);
            } else if (it->type == ITEM_TEXT) {
                chat_replay_text_item(cs, cols, it->text);
            }
        }

        /* 3. Turn stats footer */
        if (turn->valid_stats) {
            char sbuf[256];
            streamer_format_footer(sbuf, sizeof sbuf, turn->pp_toks, turn->pp_speed,
                                   turn->gen_toks, turn->tg_speed,
                                   turn->spec_accept, turn->spec_draft,
                                   turn->mtp_accept, turn->mtp_draft,
                                   turn->ctx_pos, turn->max_ctx);
            fprintf(stdout, "\033[2m%s\033[0m\n", sbuf);
            line_tracker_push(&cs->lines, utf8_visible_cols(sbuf, (int)strlen(sbuf)));
        }
    }

    /* 4. Display mode log line */
    if (cs->show_mode_msg) {
        char mbuf[96];
        snprintf(mbuf, sizeof mbuf, "⚙ display mode changed to %s", display_mode_name(cs->mode));
        fprintf(stdout, "\033[2m%s\033[0m\n", mbuf);
        line_tracker_push(&cs->lines, utf8_visible_cols(mbuf, (int)strlen(mbuf)));
        cs->show_mode_msg = 0;
    }
    term_sync_end(stdout, cs->sync_output);

    cs->conv_lines = line_tracker_phys_rows(&cs->lines, cols);
    cs->scrolled_viewport = (term_rows > 1 && cs->conv_lines >= term_rows - 1) ? 1 : 0;
}

static int on_ctrl_o(int count, int key) {
    (void)count; (void)key;
    if (g_chat_ctx) {
        int cols = streamer_get_terminal_cols();
        if (cols < 10) cols = 80;
        g_chat_ctx->mode = (g_chat_ctx->mode + 1) % DISPLAY_MODE_COUNT;
        g_chat_ctx->extra_up = (rl_line_buffer && cols > 0) ? (2 + rl_point) / cols : 0;
        g_chat_ctx->show_mode_msg = 1;
        chat_redraw_conversation(g_chat_ctx);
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

static void on_turn_think_finish(void *user, const char *think_text, int len, double duration) {
    chat_turn *cur = (chat_turn *)user;
    if (cur) turn_add_think(cur, think_text, len, duration, 0);
}

static void on_turn_text_finish(void *user, const char *text, int len) {
    chat_turn *cur = (chat_turn *)user;
    if (cur) turn_add_text(cur, text, len);
}

static int check_sigint(void) {
    if (g_stop) {
        rl_done = 1;
        return 0;
    }
    if (g_chat_ctx && g_chat_ctx->tty) {
        int cur_cols = streamer_get_terminal_cols();
        if (cur_cols >= 10 && cur_cols != g_chat_ctx->cols) {
            g_chat_ctx->extra_up = (rl_line_buffer && cur_cols > 0) ? (2 + rl_point) / cur_cols : 0;
            g_chat_ctx->show_mode_msg = 0;
            chat_redraw_conversation(g_chat_ctx);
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
        if (g_chat_ctx && g_chat_ctx->sync_output) {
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

static int check_ctrl_o(void) {
    if (!isatty(STDIN_FILENO)) return 0;
    struct pollfd pfd = { .fd = STDIN_FILENO, .events = POLLIN, .revents = 0 };
    int count = 0;
    while (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
        unsigned char c = 0;
        if (read(STDIN_FILENO, &c, 1) <= 0) break;
        if (c == 15) { /* 0x0F = Ctrl+O */
            count++;
        }
    }
    return count;
}

static void chat_redraw_during_gen(chat_state *cs, chat_turn *cur_turn, chat_streamer *st,
                                   pending_call_t *pending_calls, int n_pending_calls, int in_tool_call,
                                   int raw, int pp_toks, double pp_speed, int ctx,
                                   int (*get_pos_fn)(const void *), void *session_ptr, double t1,
                                   int gen) {
    if (!cs || !st || !st->tty || st->raw) return;
    int prev_cols = cs->cols > 0 ? cs->cols : 80;
    int cols = streamer_get_terminal_cols();
    if (cols < 10) cols = 80;
    cs->cols = cols;
    int term_rows = streamer_get_terminal_rows();

    int active_rows = 0;
    if (st->in_think && !st->raw) {
        active_rows = st->think_rendered_lines;
    } else if (in_tool_call && !st->raw && pending_calls && n_pending_calls < 16) {
        active_rows = pending_calls[n_pending_calls].tr.rendered_lines;
    }
    int active_prev_rows = active_rows;
    if (cols != prev_cols && active_rows > 0 && cols < prev_cols) {
        active_rows = (active_rows * prev_cols + cols - 1) / cols;
    }
    int cur_line_extra = (!st->in_think && !in_tool_call && st->col > 0 && cols > 0)
                         ? ((st->col - 1) / cols) : 0;

    int phys_lines = line_tracker_phys_rows(&cs->lines, cols) + active_rows + cur_line_extra;
    int prev_phys_lines = line_tracker_phys_rows(&cs->lines, prev_cols) + active_prev_rows;
    if (term_rows > 1 && (phys_lines >= term_rows - 1 || prev_phys_lines >= term_rows - 1)) {
        cs->scrolled_viewport = 1;
    }

    /* Clear from startup banner and redraw atomically inside DEC Mode 2026 */
    term_sync_begin(stdout, cs->sync_output);
    streamer_clear_for_redraw(stdout, phys_lines, cs->scrolled_viewport);
    line_tracker_reset(&cs->lines);

    /* 0. Redraw startup banner */
    chat_print_banner(cs, cols);

    /* 1. Redraw previous turns */
    for (int t = 0; t < cs->n_turns; t++) {
        chat_turn *turn = &cs->turns[t];

        /* Prompt */
        fputs("\033[1;32m▶ \033[0m", stdout);
        if (turn->user_prompt) fputs(turn->user_prompt, stdout);
        fputc('\n', stdout);
        line_tracker_add_text(&cs->lines, turn->user_prompt, 2, cols);

        /* Items */
        for (int i = 0; i < turn->n_items; i++) {
            turn_item *it = &turn->items[i];
            if (it->type == ITEM_THINK) {
                int tlen = it->text ? (int)strlen(it->text) : 0;
                streamer_render_think_block_ex(stdout, cols, cs->is_light, cs->mode, it->text, tlen, it->duration, &cs->lines);
            } else if (it->type == ITEM_TOOL) {
                streamer_render_tool_call_ex(stdout, cols, cs->mode, &it->tc, it->tool_resp, &cs->lines);
            } else if (it->type == ITEM_TEXT) {
                chat_replay_text_item(cs, cols, it->text);
            }
        }

        /* Stats */
        if (turn->valid_stats) {
            char sbuf[256];
            streamer_format_footer(sbuf, sizeof sbuf, turn->pp_toks, turn->pp_speed,
                                   turn->gen_toks, turn->tg_speed,
                                   turn->spec_accept, turn->spec_draft,
                                   turn->mtp_accept, turn->mtp_draft,
                                   turn->ctx_pos, turn->max_ctx);
            fprintf(stdout, "\033[2m%s\033[0m\n", sbuf);
            line_tracker_push(&cs->lines, utf8_visible_cols(sbuf, (int)strlen(sbuf)));
        }
    }

    /* 2. Redraw current turn */
    if (cur_turn) {
        /* Prompt */
        fputs("\033[1;32m▶ \033[0m", stdout);
        if (cur_turn->user_prompt) fputs(cur_turn->user_prompt, stdout);
        fputc('\n', stdout);
        line_tracker_add_text(&cs->lines, cur_turn->user_prompt, 2, cols);

        /* Finished items in current turn */
        int text_idx = -1;
        int has_active_non_text = (st->in_think || in_tool_call || n_pending_calls > 0);
        for (int i = 0; i < cur_turn->n_items; i++) {
            turn_item *it = &cur_turn->items[i];
            if (it->type == ITEM_THINK) {
                int tlen = it->text ? (int)strlen(it->text) : 0;
                streamer_render_think_block_ex(stdout, cols, cs->is_light, cs->mode, it->text, tlen, it->duration, &cs->lines);
            } else if (it->type == ITEM_TOOL) {
                streamer_render_tool_call_ex(stdout, cols, cs->mode, &it->tc, it->tool_resp, &cs->lines);
            } else if (it->type == ITEM_TEXT) {
                if (i < cur_turn->n_items - 1 || has_active_non_text) {
                    chat_replay_text_item(cs, cols, it->text);
                } else {
                    text_idx = i;
                }
            }
        }

        /* Already-parsed pending tool calls waiting for EOS */
        if (pending_calls && n_pending_calls > 0) {
            st->disp_mode = cs->mode;
            st->cols = cols;
            for (int pi = 0; pi < n_pending_calls; pi++) {
                pending_calls[pi].tr.st = st;
                pending_calls[pi].tr.rendered_lines = 0;
                int tlines = tool_renderer_render(&pending_calls[pi].tr);
                pending_calls[pi].tr.rendered_lines = 0;
                for (int k = 0; k < tlines; k++) {
                    line_tracker_push(&cs->lines, cols > 4 ? cols / 2 : 40);
                }
            }
        }

        if (st->in_think && !st->raw) {
            st->disp_mode = cs->mode;
            st->cols = cols;
            st->is_light = cs->is_light;
            st->lt = &cs->lines;
            st->conv_lines = line_tracker_phys_rows(&cs->lines, cols);
            st->think_rendered_lines = 0;
            streamer_render_think(st);
        } else if (in_tool_call && !st->raw && pending_calls && n_pending_calls < 16) {
            st->disp_mode = cs->mode;
            st->cols = cols;
            st->is_light = cs->is_light;
            st->lt = &cs->lines;
            st->conv_lines = line_tracker_phys_rows(&cs->lines, cols);
            pending_calls[n_pending_calls].tr.st = st;
            pending_calls[n_pending_calls].tr.rendered_lines = 0;
            tool_renderer_render(&pending_calls[n_pending_calls].tr);
        } else {
            /* Re-initialize active streamer st and replay current text item */
            if (st->think_buf) {
                free(st->think_buf);
                st->think_buf = NULL;
            }
            chat_streamer new_st;
            streamer_init(&new_st, stdout, 1, 0, raw, pp_toks, pp_speed, ctx, get_pos_fn, session_ptr, t1);
            streamer_set_think_tags(&new_st,
                                    st->think_open ? st->think_open : (cs->fmt ? cs->fmt->think_open : NULL),
                                    st->think_close ? st->think_close : (cs->fmt ? cs->fmt->think_close : NULL));
            new_st.disp_mode = cs->mode;
            new_st.cols = cols;
            new_st.is_light = cs->is_light;
            new_st.lt = &cs->lines;
            new_st.conv_lines = line_tracker_phys_rows(&cs->lines, cols);
            new_st.total_lines = 0;
            new_st.gen = gen;
            new_st.spec_draft = st->spec_draft;
            new_st.spec_accept = st->spec_accept;
            new_st.mtp_draft = st->mtp_draft;
            new_st.mtp_accept = st->mtp_accept;
            new_st.on_think_finish_cb = st->on_think_finish_cb;
            new_st.think_finish_user = st->think_finish_user;
            fputs("\r\n\033[A\r", stdout);
            if (text_idx >= 0 && cur_turn->items[text_idx].text) {
                streamer_write(&new_st, cur_turn->items[text_idx].text, (int)strlen(cur_turn->items[text_idx].text));
            }
            new_st.on_text_cb = st->on_text_cb;
            new_st.text_user = st->text_user;
            *st = new_st;
            streamer_draw_footer(st, gen);
        }
    }
    term_sync_end(stdout, cs->sync_output);

    cs->conv_lines = line_tracker_phys_rows(&cs->lines, cols);
    int new_active = (st->in_think && !st->raw) ? st->think_rendered_lines
                   : ((in_tool_call && !st->raw && pending_calls && n_pending_calls < 16) ? pending_calls[n_pending_calls].tr.rendered_lines : 0);
    cs->scrolled_viewport = (term_rows > 1 && (cs->conv_lines + new_active) >= term_rows - 1) ? 1 : 0;
}

static int feed_text(lfm_session *s, const lfm_tok *tk, const char *str, float *lg, lfm_sampler *sp) {
    int cap = (int)strlen(str) + 16;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (!ids) return -1;
    int n = lfm_tok_encode(tk, str, -1, 1, ids, cap);
    if (sp && n > 0) lfm_sampler_accept_many(sp, ids, n);
    if (g_chat_ctx && n > 0) chat_push_tokens(g_chat_ctx, ids, n);
    int rc = (n > 0) ? lfm_forward(s, ids, n, lg) : (n == 0 ? 0 : -1);
    free(ids);
    return rc;
}

static int feed_prompt_progress(lfm_session *s, const lfm_tok *tk, const char **texts, int n_texts,
                                float *lg, chat_streamer *st, int max_ctx, lfm_sampler *sp) {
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
    if (g_chat_ctx && total_toks > 0) chat_push_tokens(g_chat_ctx, all_ids, total_toks);

    int chunk_size = lfm_session_batch(s);
    double t0 = streamer_now();

    if (st && st->tty && total_toks > chunk_size) {
        streamer_draw_pp_progress(st, 0, total_toks, t0, lfm_session_pos(s), max_ctx);
    }

    int rc = 0;
    for (int off = 0; off < total_toks; off += chunk_size) {
        if (g_stop) { rc = -1; break; }
        if (g_chat_ctx) {
            int n_toggle = check_ctrl_o();
            if (n_toggle > 0) {
                for (int k = 0; k < n_toggle; k++) {
                    g_chat_ctx->mode = (g_chat_ctx->mode + 1) % DISPLAY_MODE_COUNT;
                }
                if (st) {
                    st->disp_mode = g_chat_ctx->mode;
                    if (st->pp_cb) {
                        int cur = off + ((total_toks - off < chunk_size) ? (total_toks - off) : chunk_size);
                        st->pp_cb(st->pp_user, cur, total_toks, t0, lfm_session_pos(s), max_ctx);
                    }
                }
            }
        }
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

typedef struct {
    chat_streamer *st;
    lfm_session *s;
    int max_ctx;
    double t0;
} vis_prog_ctx;

static void on_vis_progress(void *user, int step, int total) {
    vis_prog_ctx *vp = (vis_prog_ctx *)user;
    if (vp && vp->st && vp->st->tty) {
        streamer_draw_pp_progress(vp->st, step, total, vp->t0, lfm_session_pos(vp->s), vp->max_ctx);
    }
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
    struct sigaction sa = { 0 }; sa.sa_handler = on_sigint; sigaction(SIGINT, &sa, NULL);

    chat_state cs;
    memset(&cs, 0, sizeof cs);
    cs.mode = DISPLAY_MODE_STANDARD;
    if (o->display) {
        display_mode_parse(o->display, &cs.mode);
    }
    cs.tty = tty;
    cs.think = think;
    cs.ngram = o->ngram;
    cs.mtp = mtp_on;
    cs.is_light = streamer_detect_light_theme();
    cs.sync_output = tty ? streamer_detect_sync_output() : 0;
    cs.cols = streamer_get_terminal_cols();
    g_chat_ctx = &cs;
    atexit(chat_term_restore);

    lfm_ckpt * history[128] = { 0 };
    int hist_lens[128] = { 0 };
    int n_hist = 0;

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
    cs.fmt = &fmt;

    int32_t bos = lfm_tok_add_bos(tk) ? lfm_tok_bos(tk) : -1;
    if (bos >= 0) {
        lfm_sampler_accept(&sp, bos);
        chat_push_token(&cs, bos);
        lfm_forward(s, &bos, 1, NULL);
    }
    int has_tools = (o->tools && !strcmp(o->tools, "read"));
    cs.has_tools = has_tools;
    if ((fmt.think_sys_marker && think) || has_tools || (o->system && *o->system)) {
        char sys_open[32];
        snprintf(sys_open, sizeof sys_open, fmt.turn_open_fmt, "system");
        feed_text(s, tk, sys_open, NULL, &sp);
        if (fmt.think_sys_marker && think) {
            feed_text(s, tk, fmt.think_sys_marker, NULL, &sp);
        }
        if (o->system && *o->system && fmt.style == LFM_CHAT_GEMMA4) {
            feed_text(s, tk, o->system, NULL, &sp);
        }
        if (has_tools) {
            feed_text(s, tk, tools_read_schema_for_style(fmt.style), NULL, &sp);
            if (fmt.style != LFM_CHAT_GEMMA4) feed_text(s, tk, "\n", NULL, &sp);
        }
        if (o->system && *o->system && fmt.style != LFM_CHAT_GEMMA4) {
            feed_text(s, tk, o->system, NULL, &sp);
        }
        feed_text(s, tk, fmt.turn_close, NULL, &sp);
    }
    lfm_ckpt *base_ckpt = lfm_ckpt_save(s);
    lfm_sampler base_sp = sp;
    int base_hist_len = cs.tok_hist_len;

    if (tty) {
        snprintf(cs.banner_prefix, sizeof cs.banner_prefix,
                 "lfmolith chat [%s, %d threads, ctx %d, temp %g, top-p %g, top-k %d, repeat-pen %g",
                 lfm_engine_kernel(e), lfm_engine_threads(e), ctx, temp, o->topp, o->topk, o->repeat_penalty);
        chat_print_banner(&cs, cs.cols);
        fflush(stdout);
        cs.conv_lines = line_tracker_phys_rows(&cs.lines, cs.cols);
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
        cs.cols = term_cols;
        if (line[0] == 0) {
            if (tty) {
                line_tracker_push(&cs.lines, 2);
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
            }
            free(line);
            continue;
        }
        if (tty) add_history(line);

        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) { free(line); break; }

        int lines_count_pre = cs.lines.count;
        int conv_lines_pre = cs.conv_lines;
        if (tty) {
            line_tracker_add_text(&cs.lines, line, 2, term_cols);
            cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
        }

        if (!strcmp(line, "/display") || !strncmp(line, "/display ", 9)) {
            if (!strcmp(line, "/display") || !strcmp(line, "/display next") || !strcmp(line, "/display cycle")) {
                cs.mode = (cs.mode + 1) % DISPLAY_MODE_COUNT;
            } else {
                const char *arg = line + 9;
                while (*arg == ' ') arg++;
                if (!strcmp(arg, "compact")) cs.mode = DISPLAY_MODE_COMPACT;
                else if (!strcmp(arg, "standard")) cs.mode = DISPLAY_MODE_STANDARD;
                else if (!strcmp(arg, "full")) cs.mode = DISPLAY_MODE_FULL;
                else {
                    if (tty) {
                        char ebuf[160];
                        snprintf(ebuf, sizeof ebuf, "[unknown display mode '%s'; use compact, standard, or full]", arg);
                        fprintf(stderr, "%s\n", ebuf);
                        line_tracker_push(&cs.lines, utf8_visible_cols(ebuf, (int)strlen(ebuf)));
                        cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
                    }
                    free(line);
                    continue;
                }
            }
            free(line);
            cs.show_mode_msg = 1;
            chat_redraw_conversation(&cs);
            continue;
        }
        if (!strcmp(line, "/lines")) {
            free(line);
            if (tty) {
                char lbuf[96];
                snprintf(lbuf, sizeof lbuf, "[conversation lines: %d]", cs.conv_lines);
                fprintf(stderr, "%s\n", lbuf);
                line_tracker_push(&cs.lines, utf8_visible_cols(lbuf, (int)strlen(lbuf)));
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
            }
            continue;
        }
        if (!strcmp(line, "/reset") || !strcmp(line, "/clear")) {
            free(line);
            clear_staged_images(staged_imgs, &n_staged);
            while (n_hist > 0) lfm_ckpt_free(history[--n_hist]);
            for (int t = 0; t < cs.n_turns; t++) turn_free(&cs.turns[t]);
            cs.n_turns = 0;
            cs.tok_hist_len = base_hist_len;
            lfm_ckpt_restore(s, base_ckpt);
            sp = base_sp;
            if (tty) {
                cs.show_mode_msg = 0;
                chat_redraw_conversation(&cs);
                char rbuf[96];
                snprintf(rbuf, sizeof rbuf, "[reset to pos %d]", lfm_session_pos(s));
                fprintf(stderr, "%s\n", rbuf);
                line_tracker_push(&cs.lines, utf8_visible_cols(rbuf, (int)strlen(rbuf)));
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
            } else {
                cs.conv_lines = 0;
            }
            continue;
        }
        if (!strcmp(line, "/undo")) {
            free(line);
            if (n_hist > 0) {
                n_hist--;
                lfm_ckpt *ck = history[n_hist];
                if (cs.n_turns > 0) {
                    turn_free(&cs.turns[--cs.n_turns]);
                }
                cs.tok_hist_len = hist_lens[n_hist];
                lfm_ckpt_restore(s, ck);
                lfm_ckpt_free(ck);
                lfm_sampler_reset(&sp);
                if (tty) {
                    cs.show_mode_msg = 0;
                    chat_redraw_conversation(&cs);
                    char ubuf[96];
                    snprintf(ubuf, sizeof ubuf, "[rewound to pos %d | lines %d]", lfm_session_pos(s), cs.conv_lines);
                    fprintf(stderr, "%s\n", ubuf);
                    line_tracker_push(&cs.lines, utf8_visible_cols(ubuf, (int)strlen(ubuf)));
                    cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
                }
            } else if (tty) {
                const char *nbuf = "[nothing to undo]";
                fprintf(stderr, "%s\n", nbuf);
                line_tracker_push(&cs.lines, utf8_visible_cols(nbuf, (int)strlen(nbuf)));
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
            }
            continue;
        }
        if (!strcmp(line, "/think")) {
            free(line);
            think = !think;
            cs.think = think;
            if (tty) {
                char tbuf[64];
                snprintf(tbuf, sizeof tbuf, "[thinking %s]", think ? "on" : "off");
                fprintf(stderr, "%s\n", tbuf);
                line_tracker_push(&cs.lines, utf8_visible_cols(tbuf, (int)strlen(tbuf)));
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
            }
            continue;
        }
        if (!strcmp(line, "/raw")) {
            free(line);
            raw = !raw;
            if (tty) {
                char rbuf[64];
                snprintf(rbuf, sizeof rbuf, "[raw output %s]", raw ? "on" : "off");
                fprintf(stderr, "%s\n", rbuf);
                line_tracker_push(&cs.lines, utf8_visible_cols(rbuf, (int)strlen(rbuf)));
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
            }
            continue;
        }
        if (!strncmp(line, "/raw ", 5)) {
            int val = parse_bool(line + 5);
            free(line);
            raw = val;
            if (tty) {
                char rbuf[64];
                snprintf(rbuf, sizeof rbuf, "[raw output %s]", raw ? "on" : "off");
                fprintf(stderr, "%s\n", rbuf);
                line_tracker_push(&cs.lines, utf8_visible_cols(rbuf, (int)strlen(rbuf)));
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
            }
            continue;
        }
        if (!strcmp(line, "/spec") || !strncmp(line, "/spec ", 6)) {
            int val = !strcmp(line, "/spec") ? !(cs.ngram || cs.mtp) : parse_bool(line + 6);
            free(line);
            cs.ngram = val;
            if (val) {
                int req = 1;
                if (init_mtp_for_session(m, s, o, &req, 0) >= 0) {
                    cs.mtp = req;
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
            }
            if (tty) {
                char sbuf[96];
                snprintf(sbuf, sizeof sbuf, "[speculative decoding: ngram %s, mtp %s]",
                         cs.ngram ? "on" : "off", cs.mtp ? "on" : "off");
                fprintf(stderr, "%s\n", sbuf);
                line_tracker_push(&cs.lines, utf8_visible_cols(sbuf, (int)strlen(sbuf)));
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
            }
            continue;
        }
        if (!strcmp(line, "/ngram") || !strncmp(line, "/ngram ", 7)) {
            int val = !strcmp(line, "/ngram") ? !cs.ngram : parse_bool(line + 7);
            free(line);
            cs.ngram = val;
            if (cs.ngram)
                ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
            if (tty) {
                char sbuf[64];
                snprintf(sbuf, sizeof sbuf, "[ngram speculative decoding %s]", cs.ngram ? "on" : "off");
                fprintf(stderr, "%s\n", sbuf);
                line_tracker_push(&cs.lines, utf8_visible_cols(sbuf, (int)strlen(sbuf)));
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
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
                if (cs.mtp) {
                    max_mtp = o->mtp_draft > 0 ? o->mtp_draft : lfm_mtp_default_draft(m);
                    if (max_mtp > 15) max_mtp = 15;
                    if (max_mtp > max_verify) max_verify = max_mtp;
                    ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
                }
            } else {
                lfm_session_set_mtp(s, 0);
                cs.mtp = 0;
            }
            if (tty) {
                char sbuf[96];
                snprintf(sbuf, sizeof sbuf, "[MTP speculative decoding %s]", cs.mtp ? "on" : "off");
                fprintf(stderr, "%s\n", sbuf);
                line_tracker_push(&cs.lines, utf8_visible_cols(sbuf, (int)strlen(sbuf)));
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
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
                fprintf(stderr, "%s\n", ibuf);
                line_tracker_push(&cs.lines, utf8_visible_cols(ibuf, (int)strlen(ibuf)));
                if (show_preview) {
                    int img_rows = term_show_image(&preview, term_cols);
                    for (int r = 0; r < img_rows; r++) line_tracker_push(&cs.lines, 1);
                }
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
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
                fprintf(stderr, "%s\n", hmsg);
                line_tracker_add_text(&cs.lines, hmsg, 0, term_cols);
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
            }
            continue;
        }

        chat_turn cur_turn;
        memset(&cur_turn, 0, sizeof cur_turn);
        cur_turn.user_prompt = strdup(line);

        lfm_ckpt *turn_ck = lfm_ckpt_save(s);
        int pos0 = lfm_session_pos(s);
        chat_streamer st_pp;
        memset(&st_pp, 0, sizeof st_pp);
        st_pp.out = stdout;
        st_pp.tty = tty;
        st_pp.raw = raw;
        st_pp.disp_mode = cs.mode;
        if (tty) { fputs("\r\n\033[A\r", stdout); fflush(stdout); }
        const char *uopen = chat_user_open(&fmt);
        const char *p_texts[3] = {
            uopen,
            line,
            chat_user_to_asst_suffix(&fmt, think)
        };
        if (tty) chat_term_enter_raw();
        double t0 = now();
        int rc = 0;
        if (n_staged > 0 && vis) {
            rc = feed_text(s, tk, uopen, NULL, &sp);
            int32_t vs_tok = -1, ve_tok = -1;
            lfm_tok_encode(tk, "<|vision_start|>", 16, 1, &vs_tok, 1);
            lfm_tok_encode(tk, "<|vision_end|>", 14, 1, &ve_tok, 1);
            for (int ii = 0; ii < n_staged && rc == 0; ii++) {
                lfm_image im = { 0 };
                float *embd = NULL; int nv = 0;
                vis_prog_ctx vp = { &st_pp, s, ctx, streamer_now() };
                lfm_vision_set_progress(vis, tty ? on_vis_progress : NULL, &vp);
                if (lfm_image_load_file(staged_imgs[ii].path, &im) != 0 ||
                    lfm_vision_encode(vis, &im, &embd, &nv, NULL, NULL) != 0) {
                    lfm_vision_set_progress(vis, NULL, NULL);
                    lfm_image_free(&im); free(embd); rc = -1; break;
                }
                lfm_vision_set_progress(vis, NULL, NULL);
                lfm_image_free(&im);
                if (vs_tok >= 0) {
                    lfm_sampler_accept(&sp, vs_tok); chat_push_token(&cs, vs_tok);
                    rc = lfm_forward(s, &vs_tok, 1, NULL);
                }
                if (rc == 0 && nv > 0) {
                    const int E = m->cfg.n_embd;
                    const int chunk_size = lfm_session_batch(s);
                    double t_ep = streamer_now();
                    if (tty) streamer_draw_pp_progress(&st_pp, 0, nv, t_ep, lfm_session_pos(s), ctx);
                    for (int off = 0; off < nv; off += chunk_size) {
                        if (g_stop) { rc = -1; break; }
                        int n_toggle = check_ctrl_o();
                        if (n_toggle > 0) {
                            for (int k = 0; k < n_toggle; k++)
                                cs.mode = (cs.mode + 1) % DISPLAY_MODE_COUNT;
                            st_pp.disp_mode = cs.mode;
                        }
                        int cn = (nv - off < chunk_size) ? (nv - off) : chunk_size;
                        rc = lfm_forward_embd(s, embd + (size_t)off * E, cn, NULL);
                        if (rc) break;
                        if (tty) streamer_draw_pp_progress(&st_pp, off + cn, nv, t_ep, lfm_session_pos(s), ctx);
                    }
                }
                if (rc == 0 && ve_tok >= 0) {
                    lfm_sampler_accept(&sp, ve_tok); chat_push_token(&cs, ve_tok);
                    rc = lfm_forward(s, &ve_tok, 1, NULL);
                }
                free(embd);
            }
            if (rc == 0) {
                const char *tail_texts[2] = { line, p_texts[2] };
                rc = feed_prompt_progress(s, tk, tail_texts, 2, lg, &st_pp, ctx, &sp);
            }
            clear_staged_images(staged_imgs, &n_staged);
        } else {
            rc = feed_prompt_progress(s, tk, p_texts, 3, lg, &st_pp, ctx, &sp);
        }
        free(line);
        double t1 = now();
        int pp_toks = lfm_session_pos(s) - pos0;
        if (rc) {
            if (tty) chat_term_restore();
            if (tty) fputs("\0337\r\n\033[2K\0338", stdout);
            char ebuf[128];
            snprintf(ebuf, sizeof ebuf, "[context overflow or error (%d); use /reset or /undo]", rc);
            fprintf(stderr, "%s\n", ebuf);
            if (tty) {
                line_tracker_push(&cs.lines, utf8_visible_cols(ebuf, (int)strlen(ebuf)));
                cs.conv_lines = line_tracker_phys_rows(&cs.lines, term_cols);
            } else {
                cs.lines.count = lines_count_pre;
                cs.conv_lines = conv_lines_pre;
            }
            turn_free(&cur_turn);
            lfm_ckpt_restore(s, turn_ck); lfm_ckpt_free(turn_ck);
            continue;
        }
        if (n_hist < 128) {
            hist_lens[n_hist] = cs.tok_hist_len;
            history[n_hist++] = turn_ck;
        } else {
            lfm_ckpt_free(turn_ck);
        }

        chat_streamer st;
        double pp_speed0 = (t1 > t0) ? (pp_toks / (t1 - t0)) : 0.0;
        int init_think = (fmt.style == LFM_CHAT_GEMMA4) ? 0 : think;
        streamer_init(&st, stdout, tty, init_think, raw, pp_toks, pp_speed0, ctx, (int (*)(const void *))lfm_session_pos, s, t1);
        streamer_set_think_tags(&st, fmt.think_open, fmt.think_close);
        st.disp_mode = cs.mode;
        st.lt = &cs.lines;
        st.conv_lines = cs.conv_lines;
        st.on_think_finish_cb = on_turn_think_finish;
        st.think_finish_user = &cur_turn;
        if (tty && !raw) {
            st.on_text_cb = on_turn_text_finish;
            st.text_user = &cur_turn;
        }

        int gen = 0, hit_eos = 0;
        int in_tool_call = 0;
        pending_call_t pending_calls[16];
        int n_pending_calls = 0;
        char tc_buf[4096];
        int tc_len = 0;
        tc_buf[0] = 0;
        for (; !g_stop; gen++) {
            if (tty && !raw) {
                int n_toggle = check_ctrl_o();
                int cur_cols = streamer_get_terminal_cols();
                int resized = (cur_cols >= 10 && cur_cols != cs.cols);
                if (n_toggle > 0 || resized) {
                    for (int k = 0; k < n_toggle; k++) {
                        cs.mode = (cs.mode + 1) % DISPLAY_MODE_COUNT;
                    }
                    st.disp_mode = cs.mode;
                    chat_redraw_during_gen(&cs, &cur_turn, &st, pending_calls, n_pending_calls, in_tool_call,
                                           raw, pp_toks, (t1 > t0) ? (pp_toks / (t1 - t0)) : 0.0, ctx,
                                           (int (*)(const void *))lfm_session_pos, s, t1, gen);
                }
            }
            st.gen = gen;
            int32_t tok = lfm_sample(&sp, lg, V);
            int is_eos = lfm_tok_is_eos(tk, tok);
            int is_tool_yield = (has_tools && n_pending_calls > 0 && tc_yield_tok >= 0 && tok == tc_yield_tok);
            if ((is_eos || is_tool_yield) && !in_tool_call) {
                if (is_eos && tty && st.in_think) {
                    /* If model hits EOS while still inside think block, close think tag
                     * and feed think_close + newline to give the model a chance to generate its answer. */
                    char close_buf[32];
                    snprintf(close_buf, sizeof close_buf, "%s\n", fmt.think_close);
                    streamer_finish_think(&st);
                    if (feed_text(s, tk, close_buf, lg, &sp) != 0) {
                        gen++; hit_eos = 1; break;
                    }
                    continue;
                }
                if (n_pending_calls > 0) {
                    /* Process pending tool calls one by one and feed responses in correct order */
                    char *pending_res[16] = { 0 };
                    int trc = 0;
                    for (int pi = 0; pi < n_pending_calls; pi++) {
                        pending_res[pi] = malloc(65536);
                        if (!pending_res[pi]) { trc = -1; break; }
                        tools_execute(&pending_calls[pi].tc, pending_res[pi], 65536);
                        turn_add_tool(&cur_turn, &pending_calls[pi].tc, pending_res[pi], 0, 0.0);
                    }

                    if (!trc && tty && !raw) {
                        /* Redraw so in-flight ○ tool lines are updated to completed ● with previews */
                        chat_redraw_during_gen(&cs, &cur_turn, &st, NULL, 0, 0, raw, pp_toks,
                                               (t1 > t0) ? (pp_toks / (t1 - t0)) : 0.0, ctx,
                                               (int (*)(const void *))lfm_session_pos, s, t1, gen);
                    } else if (st.raw || !tty) {
                        if (fmt.style == LFM_CHAT_GEMMA4) {
                            for (int pi = 0; pi < n_pending_calls; pi++) {
                                fprintf(stdout, "<|tool_response>response:%s{value:<|\"|>%s<|\"|>}<tool_response|>",
                                        pending_calls[pi].tc.func_name, pending_res[pi] ? pending_res[pi] : "");
                            }
                            if (think) {
                                fputs("\033[2m", stdout);
                                fputs(fmt.think_open, stdout);
                            }
                        } else if (fmt.style == LFM_CHAT_QWEN35) {
                            fputs("<|im_end|>\n<|im_start|>user\n", stdout);
                            for (int pi = 0; pi < n_pending_calls; pi++) {
                                fputs(pi == 0 ? "<tool_response>\n" : "\n<tool_response>\n", stdout);
                                if (pending_res[pi]) {
                                    fputs(pending_res[pi], stdout);
                                    size_t rlen = strlen(pending_res[pi]);
                                    if (rlen == 0 || pending_res[pi][rlen - 1] != '\n') fputc('\n', stdout);
                                }
                                fputs("</tool_response>", stdout);
                            }
                            fputs("<|im_end|>\n", stdout);
                            if (think) fputs("<|im_start|>assistant\n\033[2m<think>\n", stdout);
                            else fputs("<|im_start|>assistant\n<think>\n\n</think>\n\n", stdout);
                        } else {
                            for (int pi = 0; pi < n_pending_calls; pi++) {
                                fputs(pi == 0 ? "<|im_end|>\n<|im_start|>tool\n<tool_response>\n"
                                              : "<|im_start|>tool\n<tool_response>\n", stdout);
                                if (pending_res[pi]) {
                                    fputs(pending_res[pi], stdout);
                                    size_t rlen = strlen(pending_res[pi]);
                                    if (rlen == 0 || pending_res[pi][rlen - 1] != '\n') fputc('\n', stdout);
                                }
                                fputs("</tool_response><|im_end|>\n", stdout);
                            }
                            if (think) fputs("<|im_start|>assistant\n\033[2m<think>", stdout);
                            else fputs("<|im_start|>assistant\n<think></think>", stdout);
                        }
                        fflush(stdout);
                    }

                    /* Feed each tool response back to the model in order */
                    int total_pp_toks = 0;
                    double t_pp_start = now();
                    for (int pi = 0; pi < n_pending_calls && !trc; pi++) {
                        int pos_pp0 = lfm_session_pos(s);
                        if (fmt.style == LFM_CHAT_GEMMA4) {
                            char thdr[128];
                            snprintf(thdr, sizeof thdr, "<|tool_response>response:%s{value:<|\"|>", pending_calls[pi].tc.func_name);
                            const char *t_texts[3] = { thdr, pending_res[pi] ? pending_res[pi] : "", "<|\"|>}<tool_response|>" };
                            trc = feed_prompt_progress(s, tk, t_texts, 3, lg, &st, ctx, &sp);
                        } else if (fmt.style == LFM_CHAT_QWEN35) {
                            const char *open_s = (pi == 0) ? "<|im_end|>\n<|im_start|>user\n<tool_response>\n"
                                                           : "\n<tool_response>\n";
                            const char *close_s = (pi + 1 == n_pending_calls) ? "\n</tool_response><|im_end|>\n"
                                                                              : "\n</tool_response>";
                            const char *t_texts[3] = { open_s, pending_res[pi] ? pending_res[pi] : "", close_s };
                            trc = feed_prompt_progress(s, tk, t_texts, 3, lg, &st, ctx, &sp);
                        } else {
                            const char *t_texts[3] = {
                                pi == 0 ? "<|im_end|>\n<|im_start|>tool\n<tool_response>\n" : "<|im_start|>tool\n<tool_response>\n",
                                pending_res[pi] ? pending_res[pi] : "",
                                "\n</tool_response><|im_end|>\n"
                            };
                            trc = feed_prompt_progress(s, tk, t_texts, 3, lg, &st, ctx, &sp);
                        }
                        total_pp_toks += (lfm_session_pos(s) - pos_pp0);
                    }

                    /* Feed assistant continuation prompt */
                    if (!trc) {
                        const char *asst_start = chat_asst_continue(&fmt, think);
                        if (asst_start) {
                            int pos_pp0 = lfm_session_pos(s);
                            trc = feed_prompt_progress(s, tk, &asst_start, 1, lg, &st, ctx, &sp);
                            total_pp_toks += (lfm_session_pos(s) - pos_pp0);
                        }
                    }

                    double t_pp_end = now();
                    double pp_dt = t_pp_end - t_pp_start;
                    double pp_speed = (pp_dt > 0.0) ? total_pp_toks / pp_dt : 0.0;

                    for (int pi = 0; pi < n_pending_calls; pi++) {
                        free(pending_res[pi]);
                        free(pending_calls[pi].raw_xml);
                    }
                    n_pending_calls = 0;

                    if (trc) {
                        if (tty) {
                            fputs("\0337\r\n\033[2K\0338", stdout);
                            const char *tovf = "[context overflow during tool response]";
                            fprintf(stderr, "%s\n", tovf);
                            line_tracker_push(&cs.lines, utf8_visible_cols(tovf, (int)strlen(tovf)));
                        }
                        break;
                    }

                    streamer_on_tool_call_end(&st, think, total_pp_toks, pp_speed);
                    continue;
                }
                gen++; hit_eos = 1; break;
            }
            char buf[256];
            int bl = lfm_tok_decode(tk, tok, 1, buf, sizeof buf);
            if (bl < 0) bl = 0;
            buf[bl] = 0;

            int just_started_tool = 0;
            if (has_tools && !in_tool_call) {
                const char *tc_in_buf = strstr(buf, fmt.tool_open);
                if ((tc_start_tok >= 0 && tok == tc_start_tok) || tc_in_buf != NULL) {
                    in_tool_call = 1;
                    just_started_tool = 1;
                    tc_len = 0;
                    tc_buf[0] = 0;
                    if (tc_in_buf) {
                        size_t offset = (size_t)(tc_in_buf - buf);
                        if (offset > 0 && !st.in_think) {
                            turn_add_text(&cur_turn, buf, (int)offset);
                            streamer_write(&st, buf, (int)offset);
                        }
                        if (bl > (int)offset) {
                            memcpy(tc_buf, tc_in_buf, (size_t)(bl - offset));
                            tc_len = bl - (int)offset;
                            tc_buf[tc_len] = 0;
                        }
                    } else {
                        size_t olen = strlen(fmt.tool_open);
                        if (olen >= sizeof tc_buf) olen = sizeof tc_buf - 1;
                        memcpy(tc_buf, fmt.tool_open, olen);
                        tc_len = (int)olen;
                        tc_buf[tc_len] = 0;
                    }
                    if (st.in_think) {
                        if (st.raw || !tty) {
                            fprintf(stdout, "%s\033[0m\n", fmt.think_close);
                            fflush(stdout);
                        }
                        streamer_finish_think(&st);
                    }
                    streamer_on_tool_call_start(&st);
                    if (!st.raw && tty) {
                        if (n_pending_calls < 16) {
                            tool_renderer_init(&pending_calls[n_pending_calls].tr, &st);
                            pending_calls[n_pending_calls].tr.in_flight = 1;
                            if (tc_len > 0) tool_renderer_update_stream(&pending_calls[n_pending_calls].tr, tc_buf);
                        }
                    }
                }
            }

            if (in_tool_call) {
                if (!just_started_tool && !is_eos && tc_len + bl < (int)sizeof(tc_buf) - 1) {
                    memcpy(tc_buf + tc_len, buf, (size_t)bl);
                    tc_len += bl;
                    tc_buf[tc_len] = 0;
                }
                if (!st.raw && tty) {
                    if (n_pending_calls < 16) {
                        tool_renderer_update_stream(&pending_calls[n_pending_calls].tr, tc_buf);
                    }
                } else if (tty) {
                    for (int i = 0; i < bl; i++) {
                        if (buf[i] == '\n') {
                            st.total_lines++;
                            st.conv_lines++;
                            line_tracker_push(&cs.lines, 40);
                        }
                    }
                    fputs("\033[36m", stdout);
                    fwrite(buf, 1, (size_t)bl, stdout);
                    fputs("\033[0m", stdout);
                    fflush(stdout);
                } else {
                    for (int i = 0; i < bl; i++) {
                        if (buf[i] == '\n') { st.total_lines++; st.conv_lines++; }
                    }
                    fwrite(buf, 1, (size_t)bl, stdout);
                    fflush(stdout);
                }
                chat_push_token(&cs, tok);
                if (lfm_forward(s, &tok, 1, lg)) break;

                int tool_ended = (is_eos || (tc_end_tok >= 0 && tok == tc_end_tok) || strstr(tc_buf, fmt.tool_close) != NULL);
                if (tool_ended) {
                    in_tool_call = 0;
                    tool_call tc;
                    int parsed = tools_parse_call(tc_buf, &tc);
                    if (!parsed && tools_parse_streaming(tc_buf, &tc) && tc.func_name[0]) {
                        parsed = 1;
                    }
                    if (parsed && n_pending_calls < 16) {
                        pending_calls[n_pending_calls].tc = tc;
                        pending_calls[n_pending_calls].raw_xml = strdup(tc_buf);
                        if (!st.raw && tty) {
                            int tlines = tool_renderer_render(&pending_calls[n_pending_calls].tr);
                            st.total_lines += tlines;
                            st.conv_lines += tlines;
                            for (int k = 0; k < tlines; k++) {
                                line_tracker_push(&cs.lines, cs.cols > 4 ? cs.cols / 2 : 40);
                            }
                            pending_calls[n_pending_calls].tr.rendered_lines = 0;
                        }
                        n_pending_calls++;
                    } else if (!st.raw && tty && n_pending_calls < 16 && pending_calls[n_pending_calls].tr.in_flight) {
                        tool_renderer_finish(&pending_calls[n_pending_calls].tr);
                    }
                    tc_len = 0;
                    tc_buf[0] = 0;
                }
                continue;
            }

            chat_emit_token_text(&st, &cur_turn, buf, bl, in_tool_call, n_pending_calls);
            chat_push_token(&cs, tok);

            if ((!cs.ngram && !cs.mtp) || in_tool_call || n_pending_calls > 0 || !spec_lg || !conv_snaps) {
                if (lfm_forward(s, &tok, 1, lg)) break;
                if (tty) {
                    double tn = now();
                    if (gen == 0 || tn - st.t_last_stat >= 0.08) {
                        streamer_draw_footer(&st, gen + 1);
                    }
                }
                continue;
            }

            int max_rem = ctx - 1 - lfm_session_pos(s);
            if (max_rem <= 0) {
                if (lfm_forward(s, &tok, 1, lg)) break;
                if (tty) {
                    double tn = now();
                    if (gen == 0 || tn - st.t_last_stat >= 0.08) streamer_draw_footer(&st, gen + 1);
                }
                continue;
            }

            int32_t drafts[16];
            int K = 0, used_mtp = 0;
            if (cs.ngram) {
                K = lfm_prompt_lookup_draft(cs.tok_hist, cs.tok_hist_len, ngram, max_draft, drafts);
            }
            if (K <= 0 && cs.mtp && lfm_session_has_mtp(s)) {
                int lim = max_mtp < max_rem ? max_mtp : max_rem;
                float p_min = o->mtp_p_min >= 0.0f ? o->mtp_p_min : (max_mtp > 1 ? 0.5f : 0.0f);
                K = lfm_mtp_draft(s, tok, lim, p_min, drafts);
                if (K > 0) used_mtp = 1;
            }
            if (K > max_rem) K = max_rem;
            for (int k = 0; k < K; k++) {
                if (lfm_tok_is_eos(tk, drafts[k]) ||
                    (has_tools && ((tc_start_tok >= 0 && drafts[k] == tc_start_tok) ||
                                   (tc_yield_tok >= 0 && drafts[k] == tc_yield_tok)))) {
                    K = k;
                    break;
                }
            }
            if (K <= 0) {
                if (lfm_forward(s, &tok, 1, lg)) break;
                if (tty) {
                    double tn = now();
                    if (gen == 0 || tn - st.t_last_stat >= 0.08) streamer_draw_footer(&st, gen + 1);
                }
                continue;
            }

            int32_t batch[20];
            batch[0] = tok;
            for (int k = 0; k < K; k++) batch[k + 1] = drafts[k];
            int batch_n = K + 1;
            int pos_before = lfm_session_pos(s);

            if (lfm_forward_spec(s, batch, batch_n, spec_lg, conv_snaps)) break;
            if (used_mtp) st.mtp_draft += K;
            else st.spec_draft += K;

            int accepted = 0, rolled_back = 0;
            for (int i = 0; i < K; i++) {
                float *cur_lg = spec_lg + (size_t)i * V;

                /* Save sampler state & penalized values to allow clean rollback on mismatch */
                lfm_sampler sp_snap = sp;
                float saved_vals[LFM_SAMPLER_MAX_PREV];
                int saved_toks[LFM_SAMPLER_MAX_PREV];
                int n_saved = 0;
                if (sp.repeat_penalty != 1.0f && sp.penalty_last_n > 0 && sp.n_prev > 0) {
                    int n_check = sp.n_prev < sp.penalty_last_n ? sp.n_prev : sp.penalty_last_n;
                    for (int p = 0; p < n_check; p++) {
                        int pidx = (sp.prev_head - 1 - p + LFM_SAMPLER_MAX_PREV) % LFM_SAMPLER_MAX_PREV;
                        int32_t pt = sp.prev[pidx];
                        if (pt >= 0 && pt < V) {
                            saved_toks[n_saved] = pt;
                            saved_vals[n_saved] = cur_lg[pt];
                            n_saved++;
                        }
                    }
                }

                int32_t pred = lfm_sample(&sp, cur_lg, V);
                if (pred == drafts[i]) {
                    accepted++;
                    if (used_mtp) st.mtp_accept++;
                    else st.spec_accept++;
                    gen++;
                    chat_push_token(&cs, pred);
                    char dbuf[256];
                    int dbl = lfm_tok_decode(tk, pred, 1, dbuf, sizeof dbuf);
                    if (dbl < 0) dbl = 0;
                    dbuf[dbl] = 0;
                    chat_emit_token_text(&st, &cur_turn, dbuf, dbl, in_tool_call, n_pending_calls);
                    st.gen = gen;
                    if (tty) {
                        double tn = now();
                        if (tn - st.t_last_stat >= 0.08) streamer_draw_footer(&st, gen + 1);
                    }
                } else {
                    /* Restore sampler state & logits on mismatch */
                    sp = sp_snap;
                    for (int p = 0; p < n_saved; p++) {
                        cur_lg[saved_toks[p]] = saved_vals[p];
                    }
                    int last_idx = accepted;
                    lfm_session_rollback(s, pos_before + last_idx + 1,
                                         conv_snaps + (size_t)last_idx * (conv_bytes / sizeof(float)));
                    lfm_mtp_on_accept(s, batch, last_idx + 1);
                    rolled_back = 1;
                    memcpy(lg, cur_lg, sizeof(float) * (size_t)V);
                    break;
                }
            }
            if (!rolled_back && accepted == K) {
                lfm_mtp_on_accept(s, batch, K + 1);
                memcpy(lg, spec_lg + (size_t)K * V, sizeof(float) * (size_t)V);
            }
        }
        for (int pi = 0; pi < n_pending_calls; pi++) {
            free(pending_calls[pi].raw_xml);
        }
        double t2 = now();
        streamer_finish(&st);
        if (tty) chat_term_restore();

        int has_text = 0;
        for (int i = 0; i < cur_turn.n_items; i++) {
            if (cur_turn.items[i].type == ITEM_TEXT && cur_turn.items[i].text && cur_turn.items[i].text[0]) {
                has_text = 1;
                break;
            }
        }
        if (!has_text && cur_turn.n_items > 0 && cur_turn.items[cur_turn.n_items - 1].type == ITEM_THINK) {
            turn_item *last_it = &cur_turn.items[cur_turn.n_items - 1];
            if (last_it->text && last_it->text[0]) {
                last_it->type = ITEM_TEXT;
                if (tty && !raw) {
                    if (cs.n_turns < 128) {
                        cs.turns[cs.n_turns] = cur_turn;
                        cs.n_turns++;
                        cs.show_mode_msg = 0;
                        chat_redraw_conversation(&cs);
                        cs.n_turns--;
                        st.conv_lines = cs.conv_lines;
                    }
                }
            }
        }

        if (g_stop && tty) {
            const char *imsg = "[interrupted]";
            fprintf(stderr, "%s\n", imsg);
            line_tracker_push(&cs.lines, utf8_visible_cols(imsg, (int)strlen(imsg)));
        } else if (!hit_eos && tty) {
            char smsg[96];
            snprintf(smsg, sizeof smsg, "[stopped: context full (%d)]", ctx);
            fprintf(stderr, "%s\n", smsg);
            line_tracker_push(&cs.lines, utf8_visible_cols(smsg, (int)strlen(smsg)));
        }
        feed_text(s, tk, fmt.turn_close, NULL, &sp);
        if (tty) {
            int stat_pp_toks = (st.pp_toks > 0) ? st.pp_toks : pp_toks;
            double stat_pp_speed = (st.pp_toks > 0) ? st.pp_speed : ((t1 > t0) ? (pp_toks / (t1 - t0)) : 0.0);
            char sbuf[256];
            streamer_format_footer(sbuf, sizeof sbuf, stat_pp_toks, stat_pp_speed,
                                   gen, gen > 0 ? gen / (t2 - t1) : 0.0,
                                   st.spec_accept, st.spec_draft,
                                   st.mtp_accept, st.mtp_draft,
                                   lfm_session_pos(s), ctx);
            fprintf(stdout, "\033[2m%s\033[0m\n", sbuf);
            fflush(stdout);
            line_tracker_push(&cs.lines, utf8_visible_cols(sbuf, (int)strlen(sbuf)));
        }
        cs.conv_lines = line_tracker_phys_rows(&cs.lines, cs.cols);
        int term_rows = streamer_get_terminal_rows();
        if (term_rows > 1 && cs.conv_lines >= term_rows - 1) {
            cs.scrolled_viewport = 1;
        }
        cur_turn.pp_toks = (st.pp_toks > 0) ? st.pp_toks : pp_toks;
        cur_turn.pp_speed = (st.pp_toks > 0) ? st.pp_speed : ((t1 > t0) ? (pp_toks / (t1 - t0)) : 0.0);
        cur_turn.gen_toks = gen;
        cur_turn.tg_speed = gen > 0 ? gen / (t2 - t1) : 0.0;
        cur_turn.spec_draft = st.spec_draft;
        cur_turn.spec_accept = st.spec_accept;
        cur_turn.mtp_draft = st.mtp_draft;
        cur_turn.mtp_accept = st.mtp_accept;
        cur_turn.ctx_pos = lfm_session_pos(s);
        cur_turn.max_ctx = ctx;
        cur_turn.valid_stats = tty ? 1 : 0;
        if (cs.n_turns < 128) {
            cs.turns[cs.n_turns++] = cur_turn;
        } else {
            turn_free(&cur_turn);
        }
        if (g_stop) break;
    }

    for (int t = 0; t < cs.n_turns; t++) turn_free(&cs.turns[t]);
    line_tracker_free(&cs.lines);
    g_chat_ctx = NULL;

    if (hist_path[0]) {
        write_history(hist_path);
        history_truncate_file(hist_path, 1000);
    }
    while (n_hist > 0) lfm_ckpt_free(history[--n_hist]);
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
                    tool_call tc;
                    int parsed = tools_parse_call(tc_buf, &tc);
                    if (!parsed && tools_parse_streaming(tc_buf, &tc) && tc.func_name[0]) {
                        parsed = 1;
                    }
                    tc_len = 0;
                    tc_buf[0] = 0;
                    if (parsed) {
                        char *res = malloc(65536);
                        if (!res) break;
                        tools_execute(&tc, res, 65536);
                        turn_step++;
                        int trc = 0;
                        if (fmt.style == LFM_CHAT_GEMMA4) {
                            char thdr[128];
                            snprintf(thdr, sizeof thdr, "<|tool_response>response:%s{value:<|\"|>", tc.func_name);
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
                        if (trc) break;
                        in_think = think ? 1 : 0;
                        tail_len = 0;
                        think_tail[0] = 0;
                    } else if (is_eos) {
                        hit_eos = 1;
                        break;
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
