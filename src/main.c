#define _GNU_SOURCE
#include "engine.h"
#include "pool.h"
#include "arch_profile.h"
#include "tok.h"
#include "chat_fmt.h"
#include "streamer.h"
#include "cli_opts.h"
#include "chat_ui.h"
#include "cmd_bench.h"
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
        "  ocr     Transcribe an image to Markdown with LightOnOCR\n"
        "  chat    Interactive multi-turn ChatML REPL with /undo, /reset, /think\n"
        "  serve   Start an OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models)\n"
        "  bench   Measure prompt processing (pp) and token generation (tg) speed\n"
        "  logits  Dump token IDs or full-vocabulary logits for oracle verification\n"
        "  debug   Development/debug tools (e.g. debug markdown-renderer)\n\n"
        "Environment:\n"
        "  LFMX_KERNEL=ref|avx2|vnni   Override quantized CPU dot-product kernel\n"
        "  LFMX_GPU=auto|0|1|force     Control Intel Level Zero XMX GPU acceleration\n");
}

static int is_help(const char *s) { return s && (!strcmp(s, "-h") || !strcmp(s, "--help") || !strcmp(s, "help")); }

int parse_ids(const char *s, int32_t **out) {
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

int parse_bool(const char *v) {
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

static int is_repack_exps_val(const char *s) {
    if (!s || !*s) return 0;
    return !strcasecmp(s, "auto") || !strcasecmp(s, "off") || !strcasecmp(s, "core") || !strcasecmp(s, "all");
}

static int parse_repack_exps_mode(const char *v) {
    if (!v || !*v || !strcasecmp(v, "auto")) return LFM_REPACK_EXPS_AUTO;
    if (!strcasecmp(v, "off"))  return LFM_REPACK_EXPS_OFF;
    if (!strcasecmp(v, "core")) return LFM_REPACK_EXPS_CORE;
    if (!strcasecmp(v, "all"))  return LFM_REPACK_EXPS_ALL;
    return -1;
}

static int is_think_cli_val(const char *s) {
    if (!s || !*s) return 0;
    static const char * const names[] = {
        "off", "none", "on", "unlimited", "minimal", "low", "medium",
        "high", "xhigh", "max", "default", "true", "false"
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (!strcasecmp(s, names[i])) return 1;
    }
    const char *p = s;
    if (*p == '+' || *p == '-') p++;
    if (!isdigit((unsigned char)*p)) return 0;
    int dots = 0;
    for (; *p; p++) {
        if (*p == '.') { if (++dots > 1) return 0; }
        else if (!isdigit((unsigned char)*p)) return 0;
    }
    return 1;
}

static void apply_think_cli_val(opts *o, const char *v) {
    if (!v || !*v) return;
    if (!strcasecmp(v, "off") || !strcasecmp(v, "none") || !strcasecmp(v, "false") || !strcmp(v, "0") || !strcmp(v, "0%")) {
        o->think = 0;
        o->think_effort = "off";
        o->think_budget = 0;
        return;
    }
    if (!strcasecmp(v, "true") || !strcasecmp(v, "on") || !strcasecmp(v, "unlimited") ||
        !strcasecmp(v, "default") || !strcmp(v, "-1")) {
        o->think = 1;
        o->think_effort = NULL;
        o->think_budget = -1;
        return;
    }
    o->think = 1;
    int tok_budget = 0;
    if (lfm_parse_tok_budget(v, &tok_budget) == 0 && tok_budget > 0) {
        o->think_budget = tok_budget;
        o->think_effort = v;
        return;
    }
    o->think_effort = v;
}

enum {
    CMD_OCR       = 1u << 0,
    CMD_RUN       = 1u << 1,
    CMD_CHAT      = 1u << 2,
    CMD_SERVE     = 1u << 3,
    CMD_BENCH     = 1u << 4,
    CMD_LOGITS    = 1u << 5,
    CMD_DEBUG_TPS = 1u << 6,
};

typedef enum {
    SEC_OCR = 0,
    SEC_PROMPT,
    SEC_CHAT,
    SEC_SERVE,
    SEC_BENCH,
    SEC_LOGITS,
    SEC_SAMPLING,
    SEC_ENGINE,
    SEC_SPEC,
    SEC_COUNT
} cli_section_t;

typedef enum {
    OPT_BOOL_PAIR,
    OPT_INT,
    OPT_FLOAT,
    OPT_U64,
    OPT_STR,
    OPT_CUSTOM
} cli_opt_kind;

enum {
    OPT_F_INHERIT_NEG1 = 1u << 0,
    OPT_F_OFF_ZERO     = 1u << 1,
    OPT_F_OFF_ONE      = 1u << 2,
    OPT_F_AUTO_ZERO    = 1u << 3,
    OPT_F_NO_CLEARS    = 1u << 4,
    OPT_F_BOOL_PAIR    = 1u << 5,
    OPT_F_OPT_ARG      = 1u << 6,
};

enum {
    CUST_PROMPT = 1, CUST_IMAGE, CUST_IMAGE_MAX_SIZE, CUST_MAX_TOKENS, CUST_TEMP,
    CUST_CPU_LIST, CUST_GPU, CUST_GPU_MIN_N, CUST_REPACK_EXPS, CUST_ACT_F16,
    CUST_ACT_Q8, CUST_THINK, CUST_REASONING_EFFORT, CUST_REASONING_BUDGET,
    CUST_TOOLS, CUST_MEMTREE_MODE, CUST_MEMTREE_MAX_CTX, CUST_DISPLAY,
    CUST_SPEC, CUST_MTP, CUST_MTP_PATH, CUST_DSPARK, CUST_DSPARK_PATH
};

typedef struct {
    const char    *name;
    const char    *short_name;
    const char    *aliases[2];
    cli_opt_kind   kind;
    unsigned       flags;
    uint32_t       subcmd_mask;
    cli_section_t  section;
    size_t         field_off;
    int            custom_id;
    const char    *arg_name;
    const char    *help;
} cli_opt_def;

static int apply_custom_opt(opts *o, int id, int neg, const char *v, int *idx, int argc, char **argv) {
    switch (id) {
    case CUST_PROMPT:
        o->prompt = v;
        if (o->n_prompts < 64) o->prompts[o->n_prompts++] = v;
        return 0;
    case CUST_IMAGE:
        if (o->n_images < 16) o->images[o->n_images++] = v;
        return 0;
    case CUST_IMAGE_MAX_SIZE: {
        o->has_image_max_size = 1;
        if (!strcasecmp(v, "none") || !strcmp(v, "0")) { o->image_max_size = -1; return 0; }
        char *end = NULL;
        long sz = strtol(v, &end, 10);
        if (!*v || (end && *end) || sz <= 0 || sz > 32768) {
            fprintf(stderr, "error: invalid --image-max-size '%s' (expected N or 'none')\n", v);
            return -1;
        }
        o->image_max_size = (int)sz;
        return 0;
    }
    case CUST_MAX_TOKENS:
        o->n = atoi(v); o->has_n = 1; return 0;
    case CUST_TEMP:
        if (!strcasecmp(v, "inherit")) { o->has_temp = 0; o->temp = -1.0f; }
        else if (!strcasecmp(v, "off")) { o->has_temp = 1; o->temp = 0.0f; }
        else { o->temp = (float)atof(v); o->has_temp = 1; }
        return 0;
    case CUST_CPU_LIST:
        if (neg) { if (!v || parse_bool(v)) o->cpu_list = NULL; return 0; }
        if (pool_parse_cpu_list(v, NULL, 0) <= 0) {
            fprintf(stderr, "error: invalid or disallowed --cpu-list '%s'\n", v); return -1;
        }
        o->cpu_list = v; return 0;
    case CUST_GPU:
        o->gpu = neg ? (v ? !parse_bool(v) : 0) : (v ? parse_gpu_mode(v) : 1);
        return 0;
    case CUST_GPU_MIN_N: {
        char *end; errno = 0;
        long n = strtol(v, &end, 10);
        if (v == end || *end || errno == ERANGE || n < 1 || n > INT_MAX) {
            fprintf(stderr, "error: --gpu-min-n requires a positive integer\n"); return -1;
        }
        o->gpu_min_n = (int)n; return 0;
    }
    case CUST_REPACK_EXPS:
        if (neg) { o->repack_exps = (!v || parse_bool(v)) ? LFM_REPACK_EXPS_OFF : LFM_REPACK_EXPS_AUTO; return 0; }
        if (v) {
            int mode = parse_repack_exps_mode(v);
            if (mode < 0) { fprintf(stderr, "error: --repack-exps must be auto, off, core, or all (got '%s')\n", v); return -1; }
            o->repack_exps = mode; return 0;
        }
        o->repack_exps = (*idx + 1 < argc && is_repack_exps_val(argv[*idx + 1]))
                         ? parse_repack_exps_mode(argv[++(*idx)]) : LFM_REPACK_EXPS_AUTO;
        return 0;
    case CUST_ACT_F16:
        if (neg) { o->act_f16 = v ? !parse_bool(v) : 0; return 0; }
        { int b = v ? parse_bool(v) : 1; o->act_f16 = b; if (b) o->act_f32 = 0; }
        return 0;
    case CUST_ACT_Q8:
        if (neg) { o->act_f16 = v ? parse_bool(v) : 1; return 0; }
        { int b = v ? parse_bool(v) : 1; o->act_f16 = !b; if (b) o->act_f32 = 0; }
        return 0;
    case CUST_THINK:
        if (neg) {
            int dis = v ? parse_bool(v) : 1;
            o->think = !dis;
            if (dis) { o->think_effort = "off"; o->think_budget = 0; }
            return 0;
        }
        if (v) { apply_think_cli_val(o, v); return 0; }
        if (*idx + 1 < argc && is_think_cli_val(argv[*idx + 1])) apply_think_cli_val(o, argv[++(*idx)]);
        else o->think = 1;
        return 0;
    case CUST_REASONING_EFFORT:
        apply_think_cli_val(o, v); return 0;
    case CUST_REASONING_BUDGET: {
        int tok_budget = 0;
        long nb = -2;
        if (!strcmp(v, "-1")) nb = -1;
        else if (lfm_parse_tok_budget(v, &tok_budget) == 0) nb = tok_budget;
        else { fprintf(stderr, "error: --reasoning-budget requires >= -1\n"); return -1; }
        o->think_budget = (int)nb;
        o->think = (nb == 0) ? 0 : 1;
        if (nb == 0) o->think_effort = "off";
        return 0;
    }
    case CUST_TOOLS: {
        if (neg) { if (!v || parse_bool(v)) { o->tools = NULL; o->tools_flags = 0; } return 0; }
        int flags = 0; const char *p = v;
        if (!p || !*p) { fprintf(stderr, "error: --tools requires a mode (supported: read, write, memtree)\n"); return -1; }
        while (*p) {
            const char *comma = strchr(p, ',');
            size_t len = comma ? (size_t)(comma - p) : strlen(p);
            if (len == 4 && !strncmp(p, "read", 4)) flags |= LFM_TOOLS_READ;
            else if (len == 5 && !strncmp(p, "write", 5)) flags |= LFM_TOOLS_WRITE;
            else if (len == 7 && !strncmp(p, "memtree", 7)) flags |= LFM_TOOLS_MEMTREE;
            else { fprintf(stderr, "error: unsupported --tools mode '%s' (supported: read, write, memtree)\n", v); return -1; }
            if (!comma) break;
            p = comma + 1;
            if (!*p) { fprintf(stderr, "error: unsupported --tools mode '%s' (supported: read, write, memtree)\n", v); return -1; }
        }
        o->tools = v; o->tools_flags = flags; return 0;
    }
    case CUST_MEMTREE_MODE: {
        lfm_memtree_mode mm;
        if (memtree_mode_parse(v, &mm) != 0) {
            fprintf(stderr, "error: unsupported --memtree-mode '%s' (supported: normal, task, compact, explore)\n", v); return -1;
        }
        o->memtree_mode = (int)mm; return 0;
    }
    case CUST_MEMTREE_MAX_CTX: {
        if (neg) { if (!v || parse_bool(v)) o->memtree_max_ctx = 0; return 0; }
        int tok_budget = 0;
        if (!strcasecmp(v, "off") || !strcasecmp(v, "none") || !strcmp(v, "0")) o->memtree_max_ctx = 0;
        else if (lfm_parse_tok_budget(v, &tok_budget) == 0 && tok_budget >= 0) o->memtree_max_ctx = tok_budget;
        else { fprintf(stderr, "error: invalid --memtree-max-ctx '%s' (expected N, Nk, or off)\n", v); return -1; }
        return 0;
    }
    case CUST_DISPLAY: {
        display_mode dm;
        if (display_mode_parse(v, &dm) != 0) {
            fprintf(stderr, "error: unsupported --display mode '%s' (supported: compact, standard, full)\n", v); return -1;
        }
        o->display = v; return 0;
    }
    case CUST_SPEC: {
        int b = v ? parse_bool(v) : 1; if (neg) b = !b;
        o->ngram = b; o->mtp = b; o->dspark = b;
        if (!b) { o->mtp_explicit = 0; o->dspark_explicit = 0; }
        return 0;
    }
    case CUST_MTP: {
        int b = v ? parse_bool(v) : 1; if (neg) b = !b;
        o->mtp = b; o->mtp_explicit = b; return 0;
    }
    case CUST_MTP_PATH:    o->mtp_file = v; o->mtp = 1; o->mtp_explicit = 1; return 0;
    case CUST_DSPARK: {
        int b = v ? parse_bool(v) : 1; if (neg) b = !b;
        o->dspark = b; o->dspark_explicit = b; if (!b) o->dspark_file = NULL;
        return 0;
    }
    case CUST_DSPARK_PATH: o->dspark_file = v; o->dspark = 1; o->dspark_explicit = 1; return 0;
    }
    return -1;
}

static const cli_opt_def g_cli_opts[] = {
    /* OCR Options */
    { "dir",              "d", {NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_OCR, SEC_OCR, offsetof(opts, ocr_dir), 0, NULL, "Save Markdown and separate PNGs in image-stem directory" },
    { "output-md",        "O", {NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_OCR, SEC_OCR, offsetof(opts, ocr_output_md), 0, NULL, "Also save Markdown with embedded PNGs beside the image" },

    /* Prompt & Task Options */
    { "prompt",           "p", {NULL, NULL},            OPT_CUSTOM, 0, CMD_OCR | CMD_RUN | CMD_LOGITS | CMD_DEBUG_TPS, SEC_PROMPT, 0, CUST_PROMPT, "TEXT", "Input prompt string (repeatable in debug tps)" },
    { "prompt-file",      NULL,{NULL, NULL},            OPT_STR,    0, CMD_LOGITS, SEC_PROMPT, offsetof(opts, prompt_file), 0, "FILE", "Read input prompt UTF-8 text from FILE" },
    { "ids",              NULL,{NULL, NULL},            OPT_STR,    0, CMD_RUN | CMD_LOGITS | CMD_DEBUG_TPS, SEC_PROMPT, offsetof(opts, ids), 0, "1,2,3", "Input raw comma-separated token IDs (bypasses BPE)" },
    { "ids-file",         NULL,{NULL, NULL},            OPT_STR,    0, CMD_LOGITS, SEC_PROMPT, offsetof(opts, ids_file), 0, "FILE", "Read whitespace/comma-separated token IDs from FILE" },
    { "mmproj",           NULL,{NULL, NULL},            OPT_STR,    0, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_PROMPT, offsetof(opts, mmproj), 0, "FILE", "Vision encoder GGUF (auto-detected next to MODEL if omitted)" },
    { "image",            NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_OCR | CMD_RUN | CMD_CHAT, SEC_PROMPT, 0, CUST_IMAGE, "FILE", "Attach image file (repeatable in run/chat)" },
    { "image-max-size",   NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_PROMPT, 0, CUST_IMAGE_MAX_SIZE, "N|none", "Resize images to fit NxN preserving ratio (default: 512, ocr: 2048)" },
    { "max-tokens",       "n", {NULL, NULL},            OPT_CUSTOM, 0, CMD_OCR | CMD_RUN | CMD_SERVE | CMD_DEBUG_TPS, SEC_PROMPT, 0, CUST_MAX_TOKENS, "TOKENS", "Max tokens to generate (default: 32, ocr: 4096, serve/tps: 0)" },
    { "max-pos",          NULL,{NULL, NULL},            OPT_INT,    OPT_F_NO_CLEARS, CMD_DEBUG_TPS, SEC_PROMPT, offsetof(opts, max_pos), 0, "TOKENS", "Stop once KV position reaches TOKENS; 0 = disabled" },
    { "min-think",        NULL,{NULL, NULL},            OPT_INT,    OPT_F_NO_CLEARS, CMD_DEBUG_TPS, SEC_PROMPT, offsetof(opts, min_think), 0, "TOKENS", "Minimum <think> tokens before </think> or EOS (default: 0)" },
    { "header",           NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_DEBUG_TPS, SEC_PROMPT, offsetof(opts, header), 0, NULL, "Print CSV header row on stdout (default: --header)" },

    /* Chat & Agentic Options */
    { "system",           "s", {NULL, NULL},            OPT_STR,    0, CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_CHAT, offsetof(opts, system), 0, "TEXT", "Optional system prompt prepended to conversation" },
    { "tools",            NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_NO_CLEARS, CMD_CHAT | CMD_DEBUG_TPS, SEC_CHAT, 0, CUST_TOOLS, "MODES", "Enable tool calling: read, write, memtree (comma-separated)" },
    { "memtree-mode",     NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_CHAT | CMD_DEBUG_TPS, SEC_CHAT, 0, CUST_MEMTREE_MODE, "MODE", "Memory tree mode: normal, task, compact, explore (default: normal)" },
    { "memtree-max-ctx",  NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_NO_CLEARS, CMD_CHAT | CMD_DEBUG_TPS, SEC_CHAT, 0, CUST_MEMTREE_MAX_CTX, "N|Nk|off", "Force rewind compaction once context reaches N tokens (default: off)" },
    { "display",          NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_CHAT, SEC_CHAT, 0, CUST_DISPLAY, "MODE", "Tool call display mode: compact, standard, full (default: standard)" },
    { "think",            NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR | OPT_F_OPT_ARG, CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_CHAT, 0, CUST_THINK, "VAL", "Reasoning trace: off, on/unlimited, effort, or token budget N" },
    { "reasoning-effort", NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_CHAT, SEC_CHAT, 0, CUST_REASONING_EFFORT, "LEVEL", "Reasoning effort (off|minimal|low|medium|high|xhigh|max|0%..100%)" },
    { "reasoning-budget", NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_CHAT, SEC_CHAT, 0, CUST_REASONING_BUDGET, "N", "Max thinking tokens per reasoning block (-1 = unlimited, 0 = off)" },
    { "raw",              NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_OCR | CMD_CHAT | CMD_SERVE, SEC_CHAT, offsetof(opts, raw), 0, NULL, "Raw output without terminal rendering / <think> extraction" },

    /* Server Options */
    { "host",             NULL,{NULL, NULL},            OPT_STR,    0, CMD_SERVE, SEC_SERVE, offsetof(opts, host), 0, "ADDR", "Bind address (default: 127.0.0.1)" },
    { "port",             "P", {NULL, NULL},            OPT_INT,    0, CMD_SERVE, SEC_SERVE, offsetof(opts, port), 0, "PORT", "Listen TCP port (default: 8080)" },
    { "model-name",       NULL,{"alias", NULL},         OPT_STR,    0, CMD_SERVE, SEC_SERVE, offsetof(opts, model_name), 0, "NAME", "Override served model ID (default: MODEL filename stem)" },
    { "verbose",          "v", {NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_SERVE, SEC_SERVE, offsetof(opts, verbose), 0, NULL, "Detailed conversation sizes, speeds, and live progress" },

    /* Benchmark Options */
    { "pp",               NULL,{NULL, NULL},            OPT_INT,    0, CMD_BENCH, SEC_BENCH, offsetof(opts, pp), 0, "TOKENS", "Prompt tokens per prefill pass; 0 = skip (default: 128)" },
    { "tg",               NULL,{NULL, NULL},            OPT_INT,    0, CMD_BENCH, SEC_BENCH, offsetof(opts, tg), 0, "TOKENS", "Generated tokens per decode pass; 0 = skip (default: 32)" },
    { "depth",            NULL,{NULL, NULL},            OPT_STR,    0, CMD_BENCH, SEC_BENCH, offsetof(opts, depth), 0, "D1,D2", "Comma-separated prior KV cache depths (default: 0)" },
    { "reps",             NULL,{NULL, NULL},            OPT_INT,    0, CMD_BENCH, SEC_BENCH, offsetof(opts, reps), 0, "N", "Repetitions per depth; reports median (default: 3)" },

    /* Logits Options */
    { "dump-tokens",      NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_LOGITS, SEC_LOGITS, offsetof(opts, dump_tokens), 0, NULL, "Print token IDs as JSON and exit (default: --no-dump-tokens)" },
    { "all-pos",          NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_LOGITS, SEC_LOGITS, offsetof(opts, all_pos), 0, NULL, "Dump logits for every prompt position (default: --all-pos)" },
    { "gen",              NULL,{NULL, NULL},            OPT_INT,    0, CMD_LOGITS, SEC_LOGITS, offsetof(opts, gen), 0, "N", "Also run N greedy decode steps and dump their logits (default: 0)" },
    { "out",              "o", {NULL, NULL},            OPT_STR,    0, CMD_LOGITS, SEC_LOGITS, offsetof(opts, out_path), 0, "FILE", "Output binary logits file (LFMXLOG1 format)" },

    /* Sampling Options */
    { "temp",             NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, 0, CUST_TEMP, "inherit|off|FLOAT", "Sampling temperature; off/0 = greedy argmax (default: inherit)" },
    { "top-k",            NULL,{"topk", NULL},          OPT_INT,    OPT_F_INHERIT_NEG1 | OPT_F_OFF_ZERO, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(opts, topk), 0, "inherit|off|INT", "Top-K sampling cutoff; off/0 = disabled (default: inherit)" },
    { "top-p",            NULL,{"topp", NULL},          OPT_FLOAT,  OPT_F_INHERIT_NEG1 | OPT_F_OFF_ONE,  CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(opts, topp), 0, "inherit|off|FLOAT", "Top-P cumulative probability; off/1.0 = disabled (default: inherit)" },
    { "min-p",            NULL,{"minp", NULL},          OPT_FLOAT,  OPT_F_INHERIT_NEG1 | OPT_F_OFF_ZERO, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(opts, minp), 0, "inherit|off|FLOAT", "Min-P probability threshold; off/0.0 = disabled (default: inherit)" },
    { "repeat-penalty",   NULL,{"repeat_penalty", "repeat-pen"}, OPT_FLOAT, OPT_F_INHERIT_NEG1 | OPT_F_OFF_ONE, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(opts, repeat_penalty), 0, "inherit|off|FLOAT", "Repetition penalty; off/1.0 = disabled (default: inherit)" },
    { "repeat-last-n",    NULL,{"repeat_last_n", "penalty-last-n"}, OPT_INT, OPT_F_INHERIT_NEG1 | OPT_F_OFF_ZERO, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(opts, penalty_last_n), 0, "inherit|off|INT", "Window of recent tokens to penalize; off/0 = disabled (default: inherit)" },
    { "seed",             NULL,{NULL, NULL},            OPT_U64,    0, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(opts, seed), 0, "UINT64", "RNG seed for stochastic sampling (default: 1)" },

    /* Engine Options */
    { "ctx",              NULL,{NULL, NULL},            OPT_INT,    OPT_F_INHERIT_NEG1, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, offsetof(opts, ctx), 0, "inherit|TOKENS", "Max context length (default: inherit)" },
    { NULL,               "t", {NULL, NULL},            OPT_INT,    0, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, offsetof(opts, threads), 0, "THREADS", "Worker thread count; 0 = auto fast cores (default: 0)" },
    { "batch",            NULL,{"chunk-size", NULL},    OPT_INT,    OPT_F_AUTO_ZERO, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, offsetof(opts, batch), 0, "TOKENS", "Prefill micro-batch chunk size; 0 = auto (default: 0)" },
    { "pin",              NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_DEBUG_TPS, SEC_ENGINE, offsetof(opts, pin), 0, NULL, "Pin worker threads to logical CPUs (default: --pin)" },
    { "cpu-list",         NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_NO_CLEARS, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_DEBUG_TPS, SEC_ENGINE, 0, CUST_CPU_LIST, "LIST", "Pin workers to explicit CPU list/ranges (e.g. 0-5,6,10)" },
    { "profile",          NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_SERVE | CMD_BENCH, SEC_ENGINE, offsetof(opts, profile), 0, NULL, "Print timing breakdown (default: --no-profile)" },
    { "moe-trace",        NULL,{NULL, NULL},            OPT_STR,    OPT_F_NO_CLEARS, CMD_RUN, SEC_ENGINE, offsetof(opts, moe_trace), 0, "FILE", "Log per-token MoE experts/weights as TSV ('-' = stderr)" },
    { "gpu",              NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, 0, CUST_GPU, NULL, "Enable Intel Level Zero XMX GPU acceleration (default: --gpu)" },
    { "gpu-min-n",        NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, 0, CUST_GPU_MIN_N, "N", "Minimum batch for auto GPU dispatch (CLI > LFMX_GPU_MIN_N > 4)" },
    { "gpu-head",         NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, offsetof(opts, gpu_head), 0, NULL, "Use experimental GPU output head (default: --no-gpu-head)" },
    { "repack-exps",      NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR | OPT_F_OPT_ARG, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, 0, CUST_REPACK_EXPS, "auto|off|core|all", "Pre-repack MoE expert weights into RAM/USM (default: auto)" },
    { "kv-f16",           NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, offsetof(opts, kv_f16), 0, NULL, "Store attention KV cache in FP16 (default: --kv-f16)" },
    { "fp16",             NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, offsetof(opts, fp16), 0, NULL, "Use unquantized float activations instead of Q8 (default: --no-fp16)" },
    { "act-f16",          NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, 0, CUST_ACT_F16, NULL, "Use GPU XMX FP16 activations with on-the-fly dequant (default: --act-f16)" },
    { "act-q8",           NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, 0, CUST_ACT_Q8, NULL, "Use quantized INT8 Q8_0 GPU XMX DPAS activations (default: --no-act-q8)" },
    { "act-f32",          NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, offsetof(opts, act_f32), 0, NULL, "Use GPU XMX F32 (split-FP16) activations (default: --no-act-f32)" },

    /* Speculative Decoding Options */
    { "spec",             NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, 0, CUST_SPEC, NULL, "Enable all speculative decoding (dspark -> mtp -> ngram)" },
    { "ngram",            NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_CHAT, SEC_SPEC, offsetof(opts, ngram), 0, NULL, "Enable prompt-lookup n-gram speculative decoding (default: --no-ngram)" },
    { "ngram-n",          NULL,{NULL, NULL},            OPT_INT,    0, CMD_RUN | CMD_CHAT, SEC_SPEC, offsetof(opts, ngram_n), 0, "INT", "N-gram length for prompt-lookup matching (default: 2*spec-draft, or 5)" },
    { "ngram-draft",      NULL,{NULL, NULL},            OPT_INT,    0, CMD_RUN | CMD_CHAT, SEC_SPEC, offsetof(opts, ngram_draft), 0, "INT", "Max prompt-lookup draft tokens per step (default: 6)" },
    { "mtp",              NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, 0, CUST_MTP, NULL, "Enable Multi-Token Prediction speculative decoding (default: --no-mtp)" },
    { "mtp-path",         NULL,{"mtp-file", NULL},      OPT_CUSTOM, 0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, 0, CUST_MTP_PATH, "FILE", "Companion MTP GGUF (e.g. mtp-*.gguf; auto-detected if omitted)" },
    { "mtp-draft",        NULL,{NULL, NULL},            OPT_INT,    0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, offsetof(opts, mtp_draft), 0, "INT", "Max MTP draft tokens; 0 = model default (default: 0)" },
    { "mtp-p-min",        NULL,{NULL, NULL},            OPT_FLOAT,  0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, offsetof(opts, mtp_p_min), 0, "FLOAT", "Min top-1 prob to continue MTP drafting; -1 = auto (default: -1)" },
    { "dspark",           NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, 0, CUST_DSPARK, NULL, "Enable DSpark speculative decoding (auto-discovers dspark-*.gguf)" },
    { "dspark-path",      NULL,{"dspark-file", NULL},   OPT_CUSTOM, 0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, 0, CUST_DSPARK_PATH, "FILE", "Companion DSpark DFlash GGUF drafter (auto-detected if omitted)" },
    { "dspark-draft",     NULL,{NULL, NULL},            OPT_INT,    0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, offsetof(opts, dspark_draft), 0, "INT", "Max DSpark draft tokens; 0 = model default (default: 0)" },
    { "display-spec",     NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_CHAT, SEC_SPEC, offsetof(opts, display_spec), 0, NULL, "Highlight accepted speculative tokens (default: --no-display-spec)" },
};

static const char *section_title(cli_section_t sec, uint32_t cmd_mask) {
    switch (sec) {
    case SEC_OCR:      return (cmd_mask == CMD_OCR) ? "Options" : "OCR Options";
    case SEC_PROMPT:   return (cmd_mask == CMD_DEBUG_TPS) ? "Prompt & Task Options" : "Prompt Options";
    case SEC_CHAT:     return "Chat Options";
    case SEC_SERVE:    return "Server Options";
    case SEC_BENCH:    return "Benchmark Options";
    case SEC_LOGITS:   return "Logits Options";
    case SEC_SAMPLING: return (cmd_mask == CMD_SERVE) ? "Default Sampling Options" : "Sampling Options";
    case SEC_ENGINE:   return "Engine Options";
    case SEC_SPEC:     return "Speculative Decoding Options";
    default:           return "Options";
    }
}

static void format_opt_lhs(const cli_opt_def *d, char *buf, size_t cap) {
    size_t pos = 0;
    if (d->short_name) pos += (size_t)snprintf(buf + pos, cap - pos, "  -%s%s", d->short_name, d->name ? ", " : "");
    else               pos += (size_t)snprintf(buf + pos, cap - pos, "      ");
    if (d->name) pos += (size_t)snprintf(buf + pos, cap - pos, "--%s", d->name);
    if (d->aliases[0] && !strchr(d->aliases[0], '_')) {
        pos += (size_t)snprintf(buf + pos, cap - pos, ", --%s", d->aliases[0]);
    }
    if (d->arg_name) {
        if (d->flags & OPT_F_OPT_ARG) pos += (size_t)snprintf(buf + pos, cap - pos, " [%s]", d->arg_name);
        else pos += (size_t)snprintf(buf + pos, cap - pos, " %s", d->arg_name);
    }
    if (d->kind == OPT_BOOL_PAIR || (d->flags & (OPT_F_BOOL_PAIR | OPT_F_NO_CLEARS))) {
        snprintf(buf + pos, cap - pos, ", --no-%s", d->name);
    }
}

static void print_help_sections(FILE *f, uint32_t cmd_mask) {
    const size_t n_opts = sizeof(g_cli_opts) / sizeof(g_cli_opts[0]);
    for (int s = 0; s < SEC_COUNT; s++) {
        int count = 0;
        for (size_t i = 0; i < n_opts; i++) {
            if ((g_cli_opts[i].subcmd_mask & cmd_mask) && g_cli_opts[i].section == (cli_section_t)s) count++;
        }
        if (!count) continue;
        fprintf(f, "\n%s:\n", section_title((cli_section_t)s, cmd_mask));
        for (size_t i = 0; i < n_opts; i++) {
            const cli_opt_def *d = &g_cli_opts[i];
            if (!(d->subcmd_mask & cmd_mask) || d->section != (cli_section_t)s) continue;
            char lhs[128];
            format_opt_lhs(d, lhs, sizeof lhs);
            if (strlen(lhs) > 35) fprintf(f, "%s\n%36s%s\n", lhs, "", d->help);
            else                  fprintf(f, "%-36s%s\n", lhs, d->help);
        }
    }
}

static void usage_debug(FILE *f) {
    fprintf(f,
        "Usage:\n"
        "  lfmolith debug markdown-renderer [--tps N] [--theme THEME]\n"
        "  lfmolith debug tool-renderer [--display MODE] [--tps N] [--theme THEME]\n"
        "  lfmolith debug edits [--display MODE] [--tps N] [--theme THEME]\n"
        "  lfmolith debug tps [options] MODEL.gguf (-p PROMPT | --ids ID,...)\n\n"
        "Subcommands:\n"
        "  markdown-renderer  Stream sample markdown through the terminal renderer\n"
        "  tool-renderer      Stream sample thinking + tool calls through the renderer\n"
        "  edits              Showcase streaming edit, write_file, /diff, and /ok\n"
        "  tps                Run inference/agentic loop printing only pp and tg CSV speed data\n\n"
        "Renderer Options:\n"
        "      --display MODE   Display mode: compact, standard, full (default: standard)\n"
        "      --tps, --tg-tps N Token generation speed in tokens/s (default: 25)\n"
        "      --theme THEME    Theme override: light, dark (default: auto-detected)\n"
        "      --light, --dark  Shorthand for --theme light / --theme dark\n"
        "      --no-light       Shorthand for --theme dark\n\n"
        "Run 'lfmolith debug tps --help' for tps telemetry options.\n");
}

static int usage_cmd(const char *cmd, FILE *f) {
    if (!cmd) { usage_main(f); return 0; }
    if (!strcmp(cmd, "info")) {
        fprintf(f,
            "Usage: lfmolith info [options] MODEL.gguf\n\n"
            "Print model hyperparameters, hybrid conv/attention layer schedule, and tensor sizes.\n");
        return 0;
    }
    if (!strcmp(cmd, "debug")) { usage_debug(f); return 0; }
    static const struct {
        const char *name;
        uint32_t    mask;
        const char *header;
        const char *footer;
    } subcmds[] = {
        { "ocr", CMD_OCR,
          "Usage: lfmolith ocr MODEL.gguf --image PAGE [options]\n\n"
          "Extract Markdown, layout, and figures from one page with LightOnOCR-3-4B.\n",
          NULL },
        { "run", CMD_RUN,
          "Usage: lfmolith run [options] MODEL.gguf [MMPROJ.gguf] (-p PROMPT | --ids ID,...)\n\n"
          "Run single-shot completion from a text prompt or raw comma-separated token IDs.\n",
          NULL },
        { "chat", CMD_CHAT,
          "Usage: lfmolith chat [options] MODEL.gguf [MMPROJ.gguf]\n\n"
          "Start an interactive multi-turn ChatML REPL session.\n",
          "\nREPL Slash Commands:\n"
          "  /reset, /clear       Clear conversation history back to system prompt\n"
          "  /undo                Rewind last turn (exact conv + KV checkpoint restore)\n"
          "  /display [mode]      Set/cycle display mode (compact, standard, full) [Ctrl-O]\n"
          "  /think [level|N]     Show or set reasoning effort / max token budget\n"
          "  /spec [on|off]       Toggle all speculative decoding (/dspark or /mtp, and /ngram)\n"
          "  /ngram [on|off]      Toggle prompt-lookup n-gram speculative decoding\n"
          "  /mtp [on|off]        Toggle Multi-Token Prediction speculative decoding\n"
          "  /dspark [on|off]     Toggle DSpark speculative decoding\n"
          "  /raw [on|off]        Toggle raw tool calling / thinking output\n"
          "  /image <path|clipboard|list|clear> Stage image(s) for next message [Ctrl-V]\n"
          "  /help                Show REPL commands\n"
          "  /exit, /quit         Exit REPL (Ctrl+C interrupts current generation)\n" },
        { "serve", CMD_SERVE,
          "Usage: lfmolith serve [options] MODEL.gguf [MMPROJ.gguf]\n\n"
          "Start a minimal OpenAI-compatible HTTP server serving the given GGUF model.\n\n"
          "Endpoints:\n"
          "  GET  /v1/models             List the loaded model ID\n"
          "  POST /v1/chat/completions   Chat completions (JSON & SSE stream=true)\n"
          "  POST /v1/completions        Raw text completions (JSON & SSE stream=true)\n"
          "  POST /v1/responses/input_tokens Count input tokens (OpenAI standard)\n"
          "  POST /tokenize, /count_tokens Tokenize text or calculate token counts\n"
          "  GET  /health, /v1/health    Health check endpoint\n",
          NULL },
        { "bench", CMD_BENCH,
          "Usage: lfmolith bench [options] MODEL.gguf\n\n"
          "Benchmark prompt processing (pp) and token generation (tg) throughput.\n",
          NULL },
        { "logits", CMD_LOGITS,
          "Usage: lfmolith logits [options] MODEL.gguf\n\n"
          "Tokenize text or dump full-vocabulary float32 logits for oracle parity checks.\n",
          NULL },
        { "debug-tps", CMD_DEBUG_TPS,
          "Usage: lfmolith debug tps [options] MODEL.gguf (-p PROMPT | --ids ID,...)\n\n"
          "Run single-turn or agentic (--tools read) generation while printing ONLY CSV\n"
          "prompt-processing (pp) and token-generation (tg) throughput telemetry to stdout.\n",
          NULL },
    };
    for (size_t i = 0; i < sizeof(subcmds) / sizeof(subcmds[0]); i++) {
        if (!strcmp(cmd, subcmds[i].name)) {
            fputs(subcmds[i].header, f);
            print_help_sections(f, subcmds[i].mask);
            if (subcmds[i].footer) fputs(subcmds[i].footer, f);
            return 0;
        }
    }
    usage_main(f);
    return -1;
}

static const cli_opt_def *find_cli_opt(const char *opt, int *is_neg_out) {
    const size_t n_opts = sizeof(g_cli_opts) / sizeof(g_cli_opts[0]);
    *is_neg_out = 0;
    if (opt[0] == '-' && opt[1] != '-' && opt[2] == '\0') {
        for (size_t i = 0; i < n_opts; i++) {
            if (g_cli_opts[i].short_name && g_cli_opts[i].short_name[0] == opt[1]) return &g_cli_opts[i];
        }
        return NULL;
    }
    if (strncmp(opt, "--", 2) != 0) return NULL;
    const char *lname = opt + 2;
    int try_neg = (strncmp(lname, "no-", 3) == 0);
    const char *pos_name = try_neg ? lname + 3 : lname;
    for (size_t i = 0; i < n_opts; i++) {
        const cli_opt_def *d = &g_cli_opts[i];
        if (!d->name) continue;
        if (!strcmp(lname, d->name) ||
            (d->aliases[0] && !strcmp(lname, d->aliases[0])) ||
            (d->aliases[1] && !strcmp(lname, d->aliases[1]))) {
            *is_neg_out = 0;
            return d;
        }
        if (try_neg && (d->kind == OPT_BOOL_PAIR || (d->flags & (OPT_F_BOOL_PAIR | OPT_F_NO_CLEARS)))) {
            if (!strcmp(pos_name, d->name) ||
                (d->aliases[0] && !strcmp(pos_name, d->aliases[0])) ||
                (d->aliases[1] && !strcmp(pos_name, d->aliases[1]))) {
                *is_neg_out = 1;
                return d;
            }
        }
    }
    return NULL;
}

static int parse_opts_from(int start_idx, int argc, char **argv, opts *o) {
    *o = (opts){
        .threads = 0, .ctx = -1, .n = 32, .has_n = 0, .min_think = 0, .header = 1,
        .batch = 0, .pp = 128, .tg = 32, .reps = 3, .topk = -1, .pin = 1,
        .gpu = -1, .gpu_min_n = 0, .gpu_head = 0, .repack_exps = LFM_REPACK_EXPS_AUTO,
        .think = 1, .think_budget = -1, .think_effort = NULL, .raw = 0, .verbose = 0,
        .fp16 = 0, .act_f16 = -1, .act_f32 = -1, .kv_f16 = -1,
        .has_temp = 0, .temp = -1.0f, .topp = -1.0f, .minp = -1.0f,
        .repeat_penalty = -1.0f, .penalty_last_n = -1, .seed = 1,
        .image_max_size = 512, .dump_tokens = 0, .all_pos = 1, .gen = 0,
        .depth = "0", .memtree_mode = LFM_MEMTREE_MODE_NORMAL,
        .host = "127.0.0.1", .port = 8080, .mtp_p_min = -1.0f
    };
    for (int i = start_idx; i < argc; i++) {
        const char *a = argv[i];
        if (a[0] != '-') {
            if (!o->model_path)      { o->model_path = a; continue; }
            else if (!o->mmproj)     { o->mmproj = a; continue; }
            else { fprintf(stderr, "error: unexpected extra argument '%s'\n", a); return -1; }
        }
        const char *eq = strchr(a, '=');
        char opt_buf[64];
        const char *opt = a;
        const char *v = NULL;
        int has_eq = 0;
        if (eq) {
            size_t n = (size_t)(eq - a);
            if (n >= sizeof(opt_buf)) n = sizeof(opt_buf) - 1;
            memcpy(opt_buf, a, n);
            opt_buf[n] = 0;
            opt = opt_buf;
            v = eq + 1;
            has_eq = 1;
        }
        int is_neg = 0;
        const cli_opt_def *d = find_cli_opt(opt, &is_neg);
        if (!d) {
            fprintf(stderr, "error: unknown option '%s'\n", opt);
            return -1;
        }
        void *field = (char *)o + d->field_off;
        switch (d->kind) {
        case OPT_BOOL_PAIR: {
            int b = has_eq ? parse_bool(v) : 1;
            *(int *)field = is_neg ? !b : b;
            break;
        }
        case OPT_INT:
        case OPT_FLOAT:
        case OPT_U64:
        case OPT_STR:
            if (is_neg) {
                if (!has_eq || parse_bool(v)) {
                    if (d->kind == OPT_STR) *(const char **)field = NULL;
                    else *(int *)field = 0;
                }
                break;
            }
            if (!has_eq) {
                if (i + 1 >= argc) { fprintf(stderr, "error: option '%s' requires a value\n", a); return -1; }
                v = argv[++i];
            }
            if (d->kind == OPT_INT) {
                int val;
                if ((d->flags & OPT_F_INHERIT_NEG1) && !strcasecmp(v, "inherit")) val = -1;
                else if ((d->flags & OPT_F_OFF_ZERO) && !strcasecmp(v, "off"))    val = 0;
                else if ((d->flags & OPT_F_AUTO_ZERO) && !strcmp(v, "auto"))      val = 0;
                else val = atoi(v);
                *(int *)field = val;
            } else if (d->kind == OPT_FLOAT) {
                float val;
                if ((d->flags & OPT_F_INHERIT_NEG1) && !strcasecmp(v, "inherit")) val = -1.0f;
                else if ((d->flags & OPT_F_OFF_ZERO) && !strcasecmp(v, "off"))    val = 0.0f;
                else if ((d->flags & OPT_F_OFF_ONE) && !strcasecmp(v, "off"))     val = 1.0f;
                else val = (float)atof(v);
                *(float *)field = val;
            } else if (d->kind == OPT_U64) {
                *(uint64_t *)field = strtoull(v, NULL, 10);
            } else {
                *(const char **)field = v;
            }
            break;
        case OPT_CUSTOM:
            if (!has_eq && !(d->flags & (OPT_F_BOOL_PAIR | OPT_F_OPT_ARG)) && !(is_neg && (d->flags & OPT_F_NO_CLEARS))) {
                if (i + 1 >= argc) { fprintf(stderr, "error: option '%s' requires a value\n", a); return -1; }
                v = argv[++i];
            }
            if (apply_custom_opt(o, d->custom_id, is_neg, v, &i, argc, argv) != 0) return -1;
            break;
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

lfm_engine *opts_create_engine(const lfm_model *m, const opts *o) {
    lfm_engine_cfg cfg = lfm_engine_cfg_default();
    cfg.nthreads = o->threads;
    cfg.max_batch = o->batch;
    cfg.pin = o->pin;
    cfg.fp16 = o->fp16;
    cfg.act_f16 = o->act_f16;
    cfg.act_f32 = o->act_f32;
    cfg.kv_f16 = o->kv_f16;
    cfg.gpu_mode = o->gpu;
    cfg.gpu_min_n = o->gpu_min_n;
    cfg.gpu_head = o->gpu_head;
    cfg.profile = o->profile;
    cfg.cpu_list = o->cpu_list;
    return lfm_engine_create(m, &cfg);
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
double median(double *v, int n) { qsort(v, (size_t)n, sizeof *v, cmp_d); return v[n / 2]; }

const char *resolve_mmproj(const opts *o, char *buf, size_t cap) {
    if (o->mmproj && *o->mmproj) return o->mmproj;
    if (o->model_path && lfm_vision_find_mmproj(o->model_path, buf, cap) == 0) return buf;
    return NULL;
}

static const char *resolve_dspark_file(const opts *o, char *buf, size_t cap) {
    if (o && o->dspark_file && *o->dspark_file) return o->dspark_file;
    if (o && o->model_path && *o->model_path &&
        lfm_find_spec_gguf(o->model_path, "dspark-", buf, cap) == 0) {
        return buf;
    }
    return NULL;
}

static inline int model_has_embedded_nextn(const lfm_model *m) {
    return m && lfm_arch_profile_for(m)->has_embedded_nextn && m->cfg.nextn_layer >= 0;
}

static const char *resolve_mtp_file(const lfm_model *m, const opts *o, char *buf, size_t cap) {
    if (o && o->mtp_file && *o->mtp_file) return o->mtp_file;
    if (!m || model_has_embedded_nextn(m)) return NULL;
    if (!o || !o->model_path || !*o->model_path || m->cfg.arch != ARCH_GEMMA4) return NULL;
    if (lfm_find_spec_gguf(o->model_path, "mtp-", buf, cap) == 0) return buf;
    return NULL;
}

int model_has_dspark_available(const lfm_model *m, const opts *o) {
    (void)m;
    if (!o) return 0;
    char buf[1024];
    return resolve_dspark_file(o, buf, sizeof buf) != NULL;
}

int init_dspark_for_session(lfm_model *m, lfm_session *s, const opts *o,
                            lfm_dspark_model **dm_out, int *dspark_enabled, int warn_if_missing) {
    (void)m;
    if (!dspark_enabled || !*dspark_enabled) return 0;
    if (lfm_session_has_dspark(s)) return 1;
    if (dm_out && *dm_out) {
        if (lfm_session_attach_dspark(s, *dm_out) != 0) {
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
    lfm_dspark_model *dm = lfm_dspark_load(dpath, derr, sizeof derr);
    if (!dm || lfm_session_attach_dspark(s, dm) != 0) {
        lfm_dspark_free(dm);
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

int model_has_mtp_available(const lfm_model *m, const opts *o) {
    if (!m) return 0;
    if (m->mtp.kind != LFM_MTP_NONE) return 1;
    if (model_has_embedded_nextn(m)) return 1;
    char buf[1024];
    if (o && resolve_mtp_file(m, o, buf, sizeof buf) != NULL) return 1;
    return 0;
}

int init_mtp_for_session(lfm_model *m, lfm_session *s, const opts *o, int *mtp_enabled, int warn_if_missing) {
    if (!*mtp_enabled) return 0;
    if (m->mtp.kind == LFM_MTP_NONE) {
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

int ensure_spec_bufs(const lfm_session *s, int V, int need_slots,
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

void opts_resolve_sampling(const lfm_model *m, const opts *o, float fallback_temp,
                           int *ctx_out, float *temp_out, int *topk_out,
                           float *topp_out, float *minp_out,
                           float *repeat_pen_out, int *penalty_last_n_out) {
    (void)fallback_temp;
    const lfm_config *c = m ? &m->cfg : NULL;
    if (ctx_out) *ctx_out = (o->ctx > 0) ? o->ctx : (c ? c->n_ctx : 0);
    if (temp_out) *temp_out = o->has_temp ? o->temp : ((c && c->has_def_temp) ? c->def_temp : 0.0f);
    if (topk_out) *topk_out = (o->topk >= 0) ? o->topk : ((c && c->has_def_topk) ? c->def_topk : 0);
    if (topp_out) *topp_out = (o->topp >= 0.0f) ? o->topp : ((c && c->has_def_topp) ? c->def_topp : 1.0f);
    if (minp_out) *minp_out = (o->minp >= 0.0f) ? o->minp : ((c && c->has_def_minp) ? c->def_minp : 0.0f);
    if (repeat_pen_out) *repeat_pen_out = (o->repeat_penalty > 0.0f) ? o->repeat_penalty : ((c && c->has_def_repeat_penalty) ? c->def_repeat_penalty : 1.0f);
    if (penalty_last_n_out) *penalty_last_n_out = (o->penalty_last_n >= 0) ? o->penalty_last_n : ((c && c->has_def_penalty_last_n) ? c->def_penalty_last_n : 0);
}

static int cmd_serve(lfm_model *m, const opts *o) {
    lfm_tok *tk = lfm_tok_new(&m->gguf);
    if (!tk) {
        fprintf(stderr, "error: model has no BPE tokenizer in GGUF metadata\n");
        return 1;
    }
    int ctx, topk, penalty_last_n;
    float temp, topp, minp, repeat_penalty;
    opts_resolve_sampling(m, o, 0.1f, &ctx, &temp, &topk, &topp, &minp, &repeat_penalty, &penalty_last_n);

    lfm_engine *e = opts_create_engine(m, o);
    if (!e) {
        lfm_tok_free(tk);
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
    if (mtp_on && m->mtp.kind == LFM_MTP_NONE) {
        if (!mtp_file && !model_has_embedded_nextn(m)) {
            if (o->mtp_file && *o->mtp_file) {
                fprintf(stderr, "error: MTP file '%s' not found\n", o->mtp_file);
                lfm_engine_free(e);
                lfm_tok_free(tk);
                return 1;
            }
            if (o->mtp_explicit)
                fprintf(stderr, "warning: --mtp requested but no embedded NextN or companion mtp-*.gguf found; disabling MTP\n");
            mtp_on = 0;
        } else {
            char err[256] = { 0 };
            if (lfm_model_load_mtp(m, mtp_file, err, sizeof err) != 0) {
                if (o->mtp_explicit)
                    fprintf(stderr, "warning: MTP load failed (%s); disabling MTP\n", err);
                mtp_on = 0;
            }
        }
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
        .dspark_explicit = o->dspark_explicit,
        .dspark_draft = o->dspark_draft,
        .profile = o->profile,
        .mtp_file = mtp_file,
        .dspark_file = dspark_file
    };

    int rc = lfm_serve_run(e, m, tk, ctx, &cfg);
    lfm_engine_free(e);
    lfm_tok_free(tk);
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

static int ocr_terminal(int fd, const opts *o) {
    const char *term = getenv("TERM");
    return !o->raw && isatty(fd) && (!term || strcmp(term, "dumb"));
}

static void ocr_vision_progress(void *opaque, int step, int total) {
    chat_load_bar_update_ex(opaque, 66, 24, step, total, "encoding image");
}

static int ocr_session_pos(const void *session) {
    return lfm_session_pos(session);
}

static int cmd_ocr(lfm_model *m, const opts *o, chat_load_bar *progress) {
    if (m->cfg.arch != ARCH_QWEN35 || !m->cfg.mrope_sections[0] ||
        o->n_images != 1 || o->ids || (o->has_n && o->n < 1)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: OCR requires a Qwen3.5 vision model, one --image, and a positive output limit\n");
        return 2;
    }

    chat_load_bar_update(progress, 66, "loading projector");
    char mm_buf[1024];
    const char *mm = resolve_mmproj(o, mm_buf, sizeof mm_buf);
    lfm_vision *vision = mm ? lfm_vision_open_qwen(mm, o->threads) : NULL;
    lfm_image image = {0};
    lfm_tok *tok = NULL;
    lfm_engine *engine = NULL;
    lfm_session *session = NULL;
    float *embd = NULL, *logits = NULL;
    char *suffix = NULL, *stem = NULL, *output_md = NULL;
    lfm_sbuf markdown = {0};
    lfm_ocr_stream live = { .image = &image };
    int streaming = 0;
    const int tty = ocr_terminal(STDOUT_FILENO, o);
    int32_t *tail = NULL;
    int result = 1;
    if (!vision || lfm_vision_proj_dim(vision) != m->cfg.n_embd) {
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
    if (lfm_image_load_file(o->images[0], &image)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot load image '%s'\n", o->images[0]);
        goto done;
    }
    lfm_vision_set_max_size(vision, o->has_image_max_size ? o->image_max_size : 2048);
    lfm_vision_set_abort(vision, &g_stop);
    if (progress->enabled) lfm_vision_set_progress(vision, ocr_vision_progress, progress);

    const char *instruction = o->prompt ? o->prompt : "grounding";
    const char *assistant = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    size_t suffix_size = strlen(instruction) + strlen(assistant) + 1;
    suffix = malloc(suffix_size);
    tail = malloc(suffix_size * sizeof *tail);
    tok = lfm_tok_new(&m->gguf);
    if (!suffix || !tail || !tok) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot initialize OCR prompt\n");
        goto done;
    }
    snprintf(suffix, suffix_size, "%s%s", instruction, assistant);
    int32_t prefix[32], vision_end;
    int np = lfm_tok_encode(tok, "<|im_start|>user\n<|vision_start|>", -1, 1, prefix, 32);
    int ns = lfm_tok_encode(tok, suffix, -1, 1, tail, (int)suffix_size);
    if (np < 1 || ns < 1 || lfm_tok_encode(tok, "<|vision_end|>", -1, 1, &vision_end, 1) != 1) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot tokenize OCR prompt\n");
        goto done;
    }
    int ctx = o->ctx > 0 ? o->ctx : 18000;
    int max_tokens = o->has_n ? o->n : 4096;
    int nv = 0, width, height;
    lfm_vision_target_size(vision, image.width, image.height, NULL, NULL, &nv);
    if ((int64_t)np + nv + 1 + ns + max_tokens > ctx) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: --ctx %d is too small for the OCR prompt and output limit\n", ctx);
        goto done;
    }
    if (lfm_vision_encode(vision, &image, &embd, &nv, &width, &height)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot encode OCR image\n");
        goto done;
    }
    chat_load_bar_update(progress, 91, "preparing decoder");
    engine = opts_create_engine(m, o);
    if (engine) {
        session = lfm_session_new(engine, ctx);
    }
    logits = malloc((size_t)m->cfg.n_vocab * sizeof(float));
    if (!session || !logits) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot allocate OCR session\n");
        goto done;
    }
    lfm_session_set_abort(session, &g_stop);
    chat_load_bar_update(progress, 94, "prefill");
    double prefill_start = now();
    if (lfm_forward(session, prefix, np, NULL) ||
        lfm_forward_qwen_image(session, embd, width, height) ||
        lfm_forward(session, &vision_end, 1, NULL) ||
        lfm_forward(session, tail, ns, logits)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: OCR prefill failed\n");
        goto done;
    }

    double gen_start = now();
    chat_load_bar_update(progress, 100, "ready");
    chat_load_bar_clear(progress);
    if (tty) {
        int prefill_tokens = lfm_session_pos(session);
        streamer_init(&live.renderer, stdout, 1, 0, 0, prefill_tokens,
                      prefill_tokens / (gen_start - prefill_start), ctx, ocr_session_pos, session, gen_start);
        live.renderer.title = "lfmolith ocr";
        live.renderer.preserve_math = 1;
        streaming = 1;
    }

    lfm_sampler sampler;
    lfm_sampler_init(&sampler, o->has_temp ? o->temp : 0.0f, 0, 1.0f, 0.0f, 1.0f, 0, o->seed);
    for (int i = 0; i < max_tokens && !g_stop; i++) {
        int32_t id = lfm_sample(&sampler, logits, m->cfg.n_vocab);
        if (lfm_tok_is_eos(tok, id)) break;
        char piece[256];
        int len = lfm_tok_decode(tok, id, 0, piece, sizeof piece);
        if (len > 0 && (stem || output_md || !tty) && lfm_sbuf_append(&markdown, piece, (size_t)len)) {
            chat_load_bar_clear(progress);
            fprintf(stderr, "error: cannot buffer OCR output\n");
            goto done;
        }
        if (streaming && len > 0) {
            if (lfm_ocr_stream_write(&live, piece, len)) {
                lfm_ocr_stream_finish(&live);
                streaming = 0;
                fprintf(stderr, "error: cannot render OCR output\n");
                goto done;
            }
            if (now() - live.renderer.t_last_stat >= 0.10) {
                streamer_draw_footer(&live.renderer, i + 1);
                fflush(stdout);
            }
        }
        if (i + 1 < max_tokens && lfm_forward(session, &id, 1, logits)) {
            if (streaming) {
                lfm_ocr_stream_finish(&live);
                streaming = 0;
            }
            fprintf(stderr, "error: OCR decode failed\n");
            goto done;
        }
    }
    if (streaming) {
        lfm_ocr_stream_finish(&live);
        streaming = 0;
    }
    const char *text = markdown.data ? markdown.data : "";
    if ((stem || !tty) && lfm_ocr_write(text, &image, stem)) {
        fprintf(stderr, "error: cannot write OCR output\n");
        goto done;
    }
    if (output_md && lfm_ocr_write_file(text, &image, output_md)) {
        fprintf(stderr, "error: cannot write OCR output '%s': %s\n", output_md, strerror(errno));
        goto done;
    }
    if (output_md) fprintf(stderr, "OCR output: %s\n", output_md);
    result = 0;
done:
    chat_load_bar_clear(progress);
    lfm_sbuf_free(&markdown);
    free(stem);
    free(output_md);
    free(logits);
    lfm_session_free(session);
    lfm_engine_free(engine);
    free(tail);
    free(suffix);
    lfm_tok_free(tok);
    free(embd);
    lfm_image_free(&image);
    lfm_vision_close(vision);
    return result;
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
    int ctx, topk, penalty_last_n;
    float temp, topp, minp, repeat_penalty;
    opts_resolve_sampling(m, o, 0.0f, &ctx, &temp, &topk, &topp, &minp, &repeat_penalty, &penalty_last_n);
    if (ctx < n + o->n) { fprintf(stderr, "--ctx %d too small for %d prompt + %d new tokens\n", ctx, n, o->n); free(ids); lfm_tok_free(tk); return 2; }
    lfm_engine *e = opts_create_engine(m, o);
    lfm_session *s = e ? lfm_session_new(e, ctx) : NULL;
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!s || !lg) { fprintf(stderr, "out of memory / unsupported model dimensions\n"); return 1; }
    lfm_session_set_abort(s, &g_stop);
    FILE *moe_fp = NULL;
    if (o->moe_trace && *o->moe_trace) {
        moe_fp = !strcmp(o->moe_trace, "-") ? stderr : fopen(o->moe_trace, "w");
        if (!moe_fp) {
            fprintf(stderr, "error: cannot open --moe-trace '%s'\n", o->moe_trace);
            free(ids); free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
            return 1;
        }
        fprintf(moe_fp, "# pos\tphys_layer\teff_step\tn_expert\tk_used\texperts\tweights\n");
        lfm_session_set_moe_trace(s, run_moe_trace_cb, moe_fp);
    }
    lfm_dspark_model *dspark_m = NULL;
    int dspark_on = o->dspark;
    if (init_dspark_for_session(m, s, o, &dspark_m, &dspark_on, o->dspark_explicit) < 0) {
        free(ids); free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
        return 1;
    }
    int mtp_on = (!dspark_on || o->mtp_explicit) ? o->mtp : 0;
    if (init_mtp_for_session(m, s, o, &mtp_on, o->mtp_explicit) < 0) {
        lfm_dspark_free(dspark_m);
        free(ids); free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
        return 1;
    }
    lfm_sampler sp; lfm_sampler_init(&sp, temp, topk, topp, minp, repeat_penalty, penalty_last_n, o->seed);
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
    int max_mtp = dspark_on ? (o->dspark_draft > 0 ? o->dspark_draft : lfm_dspark_default_draft(s))
                          : (mtp_on ? (o->mtp_draft > 0 ? o->mtp_draft : lfm_mtp_default_draft(m)) : 0);
    if (dspark_on && mtp_on) {
        int md = o->mtp_draft > 0 ? o->mtp_draft : lfm_mtp_default_draft(m);
        if (md > max_mtp) max_mtp = md;
    }
    if (max_mtp > 15) max_mtp = 15;
    int ngram = 0, max_draft = 0;
    lfm_resolve_spec_windows(max_mtp, o->ngram_n, o->ngram_draft, &ngram, &max_draft);
    int max_verify = max_draft > max_mtp ? max_draft : max_mtp;

    if (o->ngram) {
        int cap_hist = n + o->n + 32;
        hist = malloc(sizeof(int32_t) * (size_t)cap_hist);
        if (hist && ids && n > 0) {
            memcpy(hist, ids, sizeof(int32_t) * (size_t)n);
            hist_len = n;
        }
    }
    if (o->ngram || mtp_on || dspark_on) {
        ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);
    }

    int is_tty = isatty(STDOUT_FILENO);
    int is_light = (o->display_spec && is_tty) ? streamer_detect_light_theme() : 0;
    int have_next_tok = 0;
    int32_t next_tok = 0;
    while (gen < o->n) {
        int32_t tok = have_next_tok ? next_tok : lfm_sample(&sp, lg, V);
        have_next_tok = 0;
        if (tk) {
            if (lfm_tok_is_eos(tk, tok)) { gen++; break; }
            char buf[256];
            int bl = lfm_tok_decode(tk, tok, 0, buf, sizeof buf);
            run_emit_tok(buf, bl, SPEC_SRC_NONE, o->display_spec, is_tty, is_light);
        } else {
            printf(" %d", tok);
        }
        fflush(stdout);
        gen++;
        if (gen >= o->n) break;

        if ((!o->ngram && !mtp_on && !dspark_on) || !spec_lg || !conv_snaps) {
            if (lfm_forward(s, &tok, 1, lg)) break;
            continue;
        }

        if (hist) hist[hist_len++] = tok;
        int32_t drafts[16];
        int K = 0, used_mtp = 0;
        if (o->ngram && hist) {
            K = lfm_prompt_lookup_draft(hist, hist_len, ngram, max_draft, drafts);
        }
        if (K <= 0 && dspark_on) {
            int rem = o->n - gen;
            int lim = max_mtp < rem ? max_mtp : rem;
            K = lfm_dspark_draft(s, tok, lim, drafts);
            if (K > 0) used_mtp = 1;
        }
        if (K <= 0 && mtp_on) {
            int rem = o->n - gen;
            int lim = max_mtp < rem ? max_mtp : rem;
            float p_min = o->mtp_p_min >= 0.0f ? o->mtp_p_min : lfm_mtp_auto_p_min(max_mtp);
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
                    lfm_dspark_on_accept(s, last_idx);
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
                    spec_src_t src = used_mtp ? SPEC_SRC_MTP : SPEC_SRC_NGRAM;
                    run_emit_tok(buf, bl, src, o->display_spec, is_tty, is_light);
                } else {
                    printf(" %d", pred);
                }
                fflush(stdout);
                gen++;
                if (gen >= o->n) {
                    lfm_session_rollback(s, pos_before + accepted + 1,
                                         conv_snaps + (size_t)accepted * (conv_bytes / sizeof(float)));
                    lfm_mtp_on_accept(s, batch, accepted + 1);
                    lfm_dspark_on_accept(s, accepted + 1);
                    hit_eos_spec = 1;
                    break;
                }
            } else {
                int last_idx = accepted;
                lfm_session_rollback(s, pos_before + last_idx + 1,
                                     conv_snaps + (size_t)last_idx * (conv_bytes / sizeof(float)));
                lfm_mtp_on_accept(s, batch, last_idx + 1);
                lfm_dspark_on_accept(s, last_idx + 1);
                next_tok = pred;
                have_next_tok = 1;
                break;
            }
        }
        if (hit_eos_spec) {
            if (gen >= o->n || (tk && lfm_tok_is_eos(tk, drafts[accepted - 1]))) break;
        }
        if (accepted == K && !hit_eos_spec) {
            lfm_mtp_on_accept(s, batch, K + 1);
            lfm_dspark_on_accept(s, K + 1);
            next_tok = lfm_sample(&sp, spec_lg + (size_t)K * V, V);
            have_next_tok = 1;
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
            lfm_engine_kernel(e), lfm_engine_threads(e), spec_str);
    if (o->profile) lfm_engine_print_profile(e, stderr);
    if (moe_fp && moe_fp != stderr) fclose(moe_fp);
    free(hist); free(spec_lg); free(conv_snaps);
    free(lg); free(ids); lfm_tok_free(tk); lfm_session_free(s); lfm_dspark_free(dspark_m); lfm_engine_free(e);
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

static int cmd_logits(lfm_model *m, const opts *o) {
    lfm_tok *tk = NULL;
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
        tk = lfm_tok_new(&m->gguf);
        if (!tk) { fprintf(stderr, "error: model has no BPE tokenizer\n"); free(file_buf); return 1; }
        int cap = (int)plen + 16;
        ids = malloc(sizeof(int32_t) * (size_t)cap);
        if (!ids) { free(file_buf); lfm_tok_free(tk); return 1; }
        int off = 0;
        int32_t bos = lfm_tok_add_bos(tk) ? lfm_tok_bos(tk) : -1;
        if (bos >= 0) ids[off++] = bos;
        int k = lfm_tok_encode(tk, ptxt, (int)plen, 1, ids + off, cap - off);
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
        free(ids); lfm_tok_free(tk);
        return 2;
    }

    if (o->dump_tokens) {
        FILE *out = o->out_path ? fopen(o->out_path, "wb") : stdout;
        if (!out) { fprintf(stderr, "error: cannot open '%s'\n", o->out_path); free(ids); lfm_tok_free(tk); return 1; }
        fprintf(out, "{\"n_tokens\": %d, \"tokens\": [", n);
        for (int i = 0; i < n; i++) fprintf(out, "%s%d", i ? ", " : "", ids[i]);
        fprintf(out, "]}\n");
        if (o->out_path) fclose(out);
        free(ids); lfm_tok_free(tk);
        return 0;
    }

    if (!o->out_path || o->gen < 0) {
        fprintf(stderr, "error: logits requires -o FILE (and --gen >= 0)\n");
        free(ids); lfm_tok_free(tk);
        return 2;
    }

    const int V = m->cfg.n_vocab;
    int ctx = 0;
    opts_resolve_sampling(m, o, 0.0f, &ctx, NULL, NULL, NULL, NULL, NULL, NULL);
    if (ctx < n + o->gen) {
        fprintf(stderr, "error: --ctx %d too small for %d prompt + %d gen tokens\n", ctx, n, o->gen);
        free(ids); lfm_tok_free(tk);
        return 2;
    }

    lfm_engine *e = opts_create_engine(m, o);
    lfm_session *s = e ? lfm_session_new(e, ctx) : NULL;
    const int n_prompt_out = o->all_pos ? n : 1;
    const int n_pos = n_prompt_out + o->gen;
    float *lg_all = malloc(sizeof(float) * (size_t)n_pos * (size_t)V);
    int32_t *out_ids = malloc(sizeof(int32_t) * (size_t)n_pos);
    if (!s || !lg_all || !out_ids) {
        fprintf(stderr, "error: out of memory allocating %d x %d logits\n", n_pos, V);
        free(out_ids); free(lg_all); free(ids); lfm_tok_free(tk);
        lfm_session_free(s); lfm_engine_free(e);
        return 1;
    }

    int rc;
    if (o->all_pos) {
        for (int i = 0; i < n; i++) out_ids[i] = ids[i];
        rc = lfm_forward_spec(s, ids, n, lg_all, NULL);
    } else {
        out_ids[0] = ids[n - 1];
        rc = lfm_forward(s, ids, n, lg_all);
    }
    for (int g = 0; rc == 0 && g < o->gen; g++) {
        int32_t nxt = argmax_f32(lg_all + (size_t)(n_prompt_out + g - 1) * (size_t)V, V);
        out_ids[n_prompt_out + g] = nxt;
        rc = lfm_forward(s, &nxt, 1, lg_all + (size_t)(n_prompt_out + g) * (size_t)V);
    }

    int write_err = 0;
    if (rc == 0) {
        FILE *f = fopen(o->out_path, "wb");
        if (!f) {
            write_err = 1;
        } else {
            int32_t hdr[4] = { n_pos, V, n_prompt_out, o->gen };
            if (fwrite("LFMXLOG1", 1, 8, f) != 8 ||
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
                lfm_engine_kernel(e), n, o->gen, n_pos, V, o->batch, o->out_path);
    } else if (write_err) {
        fprintf(stderr, "error: failed writing '%s'\n", o->out_path);
        rc = 1;
    }

    free(out_ids); free(lg_all); free(ids); lfm_tok_free(tk);
    lfm_session_free(s); lfm_engine_free(e);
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
        if (!(tool_flags & LFM_TOOLS_WRITE) &&
            (!strcmp(name, "/approve") || !strcmp(name, "/ok") || !strcmp(name, "/diff") ||
             !strcmp(name, "/discard"))) continue;
        if (!(tool_flags & LFM_TOOLS_MEMTREE) && !strcmp(name, "/tree")) continue;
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
            opts o;
            if (parse_opts_from(3, argc, argv, &o)) {
                usage_cmd("debug-tps", stderr);
                return 2;
            }
            if (o.gpu == 0) setenv("LFMX_GPU", "0", 0);
            lfm_model m; char err[512];
            if (lfm_model_open_ex2(&m, o.model_path, err, sizeof err, NULL, NULL, o.repack_exps)) {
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
    opts o;
    if (parse_opts(argc, argv, &o)) { usage_cmd(argv[1], stderr); return 2; }
    if (o.gpu == 0) setenv("LFMX_GPU", "0", 0);
    int is_chat = !strcmp(argv[1], "chat");
    int is_ocr = !strcmp(argv[1], "ocr");
    chat_load_bar lb;
    const int chat_tty = is_chat && !o.raw && isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
    chat_load_bar_init(&lb, o.model_path, is_ocr ? stderr : stdout,
                       is_ocr ? "lfmolith ocr" : "lfmolith chat",
                       chat_tty || (is_ocr && ocr_terminal(STDERR_FILENO, &o)));
    if (is_ocr) chat_load_bar_update(&lb, 0, "reading gguf");
    lfm_model m; char err[512];
    if (lfm_model_open_ex2(&m, o.model_path, err, sizeof err,
                          lb.enabled ? chat_load_model_cb : NULL, &lb, o.repack_exps)) {
        chat_load_bar_clear(&lb);
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    int rc;
    if (!strcmp(argv[1], "info")) { lfm_model_describe(&m, stdout); rc = 0; }
    else if (is_ocr) rc = cmd_ocr(&m, &o, &lb);
    else if (!strcmp(argv[1], "run")) {
        if (o.n_images && m.cfg.arch == ARCH_QWEN35 && m.cfg.mrope_sections[0]) {
            chat_load_bar_init(&lb, o.model_path, stderr, "lfmolith ocr", ocr_terminal(STDERR_FILENO, &o));
            rc = cmd_ocr(&m, &o, &lb);
        } else rc = cmd_run(&m, &o);
    }
    else if (is_chat) rc = cmd_chat(&m, &o, &lb);
    else if (!strcmp(argv[1], "serve")) rc = cmd_serve(&m, &o);
    else if (!strcmp(argv[1], "bench")) rc = cmd_bench(&m, &o);
    else if (!strcmp(argv[1], "logits")) rc = cmd_logits(&m, &o);
    else { usage_main(stderr); rc = 2; }
    lfm_model_close(&m);
    return rc;
}
