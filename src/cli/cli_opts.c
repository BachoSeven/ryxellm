#define _GNU_SOURCE
#include "cli_opts.h"
#include "mem_watch.h"
#include "model_spec.h"
#include "kv_cache.h"
#include "memtree.h"
#include "pool.h"
#include "streamer.h"
#include "tools.h"
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

int is_help(const char *s) { return s && (!strcmp(s, "-h") || !strcmp(s, "--help")); }

int cli_parse_ids(const char *s, int flexible, int32_t **out) {
    int cap = 16, n = 0;
    int32_t *ids = malloc((size_t)cap * sizeof *ids);
    if (!ids) return -1;
    const char *p = s;
    while (*p) {
        if (flexible) {
            while (isspace((unsigned char)*p) || *p == ',') p++;
            if (!*p) break;
        }
        char *end;
        errno = 0;
        long id = strtol(p, &end, 10);
        if (p == end || errno == ERANGE || id < 0 || id > INT32_MAX) goto invalid;
        if (n == cap) {
            if (cap > INT_MAX / 2) goto invalid;
            cap *= 2;
            int32_t *grown = realloc(ids, (size_t)cap * sizeof *ids);
            if (!grown) goto invalid;
            ids = grown;
        }
        ids[n++] = (int32_t)id;
        if (!*end) break;
        if (flexible && isspace((unsigned char)*end)) p = end + 1;
        else if (*end == ',' && (flexible || end[1])) p = end + 1;
        else goto invalid;
    }
    *out = ids;
    return n;
invalid:
    free(ids);
    return -1;
}

int parse_ids(const char *s, int32_t **out) {
    return cli_parse_ids(s, 0, out);
}

static int parse_bool(const char *v) {
    if (!v) return 1;
    if (!strcmp(v, "1") || !strcasecmp(v, "true") || !strcasecmp(v, "yes") || !strcasecmp(v, "on")) return 1;
    if (!strcmp(v, "0") || !strcasecmp(v, "false") || !strcasecmp(v, "no") || !strcasecmp(v, "off")) return 0;
    return -1;
}

static int cli_parse_int(const char *v, int *out) {
    char *end;
    errno = 0;
    long n = strtol(v, &end, 10);
    if (end == v || *end || errno == ERANGE || n < INT_MIN || n > INT_MAX) return -1;
    *out = (int)n;
    return 0;
}

static int cli_parse_float(const char *v, float *out) {
    char *end;
    errno = 0;
    float value = strtof(v, &end);
    if (end == v || *end || errno == ERANGE || !isfinite(value)) return -1;
    *out = value;
    return 0;
}

int cli_parse_double(const char *v, double *out) {
    char *end;
    errno = 0;
    double value = strtod(v, &end);
    if (end == v || *end || errno == ERANGE || !isfinite(value)) return -1;
    *out = value;
    return 0;
}

static int cli_parse_u64(const char *v, uint64_t *out) {
    const char *start = v;
    while (isspace((unsigned char)*start)) start++;
    if (*start == '-') return -1;
    char *end;
    errno = 0;
    uintmax_t value = strtoumax(v, &end, 10);
    if (end == v || *end || errno == ERANGE || value > UINT64_MAX) return -1;
    *out = (uint64_t)value;
    return 0;
}

static int parse_gpu_mode(const char *v) {
    if (!v || !strcasecmp(v, "auto")) return 1;
    if (!strcasecmp(v, "pipeline") || !strcmp(v, "3")) return 3;
    if (!strcasecmp(v, "force") || !strcasecmp(v, "always") || !strcmp(v, "2")) return 2;
    return parse_bool(v);
}

static int is_repack_exps_val(const char *s) {
    if (!s || !*s) return 0;
    return !strcasecmp(s, "auto") || !strcasecmp(s, "off") || !strcasecmp(s, "core") || !strcasecmp(s, "all");
}

static int parse_repack_exps_mode(const char *v) {
    if (!v || !strcasecmp(v, "auto")) return XELLM_REPACK_EXPS_AUTO;
    if (!strcasecmp(v, "off"))  return XELLM_REPACK_EXPS_OFF;
    if (!strcasecmp(v, "core")) return XELLM_REPACK_EXPS_CORE;
    if (!strcasecmp(v, "all"))  return XELLM_REPACK_EXPS_ALL;
    return -1;
}

static int is_think_cli_val(const char *s) {
    if (!s || !*s) return 0;
    static const char * const names[] = {
        "off", "none", "on", "unlimited", "minimal", "low", "medium",
        "high", "xhigh", "max", "default", "true", "false", "yes", "no"
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (!strcasecmp(s, names[i])) return 1;
    }
    int budget;
    if (!strcmp(s, "-1") || xellm_parse_tok_budget(s, &budget) == 0) return 1;
    char *end;
    errno = 0;
    double value = strtod(s, &end);
    return end != s && errno != ERANGE && isfinite(value) &&
           ((!strcmp(end, "%") && value >= 0 && value <= 100) ||
            (!*end && strchr(s, '.') && value >= 0 && value <= 1));
}

static void apply_think_cli_val(xellm_cli_opts *o, const char *v) {
    if (!strcasecmp(v, "off") || !strcasecmp(v, "none") || !strcasecmp(v, "false") || !strcmp(v, "0") || !strcmp(v, "0%") || !strcasecmp(v, "no")) {
        o->think = 0;
        o->think_effort = "off";
        o->think_budget = 0;
        return;
    }
    if (!strcasecmp(v, "true") || !strcasecmp(v, "on") || !strcasecmp(v, "unlimited") ||
        !strcasecmp(v, "default") || !strcasecmp(v, "yes") || !strcmp(v, "-1")) {
        o->think = 1;
        o->think_effort = NULL;
        o->think_budget = -1;
        return;
    }
    o->think = 1;
    o->think_budget = -1;
    int tok_budget = 0;
    if (xellm_parse_tok_budget(v, &tok_budget) == 0 && tok_budget > 0) {
        o->think_budget = tok_budget;
        o->think_effort = v;
        return;
    }
    o->think_effort = v;
}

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
    SEC_HF,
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
    OPT_F_POSITIVE     = 1u << 7,
    OPT_F_PORT         = 1u << 8,
    OPT_F_PROBABILITY  = 1u << 9,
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

enum { OPT_DIAGNOSED = -2 };

static int apply_custom_opt(xellm_cli_opts *o, int id, int neg, const char *v, int *idx, int argc, char **argv) {
    switch (id) {
    case CUST_PROMPT:
        o->prompt = v;
        if ((size_t)o->n_prompts == sizeof o->prompts / sizeof *o->prompts) return -1;
        o->prompts[o->n_prompts++] = v;
        return 0;
    case CUST_IMAGE:
        if ((size_t)o->n_images == sizeof o->images / sizeof *o->images) return -1;
        o->images[o->n_images++] = v;
        return 0;
    case CUST_IMAGE_MAX_SIZE: {
        o->has_image_max_size = 1;
        if (!strcasecmp(v, "none") || !strcmp(v, "0")) { o->image_max_size = -1; return 0; }
        int sz;
        if (cli_parse_int(v, &sz) != 0 || sz <= 0 || sz > 32768) {
            fprintf(stderr, "error: invalid --image-max-size '%s' (expected N or 'none')\n", v);
            return OPT_DIAGNOSED;
        }
        o->image_max_size = sz;
        return 0;
    }
    case CUST_MAX_TOKENS:
        if (cli_parse_int(v, &o->n_predict) != 0 || o->n_predict < 0) return -1;
        o->has_n = 1; return 0;
    case CUST_TEMP:
        if (!strcasecmp(v, "inherit")) { o->has_temp = 0; o->temp = -1.0f; }
        else if (!strcasecmp(v, "off")) { o->has_temp = 1; o->temp = 0.0f; }
        else {
            if (cli_parse_float(v, &o->temp) != 0 || o->temp < 0) return -1;
            o->has_temp = 1;
        }
        return 0;
    case CUST_CPU_LIST:
        if (neg) { if (!v || parse_bool(v)) o->cpu_list = NULL; return 0; }
        if (pool_parse_cpu_list(v, NULL, 0) <= 0) {
            fprintf(stderr, "error: invalid or disallowed --cpu-list '%s'\n", v); return OPT_DIAGNOSED;
        }
        o->cpu_list = v; return 0;
    case CUST_GPU:
        o->gpu = neg ? (v ? !parse_bool(v) : 0) : (v ? parse_gpu_mode(v) : 1);
        return o->gpu < 0 ? -1 : 0;
    case CUST_GPU_MIN_N: {
        int n;
        if (cli_parse_int(v, &n) != 0 || n < 1) {
            fprintf(stderr, "error: --gpu-min-n requires a positive integer\n"); return OPT_DIAGNOSED;
        }
        o->gpu_min_n = n; return 0;
    }
    case CUST_REPACK_EXPS:
        if (neg) { o->repack_exps = (!v || parse_bool(v)) ? XELLM_REPACK_EXPS_OFF : XELLM_REPACK_EXPS_AUTO; return 0; }
        if (v) {
            int mode = parse_repack_exps_mode(v);
            if (mode < 0) {
                int enabled = parse_bool(v);
                if (enabled < 0) return -1;
                mode = enabled ? XELLM_REPACK_EXPS_AUTO : XELLM_REPACK_EXPS_OFF;
            }
            o->repack_exps = mode; return 0;
        }
        o->repack_exps = (*idx + 1 < argc && is_repack_exps_val(argv[*idx + 1]))
                         ? parse_repack_exps_mode(argv[++(*idx)]) : XELLM_REPACK_EXPS_AUTO;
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
            apply_think_cli_val(o, parse_bool(v) ? "off" : "on");
        } else if (v) {
            if (!is_think_cli_val(v)) return -1;
            apply_think_cli_val(o, v);
        } else if (*idx + 1 < argc && is_think_cli_val(argv[*idx + 1])) {
            apply_think_cli_val(o, argv[++(*idx)]);
        } else {
            apply_think_cli_val(o, "on");
        }
        return 0;
    case CUST_REASONING_EFFORT:
        if (!is_think_cli_val(v)) return -1;
        apply_think_cli_val(o, v);
        return 0;
    case CUST_REASONING_BUDGET: {
        int tok_budget = 0;
        long nb = -2;
        if (!strcmp(v, "-1")) nb = -1;
        else if (xellm_parse_tok_budget(v, &tok_budget) == 0) nb = tok_budget;
        else { fprintf(stderr, "error: --reasoning-budget requires >= -1\n"); return OPT_DIAGNOSED; }
        o->think_budget = (int)nb;
        o->think = (nb == 0) ? 0 : 1;
        if (nb == 0) o->think_effort = "off";
        return 0;
    }
    case CUST_TOOLS: {
        if (neg) { if (!v || parse_bool(v)) { o->tools = NULL; o->tools_flags = 0; } return 0; }
        int flags = 0; const char *p = v;
        if (!p || !*p) { fprintf(stderr, "error: --tools requires a mode (supported: read, write, memtree)\n"); return OPT_DIAGNOSED; }
        while (*p) {
            const char *comma = strchr(p, ',');
            size_t len = comma ? (size_t)(comma - p) : strlen(p);
            if (len == 4 && !strncmp(p, "read", 4)) flags |= XELLM_TOOLS_READ;
            else if (len == 5 && !strncmp(p, "write", 5)) flags |= XELLM_TOOLS_WRITE;
            else if (len == 7 && !strncmp(p, "memtree", 7)) flags |= XELLM_TOOLS_MEMTREE;
            else { fprintf(stderr, "error: unsupported --tools mode '%s' (supported: read, write, memtree)\n", v); return OPT_DIAGNOSED; }
            if (!comma) break;
            p = comma + 1;
            if (!*p) { fprintf(stderr, "error: unsupported --tools mode '%s' (supported: read, write, memtree)\n", v); return OPT_DIAGNOSED; }
        }
        o->tools = v; o->tools_flags = flags; return 0;
    }
    case CUST_MEMTREE_MODE: {
        xellm_memtree_mode mm;
        if (memtree_mode_parse(v, &mm) != 0) {
            fprintf(stderr, "error: unsupported --memtree-mode '%s' (supported: normal, task, compact, explore)\n", v); return OPT_DIAGNOSED;
        }
        o->memtree_mode = (int)mm; return 0;
    }
    case CUST_MEMTREE_MAX_CTX: {
        if (neg) { if (!v || parse_bool(v)) o->memtree_max_ctx = 0; return 0; }
        int tok_budget = 0;
        if (!strcasecmp(v, "off") || !strcasecmp(v, "none") || !strcmp(v, "0")) o->memtree_max_ctx = 0;
        else if (xellm_parse_tok_budget(v, &tok_budget) == 0 && tok_budget >= 0) o->memtree_max_ctx = tok_budget;
        else { fprintf(stderr, "error: invalid --memtree-max-ctx '%s' (expected N, Nk, or off)\n", v); return OPT_DIAGNOSED; }
        return 0;
    }
    case CUST_DISPLAY: {
        display_mode dm;
        if (display_mode_parse(v, &dm) != 0) {
            fprintf(stderr, "error: unsupported --display mode '%s' (supported: compact, standard, full)\n", v); return OPT_DIAGNOSED;
        }
        o->display = v; return 0;
    }
    case CUST_SPEC: {
        int b = v ? parse_bool(v) : 1; if (neg) b = !b;
        o->ngram = b; o->mtp = b; o->dspark = b; o->spec_chosen = 1;
        if (!b) { o->mtp_explicit = 0; o->dspark_explicit = 0; }
        return 0;
    }
    case CUST_MTP: {
        int b = v ? parse_bool(v) : 1; if (neg) b = !b;
        o->mtp = b; o->mtp_explicit = b; o->spec_chosen = 1; return 0;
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

#define CMD_ENGINE (CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_BENCH | CMD_LOGITS | CMD_DEBUG_TPS)

static const cli_opt_def g_cli_opts[] = {
#if XELLM_BUILD_HF
#define CMD_HUB (CMD_ENGINE | CMD_INFO | CMD_DOWNLOAD)
    { "hf-model", NULL, {"hf", NULL}, OPT_STR, 0, CMD_HUB, SEC_HF, offsetof(xellm_cli_opts, hf_repo), 0, "REPO[:QUANT]", "Hub model and preferred extras for enabled features" },
    { "hf-draft", NULL, {NULL, NULL}, OPT_STR, 0, CMD_CHAT | CMD_RUN | CMD_SERVE | CMD_DOWNLOAD, SEC_HF, offsetof(xellm_cli_opts, hf_draft), 0, "REPO[:QUANT]", "Override the model repo for MTP or DSpark (--spec implies discovery)" },
    { "hf-mmproj", NULL, {NULL, NULL}, OPT_STR, 0, CMD_CHAT | CMD_RUN | CMD_SERVE | CMD_OCR | CMD_DOWNLOAD, SEC_HF, offsetof(xellm_cli_opts, hf_mmproj), 0, "REPO[:QUANT]", "Override the projector inferred from --image, OCR or --with-vision" },
    { "hf-file", NULL, {NULL, NULL}, OPT_STR, 0, CMD_HUB, SEC_HF, offsetof(xellm_cli_opts, hf_file), 0, "PATH", "Exact GGUF path inside the repository" },
    { "revision", NULL, {NULL, NULL}, OPT_STR, 0, CMD_HUB, SEC_HF, offsetof(xellm_cli_opts, hf_revision), 0, "REV", "Branch, tag or commit" },
    { "offline", NULL, {NULL, NULL}, OPT_BOOL_PAIR, 0, CMD_HUB, SEC_HF, offsetof(xellm_cli_opts, hf_offline), 0, NULL, "Use cached files only" },
    { "with-vision", NULL, {NULL, NULL}, OPT_BOOL_PAIR, 0, CMD_DOWNLOAD | CMD_CHAT | CMD_RUN | CMD_SERVE | CMD_OCR, SEC_HF, offsetof(xellm_cli_opts, hf_vision), 0, NULL, "Include the matching vision projector" },
    { "dry-run", NULL, {NULL, NULL}, OPT_BOOL_PAIR, 0, CMD_DOWNLOAD, SEC_HF, offsetof(xellm_cli_opts, hf_dry_run), 0, NULL, "List files and sizes without transferring weights" },
#endif
    /* OCR Options */
    { "dir",              "d", {NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_OCR | CMD_RUN, SEC_OCR, offsetof(xellm_cli_opts, ocr_dir), 0, NULL, "Save Markdown and separate PNGs in image-stem directory" },
    { "output-md",        "O", {NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_OCR | CMD_RUN, SEC_OCR, offsetof(xellm_cli_opts, ocr_output_md), 0, NULL, "Also save Markdown with embedded PNGs beside the image" },

    /* Prompt & Task Options */
    { "prompt",           "p", {NULL, NULL},            OPT_CUSTOM, 0, CMD_OCR | CMD_RUN | CMD_LOGITS | CMD_DEBUG_TPS, SEC_PROMPT, 0, CUST_PROMPT, "TEXT", "Input prompt string (repeatable in debug tps)" },
    { "prompt-file",      NULL,{NULL, NULL},            OPT_STR,    0, CMD_LOGITS, SEC_PROMPT, offsetof(xellm_cli_opts, prompt_file), 0, "FILE", "Read input prompt UTF-8 text from FILE" },
    { "ids",              NULL,{NULL, NULL},            OPT_STR,    0, CMD_RUN | CMD_LOGITS | CMD_DEBUG_TPS, SEC_PROMPT, offsetof(xellm_cli_opts, ids), 0, "1,2,3", "Input raw comma-separated token IDs (bypasses BPE)" },
    { "ids-file",         NULL,{NULL, NULL},            OPT_STR,    0, CMD_LOGITS, SEC_PROMPT, offsetof(xellm_cli_opts, ids_file), 0, "FILE", "Read whitespace/comma-separated token IDs from FILE" },
    { "mmproj",           NULL,{NULL, NULL},            OPT_STR,    0, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_PROMPT, offsetof(xellm_cli_opts, mmproj), 0, "FILE", "Vision encoder GGUF (auto-detected next to MODEL if omitted)" },
    { "image",            NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_OCR | CMD_RUN | CMD_CHAT, SEC_PROMPT, 0, CUST_IMAGE, "FILE", "Attach image file (repeatable in run/chat)" },
    { "image-max-size",   NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_PROMPT, 0, CUST_IMAGE_MAX_SIZE, "N|none", "Resize images to fit NxN preserving ratio (default: 512, ocr: 2048)" },
    { "max-tokens",       "n", {NULL, NULL},            OPT_CUSTOM, 0, CMD_OCR | CMD_RUN | CMD_SERVE | CMD_DEBUG_TPS, SEC_PROMPT, 0, CUST_MAX_TOKENS, "TOKENS", "Max tokens to generate (default: 32, ocr: 4096, serve/tps: 0)" },
    { "max-pos",          NULL,{NULL, NULL},            OPT_INT,    OPT_F_NO_CLEARS, CMD_DEBUG_TPS, SEC_PROMPT, offsetof(xellm_cli_opts, max_pos), 0, "TOKENS", "Stop once KV position reaches TOKENS; 0 = disabled" },
    { "min-think",        NULL,{NULL, NULL},            OPT_INT,    OPT_F_NO_CLEARS, CMD_DEBUG_TPS, SEC_PROMPT, offsetof(xellm_cli_opts, min_think), 0, "TOKENS", "Minimum <think> tokens before </think> or EOS (default: 0)" },
    { "header",           NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_DEBUG_TPS, SEC_PROMPT, offsetof(xellm_cli_opts, header), 0, NULL, "Print CSV header row on stdout (default: --header)" },

    /* Chat & Agentic Options */
    { "system",           "s", {NULL, NULL},            OPT_STR,    0, CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_CHAT, offsetof(xellm_cli_opts, system), 0, "TEXT", "Optional system prompt prepended to conversation" },
    { "tools",            NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_NO_CLEARS, CMD_CHAT | CMD_DEBUG_TPS, SEC_CHAT, 0, CUST_TOOLS, "MODES", "Enable tool calling: read, write, memtree (comma-separated)" },
    { "memtree-mode",     NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_CHAT | CMD_DEBUG_TPS, SEC_CHAT, 0, CUST_MEMTREE_MODE, "MODE", "Memory tree mode: normal, task, compact, explore (default: normal)" },
    { "memtree-max-ctx",  NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_NO_CLEARS, CMD_CHAT | CMD_DEBUG_TPS, SEC_CHAT, 0, CUST_MEMTREE_MAX_CTX, "N|Nk|off", "Force rewind compaction once context reaches N tokens (default: off)" },
    { "display",          NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_CHAT, SEC_CHAT, 0, CUST_DISPLAY, "MODE", "Tool call display mode: compact, standard, full (default: standard)" },
    { "think",            NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR | OPT_F_OPT_ARG, CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_CHAT, 0, CUST_THINK, "VAL", "Reasoning trace: off, on/unlimited, effort, or token budget N" },
    { "reasoning-effort", NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_CHAT, SEC_CHAT, 0, CUST_REASONING_EFFORT, "LEVEL", "Reasoning effort (off|minimal|low|medium|high|xhigh|max|0%..100%)" },
    { "reasoning-budget", NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_CHAT | CMD_SERVE, SEC_CHAT, 0, CUST_REASONING_BUDGET, "N", "Max thinking tokens per reasoning block (-1 = unlimited, 0 = off)" },
    { "raw",              NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_CHAT, offsetof(xellm_cli_opts, raw), 0, NULL, "Raw output without terminal rendering / <think> extraction" },

    /* Server Options */
    { "host",             NULL,{NULL, NULL},            OPT_STR,    0, CMD_SERVE, SEC_SERVE, offsetof(xellm_cli_opts, host), 0, "ADDR", "Bind address (default: 127.0.0.1)" },
    { "port",             "P", {NULL, NULL},            OPT_INT,    OPT_F_PORT, CMD_SERVE, SEC_SERVE, offsetof(xellm_cli_opts, port), 0, "PORT", "Listen TCP port (default: 8080)" },
    { "unix-socket",      NULL,{NULL, NULL},            OPT_STR,    0, CMD_SERVE, SEC_SERVE, offsetof(xellm_cli_opts, unix_socket), 0, "PATH", "Also listen on a Unix domain socket at PATH" },
    { "model-name",       NULL,{"alias", NULL},         OPT_STR,    0, CMD_SERVE, SEC_SERVE, offsetof(xellm_cli_opts, model_name), 0, "NAME", "Override served model ID (default: MODEL filename stem)" },
    { "verbose",          "v", {NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_SERVE, SEC_SERVE, offsetof(xellm_cli_opts, verbose), 0, NULL, "Detailed conversation sizes, speeds, and live progress" },

    /* Benchmark Options */
    { "pp",               NULL,{NULL, NULL},            OPT_INT,    0, CMD_BENCH, SEC_BENCH, offsetof(xellm_cli_opts, pp), 0, "TOKENS", "Prompt tokens per prefill pass; 0 = skip (default: 128)" },
    { "tg",               NULL,{NULL, NULL},            OPT_INT,    0, CMD_BENCH, SEC_BENCH, offsetof(xellm_cli_opts, tg), 0, "TOKENS", "Generated tokens per decode pass; 0 = skip (default: 32)" },
    { "depth",            NULL,{NULL, NULL},            OPT_STR,    0, CMD_BENCH, SEC_BENCH, offsetof(xellm_cli_opts, depth), 0, "D1,D2", "Comma-separated prior KV cache depths (default: 0)" },
    { "reps",             NULL,{NULL, NULL},            OPT_INT,    OPT_F_POSITIVE, CMD_BENCH, SEC_BENCH, offsetof(xellm_cli_opts, reps), 0, "N", "Repetitions per depth; reports median (default: 3)" },

    /* Logits Options */
    { "dump-tokens",      NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_LOGITS, SEC_LOGITS, offsetof(xellm_cli_opts, dump_tokens), 0, NULL, "Print token IDs as JSON and exit (default: --no-dump-tokens)" },
    { "all-pos",          NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_LOGITS, SEC_LOGITS, offsetof(xellm_cli_opts, all_pos), 0, NULL, "Dump logits for every prompt position (default: --all-pos)" },
    { "gen",              NULL,{NULL, NULL},            OPT_INT,    0, CMD_LOGITS, SEC_LOGITS, offsetof(xellm_cli_opts, gen), 0, "N", "Also run N greedy decode steps and dump their logits (default: 0)" },
    { "out",              "o", {NULL, NULL},            OPT_STR,    0, CMD_LOGITS, SEC_LOGITS, offsetof(xellm_cli_opts, out_path), 0, "FILE", "Output binary logits file (XELLMLG1 format)" },

    /* Sampling Options */
    { "temp",             NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, 0, CUST_TEMP, "inherit|off|FLOAT", "Sampling temperature; off/0 = greedy argmax (default: inherit)" },
    { "top-k",            NULL,{"topk", NULL},          OPT_INT,    OPT_F_INHERIT_NEG1 | OPT_F_OFF_ZERO, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(xellm_cli_opts, topk), 0, "inherit|off|INT", "Top-K sampling cutoff; off/0 = disabled (default: inherit)" },
    { "top-p",            NULL,{"topp", NULL},          OPT_FLOAT,  OPT_F_INHERIT_NEG1 | OPT_F_OFF_ONE | OPT_F_PROBABILITY, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(xellm_cli_opts, topp), 0, "inherit|off|FLOAT", "Top-P cumulative probability; off/1.0 = disabled (default: inherit)" },
    { "min-p",            NULL,{"minp", NULL},          OPT_FLOAT,  OPT_F_INHERIT_NEG1 | OPT_F_OFF_ZERO | OPT_F_PROBABILITY, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(xellm_cli_opts, minp), 0, "inherit|off|FLOAT", "Min-P probability threshold; off/0.0 = disabled (default: inherit)" },
    { "repeat-penalty",   NULL,{"repeat_penalty", "repeat-pen"}, OPT_FLOAT, OPT_F_INHERIT_NEG1 | OPT_F_OFF_ONE, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(xellm_cli_opts, repeat_penalty), 0, "inherit|off|FLOAT", "Repetition penalty; off/1.0 = disabled (default: inherit)" },
    { "repeat-last-n",    NULL,{"repeat_last_n", "penalty-last-n"}, OPT_INT, OPT_F_INHERIT_NEG1 | OPT_F_OFF_ZERO, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(xellm_cli_opts, penalty_last_n), 0, "inherit|off|INT", "Window of recent tokens to penalize; off/0 = disabled (default: inherit)" },
    { "seed",             NULL,{NULL, NULL},            OPT_U64,    0, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DEBUG_TPS, SEC_SAMPLING, offsetof(xellm_cli_opts, seed), 0, "UINT64", "RNG seed for stochastic sampling (default: 1)" },

    /* Engine Options */
    { "ctx",              NULL,{NULL, NULL},            OPT_INT,    OPT_F_INHERIT_NEG1, CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_LOGITS | CMD_DEBUG_TPS, SEC_ENGINE, offsetof(xellm_cli_opts, ctx), 0, "inherit|TOKENS", "Max context length (default: inherit)" },
    { NULL,               "t", {NULL, NULL},            OPT_INT,    0, CMD_ENGINE, SEC_ENGINE, offsetof(xellm_cli_opts, threads), 0, "THREADS", "Worker thread count; 0 = auto fast cores (default: 0)" },
    { "batch",            NULL,{"chunk-size", NULL},    OPT_INT,    OPT_F_AUTO_ZERO, CMD_ENGINE, SEC_ENGINE, offsetof(xellm_cli_opts, batch), 0, "TOKENS", "Prefill micro-batch chunk size; 0 = auto (default: 0)" },
    { "pin",              NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_ENGINE, SEC_ENGINE, offsetof(xellm_cli_opts, pin), 0, NULL, "Pin worker threads to logical CPUs (default: --pin)" },
    { "cpu-list",         NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_NO_CLEARS, CMD_ENGINE, SEC_ENGINE, 0, CUST_CPU_LIST, "LIST", "Pin workers to explicit CPU list/ranges (e.g. 0-5,6,10)" },
    { "profile",          NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_SERVE | CMD_BENCH, SEC_ENGINE, offsetof(xellm_cli_opts, profile), 0, NULL, "Print timing breakdown (default: --no-profile)" },
    { "moe-trace",        NULL,{NULL, NULL},            OPT_STR,    OPT_F_NO_CLEARS, CMD_RUN, SEC_ENGINE, offsetof(xellm_cli_opts, moe_trace), 0, "FILE", "Log per-token MoE experts/weights as TSV ('-' = stderr)" },
    { "gpu",              NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_ENGINE | CMD_INFO, SEC_ENGINE, 0, CUST_GPU, NULL, "Enable Intel Level Zero XMX GPU acceleration (default: --gpu)" },
    { "gpu-min-n",        NULL,{NULL, NULL},            OPT_CUSTOM, 0, CMD_ENGINE, SEC_ENGINE, 0, CUST_GPU_MIN_N, "N", "Minimum batch for auto GPU dispatch (CLI > XELLM_GPU_MIN_N > 4)" },
    { "gpu-head",         NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_ENGINE, SEC_ENGINE, offsetof(xellm_cli_opts, gpu_head), 0, NULL, "Use experimental GPU output head (default: --no-gpu-head)" },
    { "gpu-tg",           NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_ENGINE, SEC_ENGINE, offsetof(xellm_cli_opts, gpu_tg), 0, NULL, "Use GPU n=1 MoE GEMV offload (default: --no-gpu-tg)" },
    { "repack-exps",      NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR | OPT_F_OPT_ARG, CMD_ENGINE | CMD_INFO, SEC_ENGINE, 0, CUST_REPACK_EXPS, "auto|off|core|all", "Pre-repack MoE expert weights into RAM/USM (default: auto)" },
    { "kv-f16",           NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_ENGINE, SEC_ENGINE, offsetof(xellm_cli_opts, kv_f16), 0, NULL, "Store attention KV cache in FP16 (default: --kv-f16)" },
    { "kv-tq4",           NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_ENGINE, SEC_ENGINE, offsetof(xellm_cli_opts, kv_tq4), 0, NULL, "Store attention KV cache in 4-bit TurboQuant (FWHT + Lloyd-Max, default: off)" },
    { "kv-cache",         NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_ENGINE, offsetof(xellm_cli_opts, kv_cache), 0, NULL, "Enable persistent on-disk prefix-trie KV cache (default: on in chat/serve, off in run)" },
    { "kv-cache-dir",     NULL,{NULL, NULL},            OPT_STR,    OPT_F_NO_CLEARS, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_ENGINE, offsetof(xellm_cli_opts, kv_cache_dir), 0, "PATH", "On-disk KV cache directory (default: $XDG_CACHE_HOME/xellm/kv)" },
    { "kv-cache-max",     NULL,{NULL, NULL},            OPT_STR,    OPT_F_NO_CLEARS, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_ENGINE, offsetof(xellm_cli_opts, kv_cache_max), 0, "SIZE", "Remember disk budget per cache directory (initially 1G, 0 disables this run)" },
    { "mem-watch",        NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_CHAT | CMD_SERVE | CMD_RUN, SEC_ENGINE, offsetof(xellm_cli_opts, mem_watch), 0, NULL, "Monitor weight residency & auto-warm cold/evicted weights (default: --mem-watch)" },
    { "fp16",             NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_ENGINE, SEC_ENGINE, offsetof(xellm_cli_opts, fp16), 0, NULL, "Use unquantized float activations instead of Q8 (default: --no-fp16)" },
    { "act-f16",          NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_ENGINE, SEC_ENGINE, 0, CUST_ACT_F16, NULL, "Use GPU XMX FP16 activations with on-the-fly dequant (default: --act-f16)" },
    { "act-q8",           NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_ENGINE, SEC_ENGINE, 0, CUST_ACT_Q8, NULL, "Use quantized INT8 Q8_0 GPU XMX DPAS activations (default: --no-act-q8)" },
    { "act-f32",          NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_ENGINE, SEC_ENGINE, offsetof(xellm_cli_opts, act_f32), 0, NULL, "Use GPU XMX F32 (split-FP16) activations (default: --no-act-f32)" },

    /* Speculative Decoding Options */
    { "spec",             NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DOWNLOAD, SEC_SPEC, 0, CUST_SPEC, NULL, "Enable available speculative decoding methods" },
    { "ngram",            NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, offsetof(xellm_cli_opts, ngram), 0, NULL, "Try token-history lookup before DSpark or MTP on any model (default: off)" },
    { "ngram-n",          NULL,{NULL, NULL},            OPT_INT,    0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, offsetof(xellm_cli_opts, ngram_n), 0, "INT", "N-gram length for prompt-lookup matching (default: table by spec-draft)" },
    { "ngram-draft",      NULL,{NULL, NULL},            OPT_INT,    0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, offsetof(xellm_cli_opts, ngram_draft), 0, "INT", "Max prompt-lookup draft tokens per step (default: table by spec-draft)" },
    { "mtp",              NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DOWNLOAD, SEC_SPEC, 0, CUST_MTP, NULL, "Enable Multi-Token Prediction speculative decoding (default: only for T-Qwen4 on AMD)" },
    { "mtp-path",         NULL,{"mtp-file", NULL},      OPT_CUSTOM, 0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, 0, CUST_MTP_PATH, "FILE", "Companion MTP GGUF (e.g. mtp-*.gguf; auto-detected if omitted)" },
    { "mtp-draft",        NULL,{NULL, NULL},            OPT_INT,    0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, offsetof(xellm_cli_opts, mtp_draft), 0, "INT", "Max MTP draft tokens; 0 = model default (default: 0)" },
    { "mtp-p-min",        NULL,{NULL, NULL},            OPT_FLOAT,  OPT_F_INHERIT_NEG1 | OPT_F_PROBABILITY, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, offsetof(xellm_cli_opts, mtp_p_min), 0, "FLOAT", "Min top-1 prob to continue MTP drafting; -1 = auto (default: -1)" },
    { "dspark",           NULL,{NULL, NULL},            OPT_CUSTOM, OPT_F_BOOL_PAIR, CMD_RUN | CMD_CHAT | CMD_SERVE | CMD_DOWNLOAD, SEC_SPEC, 0, CUST_DSPARK, NULL, "Enable DSpark speculative decoding (auto-discovers dspark-*.gguf)" },
    { "dspark-path",      NULL,{"dspark-file", NULL},   OPT_CUSTOM, 0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, 0, CUST_DSPARK_PATH, "FILE", "Companion DSpark DFlash GGUF drafter (auto-detected if omitted)" },
    { "dspark-draft",     NULL,{NULL, NULL},            OPT_INT,    0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, offsetof(xellm_cli_opts, dspark_draft), 0, "INT", "Max DSpark draft tokens; 0 = model default (default: 0)" },
    { "display-spec",     NULL,{NULL, NULL},            OPT_BOOL_PAIR, 0, CMD_RUN | CMD_CHAT | CMD_SERVE, SEC_SPEC, offsetof(xellm_cli_opts, display_spec), 0, NULL, "Highlight accepted speculative tokens (default: --no-display-spec)" },
};

static const char *section_title(cli_section_t sec, uint32_t cmd_mask) {
    switch (sec) {
    case SEC_HF:       return "Hugging Face Options";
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

void cli_print_help_options(FILE *f, uint32_t cmd_mask) {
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

static const cli_opt_def *find_cli_opt(const char *opt, int *is_neg_out) {
    const size_t n_opts = sizeof(g_cli_opts) / sizeof(g_cli_opts[0]);
    *is_neg_out = 0;
    if (opt[0] == '-' && opt[1] && opt[1] != '-' && opt[2] == '\0') {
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

int cli_parse_model_opts(unsigned cmd_mask, int argc, char **argv, xellm_cli_opts *o) {
    *o = (xellm_cli_opts){
        .threads = 0, .ctx = -1, .n_predict = 32, .has_n = 0, .min_think = 0, .header = 1,
        .batch = 0, .pp = 128, .tg = 32, .reps = 3, .topk = -1, .pin = 1,
        .gpu = -1, .gpu_min_n = 0, .gpu_head = 0, .gpu_tg = -1, .repack_exps = XELLM_REPACK_EXPS_AUTO,
        .think = 1, .think_budget = -1, .think_effort = NULL, .raw = 0, .verbose = 0,
        .fp16 = 0, .act_f16 = -1, .act_f32 = -1, .kv_f16 = -1, .kv_tq4 = 0, .kv_cache = -1, .kv_cache_dir = NULL,
        .mem_watch = memw_env_default(),
        .has_temp = 0, .temp = -1.0f, .topp = -1.0f, .minp = -1.0f,
        .repeat_penalty = -1.0f, .penalty_last_n = -1, .seed = 1,
        .image_max_size = 512, .dump_tokens = 0, .all_pos = 1, .gen = 0,
        .depth = "0", .memtree_mode = XELLM_MEMTREE_MODE_NORMAL,
        .host = "127.0.0.1", .port = 8080, .mtp_p_min = -1.0f
    };
    int positional_only = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!positional_only && is_help(a)) return 1;
        if (!positional_only && !strcmp(a, "--")) {
            positional_only = 1;
            continue;
        }
        if (positional_only || a[0] != '-') {
            const unsigned vision = CMD_OCR | CMD_RUN | CMD_CHAT | CMD_SERVE;
            if (!o->model_path) o->model_path = a;
            else if ((cmd_mask & vision) && !o->mmproj) o->mmproj = a;
            else {
                fprintf(stderr, "error: unexpected extra argument '%s'\n", a);
                return -1;
            }
            continue;
        }

        const char *eq = strchr(a, '=');
        char opt_buf[64];
        const char *opt = a;
        const char *v = NULL;
        if (eq) {
            size_t n = (size_t)(eq - a);
            if (n >= sizeof(opt_buf)) {
                fprintf(stderr, "error: unknown option '%s'\n", a);
                return -1;
            }
            memcpy(opt_buf, a, n);
            opt_buf[n] = 0;
            opt = opt_buf;
            v = eq + 1;
        }
        int neg;
        const cli_opt_def *d = find_cli_opt(opt, &neg);
        if (!d) {
            fprintf(stderr, "error: unknown option '%s'\n", opt);
            return -1;
        }
        if (!(d->subcmd_mask & cmd_mask)) {
            fprintf(stderr, "error: option '%s' is not supported by this command\n", opt);
            return -1;
        }

        int boolean = d->kind == OPT_BOOL_PAIR || neg ||
                      ((d->flags & OPT_F_BOOL_PAIR) &&
                       !(d->flags & OPT_F_OPT_ARG) && d->custom_id != CUST_GPU);
        int bool_value = boolean ? parse_bool(v) : 1;
        if (bool_value < 0) {
            fprintf(stderr, "error: option '%s' expects true or false (got '%s')\n", opt, v);
            return -1;
        }
        if (!v && !boolean && !(d->flags & (OPT_F_BOOL_PAIR | OPT_F_OPT_ARG))) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: option '%s' requires a value\n", opt);
                return -1;
            }
            v = argv[++i];
        }

        void *field = (char *)o + d->field_off;
        int valid = 1;
        switch (d->kind) {
        case OPT_BOOL_PAIR:
            *(int *)field = neg ? !bool_value : bool_value;
            break;
        case OPT_INT: {
            if (neg) {
                if (bool_value) *(int *)field = 0;
                break;
            }
            int val;
            int min = (d->flags & OPT_F_INHERIT_NEG1) ? -1 :
                      (d->flags & OPT_F_POSITIVE) ? 1 : 0;
            int max = (d->flags & OPT_F_PORT) ? 65535 : INT_MAX;
            if ((d->flags & OPT_F_INHERIT_NEG1) && !strcasecmp(v, "inherit")) val = -1;
            else if ((d->flags & OPT_F_OFF_ZERO) && !strcasecmp(v, "off")) val = 0;
            else if ((d->flags & OPT_F_AUTO_ZERO) && !strcasecmp(v, "auto")) val = 0;
            else if (cli_parse_int(v, &val) != 0) { valid = 0; break; }
            valid = val >= min && val <= max;
            if (valid) *(int *)field = val;
            break;
        }
        case OPT_FLOAT: {
            float val;
            if ((d->flags & OPT_F_INHERIT_NEG1) && !strcasecmp(v, "inherit")) val = -1.0f;
            else if ((d->flags & OPT_F_OFF_ZERO) && !strcasecmp(v, "off")) val = 0.0f;
            else if ((d->flags & OPT_F_OFF_ONE) && !strcasecmp(v, "off")) val = 1.0f;
            else if (cli_parse_float(v, &val) != 0) { valid = 0; break; }
            valid = ((val == -1.0f && (d->flags & OPT_F_INHERIT_NEG1)) || val >= 0.0f) &&
                    (!(d->flags & OPT_F_PROBABILITY) || val <= 1.0f);
            if (valid) *(float *)field = val;
            break;
        }
        case OPT_U64:
            valid = cli_parse_u64(v, field) == 0;
            break;
        case OPT_STR:
            if (!neg) *(const char **)field = v;
            else if (bool_value) *(const char **)field = NULL;
            break;
        case OPT_CUSTOM: {
            int rc = apply_custom_opt(o, d->custom_id, neg, v, &i, argc, argv);
            if (rc == OPT_DIAGNOSED) return -1;
            valid = rc == 0;
            break;
        }
        }
        if (!valid) {
            fprintf(stderr, "error: invalid value '%s' for '%s'\n", v ? v : "", opt);
            return -1;
        }
    }
#if XELLM_BUILD_HF
    if (o->hf_mmproj && o->mmproj) {
        fprintf(stderr, "error: choose one projector path or --hf-mmproj\n");
        return -1;
    }
    if (cmd_mask != CMD_DOWNLOAD && o->model_path && !o->hf_repo) {
        size_t len = strlen(o->model_path);
        struct stat st;
        if ((len < 5 || strcasecmp(o->model_path + len - 5, ".gguf")) &&
            stat(o->model_path, &st) && (errno == ENOENT || errno == ENOTDIR)) {
            o->hf_repo = o->model_path;
            o->model_path = NULL;
        }
    }
#endif
    if (o->model_path && o->hf_repo) {
        fprintf(stderr, "error: choose one model path or --hf-model repository\n");
        return -1;
    }
    if (cmd_mask != CMD_DOWNLOAD && !o->hf_repo &&
        (o->hf_file || o->hf_revision || (o->hf_vision && o->model_path))) {
        fprintf(stderr, "error: remote model options require --hf-model\n");
        return -1;
    }
    int can_pick = cmd_mask == CMD_DOWNLOAD;
#if XELLM_BUILD_HF
    can_pick |= cmd_mask == CMD_CHAT;
#endif
    if (!o->model_path && !o->hf_repo && !can_pick) {
        fprintf(stderr, "error: missing required MODEL.gguf argument\n");
        return -1;
    }
    if (o->kv_cache_max && (cmd_mask & (CMD_RUN | CMD_CHAT | CMD_SERVE))) {
        uint64_t bytes;
        if (xellm_kv_cache_parse_size(o->kv_cache_max, &bytes) != 0) {
            fprintf(stderr, "error: invalid --kv-cache-max size '%s'\n", o->kv_cache_max);
            return -1;
        }
    }
    if (cmd_mask == CMD_BENCH) {
        int32_t *depths = NULL;
        int n = parse_ids(o->depth, &depths);
        int64_t max_depth = INT_MAX - (int64_t)o->pp - o->tg - 8;
        int valid = n > 0;
        for (int i = 0; i < n; i++) valid &= depths[i] <= max_depth;
        free(depths);
        if (!valid) {
            fprintf(stderr, "error: --depth must list nonnegative depths that fit with --pp and --tg\n");
            return -1;
        }
    }
    return 0;
}
