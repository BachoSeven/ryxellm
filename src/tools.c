#define _GNU_SOURCE
#include "chat_fmt.h"
#include <ctype.h>
#include <dirent.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <glob.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <regex.h>
#include <signal.h>

static const volatile sig_atomic_t *g_tools_abort = NULL;

void tools_set_abort(const volatile sig_atomic_t *flag) {
    g_tools_abort = flag;
}

static inline int tools_aborted(void) {
    return g_tools_abort && *g_tools_abort;
}
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

static const char *READ_TOOLS_SCHEMA =
"<tools>\n"
"{\"name\": \"read_file\", \"description\": \"Read file contents with line range support. Returns numbered lines. Prefer reading in ~20 lines top chunks to stay concise, or pass end_line=-1 to read to the end of the file.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\", \"description\": \"Relative or absolute path to the file\"}, \"start_line\": {\"type\": \"integer\", \"description\": \"1-based starting line number (inclusive, default 1; negative values count from end of file, e.g. -20 for 20th line from end)\"}, \"end_line\": {\"type\": \"integer\", \"description\": \"1-based ending line number (inclusive, default start+20; use -1 to read to end of file, or negative values to count from end; if omitted, only ~20 lines are returned, not the whole file)\"}}, \"required\": [\"path\"]}}\n"
"{\"name\": \"glob_files\", \"description\": \"Find files matching a glob pattern (e.g. \\\"*.c\\\", \\\"src/**/*.h\\\"). Respects VCS ignored files by default.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\", \"description\": \"Glob pattern to match file paths\"}, \"path\": {\"type\": \"string\", \"description\": \"Base directory to search in (default: .)\"}, \"limit\": {\"type\": \"integer\", \"description\": \"Maximum number of files to return (default 15)\"}, \"include_ignored\": {\"type\": \"boolean\", \"description\": \"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\"}}, \"required\": [\"pattern\"]}}\n"
"{\"name\": \"grep_files\", \"description\": \"Search for text or line regex pattern across files in a directory or file. Supports line regular expressions (e.g. pattern '^#+' to quickly get a fast grasp of markdown files by matching headers). Respects VCS ignored files by default.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\", \"description\": \"Search pattern or regular expression (e.g. '^#+' for markdown headers)\"}, \"path\": {\"type\": \"string\", \"description\": \"Directory or file path to search in (default: .)\"}, \"limit\": {\"type\": \"integer\", \"description\": \"Maximum matches to return (default 15)\"}, \"include_ignored\": {\"type\": \"boolean\", \"description\": \"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\"}}, \"required\": [\"pattern\"]}}\n"
"</tools>";

static const char *READ_TOOLS_SCHEMA_GEMMA4 =
"<|tool>declaration:read_file{description:<|\"|>Read file contents with line range support. Returns numbered lines. Prefer reading in ~20 lines top chunks to stay concise, or pass end_line=-1 to read to the end of the file.<|\"|>,parameters:{properties:{end_line:{description:<|\"|>1-based ending line number (inclusive, default start+20; use -1 to read to end of file, or negative values to count from end; if omitted, only ~20 lines are returned, not the whole file)<|\"|>,type:<|\"|>INTEGER<|\"|>},path:{description:<|\"|>Relative or absolute path to the file<|\"|>,type:<|\"|>STRING<|\"|>},start_line:{description:<|\"|>1-based starting line number (inclusive, default 1; negative values count from end of file, e.g. -20 for 20th line from end)<|\"|>,type:<|\"|>INTEGER<|\"|>}},required:[<|\"|>path<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:glob_files{description:<|\"|>Find files matching a glob pattern (e.g. \"*.c\", \"src/**/*.h\"). Respects VCS ignored files by default.<|\"|>,parameters:{properties:{include_ignored:{description:<|\"|>If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.<|\"|>,type:<|\"|>BOOLEAN<|\"|>},limit:{description:<|\"|>Maximum number of files to return (default 15)<|\"|>,type:<|\"|>INTEGER<|\"|>},path:{description:<|\"|>Base directory to search in (default: .)<|\"|>,type:<|\"|>STRING<|\"|>},pattern:{description:<|\"|>Glob pattern to match file paths<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>pattern<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:grep_files{description:<|\"|>Search for text or line regex pattern across files in a directory or file. Supports line regular expressions (e.g. pattern '^#+' to quickly get a fast grasp of markdown files by matching headers). Respects VCS ignored files by default.<|\"|>,parameters:{properties:{include_ignored:{description:<|\"|>If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.<|\"|>,type:<|\"|>BOOLEAN<|\"|>},limit:{description:<|\"|>Maximum matches to return (default 15)<|\"|>,type:<|\"|>INTEGER<|\"|>},path:{description:<|\"|>Directory or file path to search in (default: .)<|\"|>,type:<|\"|>STRING<|\"|>},pattern:{description:<|\"|>Search pattern or regular expression (e.g. '^#+' for markdown headers)<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>pattern<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>";

static const char *READ_TOOLS_SCHEMA_QWEN35 =
"# Tools\n\n"
"You have access to the following functions:\n\n"
"<tools>\n"
"{\"name\": \"read_file\", \"description\": \"Read file contents with line range support. Returns numbered lines. Prefer reading in ~20 lines top chunks to stay concise, or pass end_line=-1 to read to the end of the file.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\", \"description\": \"Relative or absolute path to the file\"}, \"start_line\": {\"type\": \"integer\", \"description\": \"1-based starting line number (inclusive, default 1; negative values count from end of file, e.g. -20 for 20th line from end)\"}, \"end_line\": {\"type\": \"integer\", \"description\": \"1-based ending line number (inclusive, default start+20; use -1 to read to end of file, or negative values to count from end; if omitted, only ~20 lines are returned, not the whole file)\"}}, \"required\": [\"path\"]}}\n"
"{\"name\": \"glob_files\", \"description\": \"Find files matching a glob pattern (e.g. \\\"*.c\\\", \\\"src/**/*.h\\\"). Respects VCS ignored files by default.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\", \"description\": \"Glob pattern to match file paths\"}, \"path\": {\"type\": \"string\", \"description\": \"Base directory to search in (default: .)\"}, \"limit\": {\"type\": \"integer\", \"description\": \"Maximum number of files to return (default 15)\"}, \"include_ignored\": {\"type\": \"boolean\", \"description\": \"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\"}}, \"required\": [\"pattern\"]}}\n"
"{\"name\": \"grep_files\", \"description\": \"Search for text or line regex pattern across files in a directory or file. Supports line regular expressions (e.g. pattern '^#+' to quickly get a fast grasp of markdown files by matching headers). Respects VCS ignored files by default.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\", \"description\": \"Search pattern or regular expression (e.g. '^#+' for markdown headers)\"}, \"path\": {\"type\": \"string\", \"description\": \"Directory or file path to search in (default: .)\"}, \"limit\": {\"type\": \"integer\", \"description\": \"Maximum matches to return (default 15)\"}, \"include_ignored\": {\"type\": \"boolean\", \"description\": \"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\"}}, \"required\": [\"pattern\"]}}\n"
"</tools>\n\n"
"If you choose to call a function only reply in the following format with NO suffix:\n\n"
"<tool_call>\n"
"<function=example_function>\n"
"<parameter=example_parameter>\n"
"value\n"
"</parameter>\n"
"</function>\n"
"</tool_call>\n\n"
"<IMPORTANT>\n"
"Reminder:\n"
"- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
"- Required parameters MUST be specified\n"
"- You may provide optional extra parameters\n"
"- You MUST NOT include any other text in the response if you call a function\n"
"</IMPORTANT>";

static const char *READ_TOOLS_SCHEMA_INKLING2 =
"["
"{\"description\":\"Read file contents with line range support. Returns numbered lines. Prefer reading in ~20 lines top chunks to stay concise, or pass end_line=-1 to read to the end of the file.\",\"name\":\"read_file\",\"parameters\":{\"properties\":{\"end_line\":{\"description\":\"1-based ending line number (inclusive, default start+20; use -1 to read to end of file, or negative values to count from end; if omitted, only ~20 lines are returned, not the whole file)\",\"type\":\"integer\"},\"path\":{\"description\":\"Relative or absolute path to the file\",\"type\":\"string\"},\"start_line\":{\"description\":\"1-based starting line number (inclusive, default 1; negative values count from end of file, e.g. -20 for 20th line from end)\",\"type\":\"integer\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Find files matching a glob pattern (e.g. \\\"*.c\\\", \\\"src/**/*.h\\\"). Respects VCS ignored files by default.\",\"name\":\"glob_files\",\"parameters\":{\"properties\":{\"include_ignored\":{\"description\":\"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\",\"type\":\"boolean\"},\"limit\":{\"description\":\"Maximum number of files to return (default 15)\",\"type\":\"integer\"},\"path\":{\"description\":\"Base directory to search in (default: .)\",\"type\":\"string\"},\"pattern\":{\"description\":\"Glob pattern to match file paths\",\"type\":\"string\"}},\"required\":[\"pattern\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Search for text or line regex pattern across files in a directory or file. Supports line regular expressions (e.g. pattern '^#+' to quickly get a fast grasp of markdown files by matching headers). Respects VCS ignored files by default.\",\"name\":\"grep_files\",\"parameters\":{\"properties\":{\"include_ignored\":{\"description\":\"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\",\"type\":\"boolean\"},\"limit\":{\"description\":\"Maximum matches to return (default 15)\",\"type\":\"integer\"},\"path\":{\"description\":\"Directory or file path to search in (default: .)\",\"type\":\"string\"},\"pattern\":{\"description\":\"Search pattern or regular expression (e.g. '^#+' for markdown headers)\",\"type\":\"string\"}},\"required\":[\"pattern\"],\"type\":\"object\"},\"type\":\"function\"}"
"]";

const char *tools_read_schema(void) {
    return READ_TOOLS_SCHEMA;
}

const char *tools_read_schema_for_style(lfm_chat_style style) {
    if (style == LFM_CHAT_GEMMA4) return READ_TOOLS_SCHEMA_GEMMA4;
    if (style == LFM_CHAT_QWEN35) return READ_TOOLS_SCHEMA_QWEN35;
    if (style == LFM_CHAT_INKLING2) return READ_TOOLS_SCHEMA_INKLING2;
    return READ_TOOLS_SCHEMA;
}

void tools_get_chat_fmt(lfm_chat_style style, lfm_chat_fmt *fmt) {
    if (!fmt) return;
    if (style == LFM_CHAT_GEMMA4) {
        fmt->style = LFM_CHAT_GEMMA4;
        fmt->turn_open_fmt = "<|turn>%s\n";
        fmt->turn_close = "<turn|>\n";
        fmt->asst_role = "model";
        fmt->think_sys_marker = "<|think|>\n";
        fmt->think_open = "<|channel>thought\n";
        fmt->think_close = "<channel|>";
        fmt->tool_open = "<|tool_call>";
        fmt->tool_close = "<tool_call|>";
        fmt->tool_resp_yield = "<|tool_response>";
    } else if (style == LFM_CHAT_INKLING2) {
        fmt->style = LFM_CHAT_INKLING2;
        fmt->turn_open_fmt = "<|message_%s|><|content_text|>";
        fmt->turn_close = "<|end_message|>";
        fmt->asst_role = "model";
        fmt->think_sys_marker = "Thinking effort level: 0.9";
        fmt->think_open = "<|content_thinking|>";
        fmt->think_close = "<|end_message|>";
        fmt->tool_open = "<|content_invoke_tool_json|>";
        fmt->tool_close = "<|end_message|>";
        fmt->tool_resp_yield = NULL;
    } else if (style == LFM_CHAT_QWEN35) {
        fmt->style = LFM_CHAT_QWEN35;
        fmt->turn_open_fmt = "<|im_start|>%s\n";
        fmt->turn_close = "<|im_end|>\n";
        fmt->asst_role = "assistant";
        fmt->think_sys_marker = NULL;
        fmt->think_open = "<think>";
        fmt->think_close = "</think>";
        fmt->tool_open = "<tool_call>";
        fmt->tool_close = "</tool_call>";
        fmt->tool_resp_yield = NULL;
    } else {
        fmt->style = LFM_CHAT_CHATML;
        fmt->turn_open_fmt = "<|im_start|>%s\n";
        fmt->turn_close = "<|im_end|>\n";
        fmt->asst_role = "assistant";
        fmt->think_sys_marker = NULL;
        fmt->think_open = "<think>";
        fmt->think_close = "</think>";
        fmt->tool_open = "<tool_call>";
        fmt->tool_close = "</tool_call>";
        fmt->tool_resp_yield = NULL;
    }
}

void lfm_think_init(lfm_think_cfg *cfg, lfm_chat_style style, int enabled,
                    const char *effort_arg, int budget_arg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof *cfg);
    if (enabled) {
        cfg->enabled = 1;
        cfg->budget = -1;
        snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s",
                 style == LFM_CHAT_INKLING2 ? "high" : "on");
        snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s",
                 style == LFM_CHAT_INKLING2 ? "0.9" : "1");
    } else {
        cfg->enabled = 0;
        cfg->budget = 0;
        snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
        snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "0");
    }
    if (effort_arg && *effort_arg) {
        lfm_think_cfg tmp = *cfg;
        char dummy[192];
        if (lfm_think_parse_arg(&tmp, style, effort_arg, dummy, sizeof dummy) == 0) {
            *cfg = tmp;
        } else if (!strcasecmp(effort_arg, "off") || !strcasecmp(effort_arg, "none")) {
            cfg->enabled = 0;
            cfg->budget = 0;
            snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
            snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "0");
        }
    }
    if (budget_arg >= 0) {
        if (budget_arg == 0) {
            cfg->enabled = 0;
            cfg->budget = 0;
            snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
            snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "0");
        } else {
            cfg->enabled = 1;
            cfg->budget = budget_arg;
        }
    }
}

int lfm_think_parse_arg(lfm_think_cfg *cfg, lfm_chat_style style, const char *arg,
                        char *msg, size_t msg_cap) {
    if (!cfg) return -1;
    char a[64] = { 0 };
    if (arg) {
        while (*arg == ' ' || *arg == '\t') arg++;
        size_t len = strlen(arg);
        while (len > 0 && (arg[len - 1] == ' ' || arg[len - 1] == '\t' ||
                           arg[len - 1] == '\r' || arg[len - 1] == '\n')) len--;
        if (len >= sizeof a) len = sizeof a - 1;
        if (len > 0) memcpy(a, arg, len);
        a[len] = 0;
    }
    if (!a[0]) {
        lfm_think_format_status(cfg, style, msg, msg_cap);
        return -1;
    }

    if (style == LFM_CHAT_INKLING2) {
        static const struct {
            const char *alias;
            const char *name;
            const char *val;
            int enabled;
        } ink_map[] = {
            { "off",     "off",     "0",    0 },
            { "none",    "off",     "0",    0 },
            { "minimal", "minimal", "0.1",  1 },
            { "low",     "low",     "0.2",  1 },
            { "medium",  "medium",  "0.7",  1 },
            { "high",    "high",    "0.9",  1 },
            { "on",      "high",    "0.9",  1 },
            { "default", "high",    "0.9",  1 },
            { "xhigh",   "xhigh",   "0.99", 1 },
            { "max",     "max",     "0.99", 1 },
        };
        for (size_t i = 0; i < sizeof(ink_map) / sizeof(ink_map[0]); i++) {
            if (!strcasecmp(a, ink_map[i].alias)) {
                cfg->enabled = ink_map[i].enabled;
                cfg->budget = ink_map[i].enabled ? -1 : 0;
                snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", ink_map[i].name);
                snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", ink_map[i].val);
                if (msg && msg_cap > 0) {
                    snprintf(msg, msg_cap, "[thinking effort: %s (%s)]",
                             cfg->effort_name, cfg->effort_val);
                }
                return 0;
            }
        }
        char *end = NULL;
        double v = strtod(a, &end);
        if (end && end != a && *end == 0 && isfinite(v)) {
            if (v >= 0.0 && v <= 0.99 + 1e-9) {
                if (v <= 1e-6) {
                    cfg->enabled = 0;
                    cfg->budget = 0;
                    snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
                    snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "0");
                    if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: off (0)]");
                    return 0;
                }
                if (v > 0.99) v = 0.99;
                char fbuf[16];
                snprintf(fbuf, sizeof fbuf, "%.4f", v);
                size_t fl = strlen(fbuf);
                while (fl > 0 && fbuf[fl - 1] == '0') fbuf[--fl] = 0;
                if (fl > 0 && fbuf[fl - 1] == '.') fbuf[--fl] = 0;
                cfg->enabled = 1;
                cfg->budget = -1;
                snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", fbuf);
                snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", fbuf);
                if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: %s]", fbuf);
                return 0;
            }
            if (msg && msg_cap > 0) {
                snprintf(msg, msg_cap,
                         "[invalid effort '%s'; use off|minimal|low|medium|high|xhigh|max or 0.0..0.99]", a);
            }
            return -1;
        }
        if (msg && msg_cap > 0) {
            snprintf(msg, msg_cap,
                     "[unknown effort '%s'; use off|minimal|low|medium|high|xhigh|max or 0.0..0.99]", a);
        }
        return -1;
    }

    /* Binary-thinking models (LFM3, Qwen3.5, Gemma 4): /think <off|on|unlimited|N> */
    if (!strcasecmp(a, "off") || !strcasecmp(a, "none")) {
        cfg->enabled = 0;
        cfg->budget = 0;
        snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
        snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "0");
        if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking off]");
        return 0;
    }
    if (!strcasecmp(a, "on") || !strcasecmp(a, "unlimited") || !strcasecmp(a, "default")) {
        cfg->enabled = 1;
        cfg->budget = -1;
        snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "on");
        snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "1");
        if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking on (unlimited)]");
        return 0;
    }
    if (!strcasecmp(a, "minimal") || !strcasecmp(a, "low") || !strcasecmp(a, "medium") ||
        !strcasecmp(a, "high") || !strcasecmp(a, "xhigh") || !strcasecmp(a, "max")) {
        if (msg && msg_cap > 0) {
            snprintf(msg, msg_cap,
                     "[this model does not support effort levels; thinking level is a max token count — use /think <off|on|N>, e.g. /think 256]");
        }
        return -1;
    }
    char *end = NULL;
    long n = strtol(a, &end, 10);
    if (end && end != a && *end == 0) {
        if (n == 0) {
            cfg->enabled = 0;
            cfg->budget = 0;
            snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
            snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "0");
            if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking off]");
            return 0;
        }
        if (n == -1) {
            cfg->enabled = 1;
            cfg->budget = -1;
            snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "on");
            snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "1");
            if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking on (unlimited)]");
            return 0;
        }
        if (n > 0 && n <= INT_MAX) {
            cfg->enabled = 1;
            cfg->budget = (int)n;
            snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "budget");
            snprintf(cfg->effort_val, sizeof cfg->effort_val, "%ld", n);
            if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking on (max %d tok)]", cfg->budget);
            return 0;
        }
        if (msg && msg_cap > 0) {
            snprintf(msg, msg_cap, "[invalid thinking budget '%s'; use off, on, unlimited, or a positive integer]", a);
        }
        return -1;
    }
    if (msg && msg_cap > 0) {
        snprintf(msg, msg_cap,
                 "[unknown /think value '%s'; this model uses a max token count — use /think <off|on|N>]", a);
    }
    return -1;
}

void lfm_think_format_short(const lfm_think_cfg *cfg, lfm_chat_style style, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    if (!cfg || !cfg->enabled) {
        snprintf(buf, cap, "off");
        return;
    }
    if (style == LFM_CHAT_INKLING2) {
        if (strcmp(cfg->effort_name, cfg->effort_val) == 0) {
            snprintf(buf, cap, "%s", cfg->effort_val);
        } else {
            snprintf(buf, cap, "%s (%s)", cfg->effort_name, cfg->effort_val);
        }
        return;
    }
    if (cfg->budget > 0) snprintf(buf, cap, "max %d tok", cfg->budget);
    else                 snprintf(buf, cap, "on");
}

void lfm_think_format_status(const lfm_think_cfg *cfg, lfm_chat_style style, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    if (style == LFM_CHAT_INKLING2) {
        char sh[48];
        lfm_think_format_short(cfg, style, sh, sizeof sh);
        if (!cfg || !cfg->enabled) {
            snprintf(buf, cap,
                     "[thinking effort: off (0) — usage: /think <off|minimal|low|medium|high|xhigh|max|0.0..0.99>]");
        } else {
            snprintf(buf, cap,
                     "[thinking effort: %s — usage: /think <off|minimal|low|medium|high|xhigh|max|0.0..0.99>]", sh);
        }
        return;
    }
    if (!cfg || !cfg->enabled) {
        snprintf(buf, cap,
                 "[thinking: off — this model uses a max token count: /think <off|on|N>]");
    } else if (cfg->budget > 0) {
        snprintf(buf, cap,
                 "[thinking: max %d tok — this model uses a max token count: /think <off|on|N>]",
                 cfg->budget);
    } else {
        snprintf(buf, cap,
                 "[thinking: on (unlimited) — this model uses a max token count: /think <off|on|N>]");
    }
}

int lfm_utf8_complete(const char *s, int len) {
    if (!s || len <= 0) return 1;
    int i = 0;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        int need = 1;
        if ((c & 0x80) == 0) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        if (i + need > len) return 0;
        i += need;
    }
    return 1;
}

static void trim_quotes(char *s) {
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n'))
        s[--len] = 0;
    size_t start = 0;
    while (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n') start++;
    if (start > 0) {
        memmove(s, s + start, len - start + 1);
        len -= start;
    }
    if (len >= 2 && ((s[0] == '"' && s[len - 1] == '"') || (s[0] == '\'' && s[len - 1] == '\''))) {
        s[len - 1] = 0;
        memmove(s, s + 1, len - 1);
    }
}

/* Trim any trailing proper prefix of expected closing tags during streaming. */
static void trim_partial_tag_suffix(char *s, const char * const *tags, int n_tags) {
    if (!s || !*s) return;
    size_t len = strlen(s);
    size_t best_cut = 0;
    for (int i = 0; i < n_tags; i++) {
        const char *tag = tags[i];
        size_t tlen = strlen(tag);
        size_t max_k = tlen - 1;
        if (max_k > len) max_k = len;
        for (size_t k = max_k; k >= 1; k--) {
            if (!memcmp(s + len - k, tag, k)) {
                if (k > best_cut) best_cut = k;
                break;
            }
        }
    }
    if (best_cut > 0) {
        s[len - best_cut] = 0;
    }
}

static size_t clamp_partial_tag_span(const char *s, size_t len, const char * const *tags, int n_tags) {
    size_t best_cut = 0;
    for (int i = 0; i < n_tags; i++) {
        const char *tag = tags[i];
        size_t tlen = strlen(tag);
        size_t max_k = tlen - 1;
        if (max_k > len) max_k = len;
        for (size_t k = max_k; k >= 1; k--) {
            if (!memcmp(s + len - k, tag, k)) {
                if (k > best_cut) best_cut = k;
                break;
            }
        }
    }
    return len - best_cut;
}

/* ---------- Gemma-4 DSL tool-call parser: call:fn{k:<|"|>v<|"|>,n:123} ---------- */

static void gemma4_trim_span(const char **s_io, const char **e_io) {
    const char *s = *s_io, *e = *e_io;
    while (s < e && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) s++;
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) e--;
    *s_io = s;
    *e_io = e;
}

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
} g4_jbuf;

static void g4_putc(g4_jbuf *b, char c) {
    if (b->buf && b->len + 1 < b->cap) b->buf[b->len++] = c;
}
static void g4_puts(g4_jbuf *b, const char *s, size_t n) {
    if (!b->buf) return;
    size_t avail = (b->cap > b->len + 1) ? (b->cap - b->len - 1) : 0;
    size_t cp = n < avail ? n : avail;
    if (cp > 0) memcpy(b->buf + b->len, s, cp);
    b->len += cp;
}
static void g4_put_json_str(g4_jbuf *b, const char *s, size_t n) {
    g4_putc(b, '"');
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') g4_puts(b, "\\\"", 2);
        else if (c == '\\') g4_puts(b, "\\\\", 2);
        else if (c == '\n') g4_puts(b, "\\n", 2);
        else if (c == '\r') g4_puts(b, "\\r", 2);
        else if (c == '\t') g4_puts(b, "\\t", 2);
        else if (c < 0x20) {
            char esc[8];
            int k = snprintf(esc, sizeof esc, "\\u%04x", c);
            if (k > 0) g4_puts(b, esc, (size_t)k);
        } else g4_putc(b, (char)c);
    }
    g4_putc(b, '"');
}

/* Scan end of one Gemma-4 value (handling <|"|>...<|"|> and nested {}/[]).
 * Sets *val_next to position right after the value (before ',' or '}'). */
static void gemma4_scan_value(const char *s, const char *end, const char **val_end,
                              int *is_g4_str) {
    *is_g4_str = 0;
    if ((size_t)(end - s) >= 5 && !memcmp(s, "<|\"|>", 5)) {
        *is_g4_str = 1;
        const char *q = s + 5;
        const char *close = memmem(q, (size_t)(end - q), "<|\"|>", 5);
        *val_end = close ? (close + 5) : end;
        return;
    }
    int depth = 0;
    const char *p = s;
    while (p < end) {
        if ((size_t)(end - p) >= 5 && !memcmp(p, "<|\"|>", 5)) {
            const char *close = memmem(p + 5, (size_t)(end - (p + 5)), "<|\"|>", 5);
            if (!close) { p = end; break; }
            p = close + 5;
            continue;
        }
        if (*p == '"') {
            p++;
            while (p < end) {
                if (*p == '\\' && p + 1 < end) { p += 2; continue; }
                if (*p == '"') { p++; break; }
                p++;
            }
            continue;
        }
        if (*p == '{' || *p == '[') depth++;
        else if (*p == '}' || *p == ']') {
            if (depth == 0) break;
            depth--;
            if (depth == 0) { p++; break; }
        } else if (*p == ',' && depth == 0) {
            break;
        }
        p++;
    }
    *val_end = p;
}

static void gemma4_emit_json_value(g4_jbuf *jb, const char *s, const char *end) {
    gemma4_trim_span(&s, &end);
    if (s >= end) { g4_puts(jb, "null", 4); return; }
    size_t len = (size_t)(end - s);
    if (len >= 10 && !memcmp(s, "<|\"|>", 5) && !memcmp(end - 5, "<|\"|>", 5)) {
        g4_put_json_str(jb, s + 5, len - 10);
        return;
    }
    if ((s[0] == '"' && end[-1] == '"') && len >= 2) {
        g4_put_json_str(jb, s + 1, len - 2);
        return;
    }
    if (s[0] == '{' && end[-1] == '}' && len >= 2) {
        g4_putc(jb, '{');
        const char *p = s + 1, *lim = end - 1;
        int first = 1;
        while (p < lim) {
            while (p < lim && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
            if (p >= lim) break;
            const char *ks = p;
            const char *colon = NULL;
            while (p < lim) {
                if ((size_t)(lim - p) >= 5 && !memcmp(p, "<|\"|>", 5)) {
                    const char *c2 = memmem(p + 5, (size_t)(lim - (p + 5)), "<|\"|>", 5);
                    if (!c2) { p = lim; break; }
                    p = c2 + 5;
                    continue;
                }
                if (*p == ':') { colon = p; break; }
                p++;
            }
            if (!colon) break;
            const char *ke = colon;
            gemma4_trim_span(&ks, &ke);
            if ((size_t)(ke - ks) >= 10 && !memcmp(ks, "<|\"|>", 5) && !memcmp(ke - 5, "<|\"|>", 5)) {
                ks += 5; ke -= 5;
            }
            const char *vs = colon + 1;
            while (vs < lim && (*vs == ' ' || *vs == '\t' || *vs == '\r' || *vs == '\n')) vs++;
            const char *ve = vs;
            int is_str = 0;
            gemma4_scan_value(vs, lim, &ve, &is_str);
            if (!first) g4_putc(jb, ',');
            first = 0;
            g4_put_json_str(jb, ks, (size_t)(ke - ks));
            g4_putc(jb, ':');
            gemma4_emit_json_value(jb, vs, ve);
            p = ve;
        }
        g4_putc(jb, '}');
        return;
    }
    if (s[0] == '[' && end[-1] == ']' && len >= 2) {
        g4_putc(jb, '[');
        const char *p = s + 1, *lim = end - 1;
        int first = 1;
        while (p < lim) {
            while (p < lim && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
            if (p >= lim) break;
            const char *ve = p;
            int is_str = 0;
            gemma4_scan_value(p, lim, &ve, &is_str);
            if (!first) g4_putc(jb, ',');
            first = 0;
            gemma4_emit_json_value(jb, p, ve);
            p = ve;
        }
        g4_putc(jb, ']');
        return;
    }
    if ((len == 4 && !memcmp(s, "true", 4)) ||
        (len == 5 && !memcmp(s, "false", 5)) ||
        (len == 4 && !memcmp(s, "null", 4))) {
        g4_puts(jb, s, len);
        return;
    }
    /* Check numeric literal */
    int is_num = (len > 0);
    for (size_t i = 0; i < len && is_num; i++) {
        char c = s[i];
        if (!isdigit((unsigned char)c) && c != '-' && c != '+' && c != '.' && c != 'e' && c != 'E') is_num = 0;
    }
    if (is_num) g4_puts(jb, s, len);
    else g4_put_json_str(jb, s, len);
}

static char *tools_dup_n(const char *s, size_t len) {
    char *p = malloc(len + 1);
    if (!p) return NULL;
    if (len > 0 && s) memcpy(p, s, len);
    p[len] = 0;
    return p;
}

void tool_call_free(tool_call *call) {
    if (!call) return;
    free(call->func_name);
    for (int i = 0; i < call->n_params; i++) {
        free(call->params[i].name);
        free(call->params[i].value);
    }
    free(call->params);
    memset(call, 0, sizeof *call);
}

int tool_call_set_func(tool_call *call, const char *name, size_t len) {
    if (!call) return -1;
    char *dup = tools_dup_n(name ? name : "", len);
    if (!dup) return -1;
    free(call->func_name);
    call->func_name = dup;
    return 0;
}

int tool_call_add_param(tool_call *call, const char *name, size_t name_len,
                        const char *val, size_t val_len) {
    if (!call) return -1;
    if (call->n_params >= call->cap_params) {
        int ncap = call->cap_params > 0 ? call->cap_params * 2 : 4;
        tool_param *np = realloc(call->params, (size_t)ncap * sizeof(tool_param));
        if (!np) return -1;
        call->params = np;
        call->cap_params = ncap;
    }
    char *dn = tools_dup_n(name ? name : "", name_len);
    char *dv = tools_dup_n(val ? val : "", val_len);
    if (!dn || !dv) {
        free(dn);
        free(dv);
        return -1;
    }
    call->params[call->n_params].name = dn;
    call->params[call->n_params].value = dv;
    call->n_params++;
    return 0;
}

int tool_call_copy(tool_call *dst, const tool_call *src) {
    if (!dst) return -1;
    if (dst == src) return 0;
    tool_call_free(dst);
    if (!src) return 0;
    if (src->func_name) {
        if (tool_call_set_func(dst, src->func_name, strlen(src->func_name)) != 0) {
            tool_call_free(dst);
            return -1;
        }
    }
    for (int i = 0; i < src->n_params; i++) {
        const char *pn = src->params[i].name ? src->params[i].name : "";
        const char *pv = src->params[i].value ? src->params[i].value : "";
        if (tool_call_add_param(dst, pn, strlen(pn), pv, strlen(pv)) != 0) {
            tool_call_free(dst);
            return -1;
        }
    }
    return 0;
}

static int parse_gemma4_dsl(const char *text, size_t len, int streaming,
                            tool_call *call, char *json_out, size_t json_cap) {
    if (call) tool_call_free(call);
    const char *start = text;
    const char *end = text + len;
    const char *tag = memmem(start, (size_t)(end - start), "<|tool_call>", 12);
    if (tag) {
        start = tag + 12;
        const char *close = memmem(start, (size_t)(end - start), "<tool_call|>", 12);
        if (!close && !streaming) return 0;
        if (close) end = close;
        else if (streaming && end > start) {
            const char * const g4_end_tags[] = { "<tool_call|>" };
            end = start + clamp_partial_tag_span(start, (size_t)(end - start), g4_end_tags, 1);
        }
    }
    gemma4_trim_span(&start, &end);
    if ((size_t)(end - start) < 5 || memcmp(start, "call:", 5) != 0) return 0;
    const char *fn_start = start + 5;
    while (fn_start < end && (*fn_start == ' ' || *fn_start == '\t')) fn_start++;
    const char *brace = memchr(fn_start, '{', (size_t)(end - fn_start));
    const char *fn_end = brace ? brace : end;
    while (fn_end > fn_start && (fn_end[-1] == ' ' || fn_end[-1] == '\t' || fn_end[-1] == '\r' || fn_end[-1] == '\n')) fn_end--;
    size_t fn_len = (size_t)(fn_end - fn_start);
    if (fn_len == 0) return 0;
    if (call) {
        if (tool_call_set_func(call, fn_start, fn_len) != 0) return 0;
    }
    if (!brace) {
        if (json_out && json_cap > 2) snprintf(json_out, json_cap, "{}");
        return streaming ? 1 : 0;
    }
    const char *close_brace = NULL;
    if (end > brace && end[-1] == '}') close_brace = end - 1;
    if (!close_brace && !streaming) return 0;

    if (json_out && json_cap > 0) {
        g4_jbuf jb = { json_out, 0, json_cap };
        gemma4_emit_json_value(&jb, brace, close_brace ? close_brace + 1 : end);
        if (jb.len == 0) g4_puts(&jb, "{}", 2);
        if (jb.len < jb.cap) jb.buf[jb.len] = 0;
        else if (jb.cap > 0) jb.buf[jb.cap - 1] = 0;
    }
    if (!call) return 1;

    const char *p = brace + 1;
    const char *lim = close_brace ? close_brace : end;
    while (p < lim) {
        while (p < lim && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
        if (p >= lim) break;
        const char *ks = p;
        const char *colon = NULL;
        while (p < lim) {
            if ((size_t)(lim - p) >= 5 && !memcmp(p, "<|\"|>", 5)) {
                const char *c2 = memmem(p + 5, (size_t)(lim - (p + 5)), "<|\"|>", 5);
                if (!c2) { p = lim; break; }
                p = c2 + 5;
                continue;
            }
            if (*p == ':') { colon = p; break; }
            p++;
        }
        if (!colon) break;
        const char *ke = colon;
        gemma4_trim_span(&ks, &ke);
        if ((size_t)(ke - ks) >= 10 && !memcmp(ks, "<|\"|>", 5) && !memcmp(ke - 5, "<|\"|>", 5)) {
            ks += 5; ke -= 5;
        }
        size_t klen = (size_t)(ke - ks);
        const char *vs = colon + 1;
        while (vs < lim && (*vs == ' ' || *vs == '\t' || *vs == '\r' || *vs == '\n')) vs++;
        const char *ve = vs;
        int is_str = 0;
        gemma4_scan_value(vs, lim, &ve, &is_str);
        if (klen > 0) {
            const char *raw_s = vs, *raw_e = ve;
            if (is_str && (size_t)(raw_e - raw_s) >= 5 && !memcmp(raw_s, "<|\"|>", 5)) {
                raw_s += 5;
                if ((size_t)(raw_e - raw_s) >= 5 && !memcmp(raw_e - 5, "<|\"|>", 5)) {
                    raw_e -= 5;
                } else if (streaming && raw_e > raw_s) {
                    const char * const g4_str_tags[] = { "<|\"|>", "<tool_call|>" };
                    raw_e = raw_s + clamp_partial_tag_span(raw_s, (size_t)(raw_e - raw_s), g4_str_tags, 2);
                    gemma4_trim_span(&raw_s, &raw_e);
                }
            } else {
                gemma4_trim_span(&raw_s, &raw_e);
                if ((size_t)(raw_e - raw_s) >= 2 && raw_s[0] == '"' && raw_e[-1] == '"') {
                    raw_s++;
                    raw_e--;
                }
            }
            size_t vlen = (size_t)(raw_e - raw_s);
            tool_call_add_param(call, ks, klen, raw_s, vlen);
        }
        p = ve;
    }
    return call->func_name && call->func_name[0] != 0;
}

int tools_gemma4_call_to_json(const char *body, size_t body_len,
                              char *name_out, size_t name_cap,
                              char *json_out, size_t json_cap) {
    if (!body || body_len == 0) return 0;
    tool_call tc = { 0 };
    int rc = parse_gemma4_dsl(body, body_len, 0, &tc, json_out, json_cap);
    if (!rc) {
        tool_call_free(&tc);
        return 0;
    }
    if (name_out && name_cap > 0) {
        snprintf(name_out, name_cap, "%s", tc.func_name ? tc.func_name : "");
    }
    tool_call_free(&tc);
    return 1;
}

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *parse_json_str(const char *p, const char *end, char *out, size_t cap, size_t *len_out) {
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t len = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) {
            char e = *p++;
            switch (e) {
            case 'n': c = '\n'; break;
            case 'r': c = '\r'; break;
            case 't': c = '\t'; break;
            case 'b': c = '\b'; break;
            case 'f': c = '\f'; break;
            default: c = e; break;
            }
        }
        if (out && len + 1 < cap) out[len] = c;
        len++;
    }
    if (out && cap > 0) out[len < cap ? len : cap - 1] = 0;
    if (len_out) *len_out = len < cap ? len : (cap > 0 ? cap - 1 : 0);
    if (p >= end || *p != '"') return NULL;
    return p + 1;
}

static const char *skip_json_val(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return p;
    if (*p == '"') {
        p++;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) p += 2;
            else p++;
        }
        return p < end ? p + 1 : end;
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 0, in_str = 0;
        while (p < end) {
            if (in_str) {
                if (*p == '\\' && p + 1 < end) p += 2;
                else { if (*p == '"') in_str = 0; p++; }
            } else {
                if (*p == '"') in_str = 1;
                else if (*p == open) depth++;
                else if (*p == close && --depth == 0) return p + 1;
                p++;
            }
        }
        return end;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static int parse_inkling2_json(const char *text, int streaming, tool_call *call) {
    const char *tag = strstr(text, "<|content_invoke_tool_json|>");
    const char *p = tag ? tag + 28 : text;
    const char *end = p + strlen(p);
    if (tag) {
        const char *em = strstr(p, "<|end_message|>");
        if (em) end = em;
        else if (!streaming) return 0;
    }
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return 0;
    p++;
    int has_close = 0;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) break;
        if (*p == '}') { has_close = 1; break; }
        if (*p == ',') { p++; continue; }
        char key[128]; size_t klen = 0;
        const char *np = parse_json_str(p, end, key, sizeof key, &klen);
        if (!np) break;
        p = skip_ws(np, end);
        if (p >= end || *p != ':') break;
        p = skip_ws(p + 1, end);
        if (p >= end) break;
        if (!strcmp(key, "name")) {
            char fn[256]; size_t flen = 0;
            const char *vp = parse_json_str(p, end, fn, sizeof fn, &flen);
            if (!vp) break;
            if (flen > 0) tool_call_set_func(call, fn, flen);
            p = vp;
        } else if (!strcmp(key, "args") && *p == '{') {
            p++;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end) break;
                if (*p == '}') { p++; break; }
                if (*p == ',') { p++; continue; }
                char pk[128]; size_t pklen = 0;
                const char *kp = parse_json_str(p, end, pk, sizeof pk, &pklen);
                if (!kp) break;
                p = skip_ws(kp, end);
                if (p >= end || *p != ':') break;
                p = skip_ws(p + 1, end);
                if (p >= end) break;
                if (*p == '"') {
                    char *vbuf = malloc((size_t)(end - p) + 1);
                    if (!vbuf) break;
                    size_t vlen = 0;
                    const char *vp = parse_json_str(p, end, vbuf, (size_t)(end - p) + 1, &vlen);
                    if (vp || streaming) tool_call_add_param(call, pk, pklen, vbuf, vlen);
                    free(vbuf);
                    if (!vp) break;
                    p = vp;
                } else {
                    const char *vp = skip_json_val(p, end);
                    if (vp > p) tool_call_add_param(call, pk, pklen, p, (size_t)(vp - p));
                    p = vp;
                }
            }
        } else {
            p = skip_json_val(p, end);
        }
    }
    if (!call->func_name || !call->func_name[0]) return 0;
    return (streaming || has_close) ? 1 : 0;
}

int tools_parse_call(const char *text, tool_call *call) {
    tool_call_free(call);
    if (!text || !call) return 0;
    const char *ink = strstr(text, "<|content_invoke_tool_json|>");
    if (ink) {
        return parse_inkling2_json(ink, 0, call);
    }
    const char *g4 = strstr(text, "<|tool_call>");
    if (g4) {
        return parse_gemma4_dsl(g4, strlen(g4), 0, call, NULL, 0);
    }
    const char *tc_start = strstr(text, "<tool_call>");
    if (!tc_start) return 0;
    const char *tc_end = strstr(tc_start, "</tool_call>");
    if (!tc_end) return 0;

    const char *fn_tag = strstr(tc_start, "<function");
    if (!fn_tag || fn_tag > tc_end) return 0;
    const char *fn_start = fn_tag + 9;
    while (*fn_start == ' ' || *fn_start == '\t') fn_start++;
    if (!strncmp(fn_start, "name", 4)) {
        fn_start += 4;
        while (*fn_start == ' ' || *fn_start == '\t') fn_start++;
    }
    if (*fn_start == '=') fn_start++;
    while (*fn_start == ' ' || *fn_start == '\t' || *fn_start == '"' || *fn_start == '\'') fn_start++;
    const char *fn_end = fn_start;
    while (*fn_end && *fn_end != '>' && *fn_end != ' ' && *fn_end != '"' && *fn_end != '\'' && *fn_end != '\n') fn_end++;
    size_t fn_len = (size_t)(fn_end - fn_start);
    if (fn_len == 0) return 0;
    if (tool_call_set_func(call, fn_start, fn_len) != 0) return 0;

    const char *fn_close = strstr(fn_start, "</function>");
    int has_fn_close = (fn_close && fn_close <= tc_end);
    if (!has_fn_close) fn_close = tc_end;

    const char *p = strchr(fn_end, '>');
    if (!p || p > tc_end) return 0;
    p++;

    while (p < tc_end) {
        const char *param_tag = strstr(p, "<parameter");
        if (!param_tag || param_tag > tc_end) break;
        param_tag += 10;
        while (*param_tag == ' ' || *param_tag == '\t') param_tag++;
        if (!strncmp(param_tag, "name", 4)) {
            param_tag += 4;
            while (*param_tag == ' ' || *param_tag == '\t') param_tag++;
        }
        if (*param_tag == '=') param_tag++;
        while (*param_tag == ' ' || *param_tag == '\t' || *param_tag == '"' || *param_tag == '\'') param_tag++;
        const char *pname_end = param_tag;
        while (*pname_end && *pname_end != '>' && *pname_end != ' ' && *pname_end != '"' && *pname_end != '\'' && *pname_end != '\n') pname_end++;
        size_t pname_len = (size_t)(pname_end - param_tag);
        const char *val_start = strchr(pname_end, '>');
        if (!val_start || val_start > tc_end) break;
        val_start++;
        const char *val_end = strstr(val_start, "</parameter>");
        int has_param_close = (val_end && val_end <= tc_end);
        if (!has_param_close) {
            const char *next_param = strstr(val_start, "<parameter");
            if (next_param && next_param <= tc_end) val_end = next_param;
            else if (has_fn_close && fn_close >= val_start) val_end = fn_close;
            else val_end = tc_end;
        }

        if (pname_len > 0) {
            size_t val_len = (size_t)(val_end - val_start);
            if (tool_call_add_param(call, param_tag, pname_len, val_start, val_len) == 0) {
                trim_quotes(call->params[call->n_params - 1].value);
            }
        }
        p = has_param_close ? val_end + 12 : val_end;
    }
    if (!has_fn_close && call->n_params == 0) return 0;
    return 1;
}

int tools_parse_streaming(const char *text, tool_call *call) {
    tool_call_free(call);
    if (!text || !call) return 0;
    const char *ink = strstr(text, "<|content_invoke_tool_json|>");
    if (ink || (text[0] == '{' && strstr(text, "\"name\""))) {
        return parse_inkling2_json(ink ? ink : text, 1, call);
    }
    const char *g4 = strstr(text, "<|tool_call>");
    if (g4 || !strncmp(text, "call:", 5)) {
        const char *s = g4 ? g4 : text;
        return parse_gemma4_dsl(s, strlen(s), 1, call, NULL, 0);
    }
    const char *tc_start = strstr(text, "<tool_call>");
    if (!tc_start) tc_start = text;

    const char *fn_tag = strstr(tc_start, "<function");
    if (fn_tag) {
        const char *fn_start = fn_tag + 9;
        while (*fn_start == ' ' || *fn_start == '\t') fn_start++;
        if (!strncmp(fn_start, "name", 4)) {
            fn_start += 4;
            while (*fn_start == ' ' || *fn_start == '\t') fn_start++;
        }
        if (*fn_start == '=') fn_start++;
        while (*fn_start == ' ' || *fn_start == '\t' || *fn_start == '"' || *fn_start == '\'') fn_start++;
        const char *fn_end = fn_start;
        while (*fn_end && *fn_end != '>' && *fn_end != ' ' && *fn_end != '"' && *fn_end != '\'' && *fn_end != '\n') fn_end++;
        size_t fn_len = (size_t)(fn_end - fn_start);
        if (fn_len > 0) tool_call_set_func(call, fn_start, fn_len);
    }

    const char *p = tc_start;
    while (*p) {
        const char *param_tag = strstr(p, "<parameter");
        if (!param_tag) break;
        param_tag += 10;
        while (*param_tag == ' ' || *param_tag == '\t') param_tag++;
        if (!strncmp(param_tag, "name", 4)) {
            param_tag += 4;
            while (*param_tag == ' ' || *param_tag == '\t') param_tag++;
        }
        if (*param_tag == '=') param_tag++;
        while (*param_tag == ' ' || *param_tag == '\t' || *param_tag == '"' || *param_tag == '\'') param_tag++;
        const char *pname_end = param_tag;
        while (*pname_end && *pname_end != '>' && *pname_end != ' ' && *pname_end != '"' && *pname_end != '\'' && *pname_end != '\n') pname_end++;
        size_t pname_len = (size_t)(pname_end - param_tag);

        const char *val_start = strchr(pname_end, '>');
        if (val_start) {
            val_start++;
            const char *val_end = strstr(val_start, "</parameter>");
            if (val_end) {
                size_t val_len = (size_t)(val_end - val_start);
                if (pname_len > 0 && tool_call_add_param(call, param_tag, pname_len, val_start, val_len) == 0) {
                    trim_quotes(call->params[call->n_params - 1].value);
                }
                p = val_end + 12;
                continue;
            } else {
                const char *tc_end = strstr(val_start, "</tool_call>");
                size_t val_len = tc_end ? (size_t)(tc_end - val_start) : strlen(val_start);
                if (pname_len > 0 && tool_call_add_param(call, param_tag, pname_len, val_start, val_len) == 0) {
                    char *v = call->params[call->n_params - 1].value;
                    if (!tc_end) {
                        const char * const xml_tags[] = { "</parameter>", "</function>", "</tool_call>", "<parameter" };
                        trim_partial_tag_suffix(v, xml_tags, 4);
                    }
                    trim_quotes(v);
                }
                break;
            }
        } else {
            if (pname_len > 0) tool_call_add_param(call, param_tag, pname_len, "", 0);
            break;
        }
    }
    return call->func_name && call->func_name[0] != 0;
}

const char *tool_get_param(const tool_call *call, const char *param_name, const char *default_val) {
    if (!call || !param_name) return default_val;
    for (int i = 0; i < call->n_params; i++) {
        if (call->params[i].name && !strcmp(call->params[i].name, param_name)) {
            return call->params[i].value ? call->params[i].value : "";
        }
    }
    return default_val;
}

/* ---------- file type & binary detection helpers ---------- */
static int is_binary_buffer(const unsigned char *buf, size_t len) {
    if (len >= 4 && memcmp(buf, "\x7f\x45\x4c\x46", 4) == 0) return 1; /* ELF */
    if (len >= 4 && memcmp(buf, "GGUF", 4) == 0) return 1;             /* GGUF */
    if (len >= 4 && memcmp(buf, "\x89PNG", 4) == 0) return 1;          /* PNG */
    if (len >= 3 && memcmp(buf, "\xff\xd8\xff", 3) == 0) return 1;     /* JPEG */
    if (len >= 4 && memcmp(buf, "GIF8", 4) == 0) return 1;             /* GIF */
    if (len >= 4 && memcmp(buf, "PK\x03\x04", 4) == 0) return 1;       /* ZIP */
    if (len >= 4 && memcmp(buf, "\x00asm", 4) == 0) return 1;          /* WASM */
    for (size_t i = 0; i < len; i++) {
        if (buf[i] == 0) return 1;
    }
    return 0;
}

static void detect_builtin_magic(const unsigned char *buf, size_t len,
                                 char *mime, size_t mime_cap,
                                 char *desc, size_t desc_cap) {
    if (len >= 4 && memcmp(buf, "\x7f\x45\x4c\x46", 4) == 0) {
        snprintf(mime, mime_cap, "application/x-executable");
        snprintf(desc, desc_cap, "ELF binary executable/library");
        return;
    }
    if (len >= 4 && memcmp(buf, "GGUF", 4) == 0) {
        snprintf(mime, mime_cap, "application/x-gguf");
        snprintf(desc, desc_cap, "GGUF model file");
        return;
    }
    if (len >= 8 && memcmp(buf, "\x89PNG\r\n\x1a\n", 8) == 0) {
        snprintf(mime, mime_cap, "image/png");
        snprintf(desc, desc_cap, "PNG image");
        return;
    }
    if (len >= 3 && memcmp(buf, "\xff\xd8\xff", 3) == 0) {
        snprintf(mime, mime_cap, "image/jpeg");
        snprintf(desc, desc_cap, "JPEG image");
        return;
    }
    if (len >= 4 && memcmp(buf, "GIF8", 4) == 0) {
        snprintf(mime, mime_cap, "image/gif");
        snprintf(desc, desc_cap, "GIF image");
        return;
    }
    if (len >= 4 && memcmp(buf, "%PDF", 4) == 0) {
        snprintf(mime, mime_cap, "application/pdf");
        snprintf(desc, desc_cap, "PDF document");
        return;
    }
    if (len >= 4 && memcmp(buf, "PK\x03\x04", 4) == 0) {
        snprintf(mime, mime_cap, "application/zip");
        snprintf(desc, desc_cap, "Zip archive");
        return;
    }
    if (len >= 2 && memcmp(buf, "\x1f\x8b", 2) == 0) {
        snprintf(mime, mime_cap, "application/gzip");
        snprintf(desc, desc_cap, "gzip compressed data");
        return;
    }
    if (len >= 3 && memcmp(buf, "BZh", 3) == 0) {
        snprintf(mime, mime_cap, "application/x-bzip2");
        snprintf(desc, desc_cap, "bzip2 compressed data");
        return;
    }
    if (len >= 6 && memcmp(buf, "\xfd" "7zXZ\x00", 6) == 0) {
        snprintf(mime, mime_cap, "application/x-xz");
        snprintf(desc, desc_cap, "xz compressed data");
        return;
    }
    if (len >= 6 && memcmp(buf, "7z\xbc\xaf\x27\x1c", 6) == 0) {
        snprintf(mime, mime_cap, "application/x-7z-compressed");
        snprintf(desc, desc_cap, "7-zip archive data");
        return;
    }
    if (len >= 4 && memcmp(buf, "\x00asm", 4) == 0) {
        snprintf(mime, mime_cap, "application/wasm");
        snprintf(desc, desc_cap, "WebAssembly binary");
        return;
    }
    if (len >= 16 && memcmp(buf, "SQLite format 3\0", 16) == 0) {
        snprintf(mime, mime_cap, "application/vnd.sqlite3");
        snprintf(desc, desc_cap, "SQLite 3 database");
        return;
    }
    if (len >= 2 && memcmp(buf, "MZ", 2) == 0) {
        snprintf(mime, mime_cap, "application/x-dosexec");
        snprintf(desc, desc_cap, "DOS/Windows executable");
        return;
    }
    if (len >= 12 && memcmp(buf, "RIFF", 4) == 0 && memcmp(buf + 8, "WAVE", 4) == 0) {
        snprintf(mime, mime_cap, "audio/wav");
        snprintf(desc, desc_cap, "WAV audio");
        return;
    }
    if (len >= 12 && memcmp(buf, "RIFF", 4) == 0 && memcmp(buf + 8, "WEBP", 4) == 0) {
        snprintf(mime, mime_cap, "image/webp");
        snprintf(desc, desc_cap, "WebP image");
        return;
    }
    if (len >= 3 && memcmp(buf, "ID3", 3) == 0) {
        snprintf(mime, mime_cap, "audio/mpeg");
        snprintf(desc, desc_cap, "MP3 audio");
        return;
    }
    snprintf(mime, mime_cap, "application/octet-stream");
    snprintf(desc, desc_cap, "binary data");
}

static int run_file_cmd(const char *path, const char *flag, char *out, size_t cap) {
    int pfd[2];
    if (pipe(pfd) != 0) return 0;
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return 0;
    }
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        close(pfd[1]);
        if (flag) {
            execlp("file", "file", "-b", flag, path, (char *)NULL);
        } else {
            execlp("file", "file", "-b", path, (char *)NULL);
        }
        _exit(127);
    }
    close(pfd[1]);
    size_t n = 0;
    ssize_t rd;
    while ((rd = read(pfd[0], out + n, cap > n + 1 ? cap - 1 - n : 0)) > 0) {
        n += (size_t)rd;
    }
    close(pfd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (n > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        out[n] = '\0';
        while (n > 0 && (out[n - 1] == '\r' || out[n - 1] == '\n')) {
            out[--n] = '\0';
        }
        return 1;
    }
    return 0;
}

static void get_binary_info(const char *path, const unsigned char *buf, size_t len,
                            char *mime, size_t mime_cap,
                            char *desc, size_t desc_cap) {
    detect_builtin_magic(buf, len, mime, mime_cap, desc, desc_cap);
    char sys_mime[128] = {0};
    if (run_file_cmd(path, "--mime-type", sys_mime, sizeof sys_mime) && sys_mime[0]) {
        if (strcmp(sys_mime, "application/octet-stream") != 0 || strcmp(mime, "application/octet-stream") == 0) {
            snprintf(mime, mime_cap, "%s", sys_mime);
        }
    }
    char sys_desc[256] = {0};
    if (run_file_cmd(path, NULL, sys_desc, sizeof sys_desc) && sys_desc[0]) {
        snprintf(desc, desc_cap, "%s", sys_desc);
    }
}

/* ---------- tool: read_file ---------- */
static int count_file_lines(FILE *f) {
    if (fseek(f, 0, SEEK_SET) != 0) return 0;
    unsigned char buf[16384];
    int lines = 0;
    int has_bytes = 0;
    unsigned char last = '\n';
    size_t nr;
    while ((nr = fread(buf, 1, sizeof buf, f)) > 0) {
        has_bytes = 1;
        for (size_t i = 0; i < nr; i++) {
            if (buf[i] == '\n') lines++;
        }
        last = buf[nr - 1];
    }
    if (has_bytes && last != '\n') lines++;
    fseek(f, 0, SEEK_SET);
    return lines;
}

static int exec_read_file(const tool_call *call, char *out, size_t cap) {
    const char *path = tool_get_param(call, "path", "");
    if (!path || !*path) {
        snprintf(out, cap, "error: missing required parameter 'path'");
        return 1;
    }
    const char *s_line = tool_get_param(call, "start_line", "1");
    const char *e_line = tool_get_param(call, "end_line", "");
    int start_line_omitted = (!s_line || !*s_line);
    int end_line_omitted = (!e_line || !*e_line);
    int raw_start = start_line_omitted ? 1 : atoi(s_line);
    int raw_end = end_line_omitted ? 0 : atoi(e_line);

    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(out, cap, "error: cannot open file '%s'", path);
        return 1;
    }
    /* check for binary file */
    unsigned char head[1024];
    size_t nr = fread(head, 1, sizeof head, f);
    if (is_binary_buffer(head, nr)) {
        char mime[128] = {0}, desc[256] = {0};
        get_binary_info(path, head, nr, mime, sizeof mime, desc, sizeof desc);
        fclose(f);
        snprintf(out, cap, "error: '%s' appears to be a binary file (magic: %s, mime: %s)", path, desc, mime);
        return 1;
    }

    int known_total = -1;
    if (raw_start < 0 || (!end_line_omitted && raw_end < 0)) {
        known_total = count_file_lines(f);
    } else {
        fseek(f, 0, SEEK_SET);
    }

    int start = (raw_start < 0) ? (known_total + raw_start + 1) : raw_start;
    if (start < 1) start = 1;
    int end;
    if (end_line_omitted) {
        end = start + 20;
    } else if (raw_end < 0) {
        end = known_total + raw_end + 1;
    } else {
        end = raw_end;
    }

    if (!end_line_omitted && end < start) {
        int total_lines = (known_total >= 0) ? known_total : count_file_lines(f);
        fclose(f);
        if (total_lines == 0 || start > total_lines) {
            snprintf(out, cap, "[empty file or start_line %d beyond end of file (%d lines)]\n", start, total_lines);
        } else {
            snprintf(out, cap, "[empty range: start_line %d > end_line %d (%d total lines)]\n", start, end, total_lines);
        }
        return 0;
    }

    size_t pos = 0;
    int line_no = 0;
    char *line = NULL;
    size_t lcap = 0;
    ssize_t len;
    int lines_returned = 0;
    int has_more = 0;
    while (!tools_aborted() && (len = getline(&line, &lcap, f)) >= 0) {
        line_no++;
        if (line_no < start) continue;
        if (line_no > end) {
            has_more = 1;
            break;
        }
        size_t reserve = (cap > 512) ? 256 : 0;
        size_t avail = (cap > pos + reserve) ? (cap - pos - reserve) : 0;
        if (avail <= 1) {
            has_more = 1;
            break;
        }
        int n = snprintf(out + pos, avail, "%6d | %s", line_no, line);
        if (n > 0) {
            if ((size_t)n >= avail) {
                pos += avail - 1;
                if (pos > 0 && out[pos - 1] != '\n' && pos + 1 < cap) {
                    out[pos++] = '\n';
                    out[pos] = '\0';
                }
                lines_returned++;
                has_more = 1;
                break;
            }
            pos += (size_t)n;
        }
        lines_returned++;
        if (reserve > 0 && pos >= cap - reserve) {
            /* Check if any lines remain in file */
            if (getline(&line, &lcap, f) >= 0) {
                line_no++;
                has_more = 1;
            }
            break;
        }
    }

    int total_lines = line_no;
    if (known_total >= 0) {
        total_lines = known_total;
    } else if (has_more) {
        while ((len = getline(&line, &lcap, f)) >= 0) {
            total_lines++;
        }
    }
    free(line);
    fclose(f);

    if (tools_aborted()) {
        snprintf(out, cap, "[aborted]\n");
        return -1;
    }

    if (pos == 0) {
        snprintf(out, cap, "[empty file or start_line %d beyond end of file (%d lines)]\n", start, total_lines);
        return 0;
    }

    if (end_line_omitted && has_more) {
        snprintf(out + pos, cap > pos ? cap - pos : 0,
                 "\n... [end_line omitted: only %d lines were returned (lines %d-%d), not the whole file (%d total lines). Specify start_line and end_line (or end_line=-1 for whole file) to read more]\n",
                 lines_returned, start, start + lines_returned - 1, total_lines);
    } else if (has_more) {
        snprintf(out + pos, cap > pos ? cap - pos : 0,
                 "\n... [lines %d-%d of %d total lines. Specify start_line and end_line to read more]\n",
                 start, start + lines_returned - 1, total_lines);
    }
    return 0;
}

static int parse_bool_param(const char *val) {
    if (!val || !*val) return 0;
    return (!strcmp(val, "true") || !strcmp(val, "1") || !strcmp(val, "yes") || !strcmp(val, "on"));
}

/* Execute git ls-files to get all tracked + untracked non-ignored files.
 * Returns 0 on success, or -1 if git fails / not a git repository. */
static int git_list_files(const char *subpath, char ***out_files, int *out_count) {
    *out_files = NULL;
    *out_count = 0;

    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }

    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        close(pipefd[1]);

        char *argv[8];
        int argc = 0;
        argv[argc++] = "git";
        argv[argc++] = "ls-files";
        argv[argc++] = "-c";
        argv[argc++] = "-o";
        argv[argc++] = "--exclude-standard";
        if (subpath && *subpath && strcmp(subpath, ".") != 0) {
            argv[argc++] = "--";
            argv[argc++] = (char *)subpath;
        }
        argv[argc] = NULL;
        execvp("git", argv);
        _exit(127);
    }

    close(pipefd[1]);
    FILE *f = fdopen(pipefd[0], "r");
    if (!f) {
        close(pipefd[0]);
        int status;
        waitpid(pid, &status, 0);
        return -1;
    }

    int cap = 256;
    int count = 0;
    char **files = malloc((size_t)cap * sizeof(char *));
    if (!files) {
        fclose(f);
        int status;
        waitpid(pid, &status, 0);
        return -1;
    }

    char *line = NULL;
    size_t lcap = 0;
    ssize_t len;
    int aborted = 0;
    for (;;) {
        if (tools_aborted()) { aborted = 1; break; }
        struct pollfd pfd = { .fd = pipefd[0], .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, 25);
        if (pr == 0) continue;
        if (pr < 0) {
            if (tools_aborted()) { aborted = 1; break; }
            continue;
        }
        len = getline(&line, &lcap, f);
        if (len < 0) break;
        while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == '\n'))
            line[--len] = 0;
        if (len == 0) continue;
        if (count >= cap) {
            cap *= 2;
            char **next = realloc(files, (size_t)cap * sizeof(char *));
            if (!next) break;
            files = next;
        }
        files[count++] = strdup(line);
    }
    free(line);
    fclose(f);

    if (aborted) {
        kill(pid, SIGTERM);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (aborted || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        for (int i = 0; i < count; i++) free(files[i]);
        free(files);
        return -1;
    }

    *out_files = files;
    *out_count = count;
    return 0;
}

static int match_glob_file(const char *pattern, const char *path) {
    if (fnmatch(pattern, path, FNM_PATHNAME) == 0) return 1;
    if (fnmatch(pattern, path, 0) == 0) return 1;
    const char *slash = strrchr(path, '/');
    const char *bname = slash ? slash + 1 : path;
    if (fnmatch(pattern, bname, 0) == 0) return 1;
    return 0;
}

/* ---------- tool: glob_files ---------- */
typedef struct {
    char **paths;
    int count, cap, max;
    int include_ignored;
} glob_walk_ctx;

static void recursive_walk(const char *dir_path, const char *pattern, glob_walk_ctx *ctx) {
    if (ctx->count >= ctx->max || tools_aborted()) return;
    DIR *d = opendir(dir_path);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && !tools_aborted()) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        if (!ctx->include_ignored) {
            if (!strcmp(de->d_name, ".git") || !strcmp(de->d_name, "build") || !strcmp(de->d_name, "bin")) continue;
        } else {
            if (!strcmp(de->d_name, ".git")) continue;
        }
        char sub[1024];
        if (!strcmp(dir_path, ".")) snprintf(sub, sizeof sub, "%s", de->d_name);
        else snprintf(sub, sizeof sub, "%s/%s", dir_path, de->d_name);

        struct stat st;
        if (lstat(sub, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            recursive_walk(sub, pattern, ctx);
        } else if (S_ISREG(st.st_mode)) {
            if (match_glob_file(pattern, sub)) {
                if (ctx->count < ctx->cap) {
                    ctx->paths[ctx->count++] = strdup(sub);
                    if (ctx->count >= ctx->max) break;
                }
            }
        }
    }
    closedir(d);
}

static int exec_glob_files(const tool_call *call, char *out, size_t cap) {
    const char *pattern = tool_get_param(call, "pattern", "");
    if (!pattern || !*pattern) {
        snprintf(out, cap, "error: missing required parameter 'pattern'");
        return 1;
    }
    const char *base_dir = tool_get_param(call, "path", ".");
    if (!*base_dir) base_dir = ".";
    const char *limit_str = tool_get_param(call, "limit", "15");
    int limit = atoi(limit_str);
    if (limit < 1) limit = 15;
    if (limit > 500) limit = 500;
    int include_ignored = parse_bool_param(tool_get_param(call, "include_ignored", "false"));

    glob_walk_ctx ctx;
    ctx.cap = limit;
    ctx.max = limit;
    ctx.count = 0;
    ctx.paths = calloc((size_t)limit, sizeof(char *));
    ctx.include_ignored = include_ignored;

    int did_git = 0;
    if (!include_ignored) {
        char **files = NULL;
        int num_files = 0;
        if (git_list_files(base_dir, &files, &num_files) == 0) {
            did_git = 1;
            for (int i = 0; i < num_files && ctx.count < limit; i++) {
                if (match_glob_file(pattern, files[i])) {
                    ctx.paths[ctx.count++] = strdup(files[i]);
                }
            }
            for (int i = 0; i < num_files; i++) free(files[i]);
            free(files);
        }
    }

    if (!did_git && !tools_aborted()) {
        recursive_walk(base_dir, pattern, &ctx);
    }

    if (tools_aborted()) {
        for (int i = 0; i < ctx.count; i++) free(ctx.paths[i]);
        free(ctx.paths);
        snprintf(out, cap, "[aborted]\n");
        return -1;
    }

    size_t pos = 0;
    if (ctx.count == 0) {
        snprintf(out, cap, "No files matching pattern '%s'\n", pattern);
    } else {
        for (int i = 0; i < ctx.count; i++) {
            int n = snprintf(out + pos, cap > pos ? cap - pos : 0, "%s\n", ctx.paths[i]);
            if (n > 0) pos += (size_t)n;
            free(ctx.paths[i]);
        }
        if (ctx.count >= limit) {
            snprintf(out + pos, cap > pos ? cap - pos : 0,
                     "... [Limit of %d results reached. Use the 'limit' parameter to see more results if needed]\n", limit);
        }
    }
    free(ctx.paths);
    return 0;
}

/* ---------- tool: grep_files ---------- */
typedef struct {
    regex_t *re;
    const char *lit_pat;
    int count, max;
    char *out;
    size_t pos, cap;
} grep_ctx;

static void grep_file(const char *path, grep_ctx *gc) {
    if (gc->count >= gc->max) return;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    char head[512];
    size_t nr = fread(head, 1, sizeof head, f);
    for (size_t i = 0; i < nr; i++) {
        if (head[i] == 0) { fclose(f); return; }
    }
    fseek(f, 0, SEEK_SET);

    char *line = NULL;
    size_t lcap = 0;
    ssize_t len;
    int line_no = 0;
    while (!tools_aborted() && (len = getline(&line, &lcap, f)) >= 0 && gc->count < gc->max) {
        line_no++;
        while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == '\n')) line[--len] = 0;
        int match = 0;
        if (gc->re) match = (regexec(gc->re, line, 0, NULL, 0) == 0);
        else match = (strstr(line, gc->lit_pat) != NULL);

        if (match) {
            gc->count++;
            int n = snprintf(gc->out + gc->pos, gc->cap > gc->pos ? gc->cap - gc->pos : 0,
                             "%s:%d: %s\n", path, line_no, line);
            if (n > 0) gc->pos += (size_t)n;
            if (gc->pos >= gc->cap - 256) {
                gc->count = gc->max;
                break;
            }
        }
    }
    free(line);
    fclose(f);
}

static void grep_walk(const char *path, grep_ctx *gc, int include_ignored) {
    if (gc->count >= gc->max || tools_aborted()) return;
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISREG(st.st_mode)) {
        grep_file(path, gc);
    } else if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (!d) return;
        struct dirent *de;
        while (!tools_aborted() && (de = readdir(d)) != NULL && gc->count < gc->max) {
            if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
            if (!strcmp(de->d_name, ".git")) continue;
            if (!include_ignored && (!strcmp(de->d_name, "build") || !strcmp(de->d_name, "bin"))) continue;
            char sub[1024];
            if (!strcmp(path, ".")) snprintf(sub, sizeof sub, "%s", de->d_name);
            else snprintf(sub, sizeof sub, "%s/%s", path, de->d_name);
            grep_walk(sub, gc, include_ignored);
        }
        closedir(d);
    }
}

static int exec_grep_files(const tool_call *call, char *out, size_t cap) {
    const char *pattern = tool_get_param(call, "pattern", "");
    if (!pattern || !*pattern) {
        snprintf(out, cap, "error: missing required parameter 'pattern'");
        return 1;
    }
    const char *path = tool_get_param(call, "path", ".");
    if (!path || !*path) path = ".";
    const char *limit_str = tool_get_param(call, "limit", "15");
    int limit = atoi(limit_str);
    if (limit < 1) limit = 15;
    if (limit > 500) limit = 500;
    int include_ignored = parse_bool_param(tool_get_param(call, "include_ignored", "false"));

    grep_ctx gc;
    gc.count = 0;
    gc.max = limit;
    gc.out = out;
    gc.pos = 0;
    gc.cap = cap;
    gc.lit_pat = pattern;

    regex_t re;
    int is_re = (regcomp(&re, pattern, REG_EXTENDED | REG_NOSUB) == 0);
    gc.re = is_re ? &re : NULL;

    int did_git = 0;
    if (!include_ignored) {
        char **files = NULL;
        int num_files = 0;
        if (git_list_files(path, &files, &num_files) == 0) {
            did_git = 1;
            for (int i = 0; i < num_files && gc.count < gc.max; i++) {
                grep_file(files[i], &gc);
            }
            for (int i = 0; i < num_files; i++) free(files[i]);
            free(files);
        }
    }

    if (!did_git && !tools_aborted()) {
        grep_walk(path, &gc, include_ignored);
    }

    if (is_re) regfree(&re);

    if (tools_aborted()) {
        snprintf(out, cap, "[aborted]\n");
        return -1;
    }

    if (gc.count == 0) {
        snprintf(out, cap, "No matches found for '%s' in %s\n", pattern, path);
    } else if (gc.count >= limit) {
        snprintf(out + gc.pos, cap > gc.pos ? cap - gc.pos : 0,
                 "... [Limit of %d results reached. Use the 'limit' parameter to see more results if needed]\n", limit);
    }
    return 0;
}

int tools_execute(const tool_call *call, char *out, size_t cap) {
    if (tools_aborted()) {
        snprintf(out, cap, "[aborted]\n");
        return -1;
    }
    if (!strcmp(call->func_name, "read_file")) {
        return exec_read_file(call, out, cap);
    } else if (!strcmp(call->func_name, "glob_files")) {
        return exec_glob_files(call, out, cap);
    } else if (!strcmp(call->func_name, "grep_files")) {
        return exec_grep_files(call, out, cap);
    } else {
        snprintf(out, cap, "error: unknown function '%s'", call->func_name);
        return 1;
    }
}
