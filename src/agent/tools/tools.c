#define _GNU_SOURCE
#include "tools_int.h"
#include "chat_fmt.h"
#include "memtree.h"
#include <stdio.h>
#include <string.h>

static const volatile sig_atomic_t *g_tools_abort = NULL;

void tools_set_abort(const volatile sig_atomic_t *flag) {
    g_tools_abort = flag;
}

int tools_aborted(void) {
    return g_tools_abort && *g_tools_abort;
}

int tools_parse_bool_param(const char *val) {
    if (!val || !*val) return 0;
    return (!strcmp(val, "true") || !strcmp(val, "1") || !strcmp(val, "yes") || !strcmp(val, "on"));
}

int tools_is_binary_buffer(const unsigned char *buf, size_t len) {
    static const struct { const char *sig; size_t len; } hdrs[] = {
        { "\x7f\x45\x4c\x46", 4 }, /* ELF */
        { "GGUF",             4 }, /* GGUF */
        { "\x89PNG",          4 }, /* PNG */
        { "\xff\xd8\xff",     3 }, /* JPEG */
        { "GIF8",             4 }, /* GIF */
        { "PK\x03\x04",       4 }, /* ZIP */
        { "\x00asm",          4 }, /* WASM */
    };
    for (size_t i = 0; i < sizeof(hdrs) / sizeof(hdrs[0]); i++) {
        if (len >= hdrs[i].len && memcmp(buf, hdrs[i].sig, hdrs[i].len) == 0) return 1;
    }
    for (size_t i = 0; i < len; i++) {
        if (buf[i] == 0) return 1;
    }
    return 0;
}

/* Tool schemas are generated from g_tool_schemas[] below. */

static const char *QWEN35_TOOLS_HDR =
"# Tools\n\nYou have access to the following functions:\n\n<tools>\n";
static const char *QWEN35_TOOLS_TAIL =
"</tools>\n\nIf you choose to call a function only reply in the following format with NO suffix:\n\n"
"<tool_call>\n<function=example_function>\n<parameter=example_parameter>\nvalue\n</parameter>\n</function>\n</tool_call>\n\n"
"<IMPORTANT>\nReminder:\n"
"- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
"- Required parameters MUST be specified\n- You may provide optional extra parameters\n"
"- You MUST NOT include any other text in the response if you call a function\n</IMPORTANT>";

static const char *QWEN4_TOOLS_HDR =
"# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
static const char *QWEN4_TOOLS_TAIL =
"</tools>\n\nIf you choose to call a function, use exactly this format:\n"
"<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

typedef enum { TPT_STRING = 0, TPT_INTEGER = 1, TPT_BOOLEAN = 2 } tool_param_type;

typedef struct {
    const char       *name;
    tool_param_type type;
    const char       *description;
    int               required;
} tool_param_def;

typedef struct {
    const char             *name;
    int                     group_flag;
    const char             *description;
    const tool_param_def *params;
    int                     n_params;
} tool_schema_def;

static const tool_param_def PARAMS_READ[] = {
    { "path",   TPT_STRING,  "Path relative to the current working directory", 1 },
    { "offset", TPT_INTEGER, "First line to read, 1-based (default 1)", 0 },
    { "limit",  TPT_INTEGER, "Maximum lines to return; prefer a small limit (5-10 lines, default 15, max 2000)", 0 },
};
static const tool_param_def PARAMS_GLOB[] = {
    { "pattern",         TPT_STRING,  "Glob pattern to match file paths", 1 },
    { "path",            TPT_STRING,  "Relative base directory (default: .)", 0 },
    { "limit",           TPT_INTEGER, "Maximum files to return; prefer a small limit (5-10, default 15)", 0 },
    { "include_ignored", TPT_BOOLEAN, "If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.", 0 },
};
static const tool_param_def PARAMS_GREP[] = {
    { "pattern",         TPT_STRING,  "Search pattern or regular expression (e.g. '^#+' for markdown headers)", 1 },
    { "path",            TPT_STRING,  "Relative directory or file path (default: .)", 0 },
    { "limit",           TPT_INTEGER, "Maximum matches to return; prefer a small limit (5-10, default 15)", 0 },
    { "include_ignored", TPT_BOOLEAN, "If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.", 0 },
};
static const tool_param_def PARAMS_WRITE[] = {
    { "path",    TPT_STRING, "Path relative to the current working directory", 1 },
    { "content", TPT_STRING, "Full file content to write", 1 },
};
static const tool_param_def PARAMS_EDIT[] = {
    { "path",       TPT_STRING,  "Path relative to the current working directory", 1 },
    { "oldString",  TPT_STRING,  "Exact text to replace, including indentation. Use an empty string only to create a missing file.", 1 },
    { "newString",  TPT_STRING,  "Replacement text or complete contents for a new file. Empty text deletes a match.", 1 },
    { "replaceAll", TPT_BOOLEAN, "Replace every match (default false; otherwise the match must be unique)", 0 },
};
static const tool_param_def PARAMS_MEM_CKPT[] = {
    { "name", TPT_STRING, "Checkpoint name (no spaces, e.g. 'plan/v1')", 1 },
    { "note", TPT_STRING, "Optional short label", 0 },
};
static const tool_param_def PARAMS_REWIND[] = {
    { "target", TPT_STRING, "Ancestor node ID (e.g. '0' for full compaction, '1', '10-2.1') or checkpoint name", 1 },
    { "note",   TPT_STRING, "Concise note passed to the new branch (facts, results, or reason)", 0 },
};
static const tool_param_def PARAMS_MEM_READ[] = {
    { "path",        TPT_STRING,  "'tree' for outline, or node/branch/checkpoint (e.g. '10-2', 'solve/tries')", 1 },
    { "start",       TPT_INTEGER, "1-based turn index (default 1; negative counts from end)", 0 },
    { "count",       TPT_INTEGER, "Turns to return (default 2, max 10)", 0 },
    { "parts",       TPT_STRING,  "Comma list: user,think,answer,tools,tool_results,all (default 'user,answer')", 0 },
    { "max_chars",   TPT_INTEGER, "Max chars (default 1200, range 100..4000)", 0 },
    { "char_offset", TPT_INTEGER, "Char offset for pagination (default 0)", 0 },
};
static const tool_param_def PARAMS_MEM_GREP[] = {
    { "pattern",       TPT_STRING,  "POSIX extended regex", 1 },
    { "scope",         TPT_STRING,  "'all' (default), 'active', 'abandoned', or node/checkpoint subtree", 0 },
    { "parts",         TPT_STRING,  "Parts to search (default 'user,answer,think')", 0 },
    { "limit",         TPT_INTEGER, "Max matches (default 10, max 25)", 0 },
    { "context_chars", TPT_INTEGER, "Snippet length (default 120, range 40..400)", 0 },
    { "ignore_case",   TPT_BOOLEAN, "Case-insensitive (default false)", 0 },
};

static const tool_schema_def g_tool_schemas[] = {
    { "read",           XELLM_TOOLS_READ,    "Read file lines as N: text (1-based). Be token-efficient: avoid reading large chunks—prefer 5-10 lines at a time with offset and limit.", PARAMS_READ, sizeof(PARAMS_READ)/sizeof(PARAMS_READ[0]) },
    { "glob_files",     XELLM_TOOLS_READ,    "Find files matching a glob pattern (e.g. \"*.c\", \"src/**/*.h\"). Keep patterns narrow and use a small limit (5-10). Respects .gitignore.", PARAMS_GLOB, sizeof(PARAMS_GLOB)/sizeof(PARAMS_GLOB[0]) },
    { "grep_files",     XELLM_TOOLS_READ,    "Search text or line regex across files (e.g. '^#+' for markdown headers). Keep queries narrow and use a small limit (5-10) before reading 5-10 lines around hits. Respects .gitignore.", PARAMS_GREP, sizeof(PARAMS_GREP)/sizeof(PARAMS_GREP[0]) },
    { "write_file",     XELLM_TOOLS_WRITE,   "Create a file or replace its entire contents. Missing parent directories are created automatically.", PARAMS_WRITE, sizeof(PARAMS_WRITE)/sizeof(PARAMS_WRITE[0]) },
    { "edit",           XELLM_TOOLS_WRITE,   "Replace exact text or create a missing file with an empty oldString. Missing parent directories are created automatically. Omit line-number prefixes when copying text.", PARAMS_EDIT, sizeof(PARAMS_EDIT)/sizeof(PARAMS_EDIT[0]) },
    { "mem_checkpoint", XELLM_TOOLS_MEMTREE, "Save a named checkpoint at the current node (e.g. 'solve/tries').", PARAMS_MEM_CKPT, sizeof(PARAMS_MEM_CKPT)/sizeof(PARAMS_MEM_CKPT[0]) },
    { "rewind",         XELLM_TOOLS_MEMTREE, "Jump back to an earlier node, checkpoint, or '0' for full conversation compaction. Prior turns stay searchable via mem_read/mem_grep.", PARAMS_REWIND, sizeof(PARAMS_REWIND)/sizeof(PARAMS_REWIND[0]) },
    { "mem_read",       XELLM_TOOLS_MEMTREE, "Show the tree outline or read turns from any branch in small chunks.", PARAMS_MEM_READ, sizeof(PARAMS_MEM_READ)/sizeof(PARAMS_MEM_READ[0]) },
    { "mem_grep",       XELLM_TOOLS_MEMTREE, "Regex search across active and abandoned branches.", PARAMS_MEM_GREP, sizeof(PARAMS_MEM_GREP)/sizeof(PARAMS_MEM_GREP[0]) },
};

typedef struct { char *buf; size_t pos, cap; } schema_buf;

static void sb_puts(schema_buf *sb, const char *s) {
    size_t n = strlen(s);
    if (sb->pos + 1 < sb->cap) {
        size_t cp = n < (sb->cap - sb->pos - 1) ? n : (sb->cap - sb->pos - 1);
        memcpy(sb->buf + sb->pos, s, cp);
        sb->pos += cp;
        sb->buf[sb->pos] = '\0';
    }
}

static void sb_put_json_str(schema_buf *sb, const char *s) {
    sb_puts(sb, "\"");
    for (const char *p = s; *p; p++) {
        char tmp[3] = { '\\', *p, 0 };
        if (*p == '"' || *p == '\\') sb_puts(sb, tmp);
        else { char c[2] = { *p, 0 }; sb_puts(sb, c); }
    }
    sb_puts(sb, "\"");
}

static const char *param_type_str(tool_param_type t, int upper) {
    if (t == TPT_INTEGER) return upper ? "INTEGER" : "integer";
    if (t == TPT_BOOLEAN) return upper ? "BOOLEAN" : "boolean";
    return upper ? "STRING" : "string";
}

static void emit_tool_json(schema_buf *sb, const tool_schema_def *t, int inkling2) {
    sb_puts(sb, "{\"name\":");
    sb_put_json_str(sb, t->name);
    sb_puts(sb, ",\"description\":");
    sb_put_json_str(sb, t->description);
    sb_puts(sb, ",\"parameters\":{\"type\":\"object\",\"properties\":{");
    for (int i = 0; i < t->n_params; i++) {
        if (i > 0) sb_puts(sb, ",");
        sb_put_json_str(sb, t->params[i].name);
        sb_puts(sb, ":{\"type\":\"");
        sb_puts(sb, param_type_str(t->params[i].type, 0));
        sb_puts(sb, "\",\"description\":");
        sb_put_json_str(sb, t->params[i].description);
        sb_puts(sb, "}");
    }
    sb_puts(sb, "},\"required\":[");
    int req_n = 0;
    for (int i = 0; i < t->n_params; i++) {
        if (!t->params[i].required) continue;
        if (req_n++ > 0) sb_puts(sb, ",");
        sb_put_json_str(sb, t->params[i].name);
    }
    sb_puts(sb, inkling2 ? "]},\"type\":\"function\"}" : "]}}");
}

static void emit_tool_gemma4(schema_buf *sb, const tool_schema_def *t) {
    sb_puts(sb, "<|tool>declaration:");
    sb_puts(sb, t->name);
    sb_puts(sb, "{description:<|\"|>");
    sb_puts(sb, t->description);
    sb_puts(sb, "<|\"|>,parameters:{properties:{");
    for (int i = 0; i < t->n_params; i++) {
        if (i > 0) sb_puts(sb, ",");
        sb_puts(sb, t->params[i].name);
        sb_puts(sb, ":{description:<|\"|>");
        sb_puts(sb, t->params[i].description);
        sb_puts(sb, "<|\"|>,type:<|\"|>");
        sb_puts(sb, param_type_str(t->params[i].type, 1));
        sb_puts(sb, "<|\"|>");
        sb_puts(sb, "}");
    }
    sb_puts(sb, "},required:[");
    int req_n = 0;
    for (int i = 0; i < t->n_params; i++) {
        if (!t->params[i].required) continue;
        if (req_n++ > 0) sb_puts(sb, ",");
        sb_puts(sb, "<|\"|>");
        sb_puts(sb, t->params[i].name);
        sb_puts(sb, "<|\"|>");
    }
    sb_puts(sb, "],type:<|\"|>");
    sb_puts(sb, "OBJECT<|\"|>");
    sb_puts(sb, "}}<tool|>");
}

static xellm_tools_ctx g_default_ctx = { XELLM_TOOLS_READ, NULL, NULL };
static char g_schema_buf[32768];

void tools_set_flags(int flags) {
    g_default_ctx.flags = flags;
}

int tools_get_flags(void) {
    return g_default_ctx.flags;
}

void tools_set_memtree(xellm_memtree *mt) {
    g_default_ctx.memtree = mt;
}

xellm_memtree *tools_get_memtree(void) {
    return g_default_ctx.memtree;
}

const char *tools_memtree_sys_guide_for(int mode) {
    switch (mode) {
    case 1: /* XELLM_MEMTREE_MODE_TASK */
        return
            "Memory Tree Guide (Mode: task):\n"
            "- Markers: [memtree] node=<id> (user_node=<u_id>).\n"
            "- TASK AUTO-COMPACTION: Before multi-step or tool work, call mem_checkpoint('task/<slug>') or note <u_id>.\n"
            "- Do all reads/greps/attempts on branch #1. Once done, call rewind back to that checkpoint/<u_id> with a dense note (exact paths, lines, values), then give only the clean answer on branch #2.\n"
            "- For full conversation compaction across turns, call rewind(target='0', note=...). Old steps stay searchable via mem_read/mem_grep.";
    case 2: /* XELLM_MEMTREE_MODE_COMPACT */
        return
            "Memory Tree Protocol (Mode: compact, MANDATORY):\n"
            "- Markers: [memtree] node=<id> (user_node=<u_id>).\n"
            "- STRICT PER-TURN COMPACTION: If a turn uses ANY tool call or long reasoning, NEVER skip rewinding. If none, answer directly.\n"
            "- On branch #1: finish ALL tool calls first, then call rewind(target=<u_id>, note=<...>) ONCE (or target='0' for full conversation compaction). Pack every exact value needed (paths, lines, names, counts) in terse no-prose style (e.g. \"tools.h:7 READ=1,WRITE=2,MEMTREE=4\").\n"
            "- On branch #2 (after 'REWOUND ... Note: ...'): answer IMMEDIATELY from the note alone—NO extra tool calls, NO second rewind.";
    case 3: /* XELLM_MEMTREE_MODE_EXPLORE */
        return
            "Memory Tree Guide (Mode: explore):\n"
            "- Markers: [memtree] node=<id> ('10-3.1' = branch 3 step 1 under 10).\n"
            "- MULTI-ATTEMPT EXPLORATION: Call mem_checkpoint (e.g. 'solve/tries') and state your plan.\n"
            "- Try 2-3 approaches on ...-1, ...-2, ...-3, rewinding after each with a short note.\n"
            "- On ...-4, stop trying new ideas; inspect branches 1-3 with mem_read/mem_grep and give the best answer.";
    case 0: /* XELLM_MEMTREE_MODE_NORMAL */
    default:
        return
            "Memory Tree Guide:\n"
            "- Markers: [memtree] node=<id> ('10' = trunk, '10-3.1' = branch 3 step 1).\n"
            "- Use mem_checkpoint (e.g. 'plan/root', 'solve/tries') before multi-approach work.\n"
            "- Multi-attempt: state a plan before checkpointing (e.g. try 3 ideas on ...-1..3; on ...-4 compare them with mem_read/mem_grep and answer).\n"
            "- Self-compaction: after heavy tool work, rewind to an earlier node/checkpoint (or target='0' for full conversation compaction) with a short fact-dense note to keep the chat clean; old branches stay searchable via mem_read/mem_grep.";
    }
}

const char *tools_memtree_sys_guide(void) {
    return tools_memtree_sys_guide_for(0);
}

const char *tools_read_schema(void) {
    return tools_schema_for_style(XELLM_CHAT_CHATML, XELLM_TOOLS_READ);
}

const char *tools_file_path_guide(int flags) {
    if (!(flags & (XELLM_TOOLS_READ | XELLM_TOOLS_WRITE))) return NULL;
    if (flags & XELLM_TOOLS_READ) {
        return "Use paths relative to the current working directory, such as foo/bar.txt. "
               "Reuse the same relative path when reading or editing a file. "
               "Be token-efficient: avoid reading, grepping, or listing large outputs—use limit and prefer 5-10 lines at a time.";
    }
    return "Use paths relative to the current working directory, such as foo/bar.txt. "
           "Reuse the same relative path when reading or editing a file.";
}

const char *tools_schema_for_style(xellm_chat_style style, int flags) {
    if (flags == 0) return "";
    schema_buf sb = { g_schema_buf, 0, sizeof(g_schema_buf) };
    g_schema_buf[0] = '\0';
    const int n_tools = (int)(sizeof(g_tool_schemas) / sizeof(g_tool_schemas[0]));

    if (style == XELLM_CHAT_GEMMA4) {
        for (int i = 0; i < n_tools; i++)
            if (flags & g_tool_schemas[i].group_flag)
                emit_tool_gemma4(&sb, &g_tool_schemas[i]);
        return g_schema_buf;
    }

    if (style == XELLM_CHAT_INKLING2) {
        sb_puts(&sb, "[");
        int first = 1;
        for (int i = 0; i < n_tools; i++) {
            if (!(flags & g_tool_schemas[i].group_flag)) continue;
            if (!first) sb_puts(&sb, ",");
            emit_tool_json(&sb, &g_tool_schemas[i], 1);
            first = 0;
        }
        sb_puts(&sb, "]");
        return g_schema_buf;
    }

    const char *hdr = (style == XELLM_CHAT_QWEN4) ? QWEN4_TOOLS_HDR
                    : (style == XELLM_CHAT_QWEN35) ? QWEN35_TOOLS_HDR : "<tools>\n";
    const char *tail = (style == XELLM_CHAT_QWEN4) ? QWEN4_TOOLS_TAIL
                     : (style == XELLM_CHAT_QWEN35) ? QWEN35_TOOLS_TAIL : "</tools>";
    sb_puts(&sb, hdr);
    for (int i = 0; i < n_tools; i++) {
        if (!(flags & g_tool_schemas[i].group_flag)) continue;
        emit_tool_json(&sb, &g_tool_schemas[i], 0);
        sb_puts(&sb, "\n");
    }
    sb_puts(&sb, tail);
    return g_schema_buf;
}

const char *tools_schema_for(int flags) {
    return tools_schema_for_style(XELLM_CHAT_CHATML, flags);
}

const char *tools_read_schema_for_style(xellm_chat_style style) {
    return tools_schema_for_style(style, XELLM_TOOLS_READ);
}

const char *memtree_forced_rewind_call_prefix(xellm_chat_style style) {
    if (style == XELLM_CHAT_GEMMA4) {
        return "<|tool_call>call:rewind{";
    }
    if (style == XELLM_CHAT_INKLING2) {
        return "<|content_invoke_tool_json|>{\"name\":\"rewind\",\"args\":{";
    }
    return "<tool_call>\n<function=rewind>\n";
}

typedef int (*tool_handler_fn)(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);

typedef struct {
    const char     *name;
    int             req_flag;
    int             needs_memtree;
    tool_handler_fn handler;
    const char     *flag_hint;
} tool_entry;

static const tool_entry g_tool_table[] = {
    { "read",           XELLM_TOOLS_READ,    0, exec_read_file,      "--tools read" },
    { "glob_files",     XELLM_TOOLS_READ,    0, exec_glob_files,     "--tools read" },
    { "grep_files",     XELLM_TOOLS_READ,    0, exec_grep_files,     "--tools read" },
    { "write_file",     XELLM_TOOLS_WRITE,   0, exec_write_file,     "--tools write or --tools read,write" },
    { "edit",           XELLM_TOOLS_WRITE,   0, exec_edit_file,      "--tools write or --tools read,write" },
    { "mem_checkpoint", XELLM_TOOLS_MEMTREE, 1, exec_mem_checkpoint, "--tools memtree" },
    { "mem_read",       XELLM_TOOLS_MEMTREE, 1, exec_mem_read,       "--tools memtree" },
    { "mem_grep",       XELLM_TOOLS_MEMTREE, 1, exec_mem_grep,       "--tools memtree" },
    { "rewind",         XELLM_TOOLS_MEMTREE, 0, exec_rewind,         "--tools memtree" },
};

int tools_execute_ctx(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap) {
    if (tools_aborted()) {
        snprintf(out, cap, "[aborted]\n");
        return -1;
    }
    const xellm_tools_ctx *c = ctx ? ctx : &g_default_ctx;
    for (size_t i = 0; i < sizeof(g_tool_table) / sizeof(g_tool_table[0]); i++) {
        const tool_entry *e = &g_tool_table[i];
        if (strcmp(call->func_name, e->name) != 0) continue;
        if (!(c->flags & e->req_flag)) {
            snprintf(out, cap, "error: tool '%s' is disabled (enable with %s)", e->name, e->flag_hint);
            return 1;
        }
        if (e->needs_memtree && !c->memtree) {
            snprintf(out, cap, "error: memory tree is not initialized");
            return 1;
        }
        return e->handler(c, call, out, cap);
    }
    snprintf(out, cap, "error: unknown function '%s'", call->func_name);
    return 1;
}

int tools_execute(const tool_call *call, char *out, size_t cap) {
    return tools_execute_ctx(&g_default_ctx, call, out, cap);
}
