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

static const char *READ_TOOLS_SCHEMA =
"<tools>\n"
"{\"name\":\"read\",\"description\":\"Read file lines as N: text, where N is the 1-based line number. Continue with the next offset shown in the result.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Path relative to the current working directory\"},\"offset\":{\"type\":\"integer\",\"description\":\"First line to read, 1-based (default 1)\"},\"limit\":{\"type\":\"integer\",\"description\":\"Maximum lines to return (default and maximum 2000, subject to a 50 KiB page limit)\"}},\"required\":[\"path\"]}}\n"
"{\"name\": \"glob_files\", \"description\": \"Find files matching a glob pattern (e.g. \\\"*.c\\\", \\\"src/**/*.h\\\"). Respects VCS ignored files by default.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\", \"description\": \"Glob pattern to match file paths\"}, \"path\": {\"type\": \"string\", \"description\": \"Relative base directory (default: .)\"}, \"limit\": {\"type\": \"integer\", \"description\": \"Maximum number of files to return (default 15)\"}, \"include_ignored\": {\"type\": \"boolean\", \"description\": \"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\"}}, \"required\": [\"pattern\"]}}\n"
"{\"name\": \"grep_files\", \"description\": \"Search for text or line regex pattern across files in a directory or file. Supports line regular expressions (e.g. pattern '^#+' to quickly get a fast grasp of markdown files by matching headers). Respects VCS ignored files by default.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\", \"description\": \"Search pattern or regular expression (e.g. '^#+' for markdown headers)\"}, \"path\": {\"type\": \"string\", \"description\": \"Relative directory or file path (default: .)\"}, \"limit\": {\"type\": \"integer\", \"description\": \"Maximum matches to return (default 15)\"}, \"include_ignored\": {\"type\": \"boolean\", \"description\": \"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\"}}, \"required\": [\"pattern\"]}}\n"
"</tools>";

static const char *READ_TOOLS_SCHEMA_GEMMA4 =
"<|tool>declaration:read{description:<|\"|>Read file lines as N: text, where N is the 1-based line number. Continue with the next offset shown in the result.<|\"|>,parameters:{properties:{path:{description:<|\"|>Path relative to the current working directory<|\"|>,type:<|\"|>STRING<|\"|>},offset:{description:<|\"|>First line to read, 1-based (default 1)<|\"|>,type:<|\"|>INTEGER<|\"|>},limit:{description:<|\"|>Maximum lines to return (default and maximum 2000, subject to a 50 KiB page limit)<|\"|>,type:<|\"|>INTEGER<|\"|>}},required:[<|\"|>path<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:glob_files{description:<|\"|>Find files matching a glob pattern (e.g. \"*.c\", \"src/**/*.h\"). Respects VCS ignored files by default.<|\"|>,parameters:{properties:{include_ignored:{description:<|\"|>If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.<|\"|>,type:<|\"|>BOOLEAN<|\"|>},limit:{description:<|\"|>Maximum number of files to return (default 15)<|\"|>,type:<|\"|>INTEGER<|\"|>},path:{description:<|\"|>Relative base directory (default: .)<|\"|>,type:<|\"|>STRING<|\"|>},pattern:{description:<|\"|>Glob pattern to match file paths<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>pattern<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:grep_files{description:<|\"|>Search for text or line regex pattern across files in a directory or file. Supports line regular expressions (e.g. pattern '^#+' to quickly get a fast grasp of markdown files by matching headers). Respects VCS ignored files by default.<|\"|>,parameters:{properties:{include_ignored:{description:<|\"|>If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.<|\"|>,type:<|\"|>BOOLEAN<|\"|>},limit:{description:<|\"|>Maximum matches to return (default 15)<|\"|>,type:<|\"|>INTEGER<|\"|>},path:{description:<|\"|>Relative directory or file path (default: .)<|\"|>,type:<|\"|>STRING<|\"|>},pattern:{description:<|\"|>Search pattern or regular expression (e.g. '^#+' for markdown headers)<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>pattern<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>";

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

static const char *READ_TOOLS_SCHEMA_INKLING2 =
"["
"{\"name\":\"read\",\"description\":\"Read file lines as N: text, where N is the 1-based line number. Continue with the next offset shown in the result.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Path relative to the current working directory\"},\"offset\":{\"type\":\"integer\",\"description\":\"First line to read, 1-based (default 1)\"},\"limit\":{\"type\":\"integer\",\"description\":\"Maximum lines to return (default and maximum 2000, subject to a 50 KiB page limit)\"}},\"required\":[\"path\"]},\"type\":\"function\"}, "
"{\"description\":\"Find files matching a glob pattern (e.g. \\\"*.c\\\", \\\"src/**/*.h\\\"). Respects VCS ignored files by default.\",\"name\":\"glob_files\",\"parameters\":{\"properties\":{\"include_ignored\":{\"description\":\"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\",\"type\":\"boolean\"},\"limit\":{\"description\":\"Maximum number of files to return (default 15)\",\"type\":\"integer\"},\"path\":{\"description\":\"Relative base directory (default: .)\",\"type\":\"string\"},\"pattern\":{\"description\":\"Glob pattern to match file paths\",\"type\":\"string\"}},\"required\":[\"pattern\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Search for text or line regex pattern across files in a directory or file. Supports line regular expressions (e.g. pattern '^#+' to quickly get a fast grasp of markdown files by matching headers). Respects VCS ignored files by default.\",\"name\":\"grep_files\",\"parameters\":{\"properties\":{\"include_ignored\":{\"description\":\"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\",\"type\":\"boolean\"},\"limit\":{\"description\":\"Maximum matches to return (default 15)\",\"type\":\"integer\"},\"path\":{\"description\":\"Relative directory or file path (default: .)\",\"type\":\"string\"},\"pattern\":{\"description\":\"Search pattern or regular expression (e.g. '^#+' for markdown headers)\",\"type\":\"string\"}},\"required\":[\"pattern\"],\"type\":\"object\"},\"type\":\"function\"}"
"]";

static const char *WRITE_TOOL_CHATML_WRITE_FILE =
"{\"name\": \"write_file\", \"description\": \"Create a file or replace its entire contents. Missing parent directories are created automatically.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\", \"description\": \"Path relative to the current working directory\"}, \"content\": {\"type\": \"string\", \"description\": \"Full file content to write\"}}, \"required\": [\"path\", \"content\"]}}";

static const char *WRITE_TOOL_CHATML_EDIT_FILE =
"{\"name\":\"edit\",\"description\":\"Replace exact text or create a missing file with an empty oldString. Missing parent directories are created automatically. Omit line-number prefixes when copying text.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Path relative to the current working directory\"},\"oldString\":{\"type\":\"string\",\"description\":\"Exact text to replace, including indentation. Use an empty string only to create a missing file.\"},\"newString\":{\"type\":\"string\",\"description\":\"Replacement text or complete contents for a new file. Empty text deletes a match.\"},\"replaceAll\":{\"type\":\"boolean\",\"description\":\"Replace every match (default false; otherwise the match must be unique)\"}},\"required\":[\"path\",\"oldString\",\"newString\"]}}\n";

static const char *WRITE_TOOL_GEMMA4 =
"<|tool>declaration:write_file{description:<|\"|>Create a file or replace its entire contents. Missing parent directories are created automatically.<|\"|>,parameters:{properties:{content:{description:<|\"|>Full file content to write<|\"|>,type:<|\"|>STRING<|\"|>},path:{description:<|\"|>Path relative to the current working directory<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>path<|\"|>,<|\"|>content<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:edit{description:<|\"|>Replace exact text or create a missing file with an empty oldString. Missing parent directories are created automatically. Omit line-number prefixes when copying text.<|\"|>,parameters:{properties:{path:{description:<|\"|>Path relative to the current working directory<|\"|>,type:<|\"|>STRING<|\"|>},oldString:{description:<|\"|>Exact text to replace, including indentation. Use an empty string only to create a missing file.<|\"|>,type:<|\"|>STRING<|\"|>},newString:{description:<|\"|>Replacement text or complete contents for a new file. Empty text deletes a match.<|\"|>,type:<|\"|>STRING<|\"|>},replaceAll:{description:<|\"|>Replace every match (default false; otherwise the match must be unique)<|\"|>,type:<|\"|>BOOLEAN<|\"|>}},required:[<|\"|>path<|\"|>,<|\"|>oldString<|\"|>,<|\"|>newString<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>";

static const char *WRITE_TOOL_INKLING2 =
"{\"description\":\"Create a file or replace its entire contents. Missing parent directories are created automatically.\",\"name\":\"write_file\",\"parameters\":{\"properties\":{\"content\":{\"description\":\"Full file content to write\",\"type\":\"string\"},\"path\":{\"description\":\"Path relative to the current working directory\",\"type\":\"string\"}},\"required\":[\"path\",\"content\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"name\":\"edit\",\"description\":\"Replace exact text or create a missing file with an empty oldString. Missing parent directories are created automatically. Omit line-number prefixes when copying text.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Path relative to the current working directory\"},\"oldString\":{\"type\":\"string\",\"description\":\"Exact text to replace, including indentation. Use an empty string only to create a missing file.\"},\"newString\":{\"type\":\"string\",\"description\":\"Replacement text or complete contents for a new file. Empty text deletes a match.\"},\"replaceAll\":{\"type\":\"boolean\",\"description\":\"Replace every match (default false; otherwise the match must be unique)\"}},\"required\":[\"path\",\"oldString\",\"newString\"]},\"type\":\"function\"}";

static const char *MEMTREE_TOOLS_CHATML =
"{\"name\": \"mem_checkpoint\", \"description\": \"Save a named checkpoint at the current node (e.g. 'solve/tries').\", \"parameters\": {\"type\": \"object\", \"properties\": {\"name\": {\"type\": \"string\", \"description\": \"Checkpoint name (no spaces, e.g. 'plan/v1')\"}, \"note\": {\"type\": \"string\", \"description\": \"Optional short label\"}}, \"required\": [\"name\"]}}\n"
"{\"name\": \"rewind\", \"description\": \"Jump back to an earlier node, checkpoint, or '0' for full conversation compaction. Prior turns stay searchable via mem_read/mem_grep.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"target\": {\"type\": \"string\", \"description\": \"Ancestor node ID (e.g. '0' for full compaction, '1', '10-2.1') or checkpoint name\"}, \"note\": {\"type\": \"string\", \"description\": \"Concise note passed to the new branch (facts, results, or reason)\"}}, \"required\": [\"target\"]}}\n"
"{\"name\": \"mem_read\", \"description\": \"Show the tree outline or read turns from any branch in small chunks.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\", \"description\": \"'tree' for outline, or node/branch/checkpoint (e.g. '10-2', 'solve/tries')\"}, \"start\": {\"type\": \"integer\", \"description\": \"1-based turn index (default 1; negative counts from end)\"}, \"count\": {\"type\": \"integer\", \"description\": \"Turns to return (default 2, max 10)\"}, \"parts\": {\"type\": \"string\", \"description\": \"Comma list: user,think,answer,tools,tool_results,all (default 'user,answer')\"}, \"max_chars\": {\"type\": \"integer\", \"description\": \"Max chars (default 1200, range 100..4000)\"}, \"char_offset\": {\"type\": \"integer\", \"description\": \"Char offset for pagination (default 0)\"}}, \"required\": [\"path\"]}}\n"
"{\"name\": \"mem_grep\", \"description\": \"Regex search across active and abandoned branches.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\", \"description\": \"POSIX extended regex\"}, \"scope\": {\"type\": \"string\", \"description\": \"'all' (default), 'active', 'abandoned', or node/checkpoint subtree\"}, \"parts\": {\"type\": \"string\", \"description\": \"Parts to search (default 'user,answer,think')\"}, \"limit\": {\"type\": \"integer\", \"description\": \"Max matches (default 10, max 25)\"}, \"context_chars\": {\"type\": \"integer\", \"description\": \"Snippet length (default 120, range 40..400)\"}, \"ignore_case\": {\"type\": \"boolean\", \"description\": \"Case-insensitive (default false)\"}}, \"required\": [\"pattern\"]}}";

static const char *MEMTREE_TOOLS_GEMMA4 =
"<|tool>declaration:mem_checkpoint{description:<|\"|>Save a named checkpoint at the current node (e.g. 'solve/tries').<|\"|>,parameters:{properties:{name:{description:<|\"|>Checkpoint name (no spaces, e.g. 'plan/v1')<|\"|>,type:<|\"|>STRING<|\"|>},note:{description:<|\"|>Optional short label<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>name<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:rewind{description:<|\"|>Jump back to an earlier node, checkpoint, or '0' for full conversation compaction. Prior turns stay searchable via mem_read/mem_grep.<|\"|>,parameters:{properties:{note:{description:<|\"|>Concise note passed to the new branch (facts, results, or reason)<|\"|>,type:<|\"|>STRING<|\"|>},target:{description:<|\"|>Ancestor node ID (e.g. '0' for full compaction, '1', '10-2.1') or checkpoint name<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>target<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:mem_read{description:<|\"|>Show the tree outline or read turns from any branch in small chunks.<|\"|>,parameters:{properties:{char_offset:{description:<|\"|>Char offset for pagination (default 0)<|\"|>,type:<|\"|>INTEGER<|\"|>},count:{description:<|\"|>Turns to return (default 2, max 10)<|\"|>,type:<|\"|>INTEGER<|\"|>},max_chars:{description:<|\"|>Max chars (default 1200, range 100..4000)<|\"|>,type:<|\"|>INTEGER<|\"|>},parts:{description:<|\"|>Comma list: user,think,answer,tools,tool_results,all (default 'user,answer')<|\"|>,type:<|\"|>STRING<|\"|>},path:{description:<|\"|>'tree' for outline, or node/branch/checkpoint (e.g. '10-2', 'solve/tries')<|\"|>,type:<|\"|>STRING<|\"|>},start:{description:<|\"|>1-based turn index (default 1; negative counts from end)<|\"|>,type:<|\"|>INTEGER<|\"|>}},required:[<|\"|>path<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:mem_grep{description:<|\"|>Regex search across active and abandoned branches.<|\"|>,parameters:{properties:{context_chars:{description:<|\"|>Snippet length (default 120, range 40..400)<|\"|>,type:<|\"|>INTEGER<|\"|>},ignore_case:{description:<|\"|>Case-insensitive (default false)<|\"|>,type:<|\"|>BOOLEAN<|\"|>},limit:{description:<|\"|>Max matches (default 10, max 25)<|\"|>,type:<|\"|>INTEGER<|\"|>},parts:{description:<|\"|>Parts to search (default 'user,answer,think')<|\"|>,type:<|\"|>STRING<|\"|>},pattern:{description:<|\"|>POSIX extended regex<|\"|>,type:<|\"|>STRING<|\"|>},scope:{description:<|\"|>'all' (default), 'active', 'abandoned', or node/checkpoint subtree<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>pattern<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>";

static const char *MEMTREE_TOOLS_INKLING2 =
"{\"description\":\"Save a named checkpoint at the current node (e.g. 'solve/tries').\",\"name\":\"mem_checkpoint\",\"parameters\":{\"properties\":{\"name\":{\"description\":\"Checkpoint name (no spaces, e.g. 'plan/v1')\",\"type\":\"string\"},\"note\":{\"description\":\"Optional short label\",\"type\":\"string\"}},\"required\":[\"name\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Jump back to an earlier node, checkpoint, or '0' for full conversation compaction. Prior turns stay searchable via mem_read/mem_grep.\",\"name\":\"rewind\",\"parameters\":{\"properties\":{\"note\":{\"description\":\"Concise note passed to the new branch (facts, results, or reason)\",\"type\":\"string\"},\"target\":{\"description\":\"Ancestor node ID (e.g. '0' for full compaction, '1', '10-2.1') or checkpoint name\",\"type\":\"string\"}},\"required\":[\"target\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Show the tree outline or read turns from any branch in small chunks.\",\"name\":\"mem_read\",\"parameters\":{\"properties\":{\"char_offset\":{\"description\":\"Char offset for pagination (default 0)\",\"type\":\"integer\"},\"count\":{\"description\":\"Turns to return (default 2, max 10)\",\"type\":\"integer\"},\"max_chars\":{\"description\":\"Max chars (default 1200, range 100..4000)\",\"type\":\"integer\"},\"parts\":{\"description\":\"Comma list: user,think,answer,tools,tool_results,all (default 'user,answer')\",\"type\":\"string\"},\"path\":{\"description\":\"'tree' for outline, or node/branch/checkpoint (e.g. '10-2', 'solve/tries')\",\"type\":\"string\"},\"start\":{\"description\":\"1-based turn index (default 1; negative counts from end)\",\"type\":\"integer\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Regex search across active and abandoned branches.\",\"name\":\"mem_grep\",\"parameters\":{\"properties\":{\"context_chars\":{\"description\":\"Snippet length (default 120, range 40..400)\",\"type\":\"integer\"},\"ignore_case\":{\"description\":\"Case-insensitive (default false)\",\"type\":\"boolean\"},\"limit\":{\"description\":\"Max matches (default 10, max 25)\",\"type\":\"integer\"},\"parts\":{\"description\":\"Parts to search (default 'user,answer,think')\",\"type\":\"string\"},\"pattern\":{\"description\":\"POSIX extended regex\",\"type\":\"string\"},\"scope\":{\"description\":\"'all' (default), 'active', 'abandoned', or node/checkpoint subtree\",\"type\":\"string\"}},\"required\":[\"pattern\"],\"type\":\"object\"},\"type\":\"function\"}";

static lfm_tools_ctx g_default_ctx = { LFM_TOOLS_READ, NULL };
static char g_schema_buf[32768];

void tools_set_flags(int flags) {
    g_default_ctx.flags = flags;
}

int tools_get_flags(void) {
    return g_default_ctx.flags;
}

void tools_set_memtree(lfm_memtree *mt) {
    g_default_ctx.memtree = mt;
}

lfm_memtree *tools_get_memtree(void) {
    return g_default_ctx.memtree;
}

const char *tools_memtree_sys_guide_for(int mode) {
    switch (mode) {
    case 1: /* LFM_MEMTREE_MODE_TASK */
        return
            "Memory Tree Guide (Mode: task):\n"
            "- Markers: [memtree] node=<id> (user_node=<u_id>).\n"
            "- TASK AUTO-COMPACTION: Before multi-step or tool work, call mem_checkpoint('task/<slug>') or note <u_id>.\n"
            "- Do all reads/greps/attempts on branch #1. Once done, call rewind back to that checkpoint/<u_id> with a dense note (exact paths, lines, values), then give only the clean answer on branch #2.\n"
            "- For full conversation compaction across turns, call rewind(target='0', note=...). Old steps stay searchable via mem_read/mem_grep.";
    case 2: /* LFM_MEMTREE_MODE_COMPACT */
        return
            "Memory Tree Protocol (Mode: compact, MANDATORY):\n"
            "- Markers: [memtree] node=<id> (user_node=<u_id>).\n"
            "- STRICT PER-TURN COMPACTION: If a turn uses ANY tool call or long reasoning, NEVER skip rewinding. If none, answer directly.\n"
            "- On branch #1: finish ALL tool calls first, then call rewind(target=<u_id>, note=<...>) ONCE (or target='0' for full conversation compaction). Pack every exact value needed (paths, lines, names, counts) in terse no-prose style (e.g. \"tools.h:7 READ=1,WRITE=2,MEMTREE=4\").\n"
            "- On branch #2 (after 'REWOUND ... Note: ...'): answer IMMEDIATELY from the note alone—NO extra tool calls, NO second rewind.";
    case 3: /* LFM_MEMTREE_MODE_EXPLORE */
        return
            "Memory Tree Guide (Mode: explore):\n"
            "- Markers: [memtree] node=<id> ('10-3.1' = branch 3 step 1 under 10).\n"
            "- MULTI-ATTEMPT EXPLORATION: Call mem_checkpoint (e.g. 'solve/tries') and state your plan.\n"
            "- Try 2-3 approaches on ...-1, ...-2, ...-3, rewinding after each with a short note.\n"
            "- On ...-4, stop trying new ideas; inspect branches 1-3 with mem_read/mem_grep and give the best answer.";
    case 0: /* LFM_MEMTREE_MODE_NORMAL */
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
    return READ_TOOLS_SCHEMA;
}

const char *tools_file_path_guide(int flags) {
    if (!(flags & (LFM_TOOLS_READ | LFM_TOOLS_WRITE))) return NULL;
    return "Use paths relative to the current working directory, such as foo/bar.txt. "
           "Reuse the same relative path when reading or editing a file.";
}

const char *tools_schema_for_style(lfm_chat_style style, int flags) {
    if (flags == 0) return "";
    if (flags == LFM_TOOLS_READ) {
        if (style == LFM_CHAT_GEMMA4) return READ_TOOLS_SCHEMA_GEMMA4;
        if (style == LFM_CHAT_INKLING2) return READ_TOOLS_SCHEMA_INKLING2;
        if (style == LFM_CHAT_CHATML) return READ_TOOLS_SCHEMA;
    }

    int has_r = (flags & LFM_TOOLS_READ) != 0;
    int has_w = (flags & LFM_TOOLS_WRITE) != 0;
    int has_m = (flags & LFM_TOOLS_MEMTREE) != 0;
    size_t pos = 0, cap = sizeof(g_schema_buf);
    g_schema_buf[0] = '\0';

    if (style == LFM_CHAT_GEMMA4) {
        if (has_r) pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "%s", READ_TOOLS_SCHEMA_GEMMA4);
        if (has_w) pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "%s", WRITE_TOOL_GEMMA4);
        if (has_m) pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "%s", MEMTREE_TOOLS_GEMMA4);
        return g_schema_buf;
    }

    if (style == LFM_CHAT_INKLING2) {
        int need_comma = 0;
        pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "[");
        if (has_r) {
            size_t rlen = strlen(READ_TOOLS_SCHEMA_INKLING2);
            if (rlen >= 2) {
                pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0,
                                         "%.*s", (int)(rlen - 2), READ_TOOLS_SCHEMA_INKLING2 + 1);
                need_comma = 1;
            }
        }
        if (has_w) {
            pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "%s%s",
                                    need_comma ? "," : "", WRITE_TOOL_INKLING2);
            need_comma = 1;
        }
        if (has_m) {
            pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "%s%s",
                                    need_comma ? "," : "", MEMTREE_TOOLS_INKLING2);
        }
        snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "]");
        return g_schema_buf;
    }

    const char *hdr = (style == LFM_CHAT_QWEN4) ? QWEN4_TOOLS_HDR
                    : (style == LFM_CHAT_QWEN35) ? QWEN35_TOOLS_HDR : "<tools>\n";
    const char *tail = (style == LFM_CHAT_QWEN4) ? QWEN4_TOOLS_TAIL
                     : (style == LFM_CHAT_QWEN35) ? QWEN35_TOOLS_TAIL : "</tools>";
    pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "%s", hdr);
    if (has_r) {
        const char *inner = READ_TOOLS_SCHEMA + 8;
        const char *end = strstr(inner, "</tools>");
        if (end) {
            pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0,
                                    "%.*s", (int)(end - inner), inner);
        }
    }
    if (has_w) {
        pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0,
                                "%s\n%s\n", WRITE_TOOL_CHATML_WRITE_FILE, WRITE_TOOL_CHATML_EDIT_FILE);
    }
    if (has_m) {
        pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0,
                                "%s\n", MEMTREE_TOOLS_CHATML);
    }
    snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "%s", tail);
    return g_schema_buf;
}

const char *tools_schema_for(int flags) {
    return tools_schema_for_style(LFM_CHAT_CHATML, flags);
}

const char *tools_read_schema_for_style(lfm_chat_style style) {
    return tools_schema_for_style(style, LFM_TOOLS_READ);
}

const char *memtree_forced_rewind_call_prefix(lfm_chat_style style) {
    if (style == LFM_CHAT_GEMMA4) {
        return "<|tool_call>call:rewind{";
    }
    if (style == LFM_CHAT_INKLING2) {
        return "<|content_invoke_tool_json|>{\"name\":\"rewind\",\"args\":{";
    }
    return "<tool_call>\n<function=rewind>\n";
}

typedef int (*tool_handler_fn)(const lfm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);

typedef struct {
    const char     *name;
    int             req_flag;
    int             needs_memtree;
    tool_handler_fn handler;
    const char     *flag_hint;
} tool_entry_t;

static const tool_entry_t g_tool_table[] = {
    { "read",           LFM_TOOLS_READ,    0, exec_read_file,      "--tools read" },
    { "glob_files",     LFM_TOOLS_READ,    0, exec_glob_files,     "--tools read" },
    { "grep_files",     LFM_TOOLS_READ,    0, exec_grep_files,     "--tools read" },
    { "write_file",     LFM_TOOLS_WRITE,   0, exec_write_file,     "--tools write or --tools read,write" },
    { "edit",           LFM_TOOLS_WRITE,   0, exec_edit_file,      "--tools write or --tools read,write" },
    { "mem_checkpoint", LFM_TOOLS_MEMTREE, 1, exec_mem_checkpoint, "--tools memtree" },
    { "mem_read",       LFM_TOOLS_MEMTREE, 1, exec_mem_read,       "--tools memtree" },
    { "mem_grep",       LFM_TOOLS_MEMTREE, 1, exec_mem_grep,       "--tools memtree" },
    { "rewind",         LFM_TOOLS_MEMTREE, 0, exec_rewind,         "--tools memtree" },
};

int tools_execute_ctx(const lfm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap) {
    if (tools_aborted()) {
        snprintf(out, cap, "[aborted]\n");
        return -1;
    }
    const lfm_tools_ctx *c = ctx ? ctx : &g_default_ctx;
    for (size_t i = 0; i < sizeof(g_tool_table) / sizeof(g_tool_table[0]); i++) {
        const tool_entry_t *e = &g_tool_table[i];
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
