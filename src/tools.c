#define _GNU_SOURCE
#include "chat_fmt.h"
#include "memtree.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <glob.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <regex.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>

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

static const char *READ_TOOLS_SCHEMA_QWEN4 =
"# Tools\n\n"
"You may call one or more functions to assist with the user query.\n\n"
"You are provided with function signatures within <tools></tools> XML tags:\n"
"<tools>\n"
"{\"name\": \"read_file\", \"description\": \"Read file contents with line range support. Returns numbered lines. Prefer reading in ~20 lines top chunks to stay concise, or pass end_line=-1 to read to the end of the file.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\", \"description\": \"Relative or absolute path to the file\"}, \"start_line\": {\"type\": \"integer\", \"description\": \"1-based starting line number (inclusive, default 1; negative values count from end of file, e.g. -20 for 20th line from end)\"}, \"end_line\": {\"type\": \"integer\", \"description\": \"1-based ending line number (inclusive, default start+20; use -1 to read to end of file, or negative values to count from end; if omitted, only ~20 lines are returned, not the whole file)\"}}, \"required\": [\"path\"]}}\n"
"{\"name\": \"glob_files\", \"description\": \"Find files matching a glob pattern (e.g. \\\"*.c\\\", \\\"src/**/*.h\\\"). Respects VCS ignored files by default.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\", \"description\": \"Glob pattern to match file paths\"}, \"path\": {\"type\": \"string\", \"description\": \"Base directory to search in (default: .)\"}, \"limit\": {\"type\": \"integer\", \"description\": \"Maximum number of files to return (default 15)\"}, \"include_ignored\": {\"type\": \"boolean\", \"description\": \"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\"}}, \"required\": [\"pattern\"]}}\n"
"{\"name\": \"grep_files\", \"description\": \"Search for text or line regex pattern across files in a directory or file. Supports line regular expressions (e.g. pattern '^#+' to quickly get a fast grasp of markdown files by matching headers). Respects VCS ignored files by default.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\", \"description\": \"Search pattern or regular expression (e.g. '^#+' for markdown headers)\"}, \"path\": {\"type\": \"string\", \"description\": \"Directory or file path to search in (default: .)\"}, \"limit\": {\"type\": \"integer\", \"description\": \"Maximum matches to return (default 15)\"}, \"include_ignored\": {\"type\": \"boolean\", \"description\": \"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\"}}, \"required\": [\"pattern\"]}}\n"
"</tools>\n\n"
"If you choose to call a function, use exactly this format:\n"
"<tool_call>\n"
"<function={function-name}>\n"
"<parameter={parameter-name}>\n"
"{parameter-value}\n"
"</parameter>\n"
"</function>\n"
"</tool_call>";

static const char *READ_TOOLS_SCHEMA_INKLING2 =
"["
"{\"description\":\"Read file contents with line range support. Returns numbered lines. Prefer reading in ~20 lines top chunks to stay concise, or pass end_line=-1 to read to the end of the file.\",\"name\":\"read_file\",\"parameters\":{\"properties\":{\"end_line\":{\"description\":\"1-based ending line number (inclusive, default start+20; use -1 to read to end of file, or negative values to count from end; if omitted, only ~20 lines are returned, not the whole file)\",\"type\":\"integer\"},\"path\":{\"description\":\"Relative or absolute path to the file\",\"type\":\"string\"},\"start_line\":{\"description\":\"1-based starting line number (inclusive, default 1; negative values count from end of file, e.g. -20 for 20th line from end)\",\"type\":\"integer\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Find files matching a glob pattern (e.g. \\\"*.c\\\", \\\"src/**/*.h\\\"). Respects VCS ignored files by default.\",\"name\":\"glob_files\",\"parameters\":{\"properties\":{\"include_ignored\":{\"description\":\"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\",\"type\":\"boolean\"},\"limit\":{\"description\":\"Maximum number of files to return (default 15)\",\"type\":\"integer\"},\"path\":{\"description\":\"Base directory to search in (default: .)\",\"type\":\"string\"},\"pattern\":{\"description\":\"Glob pattern to match file paths\",\"type\":\"string\"}},\"required\":[\"pattern\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Search for text or line regex pattern across files in a directory or file. Supports line regular expressions (e.g. pattern '^#+' to quickly get a fast grasp of markdown files by matching headers). Respects VCS ignored files by default.\",\"name\":\"grep_files\",\"parameters\":{\"properties\":{\"include_ignored\":{\"description\":\"If true, includes VCS ignored files (.gitignore). Be careful when setting this to true as it may traverse large build or dependency directories.\",\"type\":\"boolean\"},\"limit\":{\"description\":\"Maximum matches to return (default 15)\",\"type\":\"integer\"},\"path\":{\"description\":\"Directory or file path to search in (default: .)\",\"type\":\"string\"},\"pattern\":{\"description\":\"Search pattern or regular expression (e.g. '^#+' for markdown headers)\",\"type\":\"string\"}},\"required\":[\"pattern\"],\"type\":\"object\"},\"type\":\"function\"}"
"]";

static const char *WRITE_TOOL_CHATML_WRITE_FILE =
"{\"name\": \"write_file\", \"description\": \"Create or overwrite a file in the buffered virtual workspace (applied on /approve).\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\", \"description\": \"Relative or absolute path to the file\"}, \"content\": {\"type\": \"string\", \"description\": \"Full file content to write\"}}, \"required\": [\"path\", \"content\"]}}";

static const char *WRITE_TOOL_CHATML_EDIT_FILE =
"{\"name\": \"edit_file\", \"description\": \"Edit an existing file in the buffered virtual workspace (applied on /approve). Supports search-and-replace (old_text + new_text, optionally scoped by start_line/end_line) or line-range replacement (start_line + end_line + new_text without old_text). Output old_text before new_text.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\", \"description\": \"Relative or absolute path to the file\"}, \"old_text\": {\"type\": \"string\", \"description\": \"Exact text to search and replace (omit for line-range edit mode)\"}, \"new_text\": {\"type\": \"string\", \"description\": \"Replacement text\"}, \"replace_all\": {\"type\": \"boolean\", \"description\": \"If true, replace all occurrences of old_text (default: false)\"}, \"start_line\": {\"type\": \"integer\", \"description\": \"1-based starting line number (inclusive)\"}, \"end_line\": {\"type\": \"integer\", \"description\": \"1-based ending line number (inclusive)\"}}, \"required\": [\"path\", \"new_text\"]}}";

static const char *WRITE_TOOL_GEMMA4 =
"<|tool>declaration:write_file{description:<|\"|>Create or overwrite a file in the buffered virtual workspace (applied on /approve).<|\"|>,parameters:{properties:{content:{description:<|\"|>Full file content to write<|\"|>,type:<|\"|>STRING<|\"|>},path:{description:<|\"|>Relative or absolute path to the file<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>path<|\"|>,<|\"|>content<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:edit_file{description:<|\"|>Edit an existing file in the buffered virtual workspace (applied on /approve). Supports search-and-replace (old_text + new_text, optionally scoped by start_line/end_line) or line-range replacement (start_line + end_line + new_text without old_text). Output old_text before new_text.<|\"|>,parameters:{properties:{end_line:{description:<|\"|>1-based ending line number (inclusive)<|\"|>,type:<|\"|>INTEGER<|\"|>},old_text:{description:<|\"|>Exact text to search and replace (omit for line-range edit mode)<|\"|>,type:<|\"|>STRING<|\"|>},new_text:{description:<|\"|>Replacement text<|\"|>,type:<|\"|>STRING<|\"|>},path:{description:<|\"|>Relative or absolute path to the file<|\"|>,type:<|\"|>STRING<|\"|>},replace_all:{description:<|\"|>If true, replace all occurrences of old_text (default: false)<|\"|>,type:<|\"|>BOOLEAN<|\"|>},start_line:{description:<|\"|>1-based starting line number (inclusive)<|\"|>,type:<|\"|>INTEGER<|\"|>}},required:[<|\"|>path<|\"|>,<|\"|>new_text<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>";

static const char *WRITE_TOOL_INKLING2 =
"{\"description\":\"Create or overwrite a file in the buffered virtual workspace (applied on /approve).\",\"name\":\"write_file\",\"parameters\":{\"properties\":{\"content\":{\"description\":\"Full file content to write\",\"type\":\"string\"},\"path\":{\"description\":\"Relative or absolute path to the file\",\"type\":\"string\"}},\"required\":[\"path\",\"content\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Edit an existing file in the buffered virtual workspace (applied on /approve). Supports search-and-replace (old_text + new_text, optionally scoped by start_line/end_line) or line-range replacement (start_line + end_line + new_text without old_text). Output old_text before new_text.\",\"name\":\"edit_file\",\"parameters\":{\"properties\":{\"end_line\":{\"description\":\"1-based ending line number (inclusive)\",\"type\":\"integer\"},\"old_text\":{\"description\":\"Exact text to search and replace (omit for line-range edit mode)\",\"type\":\"string\"},\"new_text\":{\"description\":\"Replacement text\",\"type\":\"string\"},\"path\":{\"description\":\"Relative or absolute path to the file\",\"type\":\"string\"},\"replace_all\":{\"description\":\"If true, replace all occurrences of old_text (default: false)\",\"type\":\"boolean\"},\"start_line\":{\"description\":\"1-based starting line number (inclusive)\",\"type\":\"integer\"}},\"required\":[\"path\",\"new_text\"],\"type\":\"object\"},\"type\":\"function\"}";

static const char *MEMTREE_TOOLS_CHATML =
"{\"name\": \"mem_checkpoint\", \"description\": \"Create a named, pinned KV-cache checkpoint at the current conversation node so future rewound attempts branch cleanly (e.g. 'solve/tries').\", \"parameters\": {\"type\": \"object\", \"properties\": {\"name\": {\"type\": \"string\", \"description\": \"Checkpoint name (nested paths like 'solve/alg-a' allowed; no whitespace)\"}, \"note\": {\"type\": \"string\", \"description\": \"Optional short note describing the checkpoint\"}}, \"required\": [\"name\"]}}\n"
"{\"name\": \"rewind\", \"description\": \"Rewind the conversation KV state back to a named checkpoint or ancestor node ID to try a different approach. Only ancestors on the current active path can be rewound to; abandoned branches remain searchable via mem_read/mem_grep.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"target\": {\"type\": \"string\", \"description\": \"Ancestor node path_id (e.g. '10', '10-2.1', '0') or checkpoint name\"}, \"note\": {\"type\": \"string\", \"description\": \"Optional short 1-line note explaining why you rewound (injected into the new branch marker)\"}}, \"required\": [\"target\"]}}\n"
"{\"name\": \"mem_read\", \"description\": \"Inspect the conversation tree outline or read turns from any active or abandoned branch in small chunks.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\", \"description\": \"'tree'/'overview' for tree outline, or node/branch/checkpoint target (e.g. '10-2', '10-2.1', 'solve/tries')\"}, \"start\": {\"type\": \"integer\", \"description\": \"1-based turn index in branch (default 1; negative counts from end)\"}, \"count\": {\"type\": \"integer\", \"description\": \"Number of turns to return (default 2, max 10)\"}, \"parts\": {\"type\": \"string\", \"description\": \"Comma-separated parts: user,think,answer,tools,tool_results,all (default 'user,answer')\"}, \"max_chars\": {\"type\": \"integer\", \"description\": \"Max output characters (default 1200, range 100..4000)\"}, \"char_offset\": {\"type\": \"integer\", \"description\": \"Character offset for paginating long outputs (default 0)\"}}, \"required\": [\"path\"]}}\n"
"{\"name\": \"mem_grep\", \"description\": \"Regex search across conversation nodes (active and/or abandoned branches).\", \"parameters\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\", \"description\": \"POSIX extended regular expression to search for\"}, \"scope\": {\"type\": \"string\", \"description\": \"'all' (default), 'active', 'abandoned', or a node/branch/checkpoint subtree root\"}, \"parts\": {\"type\": \"string\", \"description\": \"Comma-separated parts to search (default 'user,answer,think')\"}, \"limit\": {\"type\": \"integer\", \"description\": \"Max matches to return (default 10, max 25)\"}, \"context_chars\": {\"type\": \"integer\", \"description\": \"Snippet length around each match (default 120, range 40..400)\"}, \"ignore_case\": {\"type\": \"boolean\", \"description\": \"Case-insensitive search (default false)\"}}, \"required\": [\"pattern\"]}}";

static const char *MEMTREE_TOOLS_GEMMA4 =
"<|tool>declaration:mem_checkpoint{description:<|\"|>Create a named, pinned KV-cache checkpoint at the current conversation node so future rewound attempts branch cleanly (e.g. 'solve/tries').<|\"|>,parameters:{properties:{name:{description:<|\"|>Checkpoint name (nested paths like 'solve/alg-a' allowed; no whitespace)<|\"|>,type:<|\"|>STRING<|\"|>},note:{description:<|\"|>Optional short note describing the checkpoint<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>name<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:rewind{description:<|\"|>Rewind the conversation KV state back to a named checkpoint or ancestor node ID to try a different approach. Only ancestors on the current active path can be rewound to; abandoned branches remain searchable via mem_read/mem_grep.<|\"|>,parameters:{properties:{note:{description:<|\"|>Optional short 1-line note explaining why you rewound (injected into the new branch marker)<|\"|>,type:<|\"|>STRING<|\"|>},target:{description:<|\"|>Ancestor node path_id (e.g. '10', '10-2.1', '0') or checkpoint name<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>target<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:mem_read{description:<|\"|>Inspect the conversation tree outline or read turns from any active or abandoned branch in small chunks.<|\"|>,parameters:{properties:{char_offset:{description:<|\"|>Character offset for paginating long outputs (default 0)<|\"|>,type:<|\"|>INTEGER<|\"|>},count:{description:<|\"|>Number of turns to return (default 2, max 10)<|\"|>,type:<|\"|>INTEGER<|\"|>},max_chars:{description:<|\"|>Max output characters (default 1200, range 100..4000)<|\"|>,type:<|\"|>INTEGER<|\"|>},parts:{description:<|\"|>Comma-separated parts: user,think,answer,tools,tool_results,all (default 'user,answer')<|\"|>,type:<|\"|>STRING<|\"|>},path:{description:<|\"|>'tree'/'overview' for tree outline, or node/branch/checkpoint target (e.g. '10-2', '10-2.1', 'solve/tries')<|\"|>,type:<|\"|>STRING<|\"|>},start:{description:<|\"|>1-based turn index in branch (default 1; negative counts from end)<|\"|>,type:<|\"|>INTEGER<|\"|>}},required:[<|\"|>path<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
"<|tool>declaration:mem_grep{description:<|\"|>Regex search across conversation nodes (active and/or abandoned branches).<|\"|>,parameters:{properties:{context_chars:{description:<|\"|>Snippet length around each match (default 120, range 40..400)<|\"|>,type:<|\"|>INTEGER<|\"|>},ignore_case:{description:<|\"|>Case-insensitive search (default false)<|\"|>,type:<|\"|>BOOLEAN<|\"|>},limit:{description:<|\"|>Max matches to return (default 10, max 25)<|\"|>,type:<|\"|>INTEGER<|\"|>},parts:{description:<|\"|>Comma-separated parts to search (default 'user,answer,think')<|\"|>,type:<|\"|>STRING<|\"|>},pattern:{description:<|\"|>POSIX extended regular expression to search for<|\"|>,type:<|\"|>STRING<|\"|>},scope:{description:<|\"|>'all' (default), 'active', 'abandoned', or a node/branch/checkpoint subtree root<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>pattern<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>";

static const char *MEMTREE_TOOLS_INKLING2 =
"{\"description\":\"Create a named, pinned KV-cache checkpoint at the current conversation node so future rewound attempts branch cleanly (e.g. 'solve/tries').\",\"name\":\"mem_checkpoint\",\"parameters\":{\"properties\":{\"name\":{\"description\":\"Checkpoint name (nested paths like 'solve/alg-a' allowed; no whitespace)\",\"type\":\"string\"},\"note\":{\"description\":\"Optional short note describing the checkpoint\",\"type\":\"string\"}},\"required\":[\"name\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Rewind the conversation KV state back to a named checkpoint or ancestor node ID to try a different approach. Only ancestors on the current active path can be rewound to; abandoned branches remain searchable via mem_read/mem_grep.\",\"name\":\"rewind\",\"parameters\":{\"properties\":{\"note\":{\"description\":\"Optional short 1-line note explaining why you rewound (injected into the new branch marker)\",\"type\":\"string\"},\"target\":{\"description\":\"Ancestor node path_id (e.g. '10', '10-2.1', '0') or checkpoint name\",\"type\":\"string\"}},\"required\":[\"target\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Inspect the conversation tree outline or read turns from any active or abandoned branch in small chunks.\",\"name\":\"mem_read\",\"parameters\":{\"properties\":{\"char_offset\":{\"description\":\"Character offset for paginating long outputs (default 0)\",\"type\":\"integer\"},\"count\":{\"description\":\"Number of turns to return (default 2, max 10)\",\"type\":\"integer\"},\"max_chars\":{\"description\":\"Max output characters (default 1200, range 100..4000)\",\"type\":\"integer\"},\"parts\":{\"description\":\"Comma-separated parts: user,think,answer,tools,tool_results,all (default 'user,answer')\",\"type\":\"string\"},\"path\":{\"description\":\"'tree'/'overview' for tree outline, or node/branch/checkpoint target (e.g. '10-2', '10-2.1', 'solve/tries')\",\"type\":\"string\"},\"start\":{\"description\":\"1-based turn index in branch (default 1; negative counts from end)\",\"type\":\"integer\"}},\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"},"
"{\"description\":\"Regex search across conversation nodes (active and/or abandoned branches).\",\"name\":\"mem_grep\",\"parameters\":{\"properties\":{\"context_chars\":{\"description\":\"Snippet length around each match (default 120, range 40..400)\",\"type\":\"integer\"},\"ignore_case\":{\"description\":\"Case-insensitive search (default false)\",\"type\":\"boolean\"},\"limit\":{\"description\":\"Max matches to return (default 10, max 25)\",\"type\":\"integer\"},\"parts\":{\"description\":\"Comma-separated parts to search (default 'user,answer,think')\",\"type\":\"string\"},\"pattern\":{\"description\":\"POSIX extended regular expression to search for\",\"type\":\"string\"},\"scope\":{\"description\":\"'all' (default), 'active', 'abandoned', or a node/branch/checkpoint subtree root\",\"type\":\"string\"}},\"required\":[\"pattern\"],\"type\":\"object\"},\"type\":\"function\"}";

static int g_tools_flags = LFM_TOOLS_READ;
static lfm_memtree *g_memtree = NULL;
static char g_schema_buf[32768];

void tools_set_flags(int flags) {
    g_tools_flags = flags;
}

int tools_get_flags(void) {
    return g_tools_flags;
}

void tools_set_memtree(lfm_memtree *mt) {
    g_memtree = mt;
}

lfm_memtree *tools_get_memtree(void) {
    return g_memtree;
}

const char *tools_memtree_sys_guide_for(int mode) {
    switch (mode) {
    case 1: /* LFM_MEMTREE_MODE_TASK */
        return
            "Memory Tree & Rewind Guide (Mode: task auto-compaction):\n"
            "- Each turn carries a [memtree] node=<id> marker ('10' = trunk turn, '10-3.1' = branch 3 step 1 under node 10).\n"
            "- TASK AUTO-COMPACTION RULE: At the start of each user task (or before multi-step/exploratory work), call mem_checkpoint (e.g. 'task/<slug>') or note the user-turn node ID.\n"
            "- Do all exploratory reads, greps, and trial attempts on branch #1. Once you have the answer/findings, call rewind back to that checkpoint/user node with a dense, self-contained note (file paths, line numbers, key results/decisions), then emit ONLY the clean final answer on branch #2.\n"
            "- This keeps the main KV cache compact while abandoned work remains searchable via mem_read/mem_grep (use mem_read(path='tree') for an overview, or small chunks with 'parts' filtering like 'user,answer' or 'think').";
    case 2: /* LFM_MEMTREE_MODE_COMPACT */
        return
            "Memory Tree & Rewind Protocol (Mode: compact, MANDATORY):\n"
            "- Markers: [memtree] node=<id> (user_node=<u_id>).\n"
            "- STRICT PER-TURN COMPACTION GATE (check BEFORE answering): did this turn use ANY tool call or extended reasoning? If NO, answer directly. If YES, NEVER skip rewinding—a turn is never simple enough to skip.\n"
            "- On branch #1: finish ALL tool calls/work first, then call rewind(target=<u_id>, note=<...>) ONCE. Pack EVERY exact value needed (paths, lines, names, counts, flags) in telegraphic no-prose style (e.g. \"tools.h:7 READ=1,WRITE=2,MEMTREE=4; memtree.h:13 budget=512MiB,max_rewinds=16\").\n"
            "- On branch #2 (after 'REWOUND ... Note: ...'): answer IMMEDIATELY from that note alone—NO extra tool calls, NO second rewind (if a detail is missing, say so; do not re-investigate).\n"
            "- Main trunk stays minimal (user + crisp answer); full prior steps stay searchable via mem_read/mem_grep.";
    case 3: /* LFM_MEMTREE_MODE_EXPLORE */
        return
            "Memory Tree & Rewind Guide (Mode: explore):\n"
            "- Each turn carries a [memtree] node=<id> marker ('10' = trunk turn, '10-3.1' = branch 3 step 1 under node 10).\n"
            "- MULTI-ATTEMPT EXPLORATION: Before hard or ambiguous problems, call mem_checkpoint with nested names (e.g. 'plan/root', 'solve/tries', 'debug/parse/v1') and state your plan.\n"
            "- Run 2-3 distinct approaches on branches ...-1, ...-2, ...-3, calling rewind back to the checkpoint after each attempt with a short summary note.\n"
            "- When you reach ...-4, stop trying new approaches and inspect branches 1-3 via mem_read/mem_grep (with small chunks and 'parts' filtering) to synthesize the best answer. Use mem_read(path='tree') for an overview.";
    case 0: /* LFM_MEMTREE_MODE_NORMAL */
    default:
        return
            "Memory Tree & Rewind Guide:\n"
            "- Each turn carries a [memtree] node=<id> marker ('10' = trunk turn, '10-3.1' = branch 3 step 1 under node 10).\n"
            "- Use mem_checkpoint with descriptive nested names (e.g. 'plan/root', 'solve/alg-a', 'debug/parse/v1') before risky or multi-approach work.\n"
            "- Multi-attempt pattern: before calling mem_checkpoint('solve/tries'), state your plan, e.g. \"I will try 3 approaches on ...-1, ...-2, ...-3; when I see ...-4, I will stop trying and inspect branches 1-3 via mem_read/mem_grep to synthesize the best answer.\"\n"
            "- Self-compaction: after heavy exploration or tool calls, you can also rewind back to a user turn or checkpoint with a concise summary note to drop noisy intermediate context from the main KV cache while keeping full details searchable in the abandoned branch.\n"
            "- rewind jumps KV state back to any ancestor on the current active path with zero recomputation; abandoned branches are NOT lost and remain searchable via mem_read(path='tree') or mem_read/mem_grep with 'parts' filtering ('user,answer', 'think', etc.).";
    }
}

const char *tools_memtree_sys_guide(void) {
    return tools_memtree_sys_guide_for(0);
}

const char *tools_read_schema(void) {
    return READ_TOOLS_SCHEMA;
}

const char *tools_schema_for_style(lfm_chat_style style, int flags) {
    if (flags == 0) return "";
    if (flags == LFM_TOOLS_READ) {
        if (style == LFM_CHAT_GEMMA4) return READ_TOOLS_SCHEMA_GEMMA4;
        if (style == LFM_CHAT_QWEN35) return READ_TOOLS_SCHEMA_QWEN35;
        if (style == LFM_CHAT_QWEN4) return READ_TOOLS_SCHEMA_QWEN4;
        if (style == LFM_CHAT_INKLING2) return READ_TOOLS_SCHEMA_INKLING2;
        return READ_TOOLS_SCHEMA;
    }

    int has_r = (flags & LFM_TOOLS_READ) != 0;
    int has_w = (flags & LFM_TOOLS_WRITE) != 0;
    int has_m = (flags & LFM_TOOLS_MEMTREE) != 0;
    size_t pos = 0;
    size_t cap = sizeof(g_schema_buf);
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
            /* Strip leading '[' and trailing ']' */
            if (rlen >= 2) {
                pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0,
                                         "%.*s", (int)(rlen - 2), READ_TOOLS_SCHEMA_INKLING2 + 1);
                need_comma = 1;
            }
        }
        if (has_w) {
            if (need_comma) pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, ",");
            pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "%s", WRITE_TOOL_INKLING2);
            need_comma = 1;
        }
        if (has_m) {
            if (need_comma) pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, ",");
            pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "%s", MEMTREE_TOOLS_INKLING2);
        }
        snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "]");
        return g_schema_buf;
    }

    if (style == LFM_CHAT_QWEN35 || style == LFM_CHAT_QWEN4) {
        const char *hdr = (style == LFM_CHAT_QWEN4)
            ? "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            : "# Tools\n\nYou have access to the following functions:\n\n<tools>\n";
        const char *schema_src = (style == LFM_CHAT_QWEN4) ? READ_TOOLS_SCHEMA_QWEN4 : READ_TOOLS_SCHEMA_QWEN35;
        pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "%s", hdr);
        if (has_r) {
            /* Extract inner lines of READ_TOOLS_SCHEMA between "<tools>\n" and "</tools>" */
            const char *inner = READ_TOOLS_SCHEMA + 8; /* skip "<tools>\n" */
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
        const char *qwen_tail = strstr(schema_src, "</tools>\n\n");
        if (qwen_tail) {
            snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "%s", qwen_tail);
        }
        return g_schema_buf;
    }

    /* Default / LFM_CHAT_CHATML */
    pos += (size_t)snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "<tools>\n");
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
    snprintf(g_schema_buf + pos, cap > pos ? cap - pos : 0, "</tools>");
    return g_schema_buf;
}

const char *tools_schema_for(int flags) {
    return tools_schema_for_style(LFM_CHAT_CHATML, flags);
}

const char *tools_read_schema_for_style(lfm_chat_style style) {
    return tools_schema_for_style(style, LFM_TOOLS_READ);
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
    } else if (style == LFM_CHAT_QWEN4) {
        fmt->style = LFM_CHAT_QWEN4;
        fmt->turn_open_fmt = "<|im_start|>%s\n";
        fmt->turn_close = "<|im_end|>\n";
        fmt->asst_role = "assistant";
        fmt->think_sys_marker = "Reasoning effort is set to high.";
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

const char *lfm_qwen4_effort_marker(const char *effort) {
    if (!effort || !*effort) return "Reasoning effort is set to high.";
    if (!strcasecmp(effort, "off") || !strcasecmp(effort, "none") || !strcmp(effort, "0")) {
        return "Reasoning effort is set to off.";
    }
    if (!strcasecmp(effort, "low")) return "Reasoning effort is set to low.";
    if (!strcasecmp(effort, "xhigh") || !strcasecmp(effort, "max")) return "Reasoning effort is set to xhigh.";
    return "Reasoning effort is set to high.";
}

void lfm_think_init(lfm_think_cfg *cfg, lfm_chat_style style, int enabled,
                    const char *effort_arg, int budget_arg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof *cfg);
    if (enabled) {
        cfg->enabled = 1;
        cfg->budget = -1;
        snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s",
                 (style == LFM_CHAT_INKLING2 || style == LFM_CHAT_QWEN4) ? "high" : "on");
        snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s",
                 style == LFM_CHAT_INKLING2 ? "0.9" :
                 style == LFM_CHAT_QWEN4    ? "high" : "1");
    } else {
        cfg->enabled = 0;
        cfg->budget = 0;
        snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
        snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s",
                 style == LFM_CHAT_QWEN4 ? "off" : "0");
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
            snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s",
                     style == LFM_CHAT_QWEN4 ? "off" : "0");
        }
    }
    if (budget_arg >= 0) {
        if (budget_arg == 0) {
            cfg->enabled = 0;
            cfg->budget = 0;
            snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
            snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s",
                     style == LFM_CHAT_QWEN4 ? "off" : "0");
        } else {
            cfg->enabled = 1;
            cfg->budget = budget_arg;
        }
    }
}

int lfm_parse_tok_budget(const char *s, int *out) {
    if (!s || !*s || !out) return -1;
    errno = 0;
    char *end = NULL;
    double dv = strtod(s, &end);
    if (end && end != s && (*end == 'k' || *end == 'K') && end[1] == '\0') {
        if (errno == ERANGE || !isfinite(dv) || dv < 0.0) return -1;
        double scaled = dv * 1024.0;
        if (scaled > (double)INT_MAX) return -1;
        long long rounded = llround(scaled);
        if (rounded < 0 || rounded > INT_MAX) return -1;
        *out = (int)rounded;
        return 0;
    }
    errno = 0;
    end = NULL;
    long n = strtol(s, &end, 10);
    if (end && end != s && *end == '\0' && errno != ERANGE && n >= 0 && n <= INT_MAX) {
        *out = (int)n;
        return 0;
    }
    return -1;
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
        size_t alen = strlen(a);
        if (alen > 0 && a[alen - 1] == '%') {
            char pbuf[64];
            memcpy(pbuf, a, alen - 1);
            pbuf[alen - 1] = 0;
            char *end = NULL;
            errno = 0;
            double pct = strtod(pbuf, &end);
            if (end && end != pbuf && *end == 0 && errno != ERANGE &&
                isfinite(pct) && pct >= 0.0 && pct <= 100.0) {
                if (pct <= 1e-6) {
                    cfg->enabled = 0;
                    cfg->budget = 0;
                    snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
                    snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "0");
                    if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: off (0)]");
                    return 0;
                }
                double v = pct / 100.0;
                if (v < 0.01) v = 0.01;
                if (v > 0.99) v = 0.99;
                char fbuf[16];
                snprintf(fbuf, sizeof fbuf, "%.4f", v);
                size_t fl = strlen(fbuf);
                while (fl > 0 && fbuf[fl - 1] == '0') fbuf[--fl] = 0;
                if (fl > 0 && fbuf[fl - 1] == '.') fbuf[--fl] = 0;
                cfg->enabled = 1;
                cfg->budget = -1;
                snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", a);
                snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", fbuf);
                if (msg && msg_cap > 0) {
                    snprintf(msg, msg_cap, "[thinking effort: %s (%s)]",
                             cfg->effort_name, cfg->effort_val);
                }
                return 0;
            }
            if (msg && msg_cap > 0) {
                snprintf(msg, msg_cap,
                         "[invalid effort '%s'; use off|minimal|low|medium|high|xhigh|max or 0%%..100%%]", a);
            }
            return -1;
        }
        int tok_budget = 0;
        if (lfm_parse_tok_budget(a, &tok_budget) == 0) {
            if (tok_budget == 0) {
                cfg->enabled = 0;
                cfg->budget = 0;
                snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
                snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "0");
                if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: off (0)]");
                return 0;
            }
            cfg->enabled = 1;
            cfg->budget = tok_budget;
            if (!cfg->effort_val[0] || !strcmp(cfg->effort_val, "0")) {
                snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "high");
                snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "0.9");
            }
            if (msg && msg_cap > 0) {
                snprintf(msg, msg_cap, "[thinking effort: %s (max %d tok)]", cfg->effort_name, cfg->budget);
            }
            return 0;
        }
        if (msg && msg_cap > 0) {
            snprintf(msg, msg_cap,
                     "[unknown effort '%s'; use off|minimal|low|medium|high|xhigh|max or 0%%..100%%]", a);
        }
        return -1;
    }

    if (style == LFM_CHAT_QWEN4) {
        static const struct {
            const char *alias;
            const char *val;
            int enabled;
        } q4_map[] = {
            { "off",       "off",   0 },
            { "none",      "off",   0 },
            { "low",       "low",   1 },
            { "high",      "high",  1 },
            { "on",        "high",  1 },
            { "default",   "high",  1 },
            { "unlimited", "high",  1 },
            { "xhigh",     "xhigh", 1 },
            { "max",       "xhigh", 1 },
        };
        for (size_t i = 0; i < sizeof(q4_map) / sizeof(q4_map[0]); i++) {
            if (!strcasecmp(a, q4_map[i].alias)) {
                cfg->enabled = q4_map[i].enabled;
                cfg->budget = q4_map[i].enabled ? -1 : 0;
                snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", q4_map[i].val);
                snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", q4_map[i].val);
                if (msg && msg_cap > 0) {
                    snprintf(msg, msg_cap, "[thinking effort: %s]", cfg->effort_val);
                }
                return 0;
            }
        }
        if (!strcmp(a, "-1")) {
            cfg->enabled = 1;
            cfg->budget = -1;
            snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "high");
            snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "high");
            if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: high]");
            return 0;
        }
        int tok_budget = 0;
        if (lfm_parse_tok_budget(a, &tok_budget) == 0) {
            if (tok_budget == 0) {
                cfg->enabled = 0;
                cfg->budget = 0;
                snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
                snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "off");
                if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: off]");
                return 0;
            }
            cfg->enabled = 1;
            cfg->budget = tok_budget;
            if (!cfg->effort_val[0] || !strcmp(cfg->effort_val, "off") || !strcmp(cfg->effort_val, "0")) {
                snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "high");
                snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "high");
            }
            if (msg && msg_cap > 0) {
                snprintf(msg, msg_cap, "[thinking effort: %s (max %d tok)]", cfg->effort_val, cfg->budget);
            }
            return 0;
        }
        if (msg && msg_cap > 0) {
            snprintf(msg, msg_cap, "[unknown effort '%s'; use off|low|high|xhigh or a token budget N]", a);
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
    if (!strcmp(a, "-1")) {
        cfg->enabled = 1;
        cfg->budget = -1;
        snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "on");
        snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "1");
        if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking on (unlimited)]");
        return 0;
    }
    int tok_budget = 0;
    if (lfm_parse_tok_budget(a, &tok_budget) == 0) {
        if (tok_budget == 0) {
            cfg->enabled = 0;
            cfg->budget = 0;
            snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "off");
            snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", "0");
            if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking off]");
            return 0;
        }
        cfg->enabled = 1;
        cfg->budget = tok_budget;
        snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", "budget");
        snprintf(cfg->effort_val, sizeof cfg->effort_val, "%d", tok_budget);
        if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking on (max %d tok)]", cfg->budget);
        return 0;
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
    if (style == LFM_CHAT_QWEN4) {
        if (cfg->budget > 0) snprintf(buf, cap, "%s (max %d tok)", cfg->effort_val, cfg->budget);
        else                 snprintf(buf, cap, "%s", cfg->effort_val);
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
                     "[thinking effort: off (0) — usage: /think <off|minimal|low|medium|high|xhigh|max|0%%..100%%>]");
        } else {
            snprintf(buf, cap,
                     "[thinking effort: %s — usage: /think <off|minimal|low|medium|high|xhigh|max|0%%..100%%>]", sh);
        }
        return;
    }
    if (style == LFM_CHAT_QWEN4) {
        char sh[48];
        lfm_think_format_short(cfg, style, sh, sizeof sh);
        snprintf(buf, cap,
                 "[thinking effort: %s — usage: /think <off|low|high|xhigh|N>]", sh);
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

/* ---------- In-Memory VFS Overlay ---------- */
typedef struct {
    char *path;
    char *data;
    size_t len;
    int existed_on_disk;
} vfs_entry;

static vfs_entry *g_vfs = NULL;
static int g_vfs_count = 0;
static int g_vfs_cap = 0;

static void vfs_norm_path(const char *path, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!path || !*path) {
        snprintf(out, cap, ".");
        return;
    }
    int is_abs = (path[0] == '/');
    const char *segs[128];
    size_t seg_lens[128];
    int n_segs = 0;

    const char *p = path;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *q = p;
        while (*q && *q != '/') q++;
        size_t slen = (size_t)(q - p);
        if (slen == 1 && p[0] == '.') {
            /* skip */
        } else if (slen == 2 && p[0] == '.' && p[1] == '.') {
            if (n_segs > 0 && !(seg_lens[n_segs - 1] == 2 && segs[n_segs - 1][0] == '.' && segs[n_segs - 1][1] == '.')) {
                n_segs--;
            } else if (!is_abs && n_segs < 128) {
                segs[n_segs] = p;
                seg_lens[n_segs] = slen;
                n_segs++;
            }
        } else if (n_segs < 128) {
            segs[n_segs] = p;
            seg_lens[n_segs] = slen;
            n_segs++;
        }
        p = q;
    }

    size_t pos = 0;
    if (is_abs) {
        if (pos + 1 < cap) out[pos++] = '/';
    }
    for (int i = 0; i < n_segs; i++) {
        if (i > 0 && pos + 1 < cap) out[pos++] = '/';
        size_t copy = seg_lens[i];
        if (pos + copy >= cap) copy = (cap > pos + 1) ? (cap - pos - 1) : 0;
        if (copy > 0) {
            memcpy(out + pos, segs[i], copy);
            pos += copy;
        }
    }
    if (pos == 0) {
        snprintf(out, cap, "%s", is_abs ? "/" : ".");
    } else {
        out[pos] = '\0';
    }
}

static vfs_entry *vfs_find(const char *path) {
    char norm[1024];
    vfs_norm_path(path, norm, sizeof norm);
    for (int i = 0; i < g_vfs_count; i++) {
        if (!strcmp(g_vfs[i].path, norm)) return &g_vfs[i];
    }
    return NULL;
}

static int vfs_set(const char *path, const char *data, size_t len, int existed_on_disk) {
    char norm[1024];
    vfs_norm_path(path, norm, sizeof norm);
    char *copy = malloc(len + 1);
    if (!copy) return -1;
    if (len > 0 && data) memcpy(copy, data, len);
    copy[len] = '\0';

    vfs_entry *existing = vfs_find(norm);
    if (existing) {
        free(existing->data);
        existing->data = copy;
        existing->len = len;
        return 0;
    }

    if (g_vfs_count >= g_vfs_cap) {
        int ncap = g_vfs_cap ? g_vfs_cap * 2 : 8;
        vfs_entry *next = realloc(g_vfs, (size_t)ncap * sizeof(vfs_entry));
        if (!next) {
            free(copy);
            return -1;
        }
        g_vfs = next;
        g_vfs_cap = ncap;
    }
    g_vfs[g_vfs_count].path = strdup(norm);
    if (!g_vfs[g_vfs_count].path) {
        free(copy);
        return -1;
    }
    g_vfs[g_vfs_count].data = copy;
    g_vfs[g_vfs_count].len = len;
    g_vfs[g_vfs_count].existed_on_disk = existed_on_disk;
    g_vfs_count++;
    return 0;
}

static int count_buf_lines(const char *data, size_t len) {
    if (!data || len == 0) return 0;
    int lines = 0;
    for (size_t i = 0; i < len; i++) {
        if (data[i] == '\n') lines++;
    }
    if (data[len - 1] != '\n') lines++;
    return lines;
}

static int read_disk_file_all(const char *path, char **out_data, size_t *out_len) {
    *out_data = NULL;
    *out_len = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return -1; }
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    size_t nr = (sz > 0) ? fread(buf, 1, (size_t)sz, f) : 0;
    fclose(f);
    buf[nr] = '\0';
    *out_data = buf;
    *out_len = nr;
    return 0;
}

static int vfs_path_under_dir(const char *vpath, const char *base_dir) {
    char nbase[1024];
    vfs_norm_path(base_dir, nbase, sizeof nbase);
    if (!strcmp(nbase, ".")) {
        return vpath[0] != '/';
    }
    if (!strcmp(vpath, nbase)) return 1;
    size_t blen = strlen(nbase);
    if (blen > 0 && nbase[blen - 1] == '/') {
        return strncmp(vpath, nbase, blen) == 0;
    }
    return strncmp(vpath, nbase, blen) == 0 && vpath[blen] == '/';
}

int tools_vfs_count(void) {
    return g_vfs_count;
}

void tools_vfs_discard(void) {
    for (int i = 0; i < g_vfs_count; i++) {
        free(g_vfs[i].path);
        free(g_vfs[i].data);
    }
    free(g_vfs);
    g_vfs = NULL;
    g_vfs_count = 0;
    g_vfs_cap = 0;
}

int tools_vfs_summary(char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    if (g_vfs_count == 0) {
        snprintf(out, cap, "No pending writes.\n");
        return 0;
    }
    size_t pos = 0;
    for (int i = 0; i < g_vfs_count; i++) {
        int lines = count_buf_lines(g_vfs[i].data, g_vfs[i].len);
        int n = snprintf(out + pos, cap > pos ? cap - pos : 0,
                         "  [%s] %s (%d lines, %zu bytes)\n",
                         g_vfs[i].existed_on_disk ? "M" : "A",
                         g_vfs[i].path, lines, g_vfs[i].len);
        if (n > 0) pos += (size_t)n;
        if (pos >= cap - 1) break;
    }
    return g_vfs_count;
}

static int split_lines_view(const char *data, size_t len, const char ***out_ptrs, size_t **out_lens) {
    int cap = 32, cnt = 0;
    const char **ptrs = malloc((size_t)cap * sizeof(char *));
    size_t *lens = malloc((size_t)cap * sizeof(size_t));
    if (!ptrs || !lens) { free(ptrs); free(lens); return -1; }
    size_t i = 0;
    while (i < len) {
        size_t s = i;
        while (i < len && data[i] != '\n') i++;
        size_t l = i - s;
        if (i < len && data[i] == '\n') i++;
        if (cnt >= cap) {
            cap *= 2;
            const char **np = realloc(ptrs, (size_t)cap * sizeof(char *));
            size_t *nl = realloc(lens, (size_t)cap * sizeof(size_t));
            if (!np || !nl) { free(np ? np : ptrs); free(nl ? nl : lens); return -1; }
            ptrs = np;
            lens = nl;
        }
        ptrs[cnt] = data + s;
        lens[cnt] = l;
        cnt++;
    }
    *out_ptrs = ptrs;
    *out_lens = lens;
    return cnt;
}

int tools_vfs_diff(char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    if (g_vfs_count == 0) {
        snprintf(out, cap, "No pending writes.\n");
        return 0;
    }
    size_t pos = 0;
    for (int i = 0; i < g_vfs_count && pos + 64 < cap; i++) {
        vfs_entry *ve = &g_vfs[i];
        int n = snprintf(out + pos, cap - pos, "--- %s%s\n+++ b/%s\n",
                         ve->existed_on_disk ? "a/" : "",
                         ve->existed_on_disk ? ve->path : "/dev/null",
                         ve->path);
        if (n > 0) pos += (size_t)n;
        if (pos + 32 >= cap) break;

        const char **new_p = NULL;
        size_t *new_l = NULL;
        int n_new = split_lines_view(ve->data, ve->len, &new_p, &new_l);

        if (!ve->existed_on_disk) {
            for (int j = 0; j < n_new && pos + 32 < cap; j++) {
                n = snprintf(out + pos, cap - pos, "+%.*s\n", (int)new_l[j], new_p[j]);
                if (n > 0) pos += (size_t)n;
            }
        } else {
            char *old_data = NULL;
            size_t old_len = 0;
            if (read_disk_file_all(ve->path, &old_data, &old_len) == 0) {
                const char **old_p = NULL;
                size_t *old_l = NULL;
                int n_old = split_lines_view(old_data, old_len, &old_p, &old_l);
                int max_n = n_old > n_new ? n_old : n_new;
                int p_old = 0, p_new = 0;
                /* Trim common prefix */
                while (p_old < n_old && p_new < n_new &&
                       old_l[p_old] == new_l[p_new] &&
                       memcmp(old_p[p_old], new_p[p_new], old_l[p_old]) == 0) {
                    p_old++;
                    p_new++;
                }
                /* Trim common suffix */
                int e_old = n_old, e_new = n_new;
                while (e_old > p_old && e_new > p_new &&
                       old_l[e_old - 1] == new_l[e_new - 1] &&
                       memcmp(old_p[e_old - 1], new_p[e_new - 1], old_l[e_old - 1]) == 0) {
                    e_old--;
                    e_new--;
                }
                if (p_old == e_old && p_new == e_new) {
                    n = snprintf(out + pos, cap - pos, "  (no changes, %d lines)\n", max_n);
                    if (n > 0) pos += (size_t)n;
                } else {
                    n = snprintf(out + pos, cap - pos, "@@ -%d,%d +%d,%d @@\n",
                                 p_old + 1, e_old - p_old, p_new + 1, e_new - p_new);
                    if (n > 0) pos += (size_t)n;
                    for (int j = p_old; j < e_old && pos + 32 < cap; j++) {
                        n = snprintf(out + pos, cap - pos, "-%.*s\n", (int)old_l[j], old_p[j]);
                        if (n > 0) pos += (size_t)n;
                    }
                    for (int j = p_new; j < e_new && pos + 32 < cap; j++) {
                        n = snprintf(out + pos, cap - pos, "+%.*s\n", (int)new_l[j], new_p[j]);
                        if (n > 0) pos += (size_t)n;
                    }
                }
                free(old_p);
                free(old_l);
                free(old_data);
            } else {
                for (int j = 0; j < n_new && pos + 32 < cap; j++) {
                    n = snprintf(out + pos, cap - pos, "+%.*s\n", (int)new_l[j], new_p[j]);
                    if (n > 0) pos += (size_t)n;
                }
            }
        }
        free(new_p);
        free(new_l);
    }
    if (pos + 64 >= cap && cap > 32) {
        snprintf(out + cap - 32, 32, "\n... [diff truncated]\n");
    }
    return g_vfs_count;
}

static int mkdir_p_parent(const char *path) {
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", path);
    char *slash = strrchr(tmp, '/');
    if (!slash || slash == tmp) return 0;
    *slash = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

int tools_vfs_apply(char *out, size_t cap) {
    if (g_vfs_count == 0) {
        if (out && cap > 0) snprintf(out, cap, "No pending writes to apply.\n");
        return 0;
    }
    size_t pos = 0;
    int applied = 0;
    for (int i = 0; i < g_vfs_count; i++) {
        vfs_entry *ve = &g_vfs[i];
        if (mkdir_p_parent(ve->path) != 0) {
            if (out && cap > 0) {
                snprintf(out, cap, "error: failed to create parent directory for '%s': %s",
                         ve->path, strerror(errno));
            }
            return -1;
        }
        FILE *f = fopen(ve->path, "wb");
        if (!f) {
            if (out && cap > 0) {
                snprintf(out, cap, "error: failed to write '%s': %s", ve->path, strerror(errno));
            }
            return -1;
        }
        size_t nw = (ve->len > 0) ? fwrite(ve->data, 1, ve->len, f) : 0;
        if (fclose(f) != 0 || nw != ve->len) {
            if (out && cap > 0) {
                snprintf(out, cap, "error: short write for '%s'", ve->path);
            }
            return -1;
        }
        applied++;
        if (out && cap > pos + 1) {
            int lines = count_buf_lines(ve->data, ve->len);
            int n = snprintf(out + pos, cap - pos, "applied: %s (%s, %d lines)\n",
                             ve->path, ve->existed_on_disk ? "modified" : "new", lines);
            if (n > 0) pos += (size_t)n;
        }
    }
    tools_vfs_discard();
    return applied;
}

/* ---------- pretty word-level diff & VFS helpers ---------- */

static void diff_buf_append(char *out, size_t cap, size_t *pos, const char *s, size_t len) {
    if (!out || cap == 0 || *pos >= cap - 1) return;
    size_t avail = (cap - 1) - *pos;
    size_t n = len < avail ? len : avail;
    if (n > 0) {
        memcpy(out + *pos, s, n);
        *pos += n;
    }
    out[*pos] = '\0';
}

static void diff_buf_printf(char *out, size_t cap, size_t *pos, const char *fmt, ...) {
    if (!out || cap == 0 || *pos >= cap - 1) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(out + *pos, cap - *pos, fmt, ap);
    va_end(ap);
    if (n > 0) {
        size_t adv = (size_t)n;
        if (adv >= cap - *pos) *pos = cap - 1;
        else *pos += adv;
    }
}

typedef struct {
    const char *p;
    size_t len;
} diff_tok;

static int is_word_ch(unsigned char c) {
    return isalnum(c) || c == '_';
}

static int tokenize_diff_line(const char *line, size_t len, diff_tok **out_toks) {
    int cap = 32, cnt = 0;
    diff_tok *toks = malloc((size_t)cap * sizeof(diff_tok));
    if (!toks) return -1;
    size_t i = 0;
    while (i < len) {
        size_t s = i;
        unsigned char c = (unsigned char)line[i];
        if (is_word_ch(c)) {
            while (i < len && is_word_ch((unsigned char)line[i])) i++;
        } else if (c == ' ' || c == '\t') {
            while (i < len && (line[i] == ' ' || line[i] == '\t')) i++;
        } else {
            i++;
            while (i < len && ((unsigned char)line[i] & 0xC0) == 0x80) i++;
        }
        if (cnt >= cap) {
            cap *= 2;
            diff_tok *nt = realloc(toks, (size_t)cap * sizeof(diff_tok));
            if (!nt) { free(toks); return -1; }
            toks = nt;
        }
        toks[cnt].p = line + s;
        toks[cnt].len = i - s;
        cnt++;
    }
    *out_toks = toks;
    return cnt;
}

static int diff_tok_eq(const diff_tok *a, const diff_tok *b) {
    return a->len == b->len && memcmp(a->p, b->p, a->len) == 0;
}

static void word_lcs_mask(const diff_tok *a, int na, const diff_tok *b, int nb,
                          unsigned char *mask_a, unsigned char *mask_b) {
    memset(mask_a, 0, (size_t)na);
    memset(mask_b, 0, (size_t)nb);
    int p = 0;
    while (p < na && p < nb && diff_tok_eq(&a[p], &b[p])) {
        mask_a[p] = 1;
        mask_b[p] = 1;
        p++;
    }
    int ea = na, eb = nb;
    while (ea > p && eb > p && diff_tok_eq(&a[ea - 1], &b[eb - 1])) {
        ea--;
        eb--;
        mask_a[ea] = 1;
        mask_b[eb] = 1;
    }
    int ma = ea - p, mb = eb - p;
    if (ma <= 0 || mb <= 0) return;
    if ((size_t)ma * (size_t)mb > 16384) return;

    int stride = mb + 1;
    int *dp = calloc((size_t)(ma + 1) * (size_t)stride, sizeof(int));
    if (!dp) return;
    for (int i = ma - 1; i >= 0; i--) {
        for (int j = mb - 1; j >= 0; j--) {
            if (diff_tok_eq(&a[p + i], &b[p + j])) {
                dp[i * stride + j] = 1 + dp[(i + 1) * stride + (j + 1)];
            } else {
                int v1 = dp[(i + 1) * stride + j];
                int v2 = dp[i * stride + (j + 1)];
                dp[i * stride + j] = v1 >= v2 ? v1 : v2;
            }
        }
    }
    int i = 0, j = 0;
    while (i < ma && j < mb) {
        if (diff_tok_eq(&a[p + i], &b[p + j])) {
            mask_a[p + i] = 1;
            mask_b[p + j] = 1;
            i++;
            j++;
        } else if (dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
            i++;
        } else {
            j++;
        }
    }
    free(dp);
}

static void emit_diff_change_line(char *out, size_t cap, size_t *pos,
                                  int line_no, int num_w, int is_del,
                                  const char *line, size_t len,
                                  const diff_tok *toks, int n_toks,
                                  const unsigned char *mask,
                                  int is_light, int use_color) {
    char sign = is_del ? '-' : '+';
    if (!use_color) {
        diff_buf_printf(out, cap, pos, "%*d %c", num_w, line_no, sign);
        diff_buf_append(out, cap, pos, line, len);
        diff_buf_append(out, cap, pos, "\n", 1);
        return;
    }

    const char *sign_col = is_del ? "\033[31m" : "\033[32m";
    const char *base_bg = is_del
        ? (is_light ? "\033[48;2;255;220;220;38;2;55;15;15m" : "\033[48;2;72;28;28;38;2;245;215;215m")
        : (is_light ? "\033[48;2;218;245;218;38;2;15;55;15m" : "\033[48;2;24;68;32;38;2;215;245;215m");
    const char *hl_seq = is_del
        ? (is_light ? "\033[48;2;255;140;140;38;2;30;0;0m\033[1m" : "\033[48;2;145;45;45;38;2;255;245;245m\033[1m")
        : (is_light ? "\033[48;2;130;220;130;38;2;0;30;0m\033[1m" : "\033[48;2;42;130;58;38;2;240;255;240m\033[1m");

    diff_buf_printf(out, cap, pos, "\033[2m%*d \033[0m%s%c\033[0m%s",
                    num_w, line_no, sign_col, sign, base_bg);

    if (toks && mask && n_toks > 0) {
        int in_hl = 0;
        for (int t = 0; t < n_toks; t++) {
            int want_hl = (mask[t] == 0);
            if (want_hl && !in_hl) {
                diff_buf_append(out, cap, pos, hl_seq, strlen(hl_seq));
                in_hl = 1;
            } else if (!want_hl && in_hl) {
                diff_buf_append(out, cap, pos, "\033[22m", 5);
                diff_buf_append(out, cap, pos, base_bg, strlen(base_bg));
                in_hl = 0;
            }
            diff_buf_append(out, cap, pos, toks[t].p, toks[t].len);
        }
    } else {
        diff_buf_append(out, cap, pos, line, len);
    }
    diff_buf_append(out, cap, pos, "\033[0m\n", 5);
}

static void emit_paired_diff_block(char *out, size_t cap, size_t *pos,
                                   const char **old_p, const size_t *old_l,
                                   const int *del_idxs, int n_del,
                                   const char **new_p, const size_t *new_l,
                                   const int *ins_idxs, int n_ins,
                                   int start_line_offset, int num_w,
                                   int is_light, int use_color,
                                   int max_lines, int *emitted_lines,
                                   int *truncated) {
    int n_pairs = n_del < n_ins ? n_del : n_ins;
    diff_tok **del_toks = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(diff_tok *)) : NULL;
    int *del_nt = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(int)) : NULL;
    unsigned char **del_masks = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(unsigned char *)) : NULL;
    diff_tok **ins_toks = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(diff_tok *)) : NULL;
    int *ins_nt = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(int)) : NULL;
    unsigned char **ins_masks = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(unsigned char *)) : NULL;

    if (use_color && n_pairs > 0 && del_toks && del_nt && del_masks && ins_toks && ins_nt && ins_masks) {
        for (int k = 0; k < n_pairs; k++) {
            int oi = del_idxs[k];
            int ni = ins_idxs[k];
            int na = tokenize_diff_line(old_p[oi], old_l[oi], &del_toks[k]);
            int nb = tokenize_diff_line(new_p[ni], new_l[ni], &ins_toks[k]);
            if (na > 0 && nb > 0) {
                del_nt[k] = na;
                ins_nt[k] = nb;
                del_masks[k] = malloc((size_t)na);
                ins_masks[k] = malloc((size_t)nb);
                if (del_masks[k] && ins_masks[k]) {
                    word_lcs_mask(del_toks[k], na, ins_toks[k], nb, del_masks[k], ins_masks[k]);
                } else {
                    free(del_masks[k]); del_masks[k] = NULL;
                    free(ins_masks[k]); ins_masks[k] = NULL;
                }
            }
        }
    }

    for (int k = 0; k < n_del; k++) {
        if (max_lines > 0 && *emitted_lines >= max_lines) { *truncated = 1; break; }
        int oi = del_idxs[k];
        if (k < n_pairs && del_masks && del_masks[k]) {
            emit_diff_change_line(out, cap, pos, start_line_offset + oi, num_w, 1,
                                  old_p[oi], old_l[oi], del_toks[k], del_nt[k], del_masks[k],
                                  is_light, use_color);
        } else {
            emit_diff_change_line(out, cap, pos, start_line_offset + oi, num_w, 1,
                                  old_p[oi], old_l[oi], NULL, 0, NULL, is_light, use_color);
        }
        (*emitted_lines)++;
    }

    if (!*truncated) {
        for (int k = 0; k < n_ins; k++) {
            if (max_lines > 0 && *emitted_lines >= max_lines) { *truncated = 1; break; }
            int ni = ins_idxs[k];
            if (k < n_pairs && ins_masks && ins_masks[k]) {
                emit_diff_change_line(out, cap, pos, start_line_offset + ni, num_w, 0,
                                      new_p[ni], new_l[ni], ins_toks[k], ins_nt[k], ins_masks[k],
                                      is_light, use_color);
            } else {
                emit_diff_change_line(out, cap, pos, start_line_offset + ni, num_w, 0,
                                      new_p[ni], new_l[ni], NULL, 0, NULL, is_light, use_color);
            }
            (*emitted_lines)++;
        }
    }

    for (int k = 0; k < n_pairs; k++) {
        if (del_toks) free(del_toks[k]);
        if (del_masks) free(del_masks[k]);
        if (ins_toks) free(ins_toks[k]);
        if (ins_masks) free(ins_masks[k]);
    }
    free(del_toks); free(del_nt); free(del_masks);
    free(ins_toks); free(ins_nt); free(ins_masks);
}

typedef enum { DIFF_OP_EQ = 0, DIFF_OP_DEL = 1, DIFF_OP_INS = 2 } diff_op_kind;

typedef struct {
    diff_op_kind kind;
    int old_idx;
    int new_idx;
} diff_op;

static uint64_t hash_diff_line(const char *s, size_t len) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int compute_line_ops(const char **old_p, const size_t *old_l, int n_old,
                            const char **new_p, const size_t *new_l, int n_new,
                            diff_op **out_ops) {
    int p = 0;
    while (p < n_old && p < n_new && old_l[p] == new_l[p] &&
           memcmp(old_p[p], new_p[p], old_l[p]) == 0) {
        p++;
    }
    int eo = n_old, en = n_new;
    while (eo > p && en > p && old_l[eo - 1] == new_l[en - 1] &&
           memcmp(old_p[eo - 1], new_p[en - 1], old_l[eo - 1]) == 0) {
        eo--;
        en--;
    }

    int m = eo - p;
    int n = en - p;
    int max_ops = n_old + n_new;
    diff_op *ops = malloc((size_t)(max_ops > 0 ? max_ops : 1) * sizeof(diff_op));
    if (!ops) return -1;
    int n_ops = 0;

    for (int i = 0; i < p; i++) {
        ops[n_ops++] = (diff_op){ DIFF_OP_EQ, i, i };
    }

    if (m > 0 && n > 0 && (size_t)m * (size_t)n <= 2000000) {
        uint64_t *ho = malloc((size_t)m * sizeof(uint64_t));
        uint64_t *hn = malloc((size_t)n * sizeof(uint64_t));
        int stride = n + 1;
        int *dp = calloc((size_t)(m + 1) * (size_t)stride, sizeof(int));
        if (ho && hn && dp) {
            for (int i = 0; i < m; i++) ho[i] = hash_diff_line(old_p[p + i], old_l[p + i]);
            for (int j = 0; j < n; j++) hn[j] = hash_diff_line(new_p[p + j], new_l[p + j]);
            for (int i = m - 1; i >= 0; i--) {
                for (int j = n - 1; j >= 0; j--) {
                    if (ho[i] == hn[j] && old_l[p + i] == new_l[p + j] &&
                        memcmp(old_p[p + i], new_p[p + j], old_l[p + i]) == 0) {
                        dp[i * stride + j] = 1 + dp[(i + 1) * stride + (j + 1)];
                    } else {
                        int v1 = dp[(i + 1) * stride + j];
                        int v2 = dp[i * stride + (j + 1)];
                        dp[i * stride + j] = v1 >= v2 ? v1 : v2;
                    }
                }
            }
            int i = 0, j = 0;
            while (i < m && j < n) {
                if (ho[i] == hn[j] && old_l[p + i] == new_l[p + j] &&
                    memcmp(old_p[p + i], new_p[p + j], old_l[p + i]) == 0) {
                    ops[n_ops++] = (diff_op){ DIFF_OP_EQ, p + i, p + j };
                    i++;
                    j++;
                } else if (dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
                    ops[n_ops++] = (diff_op){ DIFF_OP_DEL, p + i, -1 };
                    i++;
                } else {
                    ops[n_ops++] = (diff_op){ DIFF_OP_INS, -1, p + j };
                    j++;
                }
            }
            while (i < m) { ops[n_ops++] = (diff_op){ DIFF_OP_DEL, p + i, -1 }; i++; }
            while (j < n) { ops[n_ops++] = (diff_op){ DIFF_OP_INS, -1, p + j }; j++; }
        } else {
            for (int i = 0; i < m; i++) ops[n_ops++] = (diff_op){ DIFF_OP_DEL, p + i, -1 };
            for (int j = 0; j < n; j++) ops[n_ops++] = (diff_op){ DIFF_OP_INS, -1, p + j };
        }
        free(ho);
        free(hn);
        free(dp);
    } else {
        for (int i = 0; i < m; i++) ops[n_ops++] = (diff_op){ DIFF_OP_DEL, p + i, -1 };
        for (int j = 0; j < n; j++) ops[n_ops++] = (diff_op){ DIFF_OP_INS, -1, p + j };
    }

    int suf_n = n_old - eo;
    for (int i = 0; i < suf_n; i++) {
        ops[n_ops++] = (diff_op){ DIFF_OP_EQ, eo + i, en + i };
    }
    *out_ops = ops;
    return n_ops;
}

int tools_format_diff_pretty(const char *path, const char *old_text, const char *new_text,
                             int is_new, int start_line_offset, int context_lines,
                             int is_light, int use_color, int max_lines,
                             char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    out[0] = '\0';
    if (!old_text) old_text = "";
    if (!new_text) new_text = "";
    if (start_line_offset <= 0) start_line_offset = 1;
    if (context_lines < 0) context_lines = 0;

    const char **old_p = NULL, **new_p = NULL;
    size_t *old_l = NULL, *new_l = NULL;
    int n_old = split_lines_view(old_text, strlen(old_text), &old_p, &old_l);
    int n_new = split_lines_view(new_text, strlen(new_text), &new_p, &new_l);
    if (n_old < 0 || n_new < 0) {
        free(old_p); free(old_l); free(new_p); free(new_l);
        return 0;
    }

    diff_op *ops = NULL;
    int n_ops = compute_line_ops(old_p, old_l, n_old, new_p, new_l, n_new, &ops);
    if (n_ops < 0) {
        free(old_p); free(old_l); free(new_p); free(new_l);
        return 0;
    }

    int added = 0, removed = 0;
    for (int i = 0; i < n_ops; i++) {
        if (ops[i].kind == DIFF_OP_INS) added++;
        else if (ops[i].kind == DIFF_OP_DEL) removed++;
    }

    size_t pos = 0;
    if (path != NULL) {
        if (use_color) {
            if (is_new) {
                diff_buf_printf(out, cap, &pos,
                                "\033[1m%s\033[0m  \033[32m+%d\033[0m \033[31m-%d\033[0m \033[2m(new)\033[0m\n",
                                path, added, removed);
            } else {
                diff_buf_printf(out, cap, &pos,
                                "\033[1m%s\033[0m  \033[32m+%d\033[0m \033[31m-%d\033[0m\n",
                                path, added, removed);
            }
        } else {
            diff_buf_printf(out, cap, &pos, "%s  +%d -%d%s\n",
                            path, added, removed, is_new ? " (new)" : "");
        }
    }

    if (added == 0 && removed == 0) {
        free(ops);
        free(old_p); free(old_l); free(new_p); free(new_l);
        return (int)pos;
    }

    unsigned char *keep = calloc((size_t)(n_ops > 0 ? n_ops : 1), 1);
    if (!keep) {
        free(ops);
        free(old_p); free(old_l); free(new_p); free(new_l);
        return (int)pos;
    }
    for (int i = 0; i < n_ops; i++) {
        if (ops[i].kind != DIFF_OP_EQ) {
            int lo = i - context_lines;
            int hi = i + context_lines;
            if (lo < 0) lo = 0;
            if (hi >= n_ops) hi = n_ops - 1;
            for (int j = lo; j <= hi; j++) keep[j] = 1;
        }
    }

    int max_lno = start_line_offset + (n_old > n_new ? n_old : n_new);
    int num_w = 1;
    for (int v = max_lno; v >= 10; v /= 10) num_w++;
    if (num_w < 3) num_w = 3;

    int total_kept_lines = 0;
    {
        int prev_kept = 0, any = 0;
        for (int i = 0; i < n_ops; i++) {
            if (!keep[i]) { prev_kept = 0; continue; }
            if (any && !prev_kept) total_kept_lines++;
            total_kept_lines++;
            any = 1;
            prev_kept = 1;
        }
    }

    int emitted_lines = 0;
    int truncated = 0;
    int emitted_hunk = 0;
    int skipped_since_last = 0;

    for (int i = 0; i < n_ops && !truncated; i++) {
        if (!keep[i]) {
            if (emitted_hunk) skipped_since_last = 1;
            continue;
        }
        if (emitted_hunk && skipped_since_last) {
            if (max_lines > 0 && emitted_lines >= max_lines) { truncated = 1; break; }
            if (use_color) diff_buf_append(out, cap, &pos, "\033[2m   \xc2\xb7\xc2\xb7\xc2\xb7\033[0m\n", 18);
            else diff_buf_append(out, cap, &pos, "   \xc2\xb7\xc2\xb7\xc2\xb7\n", 10);
            emitted_lines++;
            skipped_since_last = 0;
        }
        emitted_hunk = 1;

        if (ops[i].kind == DIFF_OP_EQ) {
            if (max_lines > 0 && emitted_lines >= max_lines) { truncated = 1; break; }
            int lno = start_line_offset + ops[i].new_idx;
            if (use_color) {
                diff_buf_printf(out, cap, &pos, "\033[2m%*d \033[0m ", num_w, lno);
            } else {
                diff_buf_printf(out, cap, &pos, "%*d  ", num_w, lno);
            }
            diff_buf_append(out, cap, &pos, new_p[ops[i].new_idx], new_l[ops[i].new_idx]);
            diff_buf_append(out, cap, &pos, "\n", 1);
            emitted_lines++;
        } else {
            int d0 = i;
            while (i < n_ops && ops[i].kind == DIFF_OP_DEL) i++;
            int d1 = i;
            int a0 = i;
            while (i < n_ops && ops[i].kind == DIFF_OP_INS) i++;
            int a1 = i;
            i--; /* for loop increments */

            int nd = d1 - d0;
            int na = a1 - a0;
            int *d_idxs = nd > 0 ? malloc((size_t)nd * sizeof(int)) : NULL;
            int *a_idxs = na > 0 ? malloc((size_t)na * sizeof(int)) : NULL;
            for (int k = 0; k < nd; k++) if (d_idxs) d_idxs[k] = ops[d0 + k].old_idx;
            for (int k = 0; k < na; k++) if (a_idxs) a_idxs[k] = ops[a0 + k].new_idx;

            emit_paired_diff_block(out, cap, &pos,
                                   old_p, old_l, d_idxs, nd,
                                   new_p, new_l, a_idxs, na,
                                   start_line_offset, num_w, is_light, use_color,
                                   max_lines, &emitted_lines, &truncated);
            free(d_idxs);
            free(a_idxs);
        }
    }

    if (truncated && total_kept_lines > emitted_lines) {
        int rem = total_kept_lines - emitted_lines;
        if (use_color) {
            diff_buf_printf(out, cap, &pos, "\033[2m   \xe2\x80\xa6 (+%d more line%s)\033[0m\n",
                            rem, rem == 1 ? "" : "s");
        } else {
            diff_buf_printf(out, cap, &pos, "   \xe2\x80\xa6 (+%d more line%s)\n",
                            rem, rem == 1 ? "" : "s");
        }
    }

    free(keep);
    free(ops);
    free(old_p); free(old_l); free(new_p); free(new_l);
    return (int)pos;
}

int tools_vfs_read_orig(const char *path, char **out_data, size_t *out_len) {
    if (!path || !*path || !out_data) return -1;
    char norm[1024];
    vfs_norm_path(path, norm, sizeof norm);
    return read_disk_file_all(norm, out_data, out_len);
}

void tools_vfs_diff_items_free(tools_vfs_diff_item *items, int count) {
    if (!items) return;
    for (int i = 0; i < count; i++) {
        free(items[i].path);
        free(items[i].old_text);
        free(items[i].new_text);
    }
    free(items);
}

int tools_vfs_snapshot_diff(tools_vfs_diff_item **out_items, int *out_count) {
    if (!out_items || !out_count) return -1;
    *out_items = NULL;
    *out_count = 0;
    if (g_vfs_count <= 0) return 0;
    tools_vfs_diff_item *items = calloc((size_t)g_vfs_count, sizeof(*items));
    if (!items) return -1;
    for (int i = 0; i < g_vfs_count; i++) {
        vfs_entry *ve = &g_vfs[i];
        items[i].path = strdup(ve->path ? ve->path : "");
        items[i].is_new = !ve->existed_on_disk;
        if (ve->existed_on_disk) {
            char *old_data = NULL;
            size_t old_len = 0;
            if (read_disk_file_all(ve->path, &old_data, &old_len) == 0 && old_data) {
                items[i].old_text = old_data;
            } else {
                free(old_data);
                items[i].old_text = strdup("");
            }
        } else {
            items[i].old_text = strdup("");
        }
        items[i].new_text = strdup(ve->data ? ve->data : "");
        if (!items[i].path || !items[i].old_text || !items[i].new_text) {
            tools_vfs_diff_items_free(items, i + 1);
            return -1;
        }
    }
    *out_items = items;
    *out_count = g_vfs_count;
    return g_vfs_count;
}

int tools_vfs_diff_pretty(int is_light, int use_color, char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    if (g_vfs_count == 0) {
        snprintf(out, cap, "%sNo pending writes.%s\n",
                 use_color ? "\033[2m" : "", use_color ? "\033[0m" : "");
        return 0;
    }
    size_t pos = 0;
    for (int i = 0; i < g_vfs_count && pos + 64 < cap; i++) {
        vfs_entry *ve = &g_vfs[i];
        if (i > 0) diff_buf_append(out, cap, &pos, "\n", 1);

        char *old_data = NULL;
        size_t old_len = 0;
        if (ve->existed_on_disk) {
            (void)read_disk_file_all(ve->path, &old_data, &old_len);
        }
        int n = tools_format_diff_pretty(ve->path,
                                         old_data ? old_data : "",
                                         ve->data ? ve->data : "",
                                         !ve->existed_on_disk,
                                         1, 2, is_light, use_color, 0,
                                         out + pos, cap - pos);
        if (n > 0) pos += (size_t)n;
        free(old_data);
    }
    if (pos + 64 >= cap && cap > 32) {
        snprintf(out + cap - 32, 32, "\n... [diff truncated]\n");
    }
    return g_vfs_count;
}

int tools_vfs_apply_pretty(int use_color, char *out, size_t cap) {
    if (g_vfs_count == 0) {
        if (out && cap > 0) snprintf(out, cap, "No pending writes to apply.\n");
        return 0;
    }
    size_t pos = 0;
    int applied = 0;
    for (int i = 0; i < g_vfs_count; i++) {
        vfs_entry *ve = &g_vfs[i];
        if (mkdir_p_parent(ve->path) != 0) {
            if (out && cap > 0) {
                snprintf(out, cap, "error: failed to create parent directory for '%s': %s",
                         ve->path, strerror(errno));
            }
            return -1;
        }

        int added = 0, removed = 0;
        if (out && cap > pos + 1) {
            if (!ve->existed_on_disk) {
                added = count_buf_lines(ve->data, ve->len);
            } else {
                char *old_data = NULL;
                size_t old_len = 0;
                if (read_disk_file_all(ve->path, &old_data, &old_len) == 0) {
                    const char **old_p = NULL, **new_p = NULL;
                    size_t *old_l = NULL, *new_l = NULL;
                    int n_old = split_lines_view(old_data, old_len, &old_p, &old_l);
                    int n_new = split_lines_view(ve->data ? ve->data : "", ve->len, &new_p, &new_l);
                    if (n_old >= 0 && n_new >= 0) {
                        diff_op *ops = NULL;
                        int n_ops = compute_line_ops(old_p, old_l, n_old, new_p, new_l, n_new, &ops);
                        for (int k = 0; k < n_ops; k++) {
                            if (ops[k].kind == DIFF_OP_INS) added++;
                            else if (ops[k].kind == DIFF_OP_DEL) removed++;
                        }
                        free(ops);
                    }
                    free(old_p); free(old_l); free(new_p); free(new_l);
                    free(old_data);
                } else {
                    added = count_buf_lines(ve->data, ve->len);
                }
            }
        }

        FILE *f = fopen(ve->path, "wb");
        if (!f) {
            if (out && cap > 0) {
                snprintf(out, cap, "error: failed to write '%s': %s", ve->path, strerror(errno));
            }
            return -1;
        }
        size_t nw = (ve->len > 0) ? fwrite(ve->data, 1, ve->len, f) : 0;
        if (fclose(f) != 0 || nw != ve->len) {
            if (out && cap > 0) {
                snprintf(out, cap, "error: short write for '%s'", ve->path);
            }
            return -1;
        }
        applied++;
        if (out && cap > pos + 1) {
            const char *tag = ve->existed_on_disk ? "modified" : "new";
            if (use_color) {
                diff_buf_printf(out, cap, &pos,
                                "\033[32m\xe2\x9c\x93\033[0m \033[1m%s\033[0m  \033[32m+%d\033[0m \033[31m-%d\033[0m \033[2m(%s)\033[0m\n",
                                ve->path, added, removed, tag);
            } else {
                diff_buf_printf(out, cap, &pos,
                                "\xe2\x9c\x93 %s  +%d -%d (%s)\n",
                                ve->path, added, removed, tag);
            }
        }
    }
    tools_vfs_discard();
    return applied;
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

    vfs_entry *ve = vfs_find(path);
    FILE *f = NULL;
    if (ve) {
        if (ve->len == 0) {
            snprintf(out, cap, "[empty file or start_line %d beyond end of file (0 lines)]\n",
                     raw_start < 1 ? 1 : raw_start);
            return 0;
        }
        f = fmemopen(ve->data, ve->len, "rb");
    } else {
        f = fopen(path, "rb");
    }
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

    /* Union newly created virtual files (or any VFS match not already in ctx.paths) */
    for (int i = 0; i < g_vfs_count && ctx.count < limit && !tools_aborted(); i++) {
        vfs_entry *ve = &g_vfs[i];
        if (!vfs_path_under_dir(ve->path, base_dir)) continue;
        if (!match_glob_file(pattern, ve->path)) continue;
        int dup = 0;
        for (int j = 0; j < ctx.count; j++) {
            char n_existing[1024];
            vfs_norm_path(ctx.paths[j], n_existing, sizeof n_existing);
            if (!strcmp(n_existing, ve->path)) { dup = 1; break; }
        }
        if (!dup) {
            ctx.paths[ctx.count++] = strdup(ve->path);
        }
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
    vfs_entry *ve = vfs_find(path);
    FILE *f = NULL;
    if (ve) {
        if (ve->len == 0) return;
        f = fmemopen(ve->data, ve->len, "rb");
    } else {
        f = fopen(path, "rb");
    }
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

    /* Also scan newly created virtual files in the VFS overlay */
    for (int i = 0; i < g_vfs_count && gc.count < gc.max && !tools_aborted(); i++) {
        vfs_entry *ve = &g_vfs[i];
        if (ve->existed_on_disk) continue;
        if (vfs_path_under_dir(ve->path, path)) {
            grep_file(ve->path, &gc);
        }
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

/* ---------- tool: write_file & edit_file (VFS-buffered) ---------- */
static int exec_write_file(const tool_call *call, char *out, size_t cap) {
    const char *path = tool_get_param(call, "path", "");
    if (!path || !*path) {
        snprintf(out, cap, "error: missing required parameter 'path'");
        return 1;
    }
    const char *content = tool_get_param(call, "content", NULL);
    if (!content) {
        snprintf(out, cap, "error: missing required parameter 'content'");
        return 1;
    }

    char norm[1024];
    vfs_norm_path(path, norm, sizeof norm);

    vfs_entry *existing = vfs_find(norm);
    int existed = 0;
    if (existing) {
        existed = existing->existed_on_disk;
    } else {
        struct stat st;
        if (stat(norm, &st) == 0) {
            if (S_ISDIR(st.st_mode)) {
                snprintf(out, cap, "error: '%s' is a directory", norm);
                return 1;
            }
            existed = 1;
        }
    }

    size_t clen = strlen(content);
    if (vfs_set(norm, content, clen, existed) != 0) {
        snprintf(out, cap, "error: out of memory buffering '%s'", norm);
        return 1;
    }
    int lines = count_buf_lines(content, clen);
    snprintf(out, cap, "ok: buffered %s '%s' (%d lines, %zu bytes) [pending /approve]",
             existed ? "overwrite" : "new file", norm, lines, clen);
    return 0;
}

static void line_byte_bounds(const char *data, size_t len, int sl, int el,
                             size_t *out_s, size_t *out_e) {
    size_t s = 0, e = len;
    int line = 1;
    size_t i = 0;
    while (i <= len) {
        if (line == sl) { s = i; break; }
        if (i == len) { s = len; break; }
        if (data[i] == '\n') line++;
        i++;
    }
    line = 1;
    i = 0;
    while (i < len) {
        if (data[i] == '\n') {
            if (line == el) { e = i + 1; break; }
            line++;
        }
        i++;
    }
    if (i == len) e = len;
    *out_s = s;
    *out_e = e;
}

static int exec_edit_file(const tool_call *call, char *out, size_t cap) {
    const char *path = tool_get_param(call, "path", "");
    if (!path || !*path) {
        snprintf(out, cap, "error: missing required parameter 'path'");
        return 1;
    }
    const char *new_text = tool_get_param(call, "new_text", NULL);
    if (!new_text) {
        snprintf(out, cap, "error: missing required parameter 'new_text'");
        return 1;
    }
    const char *old_text = tool_get_param(call, "old_text", NULL);
    const char *s_str = tool_get_param(call, "start_line", NULL);
    const char *e_str = tool_get_param(call, "end_line", NULL);
    int replace_all = parse_bool_param(tool_get_param(call, "replace_all", "false"));

    char norm[1024];
    vfs_norm_path(path, norm, sizeof norm);

    char *cur_data = NULL;
    size_t cur_len = 0;
    int existed = 0;
    vfs_entry *existing = vfs_find(norm);
    if (existing) {
        cur_len = existing->len;
        cur_data = malloc(cur_len + 1);
        if (!cur_data) {
            snprintf(out, cap, "error: out of memory");
            return 1;
        }
        if (cur_len > 0) memcpy(cur_data, existing->data, cur_len);
        cur_data[cur_len] = '\0';
        existed = existing->existed_on_disk;
    } else {
        if (read_disk_file_all(norm, &cur_data, &cur_len) != 0) {
            snprintf(out, cap, "error: cannot open file '%s'", norm);
            return 1;
        }
        if (is_binary_buffer((const unsigned char *)cur_data, cur_len > 1024 ? 1024 : cur_len)) {
            free(cur_data);
            snprintf(out, cap, "error: '%s' appears to be a binary file", norm);
            return 1;
        }
        existed = 1;
    }

    int total_lines = count_buf_lines(cur_data, cur_len);
    size_t new_tlen = strlen(new_text);

    if (old_text && *old_text) {
        size_t old_len = strlen(old_text);
        size_t search_s = 0, search_e = cur_len;
        if ((s_str && *s_str) || (e_str && *e_str)) {
            int sl = (s_str && *s_str) ? atoi(s_str) : 1;
            int el = (e_str && *e_str) ? atoi(e_str) : total_lines;
            if (sl < 1 || el < sl || el > total_lines) {
                free(cur_data);
                snprintf(out, cap, "error: line range %d-%d out of bounds (file '%s' has %d lines)",
                         sl, el, norm, total_lines);
                return 1;
            }
            line_byte_bounds(cur_data, cur_len, sl, el, &search_s, &search_e);
        }

        int matches = 0;
        const char *p = cur_data + search_s;
        const char *end = cur_data + search_e;
        while (p + old_len <= end) {
            const char *hit = memmem(p, (size_t)(end - p), old_text, old_len);
            if (!hit) break;
            matches++;
            p = hit + old_len;
        }

        if (matches == 0) {
            free(cur_data);
            snprintf(out, cap, "error: old_text not found in '%s'", norm);
            return 1;
        }
        if (matches > 1 && !replace_all) {
            free(cur_data);
            snprintf(out, cap,
                     "error: old_text matched %d times in '%s'; pass replace_all=true or provide more surrounding context",
                     matches, norm);
            return 1;
        }

        int rep_count = replace_all ? matches : 1;
        ssize_t delta = (ssize_t)new_tlen - (ssize_t)old_len;
        size_t out_len = (size_t)((ssize_t)cur_len + delta * rep_count);
        char *out_buf = malloc(out_len + 1);
        if (!out_buf) {
            free(cur_data);
            snprintf(out, cap, "error: out of memory");
            return 1;
        }

        size_t wpos = 0;
        if (search_s > 0) {
            memcpy(out_buf, cur_data, search_s);
            wpos += search_s;
        }
        p = cur_data + search_s;
        int done = 0;
        while (done < rep_count && p + old_len <= end) {
            const char *hit = memmem(p, (size_t)(end - p), old_text, old_len);
            if (!hit) break;
            size_t pre = (size_t)(hit - p);
            if (pre > 0) {
                memcpy(out_buf + wpos, p, pre);
                wpos += pre;
            }
            if (new_tlen > 0) {
                memcpy(out_buf + wpos, new_text, new_tlen);
                wpos += new_tlen;
            }
            p = hit + old_len;
            done++;
        }
        if (p < cur_data + cur_len) {
            size_t rem = (size_t)((cur_data + cur_len) - p);
            memcpy(out_buf + wpos, p, rem);
            wpos += rem;
        }
        out_buf[wpos] = '\0';

        if (vfs_set(norm, out_buf, wpos, existed) != 0) {
            free(out_buf);
            free(cur_data);
            snprintf(out, cap, "error: out of memory buffering '%s'", norm);
            return 1;
        }
        int new_lines = count_buf_lines(out_buf, wpos);
        free(out_buf);
        free(cur_data);
        snprintf(out, cap, "ok: buffered edit to '%s' (%d replacement%s, %d lines) [pending /approve]",
                 norm, rep_count, rep_count == 1 ? "" : "s", new_lines);
        return 0;
    }

    /* Line-range edit mode */
    if (!(s_str && *s_str) || !(e_str && *e_str)) {
        free(cur_data);
        snprintf(out, cap, "error: edit_file requires 'old_text' or both 'start_line' and 'end_line'");
        return 1;
    }
    int sl = atoi(s_str);
    int el = atoi(e_str);

    size_t rep_s = 0, rep_e = 0;
    int need_pre_nl = 0, need_post_nl = 0;
    if (sl == total_lines + 1 && el == total_lines + 1) {
        rep_s = cur_len;
        rep_e = cur_len;
        if (cur_len > 0 && cur_data[cur_len - 1] != '\n' && new_tlen > 0) need_pre_nl = 1;
        if (new_tlen > 0 && new_text[new_tlen - 1] != '\n') need_post_nl = 1;
    } else if (sl < 1 || el < sl || el > total_lines) {
        free(cur_data);
        snprintf(out, cap, "error: line range %d-%d out of bounds (file '%s' has %d lines)",
                 sl, el, norm, total_lines);
        return 1;
    } else {
        line_byte_bounds(cur_data, cur_len, sl, el, &rep_s, &rep_e);
        if (new_tlen > 0 && new_text[new_tlen - 1] != '\n' &&
            (rep_e < cur_len || (rep_e > rep_s && cur_data[rep_e - 1] == '\n'))) {
            need_post_nl = 1;
        }
    }

    size_t tail_len = cur_len - rep_e;
    size_t out_len = rep_s + (size_t)need_pre_nl + new_tlen + (size_t)need_post_nl + tail_len;
    char *out_buf = malloc(out_len + 1);
    if (!out_buf) {
        free(cur_data);
        snprintf(out, cap, "error: out of memory");
        return 1;
    }
    size_t wpos = 0;
    if (rep_s > 0) { memcpy(out_buf + wpos, cur_data, rep_s); wpos += rep_s; }
    if (need_pre_nl) out_buf[wpos++] = '\n';
    if (new_tlen > 0) { memcpy(out_buf + wpos, new_text, new_tlen); wpos += new_tlen; }
    if (need_post_nl) out_buf[wpos++] = '\n';
    if (tail_len > 0) { memcpy(out_buf + wpos, cur_data + rep_e, tail_len); wpos += tail_len; }
    out_buf[wpos] = '\0';

    if (vfs_set(norm, out_buf, wpos, existed) != 0) {
        free(out_buf);
        free(cur_data);
        snprintf(out, cap, "error: out of memory buffering '%s'", norm);
        return 1;
    }
    int new_lines = count_buf_lines(out_buf, wpos);
    free(out_buf);
    free(cur_data);
    snprintf(out, cap, "ok: buffered line-range edit to '%s' (lines %d-%d -> %d lines) [pending /approve]",
             norm, sl, el, new_lines);
    return 0;
}

int tools_execute(const tool_call *call, char *out, size_t cap) {
    if (tools_aborted()) {
        snprintf(out, cap, "[aborted]\n");
        return -1;
    }
    if (!strcmp(call->func_name, "read_file")) {
        if (!(g_tools_flags & LFM_TOOLS_READ)) {
            snprintf(out, cap, "error: tool 'read_file' is disabled (enable with --tools read)");
            return 1;
        }
        return exec_read_file(call, out, cap);
    } else if (!strcmp(call->func_name, "glob_files")) {
        if (!(g_tools_flags & LFM_TOOLS_READ)) {
            snprintf(out, cap, "error: tool 'glob_files' is disabled (enable with --tools read)");
            return 1;
        }
        return exec_glob_files(call, out, cap);
    } else if (!strcmp(call->func_name, "grep_files")) {
        if (!(g_tools_flags & LFM_TOOLS_READ)) {
            snprintf(out, cap, "error: tool 'grep_files' is disabled (enable with --tools read)");
            return 1;
        }
        return exec_grep_files(call, out, cap);
    } else if (!strcmp(call->func_name, "write_file")) {
        if (!(g_tools_flags & LFM_TOOLS_WRITE)) {
            snprintf(out, cap, "error: tool 'write_file' is disabled (enable with --tools write or --tools read,write)");
            return 1;
        }
        return exec_write_file(call, out, cap);
    } else if (!strcmp(call->func_name, "edit_file")) {
        if (!(g_tools_flags & LFM_TOOLS_WRITE)) {
            snprintf(out, cap, "error: tool 'edit_file' is disabled (enable with --tools write or --tools read,write)");
            return 1;
        }
        return exec_edit_file(call, out, cap);
    } else if (!strcmp(call->func_name, "mem_checkpoint")) {
        if (!(g_tools_flags & LFM_TOOLS_MEMTREE)) {
            snprintf(out, cap, "error: tool 'mem_checkpoint' is disabled (enable with --tools memtree)");
            return 1;
        }
        if (!g_memtree) {
            snprintf(out, cap, "error: memory tree is not initialized");
            return 1;
        }
        const char *name = tool_get_param(call, "name", "");
        const char *note = tool_get_param(call, "note", "");
        return memtree_exec_checkpoint(g_memtree, name, note, out, cap);
    } else if (!strcmp(call->func_name, "mem_read")) {
        if (!(g_tools_flags & LFM_TOOLS_MEMTREE)) {
            snprintf(out, cap, "error: tool 'mem_read' is disabled (enable with --tools memtree)");
            return 1;
        }
        if (!g_memtree) {
            snprintf(out, cap, "error: memory tree is not initialized");
            return 1;
        }
        const char *path = tool_get_param(call, "path", "tree");
        int start = atoi(tool_get_param(call, "start", "1"));
        int count = atoi(tool_get_param(call, "count", "2"));
        const char *parts = tool_get_param(call, "parts", "user,answer");
        int max_chars = atoi(tool_get_param(call, "max_chars", "1200"));
        int char_offset = atoi(tool_get_param(call, "char_offset", "0"));
        return memtree_exec_read(g_memtree, path, start, count, parts, max_chars, char_offset, out, cap);
    } else if (!strcmp(call->func_name, "mem_grep")) {
        if (!(g_tools_flags & LFM_TOOLS_MEMTREE)) {
            snprintf(out, cap, "error: tool 'mem_grep' is disabled (enable with --tools memtree)");
            return 1;
        }
        if (!g_memtree) {
            snprintf(out, cap, "error: memory tree is not initialized");
            return 1;
        }
        const char *pattern = tool_get_param(call, "pattern", "");
        const char *scope = tool_get_param(call, "scope", "all");
        const char *parts = tool_get_param(call, "parts", "user,answer,think");
        int limit = atoi(tool_get_param(call, "limit", "10"));
        int context_chars = atoi(tool_get_param(call, "context_chars", "120"));
        int ignore_case = parse_bool_param(tool_get_param(call, "ignore_case", "false"));
        return memtree_exec_grep(g_memtree, pattern, scope, parts, limit, context_chars, ignore_case, out, cap);
    } else if (!strcmp(call->func_name, "rewind")) {
        if (!(g_tools_flags & LFM_TOOLS_MEMTREE)) {
            snprintf(out, cap, "error: tool 'rewind' is disabled (enable with --tools memtree)");
            return 1;
        }
        snprintf(out, cap, "error: rewind must be handled by the chat loop");
        return 1;
    } else {
        snprintf(out, cap, "error: unknown function '%s'", call->func_name);
        return 1;
    }
}
