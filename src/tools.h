/* Read-only tools for LFM3 chat: read_file, glob_files, grep_files. */
#ifndef LFMX_TOOLS_H
#define LFMX_TOOLS_H
#include <stddef.h>
#include <signal.h>

#define LFMX_MAX_TOOL_PARAMS 16

typedef struct {
    char name[64];
    char value[1024];
} tool_param;

typedef struct {
    char func_name[64];
    int n_params;
    tool_param params[LFMX_MAX_TOOL_PARAMS];
} tool_call;

/* Returns schema definitions wrapped in <tools>...</tools> for system prompt */
const char *tools_read_schema(void);

/* Parse a string containing <tool_call>...</tool_call>.
 * Returns 1 on success and fills call, 0 if not a valid tool call. */
int tools_parse_call(const char *text, tool_call *call);

/* Parse partial / in-flight <tool_call> stream to extract current function and params.
 * Returns 1 if at least function name is identified, 0 otherwise. */
int tools_parse_streaming(const char *text, tool_call *call);

/* Find the parameter value by name, or default_val if missing. */
const char *tool_get_param(const tool_call *call, const char *param_name, const char *default_val);

/* Set/clear an optional abort flag checked by file/dir tool scans and subprocesses. */
void tools_set_abort(const volatile sig_atomic_t *flag);

/* Execute a tool call. Returns 0 on success, fills out (capped to cap). */
int tools_execute(const tool_call *call, char *out, size_t cap);

#endif
