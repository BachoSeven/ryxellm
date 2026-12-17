/* Tools for LFM3 chat: file, search, edit, and memtree tools. */
#ifndef XELLM_TOOLS_H
#define XELLM_TOOLS_H
#include <stddef.h>
#include <signal.h>
#include "chat_fmt.h"

#define XELLM_TOOLS_READ    1
#define XELLM_TOOLS_WRITE   2
#define XELLM_TOOLS_MEMTREE 4
typedef struct xellm_memtree xellm_memtree;
typedef struct xellm_vfs xellm_vfs;
typedef struct { char *name; char *value; } tool_param;
typedef struct {
    char *func_name;
    int n_params, cap_params;
    tool_param *params;
} tool_call;

void tool_call_free(tool_call *call);
int tool_call_copy(tool_call *dst, const tool_call *src);
int tool_call_set_func(tool_call *call, const char *name, size_t len);
int tool_call_add_param(tool_call *call, const char *name, size_t name_len,
                        const char *val, size_t val_len);

/* Returns schema definitions wrapped in <tools>...</tools> for system prompt */
const char *tools_read_schema(void);
const char *tools_schema_for(int flags);
const char *tools_read_schema_for_style(xellm_chat_style style);
const char *tools_schema_for_style(xellm_chat_style style, int flags);
const char *tools_file_path_guide(int flags);
const char *memtree_forced_rewind_call_prefix(xellm_chat_style style);

/* Convert a Gemma-4 tool-call DSL snippet ("call:fn{...}" optionally wrapped in
 * <|tool_call>...<tool_call|>) into function name and JSON object arguments string.
 * Returns 1 on success, 0 otherwise. */
int tools_gemma4_call_to_json(const char *body, size_t body_len,
                              char *name_out, size_t name_cap,
                              char *json_out, size_t json_cap);

/* Enabled tool bitmask (XELLM_TOOLS_READ | XELLM_TOOLS_WRITE | XELLM_TOOLS_MEMTREE). */
void tools_set_flags(int flags);
int  tools_get_flags(void);

/* Memory tree for XELLM_TOOLS_MEMTREE tools. */
void         tools_set_memtree(xellm_memtree *mt);
xellm_memtree *tools_get_memtree(void);
const char  *tools_memtree_sys_guide(void);
const char  *tools_memtree_sys_guide_for(int mode);
/* Parse <tool_call>...</tool_call>; returns 1 on success. */
int tools_parse_call(const char *text, tool_call *call);

/* Parse partial <tool_call> stream; returns 1 if func name found. */
int tools_parse_streaming(const char *text, tool_call *call);

/* Find parameter value by name, or default_val. */
const char *tool_get_param(const tool_call *call, const char *param_name, const char *default_val);

/* Optional abort flag for scans/subprocesses. */
void tools_set_abort(const volatile sig_atomic_t *flag);

/* Explicit tool execution context (flags + optional memtree + optional VFS). */
typedef struct xellm_tools_ctx {
    int flags;
    xellm_memtree *memtree;
    xellm_vfs *vfs;
} xellm_tools_ctx;

xellm_vfs *tools_vfs_new(void);
void     tools_vfs_free(xellm_vfs *v);
xellm_vfs *tools_vfs_default(void);

/* Execute a tool call. Returns 0 on success, fills out (capped to cap). */
int tools_execute_ctx(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);
int tools_execute(const tool_call *call, char *out, size_t cap);
/* In-memory VFS overlay lifecycle APIs for buffered write_file / edit. */
int  tools_vfs_count(void);
int  tools_vfs_summary(char *out, size_t cap);
int  tools_vfs_diff(char *out, size_t cap);
int  tools_vfs_diff_pretty(int is_light, int use_color, char *out, size_t cap);
int  tools_vfs_apply(char *out, size_t cap);
int  tools_vfs_apply_pretty(int use_color, char *out, size_t cap);
void tools_vfs_discard(void);
int  tools_vfs_read_orig(const char *path, char **out_data, size_t *out_len);

typedef struct { char *path, *old_text, *new_text; int is_new; } tools_vfs_diff_item;

int  tools_vfs_snapshot_diff(tools_vfs_diff_item **out_items, int *out_count);
void tools_vfs_diff_items_free(tools_vfs_diff_item *items, int count);

/* Word-level colored diff formatter. Returns bytes written (excluding NUL). */
int  tools_format_diff_pretty(const char *path, const char *old_text, const char *new_text,
                              int is_new, int start_line_offset, int context_lines,
                              int is_light, int use_color, int max_lines,
                              char *out, size_t cap);

#endif
