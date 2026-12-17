/* Internal declarations shared across src/agent/tools/ and model DSL parsers. */
#ifndef XELLM_TOOLS_INT_H
#define XELLM_TOOLS_INT_H

#include "tools.h"
#include <dirent.h>
#include <stdio.h>

/* Abort / string helpers */
int    tools_aborted(void);
char  *tools_dup_n(const char *s, size_t len);
size_t tools_clamp_partial_tag_span(const char *s, size_t len,
                                    const char * const *tags, int n_tags);
int    tools_parse_bool_param(const char *val);
int    tools_is_binary_buffer(const unsigned char *buf, size_t len);

/* Gemma-4 DSL parser (implemented in src/models/gemma4/gemma4_dsl.c) */
int gemma4_parse_dsl(const char *text, size_t len, int streaming,
                     tool_call *call, char *json_out, size_t json_cap);

/* In-memory VFS overlay & workspace confinement (vfs.c) */
typedef struct {
    char  *path;
    char  *data;
    size_t len;
    int    existed_on_disk;
    int    create_only;
} vfs_entry;

struct xellm_vfs {
    vfs_entry *entries;
    int count;
    int cap;
};

static inline xellm_vfs *tools_ctx_vfs(const xellm_tools_ctx *ctx) {
    return (ctx && ctx->vfs) ? ctx->vfs : tools_vfs_default();
}

int         vfs_norm_path(const char *path, char *out, size_t cap);
int         workspace_path(const char *path, char *norm, size_t cap);
int         workspace_file_missing(const char *norm);
int         workspace_open(const char *path, int flags, int create_parents);
FILE       *workspace_fopen(const char *path, int flags);
DIR        *workspace_opendir(const char *path);
vfs_entry  *vfs_find(xellm_vfs *v, const char *path);
int         vfs_set(xellm_vfs *v, const char *path, const char *data, size_t len,
                    int existed_on_disk, int create_only);
int         vfs_count_buf_lines(const char *data, size_t len);
int         vfs_read_disk_all(const char *path, char **out_data, size_t *out_len);
int         vfs_path_under_dir(const char *vpath, const char *base_dir);
vfs_entry  *vfs_entries(xellm_vfs *v, int *out_count);
int         vfs_write_entry_to_disk(vfs_entry *ve, char *err, size_t err_cap);

/* Diff helpers (diff.c) */
enum { DIFF_OP_EQ = 0, DIFF_OP_DEL = 1, DIFF_OP_INS = 2 };
typedef struct { int kind, old_idx, new_idx; } diff_op;

void diff_buf_append(char *out, size_t cap, size_t *pos, const char *s, size_t len);
void diff_buf_printf(char *out, size_t cap, size_t *pos, const char *fmt, ...);
int  diff_split_lines_view(const char *data, size_t len,
                           const char ***out_ptrs, size_t **out_lens);
int  diff_compute_line_ops(const char **old_p, const size_t *old_l, int n_old,
                           const char **new_p, const size_t *new_l, int n_new,
                           diff_op **out_ops);

/* Shared git/glob helpers (glob.c) */
int tools_git_list_files(const char *subpath, char ***out_files, int *out_count);
int tools_match_glob_file(const char *pattern, const char *path);

/* Tool executors */
int exec_read_file(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);
int exec_write_file(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);
int exec_edit_file(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);
int exec_glob_files(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);
int exec_grep_files(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);
int exec_mem_checkpoint(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);
int exec_mem_read(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);
int exec_mem_grep(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);
int exec_rewind(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap);

#endif
