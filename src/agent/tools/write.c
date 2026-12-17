#define _GNU_SOURCE
#include "tools_int.h"
#include <string.h>
#include <sys/stat.h>

int exec_write_file(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap) {
    (void)ctx;
    const char *path = tool_get_param(call, "path", "");
    if (!path || !*path) {
        snprintf(out, cap, "error: missing required parameter 'path'");
        return 1;
    }
    char norm[1024];
    if (workspace_path(path, norm, sizeof norm) != 0) {
        snprintf(out, cap, "error: path must be relative to the current directory and must not escape it or use symlinks");
        return 1;
    }
    const char *content = tool_get_param(call, "content", NULL);
    if (!content) {
        snprintf(out, cap, "error: missing required parameter 'content'");
        return 1;
    }

    xellm_vfs *vfs = tools_ctx_vfs(ctx);
    vfs_entry *existing = vfs_find(vfs, norm);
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
    if (vfs_set(vfs, norm, content, clen, existed, 0) != 0) {
        snprintf(out, cap, "error: out of memory while updating '%s'", norm);
        return 1;
    }
    int lines = vfs_count_buf_lines(content, clen);
    snprintf(out, cap, "ok: %s '%s' (%d lines, %zu bytes)",
             existed ? "wrote" : "created", norm, lines, clen);
    return 0;
}
