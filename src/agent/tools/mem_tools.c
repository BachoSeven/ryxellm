#include "tools_int.h"
#include "memtree.h"
#include <stdio.h>
#include <stdlib.h>

int exec_mem_checkpoint(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap) {
    return memtree_exec_checkpoint(ctx->memtree, tool_get_param(call, "name", ""),
                                   tool_get_param(call, "note", ""), out, cap);
}

int exec_mem_read(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap) {
    return memtree_exec_read(ctx->memtree,
                             tool_get_param(call, "path", "tree"),
                             atoi(tool_get_param(call, "start", "1")),
                             atoi(tool_get_param(call, "count", "2")),
                             tool_get_param(call, "parts", "user,answer"),
                             atoi(tool_get_param(call, "max_chars", "1200")),
                             atoi(tool_get_param(call, "char_offset", "0")),
                             out, cap);
}

int exec_mem_grep(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap) {
    return memtree_exec_grep(ctx->memtree,
                             tool_get_param(call, "pattern", ""),
                             tool_get_param(call, "scope", "all"),
                             tool_get_param(call, "parts", "user,answer,think"),
                             atoi(tool_get_param(call, "limit", "10")),
                             atoi(tool_get_param(call, "context_chars", "120")),
                             tools_parse_bool_param(tool_get_param(call, "ignore_case", "false")),
                             out, cap);
}

int exec_rewind(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap) {
    (void)ctx; (void)call;
    snprintf(out, cap, "error: rewind must be handled by the chat loop");
    return 1;
}
