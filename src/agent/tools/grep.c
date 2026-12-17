#define _GNU_SOURCE
#include "tools_int.h"
#include <fcntl.h>
#include <regex.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct {
    regex_t    *regex;
    const char *lit_pat;
    int         count, max_matches;
    char       *out;
    size_t      pos, cap;
    xellm_vfs    *vfs;
} grep_ctx;

static void grep_file(const char *path, grep_ctx *gc) {
    if (gc->count >= gc->max_matches) return;
    vfs_entry *ve = vfs_find(gc->vfs, path);
    FILE *f = NULL;
    if (ve) {
        if (ve->len == 0) return;
        f = fmemopen(ve->data, ve->len, "rb");
    } else {
        f = workspace_fopen(path, O_RDONLY);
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
    while (!tools_aborted() && (len = getline(&line, &lcap, f)) >= 0 && gc->count < gc->max_matches) {
        line_no++;
        while (len > 0 && (line[len - 1] == '\r' || line[len - 1] == '\n')) line[--len] = 0;
        int match = gc->regex ? (regexec(gc->regex, line, 0, NULL, 0) == 0)
                           : (strstr(line, gc->lit_pat) != NULL);
        if (match) {
            gc->count++;
            int n = snprintf(gc->out + gc->pos, gc->cap > gc->pos ? gc->cap - gc->pos : 0,
                             "%s:%d: %s\n", path, line_no, line);
            if (n > 0) gc->pos += (size_t)n;
            if (gc->pos >= gc->cap - 256) {
                gc->count = gc->max_matches;
                break;
            }
        }
    }
    free(line);
    fclose(f);
}

static void grep_walk(const char *path, grep_ctx *gc, int include_ignored) {
    if (gc->count >= gc->max_matches || tools_aborted()) return;
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISREG(st.st_mode)) {
        grep_file(path, gc);
    } else if (S_ISDIR(st.st_mode)) {
        DIR *d = workspace_opendir(path);
        if (!d) return;
        struct dirent *de;
        while (!tools_aborted() && (de = readdir(d)) != NULL && gc->count < gc->max_matches) {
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

int exec_grep_files(const xellm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap) {
    (void)ctx;
    const char *pattern = tool_get_param(call, "pattern", "");
    if (!pattern || !*pattern) {
        snprintf(out, cap, "error: missing required parameter 'pattern'");
        return 1;
    }
    const char *path = tool_get_param(call, "path", ".");
    if (!path || !*path) path = ".";
    char normalized[1024];
    if (workspace_path(path, normalized, sizeof normalized) != 0) {
        snprintf(out, cap, "error: path must be relative to the current directory and must not escape it or use symlinks");
        return 1;
    }
    path = normalized;
    int limit = atoi(tool_get_param(call, "limit", "15"));
    if (limit < 1) limit = 15;
    if (limit > 500) limit = 500;
    int include_ignored = tools_parse_bool_param(tool_get_param(call, "include_ignored", "false"));

    grep_ctx gc = { NULL, pattern, 0, limit, out, 0, cap, tools_ctx_vfs(ctx) };
    regex_t re;
    int is_re = (regcomp(&re, pattern, REG_EXTENDED | REG_NOSUB) == 0);
    gc.regex = is_re ? &re : NULL;

    int did_git = 0;
    if (!include_ignored) {
        char **files = NULL;
        int num_files = 0;
        if (tools_git_list_files(path, &files, &num_files) == 0) {
            did_git = 1;
            for (int i = 0; i < num_files && gc.count < gc.max_matches; i++) grep_file(files[i], &gc);
            for (int i = 0; i < num_files; i++) free(files[i]);
            free(files);
        }
    }

    if (!did_git && !tools_aborted()) grep_walk(path, &gc, include_ignored);

    int vfs_n = 0;
    vfs_entry *entries = vfs_entries(tools_ctx_vfs(ctx), &vfs_n);
    for (int i = 0; i < vfs_n && gc.count < gc.max_matches && !tools_aborted(); i++) {
        vfs_entry *ve = &entries[i];
        if (!ve->existed_on_disk && vfs_path_under_dir(ve->path, path)) {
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
