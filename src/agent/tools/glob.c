#define _GNU_SOURCE
#include "tools_int.h"
#include <fcntl.h>
#include <fnmatch.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

int tools_parse_bool_param(const char *val) {
    if (!val || !*val) return 0;
    return (!strcmp(val, "true") || !strcmp(val, "1") || !strcmp(val, "yes") || !strcmp(val, "on"));
}

/* Execute git ls-files to get all tracked + untracked non-ignored files. */
int tools_git_list_files(const char *subpath, char ***out_files, int *out_count) {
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

        char *argv[9];
        int argc = 0;
        argv[argc++] = "git";
        argv[argc++] = "--literal-pathspecs";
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

    int cap = 256, count = 0;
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

    if (aborted) kill(pid, SIGTERM);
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

int tools_match_glob_file(const char *pattern, const char *path) {
    if (fnmatch(pattern, path, FNM_PATHNAME) == 0) return 1;
    if (fnmatch(pattern, path, 0) == 0) return 1;
    const char *slash = strrchr(path, '/');
    const char *bname = slash ? slash + 1 : path;
    return fnmatch(pattern, bname, 0) == 0;
}

typedef struct {
    char **paths;
    int count, cap, max;
    int include_ignored;
} glob_walk_ctx;

static void recursive_walk(const char *dir_path, const char *pattern, glob_walk_ctx *ctx) {
    if (ctx->count >= ctx->max || tools_aborted()) return;
    DIR *d = workspace_opendir(dir_path);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && !tools_aborted()) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        if (!strcmp(de->d_name, ".git")) continue;
        if (!ctx->include_ignored && (!strcmp(de->d_name, "build") || !strcmp(de->d_name, "bin"))) continue;

        char sub[1024];
        if (!strcmp(dir_path, ".")) snprintf(sub, sizeof sub, "%s", de->d_name);
        else snprintf(sub, sizeof sub, "%s/%s", dir_path, de->d_name);

        struct stat st;
        if (lstat(sub, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            recursive_walk(sub, pattern, ctx);
        } else if (S_ISREG(st.st_mode)) {
            if (tools_match_glob_file(pattern, sub) && ctx->count < ctx->cap) {
                ctx->paths[ctx->count++] = strdup(sub);
                if (ctx->count >= ctx->max) break;
            }
        }
    }
    closedir(d);
}

int exec_glob_files(const lfm_tools_ctx *tctx, const tool_call *call, char *out, size_t cap) {
    (void)tctx;
    const char *pattern = tool_get_param(call, "pattern", "");
    if (!pattern || !*pattern) {
        snprintf(out, cap, "error: missing required parameter 'pattern'");
        return 1;
    }
    const char *base_dir = tool_get_param(call, "path", ".");
    if (!*base_dir) base_dir = ".";
    char normalized[1024];
    if (workspace_path(base_dir, normalized, sizeof normalized) != 0) {
        snprintf(out, cap, "error: path must be relative to the current directory and must not escape it or use symlinks");
        return 1;
    }
    base_dir = normalized;
    int limit = atoi(tool_get_param(call, "limit", "15"));
    if (limit < 1) limit = 15;
    if (limit > 500) limit = 500;
    int include_ignored = tools_parse_bool_param(tool_get_param(call, "include_ignored", "false"));

    glob_walk_ctx ctx = { calloc((size_t)limit, sizeof(char *)), 0, limit, limit, include_ignored };

    int did_git = 0;
    if (!include_ignored) {
        char **files = NULL;
        int num_files = 0;
        if (tools_git_list_files(base_dir, &files, &num_files) == 0) {
            did_git = 1;
            for (int i = 0; i < num_files && ctx.count < limit; i++) {
                if (tools_match_glob_file(pattern, files[i])) {
                    char norm_file[1024];
                    if (workspace_path(files[i], norm_file, sizeof norm_file) == 0)
                        ctx.paths[ctx.count++] = strdup(norm_file);
                }
            }
            for (int i = 0; i < num_files; i++) free(files[i]);
            free(files);
        }
    }

    if (!did_git && !tools_aborted()) recursive_walk(base_dir, pattern, &ctx);

    int vfs_n = 0;
    vfs_entry *entries = vfs_entries(tools_ctx_vfs(tctx), &vfs_n);
    for (int i = 0; i < vfs_n && ctx.count < limit && !tools_aborted(); i++) {
        vfs_entry *ve = &entries[i];
        if (!vfs_path_under_dir(ve->path, base_dir)) continue;
        if (!tools_match_glob_file(pattern, ve->path)) continue;
        int dup = 0;
        for (int j = 0; j < ctx.count; j++) {
            char n_existing[1024];
            if (vfs_norm_path(ctx.paths[j], n_existing, sizeof n_existing) != 0) continue;
            if (!strcmp(n_existing, ve->path)) { dup = 1; break; }
        }
        if (!dup) ctx.paths[ctx.count++] = strdup(ve->path);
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
