#define _GNU_SOURCE
#include "tools_int.h"
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static xellm_vfs g_default_vfs = { NULL, 0, 0 };

xellm_vfs *tools_vfs_default(void) {
    return &g_default_vfs;
}

xellm_vfs *tools_vfs_new(void) {
    return calloc(1, sizeof(xellm_vfs));
}

void tools_vfs_free(xellm_vfs *v) {
    if (!v) return;
    for (int i = 0; i < v->count; i++) {
        free(v->entries[i].path);
        free(v->entries[i].data);
    }
    free(v->entries);
    free(v);
}

vfs_entry *vfs_entries(xellm_vfs *v, int *out_count) {
    if (!v) v = &g_default_vfs;
    if (out_count) *out_count = v->count;
    return v->entries;
}

/* POSIX realpath requires existing components. Normalize the relative key
 * lexically, then walk directories with openat and O_NOFOLLOW. */
int vfs_norm_path(const char *path, char *out, size_t cap) {
    if (!path || !*path || *path == '/' || cap < 2) return -1;
    size_t pos = 0;
    for (const char *p = path; *p;) {
        while (*p == '/') p++;
        const char *start = p;
        while (*p && *p != '/') p++;
        size_t len = (size_t)(p - start);
        if (len == 0 || (len == 1 && *start == '.')) continue;
        if (len == 2 && !memcmp(start, "..", 2)) {
            if (!pos) return -1;
            while (pos && out[pos - 1] != '/') pos--;
            if (pos) pos--;
            continue;
        }
        if (pos + (pos != 0) + len >= cap) return -1;
        if (pos) out[pos++] = '/';
        memcpy(out + pos, start, len);
        pos += len;
    }
    if (!pos) out[pos++] = '.';
    out[pos] = '\0';
    return 0;
}

/* path is a normalized relative key. Return its parent's descriptor. */
static int workspace_parent(char *path, char **leaf, int create) {
    int fd = open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    char *part = path;
    for (char *slash; fd >= 0 && (slash = strchr(part, '/')); part = slash + 1) {
        *slash = '\0';
        if (create && mkdirat(fd, part, 0755) != 0 && errno != EEXIST) {
            int saved = errno;
            close(fd);
            errno = saved;
            return -1;
        }
        int next = openat(fd, part, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        int saved = errno;
        close(fd);
        errno = saved;
        fd = next;
    }
    *leaf = part;
    return fd;
}

int workspace_path(const char *path, char *norm, size_t cap) {
    if (vfs_norm_path(path, norm, cap) != 0) return -1;
    char copy[1024], *leaf;
    strcpy(copy, norm);
    int dir = workspace_parent(copy, &leaf, 0);
    if (dir < 0) return errno == ENOENT ? 0 : -1;
    struct stat st;
    int rc = fstatat(dir, leaf, &st, AT_SYMLINK_NOFOLLOW);
    int valid = rc == 0 ? (S_ISREG(st.st_mode) || S_ISDIR(st.st_mode)) : errno == ENOENT;
    close(dir);
    return valid ? 0 : -1;
}

int workspace_file_missing(const char *norm) {
    char copy[1024], *leaf;
    strcpy(copy, norm);
    int dir = workspace_parent(copy, &leaf, 0);
    int status = errno;
    if (dir >= 0) {
        struct stat st;
        status = fstatat(dir, leaf, &st, AT_SYMLINK_NOFOLLOW) == 0 ? EEXIST : errno;
        close(dir);
    }
    return status == ENOENT;
}

int workspace_open(const char *path, int flags, int create_parents) {
    char copy[1024], *leaf;
    if (vfs_norm_path(path, copy, sizeof copy) != 0) {
        errno = EINVAL;
        return -1;
    }
    int dir = workspace_parent(copy, &leaf, create_parents);
    if (dir < 0) return -1;
    int fd = openat(dir, leaf, flags | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0666);
    int saved = errno;
    close(dir);
    errno = saved;
    return fd;
}

FILE *workspace_fopen(const char *path, int flags) {
    int write = (flags & O_ACCMODE) == O_WRONLY;
    int fd = workspace_open(path, flags, write);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (write && ftruncate(fd, 0) != 0)) {
        close(fd);
        errno = EINVAL;
        return NULL;
    }
    FILE *f = fdopen(fd, write ? "wb" : "rb");
    if (!f) close(fd);
    return f;
}

DIR *workspace_opendir(const char *path) {
    int fd = workspace_open(path, O_RDONLY | O_DIRECTORY, 0);
    if (fd < 0) return NULL;
    DIR *dir = fdopendir(fd);
    if (!dir) close(fd);
    return dir;
}

vfs_entry *vfs_find(xellm_vfs *v, const char *path) {
    if (!v) v = &g_default_vfs;
    char norm[1024];
    if (vfs_norm_path(path, norm, sizeof norm) != 0) return NULL;
    for (int i = 0; i < v->count; i++) {
        if (!strcmp(v->entries[i].path, norm)) return &v->entries[i];
    }
    return NULL;
}

int vfs_set(xellm_vfs *v, const char *path, const char *data, size_t len, int existed_on_disk, int create_only) {
    if (!v) v = &g_default_vfs;
    char norm[1024];
    if (vfs_norm_path(path, norm, sizeof norm) != 0) return -1;
    int add_nl = (len > 0 && data && data[len - 1] != '\n');
    size_t final_len = len + (size_t)add_nl;
    char *copy = malloc(final_len + 1);
    if (!copy) return -1;
    if (len > 0 && data) memcpy(copy, data, len);
    if (add_nl) copy[len] = '\n';
    copy[final_len] = '\0';
    len = final_len;

    vfs_entry *existing = vfs_find(v, norm);
    if (existing) {
        free(existing->data);
        existing->data = copy;
        existing->len = len;
        return 0;
    }

    if (v->count >= v->cap) {
        int ncap = v->cap ? v->cap * 2 : 8;
        vfs_entry *next = realloc(v->entries, (size_t)ncap * sizeof(vfs_entry));
        if (!next) {
            free(copy);
            return -1;
        }
        v->entries = next;
        v->cap = ncap;
    }
    v->entries[v->count].path = strdup(norm);
    if (!v->entries[v->count].path) {
        free(copy);
        return -1;
    }
    v->entries[v->count].data = copy;
    v->entries[v->count].len = len;
    v->entries[v->count].existed_on_disk = existed_on_disk;
    v->entries[v->count].create_only = create_only;
    v->count++;
    return 0;
}

int vfs_count_buf_lines(const char *data, size_t len) {
    if (!data || len == 0) return 0;
    int lines = 0;
    for (size_t i = 0; i < len; i++) {
        if (data[i] == '\n') lines++;
    }
    if (data[len - 1] != '\n') lines++;
    return lines;
}

int vfs_read_disk_all(const char *path, char **out_data, size_t *out_len) {
    *out_data = NULL;
    *out_len = 0;
    FILE *f = workspace_fopen(path, O_RDONLY);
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

int vfs_path_under_dir(const char *vpath, const char *base_dir) {
    char nbase[1024];
    if (vfs_norm_path(base_dir, nbase, sizeof nbase) != 0) return 0;
    if (!strcmp(nbase, ".")) return vpath[0] != '/';
    if (!strcmp(vpath, nbase)) return 1;
    size_t blen = strlen(nbase);
    if (blen > 0 && nbase[blen - 1] == '/') {
        return strncmp(vpath, nbase, blen) == 0;
    }
    return strncmp(vpath, nbase, blen) == 0 && vpath[blen] == '/';
}

int vfs_write_entry_to_disk(vfs_entry *ve, char *err, size_t err_cap) {
    FILE *f = workspace_fopen(ve->path, O_WRONLY | O_CREAT | (ve->create_only ? O_EXCL : 0));
    if (!f) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "error: failed to write '%s': %s", ve->path, strerror(errno));
        }
        return -1;
    }
    size_t nw = (ve->len > 0) ? fwrite(ve->data, 1, ve->len, f) : 0;
    if (fclose(f) != 0 || nw != ve->len) {
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "error: short write for '%s'", ve->path);
        }
        return -1;
    }
    ve->create_only = 0;
    return 0;
}

int tools_vfs_count(void) {
    return g_default_vfs.count;
}

void tools_vfs_discard(void) {
    for (int i = 0; i < g_default_vfs.count; i++) {
        free(g_default_vfs.entries[i].path);
        free(g_default_vfs.entries[i].data);
    }
    free(g_default_vfs.entries);
    g_default_vfs.entries = NULL;
    g_default_vfs.count = 0;
    g_default_vfs.cap = 0;
}

int tools_vfs_summary(char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    if (g_default_vfs.count == 0) {
        snprintf(out, cap, "No pending writes.\n");
        return 0;
    }
    size_t pos = 0;
    for (int i = 0; i < g_default_vfs.count; i++) {
        vfs_entry *ve = &g_default_vfs.entries[i];
        int lines = vfs_count_buf_lines(ve->data, ve->len);
        int n = snprintf(out + pos, cap > pos ? cap - pos : 0,
                         "  [%s] %s (%d lines, %zu bytes)\n",
                         ve->existed_on_disk ? "M" : "A",
                         ve->path, lines, ve->len);
        if (n > 0) pos += (size_t)n;
        if (pos >= cap - 1) break;
    }
    return g_default_vfs.count;
}

int tools_vfs_apply(char *out, size_t cap) {
    if (g_default_vfs.count == 0) {
        if (out && cap > 0) snprintf(out, cap, "No pending writes to apply.\n");
        return 0;
    }
    size_t pos = 0;
    int applied = 0;
    for (int i = 0; i < g_default_vfs.count; i++) {
        vfs_entry *ve = &g_default_vfs.entries[i];
        if (vfs_write_entry_to_disk(ve, out, cap) != 0) return -1;
        applied++;
        if (out && cap > pos + 1) {
            int lines = vfs_count_buf_lines(ve->data, ve->len);
            int n = snprintf(out + pos, cap - pos, "applied: %s (%s, %d lines)\n",
                             ve->path, ve->existed_on_disk ? "modified" : "new", lines);
            if (n > 0) pos += (size_t)n;
        }
    }
    tools_vfs_discard();
    return applied;
}

int tools_vfs_read_orig(const char *path, char **out_data, size_t *out_len) {
    if (!path || !*path || !out_data) return -1;
    char norm[1024];
    if (workspace_path(path, norm, sizeof norm) != 0) return -1;
    return vfs_read_disk_all(norm, out_data, out_len);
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
    if (g_default_vfs.count <= 0) return 0;
    tools_vfs_diff_item *items = calloc((size_t)g_default_vfs.count, sizeof(*items));
    if (!items) return -1;
    for (int i = 0; i < g_default_vfs.count; i++) {
        vfs_entry *ve = &g_default_vfs.entries[i];
        items[i].path = strdup(ve->path ? ve->path : "");
        items[i].is_new = !ve->existed_on_disk;
        if (ve->existed_on_disk) {
            char *old_data = NULL;
            size_t old_len = 0;
            if (vfs_read_disk_all(ve->path, &old_data, &old_len) == 0 && old_data) {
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
    *out_count = g_default_vfs.count;
    return g_default_vfs.count;
}
