#define _GNU_SOURCE
#include "store.h"
#include "http.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#define FIT(dst, ...) (snprintf(dst, sizeof(dst), __VA_ARGS__) < (int)sizeof(dst))

int hf_valid_path(const char *s) {
    if (!s || !*s || *s == '.' || *s == '/') return 0;
    for (; *s; ++s) {
        if (*s == '/' && (!s[1] || s[1] == '/' || s[1] == '.')) return 0;
        if (!isalnum((unsigned char)*s) && !strchr("-_./", *s)) return 0;
    }
    return 1;
}

int hf_valid_repo(const char *s) {
    if (!hf_valid_path(s) || strlen(s) >= HF_REPO_LEN || strstr(s, "--")) return 0;
    const char *slash = strchr(s, '/');
    return slash && !strchr(slash + 1, '/');
}

int hf_hex(const char *s, size_t length) {
    return s && strlen(s) == length && strspn(s, "0123456789abcdef") == length;
}

int hf_cache_root(char *root, size_t cap) {
    const char *keys[] = {"HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME", "HOME"};
    const char *suffix[] = {"", "", "/hub", "/huggingface/hub", "/.cache/huggingface/hub"};
    for (int i = 0; i < 5; ++i) {
        const char *dir = getenv(keys[i]);
        if (!dir || !*dir) continue;
        if (snprintf(root, cap, "%s%s", dir, suffix[i]) >= (int)cap) return -1;
        char resolved[PATH_MAX];
        if (realpath(root, resolved)) {
            if (strlen(resolved) >= cap) return -1;
            strcpy(root, resolved);
        }
        return 0;
    }
    return -1;
}

int hf_mkdir_parent(const char *path) {
    char tmp[PATH_MAX];
    if (!FIT(tmp, "%s", path)) return -1;
    for (char *p = tmp + 1; *p; ++p) {
        if (*p != '/') continue;
        *p = 0;
        struct stat st;
        if (mkdir(tmp, 0700) && (errno != EEXIST || lstat(tmp, &st) || !S_ISDIR(st.st_mode))) return -1;
        *p = '/';
    }
    return 0;
}

static int complete(const char *path, uint64_t size) {
    struct stat st;
    return !stat(path, &st) && S_ISREG(st.st_mode) && (uint64_t)st.st_size == size;
}

int hf_prepare(hf_transfer *f, const char *root) {
    if (!hf_valid_repo(f->repo) || !hf_hex(f->commit, 40) || !hf_hex(f->sha256, 64) || !hf_valid_path(f->path) ||
        !f->size || f->size > (1ull << 44))
        return -1;
    const char *slash = strchr(f->repo, '/');
    char dir[HF_REPO_LEN + 16];
    if (!FIT(dir, "models--%.*s--%s", (int)(slash - f->repo), f->repo, slash + 1) ||
        !FIT(f->blob, "%s/%s/blobs/%s", root, dir, f->sha256) || !FIT(f->partial, "%s.xellm.part", f->blob) ||
        !FIT(f->lock, "%s/.locks/%s/%s.lock", root, dir, f->sha256) ||
        !FIT(f->snapshot, "%s/%s/snapshots/%s/%s", root, dir, f->commit, f->path))
        return -1;
    int cached = complete(f->blob, f->size) || complete(f->snapshot, f->size);
    struct stat st;
    uint64_t bytes = !lstat(f->partial, &st) && S_ISREG(st.st_mode) ? (uint64_t)st.st_size : 0;
    atomic_init(&f->downloaded, cached ? f->size : bytes);
    atomic_init(&f->state, cached ? HF_DONE : HF_QUEUED);
    return 0;
}

typedef struct {
    hf_transfer *file;
    int fd;
    atomic_int *stop;
    EVP_MD_CTX *digest;
    uint64_t start, end;
} stream;

static int cancelled(void *ctx) { return atomic_load(((stream *)ctx)->stop); }

static int accept_range(void *ctx, const xellm_hf_http_response *r) {
    stream *s = ctx;
    hf_transfer *f = s->file;
    if (r->status != 200 && r->status != 206) return 1;
    int valid = r->status == 200 ? !s->start && s->end == f->size
                                 : r->range_first == (int64_t)s->start && r->range_last == (int64_t)s->end - 1 &&
                                       r->range_total == (int64_t)f->size;
    if (!valid || (r->content_length >= 0 && (uint64_t)r->content_length != s->end - s->start)) {
        snprintf(f->error, sizeof f->error, "server did not honor the requested byte range");
        return -1;
    }
    return 0;
}

static int append_bytes(void *ctx, const void *data, size_t size) {
    stream *s = ctx;
    hf_transfer *f = s->file;
    if (size > s->end - atomic_load(&f->downloaded)) return -1;
    while (size) {
        ssize_t n = write(s->fd, data, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0 || !EVP_DigestUpdate(s->digest, data, (size_t)n)) {
            snprintf(f->error, sizeof f->error, "write failed: %s", strerror(errno));
            return -1;
        }
        atomic_fetch_add(&f->downloaded, n);
        data = (const char *)data + n;
        size -= n;
    }
    return 0;
}

static int receive(stream *s, const char *token) {
    hf_transfer *f = s->file;
    char url[1024], range[80], err[192] = "";
    if (!FIT(url, "/%s/resolve/%s/%s", f->repo, f->commit, f->path)) return -1;
    xellm_hf_http_request req = {.token = token,
                                 .ctx = s,
                                 .headers = accept_range,
                                 .body = append_bytes,
                                 .cancel = cancelled,
                                 .range = range};
    for (int attempt = 0; attempt < 4 && !cancelled(s); ++attempt) {
        s->start = atomic_load(&f->downloaded);
        if (s->start >= s->end) return 0;
        snprintf(range, sizeof range, "bytes=%" PRIu64 "-%" PRIu64, s->start, s->end - 1);
        atomic_store(&f->state, HF_ACTIVE);
        xellm_hf_http_response r = {0};
        int rc = xellm_hf_http_get(url, &req, &r, err, sizeof err);
        if (f->error[0] || cancelled(s)) return -1;
        if (!rc && atomic_load(&f->downloaded) == s->end) return 0;
        if (r.status && r.status != 200 && r.status != 206)
            snprintf(err, sizeof err, "HTTP %d%s", r.status,
                     r.status == 401 || r.status == 403 ? " (check HF_TOKEN and repository access)" : "");
        if (attempt == 3 || rc == XELLM_HF_HTTP_INVALID || rc == XELLM_HF_HTTP_CALLBACK ||
            (r.status >= 400 && r.status < 500 && r.status != 403 && r.status != 429 && r.status != 408))
            break;
        atomic_store(&f->state, HF_RETRY);
        int delay = r.retry_after > 0 ? r.retry_after : 1 << attempt;
        if (delay > 300) break;
        for (int i = 0; i < delay * 10 && !cancelled(s); ++i)
            usleep(100000);
    }
    snprintf(f->error, sizeof f->error, "%s", *err ? err : "incomplete download");
    return -1;
}

static int transfer(stream *s, const char *token) {
    hf_transfer *f = s->file;
    struct stat st;
    if (fstat(s->fd, &st) || !S_ISREG(st.st_mode) || st.st_nlink != 1 || (uint64_t)st.st_size > f->size) {
        snprintf(f->error, sizeof f->error, "invalid partial file");
        return -1;
    }
    atomic_store(&f->downloaded, st.st_size);
    if ((uint64_t)st.st_size >= s->end && s->end < f->size) return 0;
    atomic_store(&f->state, HF_REHASH);
    if (!EVP_DigestInit_ex(s->digest, EVP_sha256(), NULL)) return -1;
    unsigned char buf[131072];
    for (off_t left = st.st_size; left > 0;) {
        if (cancelled(s)) return -1;
        ssize_t n = read(s->fd, buf, sizeof buf);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0 || !EVP_DigestUpdate(s->digest, buf, (size_t)n)) return -1;
        left -= n;
    }
    if (receive(s, token) || fdatasync(s->fd)) return -1;
    if (s->end < f->size) return 0;
    atomic_store(&f->state, HF_VERIFY);
    unsigned char digest[EVP_MAX_MD_SIZE];
    char hex[65];
    if (!EVP_DigestFinal_ex(s->digest, digest, NULL)) return -1;
    for (int i = 0; i < 32; ++i)
        snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    if (strcmp(hex, f->sha256)) {
        char bad[PATH_MAX];
        if (FIT(bad, "%s.corrupt", f->partial)) rename(f->partial, bad);
        snprintf(f->error, sizeof f->error, "SHA-256 mismatch, partial rejected");
        return -1;
    }
    if (rename(f->partial, f->blob)) return -1;
    atomic_store(&f->state, HF_DONE);
    return 0;
}

int hf_fetch(hf_transfer *f, uint64_t limit, const char *token, atomic_int *stop) {
    if (atomic_load(&f->state) == HF_DONE) return 0;
    int rc = -1, lock = -1;
    stream s = {.file = f, .fd = -1, .stop = stop, .end = limit && limit < f->size ? limit : f->size};
    atomic_store(&f->state, HF_WAITING);
    if (hf_mkdir_parent(f->lock) || hf_mkdir_parent(f->blob)) goto done;
    lock = open(f->lock, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock < 0) goto done;
    while (flock(lock, LOCK_EX | LOCK_NB)) {
        if (errno != EWOULDBLOCK || atomic_load(stop)) goto done;
        usleep(100000);
    }
    if (complete(f->blob, f->size)) {
        atomic_store(&f->downloaded, f->size);
        atomic_store(&f->state, HF_DONE);
        rc = 0;
        goto done;
    }
    s.fd = open(f->partial, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (s.fd < 0 || !(s.digest = EVP_MD_CTX_new())) goto done;
    rc = transfer(&s, token);
    if (rc && atomic_load(stop)) fdatasync(s.fd);
done:
    if (rc && !*f->error) snprintf(f->error, sizeof f->error, "%s", errno ? strerror(errno) : "cache transfer failed");
    EVP_MD_CTX_free(s.digest);
    if (s.fd >= 0) close(s.fd);
    if (lock >= 0) close(lock);
    return rc;
}

int hf_publish(hf_transfer *f) {
    if (complete(f->snapshot, f->size)) return 0;
    if (!complete(f->blob, f->size) || hf_mkdir_parent(f->snapshot)) return -1;
    char target[PATH_MAX] = "../../";
    for (const char *c = f->path; *c; ++c)
        if (*c == '/') strcat(target, "../");
    strcat(target, "blobs/");
    strcat(target, f->sha256);
    return symlink(target, f->snapshot) && !complete(f->snapshot, f->size) ? -1 : 0;
}
