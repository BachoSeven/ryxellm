#ifndef XELLM_HF_STORE_H
#define XELLM_HF_STORE_H

#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stddef.h>

#define HF_MAX_FILES 64
#define HF_REPO_LEN 192
#define HF_PATH_LEN 512

typedef struct {
    char repo[HF_REPO_LEN], commit[41], path[HF_PATH_LEN], sha256[65];
    uint64_t size;
    char blob[PATH_MAX], partial[PATH_MAX], snapshot[PATH_MAX], lock[PATH_MAX];
    atomic_uint_fast64_t downloaded;
    atomic_int state;
    char error[256];
} hf_transfer;

enum { HF_QUEUED, HF_WAITING, HF_REHASH, HF_ACTIVE, HF_RETRY, HF_VERIFY, HF_DONE };

int hf_cache_root(char *root, size_t capacity);
int hf_mkdir_parent(const char *path);
int hf_valid_path(const char *s);
int hf_valid_repo(const char *s);
int hf_hex(const char *s, size_t length);
int hf_prepare(hf_transfer *file, const char *root);
int hf_fetch(hf_transfer *file, uint64_t limit, const char *token, atomic_int *stop);
int hf_publish(hf_transfer *file);
#endif
