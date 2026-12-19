#ifndef XELLM_HF_CATALOG_H
#define XELLM_HF_CATALOG_H

#include <stdint.h>

typedef struct {
    const char *path;
    uint64_t size;
    const char *sha256;
} hf_file_spec;

typedef struct {
    const char *name;
    const hf_file_spec *files; /* NULL marks a disabled variant. */
    int count;
    /* An older, compatible set with the same paths and shard count. */
    const char *previous_commit;
    const hf_file_spec *previous_files;
} hf_variant;

typedef struct {
    const char *label;
    const char *flag;
    int required;
    hf_file_spec file;
} hf_extra;

typedef struct {
    const char *name;
    const char *repo;
    const char *commit;
    const hf_variant *variants; /* The first variant is recommended. */
    int n_variants;
    const hf_extra *extras;
    int n_extras;
} hf_model_entry;

extern const hf_model_entry hf_catalog[];
extern const int hf_catalog_count;

#endif
