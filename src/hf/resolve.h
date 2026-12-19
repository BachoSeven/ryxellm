#ifndef XELLM_HF_RESOLVE_H
#define XELLM_HF_RESOLVE_H
#include "store.h"
#include "catalog.h"
#include <signal.h>

typedef struct {
    const char *commit;
    const hf_file_spec *files;
} hf_variant_source;

int hf_prepare_spec(hf_transfer *f, const char *root, const char *repo, const char *commit,
                    const hf_file_spec *spec);
hf_variant_source hf_select_source(const char *root, const hf_model_entry *model,
                                   const hf_variant *variant, const char *revision);
int hf_search(const char *query, const char *token, atomic_int *cancel, int *retry_after,
              char repos[20][HF_REPO_LEN], char error[256]);
int hf_list_quants(const char *repo, const char *token, volatile sig_atomic_t *stop,
                   char names[64][64], char error[256]);

enum hf_role { HF_MODEL, HF_VISION, HF_MTP, HF_DSPARK, HF_DRAFT };
typedef struct {
    const char *root, *token;
    volatile sig_atomic_t *stop;
    int offline, vision, mtp, dspark, explicit_vision;
    hf_transfer files[HF_MAX_FILES];
    enum hf_role roles[HF_MAX_FILES];
    int count, main_count;
    char job[PATH_MAX];
    char error[256];
} hf_plan;

typedef struct {
    const char *model, *projector, *draft, *revision, *file;
} hf_selection;

int hf_plan_resolve(hf_plan *plan, const hf_selection *selection);
int hf_plan_save(const hf_plan *plan);
int hf_resolve(hf_plan *plan, const char *repo_quant, const char *revision,
               const char *file, enum hf_role role);
#endif
