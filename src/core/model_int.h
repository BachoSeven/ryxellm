#ifndef XELLM_MODEL_INT_H
#define XELLM_MODEL_INT_H

#define _GNU_SOURCE
#include "model.h"
#include "model_spec.h"
#include "gpu.h"
#include "pool.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define ERR(...) do { snprintf(err, cap, __VA_ARGS__); return 1; } while (0)

typedef struct { qmat *qm; uint8_t *qs; uint16_t *d; uint32_t *fp16_b; int groups; } repack_entry;
typedef struct {
    repack_entry *ent;
    int n_ent, total_groups;
    pool *pool;
    size_t done_groups;
    int cb_busy;
    xellm_load_progress_fn cb;
    void *cb_user;
} repack_ctx;

typedef struct {
    qexps *qe;
} repack_expert_entry;

typedef struct {
    const repack_expert_entry *ent;
    int n_ent;
    int total_exps;
    pool *pool;
    _Atomic int next_task;
    _Atomic size_t done_exps;
    xellm_load_progress_fn cb;
    void *cb_user;
} repack_expert_ctx;

void xellm_evict_repacked_qmat(const gguf_file *g, const qmat *qm, const void *keep1);
void xellm_evict_repacked_qexps(const gguf_file *g, const qexps *qe);
void xellm_qmat_accum_bytes(const qmat *qm, size_t *qs_bytes, size_t *d_u16, size_t *f16_gb);
void xellm_repack_qmat_slice(const qmat *qm, int row0, int rows, uint8_t *qs, uint16_t *d, uint32_t *fp16_b);
void xellm_repack_job(void *c, int tid, int nt);
void xellm_qmat_plan_repack(qmat *qm, uint8_t **qs_p, uint16_t **d_p, uint32_t **f16_p, repack_entry *ent, int *n_ent, int *tot_grp);
int  xellm_qexps_rp_supported(int type);
void xellm_qexps_rp_strides(const qexps *qe, size_t *qs_stride_out, size_t *d_stride_out);
void xellm_repack_exp_one(const qexps *qe, int e_id);
void xellm_repack_exp_job(void *c, int tid, int nt);
void xellm_mtp_close(xellm_mtp *mtp);

static inline qmat mk(const gguf_file *g, int l, const char *suffix) {
    char nm[96]; snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix);
    const gguf_tensor *t = gguf_find_tensor(g, nm);
    qmat m = { t ? t->data : NULL, NULL, NULL, NULL, t ? (int)t->ne[0] : 0, t ? (int)t->ne[1] : 0, t ? t->type : GT_Q4_0, NULL, 0 };
    return m;
}
static inline const float *vec(const gguf_file *g, int l, const char *suffix) {
    char nm[96]; snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix);
    const gguf_tensor *t = gguf_find_tensor(g, nm);
    return t ? (const float *)t->data : NULL;
}
static inline qexps mk_exps(const gguf_file *g, int l, const char *suffix) {
    char nm[96]; snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix);
    const gguf_tensor *t = gguf_find_tensor(g, nm);
    qexps e = {0};
    if (t) {
        e.w = t->data;
        e.in = (int)t->ne[0];
        e.out = (int)t->ne[1];
        e.n_exp = (int)t->ne[2];
        e.type = t->type;
        e.expert_bytes = (size_t)e.out * gguf_row_bytes(e.type, e.in);
        size_t slen = strlen(suffix);
        if (slen > 7 && !strcmp(suffix + slen - 7, ".weight")) {
            char snm[96];
            snprintf(snm, sizeof snm, "blk.%d.%.*s.scale", l, (int)(slen - 7), suffix);
            const gguf_tensor *ts = gguf_find_tensor(g, snm);
            if (ts && ts->type == GT_F32) e.scale = (const float *)ts->data;
        }
    }
    return e;
}

#endif /* XELLM_MODEL_INT_H */
