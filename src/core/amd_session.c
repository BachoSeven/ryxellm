/* Engine, session and checkpoint steps for models that run entirely on the AMD backend (src/amd/backend.h). The state
 * lives in the backend; the session here keeps the position and the prefix hashes, as for every other model. */
#include "engine_int.h"
#include <stdlib.h>
#include <string.h>

#define AMD_BATCH 128      /* prompt tokens per pass */

static void report_load(void *arg, size_t done, size_t total) {
    const xellm_model *m = arg;
    if (m->load_progress) m->load_progress(m->load_progress_user, "gpu weights", done, total);
}

xellm_engine *xellm_amd_engine_create(const xellm_model *m, const xellm_engine_cfg *cfg) {
    char err[512] = "";
    xellm_engine *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->model = m; e->n_threads = 1; e->kernel = "amd igpu";
    e->max_batch = e->B_cap = cfg->max_batch > 0 ? cfg->max_batch : AMD_BATCH;
    e->amd = xellm_amd_open(&m->gguf, e->max_batch, report_load, (void *)m, err, sizeof err);
    if (!e->amd) { fprintf(stderr, "\nerror: %s\n", err); free(e); return NULL; }
    xellm_engine_refresh_kernel_desc(e);
    return e;
}

/* room for the hashes of the first `need` tokens */
static int reserve_hashes(xellm_session *s, int need) {
    if (s->prefix_hash && need <= s->cap) return 0;
    int cap = s->cap ? s->cap : 4096;
    while (cap < need) cap *= 2;
    uint64_t *h = realloc(s->prefix_hash, ((size_t)cap + 1) * sizeof *h);
    if (!h) return -1;
    s->prefix_hash = h; s->cap = cap;
    return 0;
}

xellm_session *xellm_amd_core_session_new(xellm_engine *e, int ctx) {
    xellm_session *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->engine = e; s->ctx = ctx; s->mtp_draft0_tok = -1; s->mtp_draft0_pos = -1;
    if (reserve_hashes(s, 1) || !(s->amd = xellm_amd_session_new(e->amd, ctx))) { xellm_session_free(s); return NULL; }
    s->prefix_hash[0] = FNV_BASIS;
    return s;
}

int xellm_amd_core_forward(xellm_session *s, const int32_t *tokens, int n, float *logits, int all_logits) {
    const int batch = s->engine->max_batch, layers = s->engine->model->cfg.n_layer;
    if (reserve_hashes(s, s->pos + n)) return -2;
    for (int off = 0; off < n; off += batch) {
        if (s->abort_flag && *s->abort_flag) return -3;
        const int cn = n - off < batch ? n - off : batch, last = off + cn == n;
        float *lg = !logits ? NULL : all_logits ? logits + (size_t)off * s->engine->model->cfg.n_vocab : last ? logits : NULL;
        if (xellm_amd_forward(s->amd, tokens + off, cn, lg, all_logits ? cn : 1)) return -2;
        for (int i = 0; i < cn; i++)
            s->prefix_hash[s->pos + i + 1] = (s->prefix_hash[s->pos + i] ^ (uint64_t)(tokens[off + i] + 1)) * FNV_PRIME;
        s->pos += cn;
        if (s->layer_cb) s->layer_cb(s->layer_cb_user, layers, layers);
    }
    return 0;
}

/* The saved state itself is a mark in the backend. A checkpoint only names a position, and stays valid if the mark is gone. */
xellm_ckpt *xellm_amd_ckpt_save(const xellm_session *s) {
    xellm_ckpt *k = calloc(1, sizeof *k);
    if (!k) return NULL;
    k->pos = s->pos; k->hash = s->prefix_hash[s->pos];
    xellm_amd_mark(s->amd);
    return k;
}

int xellm_amd_ckpt_restore(xellm_session *s, const xellm_ckpt *k) {
    if (!k || k->pos > s->pos || s->prefix_hash[k->pos] != k->hash || xellm_amd_rewind(s->amd, k->pos)) return -1;
    s->pos = k->pos;
    return 0;
}

/* there is no shortcut to a filled state here: reads n made-up tokens */
void xellm_amd_fake_fill(xellm_session *s, int n, uint32_t seed) {
    const int vocab = s->engine->model->cfg.n_vocab;
    if (n < 0 || n > s->ctx) return;
    xellm_session_reset(s);
    uint64_t r = 0x9e3779b97f4a7c15ull ^ seed; int32_t tok[256];
    for (int off = 0; off < n; off += 256) {
        const int c = n - off < 256 ? n - off : 256;
        for (int i = 0; i < c; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; tok[i] = (int32_t)(r % (uint64_t)vocab); }
        if (xellm_amd_core_forward(s, tok, c, NULL, 0)) return;
    }
}
