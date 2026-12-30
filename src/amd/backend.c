/* Loads the HIP engine, describes a GGUF file to it, and keeps what a session needs to go back to earlier positions. */
#define _GNU_SOURCE
#include "backend.h"
#include "qwen4.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* ---------- the library ---------- */
static const q4_api *load_api(char *err, size_t cap) {
    static const q4_api *api;
    if (api) return api;
    char path[4096]; const char *env = getenv("XELLM_AMD_LIB");
    if (env && *env) snprintf(path, sizeof path, "%s", env);
    else {
        ssize_t n = readlink("/proc/self/exe", path, sizeof path - 32);
        if (n < 0) n = 0;
        path[n] = 0;
        char *slash = strrchr(path, '/');
        strcpy(slash ? slash + 1 : path, "libxellm_amd.so");
    }
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) { snprintf(err, cap, "this model needs the AMD GPU backend: build it with `make AMD=1` (%s)", dlerror()); return NULL; }
    const q4_api *(*get)(void) = NULL;
    *(void **)&get = dlsym(lib, "q4_get_api");
    const q4_api *a = get ? get() : NULL;
    if (!a || a->version != Q4_API_VERSION) { snprintf(err, cap, "%s belongs to another version of xellm: run make again", path); dlclose(lib); return NULL; }
    return api = a;
}

/* ---------- GGUF -> q4_model ---------- */
enum { E = 2048, HD = 4 * E, LR = 256, FF = 512, NX = Q4_EXPERTS, S = 128, HV = 32, HK = 16, DI = HV * S, CC = (2 * HK + HV) * S,
       H = 16, HKV = 2, D = 256, IH = 4, ID = 128, PLE_ROW = 128, PLE_HEADS = 16 };

typedef struct { const gguf_file *g; char *err; size_t cap; int bad; } loader;      /* bad: err holds the first problem */

static void fail(loader *ld, const char *what, const char *name) {
    if (!ld->bad) snprintf(ld->err, ld->cap, "AMD backend: %s %s", what, name);
    ld->bad = 1;
}
static const gguf_tensor *get(loader *ld, const char *name, int64_t in, int64_t out) {
    const gguf_tensor *t = gguf_find_tensor(ld->g, name);
    if (!t || !t->data) { fail(ld, "missing tensor", name); return NULL; }
    const int64_t n1 = t->n_dims > 1 ? t->ne[1] : 1;
    if ((in && t->ne[0] != in) || (out && n1 != out)) { fail(ld, "unexpected shape of", name); return NULL; }
    return t;
}
static const float *vec(loader *ld, const char *base, const char *name, int64_t n0, int64_t n1) {
    char nm[96]; snprintf(nm, sizeof nm, "%s%s", base, name);
    const gguf_tensor *t = get(ld, nm, n0, n1);
    if (t && t->type != GT_F32) { fail(ld, "expected F32:", nm); return NULL; }
    return t ? t->data : NULL;
}
/* matrix, or stack of matrices, of one of the listed types (a bit per type - 60, bit 0 = Q8_0) */
#define TYPES(q8, p5, u27, t3, u81) ((q8) | (p5) << 4 | (u27) << 6 | (t3) << 7 | (u81) << 8)
enum { LINEAR = TYPES(1, 0, 1, 0, 0), EXPERT = TYPES(1, 1, 1, 1, 0) };
static q4_mat mat(loader *ld, const char *base, const char *name, int in, int out, int types) {
    char nm[96]; snprintf(nm, sizeof nm, "%s%s", base, name);
    const gguf_tensor *t = get(ld, nm, in, out);
    if (!t) return (q4_mat){ 0 };
    const int bit = t->type == GT_Q8_0 ? 0 : t->type >= GT_P5_1 && t->type <= GT_U81_1 ? t->type - 60 : 31;
    if (!((unsigned)types >> bit & 1)) { fail(ld, "unexpected type of", nm); return (q4_mat){ 0 }; }
    return (q4_mat){ t->data, in, out ? out : (int)t->ne[1], t->type };
}
static q4_mixer mixer(loader *ld, const char *base, const char *down, int rows) {
    return (q4_mixer){ vec(ld, base, "norm.weight", HD, 0), mat(ld, base, down, HD, rows, LINEAR), mat(ld, base, "up.weight", LR, HD, LINEAR) };
}
/* The 256 experts of a projection sit in one stack, or in a plain and a finer one; maps tell the place in each, or -1. */
static void experts(loader *ld, q4_mat *out, const char *base, const char *name, const char *map, int in, int rows) {
    char nm[96]; snprintf(nm, sizeof nm, "%s_shexp.weight", name);
    out[NX] = mat(ld, base, nm, in, rows, EXPERT);
    char full[2][96]; snprintf(full[0], sizeof full[0], "%s%s_exps.weight", base, name); snprintf(full[1], sizeof full[1], "%s%s_exps_hi.weight", base, name);
    const int two = gguf_find_tensor(ld->g, full[1]) != NULL;
    q4_mat stack[2] = { { 0 } }; const float *place[2] = { NULL, NULL }; int64_t count[2] = { 0, 0 };
    for (int k = 0; k <= two; k++) {
        const gguf_tensor *t = get(ld, full[k], in, rows);
        stack[k] = mat(ld, "", full[k], in, rows, EXPERT); count[k] = !t ? 0 : t->n_dims > 2 ? t->ne[2] : 1;
        if (two) { snprintf(nm, sizeof nm, "%s_%s.weight", map, k ? "hi" : "lo"); place[k] = vec(ld, base, nm, 1, NX); }
    }
    if (ld->bad) return;
    for (int i = 0; i < NX; i++) {
        const int k = two && place[1][i] >= 0; const float at = two ? place[k][i] : (float)i;
        if (!(at >= 0 && at < (float)count[k])) { fail(ld, "an expert has no weights:", full[0]); return; }
        out[i] = stack[k]; out[i].w = (const uint8_t *)stack[k].w + (size_t)at * (size_t)rows * gguf_row_bytes(stack[k].type, in);
    }
}
static void check_metadata(loader *ld) {
    static const struct { const char *key; uint32_t value; } want[] = {
        { "embedding_length", E }, { "hyper_connection.count", HD / E }, { "hyper_connection.low_rank", LR }, { "expert_count", NX }, { "expert_used_count", 8 },
        { "expert_feed_forward_length", FF }, { "attention.head_count", H }, { "attention.head_count_kv", HKV }, { "attention.key_length", D }, { "rope.dimension_count", 64 },
        { "ssm.group_count", HK }, { "ssm.time_step_rank", HV }, { "ssm.state_size", S }, { "ssm.conv_kernel", 4 }, { "attention.indexer.head_count", IH },
        { "attention.indexer.key_length", ID }, { "attention.indexer.top_k", 2048 }, { "ple.ngram_size", 3 }, { "ple.heads_per_ngram", PLE_HEADS / 2 }, { "ple.conv_kernel", 4 } };
    for (size_t i = 0; i < sizeof want / sizeof *want; i++) {
        char key[96]; uint32_t v = 0; snprintf(key, sizeof key, "qwen4exp.%s", want[i].key);
        if (!gguf_get_u32(ld->g, key, &v) || v != want[i].value) fail(ld, "not a Qwen4-35B-A3B file; unexpected", key);
    }
    uint32_t v = 0;
    if (!gguf_get_u32(ld->g, "prism.hadamard.version", &v) || v != 3) fail(ld, "unexpected", "prism.hadamard.version");
}
/* m->sign* point into signs */
static void load_signs(loader *ld, q4_model *m, int8_t signs[E + DI + LR + FF]) {
    int32_t widths[4], values[E + DI + LR + FF]; const int total = E + DI + LR + FF; int at = 0;
    if (gguf_get_i32_arr(ld->g, "prism.hadamard.sign_widths", widths, 4) != 4 || gguf_get_i32_arr(ld->g, "prism.hadamard.sign_values", values, total) != total) { fail(ld, "unexpected", "prism.hadamard signs"); return; }
    for (int i = 0; i < total; i++) { if (values[i] != 1 && values[i] != -1) fail(ld, "unexpected value in", "prism.hadamard.sign_values"); signs[i] = (int8_t)values[i]; }
    for (int i = 0; i < 4; i++) {
        const int w = widths[i]; const int8_t **to = w == LR ? &m->sign256 : w == FF ? &m->sign512 : w == E ? &m->sign2048 : w == DI ? &m->sign4096 : NULL;
        if (!to || *to) { fail(ld, "unexpected", "prism.hadamard.sign_widths"); return; }
        *to = signs + at; at += w;
    }
}
static void load_ngrams(loader *ld, q4_model *m) {
    const gguf_file *g = ld->g; int32_t layer = -1; uint32_t eos = 0; uint64_t size[PLE_HEADS], offset[PLE_HEADS]; char b[48];
    if (gguf_get_i32_arr(g, "qwen4exp.ple.layers", &layer, 1) != 1 || layer < 0 || layer >= m->n_layer || !gguf_get_u32(g, "qwen4exp.ple.eos_token_id", &eos) ||
        gguf_get_u64_arr(g, "qwen4exp.ple.layer_multipliers", m->ple_mult, 3) != 3 || gguf_get_u64_arr(g, "qwen4exp.ple.head_vocab_sizes", size, PLE_HEADS) != PLE_HEADS ||
        gguf_get_u64_arr(g, "qwen4exp.ple.head_offsets", offset, PLE_HEADS) != PLE_HEADS) { fail(ld, "bad metadata:", "qwen4exp.ple"); return; }
    m->ple_layer = layer; m->eos = (int)eos; snprintf(b, sizeof b, "blk.%d.ple_", layer);
    m->ple_key = mat(ld, b, "key.weight", E, HD, LINEAR); m->ple_value = mat(ld, b, "value.weight", E, E, LINEAR);
    m->ple_norm_key = vec(ld, b, "norm_key.weight", HD, 0); m->ple_norm_query = vec(ld, b, "norm_query.weight", HD, 0); m->ple_norm_conv = vec(ld, b, "norm_conv.weight", HD, 0);
    char nm[96]; snprintf(nm, sizeof nm, "%sconv1d.weight", b);
    const gguf_tensor *conv = get(ld, nm, 4, HD), *t = get(ld, "per_layer_token_embd.weight", PLE_ROW, 0);
    if (ld->bad) return;
    if (conv->type != GT_BF16) { fail(ld, "expected BF16:", nm); return; }
    if (t->type != GT_IQ4_NL) { fail(ld, "expected IQ4_NL:", t->name); return; }
    m->ple_conv = conv->data;
    for (int i = 0; i < PLE_HEADS; i++) {
        if (!size[i] || size[i] > (uint64_t)t->ne[1] || offset[i] > (uint64_t)t->ne[1] - size[i]) { fail(ld, "bad metadata:", "qwen4exp.ple head sizes"); return; }
        m->ple_vocab[i] = (int64_t)size[i]; m->ple_offset[i] = (int64_t)offset[i];
    }
    const gguf_shard *sh = &g->shards[t->shard]; m->table_fd = sh->fd; m->table_off = (uint64_t)((const uint8_t *)t->data - sh->map);
}
static void load_layer(loader *ld, q4_layer *L, int l) {
    char b[48], sub[64], nm[96]; snprintf(b, sizeof b, "blk.%d.", l);
    snprintf(sub, sizeof sub, "%shc_attn_", b); L->mix[0] = mixer(ld, sub, "down_inject.weight", LR + 4);
    snprintf(sub, sizeof sub, "%shc_ffn_", b);  L->mix[1] = mixer(ld, sub, "down_inject.weight", LR + 4);
    snprintf(nm, sizeof nm, "%sattn_q.weight", b); L->attn = gguf_find_tensor(ld->g, nm) != NULL;
    if (L->attn) {
        L->q = mat(ld, b, "attn_q.weight", E, 2 * H * D, LINEAR); L->k = mat(ld, b, "attn_k.weight", E, HKV * D, LINEAR); L->v = mat(ld, b, "attn_v.weight", E, HKV * D, LINEAR); L->o = mat(ld, b, "attn_output.weight", H * D, E, LINEAR);
        L->idx_q = mat(ld, b, "indexer.q_proj.weight", E, IH * ID, LINEAR); L->idx_k = mat(ld, b, "indexer.k_proj.weight", E, ID, LINEAR);
        L->qnorm = vec(ld, b, "attn_q_norm.weight", D, 0); L->knorm = vec(ld, b, "attn_k_norm.weight", D, 0); L->idx_qnorm = vec(ld, b, "indexer.q_norm.weight", ID, 0); L->idx_knorm = vec(ld, b, "indexer.k_norm.weight", ID, 0);
        if (L->k.type != L->q.type || L->v.type != L->q.type || L->idx_q.type != L->idx_k.type) fail(ld, "mixed types in", nm);      /* they are multiplied together */
    } else {
        L->qkvz = mat(ld, b, "attn_qkv_gate.weight", E, CC + DI, LINEAR); L->beta_alpha = mat(ld, b, "ssm_beta_alpha.weight", E, 2 * HV, LINEAR); L->out = mat(ld, b, "ssm_out.weight", DI, E, LINEAR);
        L->dt = vec(ld, b, "ssm_dt.bias", HV, 0); L->a = vec(ld, b, "ssm_a", HV, 0); L->onorm = vec(ld, b, "ssm_norm.weight", S, 0); L->conv = vec(ld, b, "ssm_conv1d.weight", 4, CC);
        if (L->qkvz.type != L->beta_alpha.type) fail(ld, "mixed types in", b);
    }
    snprintf(nm, sizeof nm, "%sffn_gate_inp.weight", b); const gguf_tensor *r = get(ld, nm, E, NX);
    if (r && r->type != GT_F16 && r->type != GT_F32) fail(ld, "expected F16 or F32:", nm);
    if (r) { L->router = r->data; L->router_f16 = r->type == GT_F16; }
    L->shared_gate = vec(ld, b, "ffn_gate_inp_shexp.weight", E, 0);
    experts(ld, L->gate, b, "ffn_gate", "ffn_gu_map", E, FF); experts(ld, L->up, b, "ffn_up", "ffn_gu_map", E, FF); experts(ld, L->down, b, "ffn_down", "ffn_down_map", FF, E);
}
static int load_model(const gguf_file *g, q4_model *m, int8_t *signs, char *err, size_t cap) {
    loader ld = { g, err, cap, 0 }; uint32_t blocks = 0, next = 0;
    check_metadata(&ld);
    if (!gguf_get_u32(g, "qwen4exp.block_count", &blocks)) blocks = 0;
    if (!gguf_get_u32(g, "qwen4exp.nextn_predict_layers", &next)) next = 0;
    if (next > 1 || blocks < 1 + next || blocks > Q4_MAX_LAYERS || blocks - next >= Q4_MAX_LAYERS) fail(&ld, "unexpected", "number of layers");
    if (!gguf_get_f32(g, "qwen4exp.rope.freq_base", &m->rope_base) || !gguf_get_f32(g, "qwen4exp.attention.layer_norm_rms_epsilon", &m->eps)) fail(&ld, "missing", "rope or norm metadata");
    if (ld.bad) return -1;
    m->n_layer = (int)(blocks - next); m->mtp = (int)next; m->map = g->shards[0].map; m->map_len = g->shards[0].size; m->map_fd = g->shards[0].fd;
    load_signs(&ld, m, signs); load_ngrams(&ld, m);
    m->embd = mat(&ld, "", "token_embd.weight", E, 0, TYPES(0, 0, 1, 0, 0)); m->n_vocab = m->embd.out;
    m->head_hi = mat(&ld, "", "output_hi.weight", E, 0, TYPES(0, 0, 0, 0, 1)); m->head_lo = mat(&ld, "", "output_lo.weight", E, 0, LINEAR);
    m->head_mix = mixer(&ld, "output_hc_", "down.weight", LR);
    const gguf_tensor *row = get(&ld, "output_inv_perm", m->n_vocab, 0);
    if (ld.bad) return -1;
    if (row->type != GT_I32 || m->head_hi.out + m->head_lo.out != m->n_vocab) { fail(&ld, "unexpected type or size of", "output_inv_perm"); return -1; }
    m->head_row = row->data;
    uint8_t *seen = calloc((size_t)m->n_vocab, 1);
    for (int i = 0; seen && i < m->n_vocab; i++) { const int32_t r = m->head_row[i]; if (r < 0 || r >= m->n_vocab || seen[r]++) { fail(&ld, "not a permutation:", "output_inv_perm"); break; } }
    if (!seen) fail(&ld, "out of", "memory");
    free(seen);
    for (int l = 0; l < m->n_layer + m->mtp && !ld.bad; l++) load_layer(&ld, &m->layer[l], l);
    if (m->mtp && !ld.bad) {
        char b[48], hc[64]; snprintf(b, sizeof b, "blk.%d.nextn.", m->n_layer); snprintf(hc, sizeof hc, "%shc_head_", b);
        m->mtp_proj = mat(&ld, b, "eh_proj.weight", 2 * E, E, LINEAR); m->mtp_enorm = vec(&ld, b, "enorm.weight", E, 0); m->mtp_hnorm = vec(&ld, b, "hnorm.weight", HD, 0); m->mtp_mix = mixer(&ld, hc, "down.weight", LR);
        if (!m->layer[m->n_layer].attn) fail(&ld, "unexpected kind of", "draft layer");
    }
    return ld.bad ? -1 : 0;
}
int xellm_amd_only(const gguf_file *g) {
    char arch[32] = "";
    return gguf_get_str(g, "general.architecture", arch, sizeof arch) && !strcmp(arch, "qwen4exp") && gguf_find_tensor(g, "output_inv_perm") != NULL;
}

/* ---------- engine ---------- */
enum { T_PROMPT, T_REPLY, T_DRAFT, T_MARK, T_REWIND, T_KINDS };
typedef struct { double s; long calls, tokens; } timer;
struct xellm_amd_engine { const q4_api *api; q4_engine *q; q4_model model; int8_t signs[E + DI + LR + FF]; int stats; char *usage; long preloaded; timer t[T_KINDS]; };
static double seconds(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }

/* MODEL.gguf.experts, next to the model: how often each expert was used, so that the next start loads those first. Only a
 * hint: a missing, foreign or read-only file changes nothing but speed. $XELLM_AMD_USAGE names another file, or 0 for none. */
#define USAGE_MAGIC 0x31585058u
static char *usage_path(const gguf_file *g) {
    const char *v = getenv("XELLM_AMD_USAGE"); char link[64], path[4096];
    if (v && *v) return strcmp(v, "0") ? strdup(v) : NULL;
    snprintf(link, sizeof link, "/proc/self/fd/%d", g->shards[0].fd);
    const ssize_t n = readlink(link, path, sizeof path - 16);
    if (n <= 0 || path[0] != '/') return NULL;
    strcpy(path + n, ".experts");
    return strdup(path);
}
static void load_usage(xellm_amd_engine *e) {
    const int n = e->api->usage(e->q, NULL, 0); uint32_t *hits = malloc(((size_t)n + 2) * sizeof *hits); FILE *f = fopen(e->usage, "rb");
    if (hits && f && fread(hits, sizeof *hits, (size_t)n + 2, f) == (size_t)n + 2 && fgetc(f) == EOF && hits[0] == USAGE_MAGIC && hits[1] == (uint32_t)n) e->api->usage(e->q, hits + 2, 1);
    if (f) fclose(f);
    free(hits);
}
static void save_usage(const xellm_amd_engine *e) {
    const int n = e->api->usage(e->q, NULL, 0); uint32_t *hits = malloc(((size_t)n + 2) * sizeof *hits); char tmp[4200]; uint64_t sum = 0;
    if (!hits) return;
    hits[0] = USAGE_MAGIC; hits[1] = (uint32_t)n; e->api->usage(e->q, hits + 2, 0);
    for (int i = 0; i < n; i++) sum += hits[i + 2];
    if (sum > 1u << 25) for (int i = 0; i < n; i++) hits[i + 2] /= 2;      /* about 90,000 tokens: older habits fade */
    snprintf(tmp, sizeof tmp, "%s.%ld", e->usage, (long)getpid());
    FILE *f = sum ? fopen(tmp, "wb") : NULL;
    if (f) { const int ok = fwrite(hits, sizeof *hits, (size_t)n + 2, f) == (size_t)n + 2; if (fclose(f) || !ok || rename(tmp, e->usage)) remove(tmp); }
    free(hits);
}
xellm_amd_engine *xellm_amd_open(const gguf_file *g, int max_batch, void (*progress)(void *, size_t, size_t), void *arg, char *err, size_t cap) {
    const q4_api *api = load_api(err, cap);
    if (!api) return NULL;
    xellm_amd_engine *e = calloc(1, sizeof *e);
    if (!e) { snprintf(err, cap, "out of memory"); return NULL; }
    e->api = api;
    if (load_model(g, &e->model, e->signs, err, cap) || !(e->q = api->open(&e->model, max_batch, -1, err, cap))) { free(e); return NULL; }
    const char *v = getenv("XELLM_AMD_STATS"); double s[2];
    if ((e->usage = usage_path(g))) load_usage(e);
    api->preload(e->q, progress, arg); e->stats = v && *v && strcmp(v, "0"); api->reads(e->q, &e->preloaded, &s[0], &s[1]);
    return e;
}
static void count(xellm_amd_engine *e, int kind, double since, int tokens) { timer *t = &e->t[kind]; t->s += seconds() - since; t->calls++; t->tokens += tokens; }
static void print_stats(const xellm_amd_engine *e) {
    static const char *name[T_KINDS] = { "prompt passes", "reply passes", "draft passes", "saved positions", "steps back" };
    long experts; double expert_s, ngram_s; e->api->reads(e->q, &experts, &expert_s, &ngram_s);
    for (int k = 0; k < T_KINDS; k++) if (e->t[k].calls)
        fprintf(stderr, "[amd] %-15s %5ld calls %6ld tokens %8.2f s %7.1f ms each\n", name[k], e->t[k].calls, e->t[k].tokens, e->t[k].s, e->t[k].s * 1e3 / (double)e->t[k].calls);
    fprintf(stderr, "[amd] in those: %ld experts read in %.2f s, n-gram rows in %.2f s\n", experts - e->preloaded, expert_s, ngram_s);
}
void xellm_amd_close(xellm_amd_engine *e) { if (e) { if (e->stats) print_stats(e); if (e->usage) save_usage(e); e->api->close(e->q); free(e->usage); free(e); } }

/* ---------- session ---------- */
#define MARKS 4
typedef struct { int pos; size_t cap; void *data; } mark;
struct xellm_amd_session {
    const q4_api *api; q4_engine *engine; q4_state *state; xellm_amd_engine *owner;
    int32_t *tok; int n, cap;                   /* all tokens so far */
    mark marks[MARKS]; int n_marks;             /* by position */
};

xellm_amd_session *xellm_amd_session_new(xellm_amd_engine *e, int ctx) {
    xellm_amd_session *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->api = e->api; s->engine = e->q; s->owner = e;
    if (!(s->state = s->api->state_new(e->q, ctx, 1))) { free(s); return NULL; }
    return s;
}
void xellm_amd_session_free(xellm_amd_session *s) {
    if (!s) return;
    s->api->state_free(s->state);
    for (int i = 0; i < MARKS; i++) free(s->marks[i].data);
    free(s->tok); free(s);
}
void xellm_amd_session_reset(xellm_amd_session *s) { s->api->state_reset(s->state); s->n = 0; s->n_marks = 0; }
size_t xellm_amd_session_bytes(const xellm_amd_session *s) { return s->api->state_bytes(s->state); }

int xellm_amd_forward(xellm_amd_session *s, const int32_t *tok, int n, float *logits, int n_logits) {
    if (s->n + n > s->cap) {
        int cap = s->cap ? s->cap : 4096; while (cap < s->n + n) cap *= 2;
        int32_t *t = realloc(s->tok, (size_t)cap * sizeof *t);
        if (!t) return -1;
        s->tok = t; s->cap = cap;
    }
    while (s->n_marks && s->marks[s->n_marks - 1].pos > s->n) s->n_marks--;      /* the text after them is being replaced */
    const double t = seconds();
    if (s->api->forward(s->engine, s->state, tok, n, logits, logits ? n_logits : 0)) return -1;
    count(s->owner, n > 8 ? T_PROMPT : T_REPLY, t, n);
    memmove(s->tok + s->n, tok, (size_t)n * sizeof *tok); s->n += n;
    return 0;
}
int xellm_amd_draft(xellm_amd_session *s, int32_t next, int k, float p_min, int32_t *out) {
    const double t = seconds(); const int got = s->api->draft(s->engine, s->state, next, k, p_min, out, NULL);
    count(s->owner, T_DRAFT, t, got > 0 ? got : 0); return got;
}

int xellm_amd_rewind(xellm_amd_session *s, int pos) {
    if (pos < 0 || pos > s->n) return -1;
    if (pos == s->n) return 0;
    const double t = seconds();
    if (s->api->rollback(s->state, pos) == 0) { count(s->owner, T_REWIND, t, s->n - pos); s->n = pos; return 0; }
    int from = 0;
    for (int i = s->n_marks; i--;) if (s->marks[i].pos <= pos && s->api->restore(s->state, s->marks[i].data) == 0) { from = s->marks[i].pos; break; }
    if (!from) s->api->state_reset(s->state);
    s->n = from;
    return pos > from ? xellm_amd_forward(s, s->tok + from, pos - from, NULL, 0) : 0;
}
void xellm_amd_mark(xellm_amd_session *s) {
    if (s->n < 1) return;
    while (s->n_marks && s->marks[s->n_marks - 1].pos > s->n) s->n_marks--;
    if (s->n_marks && s->marks[s->n_marks - 1].pos == s->n) return;
    if (s->n_marks == MARKS) {                  /* reuse the memory of the second one */
        const mark old = s->marks[1]; memmove(&s->marks[1], &s->marks[2], (MARKS - 2) * sizeof old);
        s->marks[--s->n_marks] = old;
    }
    const double t = seconds(); mark *m = &s->marks[s->n_marks]; const size_t need = s->api->save_bytes(s->state);
    if (need > m->cap) { free(m->data); s->api->reserve(s->engine, need); m->data = malloc(need); m->cap = m->data ? need : 0; }
    if (m->data && s->api->save(s->state, m->data) == 0) { m->pos = s->n; s->n_marks++; }
    count(s->owner, T_MARK, t, 0);
}
