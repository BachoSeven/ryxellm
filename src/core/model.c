#define _GNU_SOURCE
#include "model.h"
#include "arch_profile.h"
#include "gpu.h"
#include "pool.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define ERR(...) do { snprintf(err, cap, __VA_ARGS__); return 1; } while (0)

static void evict_gguf_range(const gguf_file *g, const void *ptr, size_t nbytes) {
    const char *env = getenv("LFMX_EVICT_GGUF");
    if (env && *env == '0') return;
    if (!g || !ptr || nbytes < 65536) return;
    const uint8_t *p = (const uint8_t *)ptr;
    if (g->shards && g->n_shards > 0) {
        for (int s = 0; s < g->n_shards; s++) {
            const uint8_t *lo = g->shards[s].map;
            const uint8_t *hi = lo + g->shards[s].size;
            if (p >= lo && p <= hi && nbytes <= (size_t)(hi - p)) {
                uintptr_t a = ((uintptr_t)p + 4095u) & ~(uintptr_t)4095u;
                uintptr_t b = ((uintptr_t)(p + nbytes)) & ~(uintptr_t)4095u;
                if (b > a) madvise((void *)a, (size_t)(b - a), MADV_DONTNEED);
                return;
            }
        }
        return;
    }
    if (!g->map || !g->size) return;
    const uint8_t *map_lo = g->map, *map_hi = g->map + g->size;
    if (p < map_lo || p > map_hi || nbytes > (size_t)(map_hi - p)) return;
    uintptr_t a = ((uintptr_t)p + 4095u) & ~(uintptr_t)4095u;
    uintptr_t b = ((uintptr_t)(p + nbytes)) & ~(uintptr_t)4095u;
    if (b > a) madvise((void *)a, (size_t)(b - a), MADV_DONTNEED);
}

static void evict_repacked_qmat(const gguf_file *g, const qmat *qm, const void *keep1) {
    if (!qm || !qm->w || !qm->qs || !qm->d || qm->w == keep1) return;
    size_t nbytes = (size_t)qm->out * gguf_row_bytes(qm->type, qm->in);
    evict_gguf_range(g, qm->w, nbytes);
}

static void evict_repacked_qexps(const gguf_file *g, const qexps *qe) {
    if (!qe || !qe->w || !qe->rp_qs || !qe->rp_d) return;
    if (qe->type == GT_IQ4_NL) return;
    size_t nbytes = (size_t)qe->n_exp * qe->expert_bytes;
    evict_gguf_range(g, qe->w, nbytes);
}

static const gguf_tensor *find(const gguf_tensor *t, int n, const char *name) {
    for (int i = 0; i < n; i++) if (!strcmp(t[i].name, name)) return &t[i];
    return NULL;
}

/* looks up blk.<l>.<suffix> and checks type and shape (ne0, ne1; ne1 == 0 means 1-D) */
static const gguf_tensor *want(const gguf_tensor *t, int n, int l, const char *suffix, int type,
                               int64_t ne0, int64_t ne1, char *err, size_t cap) {
    char nm[96];
    if (l >= 0) snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix); else snprintf(nm, sizeof nm, "%s", suffix);
    const gguf_tensor *x = find(t, n, nm);
    if (!x) { snprintf(err, cap, "missing tensor %s", nm); return NULL; }
    int nd = ne1 ? 2 : 1;
    if (x->type != type || x->ne[0] != ne0 || (ne1 && x->ne[1] != ne1) || x->ne[2] != 1 || x->ne[3] != 1 ||
        x->n_dims != nd) {
        snprintf(err, cap, "tensor %s: expected %s [%lld%s%lld], got %s [%lld, %lld] (%d dims)", nm,
                 gguf_type_name(type), (long long)ne0, ne1 ? ", " : "", (long long)ne1, gguf_type_name(x->type),
                 (long long)x->ne[0], (long long)x->ne[1], x->n_dims);
        return NULL;
    }
    return x;
}

static int is_supported_linear_type(int type) {
    return type == GT_PTQ1_0 || type == GT_Q4_0 || type == GT_Q4_1 || type == GT_Q4_K || type == GT_Q5_K || type == GT_Q6_K || type == GT_Q8_0 || type == GT_IQ4_XS || type == GT_NVFP4 || type == GT_BF16;
}

static const gguf_tensor *want3d(const gguf_tensor *t, int n, int l, const char *suffix, int type,
                                 int64_t ne0, int64_t ne1, int64_t ne2, char *err, size_t cap) {
    char nm[96];
    if (l >= 0) snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix); else snprintf(nm, sizeof nm, "%s", suffix);
    const gguf_tensor *x = find(t, n, nm);
    if (!x) { snprintf(err, cap, "missing tensor %s", nm); return NULL; }
    if (x->type != type || x->ne[0] != ne0 || x->ne[1] != ne1 || x->ne[2] != ne2 || x->ne[3] != 1 ||
        x->n_dims != 3) {
        snprintf(err, cap, "tensor %s: expected %s [%lld, %lld, %lld], got %s [%lld, %lld, %lld] (%d dims)", nm,
                 gguf_type_name(type), (long long)ne0, (long long)ne1, (long long)ne2, gguf_type_name(x->type),
                 (long long)x->ne[0], (long long)x->ne[1], (long long)x->ne[2], x->n_dims);
        return NULL;
    }
    return x;
}

int lfm_plan_from_tensors(const gguf_tensor *t, int n, lfm_config *c, char *err, size_t cap) {
    memset(c, 0, sizeof *c);
    const gguf_tensor *emb = find(t, n, "token_embd.weight");
    if (!emb) ERR("missing tensor token_embd.weight");
    if (emb->type != GT_PTQ1_0 && emb->type != GT_Q4_0 && emb->type != GT_Q5_K && emb->type != GT_Q6_K && emb->type != GT_Q8_0)
        ERR("token_embd.weight must be PTQ1_0, Q4_0, Q5_K, Q6_K or Q8_0 (got %s)", gguf_type_name(emb->type));
    if (emb->n_dims != 2) ERR("token_embd.weight must be 2-D");
    c->n_embd = (int)emb->ne[0]; c->n_vocab = (int)emb->ne[1]; c->n_vocab_padded = c->n_vocab;
    if (c->n_embd % QK || c->n_embd <= 0 || c->n_vocab <= 0) ERR("bad embedding shape");

    const gguf_tensor *out_t = find(t, n, "output.weight");
    if (out_t) {
        if (out_t->type != GT_PTQ1_0 && out_t->type != GT_Q4_0 && out_t->type != GT_Q5_K && out_t->type != GT_Q6_K && out_t->type != GT_Q8_0)
            ERR("output.weight must be PTQ1_0, Q4_0, Q5_K, Q6_K or Q8_0 (got %s)", gguf_type_name(out_t->type));
        if (out_t->n_dims != 2 || out_t->ne[0] != c->n_embd || out_t->ne[1] != c->n_vocab)
            ERR("bad output.weight shape");
    }

    int L = 0; char nm[96];
    c->nextn_layer = -1;

    if (find(t, n, "token_embd_norm.weight") && find(t, n, "blk.0.ffn_gate_up_exps.weight")) {
        const int E = c->n_embd;
        for (;; L++) {
            snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", L);
            if (!find(t, n, nm)) break;
        }
        if (L == 0 || L > LFM_MAX_LAYERS) ERR("layer count %d out of range", L);
        c->n_phys_layer = L;
        c->n_layer = L;

        int l_start = -1, l_end = -1;
        for (int l = 0; l < L; l++) {
            snprintf(nm, sizeof nm, "blk.%d.loop_msg_query.weight", l);
            if (find(t, n, nm)) {
                if (l_start < 0) l_start = l;
                l_end = l + 1;
            }
        }
        if (l_start >= 0) {
            c->arch = ARCH_INKLING2_LOOP;
            c->loop_start = l_start;
            c->loop_end = l_end;
            c->loop_count = 3;
            snprintf(nm, sizeof nm, "blk.%d.loop_q_ctrl_down.weight", l_start);
            const gguf_tensor *cd = find(t, n, nm);
            c->loop_gate_rank = cd ? (int)cd->ne[1] : 64;
        } else {
            c->arch = ARCH_INKLING2;
        }
        c->ffn_act = LFM_ACT_SITU;
        c->embd_scale = 1.0f;
        c->eps = 1e-6f;
        c->n_ctx = 1048576;
        c->final_logit_softcap = 30.0f;
        c->situ_beta = 4.0f;
        c->situ_linear_beta = 25.0f;
        c->expert_weights_scale = 8.0f;
        c->attn_res_block_size = 6;
        c->log_scale_floor = 8192;
        c->log_scale_alpha = 0.1f;
        c->qk_clip = 22.627417f;
        c->rel_clip = 8.0f;

        if (!want(t, n, -1, "token_embd_norm.weight", GT_F32, E, 0, err, cap) ||
            !want(t, n, -1, "output_res_query.weight", GT_F32, E, 0, err, cap) ||
            !want(t, n, -1, "output_norm.weight", GT_F32, E, 0, err, cap)) return 1;

        const gguf_tensor *de0 = find(t, n, "blk.0.ffn_down_exps.weight");
        if (!de0 || de0->n_dims != 3) ERR("blk.0.ffn_down_exps.weight missing or not 3-D");
        c->n_ff_exp = (int)de0->ne[0];
        c->n_ff = c->n_ff_exp;
        c->n_expert = (int)de0->ne[2];
        c->n_expert_used = 8;
        if (c->n_ff_exp <= 0 || (c->n_ff_exp % QK) || c->n_expert <= 0) ERR("bad inkling2 expert dims");

        const gguf_tensor *kc0 = find(t, n, "blk.0.attn_k_conv.weight");
        const gguf_tensor *rb0 = find(t, n, "blk.0.attn_rel_bias.weight");
        if (!kc0 || kc0->n_dims != 2 || !rb0 || rb0->n_dims != 2) ERR("missing inkling2 conv/rel_bias on blk.0");
        c->conv_k = (int)kc0->ne[0];
        c->n_rel = (int)rb0->ne[0];
        c->n_rel_extent = (int)rb0->ne[1];
        const int K = c->conv_k, R = c->n_rel;

        for (int l = 0; l < L; l++) {
            c->kind[l] = L_ATTN;
            snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", l);
            int is_swa = find(t, n, nm) != NULL;
            c->window[l] = is_swa ? 1024 : 0;

            snprintf(nm, sizeof nm, "blk.%d.attn_q_clip.weight", l);
            const gguf_tensor *qc = find(t, n, nm);
            snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", l);
            const gguf_tensor *kt = find(t, n, nm);
            snprintf(nm, sizeof nm, "blk.%d.attn_rel_bias.weight", l);
            const gguf_tensor *rb = find(t, n, nm);
            if (!qc || qc->n_dims != 2 || !kt || kt->n_dims != 2 || !rb || rb->n_dims != 2)
                ERR("missing inkling2 attention tensors on layer %d", l);
            int D = (int)qc->ne[0], H = (int)qc->ne[1];
            int KV = D > 0 ? (int)(kt->ne[1] / D) : 0;
            if (D <= 0 || D > LFM_MAX_HEAD_DIM || (D % 2) || H <= 0 || KV <= 0 || (H % KV))
                ERR("bad inkling2 attention dims on layer %d", l);
            if (c->n_head == 0) c->n_head = H;
            else if (c->n_head != H) ERR("layer %d: inhomogeneous n_head (%d vs %d)", l, H, c->n_head);
            c->kv_head[l] = KV;
            c->head_dim_l[l] = D;
            if (D > c->head_dim) c->head_dim = D;
            if (KV > c->n_kv_head) c->n_kv_head = KV;
            if (!is_swa) c->n_rel_extent = (int)rb->ne[1];

            const char *anames[7] = {
                "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                "attn_gate.weight", "attn_sink_proj.weight", "attn_rel.weight"
            };
            int64_t ane0[7] = { E, E, E, (int64_t)H * D, E, E, E };
            int64_t ane1[7] = { (int64_t)H * D, (int64_t)KV * D, (int64_t)KV * D, E, (int64_t)H * D, H, (int64_t)R * H };
            for (int k = 0; k < 7; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", l, anames[k]);
                const gguf_tensor *wt = find(t, n, nm);
                int ty = (wt && is_supported_linear_type(wt->type)) ? wt->type : GT_Q8_0;
                if (!want(t, n, l, anames[k], ty, ane0[k], ane1[k], err, cap)) return 1;
            }
            if (!want(t, n, l, "attn_q_clip.weight", GT_F32, D, H, err, cap) ||
                !want(t, n, l, "attn_rel_bias.weight", GT_F32, R, rb->ne[1], err, cap) ||
                !want(t, n, l, "attn_rel_clip.weight", GT_F32, R, H, err, cap) ||
                !want(t, n, l, "attn_k_conv.weight", GT_F32, K, (int64_t)KV * D, err, cap) ||
                !want(t, n, l, "attn_v_conv.weight", GT_F32, K, (int64_t)KV * D, err, cap) ||
                !want(t, n, l, "attn_post_conv.weight", GT_F32, K, E, err, cap) ||
                !want(t, n, l, "ffn_post_conv.weight", GT_F32, K, E, err, cap)) return 1;

            if (is_swa) {
                if (!want(t, n, l, "attn_norm.weight", GT_F32, E, 0, err, cap)) return 1;
            } else {
                if (!want(t, n, l, "attn_q_inp_norm.weight", GT_F32, E, 0, err, cap) ||
                    !want(t, n, l, "attn_k_inp_norm.weight", GT_F32, E, 0, err, cap) ||
                    !want(t, n, l, "attn_v_inp_norm.weight", GT_F32, E, 0, err, cap)) return 1;
                const char *cproj[2] = { "attn_k_conv_proj.weight", "attn_v_conv_proj.weight" };
                for (int k = 0; k < 2; k++) {
                    snprintf(nm, sizeof nm, "blk.%d.%s", l, cproj[k]);
                    const gguf_tensor *wt = find(t, n, nm);
                    int ty = (wt && is_supported_linear_type(wt->type)) ? wt->type : GT_Q8_0;
                    if (!want(t, n, l, cproj[k], ty, E, (int64_t)K * KV, err, cap)) return 1;
                }
            }
            if (l > 0) {
                if (!want(t, n, l, "attn_res_query.weight", GT_F32, E, is_swa ? 0 : 3, err, cap)) return 1;
            }
            if (!want(t, n, l, "ffn_res_query.weight", GT_F32, E, 0, err, cap) ||
                !want(t, n, l, "ffn_norm.weight", GT_F32, E, 0, err, cap) ||
                !want(t, n, l, "ffn_gate_inp.weight", GT_F32, E, c->n_expert, err, cap)) return 1;
            snprintf(nm, sizeof nm, "blk.%d.exp_probs_b.bias", l);
            if (find(t, n, nm) && !want(t, n, l, "exp_probs_b.bias", GT_F32, c->n_expert, 0, err, cap)) return 1;

            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_up_exps.weight", l);
            const gguf_tensor *gu = find(t, n, nm);
            int gu_ty = (gu && (gu->type == GT_IQ4_NL || is_supported_linear_type(gu->type))) ? gu->type : GT_IQ4_NL;
            if (!want3d(t, n, l, "ffn_gate_up_exps.weight", gu_ty, E, 2LL * c->n_ff_exp, c->n_expert, err, cap)) return 1;

            snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", l);
            const gguf_tensor *dn = find(t, n, nm);
            int dn_ty = (dn && (dn->type == GT_IQ4_NL || is_supported_linear_type(dn->type))) ? dn->type : GT_IQ4_NL;
            if (!want3d(t, n, l, "ffn_down_exps.weight", dn_ty, c->n_ff_exp, E, c->n_expert, err, cap)) return 1;

            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_up_exps.scale", l);
            if (find(t, n, nm) && !want(t, n, l, "ffn_gate_up_exps.scale", GT_F32, c->n_expert, 0, err, cap)) return 1;
            snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.scale", l);
            if (find(t, n, nm) && !want(t, n, l, "ffn_down_exps.scale", GT_F32, c->n_expert, 0, err, cap)) return 1;

            if (c->arch == ARCH_INKLING2_LOOP && l >= c->loop_start && l < c->loop_end) {
                const int rank = c->loop_gate_rank;
                if (!want(t, n, l, "loop_msg_query.weight", GT_F32, E, 4, err, cap)) return 1;
                const char *dn_nm[4] = { "loop_q_ctrl_down.weight", "loop_k_ctrl_down.weight", "loop_v_ctrl_down.weight", "loop_ffn_ctrl_down.weight" };
                const char *gn_nm[4] = { "loop_q_ctrl_gain.weight", "loop_k_ctrl_gain.weight", "loop_v_ctrl_gain.weight", "loop_ffn_ctrl_gain.weight" };
                const char *fg_nm[4] = { "loop_q_ctrl_forget.weight", "loop_k_ctrl_forget.weight", "loop_v_ctrl_forget.weight", "loop_ffn_ctrl_forget.weight" };
                for (int k = 0; k < 4; k++) {
                    if (!want(t, n, l, dn_nm[k], GT_F32, 2LL * E, rank, err, cap) ||
                        !want(t, n, l, gn_nm[k], GT_F32, rank, E, err, cap) ||
                        !want(t, n, l, fg_nm[k], GT_F32, rank, E, err, cap)) return 1;
                }
            }
        }
        c->head_dim_swa = c->head_dim;
        return 0;
    }
    if (find(t, n, "output_hc_norm.weight") && find(t, n, "blk.0.hc_attn_norm.weight")) {
        const int E = c->n_embd;
        for (;; L++) {
            snprintf(nm, sizeof nm, "blk.%d.nextn.eh_proj.weight", L);
            if (find(t, n, nm)) { c->nextn_layer = L; break; }
            snprintf(nm, sizeof nm, "blk.%d.hc_attn_norm.weight", L);
            if (!find(t, n, nm)) break;
        }
        if (L == 0 || L > LFM_MAX_LAYERS) ERR("layer count %d out of range", L);
        c->n_layer = L;
        c->n_phys_layer = L;
        c->arch = ARCH_QWEN4EXP;
        c->ffn_act = LFM_ACT_SILU;
        c->attn_scale = 0.0f;
        c->embd_scale = 1.0f;
        c->gdn_sigmoid_gate = 1;
        c->rope_dim = 64;
        c->n_ctx = 1048576;
        c->eps = 1e-6f;
        c->rope_base = 10000000.0f;
        c->rope_base_swa = 10000.0f;
        c->ple_layer = -1;

        const gguf_tensor *hhn = find(t, n, "output_hc_norm.weight");
        if (!hhn || hhn->type != GT_F32 || hhn->ne[0] <= E || (hhn->ne[0] % E) != 0)
            ERR("bad output_hc_norm.weight");
        const int hc = (int)(hhn->ne[0] / E);
        const int hc_dim = hc * E;
        c->hc_count = hc;

        const gguf_tensor *hhd = find(t, n, "output_hc_down.weight");
        const gguf_tensor *hhu = find(t, n, "output_hc_up.weight");
        if (!hhd || hhd->n_dims != 2 || hhd->ne[0] != hc_dim || !is_supported_linear_type(hhd->type))
            ERR("bad output_hc_down.weight");
        c->hc_low_rank = (int)hhd->ne[1];
        if (c->hc_low_rank <= 0 || (c->hc_low_rank % QK)) ERR("bad hc_low_rank %d", c->hc_low_rank);
        if (!hhu || hhu->n_dims != 2 || hhu->ne[0] != c->hc_low_rank || hhu->ne[1] != hc_dim || !is_supported_linear_type(hhu->type))
            ERR("bad output_hc_up.weight");

        const gguf_tensor *de0 = find(t, n, "blk.0.ffn_down_exps.weight");
        if (!de0 || de0->n_dims != 3) ERR("blk.0.ffn_down_exps.weight missing or not 3-D");
        c->n_ff_exp = (int)de0->ne[0];
        c->n_ff = c->n_ff_exp;
        c->n_expert = (int)de0->ne[2];
        c->n_expert_used = 8;
        if (c->n_ff_exp <= 0 || (c->n_ff_exp % QK) || c->n_expert <= 0) ERR("bad qwen4exp expert dims");

        const gguf_tensor *sd0 = find(t, n, "blk.0.ffn_down_shexp.weight");
        if (!sd0 || sd0->n_dims != 2 || sd0->ne[1] != E) ERR("blk.0.ffn_down_shexp.weight missing or bad shape");
        c->n_ff_shared = (int)sd0->ne[0];
        if (c->n_ff_shared <= 0 || (c->n_ff_shared % QK)) ERR("bad qwen4exp shared expert dims");

        int first_attn = -1;
        for (int l = 0; l < L; l++) {
            snprintf(nm, sizeof nm, "blk.%d.ssm_conv1d.weight", l);
            int is_gdn = find(t, n, nm) != NULL;
            snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", l);
            int is_attn = find(t, n, nm) != NULL;
            if (is_gdn + is_attn != 1) ERR("layer %d must be either gdn or attention", l);
            c->kind[l] = is_gdn ? L_GDN : L_ATTN;
            if (is_attn && first_attn < 0) first_attn = l;
        }
        if (first_attn < 0) ERR("model has no attention layers");

        int max_d = 0, max_kv = 0;
        for (int l = 0; l < L; l++) {
            if (c->kind[l] != L_ATTN) continue;
            snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", l);
            const gguf_tensor *qn = find(t, n, nm);
            snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", l);
            const gguf_tensor *q = find(t, n, nm);
            snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", l);
            const gguf_tensor *k = find(t, n, nm);
            snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", l);
            const gguf_tensor *wo = find(t, n, nm);
            if (!qn || !q || !k || !wo) ERR("missing attention tensors on layer %d", l);
            int dl = (int)qn->ne[0];
            if (dl <= 0 || dl > LFM_MAX_HEAD_DIM || (dl % 2) || q->ne[1] % dl || k->ne[1] % dl)
                ERR("bad attention shapes on layer %d", l);
            if (q->ne[1] == 2 * wo->ne[0]) c->q_gate[l] = 1;
            else if (q->ne[1] != wo->ne[0]) ERR("bad attn_q/attn_output shape on layer %d", l);
            int hl = (int)(wo->ne[0] / dl);
            int kvl = (int)(k->ne[1] / dl);
            if (kvl < 1 || hl % kvl) ERR("layer %d: n_head %d not a multiple of n_kv_head %d", l, hl, kvl);
            if (c->n_head == 0) c->n_head = hl;
            else if (hl != c->n_head) ERR("layer %d: inhomogeneous n_head (%d vs %d)", l, hl, c->n_head);
            c->kv_head[l] = kvl;
            c->head_dim_l[l] = dl;
            if (dl > max_d) max_d = dl;
            if (kvl > max_kv) max_kv = kvl;

            snprintf(nm, sizeof nm, "blk.%d.indexer.q_proj.weight", l);
            const gguf_tensor *iq = find(t, n, nm);
            snprintf(nm, sizeof nm, "blk.%d.indexer.k_norm.weight", l);
            const gguf_tensor *ikn = find(t, n, nm);
            if (iq && ikn) {
                int idim = (int)ikn->ne[0];
                if (idim <= 0 || (iq->ne[1] % idim) != 0) ERR("bad indexer shapes on layer %d", l);
                c->indexer_head_dim = idim;
                c->indexer_n_head = (int)(iq->ne[1] / idim);
            }
        }
        c->head_dim = max_d;
        c->head_dim_swa = max_d;
        c->n_kv_head = max_kv;

        for (int l = 0; l < L; l++) {
            if (c->kind[l] != L_GDN) continue;
            const gguf_tensor *cv = find(t, n, (snprintf(nm, sizeof nm, "blk.%d.ssm_conv1d.weight", l), nm));
            const gguf_tensor *sa = find(t, n, (snprintf(nm, sizeof nm, "blk.%d.ssm_a", l), nm));
            const gguf_tensor *sn = find(t, n, (snprintf(nm, sizeof nm, "blk.%d.ssm_norm.weight", l), nm));
            if (!cv || !sa || !sn) ERR("missing ssm tensors on layer %d", l);
            c->conv_k = (int)cv->ne[0];
            c->ssm_conv_channels = (int)cv->ne[1];
            c->ssm_dt_rank = (int)sa->ne[0];
            c->ssm_d_state = (int)sn->ne[0];
            c->ssm_d_inner = c->ssm_dt_rank * c->ssm_d_state;
            int rem = c->ssm_conv_channels - c->ssm_d_inner;
            if (c->ssm_d_state <= 0 || rem <= 0 || (rem % (2 * c->ssm_d_state)))
                ERR("bad GDN shapes on layer %d", l);
            c->ssm_n_group = rem / (2 * c->ssm_d_state);
            break;
        }

        const int H = c->n_head, K = c->conv_k, FF_exp = c->n_ff_exp, FF_sh = c->n_ff_shared, NE = c->n_expert;
        for (int l = 0; l < L; l++) {
            if (!want(t, n, l, "hc_attn_norm.weight", GT_F32, hc_dim, 0, err, cap) ||
                !want(t, n, l, "hc_ffn_norm.weight",  GT_F32, hc_dim, 0, err, cap)) return 1;
            const char *hc_up[2] = { "hc_attn_up.weight", "hc_ffn_up.weight" };
            for (int k = 0; k < 2; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", l, hc_up[k]);
                const gguf_tensor *wt = find(t, n, nm);
                int ty = (wt && is_supported_linear_type(wt->type)) ? wt->type : GT_Q8_0;
                if (!want(t, n, l, hc_up[k], ty, c->hc_low_rank, hc_dim, err, cap)) return 1;
            }
            const char *hc_di[2] = { "hc_attn_down_inject.weight", "hc_ffn_down_inject.weight" };
            const char *hc_dn[2] = { "hc_attn_down.weight", "hc_ffn_down.weight" };
            const char *hc_ij[2] = { "hc_attn_inject.weight", "hc_ffn_inject.weight" };
            for (int k = 0; k < 2; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", l, hc_di[k]);
                const gguf_tensor *wdi = find(t, n, nm);
                if (wdi) {
                    int ty = is_supported_linear_type(wdi->type) ? wdi->type : GT_Q8_0;
                    if (!want(t, n, l, hc_di[k], ty, hc_dim, c->hc_low_rank + hc, err, cap)) return 1;
                } else {
                    snprintf(nm, sizeof nm, "blk.%d.%s", l, hc_dn[k]);
                    const gguf_tensor *wdn = find(t, n, nm);
                    snprintf(nm, sizeof nm, "blk.%d.%s", l, hc_ij[k]);
                    const gguf_tensor *wij = find(t, n, nm);
                    int tyd = (wdn && is_supported_linear_type(wdn->type)) ? wdn->type : GT_Q8_0;
                    int tyi = (wij && is_supported_linear_type(wij->type)) ? wij->type : GT_Q8_0;
                    if (!want(t, n, l, hc_dn[k], tyd, hc_dim, c->hc_low_rank, err, cap) ||
                        !want(t, n, l, hc_ij[k], tyi, hc_dim, hc, err, cap)) return 1;
                }
            }

            if (c->kind[l] == L_GDN) {
                const int S = c->ssm_d_state, Hv = c->ssm_dt_rank, DI = c->ssm_d_inner, CC = c->ssm_conv_channels;
                if (!want(t, n, l, "ssm_conv1d.weight", GT_F32, K, CC, err, cap) ||
                    !want(t, n, l, "ssm_dt.bias",       GT_F32, Hv, 0, err, cap) ||
                    !want(t, n, l, "ssm_a",             GT_F32, Hv, 0, err, cap) ||
                    !want(t, n, l, "ssm_norm.weight",   GT_F32, S,  0, err, cap)) return 1;
                snprintf(nm, sizeof nm, "blk.%d.ssm_beta_alpha.weight", l);
                const gguf_tensor *wba = find(t, n, nm);
                if (wba) {
                    int ty = is_supported_linear_type(wba->type) ? wba->type : GT_Q8_0;
                    if (!want(t, n, l, "ssm_beta_alpha.weight", ty, E, 2 * Hv, err, cap)) return 1;
                } else {
                    if (!want(t, n, l, "ssm_beta.weight",  GT_F32, E, Hv, err, cap) ||
                        !want(t, n, l, "ssm_alpha.weight", GT_F32, E, Hv, err, cap)) return 1;
                }
                snprintf(nm, sizeof nm, "blk.%d.attn_qkv_gate.weight", l);
                const gguf_tensor *wqg = find(t, n, nm);
                if (wqg) {
                    int ty = is_supported_linear_type(wqg->type) ? wqg->type : GT_Q5_K;
                    if (!want(t, n, l, "attn_qkv_gate.weight", ty, E, CC + DI, err, cap)) return 1;
                } else {
                    const char *gnames[2] = { "attn_qkv.weight", "attn_gate.weight" };
                    int64_t gne1[2] = { CC, DI };
                    for (int k = 0; k < 2; k++) {
                        snprintf(nm, sizeof nm, "blk.%d.%s", l, gnames[k]);
                        const gguf_tensor *wt = find(t, n, nm);
                        int ty = (wt && is_supported_linear_type(wt->type)) ? wt->type : GT_Q5_K;
                        if (!want(t, n, l, gnames[k], ty, E, gne1[k], err, cap)) return 1;
                    }
                }
                snprintf(nm, sizeof nm, "blk.%d.ssm_out.weight", l);
                const gguf_tensor *wo = find(t, n, nm);
                int tyo = (wo && is_supported_linear_type(wo->type)) ? wo->type : GT_Q8_0;
                if (!want(t, n, l, "ssm_out.weight", tyo, DI, E, err, cap)) return 1;
            } else {
                const int KV = c->kv_head[l], D = c->head_dim_l[l];
                const char *anames[4] = { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight" };
                int64_t ane0[4] = { E, E, E, (int64_t)H * D };
                int64_t ane1[4] = { c->q_gate[l] ? 2 * (int64_t)H * D : (int64_t)H * D,
                                    (int64_t)KV * D, (int64_t)KV * D, E };
                for (int k = 0; k < 4; k++) {
                    snprintf(nm, sizeof nm, "blk.%d.%s", l, anames[k]);
                    const gguf_tensor *wt = find(t, n, nm);
                    int ty = (wt && is_supported_linear_type(wt->type)) ? wt->type : GT_Q8_0;
                    if (!want(t, n, l, anames[k], ty, ane0[k], ane1[k], err, cap)) return 1;
                }
                if (!want(t, n, l, "attn_q_norm.weight", GT_F32, D, 0, err, cap) ||
                    !want(t, n, l, "attn_k_norm.weight", GT_F32, D, 0, err, cap)) return 1;
                if (c->indexer_head_dim > 0) {
                    const int ID = c->indexer_head_dim, IH = c->indexer_n_head;
                    snprintf(nm, sizeof nm, "blk.%d.indexer.q_proj.weight", l);
                    const gguf_tensor *iq = find(t, n, nm);
                    snprintf(nm, sizeof nm, "blk.%d.indexer.k_proj.weight", l);
                    const gguf_tensor *ik = find(t, n, nm);
                    int tyq = (iq && is_supported_linear_type(iq->type)) ? iq->type : GT_BF16;
                    int tyk = (ik && is_supported_linear_type(ik->type)) ? ik->type : GT_BF16;
                    if (!want(t, n, l, "indexer.q_proj.weight", tyq, E, IH * ID, err, cap) ||
                        !want(t, n, l, "indexer.k_proj.weight", tyk, E, ID, err, cap) ||
                        !want(t, n, l, "indexer.q_norm.weight", GT_F32, ID, 0, err, cap) ||
                        !want(t, n, l, "indexer.k_norm.weight", GT_F32, ID, 0, err, cap)) return 1;
                }
            }

            snprintf(nm, sizeof nm, "blk.%d.ple_key.weight", l);
            const gguf_tensor *pk = find(t, n, nm);
            if (pk) {
                c->ple_layer = l;
                int ple_in = (int)pk->ne[0];
                snprintf(nm, sizeof nm, "blk.%d.ple_value.weight", l);
                const gguf_tensor *pv = find(t, n, nm);
                snprintf(nm, sizeof nm, "blk.%d.ple_conv1d.weight", l);
                const gguf_tensor *pc = find(t, n, nm);
                int tyk = is_supported_linear_type(pk->type) ? pk->type : GT_BF16;
                int tyv = (pv && is_supported_linear_type(pv->type)) ? pv->type : GT_Q8_0;
                int tyc = (pc && (pc->type == GT_F16 || pc->type == GT_F32)) ? pc->type : GT_F16;
                if (!pc || pc->ne[0] <= 0) ERR("bad ple_conv1d.weight on layer %d", l);
                c->ple_conv_k = (int)pc->ne[0];
                if (!want(t, n, l, "ple_key.weight",        tyk, ple_in, hc_dim, err, cap) ||
                    !want(t, n, l, "ple_value.weight",      tyv, ple_in, E, err, cap) ||
                    !want(t, n, l, "ple_norm_key.weight",   GT_F32, hc_dim, 0, err, cap) ||
                    !want(t, n, l, "ple_norm_query.weight", GT_F32, hc_dim, 0, err, cap) ||
                    !want(t, n, l, "ple_norm_conv.weight",  GT_F32, hc_dim, 0, err, cap) ||
                    !want(t, n, l, "ple_conv1d.weight",     tyc, c->ple_conv_k, hc_dim, err, cap)) return 1;
                const gguf_tensor *pte = find(t, n, "per_layer_token_embd.weight");
                if (!pte || pte->n_dims != 2 || pte->type != GT_IQ4_NL || pte->ne[0] <= 0 || (ple_in % pte->ne[0]) != 0)
                    ERR("bad per_layer_token_embd.weight");
                c->ple_dim = (int)pte->ne[0];
                c->ple_n_heads = ple_in / c->ple_dim;
            }

            if (!want(t, n, l, "ffn_gate_inp.weight",       GT_F32, E, NE, err, cap) ||
                !want(t, n, l, "ffn_gate_inp_shexp.weight", GT_F32, E, 0,  err, cap)) return 1;
            const char *en[3] = { "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" };
            int64_t ene0[3] = { E, E, FF_exp }, ene1[3] = { FF_exp, FF_exp, E };
            for (int k = 0; k < 3; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", l, en[k]);
                const gguf_tensor *wt = find(t, n, nm);
                int ty = (wt && (wt->type == GT_IQ4_NL || is_supported_linear_type(wt->type))) ? wt->type : GT_IQ4_XS;
                if (!want3d(t, n, l, en[k], ty, ene0[k], ene1[k], NE, err, cap)) return 1;
            }
            const char *sn[3] = { "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight" };
            int64_t sne0[3] = { E, E, FF_sh }, sne1[3] = { FF_sh, FF_sh, E };
            for (int k = 0; k < 3; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", l, sn[k]);
                const gguf_tensor *wt = find(t, n, nm);
                int ty = (wt && is_supported_linear_type(wt->type)) ? wt->type : GT_Q8_0;
                if (!want(t, n, l, sn[k], ty, sne0[k], sne1[k], err, cap)) return 1;
            }
        }
        return 0;
    }
    for (;; L++) {
        snprintf(nm, sizeof nm, "blk.%d.nextn.eh_proj.weight", L);
        if (find(t, n, nm)) { c->nextn_layer = L; break; }
        snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", L);
        if (!find(t, n, nm)) break;
    }
    if (L == 0 || L > LFM_MAX_LAYERS) ERR("layer count %d out of range", L);
    c->n_layer = L;

    snprintf(nm, sizeof nm, "blk.0.ffn_gate.weight");
    const gguf_tensor *fg = find(t, n, nm);
    if (!fg || fg->n_dims != 2) ERR("blk.0.ffn_gate.weight missing or not 2-D");
    c->n_ff = (int)fg->ne[1];
    if (c->n_ff % QK) ERR("n_ff %d not a multiple of %d", c->n_ff, QK);

    const int E = c->n_embd, FF = c->n_ff;
    int first_attn = -1, n_conv_l = 0, n_gdn_l = 0;
    for (int l = 0; l < L; l++) {
        snprintf(nm, sizeof nm, "blk.%d.shortconv.in_proj.weight", l);
        int is_conv = find(t, n, nm) != NULL;
        snprintf(nm, sizeof nm, "blk.%d.ssm_out.weight", l);
        int is_gdn = find(t, n, nm) != NULL;
        snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", l);
        int is_attn = find(t, n, nm) != NULL;
        if (is_conv + is_gdn + is_attn != 1) ERR("layer %d must be exactly one of conv/gdn/attention", l);
        c->kind[l] = is_conv ? L_CONV : is_gdn ? L_GDN : L_ATTN;
        if (is_conv) n_conv_l++;
        if (is_gdn) n_gdn_l++;
        if (is_attn && first_attn < 0) first_attn = l;
    }
    if (first_attn < 0) ERR("model has no attention layers");

    const int is_qwen35 = (n_gdn_l > 0) ||
                          (n_conv_l == 0 &&
                           find(t, n, "blk.0.post_attention_norm.weight") != NULL &&
                           find(t, n, "blk.0.ffn_norm.weight") == NULL);
    const int is_gemma4 = (n_conv_l == 0) && !is_qwen35 &&
                          (find(t, n, "blk.0.layer_output_scale.weight") != NULL ||
                           find(t, n, (snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", first_attn), nm)) == NULL);
    if (is_qwen35) {
        c->arch = ARCH_QWEN35;
        c->ffn_act = LFM_ACT_SILU;
        c->attn_scale = 0.0f;
        c->embd_scale = 1.0f;
        c->rope_dim = 64;
    } else if (is_gemma4) {
        c->arch = ARCH_GEMMA4;
        c->ffn_act = LFM_ACT_GELU_TANH;
        c->attn_scale = 1.0f;
        c->embd_scale = sqrtf((float)E);
        c->v_norm = 1;
    } else {
        c->arch = ARCH_LFM2;
        c->embd_scale = 1.0f;
    }

    int max_d = 0, min_d = 0x7fffffff, max_kv = 0;
    for (int l = 0; l < L; l++) {
        if (c->kind[l] != L_ATTN) continue;
        snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", l);
        const gguf_tensor *qn = find(t, n, nm);
        if (!qn) ERR("missing %s", nm);
        int dl = (int)qn->ne[0];
        snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", l);
        const gguf_tensor *q = find(t, n, nm);
        snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", l);
        const gguf_tensor *k = find(t, n, nm);
        snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", l);
        const gguf_tensor *wo = find(t, n, nm);
        if (!q || !k || !wo || dl <= 0 || dl > LFM_MAX_HEAD_DIM || (dl % 2) || q->ne[1] % dl || k->ne[1] % dl)
            ERR("bad attention shapes on layer %d", l);
        if (q->ne[1] == 2 * wo->ne[0]) c->q_gate[l] = 1;
        else if (q->ne[1] != wo->ne[0]) ERR("bad attn_q/attn_output shape on layer %d", l);
        int hl = (int)(wo->ne[0] / dl);
        int kvl = (int)(k->ne[1] / dl);
        if (kvl < 1 || hl % kvl) ERR("layer %d: n_head %d not a multiple of n_kv_head %d", l, hl, kvl);
        if (c->n_head == 0) c->n_head = hl;
        else if (hl != c->n_head) ERR("layer %d: inhomogeneous n_head (%d vs %d)", l, hl, c->n_head);
        c->kv_head[l] = kvl;
        c->head_dim_l[l] = dl;
        if (dl > max_d) max_d = dl;
        if (dl < min_d) min_d = dl;
        if (kvl > max_kv) max_kv = kvl;
    }
    c->head_dim = max_d;
    c->head_dim_swa = min_d < max_d ? min_d : max_d;
    c->n_kv_head = max_kv;

    for (int l = 0; l < L; l++) {
        if (c->kind[l] == L_CONV) {
            const gguf_tensor *cv = find(t, n, (snprintf(nm, sizeof nm, "blk.%d.shortconv.conv.weight", l), nm));
            if (!cv) ERR("missing %s", nm);
            c->conv_k = (int)cv->ne[0];
            break;
        } else if (c->kind[l] == L_GDN) {
            const gguf_tensor *cv = find(t, n, (snprintf(nm, sizeof nm, "blk.%d.ssm_conv1d.weight", l), nm));
            const gguf_tensor *sa = find(t, n, (snprintf(nm, sizeof nm, "blk.%d.ssm_a", l), nm));
            const gguf_tensor *sn = find(t, n, (snprintf(nm, sizeof nm, "blk.%d.ssm_norm.weight", l), nm));
            if (!cv || !sa || !sn) ERR("missing ssm metadata tensors on layer %d", l);
            c->conv_k = (int)cv->ne[0];
            c->ssm_conv_channels = (int)cv->ne[1];
            c->ssm_dt_rank = (int)sa->ne[0];
            c->ssm_d_state = (int)sn->ne[0];
            c->ssm_d_inner = c->ssm_dt_rank * c->ssm_d_state;
            int rem = c->ssm_conv_channels - c->ssm_d_inner;
            if (c->ssm_d_state <= 0 || rem <= 0 || (rem % (2 * c->ssm_d_state)))
                ERR("bad GDN shapes on layer %d", l);
            c->ssm_n_group = rem / (2 * c->ssm_d_state);
            break;
        }
    }
    const int H = c->n_head, K = c->conv_k;
    if (!want(t, n, -1, "output_norm.weight", GT_F32, E, 0, err, cap)) return 1;
    const gguf_tensor *rf = find(t, n, "rope_freqs.weight");
    if (rf) {
        if (!want(t, n, -1, "rope_freqs.weight", GT_F32, c->head_dim / 2, 0, err, cap)) return 1;
        c->n_rope_freqs = (int)rf->ne[0];
    } else if (!is_gemma4 && !is_qwen35) {
        ERR("missing tensor rope_freqs.weight");
    }

    for (int l = 0; l < L; l++) {
        if (!want(t, n, l, "attn_norm.weight", GT_F32, E, 0, err, cap) ||
            !want(t, n, l, "post_attention_norm.weight", GT_F32, E, 0, err, cap)) return 1;
        if (!is_qwen35) {
            if (!want(t, n, l, "ffn_norm.weight", GT_F32, E, 0, err, cap) ||
                !want(t, n, l, "post_ffw_norm.weight", GT_F32, E, 0, err, cap)) return 1;
        }
        const char *lnames[3] = { "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight" };
        int64_t lne0[3] = { E, E, FF }, lne1[3] = { FF, FF, E };
        for (int k = 0; k < 3; k++) {
            snprintf(nm, sizeof nm, "blk.%d.%s", l, lnames[k]);
            const gguf_tensor *wt = find(t, n, nm);
            int ty = (wt && is_supported_linear_type(wt->type)) ? wt->type : GT_Q4_0;
            if (!want(t, n, l, lnames[k], ty, lne0[k], lne1[k], err, cap)) return 1;
        }
        if (c->kind[l] == L_CONV) {
            if (!want(t, n, l, "shortconv.conv.weight", GT_F32, K, E, err, cap)) return 1;
            const char *cnames[2] = { "shortconv.in_proj.weight", "shortconv.out_proj.weight" };
            int64_t cne1[2] = { 3 * (int64_t)E, E };
            for (int k = 0; k < 2; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", l, cnames[k]);
                const gguf_tensor *wt = find(t, n, nm);
                int ty = (wt && is_supported_linear_type(wt->type)) ? wt->type : GT_Q4_0;
                if (!want(t, n, l, cnames[k], ty, E, cne1[k], err, cap)) return 1;
            }
        } else if (c->kind[l] == L_GDN) {
            const int S = c->ssm_d_state, Hv = c->ssm_dt_rank, DI = c->ssm_d_inner, CC = c->ssm_conv_channels;
            const char *gate_names[] = { "ssm_alpha.weight", "ssm_beta.weight" };
            for (int k = 0; k < 2; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", l, gate_names[k]);
                const gguf_tensor *gate = find(t, n, nm);
                const int type = gate && is_qwen35 && gate->type == GT_Q8_0 ? GT_Q8_0 : GT_F32;
                if (!want(t, n, l, gate_names[k], type, E, Hv, err, cap)) return 1;
            }
            if (!want(t, n, l, "ssm_conv1d.weight", GT_F32, K, CC, err, cap) ||
                !want(t, n, l, "ssm_dt.bias",       GT_F32, Hv, 0, err, cap) ||
                !want(t, n, l, "ssm_a",             GT_F32, Hv, 0, err, cap) ||
                !want(t, n, l, "ssm_norm.weight",   GT_F32, S,  0, err, cap)) return 1;
            const char *gnames[3] = { "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight" };
            int64_t gne0[3] = { E, E, DI }, gne1[3] = { CC, DI, E };
            for (int k = 0; k < 3; k++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", l, gnames[k]);
                const gguf_tensor *wt = find(t, n, nm);
                int ty = (wt && is_supported_linear_type(wt->type)) ? wt->type : GT_Q4_0;
                if (!want(t, n, l, gnames[k], ty, gne0[k], gne1[k], err, cap)) return 1;
            }
        } else {
            const int KV = c->kv_head[l], D = c->head_dim_l[l];
            const char *anames[5] = { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight" };
            int64_t ane0[5] = { E, E, E, (int64_t)H * D, E };
            int64_t ane1[5] = { c->q_gate[l] ? 2 * (int64_t)H * D : (int64_t)H * D,
                                (int64_t)KV * D, (int64_t)KV * D, E, H };
            for (int k = 0; k < 5; k++) {
                if ((is_gemma4 || c->q_gate[l]) && k == 4) continue;
                snprintf(nm, sizeof nm, "blk.%d.%s", l, anames[k]);
                const gguf_tensor *wt = find(t, n, nm);
                if (is_gemma4 && k == 2 && !wt) continue; /* Gemma-4 k_eq_v: attn_v optional on global layers */
                int ty = (wt && is_supported_linear_type(wt->type)) ? wt->type : GT_Q4_0;
                if (!want(t, n, l, anames[k], ty, ane0[k], ane1[k], err, cap)) return 1;
            }
            if (!want(t, n, l, "attn_q_norm.weight", GT_F32, D, 0, err, cap) ||
                !want(t, n, l, "attn_k_norm.weight", GT_F32, D, 0, err, cap)) return 1;
            if (is_gemma4) {
                snprintf(nm, sizeof nm, "blk.%d.layer_output_scale.weight", l);
                if (find(t, n, nm) && !want(t, n, l, "layer_output_scale.weight", GT_F32, 1, 0, err, cap))
                    return 1;
            }
        }
    }
    /* Defaults for values that tensor shapes cannot tell us. */
    c->n_ctx = 128000;
    c->eps = (is_gemma4 || is_qwen35) ? 1e-6f : 1e-5f;
    c->rope_base = is_qwen35 ? 10000000.0f : 1000000.0f;
    c->rope_base_swa = 10000.0f;
    if (is_gemma4) {
        c->final_logit_softcap = 30.0f;
        for (int l = 0; l < L; l++)
            c->window[l] = (c->head_dim_l[l] < c->head_dim) ? 1024 : 0;
    } else if (!is_qwen35) {
        int a = 0;
        for (int l = 0; l < L; l++)
            if (c->kind[l] == L_ATTN) { c->window[l] = (a % 2 == 1) ? 256 : 0; a++; }
    }
    return 0;
}

void lfm_config_apply_metadata(lfm_config *c, const gguf_file *g) {
    char arch[64] = "";
    if (!gguf_get_str(g, "general.architecture", arch, sizeof arch)) return;
    if (!strcmp(arch, "gemma4")) {
        c->arch = ARCH_GEMMA4;
        c->ffn_act = LFM_ACT_GELU_TANH;
        c->attn_scale = 1.0f;
        c->embd_scale = sqrtf((float)c->n_embd);
        c->v_norm = 1;
    } else if (!strcmp(arch, "qwen35")) {
        c->arch = ARCH_QWEN35;
        c->ffn_act = LFM_ACT_SILU;
        c->attn_scale = 0.0f;
        c->embd_scale = 1.0f;
        c->v_norm = 0;
    } else if (!strcmp(arch, "qwen4exp")) {
        c->arch = ARCH_QWEN4EXP;
        c->ffn_act = LFM_ACT_SILU;
        c->attn_scale = 0.0f;
        c->embd_scale = 1.0f;
        c->v_norm = 0;
        c->gdn_sigmoid_gate = 1;
    } else if (!strcmp(arch, "inkling2") || !strcmp(arch, "inkling2_loop")) {
        c->arch = !strcmp(arch, "inkling2_loop") ? ARCH_INKLING2_LOOP : ARCH_INKLING2;
        c->ffn_act = LFM_ACT_SITU;
        c->attn_scale = 0.0f;
        c->embd_scale = 1.0f;
        c->v_norm = 0;
    }
    char key[160]; float f; uint32_t u = 256;
    snprintf(key, sizeof key, "%s.context_length", arch);
    if (gguf_get_u32(g, key, &u) && u > 0 && u <= (1u << 20)) { c->n_ctx = (int)u; c->ctx_from_meta = 1; }
    snprintf(key, sizeof key, "%s.attention.layer_norm_rms_epsilon", arch);
    if (gguf_get_f32(g, key, &f) && f > 0 && f < 1e-2f) { c->eps = f; c->eps_from_meta = 1; }
    snprintf(key, sizeof key, "%s.rope.freq_base", arch);
    if (gguf_get_f32(g, key, &f) && f > 1.0f) { c->rope_base = f; c->base_from_meta = 1; }
    snprintf(key, sizeof key, "%s.rope.freq_base_swa", arch);
    if (gguf_get_f32(g, key, &f) && f > 1.0f) { c->rope_base_swa = f; c->base_swa_from_meta = 1; }
    snprintf(key, sizeof key, "%s.attention.key_length", arch);
    if (gguf_get_u32(g, key, &u) && u > 0 && u <= LFM_MAX_HEAD_DIM) c->head_dim = (int)u;
    snprintf(key, sizeof key, "%s.attention.key_length_swa", arch);
    if (gguf_get_u32(g, key, &u) && u > 0 && u <= LFM_MAX_HEAD_DIM) c->head_dim_swa = (int)u;
    snprintf(key, sizeof key, "%s.rope.dimension_count", arch);
    if (gguf_get_u32(g, key, &u) && u > 0 && u <= LFM_MAX_HEAD_DIM) c->rope_dim = (int)u;
    if (c->arch == ARCH_QWEN35) {
        snprintf(key, sizeof key, "%s.rope.dimension_sections", arch);
        gguf_get_i32_arr(g, key, c->mrope_sections, 4);
    }
    snprintf(key, sizeof key, "%s.rope.dimension_count_swa", arch);
    if (gguf_get_u32(g, key, &u) && u > 0 && u <= LFM_MAX_HEAD_DIM) c->rope_dim_swa = (int)u;
    snprintf(key, sizeof key, "%s.final_logit_softcapping", arch);
    if (gguf_get_f32(g, key, &f) && f >= 0.0f) c->final_logit_softcap = f;

    uint32_t win = 256;
    snprintf(key, sizeof key, "%s.attention.sliding_window", arch);
    if (gguf_get_u32(g, key, &win) && win > 0 && win < (1u << 20)) {
        for (int l = 0; l < c->n_layer; l++) if (c->kind[l] == L_ATTN && c->window[l]) c->window[l] = (int)win;
        c->window_from_meta = 1;
    } else win = 256;

    snprintf(key, sizeof key, "%s.attention.sliding_window_pattern", arch);
    const gguf_kv *pat = gguf_find_kv(g, key);
    if (pat && pat->type == GV_ARR && pat->arr_n == (uint64_t)c->n_layer) {
        if (pat->arr_type == GV_BOOL || pat->arr_type == GV_U8 || pat->arr_type == GV_I8) {
            for (int l = 0; l < c->n_layer; l++)
                c->window[l] = (c->kind[l] == L_ATTN && pat->val[l]) ? (int)win : 0;
            c->swa_pattern_from_meta = 1;
        } else {
            int32_t tmp_pat[LFM_MAX_LAYERS];
            if (gguf_get_i32_arr(g, key, tmp_pat, c->n_layer) == c->n_layer) {
                for (int l = 0; l < c->n_layer; l++)
                    c->window[l] = (c->kind[l] == L_ATTN && tmp_pat[l]) ? (int)win : 0;
                c->swa_pattern_from_meta = 1;
            }
        }
    }
    snprintf(key, sizeof key, "%s.attention.head_count_kv", arch);
    int32_t tmp_kv[LFM_MAX_LAYERS];
    if (gguf_get_i32_arr(g, key, tmp_kv, c->n_layer) == c->n_layer) {
        for (int l = 0; l < c->n_layer; l++)
            if (tmp_kv[l] > 0) c->kv_head[l] = tmp_kv[l];
    }
    snprintf(key, sizeof key, "%s.ssm.conv_kernel", arch);
    if (gguf_get_u32(g, key, &u) && u > 1 && u <= 16) c->conv_k = (int)u;
    snprintf(key, sizeof key, "%s.ssm.state_size", arch);
    if (gguf_get_u32(g, key, &u) && u > 0) c->ssm_d_state = (int)u;
    snprintf(key, sizeof key, "%s.ssm.group_count", arch);
    if (gguf_get_u32(g, key, &u) && u > 0) c->ssm_n_group = (int)u;
    snprintf(key, sizeof key, "%s.ssm.time_step_rank", arch);
    if (gguf_get_u32(g, key, &u) && u > 0) c->ssm_dt_rank = (int)u;
    snprintf(key, sizeof key, "%s.ssm.inner_size", arch);
    if (gguf_get_u32(g, key, &u) && u > 0) c->ssm_d_inner = (int)u;

    if (c->arch == ARCH_QWEN4EXP) {
        snprintf(key, sizeof key, "%s.expert_count", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->n_expert = (int)u;
        snprintf(key, sizeof key, "%s.expert_used_count", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->n_expert_used = (int)u;
        snprintf(key, sizeof key, "%s.expert_feed_forward_length", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) { c->n_ff_exp = (int)u; c->n_ff = (int)u; }
        snprintf(key, sizeof key, "%s.expert_shared_feed_forward_length", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->n_ff_shared = (int)u;
        snprintf(key, sizeof key, "%s.hyper_connection.count", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->hc_count = (int)u;
        snprintf(key, sizeof key, "%s.hyper_connection.low_rank", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->hc_low_rank = (int)u;
        snprintf(key, sizeof key, "%s.attention.indexer.head_count", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->indexer_n_head = (int)u;
        snprintf(key, sizeof key, "%s.attention.indexer.key_length", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->indexer_head_dim = (int)u;
        snprintf(key, sizeof key, "%s.attention.indexer.top_k", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->indexer_top_k = (int)u;
        snprintf(key, sizeof key, "%s.attention.compress_ratios", arch);
        int32_t cr[LFM_MAX_LAYERS];
        int ncr = gguf_get_i32_arr(g, key, cr, c->n_layer);
        for (int l = 0; l < ncr && l < c->n_layer; l++) {
            if (cr[l] > 0) { c->indexer_kpool = cr[l]; break; }
        }
        int32_t pl[4];
        snprintf(key, sizeof key, "%s.ple.layers", arch);
        if (gguf_get_i32_arr(g, key, pl, 4) >= 1) c->ple_layer = pl[0];
        snprintf(key, sizeof key, "%s.ple.ngram_size", arch);
        if (gguf_get_u32(g, key, &u) && u >= 2 && u <= LFM_MAX_PLE_NGRAM) c->ple_ngram_size = (int)u;
        snprintf(key, sizeof key, "%s.ple.heads_per_ngram", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->ple_heads_per_ngram = (int)u;
        snprintf(key, sizeof key, "%s.ple.conv_kernel", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->ple_conv_k = (int)u;
        snprintf(key, sizeof key, "%s.ple.eos_token_id", arch);
        if (gguf_get_u32(g, key, &u)) c->ple_eos_id = (int32_t)u;
        snprintf(key, sizeof key, "%s.ple.image_token_id", arch);
        if (gguf_get_u32(g, key, &u)) c->ple_image_id = (int32_t)u;
        snprintf(key, sizeof key, "%s.embedding_length_per_layer_input", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->ple_dim = (int)u;
        if (c->ple_ngram_size >= 2 && c->ple_heads_per_ngram > 0)
            c->ple_n_heads = (c->ple_ngram_size - 1) * c->ple_heads_per_ngram;
        snprintf(key, sizeof key, "%s.ple.layer_multipliers", arch);
        gguf_get_u64_arr(g, key, c->ple_multipliers, LFM_MAX_PLE_NGRAM);
        uint64_t u64tmp[LFM_MAX_PLE_HEADS];
        snprintf(key, sizeof key, "%s.ple.head_offsets", arch);
        int nho = gguf_get_u64_arr(g, key, u64tmp, LFM_MAX_PLE_HEADS);
        for (int h = 0; h < nho && h < LFM_MAX_PLE_HEADS; h++) c->ple_head_offsets[h] = (uint32_t)u64tmp[h];
        snprintf(key, sizeof key, "%s.ple.head_vocab_sizes", arch);
        int nhv = gguf_get_u64_arr(g, key, u64tmp, LFM_MAX_PLE_HEADS);
        for (int h = 0; h < nhv && h < LFM_MAX_PLE_HEADS; h++) c->ple_head_vocab_sizes[h] = (uint32_t)u64tmp[h];
    }
    if (c->arch == ARCH_INKLING2 || c->arch == ARCH_INKLING2_LOOP) {
        snprintf(key, sizeof key, "%s.vocab_size", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->n_vocab_padded = (int)u;
        snprintf(key, sizeof key, "%s.vocab_size_unpadded", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->n_vocab = (int)u;
        snprintf(key, sizeof key, "%s.expert_count", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->n_expert = (int)u;
        snprintf(key, sizeof key, "%s.expert_used_count", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->n_expert_used = (int)u;
        snprintf(key, sizeof key, "%s.expert_feed_forward_length", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) { c->n_ff_exp = (int)u; c->n_ff = (int)u; }
        snprintf(key, sizeof key, "%s.expert_weights_scale", arch);
        if (gguf_get_f32(g, key, &f) && f > 0.0f) c->expert_weights_scale = f;
        snprintf(key, sizeof key, "%s.activation.situ_beta", arch);
        if (gguf_get_f32(g, key, &f) && f > 0.0f) c->situ_beta = f;
        snprintf(key, sizeof key, "%s.activation.situ_linear_beta", arch);
        if (gguf_get_f32(g, key, &f) && f > 0.0f) c->situ_linear_beta = f;
        snprintf(key, sizeof key, "%s.attn_res.block_size", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->attn_res_block_size = (int)u;
        snprintf(key, sizeof key, "%s.shortconv.l_cache", arch);
        if (gguf_get_u32(g, key, &u) && u > 1) c->conv_k = (int)u;
        snprintf(key, sizeof key, "%s.attention.relative_length", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->n_rel = (int)u;
        snprintf(key, sizeof key, "%s.attention.relative_extent", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->n_rel_extent = (int)u;
        snprintf(key, sizeof key, "%s.attention.qk_clip", arch);
        if (gguf_get_f32(g, key, &f) && f > 0.0f) c->qk_clip = f;
        snprintf(key, sizeof key, "%s.attention.relative_clip", arch);
        if (gguf_get_f32(g, key, &f) && f > 0.0f) c->rel_clip = f;
        snprintf(key, sizeof key, "%s.attention.log_scale_floor", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->log_scale_floor = (int)u;
        snprintf(key, sizeof key, "%s.attention.log_scale_alpha", arch);
        if (gguf_get_f32(g, key, &f) && f >= 0.0f) c->log_scale_alpha = f;
        snprintf(key, sizeof key, "%s.attention.head_count", arch);
        if (gguf_get_u32(g, key, &u) && u > 0) c->n_head = (int)u;
        else if (gguf_get_i32_arr(g, key, tmp_kv, c->n_layer) > 0 && tmp_kv[0] > 0) c->n_head = tmp_kv[0];
        if (c->arch == ARCH_INKLING2_LOOP) {
            snprintf(key, sizeof key, "%s.loop.start", arch);
            if (gguf_get_u32(g, key, &u)) c->loop_start = (int)u;
            snprintf(key, sizeof key, "%s.loop.end", arch);
            if (gguf_get_u32(g, key, &u)) c->loop_end = (int)u;
            snprintf(key, sizeof key, "%s.loop.count", arch);
            if (gguf_get_u32(g, key, &u)) c->loop_count = (int)u;
            snprintf(key, sizeof key, "%s.loop.gate_rank", arch);
            if (gguf_get_u32(g, key, &u)) c->loop_gate_rank = (int)u;
            int vb = 0;
            snprintf(key, sizeof key, "%s.loop.varying", arch);
            if (gguf_get_bool(g, key, &vb)) c->loop_varying = vb;

            int n_phys = c->n_phys_layer > 0 ? c->n_phys_layer : c->n_layer;
            if (c->loop_count > 1 && c->loop_end > c->loop_start && c->loop_end <= n_phys) {
                int n_slot = n_phys + (c->loop_count - 1) * (c->loop_end - c->loop_start);
                if (n_slot <= LFM_MAX_LAYERS) {
                    c->n_phys_layer = n_phys;
                    c->n_layer = n_slot;
                    for (int il = n_phys; il < n_slot; il++) {
                        int p = lfm_layer_phys(c, il);
                        c->kind[il] = c->kind[p];
                        c->window[il] = c->window[p];
                        c->kv_head[il] = c->kv_head[p];
                        c->head_dim_l[il] = c->head_dim_l[p];
                    }
                }
            }
        }
    }

    /* Sampling defaults from GGUF general.sampling.* */
    if (gguf_get_f32(g, "general.sampling.temp", &f) && f >= 0.0f) {
        c->def_temp = f; c->has_def_temp = 1;
    }
    if (gguf_get_u32(g, "general.sampling.top_k", &u)) {
        c->def_topk = (int)u; c->has_def_topk = 1;
    }
    if (gguf_get_f32(g, "general.sampling.top_p", &f) && f >= 0.0f) {
        c->def_topp = f; c->has_def_topp = 1;
    }
    if (gguf_get_f32(g, "general.sampling.min_p", &f) && f >= 0.0f) {
        c->def_minp = f; c->has_def_minp = 1;
    }
    if (gguf_get_f32(g, "general.sampling.penalty_repeat", &f) && f > 0.0f) {
        c->def_repeat_penalty = f; c->has_def_repeat_penalty = 1;
    }
    if (gguf_get_u32(g, "general.sampling.penalty_last_n", &u)) {
        c->def_penalty_last_n = (int)u; c->has_def_penalty_last_n = 1;
    }
}

static qmat mk(const gguf_file *g, int l, const char *suffix) {
    char nm[96]; snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix);
    const gguf_tensor *t = gguf_find_tensor(g, nm);
    qmat m = { t ? t->data : NULL, NULL, NULL, NULL, t ? (int)t->ne[0] : 0, t ? (int)t->ne[1] : 0, t ? t->type : GT_Q4_0, NULL, 0 };
    return m;
}
static const float *vec(const gguf_file *g, int l, const char *suffix) {
    char nm[96]; snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix);
    const gguf_tensor *t = gguf_find_tensor(g, nm);
    return t ? (const float *)t->data : NULL;
}

static void qmat_rp_strides(const qmat *qm, size_t *qs_per_g, size_t *d_per_g, size_t *f16_per_fg) {
    size_t nb = (size_t)(qm->in / QK);
    if (f16_per_fg) *f16_per_fg = nb * 128;
    switch (qm->type) {
    case GT_Q8_0:   *qs_per_g = nb * 256; *d_per_g = nb * 8;        break;
    case GT_BF16:   *qs_per_g = nb * QK * 8 * sizeof(uint16_t); *d_per_g = 0; break;
    case GT_Q4_1:   *qs_per_g = nb * 128; *d_per_g = nb * 16;       break;
    case GT_Q4_K:   *qs_per_g = nb * 128; *d_per_g = nb * 16;       break;
    case GT_Q5_K:   *qs_per_g = nb * 160; *d_per_g = nb * 10;       break;
    case GT_Q6_K:   *qs_per_g = nb * 256; *d_per_g = (nb / 8) * 72; break;
    case GT_PTQ1_0: *qs_per_g = nb * 64;  *d_per_g = (nb / 4) * 8;  break;
    case GT_NVFP4:  *qs_per_g = nb * 128; *d_per_g = nb * 8;        break;
    case GT_IQ4_XS: *qs_per_g = nb * 128; *d_per_g = nb * 8;        break;
    default:        *qs_per_g = nb * 128; *d_per_g = nb * 8;        break; /* GT_Q4_0 */
    }
}

static void qmat_accum_bytes(const qmat *qm, size_t *qs_bytes, size_t *d_u16, size_t *f16_gb) {
    if (!qm->w) return;
    size_t qs_g, d_g, f16_g;
    qmat_rp_strides(qm, &qs_g, &d_g, &f16_g);
    size_t groups = (size_t)((qm->out + 7) / 8);
    *qs_bytes += groups * qs_g;
    *d_u16    += groups * d_g;
    *f16_gb   += (size_t)(((qm->out + 127) / 128) * 16) * (size_t)(qm->in / QK);
}

static void repack_qmat_slice(const qmat *qm, int row0, int rows, uint8_t *qs, uint16_t *d, uint32_t *fp16_b) {
    int nb = qm->in / QK;
    switch (qm->type) {
    case GT_Q8_0: {
        const block_q8_0 *src = (const block_q8_0 *)qm->w + (size_t)row0 * nb;
        repack_q8_0(src, nb, rows, qs, d);
        if (fp16_b) repack_q8_0_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    case GT_BF16: {
        const uint16_t *src = (const uint16_t *)qm->w + (size_t)row0 * qm->in;
        memcpy(qs, src, (size_t)rows * qm->in * sizeof(uint16_t));
        int pad_rows = ((rows + 7) & ~7) - rows;
        if (pad_rows > 0) {
            memset(qs + (size_t)rows * qm->in * sizeof(uint16_t), 0,
                   (size_t)pad_rows * qm->in * sizeof(uint16_t));
        }
        break;
    }
    case GT_Q4_1: {
        const block_q4_1 *src = (const block_q4_1 *)qm->w + (size_t)row0 * nb;
        repack_q4_1(src, nb, rows, qs, d);
        if (fp16_b) repack_q4_1_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    case GT_Q4_K: {
        const block_q4_K *src = (const block_q4_K *)qm->w + (size_t)row0 * (nb / 8);
        repack_q4_K(src, nb, rows, qs, d);
        break;
    }
    case GT_IQ4_XS: {
        const block_iq4_xs *src = (const block_iq4_xs *)qm->w + (size_t)row0 * (nb / 8);
        repack_iq4_xs(src, nb, rows, qs, d);
        break;
    }
    case GT_Q5_K: {
        const block_q5_K *src = (const block_q5_K *)qm->w + (size_t)row0 * (nb / 8);
        repack_q5_K(src, nb, rows, qs, d);
        if (fp16_b) repack_q5_K_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    case GT_Q6_K: {
        const block_q6_K *src = (const block_q6_K *)qm->w + (size_t)row0 * (nb / 8);
        repack_q6_K(src, nb, rows, qs, d);
        break;
    }
    case GT_PTQ1_0: {
        const block_ptq1_0 *src = (const block_ptq1_0 *)qm->w + (size_t)row0 * (nb / 4);
        repack_ptq1_0(src, nb, rows, qs, d);
        break;
    }
    case GT_NVFP4: {
        const block_nvfp4 *src = (const block_nvfp4 *)qm->w + (size_t)row0 * (nb / 2);
        repack_nvfp4(src, nb / 2, rows, qs, d);
        break;
    }
    default: {
        const block_q4_0 *src = (const block_q4_0 *)qm->w + (size_t)row0 * nb;
        repack_q4_0(src, nb, rows, qs, d);
        if (fp16_b) repack_q4_0_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    }
}

typedef struct { qmat *qm; uint8_t *qs; uint16_t *d; uint32_t *fp16_b; int groups; } rp_entry;
typedef struct {
    rp_entry *ent;
    int n_ent, total_groups;
    pool *p;
    size_t done_groups;
    int cb_busy;
    lfm_load_progress_fn cb;
    void *cb_user;
} rp_ctx;

static void repack_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    rp_ctx *rc = c;
    int lo, hi;
    while (pool_next_guided(rc->p, rc->total_groups, 64, 8, &lo, &hi)) {
        int base = 0, ei = 0;
        for (int g = lo; g < hi;) {
            while (g >= base + rc->ent[ei].groups) { base += rc->ent[ei].groups; ei++; }
            const rp_entry *e = &rc->ent[ei];
            const qmat *qm = e->qm;
            int g0 = g - base, take = e->groups - g0;
            if (hi - g < take) take = hi - g;
            int row0 = g0 * 8, rows = qm->out - row0;
            if (rows > take * 8) rows = take * 8;
            size_t qs_g, d_g;
            qmat_rp_strides(qm, &qs_g, &d_g, NULL);
            repack_qmat_slice(qm, row0, rows, e->qs + (size_t)g0 * qs_g, e->d + (size_t)g0 * d_g, e->fp16_b);
            g += take;
            size_t done = __atomic_add_fetch(&rc->done_groups, (size_t)take, __ATOMIC_RELAXED);
            (void)done;
            if (rc->cb && !__atomic_exchange_n(&rc->cb_busy, 1, __ATOMIC_ACQUIRE)) {
                size_t cur_done = __atomic_load_n(&rc->done_groups, __ATOMIC_RELAXED);
                rc->cb(rc->cb_user, "repack", cur_done, (size_t)rc->total_groups);
                __atomic_store_n(&rc->cb_busy, 0, __ATOMIC_RELEASE);
            }
        }
    }
}

static void qmat_plan_repack(qmat *qm, uint8_t **qs_p, uint16_t **d_p, uint32_t **f16_p, rp_entry *ent, int *n_ent, int *tot_grp) {
    if (!qm->w) return;
    int nb = qm->in / QK, groups = (qm->out + 7) / 8;
    int f16_groups = ((qm->out + 127) / 128) * 16;
    size_t qs_g, d_g;
    qmat_rp_strides(qm, &qs_g, &d_g, NULL);
    qm->qs = *qs_p; qm->d = *d_p;
    qm->fp16_b = (qm->type != GT_PTQ1_0 && f16_p && *f16_p) ? *f16_p : NULL;
    ent[*n_ent] = (rp_entry){ qm, *qs_p, *d_p, (uint32_t *)qm->fp16_b, groups };
    (*n_ent)++;
    *tot_grp += groups;
    *qs_p += (size_t)groups * qs_g;
    *d_p  += (size_t)groups * d_g;
    if (qm->type != GT_PTQ1_0 && f16_p && *f16_p) *f16_p += (size_t)f16_groups * nb * 128;
}

static int qexps_rp_supported(int type) {
    return type == GT_NVFP4 || type == GT_Q8_0 || type == GT_Q4_0 || type == GT_IQ4_NL;
}

static void qexps_rp_strides(const qexps *qe, size_t *qs_stride_out, size_t *d_stride_out) {
    size_t nb = (size_t)(qe->in / QK);
    size_t groups = (size_t)((qe->out + 7) / 8);
    size_t qs_g = nb * (qe->type == GT_Q8_0 ? 256u : 128u);
    size_t d_g  = nb * 8u;
    *qs_stride_out = groups * qs_g;
    *d_stride_out  = groups * d_g;
}

typedef struct {
    qexps *qe;
} rp_exp_entry;

typedef struct {
    const rp_exp_entry *ent;
    int n_ent;
    int total_exps;
    pool *p;
    _Atomic int next_task;
    _Atomic size_t done_exps;
    lfm_load_progress_fn cb;
    void *cb_user;
} rp_exp_ctx;

static void repack_exp_one(const qexps *qe, int e_id) {
    const uint8_t *src = (const uint8_t *)qe->w + (size_t)e_id * qe->expert_bytes;
    uint8_t *qs_dst = qe->rp_qs + (size_t)e_id * qe->rp_qs_stride;
    uint16_t *d_dst = qe->rp_d  + (size_t)e_id * qe->rp_d_stride;
    int nb = qe->in / QK;
    if (qe->type == GT_Q8_0)
        repack_q8_0((const block_q8_0 *)src, nb, qe->out, qs_dst, d_dst);
    else if (qe->type == GT_NVFP4)
        repack_nvfp4((const block_nvfp4 *)src, nb / 2, qe->out, qs_dst, d_dst);
    else
        repack_q4_0((const block_q4_0 *)src, nb, qe->out, qs_dst, d_dst);
}

static void repack_exp_job(void *c, int tid, int nt) {
    (void)tid; (void)nt;
    rp_exp_ctx *rc = c;
    const int chunk = 8;
    for (;;) {
        int t0 = atomic_fetch_add_explicit(&rc->next_task, chunk, memory_order_relaxed);
        if (t0 >= rc->total_exps) break;
        int t1 = t0 + chunk;
        if (t1 > rc->total_exps) t1 = rc->total_exps;
        int ei = 0, off = 0;
        while (ei < rc->n_ent && off + rc->ent[ei].qe->n_exp <= t0) {
            off += rc->ent[ei].qe->n_exp;
            ei++;
        }
        for (int t = t0; t < t1; t++) {
            while (ei < rc->n_ent && t >= off + rc->ent[ei].qe->n_exp) {
                off += rc->ent[ei].qe->n_exp;
                ei++;
            }
            if (ei >= rc->n_ent) break;
            repack_exp_one(rc->ent[ei].qe, t - off);
        }
        if (rc->cb) {
            size_t done = atomic_fetch_add_explicit(&rc->done_exps, (size_t)(t1 - t0), memory_order_relaxed) + (size_t)(t1 - t0);
            if (tid == 0) rc->cb(rc->cb_user, "repack_exps", done, (size_t)rc->total_exps);
        }
    }
}

size_t lfm_mem_available_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[128];
    size_t kb = 0;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
    }
    fclose(f);
    return kb * 1024u;
}

static qexps mk_exps(const gguf_file *g, int l, const char *suffix) {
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

/* Orthogonal block transform: forward H(Sx), inverse S(Hx). */
void lfm_hadamard(float *x, int n, int block, const int8_t *sign, int inverse) {
    float scale = 1.0f / sqrtf((float)block);
#if defined(__AVX2__)
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 s1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 s2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 s4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    if (block >= 8) {
        for (int b = 0; b < n; b += block) {
            float *xb = x + b;
            const int8_t *sb = sign ? sign + b : NULL;
            for (int j = 0; j < block; j += 8) {
                __m256 v = _mm256_loadu_ps(xb + j);
                if (!inverse && sb) {
                    __m128i s8 = _mm_loadl_epi64((const __m128i *)(sb + j));
                    v = _mm256_mul_ps(v, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)));
                }
                v = _mm256_add_ps(_mm256_xor_ps(v, s1), _mm256_permute_ps(v, 0xB1));
                v = _mm256_add_ps(_mm256_xor_ps(v, s2), _mm256_permute_ps(v, 0x4E));
                v = _mm256_add_ps(_mm256_xor_ps(v, s4), _mm256_permute2f128_ps(v, v, 0x01));
                if (block == 8) {
                    v = _mm256_mul_ps(v, vscale);
                    if (inverse && sb) {
                        __m128i s8 = _mm_loadl_epi64((const __m128i *)(sb + j));
                        v = _mm256_mul_ps(v, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)));
                    }
                }
                _mm256_storeu_ps(xb + j, v);
            }
            for (int span = 8; span < block; span *= 2) {
                const int is_last = (span * 2 == block);
                for (int k = 0; k < block; k += 2 * span) {
                    for (int j = 0; j < span; j += 8) {
                        __m256 va = _mm256_loadu_ps(xb + k + j);
                        __m256 vb = _mm256_loadu_ps(xb + k + j + span);
                        __m256 r0 = _mm256_add_ps(va, vb);
                        __m256 r1 = _mm256_sub_ps(va, vb);
                        if (is_last) {
                            r0 = _mm256_mul_ps(r0, vscale);
                            r1 = _mm256_mul_ps(r1, vscale);
                            if (inverse && sb) {
                                __m128i s8_0 = _mm_loadl_epi64((const __m128i *)(sb + k + j));
                                __m128i s8_1 = _mm_loadl_epi64((const __m128i *)(sb + k + j + span));
                                r0 = _mm256_mul_ps(r0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8_0)));
                                r1 = _mm256_mul_ps(r1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8_1)));
                            }
                        }
                        _mm256_storeu_ps(xb + k + j,        r0);
                        _mm256_storeu_ps(xb + k + j + span, r1);
                    }
                }
            }
        }
        return;
    }
#endif
    if (!inverse && sign) {
        for (int i = 0; i < n; i++) x[i] *= sign[i];
    }
    for (int b = 0; b < n; b += block) {
        float *xb = x + b;
        for (int span = 1; span < block; span *= 2) {
            for (int k = 0; k < block; k += 2 * span)
                for (int j = 0; j < span; j++) {
                    float a = xb[k + j], v = xb[k + j + span];
                    xb[k + j] = a + v; xb[k + j + span] = a - v;
                }
        }
        for (int j = 0; j < block; j++) xb[j] *= scale;
    }
    if (inverse && sign) {
        for (int i = 0; i < n; i++) x[i] *= sign[i];
    }
}

static int bonsai_bind(lfm_model *m, char *err, size_t cap) {
    const gguf_file *g = &m->gguf;
    uint32_t version, block;
    if (!gguf_find_kv(g, "prism.hadamard.version")) {
        for (uint64_t i = 0; i < g->n_tensors; i++)
            if (g->tensors[i].type == GT_PTQ1_0) ERR("PTQ1_0 Bonsai requires Hadamard metadata");
        return 0;
    }
    const char *scalar_keys[] = { "prism.hadamard.version", "prism.hadamard.block_size" };
    for (int i=0;i<2;i++) {
        const gguf_kv *kv=gguf_find_kv(g,scalar_keys[i]);
        if (!kv || kv->type!=GV_U32) ERR("invalid %s",scalar_keys[i]);
    }
    const gguf_kv *wk=gguf_find_kv(g,"prism.hadamard.sign_widths");
    if (!wk || wk->type!=GV_ARR || wk->arr_n>32 || wk->arr_type!=GV_I32)
        ERR("invalid Hadamard width array");
    char val[96];
    if (!gguf_get_u32(g, "prism.hadamard.version", &version) || version != 1 ||
        !gguf_get_u32(g, "prism.hadamard.block_size", &block) || block < 2 || block > 32768 || (block & (block-1)))
        ERR("unsupported Prism Hadamard version/block size");
    const char *keys[] = { "transform", "axis", "sign_mode" };
    const char *values[] = { "normalized-sylvester-walsh-hadamard", "input-last-dimension", "explicit" };
    for (int i = 0; i < 3; i++) {
        char key[96]; snprintf(key, sizeof key, "prism.hadamard.%s", keys[i]);
        if (!gguf_get_str(g, key, val, sizeof val) || strcmp(val, values[i])) ERR("unsupported %s", key);
    }
    int32_t widths[32]; size_t offsets[32], total = 0;
    int nw = gguf_get_i32_arr(g, "prism.hadamard.sign_widths", widths, 32);
    if (nw < 1 || nw > 32) ERR("invalid Hadamard sign widths");
    for (int i = 0; i < nw; i++) {
        if (widths[i] <= 0 || widths[i] > 1048576 || widths[i] % block) ERR("invalid Hadamard sign width");
        for (int j = 0; j < i; j++) if (widths[i] == widths[j]) ERR("duplicate Hadamard width");
        offsets[i] = total; total += widths[i];
    }
    const gguf_kv *sv = gguf_find_kv(g, "prism.hadamard.sign_values");
    if (!sv || sv->type != GV_ARR || sv->arr_n != total || sv->arr_type != GV_I32) ERR("invalid Hadamard signs");
    int32_t *tmp = malloc(total * sizeof *tmp);
    m->had_sign_data = (int8_t *)lfm_gpu_alloc_host(total, 64, &m->had_sign_is_gpu);
    if (!tmp || !m->had_sign_data) { free(tmp); ERR("out of memory loading signs"); }
    if (gguf_get_i32_arr(g, "prism.hadamard.sign_values", tmp, (int)total) != (int)total) { free(tmp); ERR("invalid Hadamard sign array"); }
    for (size_t i = 0; i < total; i++) {
        if (tmp[i] != -1 && tmp[i] != 1) { free(tmp); ERR("Hadamard signs must be +/-1"); }
        m->had_sign_data[i] = (int8_t)tmp[i];
    }
    free(tmp); m->had_block = (int)block;
    const gguf_kv *grouped = gguf_find_kv(g,"prism.hadamard.gdn_v_grouped");
    if (grouped && (grouped->type != GV_BOOL ||
        !gguf_get_bool(g, "prism.hadamard.gdn_v_grouped", &m->cfg.gdn_v_grouped)))
        ERR("invalid grouped GDN flag");
    if (!m->output_qm.w)
        m->output_qm = (qmat){ .w=m->output_w, .in=m->cfg.n_embd, .out=m->cfg.n_vocab, .type=m->output_type };
    for (int inverse = 0; inverse < 2; inverse++) {
        const gguf_kv *kv = gguf_find_kv(g, inverse ? "prism.hadamard.inverse_weight_names" : "prism.hadamard.weight_names");
        if (!kv || kv->type != GV_ARR || kv->arr_type != GV_STR || !kv->arr_n) ERR("invalid Hadamard weight names");
        const uint8_t *p = kv->val;
        for (uint64_t i = 0; i < kv->arr_n; i++) {
            uint64_t len; memcpy(&len, p, 8); p += 8;
            char name[96]; if (len >= sizeof name) ERR("Hadamard weight name too long");
            memcpy(name,p,len); name[len]=0; p += len;
            const gguf_tensor *t = gguf_find_tensor(g,name);
            if (!t || t->n_dims != 2 || t->ne[0] % block) ERR("invalid Hadamard weight %s",name);
            const int8_t *sign = NULL;
            for (int j=0;j<nw;j++) if (widths[j]==t->ne[0]) sign=m->had_sign_data+offsets[j];
            if (!sign) ERR("missing Hadamard signs for %s",name);
            if (inverse) {
                if (strcmp(name,"token_embd.weight")) ERR("unsupported inverse weight %s",name);
                m->embd_had_sign=sign;
            } else {
                int found=0;
                for (int l=0;l<m->cfg.n_layer;l++) {
                    lfm_layer *y=&m->layer[l];
                    qmat *mat[]={&y->q,&y->k,&y->v,&y->o,&y->gate,&y->in_proj,&y->out_proj,&y->ffn_gate,&y->ffn_up,&y->ffn_down};
                    for (unsigned k=0;k<sizeof mat/sizeof *mat;k++) if(mat[k]->w==t->data) {
                        mat[k]->had_sign=sign; mat[k]->had_block=block; found=1;
                    }
                }
                if (m->output_qm.w==t->data) {m->output_qm.had_sign=sign;m->output_qm.had_block=block;found=1;}
                if (!found) ERR("unsupported Hadamard weight %s",name);
            }
        }
    }
    if (!m->embd_had_sign) ERR("missing inverse embedding transform");
    for (int l=0;l<m->cfg.n_layer;l++) {
        lfm_layer *y=&m->layer[l];
        qmat *mat[]={&y->q,&y->k,&y->v,&y->o,&y->gate,&y->in_proj,&y->out_proj,&y->ffn_gate,&y->ffn_up,&y->ffn_down};
        for (unsigned k=0;k<sizeof mat/sizeof *mat;k++)
            if (mat[k]->w && mat[k]->type==GT_PTQ1_0 && !mat[k]->had_sign)
                ERR("missing PTQ1_0 transform on layer %d",l);
    }
    if (m->output_type==GT_PTQ1_0 && !m->output_qm.had_sign) ERR("missing output transform");
    if (m->cfg.gdn_v_grouped) {
        if (m->cfg.ssm_n_group <= 0 || m->cfg.ssm_dt_rank <= 0 ||
            m->cfg.ssm_dt_rank % m->cfg.ssm_n_group) ERR("invalid grouped GDN geometry");
        for (int l = 0; l < m->cfg.n_layer; l++) {
            if (m->cfg.kind[l] == L_GDN && m->layer[l].out_proj.in % m->cfg.ssm_dt_rank != 0)
                ERR("invalid grouped GDN geometry");
        }
    }
    return 0;
}

int lfm_model_open(lfm_model *m, const char *path, char *err, size_t cap) {
    return lfm_model_open_ex2(m, path, err, cap, NULL, NULL, LFM_REPACK_EXPS_AUTO);
}

int lfm_model_open_ex(lfm_model *m, const char *path, char *err, size_t cap,
                      lfm_load_progress_fn progress_cb, void *progress_user) {
    return lfm_model_open_ex2(m, path, err, cap, progress_cb, progress_user, LFM_REPACK_EXPS_AUTO);
}

int lfm_model_open_ex2(lfm_model *m, const char *path, char *err, size_t cap,
                       lfm_load_progress_fn progress_cb, void *progress_user,
                       int repack_exps) {
    #define LOAD_PROG(st, c, t) do { if (progress_cb) progress_cb(progress_user, (st), (size_t)(c), (size_t)(t)); } while (0)
    memset(m, 0, sizeof *m);
    LOAD_PROG("gguf", 0, 1);
    if (gguf_open(&m->gguf, path, err, cap)) return 1;
    m->owns_gguf = 1;
    if (lfm_plan_from_tensors(m->gguf.tensors, (int)m->gguf.n_tensors, &m->cfg, err, cap)) { gguf_close(&m->gguf); return 1; }
    lfm_config_apply_metadata(&m->cfg, &m->gguf);
    size_t avail = lfm_mem_available_bytes();
    if (m->gguf.size >= (1u << 20) && (avail == 0 || m->gguf.size <= avail / 2))
        madvise((void *)m->gguf.map, m->gguf.size, MADV_WILLNEED);
    LOAD_PROG("gguf", 1, 1);
    const gguf_file *g = &m->gguf;
    const int is_ink = (m->cfg.arch == ARCH_INKLING2 || m->cfg.arch == ARCH_INKLING2_LOOP);
    const int is_q4  = (m->cfg.arch == ARCH_QWEN4EXP);
    const int n_phys = m->cfg.n_phys_layer > 0 ? m->cfg.n_phys_layer : m->cfg.n_layer;
    size_t total_qs_bytes = 0, total_d_u16 = 0, total_f16_gb = 0;
    size_t conv_floats = 0;
    for (int l = 0; l < n_phys; l++) {
        lfm_layer *y = &m->layer[l];
        if (is_ink) {
            y->q = mk(g, l, "attn_q.weight");
            y->k = mk(g, l, "attn_k.weight");
            y->v = mk(g, l, "attn_v.weight");
            y->o = mk(g, l, "attn_output.weight");
            y->gate = mk(g, l, "attn_gate.weight");
            y->sink_proj = mk(g, l, "attn_sink_proj.weight");
            y->attn_rel = mk(g, l, "attn_rel.weight");
            y->q_clip = vec(g, l, "attn_q_clip.weight");
            y->rel_bias = vec(g, l, "attn_rel_bias.weight");
            y->rel_clip = vec(g, l, "attn_rel_clip.weight");
            y->k_conv = vec(g, l, "attn_k_conv.weight");
            y->v_conv = vec(g, l, "attn_v_conv.weight");
            y->attn_post_conv = vec(g, l, "attn_post_conv.weight");
            y->ffn_post_conv = vec(g, l, "ffn_post_conv.weight");
            if (m->cfg.window[l] > 0) {
                y->attn_norm = vec(g, l, "attn_norm.weight");
            } else {
                y->q_inp_norm = vec(g, l, "attn_q_inp_norm.weight");
                y->k_inp_norm = vec(g, l, "attn_k_inp_norm.weight");
                y->v_inp_norm = vec(g, l, "attn_v_inp_norm.weight");
                y->k_conv_proj = mk(g, l, "attn_k_conv_proj.weight");
                y->v_conv_proj = mk(g, l, "attn_v_conv_proj.weight");
            }
            if (l > 0) y->attn_res_query = vec(g, l, "attn_res_query.weight");
            y->ffn_res_query = vec(g, l, "ffn_res_query.weight");
            y->ffn_norm = vec(g, l, "ffn_norm.weight");
            y->ffn_gate_inp = vec(g, l, "ffn_gate_inp.weight");
            y->exp_probs_b = vec(g, l, "exp_probs_b.bias");
            y->ffn_gate_up_exps = mk_exps(g, l, "ffn_gate_up_exps.weight");
            y->ffn_down_exps = mk_exps(g, l, "ffn_down_exps.weight");
            if (m->cfg.arch == ARCH_INKLING2_LOOP && l >= m->cfg.loop_start && l < m->cfg.loop_end) {
                const char *dn_nm[4] = { "loop_q_ctrl_down.weight", "loop_k_ctrl_down.weight", "loop_v_ctrl_down.weight", "loop_ffn_ctrl_down.weight" };
                const char *gn_nm[4] = { "loop_q_ctrl_gain.weight", "loop_k_ctrl_gain.weight", "loop_v_ctrl_gain.weight", "loop_ffn_ctrl_gain.weight" };
                const char *fg_nm[4] = { "loop_q_ctrl_forget.weight", "loop_k_ctrl_forget.weight", "loop_v_ctrl_forget.weight", "loop_ffn_ctrl_forget.weight" };
                y->loop_msg_query = vec(g, l, "loop_msg_query.weight");
                for (int k = 0; k < 4; k++) {
                    y->loop_ctrl_down[k] = vec(g, l, dn_nm[k]);
                    y->loop_ctrl_gain[k] = vec(g, l, gn_nm[k]);
                    y->loop_ctrl_forget[k] = vec(g, l, fg_nm[k]);
                }
            }
            qmat_accum_bytes(&y->q,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->k,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->v,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->o,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->gate,        &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->sink_proj,   &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->attn_rel,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->k_conv_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->v_conv_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            continue;
        }
        if (is_q4) {
            y->hc_attn_norm = vec(g, l, "hc_attn_norm.weight");
            y->hc_ffn_norm  = vec(g, l, "hc_ffn_norm.weight");
            y->hc_attn_up   = mk(g, l, "hc_attn_up.weight");
            y->hc_ffn_up    = mk(g, l, "hc_ffn_up.weight");
            y->hc_attn_down_inject = mk(g, l, "hc_attn_down_inject.weight");
            if (!y->hc_attn_down_inject.w) {
                y->hc_attn_down   = mk(g, l, "hc_attn_down.weight");
                y->hc_attn_inject = mk(g, l, "hc_attn_inject.weight");
            }
            y->hc_ffn_down_inject = mk(g, l, "hc_ffn_down_inject.weight");
            if (!y->hc_ffn_down_inject.w) {
                y->hc_ffn_down   = mk(g, l, "hc_ffn_down.weight");
                y->hc_ffn_inject = mk(g, l, "hc_ffn_inject.weight");
            }
            qmat_accum_bytes(&y->hc_attn_up,          &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->hc_ffn_up,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->hc_attn_down_inject, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->hc_attn_down,        &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->hc_attn_inject,      &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->hc_ffn_down_inject,  &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->hc_ffn_down,         &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->hc_ffn_inject,       &total_qs_bytes, &total_d_u16, &total_f16_gb);
            if (m->cfg.kind[l] == L_GDN) {
                y->attn_qkv_gate = mk(g, l, "attn_qkv_gate.weight");
                if (!y->attn_qkv_gate.w) {
                    y->in_proj = mk(g, l, "attn_qkv.weight");
                    y->gate    = mk(g, l, "attn_gate.weight");
                }
                y->ssm_beta_alpha = mk(g, l, "ssm_beta_alpha.weight");
                if (!y->ssm_beta_alpha.w) {
                    y->ssm_beta  = vec(g, l, "ssm_beta.weight");
                    y->ssm_alpha = vec(g, l, "ssm_alpha.weight");
                }
                y->out_proj = mk(g, l, "ssm_out.weight");
                y->conv     = vec(g, l, "ssm_conv1d.weight");
                y->ssm_dt   = vec(g, l, "ssm_dt.bias");
                y->ssm_a    = vec(g, l, "ssm_a");
                y->ssm_norm = vec(g, l, "ssm_norm.weight");
                qmat_accum_bytes(&y->attn_qkv_gate,  &total_qs_bytes, &total_d_u16, &total_f16_gb);
                qmat_accum_bytes(&y->in_proj,        &total_qs_bytes, &total_d_u16, &total_f16_gb);
                qmat_accum_bytes(&y->gate,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
                qmat_accum_bytes(&y->ssm_beta_alpha, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                qmat_accum_bytes(&y->out_proj,       &total_qs_bytes, &total_d_u16, &total_f16_gb);
                conv_floats += (size_t)m->cfg.conv_k * m->cfg.ssm_conv_channels;
            } else {
                y->q = mk(g, l, "attn_q.weight");
                y->k = mk(g, l, "attn_k.weight");
                y->v = mk(g, l, "attn_v.weight");
                y->o = mk(g, l, "attn_output.weight");
                y->q_norm = vec(g, l, "attn_q_norm.weight");
                y->k_norm = vec(g, l, "attn_k_norm.weight");
                y->index_q_proj = mk(g, l, "indexer.q_proj.weight");
                y->index_k_proj = mk(g, l, "indexer.k_proj.weight");
                y->index_q_norm = vec(g, l, "indexer.q_norm.weight");
                y->index_k_norm = vec(g, l, "indexer.k_norm.weight");
                qmat_accum_bytes(&y->q, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                qmat_accum_bytes(&y->k, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                qmat_accum_bytes(&y->v, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                qmat_accum_bytes(&y->o, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                qmat_accum_bytes(&y->index_q_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                qmat_accum_bytes(&y->index_k_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            }
            if (l == m->cfg.ple_layer) {
                y->ple_key        = mk(g, l, "ple_key.weight");
                y->ple_val        = mk(g, l, "ple_value.weight");
                y->ple_norm_key   = vec(g, l, "ple_norm_key.weight");
                y->ple_norm_query = vec(g, l, "ple_norm_query.weight");
                y->ple_norm_conv  = vec(g, l, "ple_norm_conv.weight");
                qmat_accum_bytes(&y->ple_key, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                qmat_accum_bytes(&y->ple_val, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            }
            y->ffn_gate_inp       = vec(g, l, "ffn_gate_inp.weight");
            y->ffn_gate_exps      = mk_exps(g, l, "ffn_gate_exps.weight");
            y->ffn_up_exps        = mk_exps(g, l, "ffn_up_exps.weight");
            y->ffn_down_exps      = mk_exps(g, l, "ffn_down_exps.weight");
            y->ffn_gate_inp_shexp = vec(g, l, "ffn_gate_inp_shexp.weight");
            y->ffn_gate_shexp     = mk(g, l, "ffn_gate_shexp.weight");
            y->ffn_up_shexp       = mk(g, l, "ffn_up_shexp.weight");
            y->ffn_down_shexp     = mk(g, l, "ffn_down_shexp.weight");
            qmat_accum_bytes(&y->ffn_gate_shexp, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->ffn_up_shexp,   &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->ffn_down_shexp, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            continue;
        }
        y->attn_norm = vec(g, l, "attn_norm.weight");
        y->post_attn_norm = vec(g, l, "post_attention_norm.weight");
        y->ffn_norm = vec(g, l, "ffn_norm.weight");
        y->post_ffn_norm = vec(g, l, "post_ffw_norm.weight");
        y->out_scale = vec(g, l, "layer_output_scale.weight");
        y->ffn_gate = mk(g, l, "ffn_gate.weight"); y->ffn_up = mk(g, l, "ffn_up.weight"); y->ffn_down = mk(g, l, "ffn_down.weight");
        qmat_accum_bytes(&y->ffn_gate, &total_qs_bytes, &total_d_u16, &total_f16_gb);
        qmat_accum_bytes(&y->ffn_up,   &total_qs_bytes, &total_d_u16, &total_f16_gb);
        qmat_accum_bytes(&y->ffn_down, &total_qs_bytes, &total_d_u16, &total_f16_gb);
        if (m->cfg.kind[l] == L_CONV) {
            y->in_proj = mk(g, l, "shortconv.in_proj.weight"); y->out_proj = mk(g, l, "shortconv.out_proj.weight");
            y->conv = vec(g, l, "shortconv.conv.weight");
            qmat_accum_bytes(&y->in_proj,  &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->out_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            conv_floats += (size_t)m->cfg.conv_k * m->cfg.n_embd;
        } else if (m->cfg.kind[l] == L_GDN) {
            y->in_proj  = mk(g, l, "attn_qkv.weight");
            y->gate     = mk(g, l, "attn_gate.weight");
            y->out_proj = mk(g, l, "ssm_out.weight");
            y->conv      = vec(g, l, "ssm_conv1d.weight");
            const char *gate_names[] = { "ssm_alpha.weight", "ssm_beta.weight" };
            const float **gate_weights[] = { &y->ssm_alpha, &y->ssm_beta };
            for (int k = 0; k < 2; k++) {
                char name[96];
                snprintf(name, sizeof name, "blk.%d.%s", l, gate_names[k]);
                const gguf_tensor *gate = gguf_find_tensor(g, name);
                if (gate->type == GT_Q8_0) {
                    const int count = m->cfg.n_embd * m->cfg.ssm_dt_rank;
                    float *data = malloc((size_t)count * sizeof(float));
                    if (!data) { lfm_model_close(m); ERR("out of memory loading %s", name); }
                    dequant_row_q8_0(gate->data, data, count);
                    m->gdn_gate_buf[l][k] = data;
                    *gate_weights[k] = data;
                } else {
                    *gate_weights[k] = gate->data;
                }
            }
            y->ssm_dt    = vec(g, l, "ssm_dt.bias");
            y->ssm_a     = vec(g, l, "ssm_a");
            y->ssm_norm  = vec(g, l, "ssm_norm.weight");
            qmat_accum_bytes(&y->in_proj,  &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->gate,     &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->out_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            conv_floats += (size_t)m->cfg.conv_k * m->cfg.ssm_conv_channels;
        } else {
            y->q = mk(g, l, "attn_q.weight"); y->k = mk(g, l, "attn_k.weight"); y->v = mk(g, l, "attn_v.weight");
            y->o = mk(g, l, "attn_output.weight"); y->gate = mk(g, l, "attn_gate.weight");
            y->q_norm = vec(g, l, "attn_q_norm.weight"); y->k_norm = vec(g, l, "attn_k_norm.weight");
            qmat_accum_bytes(&y->q,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->k,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->v,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->o,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            qmat_accum_bytes(&y->gate, &total_qs_bytes, &total_d_u16, &total_f16_gb);
        }
    }
    LOAD_PROG("alloc", 0, 1);
    const size_t max_slab_bytes = (size_t)1536u << 20; /* <= 1.5 GiB per USM allocation (under 4 GiB iGPU limit) */
    int slab_end[18], n_slabs = 0;
    size_t slab_qs[18], tot_alloc = 0;
    for (int l0 = 0; l0 < n_phys;) {
        size_t s_qs = 0, s_d = 0, dummy_f16 = 0;
        int l1 = l0;
        while (l1 < n_phys) {
            size_t l_qs = 0, l_d = 0;
            lfm_layer *y = &m->layer[l1];
            if (is_q4) {
                qmat_accum_bytes(&y->hc_attn_up,          &l_qs, &l_d, &dummy_f16);
                qmat_accum_bytes(&y->hc_ffn_up,           &l_qs, &l_d, &dummy_f16);
                qmat_accum_bytes(&y->hc_attn_down_inject, &l_qs, &l_d, &dummy_f16);
                qmat_accum_bytes(&y->hc_attn_down,        &l_qs, &l_d, &dummy_f16);
                qmat_accum_bytes(&y->hc_attn_inject,      &l_qs, &l_d, &dummy_f16);
                qmat_accum_bytes(&y->hc_ffn_down_inject,  &l_qs, &l_d, &dummy_f16);
                qmat_accum_bytes(&y->hc_ffn_down,         &l_qs, &l_d, &dummy_f16);
                qmat_accum_bytes(&y->hc_ffn_inject,       &l_qs, &l_d, &dummy_f16);
                if (m->cfg.kind[l1] == L_GDN) {
                    qmat_accum_bytes(&y->attn_qkv_gate,  &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->in_proj,        &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->gate,           &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->ssm_beta_alpha, &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->out_proj,       &l_qs, &l_d, &dummy_f16);
                } else {
                    qmat_accum_bytes(&y->q, &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->k, &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->v, &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->o, &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->index_q_proj, &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->index_k_proj, &l_qs, &l_d, &dummy_f16);
                }
                if (l1 == m->cfg.ple_layer) {
                    qmat_accum_bytes(&y->ple_key, &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->ple_val, &l_qs, &l_d, &dummy_f16);
                }
                qmat_accum_bytes(&y->ffn_gate_shexp, &l_qs, &l_d, &dummy_f16);
                qmat_accum_bytes(&y->ffn_up_shexp,   &l_qs, &l_d, &dummy_f16);
                qmat_accum_bytes(&y->ffn_down_shexp, &l_qs, &l_d, &dummy_f16);
            } else {
                qmat_accum_bytes(&y->ffn_gate, &l_qs, &l_d, &dummy_f16);
                qmat_accum_bytes(&y->ffn_up,   &l_qs, &l_d, &dummy_f16);
                qmat_accum_bytes(&y->ffn_down, &l_qs, &l_d, &dummy_f16);
                if (m->cfg.kind[l1] == L_CONV) {
                    qmat_accum_bytes(&y->in_proj,  &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->out_proj, &l_qs, &l_d, &dummy_f16);
                } else if (m->cfg.kind[l1] == L_GDN) {
                    qmat_accum_bytes(&y->in_proj,  &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->gate,     &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->out_proj, &l_qs, &l_d, &dummy_f16);
                } else {
                    qmat_accum_bytes(&y->q, &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->k, &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->v, &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->o, &l_qs, &l_d, &dummy_f16);
                    qmat_accum_bytes(&y->gate, &l_qs, &l_d, &dummy_f16);
                    if (is_ink) {
                        qmat_accum_bytes(&y->sink_proj,   &l_qs, &l_d, &dummy_f16);
                        qmat_accum_bytes(&y->attn_rel,    &l_qs, &l_d, &dummy_f16);
                        qmat_accum_bytes(&y->k_conv_proj, &l_qs, &l_d, &dummy_f16);
                        qmat_accum_bytes(&y->v_conv_proj, &l_qs, &l_d, &dummy_f16);
                    }
                }
            }
            size_t comb = s_qs + l_qs + (s_d + l_d) * sizeof(uint16_t);
            if (l1 > l0 && comb > max_slab_bytes && n_slabs < 15) break;
            s_qs += l_qs; s_d += l_d; l1++;
        }
        slab_end[n_slabs] = l1;
        slab_qs[n_slabs] = s_qs;
        size_t qs_b = ((s_qs ? s_qs : 64) + 4095) & ~(size_t)4095;
        size_t d_b  = ((s_d ? s_d * sizeof(uint16_t) : 64) + 4095) & ~(size_t)4095;
        size_t raw_b = qs_b + d_b;
        size_t align = raw_b >= (1u << 21) ? (1u << 21) : 64;
        size_t alloc_b = align == (1u << 21) ? ((raw_b + (1u << 21) - 1) & ~((size_t)(1u << 21) - 1)) : raw_b;
        int is_gpu = 0;
        void *slab = lfm_gpu_alloc_host(alloc_b, align, &is_gpu);
        if (!slab) { lfm_model_close(m); ERR("out of memory repacking weights"); }
        m->repack_slabs[n_slabs] = slab;
        m->repack_slab_gpu[n_slabs] = is_gpu;
        m->n_repack_slabs = n_slabs + 1;
        tot_alloc += alloc_b;
        n_slabs++;
        l0 = l1;
    }
    m->repack_bytes = tot_alloc;
    m->repack_is_gpu = 1;
    for (int s = 0; s < n_slabs; s++) if (!m->repack_slab_gpu[s]) { m->repack_is_gpu = 0; break; }

    size_t f16_bytes = ((total_f16_gb ? total_f16_gb * 128 * sizeof(uint32_t) : 64) + 4095) & ~(size_t)4095;
    size_t f16_align = f16_bytes >= (1u << 21) ? (1u << 21) : 64;
    size_t f16_alloc = f16_align == (1u << 21) ? ((f16_bytes + (1u << 21) - 1) & ~((size_t)(1u << 21) - 1)) : f16_bytes;
    const char *gpu_f16_env = getenv("LFMX_GPU_F16");
    int is_q4_0 = (n_phys > 0), has_ptq1_0 = (gguf_find_kv(g, "prism.hadamard.version") != NULL);
    for (int l = 0; l < n_phys; l++) {
        const lfm_layer *y = &m->layer[l];
        if ((y->ffn_gate.w && y->ffn_gate.type != GT_Q4_0) ||
            (y->ffn_up.w   && y->ffn_up.type   != GT_Q4_0) ||
            (y->ffn_down.w && y->ffn_down.type != GT_Q4_0)) {
            is_q4_0 = 0;
        }
        qmat chk[] = { y->q, y->k, y->v, y->o, y->gate, y->in_proj, y->out_proj, y->ffn_gate, y->ffn_up, y->ffn_down };
        for (unsigned k = 0; k < sizeof chk / sizeof *chk; k++)
            if (chk[k].w && chk[k].type == GT_PTQ1_0) has_ptq1_0 = 1;
    }
    const char *act_q8_env = getenv("LFMX_ACT_Q8");
    const char *act_f16_env = getenv("LFMX_ACT_F16");
    const int use_q8_default = (act_q8_env && *act_q8_env && *act_q8_env != '0') ||
                               (act_f16_env && *act_f16_env == '0');
    int f16_enabled = (gpu_f16_env && *gpu_f16_env == '1') ||
                      (use_q8_default && !is_q4_0 && (!gpu_f16_env || *gpu_f16_env != '0'));
    int allow_f16 = !has_ptq1_0 && m->repack_is_gpu && f16_enabled &&
                    (avail == 0 || (f16_alloc + tot_alloc <= (avail * 3u) / 4u));
    if (allow_f16) {
        m->fp16_b_buf = (uint32_t *)lfm_gpu_alloc_host(f16_alloc, f16_align, &m->fp16_b_is_gpu);
        m->fp16_b_bytes = m->fp16_b_buf ? f16_alloc : 0;
        if (m->fp16_b_buf) memset(m->fp16_b_buf, 0, f16_alloc);
    }

    if (conv_floats > 0) {
        const int E = m->cfg.n_embd, K = m->cfg.conv_k;
        float *cb = (float *)lfm_gpu_alloc_host(conv_floats * sizeof(float), 64, &m->conv_is_gpu);
        if (!cb) {
            lfm_model_close(m); ERR("out of memory transposing conv weights");
        }
        m->conv_buf = cb;
        float *cur_cb = cb;
        for (int l = 0; l < m->cfg.n_layer; l++) {
            if (m->cfg.kind[l] != L_CONV && m->cfg.kind[l] != L_GDN) continue;
            const int C = m->cfg.kind[l] == L_CONV ? E : m->cfg.ssm_conv_channels;
            float *dst = cur_cb;
            const float *src = m->layer[l].conv;
            for (int ch = 0; ch < C; ch++)
                for (int k = 0; k < K; k++)
                    dst[(size_t)k * C + ch] = src[(size_t)ch * K + k];
            m->layer[l].conv_t = dst;
            cur_cb += (size_t)K * C;
        }
    }

    const gguf_tensor *emb_t = gguf_find_tensor(g, "token_embd.weight");
    const gguf_tensor *out_t = gguf_find_tensor(g, "output.weight");
    const gguf_tensor *rf_t  = gguf_find_tensor(g, "rope_freqs.weight");
    m->embd = emb_t->data;
    m->embd_type = emb_t->type;
    m->output_w = out_t ? out_t->data : emb_t->data;
    m->output_type = out_t ? out_t->type : emb_t->type;
    m->out_norm = is_q4 ? NULL : (const float *)gguf_find_tensor(g, "output_norm.weight")->data;
    m->rope_freqs = rf_t ? (const float *)rf_t->data : NULL;
    if (is_ink) {
        const gguf_tensor *tn_t = gguf_find_tensor(g, "token_embd_norm.weight");
        const gguf_tensor *or_t = gguf_find_tensor(g, "output_res_query.weight");
        m->tok_embd_norm = tn_t ? (const float *)tn_t->data : NULL;
        m->output_res_query = or_t ? (const float *)or_t->data : NULL;
    }
    if (is_q4) {
        const gguf_tensor *hhn_t = gguf_find_tensor(g, "output_hc_norm.weight");
        m->hc_head_norm = hhn_t ? (const float *)hhn_t->data : NULL;
        const gguf_tensor *hhd_t = gguf_find_tensor(g, "output_hc_down.weight");
        const gguf_tensor *hhu_t = gguf_find_tensor(g, "output_hc_up.weight");
        if (hhd_t) m->hc_head_down = (qmat){ hhd_t->data, NULL, NULL, NULL, (int)hhd_t->ne[0], (int)hhd_t->ne[1], hhd_t->type, NULL, 0 };
        if (hhu_t) m->hc_head_up   = (qmat){ hhu_t->data, NULL, NULL, NULL, (int)hhu_t->ne[0], (int)hhu_t->ne[1], hhu_t->type, NULL, 0 };
        const gguf_tensor *ple_t = gguf_find_tensor(g, "per_layer_token_embd.weight");
        if (ple_t) {
            m->ple_tok_embd = ple_t->data;
            m->ple_tok_embd_type = ple_t->type;
            m->ple_tok_embd_rows = ple_t->ne[1];
            /* Random 72 B row faults in ~11.5 GB PLE table: disable 128 KB kernel readahead */
            if (ple_t->data && ple_t->nbytes >= 4096) {
                uintptr_t a = ((uintptr_t)ple_t->data + 4095u) & ~(uintptr_t)4095u;
                uintptr_t b = ((uintptr_t)ple_t->data + ple_t->nbytes) & ~(uintptr_t)4095u;
                if (b > a) madvise((void *)a, (size_t)(b - a), MADV_RANDOM);
            }
        }
        if (m->cfg.ple_layer >= 0) {
            char nm[96];
            snprintf(nm, sizeof nm, "blk.%d.ple_conv1d.weight", m->cfg.ple_layer);
            const gguf_tensor *pc_t = gguf_find_tensor(g, nm);
            if (pc_t) {
                size_t n_el = (size_t)pc_t->ne[0] * (size_t)pc_t->ne[1];
                m->ple_conv_buf = malloc(n_el * sizeof(float));
                if (!m->ple_conv_buf) { lfm_model_close(m); ERR("out of memory loading ple_conv1d"); }
                if (pc_t->type == GT_F16) {
                    const uint16_t *src = (const uint16_t *)pc_t->data;
                    for (size_t i = 0; i < n_el; i++) m->ple_conv_buf[i] = lf_f16_to_f32(src[i]);
                } else {
                    memcpy(m->ple_conv_buf, pc_t->data, n_el * sizeof(float));
                }
                m->layer[m->cfg.ple_layer].ple_conv = m->ple_conv_buf;
            }
        }
    }

    int n_layer_slabs = n_slabs;
    size_t o_qs = 0, o_d = 0, o_f16 = 0;
    if (m->output_type == GT_Q4_0 || m->output_type == GT_Q4_1 ||
        m->output_type == GT_Q5_K || m->output_type == GT_Q6_K ||
        m->output_type == GT_Q8_0 || m->output_type == GT_PTQ1_0) {
        m->output_qm = (qmat){ m->output_w, NULL, NULL, NULL, m->cfg.n_embd, m->cfg.n_vocab, m->output_type, NULL, 0 };
        qmat_accum_bytes(&m->output_qm, &o_qs, &o_d, &o_f16);
    }
    if (is_q4) {
        qmat_accum_bytes(&m->hc_head_down, &o_qs, &o_d, &o_f16);
        qmat_accum_bytes(&m->hc_head_up,   &o_qs, &o_d, &o_f16);
    }
    if (o_qs > 0 || o_d > 0) {
        size_t qs_b = ((o_qs ? o_qs : 64) + 4095) & ~(size_t)4095;
        size_t d_b  = ((o_d ? o_d * sizeof(uint16_t) : 64) + 4095) & ~(size_t)4095;
        size_t raw_b = qs_b + d_b;
        size_t align = raw_b >= (1u << 21) ? (1u << 21) : 64;
        size_t alloc_b = align == (1u << 21) ? ((raw_b + (1u << 21) - 1) & ~((size_t)(1u << 21) - 1)) : raw_b;
        int is_gpu = 0;
        void *slab = lfm_gpu_alloc_host(alloc_b, align, &is_gpu);
        if (!slab) { lfm_model_close(m); ERR("out of memory repacking weights"); }
        m->repack_slabs[n_slabs] = slab;
        m->repack_slab_gpu[n_slabs] = is_gpu;
        m->n_repack_slabs = n_slabs + 1;
        m->repack_bytes += alloc_b;
        if (!is_gpu) m->repack_is_gpu = 0;
    }

    rp_entry *ent = malloc(sizeof(rp_entry) * (size_t)(n_phys * 16 + 8));
    if (!ent) { lfm_model_close(m); ERR("out of memory"); }
    int n_ent = 0, tot_grp = 0;
    uint32_t *f16_cur = m->fp16_b_buf;
    int l_start = 0;
    for (int s = 0; s < n_layer_slabs; s++) {
        size_t qs_b = ((slab_qs[s] ? slab_qs[s] : 64) + 4095) & ~(size_t)4095;
        uint8_t *qs_cur = (uint8_t *)m->repack_slabs[s];
        uint16_t *d_cur = (uint16_t *)((uint8_t *)m->repack_slabs[s] + qs_b);
        for (int l = l_start; l < slab_end[s]; l++) {
            lfm_layer *y = &m->layer[l];
            if (is_q4) {
                qmat_plan_repack(&y->hc_attn_up,          &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                qmat_plan_repack(&y->hc_ffn_up,           &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                qmat_plan_repack(&y->hc_attn_down_inject, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                qmat_plan_repack(&y->hc_attn_down,        &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                qmat_plan_repack(&y->hc_attn_inject,      &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                qmat_plan_repack(&y->hc_ffn_down_inject,  &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                qmat_plan_repack(&y->hc_ffn_down,         &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                qmat_plan_repack(&y->hc_ffn_inject,       &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                if (m->cfg.kind[l] == L_GDN) {
                    qmat_plan_repack(&y->attn_qkv_gate,  &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->in_proj,        &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->gate,           &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->ssm_beta_alpha, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->out_proj,       &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                } else {
                    qmat_plan_repack(&y->q, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->k, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->v, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->o, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->index_q_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->index_k_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                }
                if (l == m->cfg.ple_layer) {
                    qmat_plan_repack(&y->ple_key, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->ple_val, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                }
                qmat_plan_repack(&y->ffn_gate_shexp, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                qmat_plan_repack(&y->ffn_up_shexp,   &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                qmat_plan_repack(&y->ffn_down_shexp, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
            } else {
                qmat_plan_repack(&y->ffn_gate, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                qmat_plan_repack(&y->ffn_up,   &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                qmat_plan_repack(&y->ffn_down, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                if (m->cfg.kind[l] == L_CONV) {
                    qmat_plan_repack(&y->in_proj,  &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->out_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                } else if (m->cfg.kind[l] == L_GDN) {
                    qmat_plan_repack(&y->in_proj,  &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->gate,     &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->out_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                } else {
                    qmat_plan_repack(&y->q,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->k,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->v,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->o,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    qmat_plan_repack(&y->gate, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    if (is_ink) {
                        qmat_plan_repack(&y->sink_proj,   &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                        qmat_plan_repack(&y->attn_rel,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                        qmat_plan_repack(&y->k_conv_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                        qmat_plan_repack(&y->v_conv_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    }
                }
            }
        }
        l_start = slab_end[s];
    }
    if (o_qs > 0 || o_d > 0) {
        size_t qs_b = ((o_qs ? o_qs : 64) + 4095) & ~(size_t)4095;
        uint8_t *qs_cur = (uint8_t *)m->repack_slabs[n_layer_slabs];
        uint16_t *d_cur = (uint16_t *)((uint8_t *)m->repack_slabs[n_layer_slabs] + qs_b);
        if (m->output_qm.w) qmat_plan_repack(&m->output_qm, &qs_cur, &d_cur, NULL, ent, &n_ent, &tot_grp);
        if (is_q4) {
            qmat_plan_repack(&m->hc_head_down, &qs_cur, &d_cur, NULL, ent, &n_ent, &tot_grp);
            qmat_plan_repack(&m->hc_head_up,   &qs_cur, &d_cur, NULL, ent, &n_ent, &tot_grp);
        }
    }
    int rth = tot_grp >= 65536 ? pool_default_threads() : 1;
    LOAD_PROG("alloc", 1, 1);
    LOAD_PROG("repack", 0, tot_grp > 0 ? tot_grp : 1);
    pool *rp = pool_create(rth, 0);
    if (rp) {
        rp_ctx rc = { ent, n_ent, tot_grp, rp, 0, 0, progress_cb, progress_user };
        pool_run(rp, repack_job, &rc);
        pool_destroy(rp);
    } else {
        size_t done = 0;
        for (int i = 0; i < n_ent; i++) {
            repack_qmat_slice(ent[i].qm, 0, ent[i].qm->out, ent[i].qs, ent[i].d, ent[i].fp16_b);
            done += (size_t)ent[i].groups;
            LOAD_PROG("repack", done, tot_grp > 0 ? tot_grp : 1);
        }
    }
    LOAD_PROG("repack", tot_grp > 0 ? tot_grp : 1, tot_grp > 0 ? tot_grp : 1);
    for (int i = 0; i < n_ent; i++) evict_repacked_qmat(g, ent[i].qm, m->embd);
    free(ent);

    if (is_q4) {
        /* Qwen4exp experts are kept in mmap; resolve AUTO safely to OFF when all_bytes + 4 GiB > avail */
        size_t all_bytes = 0;
        for (int l = 0; l < n_phys; l++) {
            qexps *qes[3] = { &m->layer[l].ffn_gate_exps, &m->layer[l].ffn_up_exps, &m->layer[l].ffn_down_exps };
            for (int q = 0; q < 3; q++) {
                if (qes[q]->w) all_bytes += (size_t)qes[q]->n_exp * qes[q]->expert_bytes;
            }
        }
        int resolved = repack_exps;
        if (resolved == LFM_REPACK_EXPS_AUTO) {
            const lfm_arch_profile *prof = lfm_arch_profile_for(m);
            size_t cur_avail = lfm_mem_available_bytes();
            const size_t headroom = (size_t)4ULL << 30;
            (void)headroom;
            (void)cur_avail;
            (void)all_bytes;
            resolved = prof->repack_exps_auto;
        } else {
            resolved = LFM_REPACK_EXPS_OFF;
        }
        m->repack_exps_mode = resolved;
    }

    if (is_ink) {
        size_t core_bytes = 0, all_bytes = 0;
        for (int l = 0; l < n_phys; l++) {
            int in_core = (m->cfg.arch == ARCH_INKLING2_LOOP && l >= m->cfg.loop_start && l < m->cfg.loop_end);
            qexps *qes[2] = { &m->layer[l].ffn_gate_up_exps, &m->layer[l].ffn_down_exps };
            for (int q = 0; q < 2; q++) {
                if (!qes[q]->w || !qexps_rp_supported(qes[q]->type)) continue;
                size_t qs_s, d_s;
                qexps_rp_strides(qes[q], &qs_s, &d_s);
                size_t lb = (size_t)qes[q]->n_exp * (qs_s + d_s * sizeof(uint16_t));
                all_bytes += lb;
                if (in_core) core_bytes += lb;
            }
        }
        int resolved = repack_exps;
        if (resolved == LFM_REPACK_EXPS_AUTO) {
            const lfm_arch_profile *prof = lfm_arch_profile_for(m);
            size_t cur_avail = lfm_mem_available_bytes();
            const size_t headroom = (size_t)4ULL << 30;
            size_t need = (prof->repack_exps_auto == LFM_REPACK_EXPS_CORE) ? core_bytes : all_bytes;
            resolved = (need > 0 && cur_avail >= need + headroom)
                ? prof->repack_exps_auto : LFM_REPACK_EXPS_OFF;
        }
        m->repack_exps_mode = resolved;
        if (resolved == LFM_REPACK_EXPS_CORE || resolved == LFM_REPACK_EXPS_ALL) {
            int exp_slab_end[32], n_eslabs = 0;
            size_t exp_slab_qs[32];
            for (int l0 = 0; l0 < n_phys;) {
                size_t s_qs = 0, s_d = 0;
                int l1 = l0;
                while (l1 < n_phys) {
                    int want_l = (resolved == LFM_REPACK_EXPS_ALL) ||
                                 (m->cfg.arch == ARCH_INKLING2_LOOP && l1 >= m->cfg.loop_start && l1 < m->cfg.loop_end);
                    size_t l_qs = 0, l_d = 0;
                    if (want_l) {
                        qexps *qes[2] = { &m->layer[l1].ffn_gate_up_exps, &m->layer[l1].ffn_down_exps };
                        for (int q = 0; q < 2; q++) {
                            if (!qes[q]->w || !qexps_rp_supported(qes[q]->type)) continue;
                            size_t qs_s, d_s;
                            qexps_rp_strides(qes[q], &qs_s, &d_s);
                            l_qs += (size_t)qes[q]->n_exp * qs_s;
                            l_d  += (size_t)qes[q]->n_exp * d_s;
                        }
                    }
                    size_t comb = s_qs + l_qs + (s_d + l_d) * sizeof(uint16_t);
                    if (l1 > l0 && comb > max_slab_bytes && n_eslabs < 31) break;
                    s_qs += l_qs; s_d += l_d; l1++;
                }
                exp_slab_end[n_eslabs] = l1;
                exp_slab_qs[n_eslabs] = s_qs;
                if (s_qs > 0 || s_d > 0) {
                    size_t qs_b = ((s_qs ? s_qs : 64) + 4095) & ~(size_t)4095;
                    size_t d_b  = ((s_d ? s_d * sizeof(uint16_t) : 64) + 4095) & ~(size_t)4095;
                    size_t raw_b = qs_b + d_b;
                    size_t align = raw_b >= (1u << 21) ? (1u << 21) : 64;
                    size_t alloc_b = align == (1u << 21) ? ((raw_b + (1u << 21) - 1) & ~((size_t)(1u << 21) - 1)) : raw_b;
                    int is_gpu = 0;
                    void *slab = lfm_gpu_alloc_host(alloc_b, align, &is_gpu);
                    if (!slab) { lfm_model_close(m); ERR("out of memory repacking expert weights"); }
                    m->exp_rp_slabs[n_eslabs] = slab;
                    m->exp_rp_slab_gpu[n_eslabs] = is_gpu;
                    m->n_exp_rp_slabs = n_eslabs + 1;
                    m->exp_rp_bytes += alloc_b;
                }
                n_eslabs++;
                l0 = l1;
            }
            if (m->n_exp_rp_slabs > 0) {
                m->exp_rp_is_gpu = 1;
                for (int s = 0; s < n_eslabs; s++) {
                    if (m->exp_rp_slabs[s] && !m->exp_rp_slab_gpu[s]) { m->exp_rp_is_gpu = 0; break; }
                }
            }
            rp_exp_entry *eent = malloc(sizeof(rp_exp_entry) * (size_t)(n_phys * 2 + 1));
            if (!eent) { lfm_model_close(m); ERR("out of memory"); }
            int n_eent = 0, tot_exps = 0;
            int el_start = 0;
            for (int s = 0; s < n_eslabs; s++) {
                if (m->exp_rp_slabs[s]) {
                    size_t qs_b = ((exp_slab_qs[s] ? exp_slab_qs[s] : 64) + 4095) & ~(size_t)4095;
                    uint8_t *qs_cur = (uint8_t *)m->exp_rp_slabs[s];
                    uint16_t *d_cur = (uint16_t *)((uint8_t *)m->exp_rp_slabs[s] + qs_b);
                    for (int l = el_start; l < exp_slab_end[s]; l++) {
                        int want_l = (resolved == LFM_REPACK_EXPS_ALL) ||
                                     (m->cfg.arch == ARCH_INKLING2_LOOP && l >= m->cfg.loop_start && l < m->cfg.loop_end);
                        if (!want_l) continue;
                        qexps *qes[2] = { &m->layer[l].ffn_gate_up_exps, &m->layer[l].ffn_down_exps };
                        for (int q = 0; q < 2; q++) {
                            if (!qes[q]->w || !qexps_rp_supported(qes[q]->type)) continue;
                            size_t qs_s, d_s;
                            qexps_rp_strides(qes[q], &qs_s, &d_s);
                            qes[q]->rp_qs = qs_cur;
                            qes[q]->rp_d  = d_cur;
                            qes[q]->rp_qs_stride = qs_s;
                            qes[q]->rp_d_stride  = d_s;
                            qs_cur += (size_t)qes[q]->n_exp * qs_s;
                            d_cur  += (size_t)qes[q]->n_exp * d_s;
                            eent[n_eent++] = (rp_exp_entry){ qes[q] };
                            tot_exps += qes[q]->n_exp;
                        }
                    }
                }
                el_start = exp_slab_end[s];
            }
            if (tot_exps > 0) {
                LOAD_PROG("repack_exps", 0, tot_exps);
                pool *erp = pool_create(pool_default_threads(), 0);
                if (erp) {
                    rp_exp_ctx erc = { eent, n_eent, tot_exps, erp, 0, 0, progress_cb, progress_user };
                    pool_run(erp, repack_exp_job, &erc);
                    pool_destroy(erp);
                } else {
                    for (int i = 0; i < n_eent; i++) {
                        for (int e_id = 0; e_id < eent[i].qe->n_exp; e_id++)
                            repack_exp_one(eent[i].qe, e_id);
                    }
                }
                LOAD_PROG("repack_exps", tot_exps, tot_exps);
                for (int i = 0; i < n_eent; i++) evict_repacked_qexps(g, eent[i].qe);
            }
            free(eent);
        }
    }

    LOAD_PROG("vectors", 0, 1);

    {
        const int E = m->cfg.n_embd, K = m->cfg.conv_k;
        const int Hv = m->cfg.ssm_dt_rank, S = m->cfg.ssm_d_state, CC = m->cfg.ssm_conv_channels;
        size_t n_floats = (size_t)E;
        if (is_ink) {
            const int H = m->cfg.n_head, R = m->cfg.n_rel, NE = m->cfg.n_expert, rank = m->cfg.loop_gate_rank;
            n_floats += 2 * (size_t)E; /* tok_embd_norm, output_res_query */
            for (int l = 0; l < n_phys; l++) {
                const int D = lfm_layer_head_dim(&m->cfg, l);
                const int KV = lfm_layer_kv_head(&m->cfg, l);
                const int ext = m->cfg.window[l] > 0 ? m->cfg.window[l] : m->cfg.n_rel_extent;
                n_floats += (m->cfg.window[l] > 0 ? 1 : 3) * (size_t)E; /* norms */
                n_floats += (size_t)D * H + (size_t)R * ext + (size_t)R * H; /* clips & rel_bias */
                n_floats += 2 * (size_t)K * KV * D + 2 * (size_t)K * E; /* convs */
                if (l > 0) n_floats += (size_t)(m->cfg.window[l] > 0 ? 1 : 3) * E; /* attn_res_query */
                n_floats += 2 * (size_t)E + (size_t)E * NE + (size_t)NE; /* ffn_res_query, ffn_norm, gate_inp, exp_probs_b */
                if (m->layer[l].ffn_gate_up_exps.scale) n_floats += (size_t)NE;
                if (m->layer[l].ffn_down_exps.scale) n_floats += (size_t)NE;
                if (m->cfg.arch == ARCH_INKLING2_LOOP && l >= m->cfg.loop_start && l < m->cfg.loop_end) {
                    n_floats += 4 * (size_t)E + 4 * (4 * (size_t)E * rank);
                }
            }
        } else if (is_q4) {
            const int hc_dim = m->cfg.hc_count * E;
            const int NE = m->cfg.n_expert;
            n_floats += (size_t)hc_dim;
            for (int l = 0; l < n_phys; l++) {
                n_floats += 2 * (size_t)hc_dim;
                if (m->cfg.kind[l] == L_GDN) {
                    n_floats += (size_t)K * CC + 2 * (size_t)Hv + (size_t)S;
                    if (m->layer[l].ssm_alpha) n_floats += 2 * (size_t)Hv * E;
                } else {
                    n_floats += 2 * (size_t)lfm_layer_head_dim(&m->cfg, l);
                    if (m->cfg.indexer_head_dim > 0) n_floats += 2 * (size_t)m->cfg.indexer_head_dim;
                }
                if (l == m->cfg.ple_layer) n_floats += 3 * (size_t)hc_dim;
                n_floats += (size_t)E * NE + (size_t)E;
            }
        } else {
            for (int l = 0; l < n_phys; l++) {
                n_floats += 4 * (size_t)E;
                if (m->cfg.kind[l] == L_CONV) n_floats += (size_t)K * E;
                else if (m->cfg.kind[l] == L_GDN) n_floats += (size_t)K * CC + 2 * (size_t)Hv * E + 2 * (size_t)Hv + (size_t)S;
                else n_floats += 2 * (size_t)lfm_layer_head_dim(&m->cfg, l);
            }
        }
        float *vb = (float *)lfm_gpu_alloc_host(n_floats * sizeof(float), 4096, &m->vec_is_gpu);
        if (vb) {
            m->vec_buf = vb;
            float *cur = vb;
            #define COPY_VEC(ptr, len) do { \
                if (ptr) { \
                    memcpy(cur, (ptr), (size_t)(len) * sizeof(float)); \
                    (ptr) = cur; \
                    cur += (len); \
                } \
            } while (0)
            COPY_VEC(m->out_norm, E);
            if (is_ink) {
                const int H = m->cfg.n_head, R = m->cfg.n_rel, NE = m->cfg.n_expert, rank = m->cfg.loop_gate_rank;
                COPY_VEC(m->tok_embd_norm, E);
                COPY_VEC(m->output_res_query, E);
                for (int l = 0; l < n_phys; l++) {
                    lfm_layer *y = &m->layer[l];
                    const int D = lfm_layer_head_dim(&m->cfg, l);
                    const int KV = lfm_layer_kv_head(&m->cfg, l);
                    const int ext = m->cfg.window[l] > 0 ? m->cfg.window[l] : m->cfg.n_rel_extent;
                    COPY_VEC(y->attn_norm, E);
                    COPY_VEC(y->q_inp_norm, E);
                    COPY_VEC(y->k_inp_norm, E);
                    COPY_VEC(y->v_inp_norm, E);
                    COPY_VEC(y->q_clip, D * H);
                    COPY_VEC(y->rel_bias, R * ext);
                    COPY_VEC(y->rel_clip, R * H);
                    COPY_VEC(y->k_conv, K * KV * D);
                    COPY_VEC(y->v_conv, K * KV * D);
                    COPY_VEC(y->attn_post_conv, K * E);
                    COPY_VEC(y->ffn_post_conv, K * E);
                    COPY_VEC(y->attn_res_query, (m->cfg.window[l] > 0 ? 1 : 3) * E);
                    COPY_VEC(y->ffn_res_query, E);
                    COPY_VEC(y->ffn_norm, E);
                    COPY_VEC(y->ffn_gate_inp, E * NE);
                    COPY_VEC(y->exp_probs_b, NE);
                    COPY_VEC(y->ffn_gate_up_exps.scale, NE);
                    COPY_VEC(y->ffn_down_exps.scale, NE);
                    if (m->cfg.arch == ARCH_INKLING2_LOOP && l >= m->cfg.loop_start && l < m->cfg.loop_end) {
                        COPY_VEC(y->loop_msg_query, 4 * E);
                        for (int k = 0; k < 4; k++) {
                            COPY_VEC(y->loop_ctrl_down[k], 2 * E * rank);
                            COPY_VEC(y->loop_ctrl_gain[k], rank * E);
                            COPY_VEC(y->loop_ctrl_forget[k], rank * E);
                        }
                    }
                }
            } else if (is_q4) {
                const int hc_dim = m->cfg.hc_count * E;
                const int NE = m->cfg.n_expert;
                COPY_VEC(m->hc_head_norm, hc_dim);
                for (int l = 0; l < n_phys; l++) {
                    lfm_layer *y = &m->layer[l];
                    COPY_VEC(y->hc_attn_norm, hc_dim);
                    COPY_VEC(y->hc_ffn_norm,  hc_dim);
                    if (m->cfg.kind[l] == L_GDN) {
                        COPY_VEC(y->conv,      K * CC);
                        COPY_VEC(y->ssm_alpha, Hv * E);
                        COPY_VEC(y->ssm_beta,  Hv * E);
                        COPY_VEC(y->ssm_dt,    Hv);
                        COPY_VEC(y->ssm_a,     Hv);
                        COPY_VEC(y->ssm_norm,  S);
                    } else {
                        int dl = lfm_layer_head_dim(&m->cfg, l);
                        COPY_VEC(y->q_norm, dl);
                        COPY_VEC(y->k_norm, dl);
                        if (m->cfg.indexer_head_dim > 0) {
                            COPY_VEC(y->index_q_norm, m->cfg.indexer_head_dim);
                            COPY_VEC(y->index_k_norm, m->cfg.indexer_head_dim);
                        }
                    }
                    if (l == m->cfg.ple_layer) {
                        COPY_VEC(y->ple_norm_key,   hc_dim);
                        COPY_VEC(y->ple_norm_query, hc_dim);
                        COPY_VEC(y->ple_norm_conv,  hc_dim);
                    }
                    COPY_VEC(y->ffn_gate_inp, E * NE);
                    COPY_VEC(y->ffn_gate_inp_shexp, E);
                }
            } else {
                for (int l = 0; l < n_phys; l++) {
                    lfm_layer *y = &m->layer[l];
                    COPY_VEC(y->attn_norm, E);
                    COPY_VEC(y->post_attn_norm, E);
                    COPY_VEC(y->ffn_norm, E);
                    COPY_VEC(y->post_ffn_norm, E);
                    if (m->cfg.kind[l] == L_CONV) {
                        COPY_VEC(y->conv, K * E);
                    } else if (m->cfg.kind[l] == L_GDN) {
                        COPY_VEC(y->conv, K * CC);
                        COPY_VEC(y->ssm_alpha, Hv * E);
                        COPY_VEC(y->ssm_beta,  Hv * E);
                        COPY_VEC(y->ssm_dt,    Hv);
                        COPY_VEC(y->ssm_a,     Hv);
                        COPY_VEC(y->ssm_norm,  S);
                    } else {
                        int dl = lfm_layer_head_dim(&m->cfg, l);
                        COPY_VEC(y->q_norm, dl);
                        COPY_VEC(y->k_norm, dl);
                    }
                }
            }
            #undef COPY_VEC
        }
    }
    LOAD_PROG("vectors", 1, 1);
    for (int il = n_phys; il < m->cfg.n_layer; il++) {
        m->layer[il] = m->layer[lfm_layer_phys(&m->cfg, il)];
    }
    if (bonsai_bind(m, err, cap)) { lfm_model_close(m); return 1; }
    #undef LOAD_PROG
    return 0;
}

static void mtp_close(lfm_mtp *mtp) {
    if (!mtp) return;
    if (mtp->repack_slab) lfm_gpu_free_host(mtp->repack_slab, mtp->repack_is_gpu);
    if (mtp->owns_gguf) gguf_close(&mtp->gguf);
    memset(mtp, 0, sizeof *mtp);
}

static qmat mk_named(const gguf_file *g, const char *name) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    qmat m = { t ? t->data : NULL, NULL, NULL, NULL, t ? (int)t->ne[0] : 0, t ? (int)t->ne[1] : 0, t ? t->type : GT_Q4_0, NULL, 0 };
    return m;
}

static const float *vec_named(const gguf_file *g, const char *name) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    return (t && t->type == GT_F32) ? (const float *)t->data : NULL;
}

static int mtp_repack_mats(lfm_mtp *mtp, const gguf_file *g, const void *keep_emb, qmat **mats, int n_mats) {
    size_t s_qs = 0, s_d = 0, dummy_f16 = 0;
    for (int i = 0; i < n_mats; i++) qmat_accum_bytes(mats[i], &s_qs, &s_d, &dummy_f16);
    size_t qs_b = ((s_qs ? s_qs : 64) + 4095) & ~(size_t)4095;
    size_t d_b  = ((s_d ? s_d * sizeof(uint16_t) : 64) + 4095) & ~(size_t)4095;
    size_t raw_b = qs_b + d_b;
    size_t align = raw_b >= (1u << 21) ? (1u << 21) : 64;
    size_t alloc_b = align == (1u << 21) ? ((raw_b + (1u << 21) - 1) & ~((size_t)(1u << 21) - 1)) : raw_b;
    int is_gpu = 0;
    void *slab = lfm_gpu_alloc_host(alloc_b, align, &is_gpu);
    if (!slab) return 1;
    mtp->repack_slab = slab;
    mtp->repack_bytes = alloc_b;
    mtp->repack_is_gpu = is_gpu;

    rp_entry *ent = malloc(sizeof(rp_entry) * (size_t)(n_mats + 1));
    if (!ent) return 1;
    int n_ent = 0, tot_grp = 0;
    uint8_t *qs_cur = (uint8_t *)slab;
    uint16_t *d_cur = (uint16_t *)((uint8_t *)slab + qs_b);
    for (int i = 0; i < n_mats; i++) qmat_plan_repack(mats[i], &qs_cur, &d_cur, NULL, ent, &n_ent, &tot_grp);

    int rth = tot_grp >= 8192 ? pool_default_threads() : 1;
    pool *rp = pool_create(rth, 0);
    if (rp) {
        rp_ctx rc = { ent, n_ent, tot_grp, rp, 0, 0, NULL, NULL };
        pool_run(rp, repack_job, &rc);
        pool_destroy(rp);
    } else {
        for (int i = 0; i < n_ent; i++)
            repack_qmat_slice(ent[i].qm, 0, ent[i].qm->out, ent[i].qs, ent[i].d, ent[i].fp16_b);
    }
    for (int i = 0; i < n_ent; i++) evict_repacked_qmat(g, ent[i].qm, keep_emb);
    free(ent);
    return 0;
}

int lfm_model_load_mtp(lfm_model *m, const char *mtp_path, char *err, size_t cap) {
    if (!m) ERR("null model");
    if (m->mtp.kind != LFM_MTP_NONE) return 0;

    if (m->cfg.arch == ARCH_QWEN35 && (!mtp_path || !*mtp_path)) {
        if (m->cfg.nextn_layer < 0) ERR("qwen35 model has no embedded NextN MTP block");
        const int nl = m->cfg.nextn_layer;
        const gguf_file *g = &m->gguf;
        lfm_mtp *mtp = &m->mtp;
        mtp->kind = LFM_MTP_QWEN35_NEXTN;
        mtp->n_layers = 1;
        uint32_t u = 1;
        gguf_get_u32(g, "qwen35.nextn_predict_layers", &u);
        mtp->predict_layers = u > 0 ? (int)u : 1;
        mtp->n_embd = m->cfg.n_embd;
        mtp->n_embd_out = m->cfg.n_embd;
        mtp->n_ff = m->cfg.n_ff;
        mtp->n_head = m->cfg.n_head;
        mtp->kv_head[0] = m->cfg.n_kv_head;
        mtp->head_dim[0] = m->cfg.head_dim;
        mtp->window[0] = 0;
        mtp->rope_dim[0] = m->cfg.rope_dim > 0 ? m->cfg.rope_dim : m->cfg.head_dim;
        mtp->rope_base[0] = m->cfg.rope_base;
        mtp->eps = m->cfg.eps;
        mtp->embd_scale = 1.0f;
        mtp->attn_scale[0] = 1.0f / sqrtf((float)mtp->head_dim[0]);
        mtp->q_gate[0] = 1;
        mtp->ffn_act = LFM_ACT_SILU;

        mtp->enorm = vec(g, nl, "nextn.enorm.weight");
        mtp->hnorm = vec(g, nl, "nextn.hnorm.weight");
        mtp->shared_head_norm = vec(g, nl, "nextn.shared_head_norm.weight");
        if (!mtp->shared_head_norm) mtp->shared_head_norm = m->out_norm;
        mtp->eh_proj = mk(g, nl, "nextn.eh_proj.weight");
        lfm_layer *y = &mtp->layer[0];
        y->attn_norm = vec(g, nl, "attn_norm.weight");
        y->post_attn_norm = vec(g, nl, "post_attention_norm.weight");
        y->q_norm = vec(g, nl, "attn_q_norm.weight");
        y->k_norm = vec(g, nl, "attn_k_norm.weight");
        y->q = mk(g, nl, "attn_q.weight");
        y->k = mk(g, nl, "attn_k.weight");
        y->v = mk(g, nl, "attn_v.weight");
        y->o = mk(g, nl, "attn_output.weight");
        y->ffn_gate = mk(g, nl, "ffn_gate.weight");
        y->ffn_up   = mk(g, nl, "ffn_up.weight");
        y->ffn_down = mk(g, nl, "ffn_down.weight");
        if (!mtp->enorm || !mtp->hnorm || !mtp->eh_proj.w || !y->attn_norm || !y->q.w || !y->k.w || !y->v.w || !y->o.w || !y->ffn_gate.w || !y->ffn_up.w || !y->ffn_down.w) {
            mtp_close(mtp);
            ERR("qwen35 NextN block missing required tensors");
        }
        qmat *mats[] = { &mtp->eh_proj, &y->q, &y->k, &y->v, &y->o, &y->ffn_gate, &y->ffn_up, &y->ffn_down };
        if (mtp_repack_mats(mtp, &m->gguf, m->embd, mats, 8) != 0) {
            mtp_close(mtp);
            ERR("out of memory repacking Qwen3.5 NextN weights");
        }
        mtp->output_qm = m->output_qm;
        return 0;
    }

    if (m->cfg.arch == ARCH_QWEN4EXP && (!mtp_path || !*mtp_path)) {
        if (m->cfg.nextn_layer < 0) ERR("qwen4exp model has no embedded NextN MTP block");
        const int nl = m->cfg.nextn_layer;
        const gguf_file *g = &m->gguf;
        lfm_mtp *mtp = &m->mtp;
        mtp->kind = LFM_MTP_QWEN4EXP_NEXTN;
        mtp->n_layers = 1;
        uint32_t u = 1;
        gguf_get_u32(g, "qwen4exp.nextn_predict_layers", &u);
        mtp->predict_layers = u > 0 ? (int)u : 1;
        mtp->n_embd = m->cfg.n_embd;
        mtp->n_embd_out = m->cfg.hc_count * m->cfg.n_embd;
        mtp->n_ff = m->cfg.n_ff_exp;
        mtp->n_head = m->cfg.n_head;
        int full_l = -1;
        for (int l = m->cfg.n_layer - 1; l >= 0; l--) {
            if (m->cfg.kind[l] == L_ATTN && m->cfg.window[l] == 0) { full_l = l; break; }
        }
        mtp->kv_head[0] = full_l >= 0 ? lfm_layer_kv_head(&m->cfg, full_l) : m->cfg.n_kv_head;
        mtp->head_dim[0] = full_l >= 0 ? lfm_layer_head_dim(&m->cfg, full_l) : m->cfg.head_dim;
        mtp->window[0] = 0;
        mtp->rope_dim[0] = m->cfg.rope_dim > 0 ? m->cfg.rope_dim : mtp->head_dim[0];
        mtp->rope_base[0] = m->cfg.rope_base;
        mtp->eps = m->cfg.eps;
        mtp->embd_scale = 1.0f;
        mtp->attn_scale[0] = m->cfg.attn_scale > 0.0f ? m->cfg.attn_scale : (1.0f / sqrtf((float)mtp->head_dim[0]));
        mtp->q_gate[0] = full_l >= 0 ? m->cfg.q_gate[full_l] : 1;
        mtp->ffn_act = LFM_ACT_SILU;

        mtp->enorm = vec(g, nl, "nextn.enorm.weight");
        mtp->hnorm = vec(g, nl, "nextn.hnorm.weight");
        mtp->eh_proj = mk(g, nl, "nextn.eh_proj.weight");
        mtp->hc_head_norm = vec(g, nl, "nextn.hc_head_norm.weight");
        mtp->hc_head_down = mk(g, nl, "nextn.hc_head_down.weight");
        mtp->hc_head_up   = mk(g, nl, "nextn.hc_head_up.weight");

        lfm_layer *y = &mtp->layer[0];
        y->hc_attn_norm        = vec(g, nl, "hc_attn_norm.weight");
        y->hc_attn_down_inject = mk(g, nl, "hc_attn_down_inject.weight");
        y->hc_attn_down        = mk(g, nl, "hc_attn_down.weight");
        y->hc_attn_inject      = mk(g, nl, "hc_attn_inject.weight");
        y->hc_attn_up          = mk(g, nl, "hc_attn_up.weight");
        y->q_norm = vec(g, nl, "attn_q_norm.weight");
        y->k_norm = vec(g, nl, "attn_k_norm.weight");
        y->q = mk(g, nl, "attn_q.weight");
        y->k = mk(g, nl, "attn_k.weight");
        y->v = mk(g, nl, "attn_v.weight");
        y->o = mk(g, nl, "attn_output.weight");
        y->index_q_norm = vec(g, nl, "indexer.q_norm.weight");
        y->index_k_norm = vec(g, nl, "indexer.k_norm.weight");
        y->index_q_proj = mk(g, nl, "indexer.q_proj.weight");
        y->index_k_proj = mk(g, nl, "indexer.k_proj.weight");
        y->hc_ffn_norm        = vec(g, nl, "hc_ffn_norm.weight");
        y->hc_ffn_down_inject = mk(g, nl, "hc_ffn_down_inject.weight");
        y->hc_ffn_down        = mk(g, nl, "hc_ffn_down.weight");
        y->hc_ffn_inject      = mk(g, nl, "hc_ffn_inject.weight");
        y->hc_ffn_up          = mk(g, nl, "hc_ffn_up.weight");
        y->ffn_gate_inp = vec(g, nl, "ffn_gate_inp.weight");
        y->ffn_gate_exps = mk_exps(g, nl, "ffn_gate_exps.weight");
        y->ffn_up_exps   = mk_exps(g, nl, "ffn_up_exps.weight");
        y->ffn_down_exps = mk_exps(g, nl, "ffn_down_exps.weight");
        y->ffn_gate_inp_shexp = vec(g, nl, "ffn_gate_inp_shexp.weight");
        y->ffn_gate_shexp = mk(g, nl, "ffn_gate_shexp.weight");
        y->ffn_up_shexp   = mk(g, nl, "ffn_up_shexp.weight");
        y->ffn_down_shexp = mk(g, nl, "ffn_down_shexp.weight");

        const int has_hc_attn = y->hc_attn_up.w && (y->hc_attn_down_inject.w || (y->hc_attn_down.w && y->hc_attn_inject.w));
        const int has_hc_ffn  = y->hc_ffn_up.w && (y->hc_ffn_down_inject.w || (y->hc_ffn_down.w && y->hc_ffn_inject.w));
        if (!mtp->enorm || !mtp->hnorm || !mtp->eh_proj.w ||
            !mtp->hc_head_norm || !mtp->hc_head_down.w || !mtp->hc_head_up.w ||
            !y->hc_attn_norm || !has_hc_attn || !y->q.w || !y->k.w || !y->v.w || !y->o.w ||
            !y->hc_ffn_norm || !has_hc_ffn || !y->ffn_gate_inp ||
            !y->ffn_gate_exps.w || !y->ffn_up_exps.w || !y->ffn_down_exps.w ||
            !y->ffn_gate_inp_shexp || !y->ffn_gate_shexp.w || !y->ffn_up_shexp.w || !y->ffn_down_shexp.w) {
            mtp_close(mtp);
            ERR("qwen4exp NextN block missing required tensors");
        }
        qmat *mats[] = {
            &mtp->eh_proj, &mtp->hc_head_down, &mtp->hc_head_up,
            &y->hc_attn_down_inject, &y->hc_attn_down, &y->hc_attn_inject, &y->hc_attn_up,
            &y->q, &y->k, &y->v, &y->o, &y->index_q_proj, &y->index_k_proj,
            &y->hc_ffn_down_inject, &y->hc_ffn_down, &y->hc_ffn_inject, &y->hc_ffn_up,
            &y->ffn_gate_shexp, &y->ffn_up_shexp, &y->ffn_down_shexp
        };
        if (mtp_repack_mats(mtp, &m->gguf, m->embd, mats, (int)(sizeof(mats) / sizeof(mats[0]))) != 0) {
            mtp_close(mtp);
            ERR("out of memory repacking Qwen4exp NextN weights");
        }
        mtp->output_qm = m->output_qm;
        return 0;
    }

    if (!mtp_path || !*mtp_path) ERR("no companion MTP file specified");
    lfm_mtp *mtp = &m->mtp;
    if (gguf_open(&mtp->gguf, mtp_path, err, cap)) { mtp_close(mtp); return 1; }
    mtp->owns_gguf = 1;
    const gguf_file *g = &mtp->gguf;
    char arch[64] = "";
    if (!gguf_get_str(g, "general.architecture", arch, sizeof arch) || strcmp(arch, "gemma4-assistant") != 0) {
        mtp_close(mtp);
        ERR("unsupported MTP GGUF architecture '%s' (expected gemma4-assistant)", arch[0] ? arch : "unknown");
    }
    if (m->cfg.arch != ARCH_GEMMA4 || m->cfg.n_layer < 2) {
        mtp_close(mtp);
        ERR("gemma4-assistant requires a Gemma-4 trunk model");
    }
    uint32_t u = 0; float f = 0.0f;
    gguf_get_u32(g, "gemma4-assistant.block_count", &u); mtp->n_layers = (int)u;
    if (mtp->n_layers < 1 || mtp->n_layers > LFM_MTP_MAX_LAYERS) { mtp_close(mtp); ERR("invalid gemma4-assistant block_count %d", mtp->n_layers); }
    u = (uint32_t)mtp->n_layers;
    gguf_get_u32(g, "gemma4-assistant.nextn_predict_layers", &u); mtp->predict_layers = u > 0 ? (int)u : mtp->n_layers;
    u = 0; gguf_get_u32(g, "gemma4-assistant.embedding_length", &u); mtp->n_embd = (int)u;
    u = 0; gguf_get_u32(g, "gemma4-assistant.embedding_length_out", &u); mtp->n_embd_out = (int)u;
    u = 0; gguf_get_u32(g, "gemma4-assistant.feed_forward_length", &u); mtp->n_ff = (int)u;
    u = 0; gguf_get_u32(g, "gemma4-assistant.attention.head_count", &u); mtp->n_head = (int)u;
    if (mtp->n_embd_out != m->cfg.n_embd || mtp->n_embd < 64 || mtp->n_ff < 64 || mtp->n_head < 1) {
        mtp_close(mtp);
        ERR("gemma4-assistant dimension mismatch with trunk (out=%d vs %d)", mtp->n_embd_out, m->cfg.n_embd);
    }

    int hd_glob = 512, hd_swa = 256, rd_glob = 512, rd_swa = 256, win_swa = 1024;
    if (gguf_get_u32(g, "gemma4-assistant.attention.key_length", &u) && u > 0) hd_glob = (int)u;
    if (gguf_get_u32(g, "gemma4-assistant.attention.key_length_swa", &u) && u > 0) hd_swa = (int)u;
    if (gguf_get_u32(g, "gemma4-assistant.rope.dimension_count", &u) && u > 0) rd_glob = (int)u;
    if (gguf_get_u32(g, "gemma4-assistant.rope.dimension_count_swa", &u) && u > 0) rd_swa = (int)u;
    if (gguf_get_u32(g, "gemma4-assistant.attention.sliding_window", &u) && u > 0) win_swa = (int)u;
    float base_glob = 1e6f, base_swa = 1e4f;
    if (gguf_get_f32(g, "gemma4-assistant.rope.freq_base", &f) && f > 1.0f) base_glob = f;
    if (gguf_get_f32(g, "gemma4-assistant.rope.freq_base_swa", &f) && f > 1.0f) base_swa = f;
    mtp->eps = 1e-6f;
    if (gguf_get_f32(g, "gemma4-assistant.attention.layer_norm_rms_epsilon", &f) && f > 0.0f) mtp->eps = f;
    mtp->embd_scale = sqrtf((float)mtp->n_embd_out);
    mtp->ffn_act = LFM_ACT_GELU_TANH;
    mtp->kind = LFM_MTP_GEMMA4_AST;

    int32_t kv_arr[LFM_MTP_MAX_LAYERS] = {0};
    gguf_get_i32_arr(g, "gemma4-assistant.attention.head_count_kv", kv_arr, mtp->n_layers);
    const gguf_kv *pat = gguf_find_kv(g, "gemma4-assistant.attention.sliding_window_pattern");
    int32_t pat_arr[LFM_MTP_MAX_LAYERS] = {0};
    int has_pat = 0;
    if (pat && pat->type == GV_ARR && pat->arr_n == (uint64_t)mtp->n_layers) {
        if (pat->arr_type == GV_BOOL || pat->arr_type == GV_U8 || pat->arr_type == GV_I8) {
            for (int l = 0; l < mtp->n_layers; l++) pat_arr[l] = pat->val[l] ? 1 : 0;
            has_pat = 1;
        } else if (gguf_get_i32_arr(g, "gemma4-assistant.attention.sliding_window_pattern", pat_arr, mtp->n_layers) == mtp->n_layers) {
            has_pat = 1;
        }
    }

    mtp->pre_proj = mk_named(g, "nextn.pre_projection.weight");
    if (!mtp->pre_proj.w) mtp->pre_proj = mk_named(g, "blk.0.nextn.pre_projection.weight");
    mtp->post_proj = mk_named(g, "nextn.post_projection.weight");
    mtp->out_norm = vec_named(g, "output_norm.weight");
    mtp->rope_freqs = vec_named(g, "rope_freqs.weight");
    const gguf_tensor *emb_t = gguf_find_tensor(g, "token_embd.weight");
    const gguf_tensor *out_t = gguf_find_tensor(g, "output.weight");
    mtp->output_w = out_t ? out_t->data : (emb_t ? emb_t->data : NULL);
    mtp->output_type = out_t ? out_t->type : (emb_t ? emb_t->type : GT_Q4_0);
    if (!mtp->pre_proj.w || !mtp->post_proj.w || !mtp->out_norm || !mtp->output_w) {
        mtp_close(mtp);
        ERR("gemma4-assistant missing required projection/output tensors");
    }

    qmat *mats[LFM_MTP_MAX_LAYERS * 6 + 4];
    int n_mats = 0;
    mats[n_mats++] = &mtp->pre_proj;
    mats[n_mats++] = &mtp->post_proj;
    if (mtp->output_type == GT_Q4_0 || mtp->output_type == GT_Q4_1 ||
        mtp->output_type == GT_Q5_K || mtp->output_type == GT_Q8_0) {
        mtp->output_qm = (qmat){ mtp->output_w, NULL, NULL, NULL, mtp->n_embd, m->cfg.n_vocab, mtp->output_type, NULL, 0 };
        mats[n_mats++] = &mtp->output_qm;
    }
    for (int l = 0; l < mtp->n_layers; l++) {
        int is_swa = has_pat ? pat_arr[l] : (l < mtp->n_layers - 1);
        mtp->window[l] = is_swa ? win_swa : 0;
        mtp->kv_head[l] = kv_arr[l] > 0 ? kv_arr[l] : (is_swa ? 8 : 1);
        mtp->head_dim[l] = is_swa ? hd_swa : hd_glob;
        mtp->rope_dim[l] = is_swa ? rd_swa : rd_glob;
        mtp->rope_base[l] = is_swa ? base_swa : base_glob;
        mtp->attn_scale[l] = 1.0f;

        lfm_layer *y = &mtp->layer[l];
        y->attn_norm = vec(g, l, "attn_norm.weight");
        y->q_norm    = vec(g, l, "attn_q_norm.weight");
        y->post_attn_norm = vec(g, l, "post_attention_norm.weight");
        y->ffn_norm  = vec(g, l, "ffn_norm.weight");
        y->post_ffn_norm = vec(g, l, "post_ffw_norm.weight");
        y->out_scale = vec(g, l, "layer_output_scale.weight");
        y->q = mk(g, l, "attn_q.weight");
        y->o = mk(g, l, "attn_output.weight");
        y->ffn_gate = mk(g, l, "ffn_gate.weight");
        y->ffn_up   = mk(g, l, "ffn_up.weight");
        y->ffn_down = mk(g, l, "ffn_down.weight");
        if (!y->attn_norm || !y->q_norm || !y->q.w || !y->o.w || !y->ffn_gate.w || !y->ffn_up.w || !y->ffn_down.w) {
            mtp_close(mtp);
            ERR("gemma4-assistant layer %d missing required tensors", l);
        }
        mats[n_mats++] = &y->q;
        mats[n_mats++] = &y->o;
        mats[n_mats++] = &y->ffn_gate;
        mats[n_mats++] = &y->ffn_up;
        mats[n_mats++] = &y->ffn_down;
    }
    if (mtp_repack_mats(mtp, &mtp->gguf, emb_t ? emb_t->data : NULL, mats, n_mats) != 0) {
        mtp_close(mtp);
        ERR("out of memory repacking gemma4-assistant weights");
    }
    return 0;
}

void lfm_model_close(lfm_model *m) {
    mtp_close(&m->mtp);
    lfm_gpu_free_host(m->had_sign_data, m->had_sign_is_gpu);
    for (int s = 0; s < m->n_repack_slabs; s++)
        lfm_gpu_free_host(m->repack_slabs[s], m->repack_slab_gpu[s]);
    for (int s = 0; s < m->n_exp_rp_slabs; s++)
        lfm_gpu_free_host(m->exp_rp_slabs[s], m->exp_rp_slab_gpu[s]);
    if (m->fp16_b_buf) lfm_gpu_free_host(m->fp16_b_buf, m->fp16_b_is_gpu);
    if (m->vec_buf) lfm_gpu_free_host(m->vec_buf, m->vec_is_gpu);
    if (m->conv_buf) lfm_gpu_free_host(m->conv_buf, m->conv_is_gpu);
    free(m->ple_conv_buf);
    for (int l = 0; l < m->cfg.n_layer; l++)
        for (int k = 0; k < 2; k++) free(m->gdn_gate_buf[l][k]);
    if (m->owns_gguf) gguf_close(&m->gguf);
    memset(m, 0, sizeof *m);
}

size_t lfm_model_weight_bytes(const lfm_model *m) {
    size_t s = 0;
    for (uint64_t i = 0; i < m->gguf.n_tensors; i++) s += m->gguf.tensors[i].nbytes;
    return s;
}

void lfm_model_describe(const lfm_model *m, FILE *out) {
    const lfm_config *c = &m->cfg;
    const char *aname = lfm_arch_profile_for(m)->name;
    int nc = 0, ngd = 0, ns = 0, ng = 0;
    for (int l = 0; l < c->n_layer; l++) {
        if (c->kind[l] == L_CONV) nc++; else if (c->kind[l] == L_GDN) ngd++; else if (c->window[l]) ns++; else ng++;
    }
    fprintf(out, "arch=%s layers=%d (conv=%d gdn=%d swa=%d global=%d) embd=%d ff=%d vocab=%d ctx=%d heads=%d kv_heads=%d head_dim=%d",
            aname, c->n_layer, nc, ngd, ns, ng, c->n_embd, c->n_ff, c->n_vocab, c->n_ctx, c->n_head, c->n_kv_head, c->head_dim);
    if (c->head_dim_swa > 0 && c->head_dim_swa != c->head_dim) fprintf(out, "/%d", c->head_dim_swa);
    if (c->conv_k > 0) fprintf(out, " conv_k=%d", c->conv_k);
    if (c->n_vocab_padded > 0 && c->n_vocab_padded != c->n_vocab) fprintf(out, " vocab_padded=%d", c->n_vocab_padded);
    if (m->gguf.n_shards > 1) fprintf(out, " shards=%d", m->gguf.n_shards);
    fputc('\n', out);
    if (c->arch == ARCH_QWEN4EXP) {
        fprintf(out, "hc: streams=%d low_rank=%d  moe: experts=%d active=%d ff_exp=%d ff_shared=%d  nextn_layer=%d\n",
                c->hc_count, c->hc_low_rank, c->n_expert, c->n_expert_used, c->n_ff_exp, c->n_ff_shared, c->nextn_layer);
        if (c->indexer_head_dim > 0) {
            fprintf(out, "qsa: heads=%d head_dim=%d top_k=%d kpool=%d\n",
                    c->indexer_n_head, c->indexer_head_dim, c->indexer_top_k, c->indexer_kpool);
        }
        if (c->ple_layer >= 0) {
            fprintf(out, "ple: layer=%d ngram=%d heads=%d conv_k=%d dim=%d rows=%lld (%s)\n",
                    c->ple_layer, c->ple_ngram_size, c->ple_n_heads, c->ple_conv_k, c->ple_dim,
                    (long long)m->ple_tok_embd_rows, gguf_type_name(m->ple_tok_embd_type));
        }
    }
    if (c->arch == ARCH_INKLING2 || c->arch == ARCH_INKLING2_LOOP) {
        fprintf(out, "moe: experts=%d active=%d ff_exp=%d scale=%g  situ_beta=%g/%g  attn_res_block=%d  rel_len=%d ext=%d\n",
                c->n_expert, c->n_expert_used, c->n_ff_exp, c->expert_weights_scale,
                c->situ_beta, c->situ_linear_beta, c->attn_res_block_size, c->n_rel, c->n_rel_extent);
        if (c->arch == ARCH_INKLING2_LOOP) {
            fprintf(out, "loop: phys=%d core=[%d,%d) passes=%d gate_rank=%d varying=%d\n",
                    c->n_phys_layer, c->loop_start, c->loop_end, c->loop_count, c->loop_gate_rank, c->loop_varying);
        }
    }
    fprintf(out, "weights: %.1f MiB (repacked: %.1f MiB",
            (double)lfm_model_weight_bytes(m) / 1048576.0, (double)m->repack_bytes / 1048576.0);
    if (m->exp_rp_bytes > 0) {
        const char *rm = m->repack_exps_mode == LFM_REPACK_EXPS_CORE ? "core" :
                         m->repack_exps_mode == LFM_REPACK_EXPS_ALL  ? "all"  : "on";
        fprintf(out, ", exps %s: %.1f MiB", rm, (double)m->exp_rp_bytes / 1048576.0);
    }
    fprintf(out, ")\n");
    fprintf(out, "eps=%g (%s)  rope_base=%g (%s)  rope_base_swa=%g (%s)\n",
            c->eps, c->eps_from_meta ? "metadata" : "ASSUMED",
            c->rope_base, c->base_from_meta ? "metadata" : "ASSUMED",
            c->rope_base_swa, c->base_swa_from_meta ? "metadata" : "ASSUMED");
    fprintf(out, "swa/global layer assignment: %s\n  ",
            c->swa_pattern_from_meta ? "metadata" : "ASSUMED (alternating global,swa over attention layers; not in tensor shapes)");
    for (int l = 0; l < c->n_layer; l++)
        fprintf(out, "%d:%s ", l, c->kind[l] == L_CONV ? "conv" : c->kind[l] == L_GDN ? "gdn" : c->window[l] ? "swa" : "glob");
    fputc('\n', out);
}
