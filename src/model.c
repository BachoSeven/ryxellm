#define _GNU_SOURCE
#include "model.h"
#include "gpu.h"
#include "pool.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define ERR(...) do { snprintf(err, cap, __VA_ARGS__); return 1; } while (0)

static void evict_repacked_qmat(const gguf_file *g, const qmat *qm, const void *keep1) {
    const char *env = getenv("LFMX_EVICT_GGUF");
    if (env && *env == '0') return;
    if (!g || !g->map || !g->size || !qm || !qm->w || !qm->qs || !qm->d || qm->w == keep1) return;
    size_t nbytes = (size_t)qm->out * gguf_row_bytes(qm->type, qm->in);
    if (nbytes < 65536) return;
    const uint8_t *p = (const uint8_t *)qm->w;
    const uint8_t *map_lo = g->map, *map_hi = g->map + g->size;
    if (p < map_lo || p > map_hi || nbytes > (size_t)(map_hi - p)) return;
    uintptr_t a = ((uintptr_t)p + 4095u) & ~(uintptr_t)4095u;
    uintptr_t b = ((uintptr_t)(p + nbytes)) & ~(uintptr_t)4095u;
    if (b > a) madvise((void *)a, (size_t)(b - a), MADV_DONTNEED);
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
    return type == GT_Q4_0 || type == GT_Q4_1 || type == GT_Q5_K || type == GT_Q8_0;
}

int lfm_plan_from_tensors(const gguf_tensor *t, int n, lfm_config *c, char *err, size_t cap) {
    memset(c, 0, sizeof *c);
    const gguf_tensor *emb = find(t, n, "token_embd.weight");
    if (!emb) ERR("missing tensor token_embd.weight");
    if (emb->type != GT_Q4_0 && emb->type != GT_Q6_K && emb->type != GT_Q8_0)
        ERR("token_embd.weight must be Q4_0, Q6_K or Q8_0 (got %s)", gguf_type_name(emb->type));
    if (emb->n_dims != 2) ERR("token_embd.weight must be 2-D");
    c->n_embd = (int)emb->ne[0]; c->n_vocab = (int)emb->ne[1];
    if (c->n_embd % QK || c->n_embd <= 0 || c->n_vocab <= 0) ERR("bad embedding shape");

    const gguf_tensor *out_t = find(t, n, "output.weight");
    if (out_t) {
        if (out_t->type != GT_Q4_0 && out_t->type != GT_Q6_K && out_t->type != GT_Q8_0)
            ERR("output.weight must be Q4_0, Q6_K or Q8_0 (got %s)", gguf_type_name(out_t->type));
        if (out_t->n_dims != 2 || out_t->ne[0] != c->n_embd || out_t->ne[1] != c->n_vocab)
            ERR("bad output.weight shape");
    }

    int L = 0; char nm[96];
    c->nextn_layer = -1;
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
            if (!want(t, n, l, "ssm_conv1d.weight", GT_F32, K, CC, err, cap) ||
                !want(t, n, l, "ssm_alpha.weight",  GT_F32, E, Hv, err, cap) ||
                !want(t, n, l, "ssm_beta.weight",   GT_F32, E, Hv, err, cap) ||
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
    qmat m = { t ? t->data : NULL, NULL, NULL, NULL, t ? (int)t->ne[0] : 0, t ? (int)t->ne[1] : 0, t ? t->type : GT_Q4_0 };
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
    case GT_Q8_0: *qs_per_g = nb * 256; *d_per_g = nb * 8;  break;
    case GT_Q4_1: *qs_per_g = nb * 128; *d_per_g = nb * 16; break;
    case GT_Q5_K: *qs_per_g = nb * 160; *d_per_g = nb * 10; break;
    default:      *qs_per_g = nb * 128; *d_per_g = nb * 8;  break; /* GT_Q4_0 */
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
    case GT_Q4_1: {
        const block_q4_1 *src = (const block_q4_1 *)qm->w + (size_t)row0 * nb;
        repack_q4_1(src, nb, rows, qs, d);
        if (fp16_b) repack_q4_1_f16(src, nb, rows, row0, fp16_b);
        break;
    }
    case GT_Q5_K: {
        const block_q5_K *src = (const block_q5_K *)qm->w + (size_t)row0 * (nb / 8);
        repack_q5_K(src, nb, rows, qs, d);
        if (fp16_b) repack_q5_K_f16(src, nb, rows, row0, fp16_b);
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
typedef struct { rp_entry *ent; int n_ent, total_groups; pool *p; } rp_ctx;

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
    qm->fp16_b = (f16_p && *f16_p) ? *f16_p : NULL;
    ent[*n_ent] = (rp_entry){ qm, *qs_p, *d_p, (uint32_t *)qm->fp16_b, groups };
    (*n_ent)++;
    *tot_grp += groups;
    *qs_p += (size_t)groups * qs_g;
    *d_p  += (size_t)groups * d_g;
    if (f16_p && *f16_p) *f16_p += (size_t)f16_groups * nb * 128;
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

int lfm_model_open(lfm_model *m, const char *path, char *err, size_t cap) {
    memset(m, 0, sizeof *m);
    if (gguf_open(&m->gguf, path, err, cap)) return 1;
    m->owns_gguf = 1;
    if (lfm_plan_from_tensors(m->gguf.tensors, (int)m->gguf.n_tensors, &m->cfg, err, cap)) { gguf_close(&m->gguf); return 1; }
    lfm_config_apply_metadata(&m->cfg, &m->gguf);
    if (m->gguf.size >= (1u << 20)) madvise((void *)m->gguf.map, m->gguf.size, MADV_WILLNEED);
    const gguf_file *g = &m->gguf;
    size_t total_qs_bytes = 0, total_d_u16 = 0, total_f16_gb = 0;
    size_t conv_floats = 0;
    for (int l = 0; l < m->cfg.n_layer; l++) {
        lfm_layer *y = &m->layer[l];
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
            y->ssm_alpha = vec(g, l, "ssm_alpha.weight");
            y->ssm_beta  = vec(g, l, "ssm_beta.weight");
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
    const size_t max_slab_bytes = (size_t)1536u << 20; /* <= 1.5 GiB per USM allocation (under 4 GiB iGPU limit) */
    int slab_end[18], n_slabs = 0;
    size_t slab_qs[18], tot_alloc = 0;
    for (int l0 = 0; l0 < m->cfg.n_layer;) {
        size_t s_qs = 0, s_d = 0, dummy_f16 = 0;
        int l1 = l0;
        while (l1 < m->cfg.n_layer) {
            size_t l_qs = 0, l_d = 0;
            lfm_layer *y = &m->layer[l1];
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
    size_t avail = lfm_mem_available_bytes();
    const char *gpu_f16_env = getenv("LFMX_GPU_F16");
    int is_q4_0 = (m->cfg.n_layer > 0);
    for (int l = 0; l < m->cfg.n_layer && is_q4_0; l++) {
        const lfm_layer *y = &m->layer[l];
        if ((y->ffn_gate.w && y->ffn_gate.type != GT_Q4_0) ||
            (y->ffn_up.w   && y->ffn_up.type   != GT_Q4_0) ||
            (y->ffn_down.w && y->ffn_down.type != GT_Q4_0)) {
            is_q4_0 = 0;
        }
    }
    const char *act_q8_env = getenv("LFMX_ACT_Q8");
    const char *act_f16_env = getenv("LFMX_ACT_F16");
    const int use_q8_default = (act_q8_env && *act_q8_env && *act_q8_env != '0') ||
                               (act_f16_env && *act_f16_env == '0');
    int f16_enabled = (gpu_f16_env && *gpu_f16_env == '1') ||
                      (use_q8_default && !is_q4_0 && (!gpu_f16_env || *gpu_f16_env != '0'));
    int allow_f16 = m->repack_is_gpu && f16_enabled &&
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
    m->out_norm = (const float *)gguf_find_tensor(g, "output_norm.weight")->data;
    m->rope_freqs = rf_t ? (const float *)rf_t->data : NULL;

    int n_layer_slabs = n_slabs;
    size_t o_qs = 0, o_d = 0, o_f16 = 0;
    if (m->output_type == GT_Q4_0 || m->output_type == GT_Q4_1 ||
        m->output_type == GT_Q5_K || m->output_type == GT_Q8_0) {
        m->output_qm = (qmat){ m->output_w, NULL, NULL, NULL, m->cfg.n_embd, m->cfg.n_vocab, m->output_type };
        qmat_accum_bytes(&m->output_qm, &o_qs, &o_d, &o_f16);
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

    rp_entry *ent = malloc(sizeof(rp_entry) * (size_t)(m->cfg.n_layer * 8 + 2));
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
            }
        }
        l_start = slab_end[s];
    }
    if (m->output_qm.w) {
        size_t qs_b = ((o_qs ? o_qs : 64) + 4095) & ~(size_t)4095;
        uint8_t *qs_cur = (uint8_t *)m->repack_slabs[n_layer_slabs];
        uint16_t *d_cur = (uint16_t *)((uint8_t *)m->repack_slabs[n_layer_slabs] + qs_b);
        qmat_plan_repack(&m->output_qm, &qs_cur, &d_cur, NULL, ent, &n_ent, &tot_grp);
    }
    int rth = tot_grp >= 65536 ? pool_default_threads() : 1;
    pool *rp = pool_create(rth, 0);
    if (rp) {
        rp_ctx rc = { ent, n_ent, tot_grp, rp };
        pool_run(rp, repack_job, &rc);
        pool_destroy(rp);
    } else {
        for (int i = 0; i < n_ent; i++)
            repack_qmat_slice(ent[i].qm, 0, ent[i].qm->out, ent[i].qs, ent[i].d, ent[i].fp16_b);
    }
    for (int i = 0; i < n_ent; i++) evict_repacked_qmat(g, ent[i].qm, m->embd);
    free(ent);

    {
        const int E = m->cfg.n_embd, K = m->cfg.conv_k;
        const int Hv = m->cfg.ssm_dt_rank, S = m->cfg.ssm_d_state, CC = m->cfg.ssm_conv_channels;
        size_t n_floats = (size_t)E;
        for (int l = 0; l < m->cfg.n_layer; l++) {
            n_floats += 4 * (size_t)E;
            if (m->cfg.kind[l] == L_CONV) n_floats += (size_t)K * E;
            else if (m->cfg.kind[l] == L_GDN) n_floats += (size_t)K * CC + 2 * (size_t)Hv * E + 2 * (size_t)Hv + (size_t)S;
            else n_floats += 2 * (size_t)lfm_layer_head_dim(&m->cfg, l);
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
            for (int l = 0; l < m->cfg.n_layer; l++) {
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
            #undef COPY_VEC
        }
    }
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
    qmat m = { t ? t->data : NULL, NULL, NULL, NULL, t ? (int)t->ne[0] : 0, t ? (int)t->ne[1] : 0, t ? t->type : GT_Q4_0 };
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
        rp_ctx rc = { ent, n_ent, tot_grp, rp };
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
        mtp->output_qm = (qmat){ mtp->output_w, NULL, NULL, NULL, mtp->n_embd, m->cfg.n_vocab, mtp->output_type };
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
    for (int s = 0; s < m->n_repack_slabs; s++)
        lfm_gpu_free_host(m->repack_slabs[s], m->repack_slab_gpu[s]);
    if (m->fp16_b_buf) lfm_gpu_free_host(m->fp16_b_buf, m->fp16_b_is_gpu);
    if (m->vec_buf) lfm_gpu_free_host(m->vec_buf, m->vec_is_gpu);
    if (m->conv_buf) lfm_gpu_free_host(m->conv_buf, m->conv_is_gpu);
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
    const char *aname = c->arch == ARCH_GEMMA4 ? "gemma4" : c->arch == ARCH_QWEN35 ? "qwen35" : "lfm2";
    int nc = 0, ngd = 0, ns = 0, ng = 0;
    for (int l = 0; l < c->n_layer; l++) {
        if (c->kind[l] == L_CONV) nc++; else if (c->kind[l] == L_GDN) ngd++; else if (c->window[l]) ns++; else ng++;
    }
    fprintf(out, "arch=%s layers=%d (conv=%d gdn=%d swa=%d global=%d) embd=%d ff=%d vocab=%d ctx=%d heads=%d kv_heads=%d head_dim=%d",
            aname, c->n_layer, nc, ngd, ns, ng, c->n_embd, c->n_ff, c->n_vocab, c->n_ctx, c->n_head, c->n_kv_head, c->head_dim);
    if (c->head_dim_swa > 0 && c->head_dim_swa != c->head_dim) fprintf(out, "/%d", c->head_dim_swa);
    if (c->conv_k > 0) fprintf(out, " conv_k=%d", c->conv_k);
    fputc('\n', out);
    fprintf(out, "weights: %.1f MiB\n", (double)lfm_model_weight_bytes(m) / 1048576.0);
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
