#include "model_int.h"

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

