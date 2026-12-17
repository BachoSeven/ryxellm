#include "gemma4/gemma4.h"
#include "mtp.h"
#include "ops_simd.h"
#include <string.h>

static void mtp_build_gemma4_cfg(const xellm_model *m, xellm_config *mc) {
    const xellm_mtp *mtp = &m->mtp;
    memset(mc, 0, sizeof *mc);
    mc->arch = ARCH_GEMMA4;
    mc->n_layer = mtp->n_layers;
    mc->n_embd = mtp->n_embd;
    mc->n_ff = mtp->n_ff;
    mc->n_vocab = m->cfg.n_vocab;
    mc->n_head = mtp->n_head;
    mc->n_kv_head = mtp->kv_head[0];
    mc->head_dim = mtp->head_dim[0];
    mc->eps = mtp->eps;
    mc->ffn_act = mtp->ffn_act;
    mc->attn_scale = 1.0f;
    mc->final_logit_softcap = 0.0f;
    for (int l = 0; l < mtp->n_layers; l++) {
        mc->kind[l] = L_ATTN;
        mc->window[l] = mtp->window[l];
        mc->kv_head[l] = mtp->kv_head[l];
        mc->head_dim_l[l] = mtp->head_dim[l];
        if (mtp->window[l]) {
            mc->rope_dim_swa = mtp->rope_dim[l];
            mc->rope_base_swa = mtp->rope_base[l];
        } else {
            mc->rope_dim = mtp->rope_dim[l];
            mc->rope_base = mtp->rope_base[l];
        }
    }
}

void xellm_mtp_post_proj_gemma4(xellm_session *s, float *h_next_out) {
    xellm_engine *e = s->engine;
    const xellm_model *m = e->model;
    const xellm_mtp *mtp = &m->mtp;
    const int E = mtp->n_embd, E_tr = mtp->n_embd_out;
    xellm_config mc = m->cfg;
    mc.n_embd = E;
    xellm_fwd_ctx mf = { 0 };
    mf.engine = e; mf.session = s; mf.model = m; mf.cfg = &mc; mf.n_tok = 1;
    if (!e->fp16 && (mtp->output_type == GT_Q8_0 || mtp->output_type == GT_Q4_0 ||
                      mtp->output_type == GT_Q4_1 || mtp->output_type == GT_Q5_K)) {
        memcpy(e->act_q8, e->head_q8, sizeof(block_q8) * (size_t)(E / QK));
        mf.qstride = E / QK;
    } else {
        ops_quant(&mf, e->hlast, E, E);
    }
    mm_task tpost[] = { { &mtp->post_proj, h_next_out, E_tr } };
    ops_mm(&mf, tpost, 1);
}

int xellm_mtp_step_gemma4(xellm_session *s, int32_t tok, const float *h_prev, int pos_q,
                        int kv_limit, float *logits, float *h_next_out) {
    xellm_engine *e = s->engine;
    const xellm_model *m = e->model;
    const xellm_mtp *mtp = &m->mtp;
    const int E_tr = mtp->n_embd_out, E = mtp->n_embd, FF = mtp->n_ff;
    if (s->mtp_trunk_swa_l < 0 || s->mtp_trunk_glob_l < 0) return -1;
    xellm_config mc;
    mtp_build_gemma4_cfg(m, &mc);
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2], *b3 = e->scratch_b[3];
    pool_set_spin(e->pool, 1);

    xellm_fwd_ctx mf = { 0 };
    mf.engine = e; mf.session = s; mf.model = m; mf.cfg = &mc; mf.n_tok = 1; mf.pos0 = pos_q;

    double mtp_t = e->prof_on ? xellm_prof_now() : 0;
    ops_embed_to(m, &tok, 1, mtp->embd_scale, b3, E_tr);
    memcpy(b3 + E_tr, h_prev, sizeof(float) * (size_t)E_tr);
    ops_quant(&mf, b3, 2 * E_tr, 2 * E_tr);
    mm_task tp[] = { { &mtp->pre_proj, e->act_x, E } };
    ops_mm(&mf, tp, 1);

    for (int l = 0; l < mtp->n_layers; l++) {
        const xellm_layer *L = &mtp->layer[l];
        mf.layer_w = L; mf.layer = l;
        const int is_swa = mtp->window[l] > 0;
        const int tl = is_swa ? s->mtp_trunk_swa_l : s->mtp_trunk_glob_l;
        const int a = s->attn_idx[tl];
        mf.kc_override = s->k_cache[a]; mf.vc_override = s->v_cache[a]; mf.kv_cap_override = s->cap_a[a];
        mf.kv_readonly = 1; mf.kv_limit = kv_limit;
        mf.ifreq_override = is_swa ? s->mtp_inv_freq_swa : s->mtp_inv_freq;

        ops_norm_quant(&mf, e->act_x, E, L->attn_norm);
        const int hd_l = mtp->n_head * mtp->head_dim[l];
        mm_task t1[] = { { &L->q, b0, hd_l } };
        ops_mm(&mf, t1, 1);
        ops_qk_prep(&mf, b0, NULL, NULL);
        ops_attention_ex(&mf, b0, NULL, mtp->n_head, b2);
        ops_quant(&mf, b2, hd_l, hd_l);
        mm_task t2[] = { { &L->o, b0, E } };
        ops_mm(&mf, t2, 1);
        ops_postnorm_res(&mf, b0, E, L->post_attn_norm);

        ops_norm_quant(&mf, e->act_x, E, L->ffn_norm);
        block_q8 *saved_qa = e->act_q8;
        const int saved_stride = mf.qstride;
        if (e->mtp_fused_ffn && ops_ffn_gate_up_quant(&mf, &L->ffn_gate, &L->ffn_up,
                                 mc.ffn_act, (block_q8 *)b0) == 0) {
            e->act_q8 = (block_q8 *)b0;
        } else {
            mm_task t3[] = { { &L->ffn_gate, b0, FF }, { &L->ffn_up, b1, FF } };
            ops_mm(&mf, t3, 2);
            ops_act_mul_quant(&mf, b0, b1, FF, mc.ffn_act);
        }
        mm_task t4[] = { { &L->ffn_down, b2, E } };
        ops_mm(&mf, t4, 1);
        e->act_q8 = saved_qa;
        mf.qstride = saved_stride;
        const float out_scale = L->out_scale ? *L->out_scale : 1.0f;
        ops_postnorm_res_scale(&mf, b2, E, L->post_ffn_norm, out_scale);
    }

    if (e->prof_on) { e->mtp_prof.assistant += xellm_prof_now() - mtp_t; mtp_t = xellm_prof_now(); }
    mf.head_w = mtp->output_w;
    mf.head_qm = &mtp->output_qm;
    mf.head_type = mtp->output_type;
    mf.head_norm = mtp->out_norm;
    ops_head(&mf, logits);
    if (e->prof_on) e->mtp_prof.assistant_head += xellm_prof_now() - mtp_t;

    if (h_next_out) {
        xellm_mtp_post_proj_gemma4(s, h_next_out);
    }
    return 0;
}
