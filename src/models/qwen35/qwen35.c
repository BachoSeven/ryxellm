#include "qwen35/qwen35.h"
#include "mtp.h"
#include "ops_simd.h"

static void mtp_build_qwen35_cfg(const xellm_model *m, xellm_config *mc) {
    const xellm_mtp *mtp = &m->mtp;
    *mc = m->cfg;
    mc->n_layer = 1;
    mc->kind[0] = L_ATTN;
    mc->window[0] = 0;
    mc->kv_head[0] = mtp->kv_head[0];
    mc->head_dim_l[0] = mtp->head_dim[0];
    mc->n_kv_head = mtp->kv_head[0];
    mc->head_dim = mtp->head_dim[0];
    mc->rope_dim = mtp->rope_dim[0];
    mc->rope_base = mtp->rope_base[0];
    mc->q_gate[0] = mtp->q_gate[0];
    mc->ffn_act = mtp->ffn_act;
    mc->attn_scale = mtp->attn_scale[0];
    mc->final_logit_softcap = 0.0f;
}

int mtp_run_qwen35(xellm_session *s, const int32_t *tok, const float *h_prev, int n,
                   int pos0, float *logits, float *h_next_out) {
    if (n < 1) return 0;
    if (xellm_mtp_reserve_kv(s, pos0 + n)) return -1;
    xellm_engine *e = s->engine;
    double prof_start = e->prof_on ? xellm_prof_now() : 0;
    const xellm_model *m = e->model;
    const xellm_mtp *mtp = &m->mtp;
    const int E = mtp->n_embd, FF = mtp->n_ff;
    xellm_config mc;
    mtp_build_qwen35_cfg(m, &mc);
    const xellm_layer *L = &mtp->layer[0];
    const int kv_l = mtp->kv_head[0], d_l = mtp->head_dim[0];
    const int hd_l = mtp->n_head * d_l, kvd_l = kv_l * d_l;
    float *b0 = e->scratch_b[0], *b1 = e->scratch_b[1], *b2 = e->scratch_b[2], *b3 = e->scratch_b[3];
    pool_set_spin(e->pool, 1);

    for (int off = 0; off < n; off += e->max_batch) {
        int cn = n - off < e->max_batch ? n - off : e->max_batch;
        xellm_fwd_ctx mf = { 0 };
        mf.engine = e; mf.session = s; mf.model = m; mf.cfg = &mc; mf.n_tok = cn; mf.pos0 = pos0 + off;
        mf.layer_w = L; mf.layer = 0;
        mf.kc_override = s->mtp_kc; mf.vc_override = s->mtp_vc; mf.kv_cap_override = s->mtp_cap;
        mf.kv_override_fmt_set = 1; mf.kv_override_fmt = (s->mtp_kv_eb == 4) ? XELLM_KV_FMT_F32 : XELLM_KV_FMT_F16;
        mf.ifreq_override = s->mtp_inv_freq;
        mf.no_had = (L->q.had_block == 0);

        ops_embed_to(m, tok + off, cn, 1.0f, b0, E);
        for (int t = 0; t < cn; t++) {
            float *row = b3 + (size_t)t * (2 * E);
            ops_rmsnorm(b0 + (size_t)t * E, mtp->enorm, row, E, mc.eps);
            ops_rmsnorm(h_prev + (size_t)(off + t) * E, mtp->hnorm, row + E, E, mc.eps);
        }
        ops_quant(&mf, b3, 2 * E, 2 * E);
        mm_task tp[] = { { &mtp->eh_proj, e->act_x, E } };
        ops_mm(&mf, tp, 1);

        ops_norm_quant(&mf, e->act_x, E, L->attn_norm);
        const int q_mult = mc.q_gate[0] ? 2 : 1;
        mm_task t1[3] = { { &L->q, b0, q_mult * hd_l }, { &L->k, b1, kvd_l }, { &L->v, b2, kvd_l } };
        ops_mm(&mf, t1, 3);
        float *q_ptr = b0;
        const float *g_in = NULL;
        int ld_gate = mc.n_head;
        if (mc.q_gate[0]) {
            ops_split_q_gate(&mf, b0, b3, hd_l);
            q_ptr = b3; g_in = b0; ld_gate = 2 * hd_l;
        }
        ops_qk_prep(&mf, q_ptr, b1, b2);
        ops_attention_ex(&mf, q_ptr, g_in, ld_gate, b2);
        ops_quant(&mf, b2, hd_l, hd_l);
        mm_task t2[] = { { &L->o, b0, E } };
        ops_mm(&mf, t2, 1);
        const float *post_op_w = L->ffn_norm ? L->post_attn_norm : NULL;
        const float *ffn_in_w  = L->ffn_norm ? L->ffn_norm : L->post_attn_norm;
        ops_postnorm_res(&mf, b0, E, post_op_w);

        ops_norm_quant(&mf, e->act_x, E, ffn_in_w);
        mm_task t3[] = { { &L->ffn_gate, b0, FF }, { &L->ffn_up, b1, FF } };
        ops_mm(&mf, t3, 2);
        ops_act_mul_quant(&mf, b0, b1, FF, mc.ffn_act);
        mm_task t4[] = { { &L->ffn_down, b2, E } };
        ops_mm(&mf, t4, 1);
        ops_postnorm_res(&mf, b2, E, L->post_ffn_norm);

        if (off + cn == n) {
            if (h_next_out)
                ops_rmsnorm(e->act_x + (size_t)(cn - 1) * E, mtp->shared_head_norm, h_next_out, E, mc.eps);
            if (logits) {
                mf.head_w = m->output_w;
                mf.head_qm = &m->output_qm;
                mf.head_type = m->output_type;
                mf.head_norm = mtp->shared_head_norm;
                double head_start = e->prof_on ? xellm_prof_now() : 0;
                ops_head(&mf, logits);
                if (e->prof_on) e->mtp_prof.qwen_head += xellm_prof_now() - head_start;
            }
        }
    }
    if (e->prof_on) { e->mtp_prof.qwen_total += xellm_prof_now() - prof_start; if (n <= 16) e->mtp_prof.qwen_batch[n]++; }
    return 0;
}

int xellm_forward_qwen_image(xellm_session *s, const float *embd, int width, int height) {
    if (!s || !embd || s->n_images >= XELLM_MAX_IMAGES || width <= 0 || height <= 0 ||
        width > (s->ctx - s->pos) / height)
        return -1;
    const xellm_config *c = &s->engine->model->cfg;
    const int32_t *sections = c->mrope_sections;
    if ((c->arch != ARCH_QWEN35 && c->arch != ARCH_QWEN4EXP) || c->rope_dim <= 0 || sections[0] <= 0 ||
        sections[1] <= 0 || sections[2] <= 0 || sections[3] != 0 ||
        (int64_t)sections[0] + sections[1] + sections[2] != c->rope_dim / 2)
        return -1;
    const int slot = s->n_images++;
    s->images[slot].start = s->pos;
    s->images[slot].width = width;
    s->images[slot].height = height;
    int rc = xellm_forward_embd(s, embd, width * height, NULL);
    if (rc && s->pos == s->images[slot].start)
        s->n_images = slot;
    return rc;
}
