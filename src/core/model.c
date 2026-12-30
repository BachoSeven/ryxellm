#include "backend.h"
#include "model_int.h"

size_t xellm_mem_available_bytes(void) {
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

/* Orthogonal block transform: forward H(Sx), inverse S(Hx). */

static int bonsai_bind(xellm_model *m, char *err, size_t cap) {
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
    m->had_sign_data = (int8_t *)xellm_gpu_alloc_host(total, 64, &m->had_sign_is_gpu);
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
                    xellm_layer *y=&m->layer[l];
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
        xellm_layer *y=&m->layer[l];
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

int xellm_model_open(xellm_model *m, const char *path, char *err, size_t cap) {
    return xellm_model_open_ex2(m, path, err, cap, NULL, NULL, XELLM_REPACK_EXPS_AUTO);
}

static void advise_gguf_range(const void *ptr, size_t nbytes, int advice) {
    if (!ptr || nbytes < 4096) return;
    uintptr_t a = ((uintptr_t)ptr + 4095u) & ~(uintptr_t)4095u;
    uintptr_t b = ((uintptr_t)ptr + nbytes) & ~(uintptr_t)4095u;
    if (b > a) madvise((void *)a, (size_t)(b - a), advice);
}

int xellm_model_open_ex(xellm_model *m, const char *path, char *err, size_t cap,
                      xellm_load_progress_fn progress_cb, void *progress_user) {
    return xellm_model_open_ex2(m, path, err, cap, progress_cb, progress_user, XELLM_REPACK_EXPS_AUTO);
}

int xellm_model_open_ex2(xellm_model *m, const char *path, char *err, size_t cap,
                       xellm_load_progress_fn progress_cb, void *progress_user,
                       int repack_exps) {
    #define LOAD_PROG(st, c, t) do { if (progress_cb) progress_cb(progress_user, (st), (size_t)(c), (size_t)(t)); } while (0)
    memset(m, 0, sizeof *m);
    LOAD_PROG("gguf", 0, 1);
    if (gguf_open(&m->gguf, path, err, cap)) return 1;
    m->owns_gguf = 1;
    if (xellm_amd_only(&m->gguf)) {
        if (xellm_plan_amd_only(&m->gguf, &m->cfg, err, cap)) { gguf_close(&m->gguf); return 1; }
        const gguf_tensor *ngrams = gguf_find_tensor(&m->gguf, "per_layer_token_embd.weight");
        if (ngrams) { m->ple_tok_embd_rows = ngrams->ne[1]; m->ple_tok_embd_type = ngrams->type; }
        m->mtp.kind = m->cfg.nextn_layer >= 0 ? XELLM_MTP_QWEN4EXP_NEXTN : XELLM_MTP_NONE;
        m->amd_only = 1; m->load_progress = progress_cb; m->load_progress_user = progress_user;
        LOAD_PROG("gguf", 1, 1);
        return 0;
    }
    if (xellm_plan_from_tensors(m->gguf.tensors, (int)m->gguf.n_tensors, &m->cfg, err, cap)) { gguf_close(&m->gguf); return 1; }
    xellm_config_apply_metadata(&m->cfg, &m->gguf);
    size_t avail = xellm_mem_available_bytes();
    LOAD_PROG("gguf", 1, 1);
    const gguf_file *g = &m->gguf;
    const int is_ink = (m->cfg.arch == ARCH_INKLING2 || m->cfg.arch == ARCH_INKLING2_LOOP);
    const int is_q4  = (m->cfg.arch == ARCH_QWEN4EXP);
    const int n_phys = m->cfg.n_phys_layer > 0 ? m->cfg.n_phys_layer : m->cfg.n_layer;
    size_t total_qs_bytes = 0, total_d_u16 = 0, total_f16_gb = 0;
    size_t conv_floats = 0;
    for (int l = 0; l < n_phys; l++) {
        xellm_layer *y = &m->layer[l];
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
            xellm_qmat_accum_bytes(&y->q,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->k,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->v,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->o,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->gate,        &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->sink_proj,   &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->attn_rel,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->k_conv_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->v_conv_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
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
            xellm_qmat_accum_bytes(&y->hc_attn_up,          &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->hc_ffn_up,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->hc_attn_down_inject, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->hc_attn_down,        &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->hc_attn_inject,      &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->hc_ffn_down_inject,  &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->hc_ffn_down,         &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->hc_ffn_inject,       &total_qs_bytes, &total_d_u16, &total_f16_gb);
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
                xellm_qmat_accum_bytes(&y->attn_qkv_gate,  &total_qs_bytes, &total_d_u16, &total_f16_gb);
                xellm_qmat_accum_bytes(&y->in_proj,        &total_qs_bytes, &total_d_u16, &total_f16_gb);
                xellm_qmat_accum_bytes(&y->gate,           &total_qs_bytes, &total_d_u16, &total_f16_gb);
                xellm_qmat_accum_bytes(&y->ssm_beta_alpha, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                xellm_qmat_accum_bytes(&y->out_proj,       &total_qs_bytes, &total_d_u16, &total_f16_gb);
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
                xellm_qmat_accum_bytes(&y->q, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                xellm_qmat_accum_bytes(&y->k, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                xellm_qmat_accum_bytes(&y->v, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                xellm_qmat_accum_bytes(&y->o, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                xellm_qmat_accum_bytes(&y->index_q_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                xellm_qmat_accum_bytes(&y->index_k_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            }
            if (l == m->cfg.ple_layer) {
                y->ple_key        = mk(g, l, "ple_key.weight");
                y->ple_val        = mk(g, l, "ple_value.weight");
                y->ple_norm_key   = vec(g, l, "ple_norm_key.weight");
                y->ple_norm_query = vec(g, l, "ple_norm_query.weight");
                y->ple_norm_conv  = vec(g, l, "ple_norm_conv.weight");
                xellm_qmat_accum_bytes(&y->ple_key, &total_qs_bytes, &total_d_u16, &total_f16_gb);
                xellm_qmat_accum_bytes(&y->ple_val, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            }
            y->ffn_gate_inp       = vec(g, l, "ffn_gate_inp.weight");
            y->ffn_gate_exps      = mk_exps(g, l, "ffn_gate_exps.weight");
            y->ffn_up_exps        = mk_exps(g, l, "ffn_up_exps.weight");
            y->ffn_down_exps      = mk_exps(g, l, "ffn_down_exps.weight");
            y->ffn_gate_inp_shexp = vec(g, l, "ffn_gate_inp_shexp.weight");
            y->ffn_gate_shexp     = mk(g, l, "ffn_gate_shexp.weight");
            y->ffn_up_shexp       = mk(g, l, "ffn_up_shexp.weight");
            y->ffn_down_shexp     = mk(g, l, "ffn_down_shexp.weight");
            xellm_qmat_accum_bytes(&y->ffn_gate_shexp, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->ffn_up_shexp,   &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->ffn_down_shexp, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            continue;
        }
        y->attn_norm = vec(g, l, "attn_norm.weight");
        y->post_attn_norm = vec(g, l, "post_attention_norm.weight");
        y->ffn_norm = vec(g, l, "ffn_norm.weight");
        y->post_ffn_norm = vec(g, l, "post_ffw_norm.weight");
        y->out_scale = vec(g, l, "layer_output_scale.weight");
        y->ffn_gate = mk(g, l, "ffn_gate.weight"); y->ffn_up = mk(g, l, "ffn_up.weight"); y->ffn_down = mk(g, l, "ffn_down.weight");
        xellm_qmat_accum_bytes(&y->ffn_gate, &total_qs_bytes, &total_d_u16, &total_f16_gb);
        xellm_qmat_accum_bytes(&y->ffn_up,   &total_qs_bytes, &total_d_u16, &total_f16_gb);
        xellm_qmat_accum_bytes(&y->ffn_down, &total_qs_bytes, &total_d_u16, &total_f16_gb);
        if (m->cfg.kind[l] == L_CONV) {
            y->in_proj = mk(g, l, "shortconv.in_proj.weight"); y->out_proj = mk(g, l, "shortconv.out_proj.weight");
            y->conv = vec(g, l, "shortconv.conv.weight");
            xellm_qmat_accum_bytes(&y->in_proj,  &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->out_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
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
                if (gate->type != GT_F32) {
                    const int E = m->cfg.n_embd, Hv = m->cfg.ssm_dt_rank;
                    const size_t row_b = gguf_row_bytes(gate->type, E);
                    float *data = malloc((size_t)E * (size_t)Hv * sizeof(float));
                    if (!data) { xellm_model_close(m); ERR("out of memory loading %s", name); }
                    for (int r = 0; r < Hv; r++)
                        quant_dequant_row(gate->type, (const uint8_t *)gate->data + (size_t)r * row_b,
                                          data + (size_t)r * E, E);
                    m->gdn_gate_buf[l][k] = data;
                    m->gdn_gate_bytes += (size_t)E * (size_t)Hv * sizeof(float);
                    *gate_weights[k] = data;
                } else {
                    *gate_weights[k] = gate->data;
                }
            }
            y->ssm_dt    = vec(g, l, "ssm_dt.bias");
            y->ssm_a     = vec(g, l, "ssm_a");
            y->ssm_norm  = vec(g, l, "ssm_norm.weight");
            xellm_qmat_accum_bytes(&y->in_proj,  &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->gate,     &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->out_proj, &total_qs_bytes, &total_d_u16, &total_f16_gb);
            conv_floats += (size_t)m->cfg.conv_k * m->cfg.ssm_conv_channels;
        } else {
            y->q = mk(g, l, "attn_q.weight"); y->k = mk(g, l, "attn_k.weight"); y->v = mk(g, l, "attn_v.weight");
            y->o = mk(g, l, "attn_output.weight"); y->gate = mk(g, l, "attn_gate.weight");
            y->q_norm = vec(g, l, "attn_q_norm.weight"); y->k_norm = vec(g, l, "attn_k_norm.weight");
            xellm_qmat_accum_bytes(&y->q,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->k,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->v,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->o,    &total_qs_bytes, &total_d_u16, &total_f16_gb);
            xellm_qmat_accum_bytes(&y->gate, &total_qs_bytes, &total_d_u16, &total_f16_gb);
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
            xellm_layer *y = &m->layer[l1];
            if (is_q4) {
                xellm_qmat_accum_bytes(&y->hc_attn_up,          &l_qs, &l_d, &dummy_f16);
                xellm_qmat_accum_bytes(&y->hc_ffn_up,           &l_qs, &l_d, &dummy_f16);
                xellm_qmat_accum_bytes(&y->hc_attn_down_inject, &l_qs, &l_d, &dummy_f16);
                xellm_qmat_accum_bytes(&y->hc_attn_down,        &l_qs, &l_d, &dummy_f16);
                xellm_qmat_accum_bytes(&y->hc_attn_inject,      &l_qs, &l_d, &dummy_f16);
                xellm_qmat_accum_bytes(&y->hc_ffn_down_inject,  &l_qs, &l_d, &dummy_f16);
                xellm_qmat_accum_bytes(&y->hc_ffn_down,         &l_qs, &l_d, &dummy_f16);
                xellm_qmat_accum_bytes(&y->hc_ffn_inject,       &l_qs, &l_d, &dummy_f16);
                if (m->cfg.kind[l1] == L_GDN) {
                    xellm_qmat_accum_bytes(&y->attn_qkv_gate,  &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->in_proj,        &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->gate,           &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->ssm_beta_alpha, &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->out_proj,       &l_qs, &l_d, &dummy_f16);
                } else {
                    xellm_qmat_accum_bytes(&y->q, &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->k, &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->v, &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->o, &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->index_q_proj, &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->index_k_proj, &l_qs, &l_d, &dummy_f16);
                }
                if (l1 == m->cfg.ple_layer) {
                    xellm_qmat_accum_bytes(&y->ple_key, &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->ple_val, &l_qs, &l_d, &dummy_f16);
                }
                xellm_qmat_accum_bytes(&y->ffn_gate_shexp, &l_qs, &l_d, &dummy_f16);
                xellm_qmat_accum_bytes(&y->ffn_up_shexp,   &l_qs, &l_d, &dummy_f16);
                xellm_qmat_accum_bytes(&y->ffn_down_shexp, &l_qs, &l_d, &dummy_f16);
            } else {
                xellm_qmat_accum_bytes(&y->ffn_gate, &l_qs, &l_d, &dummy_f16);
                xellm_qmat_accum_bytes(&y->ffn_up,   &l_qs, &l_d, &dummy_f16);
                xellm_qmat_accum_bytes(&y->ffn_down, &l_qs, &l_d, &dummy_f16);
                if (m->cfg.kind[l1] == L_CONV) {
                    xellm_qmat_accum_bytes(&y->in_proj,  &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->out_proj, &l_qs, &l_d, &dummy_f16);
                } else if (m->cfg.kind[l1] == L_GDN) {
                    xellm_qmat_accum_bytes(&y->in_proj,  &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->gate,     &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->out_proj, &l_qs, &l_d, &dummy_f16);
                } else {
                    xellm_qmat_accum_bytes(&y->q, &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->k, &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->v, &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->o, &l_qs, &l_d, &dummy_f16);
                    xellm_qmat_accum_bytes(&y->gate, &l_qs, &l_d, &dummy_f16);
                    if (is_ink) {
                        xellm_qmat_accum_bytes(&y->sink_proj,   &l_qs, &l_d, &dummy_f16);
                        xellm_qmat_accum_bytes(&y->attn_rel,    &l_qs, &l_d, &dummy_f16);
                        xellm_qmat_accum_bytes(&y->k_conv_proj, &l_qs, &l_d, &dummy_f16);
                        xellm_qmat_accum_bytes(&y->v_conv_proj, &l_qs, &l_d, &dummy_f16);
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
        void *slab = xellm_gpu_alloc_host(alloc_b, align, &is_gpu);
        if (!slab) { xellm_model_close(m); ERR("out of memory repacking weights"); }
        m->repack_slabs[n_slabs] = slab;
        m->repack_slab_bytes[n_slabs] = alloc_b;
        m->repack_slab_gpu[n_slabs] = is_gpu;
        m->n_repack_slabs = n_slabs + 1;
        tot_alloc += alloc_b;
        n_slabs++;
        LOAD_PROG("alloc", l1, n_phys);
        l0 = l1;
    }
    m->repack_bytes = tot_alloc;
    m->repack_is_gpu = 1;
    for (int s = 0; s < n_slabs; s++) if (!m->repack_slab_gpu[s]) { m->repack_is_gpu = 0; break; }

    size_t f16_bytes = ((total_f16_gb ? total_f16_gb * 128 * sizeof(uint32_t) : 64) + 4095) & ~(size_t)4095;
    size_t f16_align = f16_bytes >= (1u << 21) ? (1u << 21) : 64;
    size_t f16_alloc = f16_align == (1u << 21) ? ((f16_bytes + (1u << 21) - 1) & ~((size_t)(1u << 21) - 1)) : f16_bytes;
    const char *gpu_f16_env = getenv("XELLM_GPU_F16");
    int is_q4_0 = (n_phys > 0), has_ptq1_0 = (gguf_find_kv(g, "prism.hadamard.version") != NULL);
    for (int l = 0; l < n_phys; l++) {
        const xellm_layer *y = &m->layer[l];
        if ((y->ffn_gate.w && y->ffn_gate.type != GT_Q4_0) ||
            (y->ffn_up.w   && y->ffn_up.type   != GT_Q4_0) ||
            (y->ffn_down.w && y->ffn_down.type != GT_Q4_0)) {
            is_q4_0 = 0;
        }
        qmat chk[] = { y->q, y->k, y->v, y->o, y->gate, y->in_proj, y->out_proj, y->ffn_gate, y->ffn_up, y->ffn_down };
        for (unsigned k = 0; k < sizeof chk / sizeof *chk; k++)
            if (chk[k].w && chk[k].type == GT_PTQ1_0) has_ptq1_0 = 1;
    }
    const char *act_q8_env = getenv("XELLM_ACT_Q8");
    const char *act_f16_env = getenv("XELLM_ACT_F16");
    const int use_q8_default = (act_q8_env && *act_q8_env && *act_q8_env != '0') ||
                               (act_f16_env && *act_f16_env == '0');
    int f16_enabled = (gpu_f16_env && *gpu_f16_env == '1') ||
                      (use_q8_default && !is_q4_0 && (!gpu_f16_env || *gpu_f16_env != '0'));
    int allow_f16 = !has_ptq1_0 && m->repack_is_gpu && f16_enabled &&
                    (avail == 0 || (f16_alloc + tot_alloc <= (avail * 3u) / 4u));
    if (allow_f16) {
        m->fp16_b_buf = (uint32_t *)xellm_gpu_alloc_host(f16_alloc, f16_align, &m->fp16_b_is_gpu);
        m->fp16_b_bytes = m->fp16_b_buf ? f16_alloc : 0;
        if (m->fp16_b_buf) memset(m->fp16_b_buf, 0, f16_alloc);
    }

    if (conv_floats > 0) {
        const int E = m->cfg.n_embd, K = m->cfg.conv_k;
        float *cb = (float *)xellm_gpu_alloc_host(conv_floats * sizeof(float), 64, &m->conv_is_gpu);
        if (!cb) {
            xellm_model_close(m); ERR("out of memory transposing conv weights");
        }
        m->conv_buf = cb;
        m->conv_bytes = conv_floats * sizeof(float);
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
    const gguf_tensor *ple_t = NULL;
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
        ple_t = gguf_find_tensor(g, "per_layer_token_embd.weight");
        if (ple_t) {
            m->ple_tok_embd = ple_t->data;
            m->ple_tok_embd_type = ple_t->type;
            m->ple_tok_embd_rows = ple_t->ne[1];
            /* Random 72 B row faults in ~11.5 GB PLE table: disable 128 KB kernel readahead */
            advise_gguf_range(ple_t->data, ple_t->nbytes, MADV_RANDOM);
        }
        if (m->cfg.ple_layer >= 0) {
            char nm[96];
            snprintf(nm, sizeof nm, "blk.%d.ple_conv1d.weight", m->cfg.ple_layer);
            const gguf_tensor *pc_t = gguf_find_tensor(g, nm);
            if (pc_t) {
                size_t n_el = (size_t)pc_t->ne[0] * (size_t)pc_t->ne[1];
                m->ple_conv_buf = malloc(n_el * sizeof(float));
                if (!m->ple_conv_buf) { xellm_model_close(m); ERR("out of memory loading ple_conv1d"); }
                m->ple_conv_bytes = n_el * sizeof(float);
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
        m->output_type == GT_Q4_K || m->output_type == GT_Q5_K ||
        m->output_type == GT_Q6_K || m->output_type == GT_Q8_0 ||
        m->output_type == GT_IQ4_NL || m->output_type == GT_IQ4_XS ||
        m->output_type == GT_PTQ1_0) {
        m->output_qm = (qmat){ m->output_w, NULL, NULL, NULL, m->cfg.n_embd, m->cfg.n_vocab, m->output_type, NULL, 0 };
        xellm_qmat_accum_bytes(&m->output_qm, &o_qs, &o_d, &o_f16);
    }
    if (is_q4) {
        xellm_qmat_accum_bytes(&m->hc_head_down, &o_qs, &o_d, &o_f16);
        xellm_qmat_accum_bytes(&m->hc_head_up,   &o_qs, &o_d, &o_f16);
    }
    if (o_qs > 0 || o_d > 0) {
        size_t qs_b = ((o_qs ? o_qs : 64) + 4095) & ~(size_t)4095;
        size_t d_b  = ((o_d ? o_d * sizeof(uint16_t) : 64) + 4095) & ~(size_t)4095;
        size_t raw_b = qs_b + d_b;
        size_t align = raw_b >= (1u << 21) ? (1u << 21) : 64;
        size_t alloc_b = align == (1u << 21) ? ((raw_b + (1u << 21) - 1) & ~((size_t)(1u << 21) - 1)) : raw_b;
        int is_gpu = 0;
        void *slab = xellm_gpu_alloc_host(alloc_b, align, &is_gpu);
        if (!slab) { xellm_model_close(m); ERR("out of memory repacking weights"); }
        m->repack_slabs[n_slabs] = slab;
        m->repack_slab_bytes[n_slabs] = alloc_b;
        m->repack_slab_gpu[n_slabs] = is_gpu;
        m->n_repack_slabs = n_slabs + 1;
        m->repack_bytes += alloc_b;
        m->output_repack_bytes = alloc_b;
        if (!is_gpu) m->repack_is_gpu = 0;
    }

    repack_entry *ent = malloc(sizeof(repack_entry) * (size_t)(n_phys * 16 + 8));
    if (!ent) { xellm_model_close(m); ERR("out of memory"); }
    int n_ent = 0, tot_grp = 0;
    uint32_t *f16_cur = m->fp16_b_buf;
    int l_start = 0;
    for (int s = 0; s < n_layer_slabs; s++) {
        size_t qs_b = ((slab_qs[s] ? slab_qs[s] : 64) + 4095) & ~(size_t)4095;
        uint8_t *qs_cur = (uint8_t *)m->repack_slabs[s];
        uint16_t *d_cur = (uint16_t *)((uint8_t *)m->repack_slabs[s] + qs_b);
        for (int l = l_start; l < slab_end[s]; l++) {
            xellm_layer *y = &m->layer[l];
            if (is_q4) {
                xellm_qmat_plan_repack(&y->hc_attn_up,          &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                xellm_qmat_plan_repack(&y->hc_ffn_up,           &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                xellm_qmat_plan_repack(&y->hc_attn_down_inject, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                xellm_qmat_plan_repack(&y->hc_attn_down,        &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                xellm_qmat_plan_repack(&y->hc_attn_inject,      &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                xellm_qmat_plan_repack(&y->hc_ffn_down_inject,  &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                xellm_qmat_plan_repack(&y->hc_ffn_down,         &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                xellm_qmat_plan_repack(&y->hc_ffn_inject,       &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                if (m->cfg.kind[l] == L_GDN) {
                    xellm_qmat_plan_repack(&y->attn_qkv_gate,  &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->in_proj,        &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->gate,           &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->ssm_beta_alpha, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->out_proj,       &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                } else {
                    xellm_qmat_plan_repack(&y->q, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->k, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->v, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->o, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->index_q_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->index_k_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                }
                if (l == m->cfg.ple_layer) {
                    xellm_qmat_plan_repack(&y->ple_key, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->ple_val, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                }
                xellm_qmat_plan_repack(&y->ffn_gate_shexp, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                xellm_qmat_plan_repack(&y->ffn_up_shexp,   &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                xellm_qmat_plan_repack(&y->ffn_down_shexp, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
            } else {
                xellm_qmat_plan_repack(&y->ffn_gate, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                xellm_qmat_plan_repack(&y->ffn_up,   &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                xellm_qmat_plan_repack(&y->ffn_down, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                if (m->cfg.kind[l] == L_CONV) {
                    xellm_qmat_plan_repack(&y->in_proj,  &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->out_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                } else if (m->cfg.kind[l] == L_GDN) {
                    xellm_qmat_plan_repack(&y->in_proj,  &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->gate,     &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->out_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                } else {
                    xellm_qmat_plan_repack(&y->q,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->k,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->v,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->o,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    xellm_qmat_plan_repack(&y->gate, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                    if (is_ink) {
                        xellm_qmat_plan_repack(&y->sink_proj,   &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                        xellm_qmat_plan_repack(&y->attn_rel,    &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                        xellm_qmat_plan_repack(&y->k_conv_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
                        xellm_qmat_plan_repack(&y->v_conv_proj, &qs_cur, &d_cur, &f16_cur, ent, &n_ent, &tot_grp);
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
        if (m->output_qm.w) xellm_qmat_plan_repack(&m->output_qm, &qs_cur, &d_cur, NULL, ent, &n_ent, &tot_grp);
        if (is_q4) {
            xellm_qmat_plan_repack(&m->hc_head_down, &qs_cur, &d_cur, NULL, ent, &n_ent, &tot_grp);
            xellm_qmat_plan_repack(&m->hc_head_up,   &qs_cur, &d_cur, NULL, ent, &n_ent, &tot_grp);
        }
    }
    {
        size_t total_gguf = 0;
        int n_sh = g->n_shards > 0 ? g->n_shards : 1;
        for (int si = 0; si < n_sh; si++)
            total_gguf += g->shards ? g->shards[si].size : g->size;
        size_t ple_bytes = ple_t ? ple_t->nbytes : 0;
        size_t non_ple = total_gguf > ple_bytes ? (total_gguf - ple_bytes) : 0;
        size_t cur_avail = xellm_mem_available_bytes();
        const size_t headroom = (size_t)4ULL << 30;
        if (cur_avail > headroom &&
            non_ple + m->repack_bytes + m->fp16_b_bytes <= cur_avail - headroom) {
            const uint8_t *ple_p = (ple_t && ple_t->data) ? (const uint8_t *)ple_t->data : NULL;
            for (int si = 0; si < n_sh; si++) {
                const uint8_t *smap = g->shards ? g->shards[si].map : g->map;
                size_t ssz = g->shards ? g->shards[si].size : g->size;
                if (!smap || ssz < (1u << 20)) continue;
                if (ple_p && ple_p >= smap && ple_p < smap + ssz) {
                    size_t pre = (size_t)(ple_p - smap);
                    size_t end_off = pre + ple_bytes;
                    advise_gguf_range(smap, pre, MADV_WILLNEED);
                    if (end_off < ssz) advise_gguf_range(smap + end_off, ssz - end_off, MADV_WILLNEED);
                } else {
                    advise_gguf_range(smap, ssz, MADV_WILLNEED);
                }
            }
        }
    }
    int rth = tot_grp >= 65536 ? pool_default_threads() : 1;
    LOAD_PROG("alloc", 1, 1);
    LOAD_PROG("repack", 0, tot_grp > 0 ? tot_grp : 1);
    pool *rp = pool_create(rth, 0);
    if (rp) {
        repack_ctx rc = { ent, n_ent, tot_grp, rp, 0, 0, progress_cb, progress_user };
        pool_run(rp, xellm_repack_job, &rc);
        pool_destroy(rp);
    } else {
        size_t done = 0;
        for (int i = 0; i < n_ent; i++) {
            xellm_repack_qmat_slice(ent[i].qm, 0, ent[i].qm->out, ent[i].qs, ent[i].d, ent[i].fp16_b);
            done += (size_t)ent[i].groups;
            LOAD_PROG("repack", done, tot_grp > 0 ? tot_grp : 1);
        }
    }
    LOAD_PROG("repack", tot_grp > 0 ? tot_grp : 1, tot_grp > 0 ? tot_grp : 1);
    for (int i = 0; i < n_ent; i++) xellm_evict_repacked_qmat(g, ent[i].qm, m->embd);
    if (emb_t && emb_t->data) advise_gguf_range(emb_t->data, emb_t->nbytes, MADV_RANDOM);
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
        if (resolved == XELLM_REPACK_EXPS_AUTO) {
            const xellm_arch_profile *prof = xellm_arch_profile_for(m);
            size_t cur_avail = xellm_mem_available_bytes();
            const size_t headroom = (size_t)4ULL << 30;
            (void)headroom;
            (void)cur_avail;
            (void)all_bytes;
            resolved = prof->repack_exps_auto;
        } else {
            resolved = XELLM_REPACK_EXPS_OFF;
        }
        m->repack_exps_mode = resolved;
    }

    if (is_ink) {
        size_t core_bytes = 0, all_bytes = 0;
        for (int l = 0; l < n_phys; l++) {
            int in_core = (m->cfg.arch == ARCH_INKLING2_LOOP && l >= m->cfg.loop_start && l < m->cfg.loop_end);
            qexps *qes[2] = { &m->layer[l].ffn_gate_up_exps, &m->layer[l].ffn_down_exps };
            for (int q = 0; q < 2; q++) {
                if (!qes[q]->w || !xellm_qexps_rp_supported(qes[q]->type)) continue;
                size_t qs_s, d_s;
                xellm_qexps_rp_strides(qes[q], &qs_s, &d_s);
                size_t lb = (size_t)qes[q]->n_exp * (qs_s + d_s * sizeof(uint16_t));
                all_bytes += lb;
                if (in_core) core_bytes += lb;
            }
        }
        int resolved = repack_exps;
        if (resolved == XELLM_REPACK_EXPS_AUTO) {
            const xellm_arch_profile *prof = xellm_arch_profile_for(m);
            size_t cur_avail = xellm_mem_available_bytes();
            const size_t headroom = (size_t)4ULL << 30;
            if (prof->repack_exps_auto == XELLM_REPACK_EXPS_ALL && all_bytes > 0 && cur_avail >= all_bytes + headroom)
                resolved = XELLM_REPACK_EXPS_ALL;
            else if (prof->repack_exps_auto != XELLM_REPACK_EXPS_OFF && core_bytes > 0 && cur_avail >= core_bytes + headroom)
                resolved = XELLM_REPACK_EXPS_CORE;
            else
                resolved = XELLM_REPACK_EXPS_OFF;
        }
        m->repack_exps_mode = resolved;
        if (resolved == XELLM_REPACK_EXPS_CORE || resolved == XELLM_REPACK_EXPS_ALL) {
            int exp_slab_end[32], n_eslabs = 0;
            size_t exp_slab_qs[32];
            for (int l0 = 0; l0 < n_phys;) {
                size_t s_qs = 0, s_d = 0;
                int l1 = l0;
                while (l1 < n_phys) {
                    int want_l = (resolved == XELLM_REPACK_EXPS_ALL) ||
                                 (m->cfg.arch == ARCH_INKLING2_LOOP && l1 >= m->cfg.loop_start && l1 < m->cfg.loop_end);
                    size_t l_qs = 0, l_d = 0;
                    if (want_l) {
                        qexps *qes[2] = { &m->layer[l1].ffn_gate_up_exps, &m->layer[l1].ffn_down_exps };
                        for (int q = 0; q < 2; q++) {
                            if (!qes[q]->w || !xellm_qexps_rp_supported(qes[q]->type)) continue;
                            size_t qs_s, d_s;
                            xellm_qexps_rp_strides(qes[q], &qs_s, &d_s);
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
                    void *slab = xellm_gpu_alloc_host(alloc_b, align, &is_gpu);
                    if (!slab) { xellm_model_close(m); ERR("out of memory repacking expert weights"); }
                    m->exp_rp_slabs[n_eslabs] = slab;
                    m->exp_rp_slab_bytes[n_eslabs] = alloc_b;
                    m->exp_rp_slab_gpu[n_eslabs] = is_gpu;
                    m->n_exp_rp_slabs = n_eslabs + 1;
                    m->exp_rp_bytes += alloc_b;
                }
                LOAD_PROG("alloc_exps", l1, n_phys);
                n_eslabs++;
                l0 = l1;
            }
            if (m->n_exp_rp_slabs > 0) {
                m->exp_rp_is_gpu = 1;
                for (int s = 0; s < n_eslabs; s++) {
                    if (m->exp_rp_slabs[s] && !m->exp_rp_slab_gpu[s]) { m->exp_rp_is_gpu = 0; break; }
                }
            }
            repack_expert_entry *eent = malloc(sizeof(repack_expert_entry) * (size_t)(n_phys * 2 + 1));
            if (!eent) { xellm_model_close(m); ERR("out of memory"); }
            int n_eent = 0, tot_exps = 0;
            int el_start = 0;
            for (int s = 0; s < n_eslabs; s++) {
                if (m->exp_rp_slabs[s]) {
                    size_t qs_b = ((exp_slab_qs[s] ? exp_slab_qs[s] : 64) + 4095) & ~(size_t)4095;
                    uint8_t *qs_cur = (uint8_t *)m->exp_rp_slabs[s];
                    uint16_t *d_cur = (uint16_t *)((uint8_t *)m->exp_rp_slabs[s] + qs_b);
                    for (int l = el_start; l < exp_slab_end[s]; l++) {
                        int want_l = (resolved == XELLM_REPACK_EXPS_ALL) ||
                                     (m->cfg.arch == ARCH_INKLING2_LOOP && l >= m->cfg.loop_start && l < m->cfg.loop_end);
                        if (!want_l) continue;
                        qexps *qes[2] = { &m->layer[l].ffn_gate_up_exps, &m->layer[l].ffn_down_exps };
                        for (int q = 0; q < 2; q++) {
                            if (!qes[q]->w || !xellm_qexps_rp_supported(qes[q]->type)) continue;
                            size_t qs_s, d_s;
                            xellm_qexps_rp_strides(qes[q], &qs_s, &d_s);
                            qes[q]->rp_qs = qs_cur;
                            qes[q]->rp_d  = d_cur;
                            qes[q]->rp_qs_stride = qs_s;
                            qes[q]->rp_d_stride  = d_s;
                            qs_cur += (size_t)qes[q]->n_exp * qs_s;
                            d_cur  += (size_t)qes[q]->n_exp * d_s;
                            eent[n_eent++] = (repack_expert_entry){ qes[q] };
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
                    repack_expert_ctx erc = { eent, n_eent, tot_exps, erp, 0, 0, progress_cb, progress_user };
                    pool_run(erp, xellm_repack_exp_job, &erc);
                    pool_destroy(erp);
                } else {
                    for (int i = 0; i < n_eent; i++) {
                        for (int e_id = 0; e_id < eent[i].qe->n_exp; e_id++)
                            xellm_repack_exp_one(eent[i].qe, e_id);
                    }
                }
                LOAD_PROG("repack_exps", tot_exps, tot_exps);
                for (int i = 0; i < n_eent; i++) xellm_evict_repacked_qexps(g, eent[i].qe);
            }
            free(eent);
        }
    }

    LOAD_PROG("vectors", 0, n_phys > 0 ? n_phys : 1);

    {
        const int E = m->cfg.n_embd, K = m->cfg.conv_k;
        const int Hv = m->cfg.ssm_dt_rank, S = m->cfg.ssm_d_state, CC = m->cfg.ssm_conv_channels;
        size_t n_floats = (size_t)E;
        if (is_ink) {
            const int H = m->cfg.n_head, R = m->cfg.n_rel, NE = m->cfg.n_expert, rank = m->cfg.loop_gate_rank;
            n_floats += 2 * (size_t)E; /* tok_embd_norm, output_res_query */
            for (int l = 0; l < n_phys; l++) {
                const int D = xellm_layer_head_dim(&m->cfg, l);
                const int KV = xellm_layer_kv_head(&m->cfg, l);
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
                    n_floats += 2 * (size_t)xellm_layer_head_dim(&m->cfg, l);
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
                else n_floats += 2 * (size_t)xellm_layer_head_dim(&m->cfg, l);
            }
        }
        float *vb = (float *)xellm_gpu_alloc_host(n_floats * sizeof(float), 4096, &m->vec_is_gpu);
        if (vb) {
            m->vec_buf = vb;
            m->vec_bytes = n_floats * sizeof(float);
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
                    xellm_layer *y = &m->layer[l];
                    const int D = xellm_layer_head_dim(&m->cfg, l);
                    const int KV = xellm_layer_kv_head(&m->cfg, l);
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
                    LOAD_PROG("vectors", l + 1, n_phys);
                }
            } else if (is_q4) {
                const int hc_dim = m->cfg.hc_count * E;
                const int NE = m->cfg.n_expert;
                COPY_VEC(m->hc_head_norm, hc_dim);
                for (int l = 0; l < n_phys; l++) {
                    xellm_layer *y = &m->layer[l];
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
                        int dl = xellm_layer_head_dim(&m->cfg, l);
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
                    LOAD_PROG("vectors", l + 1, n_phys);
                }
            } else {
                for (int l = 0; l < n_phys; l++) {
                    xellm_layer *y = &m->layer[l];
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
                        int dl = xellm_layer_head_dim(&m->cfg, l);
                        COPY_VEC(y->q_norm, dl);
                        COPY_VEC(y->k_norm, dl);
                    }
                    LOAD_PROG("vectors", l + 1, n_phys);
                }
            }
            #undef COPY_VEC
        }
    }
    LOAD_PROG("vectors", n_phys > 0 ? n_phys : 1, n_phys > 0 ? n_phys : 1);
    for (int il = n_phys; il < m->cfg.n_layer; il++) {
        m->layer[il] = m->layer[xellm_layer_phys(&m->cfg, il)];
    }
    if (bonsai_bind(m, err, cap)) { xellm_model_close(m); return 1; }
    #undef LOAD_PROG
    return 0;
}


void xellm_model_close(xellm_model *m) {
    xellm_mtp_close(&m->mtp);
    xellm_gpu_free_host(m->had_sign_data, m->had_sign_is_gpu);
    for (int s = 0; s < m->n_repack_slabs; s++)
        xellm_gpu_free_host(m->repack_slabs[s], m->repack_slab_gpu[s]);
    for (int s = 0; s < m->n_exp_rp_slabs; s++)
        xellm_gpu_free_host(m->exp_rp_slabs[s], m->exp_rp_slab_gpu[s]);
    if (m->fp16_b_buf) xellm_gpu_free_host(m->fp16_b_buf, m->fp16_b_is_gpu);
    if (m->vec_buf) xellm_gpu_free_host(m->vec_buf, m->vec_is_gpu);
    if (m->conv_buf) xellm_gpu_free_host(m->conv_buf, m->conv_is_gpu);
    free(m->ple_conv_buf);
    for (int l = 0; l < m->cfg.n_layer; l++)
        for (int k = 0; k < 2; k++) free(m->gdn_gate_buf[l][k]);
    if (m->owns_gguf) gguf_close(&m->gguf);
    memset(m, 0, sizeof *m);
}

size_t xellm_model_weight_bytes(const xellm_model *m) {
    size_t s = 0;
    for (uint64_t i = 0; i < m->gguf.n_tensors; i++) s += m->gguf.tensors[i].nbytes;
    return s;
}

static void mem_accum_qexps(const qexps *qe, size_t *total, size_t *mmap_bytes) {
    if (!qe->w || qe->n_exp <= 0 || qe->expert_bytes == 0) return;
    size_t raw = (size_t)qe->n_exp * qe->expert_bytes;
    *total += raw;
    if (!qe->rp_qs) *mmap_bytes += raw;
}

void xellm_model_mem_breakdown(const xellm_model *m, xellm_model_mem_stats *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!m) return;

    out->gguf_weight_bytes = xellm_model_weight_bytes(m);
    size_t head_rp = m->output_repack_bytes <= m->repack_bytes ? m->output_repack_bytes : 0;
    out->ram_head_bytes = head_rp;
    out->ram_trunk_bytes = (m->repack_bytes - head_rp) + m->fp16_b_bytes +
                           m->vec_bytes + m->conv_bytes + m->gdn_gate_bytes + m->ple_conv_bytes;
    out->ram_moe_bytes = m->exp_rp_bytes;
    out->ram_mtp_bytes = m->mtp.repack_bytes;

    const gguf_tensor *emb_t = gguf_find_tensor(&m->gguf, "token_embd.weight");
    if (emb_t) out->mmap_embd_bytes = emb_t->nbytes;
    const gguf_tensor *ple_t = gguf_find_tensor(&m->gguf, "per_layer_token_embd.weight");
    if (ple_t) out->mmap_ple_bytes = ple_t->nbytes;
    const gguf_tensor *out_t = gguf_find_tensor(&m->gguf, "output.weight");
    if (out_t && !m->output_qm.qs) out->mmap_other_bytes += out_t->nbytes;

    int n_phys = m->cfg.n_phys_layer > 0 ? m->cfg.n_phys_layer : m->cfg.n_layer;
    for (int l = 0; l < n_phys; l++) {
        const xellm_layer *y = &m->layer[l];
        mem_accum_qexps(&y->ffn_gate_up_exps, &out->moe_total_bytes, &out->mmap_moe_bytes);
        mem_accum_qexps(&y->ffn_gate_exps,    &out->moe_total_bytes, &out->mmap_moe_bytes);
        mem_accum_qexps(&y->ffn_up_exps,      &out->moe_total_bytes, &out->mmap_moe_bytes);
        mem_accum_qexps(&y->ffn_down_exps,    &out->moe_total_bytes, &out->mmap_moe_bytes);
    }
    if (m->cfg.n_expert > 0 && m->cfg.n_expert_used > 0) {
        out->moe_n_expert = m->cfg.n_expert;
        out->moe_n_active = m->cfg.n_expert_used;
        out->moe_active_bytes = (size_t)(((unsigned __int128)out->moe_total_bytes * (unsigned)m->cfg.n_expert_used) / (unsigned)m->cfg.n_expert);
        out->mmap_moe_active_bytes = (size_t)(((unsigned __int128)out->mmap_moe_bytes * (unsigned)m->cfg.n_expert_used) / (unsigned)m->cfg.n_expert);
    }

    out->ram_total_bytes = out->ram_trunk_bytes + out->ram_head_bytes +
                           out->ram_moe_bytes + out->ram_mtp_bytes;
    out->mmap_total_bytes = out->mmap_embd_bytes + out->mmap_ple_bytes +
                            out->mmap_moe_bytes + out->mmap_other_bytes;
}

void xellm_model_describe(const xellm_model *m, FILE *out) {
    const xellm_config *c = &m->cfg;
    const char *aname = xellm_arch_profile_for(m)->name;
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
            (double)xellm_model_weight_bytes(m) / 1048576.0, (double)m->repack_bytes / 1048576.0);
    if (m->exp_rp_bytes > 0) {
        const char *rm = m->repack_exps_mode == XELLM_REPACK_EXPS_CORE ? "core" :
                         m->repack_exps_mode == XELLM_REPACK_EXPS_ALL  ? "all"  : "on";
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
