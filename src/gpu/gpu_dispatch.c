#include "gpu_int.h"

#if defined(XELLM_HAVE_GPU)

typedef struct {
    int qtype;
    int max_tok;
    size_t krn_off;
    uint16_t rtile;
    uint16_t ttile;
    uint8_t swap_xy;
    uint8_t needs_d;
} gpu_mm_entry;

#define MM_E(qt, mt, fld, rt, tt, sw, nd) { (qt), (mt), offsetof(struct xellm_gpu, fld), (rt), (tt), (sw), (nd) }
#define MM_Q4_ALL(qt, k8, k16, k32, k64, nd) \
    MM_E(qt, 8,         k8,  64,  8,  0, nd), \
    MM_E(qt, 16,        k16, 128, 16, 0, nd), \
    MM_E(qt, 32,        k32, 128, 32, 0, nd), \
    MM_E(qt, INT32_MAX, k64, 256, 64, 1, nd)
#define MM_F16_3(qt, k8, k16, k64, nd) \
    MM_E(qt, 8,         k8,  64,  8,  0, nd), \
    MM_E(qt, 16,        k16, 128, 16, 0, nd), \
    MM_E(qt, INT32_MAX, k64, 256, 64, 0, nd)

static const gpu_mm_entry g_mm_q8_tbl[] = {
    MM_Q4_ALL(GT_Q8_0, krn_q8_8,   krn_q8_16,   krn_q8_32,   krn_q8_64,   1),
    MM_Q4_ALL(GT_Q4_1, krn_q4_1_8, krn_q4_1_16, krn_q4_1_32, krn_q4_1_64, 1),
    MM_Q4_ALL(GT_Q4_K, krn_q4_1_8, krn_q4_1_16, krn_q4_1_32, krn_q4_1_64, 1),
    MM_Q4_ALL(GT_Q5_K, krn_q5_k_8, krn_q5_k_16, krn_q5_k_32, krn_q5_k_64, 1),
    MM_Q4_ALL(GT_Q4_0, krn8,       krn16,       krn32,       krn64,       1),
    MM_E(GT_PTQ1_0, INT32_MAX, krn_ptq1_0_64, 256, 64, 1, 1),
};

static const gpu_mm_entry g_mm_f16_tbl[] = {
    MM_F16_3(GT_BF16,   krn_bf16_f16_8,   krn_bf16_f16_16,   krn_bf16_f16_64,   0),
    MM_E(GT_Q4_0,   INT32_MAX, krn_q4_f16_64,     256, 64, 0, 1),
    MM_F16_3(GT_Q4_1,   krn_q4_1_f16_8,   krn_q4_1_f16_16,   krn_q4_1_f16_64,   1),
    MM_F16_3(GT_Q4_K,   krn_q4_1_f16_8,   krn_q4_1_f16_16,   krn_q4_1_f16_64,   1),
    MM_E(GT_Q5_K,   INT32_MAX, krn_q5_k_f16_64,   256, 64, 0, 1),
    MM_F16_3(GT_Q6_K,   krn_q6_k_f16_8,     krn_q6_k_f16_16,     krn_q6_k_f16_64,     1),
    MM_F16_3(GT_Q8_0,   krn_q8_f16_8,     krn_q8_f16_16,     krn_q8_f16_64,     1),
    MM_F16_3(GT_IQ4_NL, krn_iq4_nl_f16_8, krn_iq4_nl_f16_16, krn_iq4_nl_f16_64, 1),
    MM_F16_3(GT_IQ4_XS, krn_iq4_nl_f16_8, krn_iq4_nl_f16_16, krn_iq4_nl_f16_64, 1),
    MM_F16_3(GT_NVFP4,  krn_nvfp4_f16_8,  krn_nvfp4_f16_16,  krn_nvfp4_f16_64,  1),
    MM_E(GT_PTQ1_0, INT32_MAX, krn_ptq1_0_f16_64, 256, 64, 1, 1),
};

static const gpu_mm_entry g_mm_f32_tbl[] = {
    MM_E(GT_Q4_0,   INT32_MAX, krn_q4_f32_64,     256, 64, 0, 1),
    MM_E(GT_Q4_1,   INT32_MAX, krn_q4_1_f32_64,   256, 64, 0, 1),
    MM_E(GT_Q4_K,   INT32_MAX, krn_q4_1_f32_64,   256, 64, 0, 1),
    MM_E(GT_Q5_K,   INT32_MAX, krn_q5_k_f32_64,   256, 64, 0, 1),
    MM_E(GT_Q8_0,   INT32_MAX, krn_q8_f32_64,     256, 64, 0, 1),
    MM_E(GT_PTQ1_0, INT32_MAX, krn_ptq1_0_f32_64, 256, 64, 0, 1),
};

static const gpu_mm_entry *gpu_mm_lookup(const gpu_mm_entry *tbl, size_t n, int qtype, int n_tok) {
    for (size_t i = 0; i < n; i++) {
        if (tbl[i].qtype == qtype && n_tok <= tbl[i].max_tok) return &tbl[i];
    }
    return NULL;
}

static int gpu_mm_launch_4(xellm_gpu *g, const gpu_mm_entry *e, int check_qs,
                           const mm_task *tasks, int n_tasks,
                           const void *act, int32_t act_stride, int n_tok, int do_barrier) {
    if (!e) return -1;
    ze_kernel_handle_t krn = *(const ze_kernel_handle_t *)((const char *)g + e->krn_off);
    if (!krn) return -1;
    const void *wqs[4] = {0}, *wd[4] = {0};
    void *y[4] = {0};
    int32_t wg_end[4] = {0}, out_rows[4] = {0}, ldy[4] = {0}, cum_wg = 0;
    for (int i = 0; i < 4; i++) {
        const mm_task *t = &tasks[i < n_tasks ? i : 0];
        if (i < n_tasks && check_qs && (!t->m->qs || (e->needs_d && !t->m->d))) return -1;
        wqs[i] = t->m->qs;
        wd[i]  = t->m->d;
        y[i]   = t->y;
        out_rows[i] = i < n_tasks ? t->m->out : 0;
        ldy[i]      = t->ld;
        if (i < n_tasks) cum_wg += (t->m->out + e->rtile - 1) / e->rtile;
        wg_end[i] = cum_wg;
    }
    if (cum_wg <= 0) return 0;
    int32_t nb = tasks[0].m->in / QK, nt = n_tok;
    for (uint32_t i = 0; i < 4; i++) {
        ZE_PTR(krn, i * 3 + 0, wqs[i]);
        ZE_PTR(krn, i * 3 + 1, wd[i]);
        ZE_PTR(krn, i * 3 + 2, y[i]);
    }
    ZE_PTR(krn, 12, act);
    g_ze.KernelSetArgumentValue(krn, 13, sizeof(wg_end), wg_end);
    g_ze.KernelSetArgumentValue(krn, 14, sizeof(out_rows), out_rows);
    g_ze.KernelSetArgumentValue(krn, 15, sizeof(ldy), ldy);
    ZE_ARG(krn, 16, nb);
    ZE_ARG(krn, 17, act_stride);
    ZE_ARG(krn, 18, nt);
    uint32_t tw = (uint32_t)((n_tok + e->ttile - 1) / e->ttile);
    ZE_LAUNCH(g, krn, e->swap_xy ? tw : (uint32_t)cum_wg, e->swap_xy ? (uint32_t)cum_wg : tw, 1);
    return do_barrier ? xellm_gpu_barrier(g) : 0;
}

typedef int (*gpu_mm_batch_fn)(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                               const void *act, int act_ld, int n_tok, int do_barrier);

static int gpu_mm_dispatch_tasks(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                                 const void *act, int act_ld, int n_tok, int do_barrier,
                                 gpu_mm_batch_fn batch_fn) {
    if (!g || n_tasks < 1 || n_tasks > 4 || n_tok < 1) return -1;
    int done[4] = { 0 };
    for (int i = 0; i < n_tasks; i++) {
        if (done[i]) continue;
        mm_task sub[4];
        int ns = 0;
        for (int j = i; j < n_tasks; j++) {
            if (!done[j] && tasks[j].m->type == tasks[i].m->type) {
                sub[ns++] = tasks[j];
                done[j] = 1;
            }
        }
        if (batch_fn(g, sub, ns, act, act_ld, n_tok, do_barrier) != 0) return -1;
    }
    return 0;
}

int xellm_gpu_ptq1_0_ngen_ok(const xellm_gpu *g, int n_tok) {
    if (!g) return 0;
    if (g->krn_ptq1_0_ngen_64 && n_tok >= 64 && (n_tok % 64) == 0) return 1;
    if (g->krn_ptq1_0_ngen_32 && n_tok >= 32 && (n_tok % 32) == 0) return 1;
    return 0;
}

static int gpu_mm_same_type(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                            const void *qa, int qstride, int n_tok, int do_barrier) {
    int mtype = tasks[0].m->type;
    if (mtype == GT_PTQ1_0) {
        int wg_m = 0;
        ze_kernel_handle_t ngen_krn = NULL;
        if (g->krn_ptq1_0_ngen_64 && n_tok >= 64 && (n_tok % 64) == 0) {
            ngen_krn = g->krn_ptq1_0_ngen_64;
            wg_m = 64;
        } else if (g->krn_ptq1_0_ngen_32 && n_tok >= 32 && (n_tok % 32) == 0) {
            ngen_krn = g->krn_ptq1_0_ngen_32;
            wg_m = 32;
        }
        if (ngen_krn && (tasks[0].m->in % 128) == 0) {
            int all_ok = 1;
            for (int i = 0; i < n_tasks; i++) {
                const mm_task *t = &tasks[i];
                if (!t->m->qs || !t->m->d || (t->m->out % 128) != 0 || t->m->in != tasks[0].m->in) {
                    all_ok = 0;
                    break;
                }
            }
            if (all_ok) {
                int32_t m32 = n_tok, k32 = tasks[0].m->in;
                int32_t qsb32 = qstride * (int32_t)sizeof(block_q8_128);
                for (int i = 0; i < n_tasks; i++) {
                    const mm_task *t = &tasks[i];
                    int32_t n32 = t->m->out, ld_c32 = t->ld;
                    ZE_PTR(ngen_krn, 0, qa);
                    ZE_PTR(ngen_krn, 1, t->m->qs);
                    ZE_PTR(ngen_krn, 2, t->m->d);
                    ZE_PTR(ngen_krn, 3, t->y);
                    ZE_ARG(ngen_krn, 4, m32);
                    ZE_ARG(ngen_krn, 5, n32);
                    ZE_ARG(ngen_krn, 6, k32);
                    ZE_ARG(ngen_krn, 7, qsb32);
                    ZE_ARG(ngen_krn, 8, ld_c32);
                    ZE_LAUNCH(g, ngen_krn, (uint32_t)(n_tok / wg_m), (uint32_t)(t->m->out / 128), 1);
                }
                return do_barrier ? xellm_gpu_barrier(g) : 0;
            }
        }
    }
    const gpu_mm_entry *e = gpu_mm_lookup(g_mm_q8_tbl, sizeof(g_mm_q8_tbl) / sizeof(g_mm_q8_tbl[0]), mtype, n_tok);
    int32_t qsb = qstride * (int32_t)(mtype == GT_PTQ1_0 ? sizeof(block_q8_128) : sizeof(block_q8));
    return gpu_mm_launch_4(g, e, 1, tasks, n_tasks, qa, qsb, n_tok, do_barrier);
}

int xellm_gpu_mm_async(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                     const block_q8 *qa, int qstride, int n_tok) {
    return gpu_mm_dispatch_tasks(g, tasks, n_tasks, qa, qstride, n_tok, 1, gpu_mm_same_type);
}

int xellm_gpu_mm(xellm_gpu *g, const mm_task *tasks, int n_tasks,
               const block_q8 *qa, int qstride, int n_tok) {
    if (xellm_gpu_mm_async(g, tasks, n_tasks, qa, qstride, n_tok) != 0) return -1;
    return xellm_gpu_sync(g);
}

int xellm_gpu_gemm_q4_gate_up_act_async(xellm_gpu *g,
                                      const void *wqs_gate, const void *wd_gate,
                                      const void *wqs_up,   const void *wd_up,
                                      const block_q8 *qa, int qstride,
                                      block_q8 *qa_out, int qstride_out,
                                      int n_tok, int K, int FF, int act_type) {
    const int use8 = (n_tok <= 8 && g->krn_q4_gate_up_act_8 != NULL);
    ze_kernel_handle_t krn = use8 ? g->krn_q4_gate_up_act_8 : g->krn_q4_gate_up_act_64;
    if (!g || !krn || n_tok < 1 || (K % QK) != 0 || FF < 1 || (FF % QK) != 0) return -1;
    int32_t qsb_out = qstride_out * (int32_t)sizeof(block_q8);
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    int32_t nt = n_tok, nb = K / QK, ff = FF, act = act_type;
    ZE_PTR(krn, 0, wqs_gate);
    ZE_PTR(krn, 1, wd_gate);
    ZE_PTR(krn, 2, wqs_up);
    ZE_PTR(krn, 3, wd_up);
    ZE_PTR(krn, 4, qa);
    ZE_PTR(krn, 5, qa_out);
    ZE_ARG(krn, 6, qsb_out);
    ZE_ARG(krn, 7, qsb);
    ZE_ARG(krn, 8, nt);
    ZE_ARG(krn, 9, nb);
    ZE_ARG(krn, 10, ff);
    ZE_ARG(krn, 11, act);
    ze_group_count_t gc = use8
        ? (ze_group_count_t){ (uint32_t)((n_tok + 7) / 8),  (uint32_t)((FF + 63) / 64),   1 }
        : (ze_group_count_t){ (uint32_t)((n_tok + 63) / 64), (uint32_t)((FF + 127) / 128), 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    return xellm_gpu_barrier(g);
}

static int gpu_norm_quant(xellm_gpu *g, const float *x, int ldx, const float *w,
                          block_q8 *qa, int qstride, int n_tok, int E, float eps, float *hidden) {
    if (!g || !g->krn_norm_quant || n_tok < 1) return -1;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    int32_t nt = n_tok, e_dim = E, ld = ldx;
    ZE_PTR(g->krn_norm_quant, 0, x);
    ZE_ARG(g->krn_norm_quant, 1, ld);
    ZE_PTR(g->krn_norm_quant, 2, w);
    ZE_PTR(g->krn_norm_quant, 3, qa);
    ZE_ARG(g->krn_norm_quant, 4, qsb);
    ZE_ARG(g->krn_norm_quant, 5, nt);
    ZE_ARG(g->krn_norm_quant, 6, e_dim);
    ZE_ARG(g->krn_norm_quant, 7, eps);
    ZE_PTR(g->krn_norm_quant, 8, hidden);
    ZE_LAUNCH_B(g, g->krn_norm_quant, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_rmsnorm_quant(xellm_gpu *g, const float *x, int ldx, const float *w,
                          block_q8 *qa, int qstride, int n_tok, int E, float eps) {
    return gpu_norm_quant(g, x, ldx, w, qa, qstride, n_tok, E, eps, NULL);
}

int xellm_gpu_head_norm_quant(xellm_gpu *g, const float *x, int ldx, const float *w,
                            block_q8 *qa, float *hidden, int n_tok, int E, float eps) {
    return gpu_norm_quant(g, x, ldx, w, qa, E / QK, n_tok, E, eps, hidden);
}

static double head_clock_ms(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec * 1e3 + now.tv_nsec * 1e-6;
}

static int prepare_compact_head(xellm_gpu *g, const qmat *m) {
    if (g->compact_weights)
        return g->compact_source == m->w && g->compact_in == m->in && g->compact_out == m->out;
    if (!m->w) return 0;
    const int blocks = m->in / 256;
    const size_t groups = ((size_t)m->out + 7) / 8;
    const size_t bytes = groups * blocks * 384 * sizeof(uint32_t);
    ze_host_mem_alloc_desc_t desc = { .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC };
    void *storage = NULL;
    if (g_ze.MemAllocHost(g_ze.ctx, &desc, bytes, 4096, &storage) != ZE_RESULT_SUCCESS)
        return 0;
    const block_q6_K *src = m->w;
    uint32_t *dst = storage;
    for (size_t group = 0; group < groups; group++) {
        for (int b = 0; b < blocks; b++) {
            for (int lane = 0; lane < 8; lane++) {
                const size_t row = group * 8 + lane;
                if (row >= (size_t)m->out) continue;
                const block_q6_K *block = src + row * blocks + b;
                const uint8_t *bits = (const uint8_t *)block;
                for (int word = 0; word < 48; word++)
                    memcpy(dst + word * 8 + lane, bits + word * 4, 4);
            }
            dst += 384;
        }
    }
    g->compact_weights = storage;
    g->compact_source = m->w;
    g->compact_in = m->in;
    g->compact_out = m->out;
    return 1;
}

static void init_head_timing(xellm_gpu *g) {
    if (!g_ze.EventQueryKernelTimestamp || !g_ze.EventPoolCreate || !g_ze.EventPoolDestroy ||
        !g_ze.EventCreate || !g_ze.EventDestroy || !g_ze.EventHostReset) return;
    g->head_properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
    if (g_ze.DeviceGetProperties(g_ze.dev, &g->head_properties) != ZE_RESULT_SUCCESS ||
        !g->head_properties.timerResolution || !g->head_properties.kernelTimestampValidBits) return;
    ze_event_pool_desc_t pool = { .stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
        .flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP, .count = 1 };
    if (g_ze.EventPoolCreate(g_ze.ctx, &pool, 1, &g_ze.dev, &g->head_event_pool) != ZE_RESULT_SUCCESS) return;
    ze_event_desc_t event = { .stype = ZE_STRUCTURE_TYPE_EVENT_DESC, .signal = ZE_EVENT_SCOPE_FLAG_HOST };
    g_ze.EventCreate(g->head_event_pool, &event, &g->head_event);
}

int xellm_gpu_gemv_q6_k_q8(xellm_gpu *g, const qmat *m, const block_q8 *qa, float *y) {
    if (!g || !m || m->type != GT_Q6_K || !m->qs || !m->d ||
        !qa || !y || m->in <= 0 || m->in % 256 != 0 || m->out <= 0) return -1;
    if (g->head_calls++ == 0) {
        const char *variant = getenv("XELLM_QWEN4_HEAD_VARIANT");
        if (variant && strcmp(variant, "compact") == 0) g->head_variant = 1;
        if (variant && strcmp(variant, "two-rows") == 0) g->head_variant = 2;
        const char *timing = getenv("XELLM_QWEN4_HEAD_TIMING");
        if (timing && strcmp(timing, "1") == 0) {
            g->head_timing = 1;
            init_head_timing(g);
        }
    }
    ze_kernel_handle_t krn = g->krn_q6_k_q8_gemv;
    const void *weights = m->qs;
    unsigned rows_per_wg = 64;
    if (g->head_variant == 1) {
        if (!g->krn_q6_k_compact || !prepare_compact_head(g, m)) return -1;
        krn = g->krn_q6_k_compact;
        weights = g->compact_weights;
    } else if (g->head_variant == 2) {
        krn = g->krn_q6_k_two_rows;
        rows_per_wg = 128;
    }
    if (!krn) return -1;
    const int32_t nb = m->in / QK, rows = m->out;
    if (g_ze.KernelSetArgumentValue(krn, 0, sizeof(weights), &weights) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetArgumentValue(krn, 1, sizeof(m->d), &m->d) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetArgumentValue(krn, 2, sizeof(qa), &qa) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetArgumentValue(krn, 3, sizeof(y), &y) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetArgumentValue(krn, 4, sizeof(nb), &nb) != ZE_RESULT_SUCCESS ||
        g_ze.KernelSetArgumentValue(krn, 5, sizeof(rows), &rows) != ZE_RESULT_SUCCESS) return -1;
    ze_group_count_t gc = { ((uint32_t)rows + rows_per_wg - 1) / rows_per_wg, 1, 1 };
    /* Sample a second dispatch while the same weights and GPU are warm. */
    const int sample = g->head_timing && g->head_calls % 64 == 0;
    for (int pass = 0; pass < (sample ? 2 : 1); pass++) {
        ze_event_handle_t event = sample ? g->head_event : NULL;
        if (event && g_ze.EventHostReset(event) != ZE_RESULT_SUCCESS) event = NULL;
        const double start = sample ? head_clock_ms() : 0.0;
        if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, event, 0, NULL) != ZE_RESULT_SUCCESS ||
            xellm_gpu_sync(g) != 0) return -1;
        if (sample) {
            const double wall = head_clock_ms() - start;
            ze_kernel_timestamp_result_t timestamps;
            double kernel = -1.0;
            if (event && g_ze.EventQueryKernelTimestamp(event, &timestamps) == ZE_RESULT_SUCCESS) {
                const unsigned bits = g->head_properties.kernelTimestampValidBits;
                const uint64_t mask = bits >= 64 ? UINT64_MAX : (UINT64_C(1) << bits) - 1;
                const uint64_t ticks = (timestamps.global.kernelEnd - timestamps.global.kernelStart) & mask;
                kernel = (double)ticks * 1e3 / g->head_properties.timerResolution;
            }
            fprintf(stderr, "head timing pass=%d kernel_ms=%.4f submit_wait_ms=%.4f\n", pass, kernel, wall);
        }
    }
    return 0;
}

int xellm_gpu_softcap(xellm_gpu *g, float *logits, int n_tok, int vocab, float softcap) {
    if (!g || !g->krn_head_softcap || n_tok < 1 || vocab < 1) return -1;
    if (softcap <= 0.0f) return 0;
    int32_t nt = n_tok, v = vocab;
    ZE_PTR(g->krn_head_softcap, 0, logits);
    ZE_ARG(g->krn_head_softcap, 1, v);
    ZE_ARG(g->krn_head_softcap, 2, nt);
    ZE_ARG(g->krn_head_softcap, 3, softcap);
    ZE_LAUNCH_B(g, g->krn_head_softcap, (uint32_t)((vocab + 63) / 64), (uint32_t)n_tok, 1);
}

int xellm_gpu_act_mul_quant(xellm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                          block_q8 *qa, int qstride, int n_tok, int FF, int act_type) {
    if (!g || !g->krn_silu_mul_quant || n_tok < 1) return -1;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    int32_t nt = n_tok, ff_dim = FF, ldg = ld_gate, ldu = ld_up, act = act_type;
    ZE_PTR(g->krn_silu_mul_quant, 0, gate);
    ZE_ARG(g->krn_silu_mul_quant, 1, ldg);
    ZE_PTR(g->krn_silu_mul_quant, 2, up);
    ZE_ARG(g->krn_silu_mul_quant, 3, ldu);
    ZE_PTR(g->krn_silu_mul_quant, 4, qa);
    ZE_ARG(g->krn_silu_mul_quant, 5, qsb);
    ZE_ARG(g->krn_silu_mul_quant, 6, nt);
    ZE_ARG(g->krn_silu_mul_quant, 7, ff_dim);
    ZE_ARG(g->krn_silu_mul_quant, 8, act);
    ZE_LAUNCH_B(g, g->krn_silu_mul_quant, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_silu_mul_quant(xellm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                           block_q8 *qa, int qstride, int n_tok, int FF) {
    return xellm_gpu_act_mul_quant(g, gate, ld_gate, up, ld_up, qa, qstride, n_tok, FF, 0);
}

int xellm_gpu_postnorm_res_scale(xellm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                               const float *w, int n_tok, int E, float eps, float out_scale) {
    if (!g || !g->krn_postnorm_res || n_tok < 1) return -1;
    int32_t nt = n_tok, e_dim = E, ld_x = ldx, ldr = ld_res;
    ZE_PTR(g->krn_postnorm_res, 0, x);
    ZE_ARG(g->krn_postnorm_res, 1, ld_x);
    ZE_PTR(g->krn_postnorm_res, 2, res);
    ZE_ARG(g->krn_postnorm_res, 3, ldr);
    ZE_PTR(g->krn_postnorm_res, 4, w);
    ZE_ARG(g->krn_postnorm_res, 5, nt);
    ZE_ARG(g->krn_postnorm_res, 6, e_dim);
    ZE_ARG(g->krn_postnorm_res, 7, eps);
    ZE_ARG(g->krn_postnorm_res, 8, out_scale);
    ZE_LAUNCH_B(g, g->krn_postnorm_res, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_postnorm_res(xellm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                         const float *w, int n_tok, int E, float eps) {
    return xellm_gpu_postnorm_res_scale(g, x, ldx, res, ld_res, w, n_tok, E, eps, 1.0f);
}

int xellm_gpu_fused_add_rmsnorm_q8(xellm_gpu *g, float *x, int ldx, const float *res, int ld_res,
                                 const float *post_w, const float *next_w,
                                 block_q8 *qa, int qstride, int n_tok, int E, float eps, float out_scale) {
    if ((E & 31) != 0 || !g || !g->krn_fused_add_rmsnorm_q8 || n_tok < 1) return -1;
    int ld_x = ldx, ldr = ld_res, qs_bytes = qstride * (int)sizeof(block_q8), nt = n_tok, e_dim = E;
    ZE_PTR(g->krn_fused_add_rmsnorm_q8, 0, x);
    ZE_ARG(g->krn_fused_add_rmsnorm_q8, 1, ld_x);
    ZE_PTR(g->krn_fused_add_rmsnorm_q8, 2, res);
    ZE_ARG(g->krn_fused_add_rmsnorm_q8, 3, ldr);
    ZE_PTR(g->krn_fused_add_rmsnorm_q8, 4, post_w);
    ZE_PTR(g->krn_fused_add_rmsnorm_q8, 5, next_w);
    ZE_PTR(g->krn_fused_add_rmsnorm_q8, 6, qa);
    ZE_ARG(g->krn_fused_add_rmsnorm_q8, 7, qs_bytes);
    ZE_ARG(g->krn_fused_add_rmsnorm_q8, 8, nt);
    ZE_ARG(g->krn_fused_add_rmsnorm_q8, 9, e_dim);
    ZE_ARG(g->krn_fused_add_rmsnorm_q8, 10, eps);
    ZE_ARG(g->krn_fused_add_rmsnorm_q8, 11, out_scale);
    ZE_LAUNCH(g, g->krn_fused_add_rmsnorm_q8, (uint32_t)n_tok, 1, 1);
    return 0;
}

int xellm_gpu_quant(xellm_gpu *g, const float *src, int ld_src,
                  block_q8 *qa, int qstride, int n_tok, int K) {
    if (!g || !g->krn_quant_q8 || n_tok < 1) return -1;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    int32_t nt = n_tok, k_dim = K, ld = ld_src;
    ZE_PTR(g->krn_quant_q8, 0, src);
    ZE_ARG(g->krn_quant_q8, 1, ld);
    ZE_PTR(g->krn_quant_q8, 2, qa);
    ZE_ARG(g->krn_quant_q8, 3, qsb);
    ZE_ARG(g->krn_quant_q8, 4, nt);
    ZE_ARG(g->krn_quant_q8, 5, k_dim);
    ZE_LAUNCH_B(g, g->krn_quant_q8, (uint32_t)n_tok, 1, 1);
}

static int gpu_short_conv_impl(xellm_gpu *g, const float *in, int ld_in, void *out, int ld_out,
                               float *conv_state, const float *conv_w, int n_tok, int E, int K,
                               int out_f32) {
    if (!g || !g->krn_short_conv || n_tok < 1) return -1;
    int32_t nt = n_tok, e_dim = E, k_dim = K, ldi = ld_in, ldo = ld_out, f32_flag = out_f32;
    ZE_PTR(g->krn_short_conv, 0, in);
    ZE_ARG(g->krn_short_conv, 1, ldi);
    ZE_PTR(g->krn_short_conv, 2, out);
    ZE_ARG(g->krn_short_conv, 3, ldo);
    ZE_PTR(g->krn_short_conv, 4, conv_state);
    ZE_PTR(g->krn_short_conv, 5, conv_w);
    ZE_ARG(g->krn_short_conv, 6, nt);
    ZE_ARG(g->krn_short_conv, 7, e_dim);
    ZE_ARG(g->krn_short_conv, 8, k_dim);
    ZE_ARG(g->krn_short_conv, 9, f32_flag);
    uint32_t wg = (uint32_t)((E + 63) / 64);
    ZE_LAUNCH_B(g, g->krn_short_conv, wg, (uint32_t)((n_tok + 15) / 16), 1);
}

int xellm_gpu_short_conv(xellm_gpu *g, const float *in, int ld_in, void *out, int ld_out,
                       float *conv_state, const float *conv_w, int n_tok, int E, int K) {
    return gpu_short_conv_impl(g, in, ld_in, out, ld_out, conv_state, conv_w, n_tok, E, K, 0);
}

int xellm_gpu_short_conv_f32(xellm_gpu *g, const float *in, int ld_in, float *out, int ld_out,
                           float *conv_state, const float *conv_w, int n_tok, int E, int K) {
    return gpu_short_conv_impl(g, in, ld_in, out, ld_out, conv_state, conv_w, n_tok, E, K, 1);
}

int xellm_gpu_attn_qk_prep_rope(xellm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                              const float *v, int ld_v, const float *q_norm, const float *k_norm,
                              const float *ifreq, void *kc, void *vc,
                              int pos0, int win, int cap_a,
                              int n_tok, int H, int KV, int D, float eps, int v_norm, int r_dim) {
    if (!g || !g->krn_attn_qk_prep || n_tok < 1) return -1;
    int32_t ldq = ld_q, ldk = ld_k, ldv = ld_v;
    int32_t p0 = pos0, w = win, cap = cap_a;
    int32_t nt = n_tok, h_dim = H, kv_dim = KV, d_dim = D, vn = v_norm, rd = r_dim;
    ZE_PTR(g->krn_attn_qk_prep, 0, q);
    ZE_ARG(g->krn_attn_qk_prep, 1, ldq);
    ZE_PTR(g->krn_attn_qk_prep, 2, k);
    ZE_ARG(g->krn_attn_qk_prep, 3, ldk);
    ZE_PTR(g->krn_attn_qk_prep, 4, v);
    ZE_ARG(g->krn_attn_qk_prep, 5, ldv);
    ZE_PTR(g->krn_attn_qk_prep, 6, q_norm);
    ZE_PTR(g->krn_attn_qk_prep, 7, k_norm);
    ZE_PTR(g->krn_attn_qk_prep, 8, ifreq);
    ZE_PTR(g->krn_attn_qk_prep, 9, kc);
    ZE_PTR(g->krn_attn_qk_prep, 10, vc);
    ZE_ARG(g->krn_attn_qk_prep, 11, p0);
    ZE_ARG(g->krn_attn_qk_prep, 12, w);
    ZE_ARG(g->krn_attn_qk_prep, 13, cap);
    ZE_ARG(g->krn_attn_qk_prep, 14, nt);
    ZE_ARG(g->krn_attn_qk_prep, 15, h_dim);
    ZE_ARG(g->krn_attn_qk_prep, 16, kv_dim);
    ZE_ARG(g->krn_attn_qk_prep, 17, d_dim);
    ZE_ARG(g->krn_attn_qk_prep, 18, eps);
    ZE_ARG(g->krn_attn_qk_prep, 19, vn);
    ZE_ARG(g->krn_attn_qk_prep, 20, rd);
    ZE_LAUNCH_B(g, g->krn_attn_qk_prep, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_attn_qk_prep_ex(xellm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                            const float *v, int ld_v, const float *q_norm, const float *k_norm,
                            const float *ifreq, void *kc, void *vc,
                            int pos0, int win, int cap_a,
                            int n_tok, int H, int KV, int D, float eps, int v_norm) {
    return xellm_gpu_attn_qk_prep_rope(g, q, ld_q, k, ld_k, v, ld_v, q_norm, k_norm,
                                     ifreq, kc, vc, pos0, win, cap_a, n_tok, H, KV, D, eps, v_norm, D);
}

int xellm_gpu_attn_qk_prep(xellm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                         const float *v, int ld_v, const float *q_norm, const float *k_norm,
                         const float *ifreq, void *kc, void *vc,
                         int pos0, int win, int cap_a,
                         int n_tok, int H, int KV, int D, float eps) {
    return xellm_gpu_attn_qk_prep_ex(g, q, ld_q, k, ld_k, v, ld_v, q_norm, k_norm,
                                   ifreq, kc, vc, pos0, win, cap_a, n_tok, H, KV, D, eps, 0);
}

int xellm_gpu_attn_flash_q8(xellm_gpu *g, const float *q, int ld_q,
                          const void *kc, const void *vc,
                          const float *gate, int ld_gate,
                          float *out, int ld_out, void *out_f16,
                          void *out_q8, int qstride,
                          int pos0, int win, int cap_a, float scale,
                          int n_tok, int H, int KV, int D) {
    if (!g || !g->krn_attn_flash || n_tok < 1) return -1;
    int32_t ldq = ld_q, ldg = ld_gate, ldo = ld_out;
    int32_t p0 = pos0, w = win, cap = cap_a;
    int32_t nt = n_tok, h_dim = H, kv_dim = KV, d_dim = D;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);

    if (g->krn_attn_flash_xmx && H == 16 && KV == 4 && D == 128) {
        ZE_PTR(g->krn_attn_flash_xmx, 0, q);
        ZE_ARG(g->krn_attn_flash_xmx, 1, ldq);
        ZE_PTR(g->krn_attn_flash_xmx, 2, kc);
        ZE_PTR(g->krn_attn_flash_xmx, 3, vc);
        ZE_PTR(g->krn_attn_flash_xmx, 4, gate);
        ZE_ARG(g->krn_attn_flash_xmx, 5, ldg);
        void *out_f32 = out_q8 ? NULL : out;
        ZE_PTR(g->krn_attn_flash_xmx, 6, out_f32);
        ZE_ARG(g->krn_attn_flash_xmx, 7, ldo);
        ZE_PTR(g->krn_attn_flash_xmx, 8, out_f16);
        ZE_ARG(g->krn_attn_flash_xmx, 9, p0);
        ZE_ARG(g->krn_attn_flash_xmx, 10, w);
        ZE_ARG(g->krn_attn_flash_xmx, 11, cap);
        ZE_ARG(g->krn_attn_flash_xmx, 12, scale);
        ZE_ARG(g->krn_attn_flash_xmx, 13, nt);
        ZE_ARG(g->krn_attn_flash_xmx, 14, h_dim);
        ZE_ARG(g->krn_attn_flash_xmx, 15, kv_dim);
        ZE_ARG(g->krn_attn_flash_xmx, 16, d_dim);
        ZE_PTR(g->krn_attn_flash_xmx, 17, out_q8);
        ZE_ARG(g->krn_attn_flash_xmx, 18, qsb);
        ZE_LAUNCH_B(g, g->krn_attn_flash_xmx, (uint32_t)KV, (uint32_t)((n_tok + 15) / 16), 1);
    }

    if (((D == 256 && g->krn_attn_flash_xmx_d256) || (D == 512 && g->krn_attn_flash_xmx_d512)) &&
        KV > 0 && (H % KV) == 0) {
        ze_kernel_handle_t krn = (D == 256) ? g->krn_attn_flash_xmx_d256 : g->krn_attn_flash_xmx_d512;
        int gqa = H / KV;
        int tiles_per_wg = (D == 256) ? 8 : 4;
        int32_t hpw = (tiles_per_wg >= 4 && gqa % 4 == 0) ? 4 : ((gqa % 2 == 0) ? 2 : 1);
        int head_tiles = gqa / hpw;
        int tok_per_wg = (tiles_per_wg / hpw) * 8;
        ZE_PTR(krn, 0, q);
        ZE_ARG(krn, 1, ldq);
        ZE_PTR(krn, 2, kc);
        ZE_PTR(krn, 3, vc);
        ZE_PTR(krn, 4, gate);
        ZE_ARG(krn, 5, ldg);
        void *out_f32 = out_q8 ? NULL : out;
        ZE_PTR(krn, 6, out_f32);
        ZE_ARG(krn, 7, ldo);
        ZE_PTR(krn, 8, out_f16);
        ZE_ARG(krn, 9, p0);
        ZE_ARG(krn, 10, w);
        ZE_ARG(krn, 11, cap);
        ZE_ARG(krn, 12, scale);
        ZE_ARG(krn, 13, nt);
        ZE_ARG(krn, 14, h_dim);
        ZE_ARG(krn, 15, kv_dim);
        ZE_ARG(krn, 16, d_dim);
        ZE_ARG(krn, 17, hpw);
        ZE_PTR(krn, 18, out_q8);
        ZE_ARG(krn, 19, qsb);
        ZE_LAUNCH_B(g, krn, (uint32_t)(KV * head_tiles), (uint32_t)((n_tok + tok_per_wg - 1) / tok_per_wg), 1);
    }

    ze_kernel_handle_t krn = (D == 128) ? g->krn_attn_flash : g->krn_attn_flash_gen;
    if (!krn) return -1;
    ZE_PTR(krn, 0, q);
    ZE_ARG(krn, 1, ldq);
    ZE_PTR(krn, 2, kc);
    ZE_PTR(krn, 3, vc);
    ZE_PTR(krn, 4, gate);
    ZE_ARG(krn, 5, ldg);
    ZE_PTR(krn, 6, out);
    ZE_ARG(krn, 7, ldo);
    ZE_PTR(krn, 8, out_f16);
    ZE_ARG(krn, 9, p0);
    ZE_ARG(krn, 10, w);
    ZE_ARG(krn, 11, cap);
    ZE_ARG(krn, 12, scale);
    ZE_ARG(krn, 13, nt);
    ZE_ARG(krn, 14, h_dim);
    ZE_ARG(krn, 15, kv_dim);
    ZE_ARG(krn, 16, d_dim);
    ze_group_count_t gc = (D == 128)
        ? (ze_group_count_t){ (uint32_t)((H + 1) / 2), (uint32_t)((n_tok + 15) / 16), 1 }
        : (ze_group_count_t){ (uint32_t)H, (uint32_t)((n_tok + 7) / 8), 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, krn, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    if (xellm_gpu_barrier(g) != 0) return -1;
    if (out_q8 && out) {
        return xellm_gpu_quant(g, out, ld_out, out_q8, qstride, n_tok, H * D);
    }
    return 0;
}

int xellm_gpu_attn_qk_prep_tq4(xellm_gpu *g, float *q, int ld_q, float *k, int ld_k,
                             const float *v, int ld_v, const float *q_norm, const float *k_norm,
                             const float *ifreq, void *kc, void *vc,
                             int pos0, int win, int cap_a,
                             int n_tok, int H, int KV, int D, float eps, int v_norm, int r_dim, int layer) {
    if (!g || !g->krn_attn_qk_prep_tq4 || n_tok < 1) return -1;
    int32_t ldq = ld_q, ldk = ld_k, ldv = ld_v, p0 = pos0, w = win, cap = cap_a;
    int32_t nt = n_tok, h_dim = H, kv_dim = KV, d_dim = D, vn = v_norm, rd = r_dim, lyr = layer;
    ZE_PTR(g->krn_attn_qk_prep_tq4, 0, q);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 1, ldq);
    ZE_PTR(g->krn_attn_qk_prep_tq4, 2, k);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 3, ldk);
    ZE_PTR(g->krn_attn_qk_prep_tq4, 4, v);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 5, ldv);
    ZE_PTR(g->krn_attn_qk_prep_tq4, 6, q_norm);
    ZE_PTR(g->krn_attn_qk_prep_tq4, 7, k_norm);
    ZE_PTR(g->krn_attn_qk_prep_tq4, 8, ifreq);
    ZE_PTR(g->krn_attn_qk_prep_tq4, 9, kc);
    ZE_PTR(g->krn_attn_qk_prep_tq4, 10, vc);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 11, p0);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 12, w);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 13, cap);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 14, nt);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 15, h_dim);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 16, kv_dim);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 17, d_dim);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 18, eps);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 19, vn);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 20, rd);
    ZE_ARG(g->krn_attn_qk_prep_tq4, 21, lyr);
    ZE_LAUNCH_B(g, g->krn_attn_qk_prep_tq4, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_attn_flash_tq4(xellm_gpu *g, const float *q, int ld_q,
                           const void *kc, const void *vc,
                           const float *gate, int ld_gate,
                           float *out, int ld_out, void *out_f16,
                           void *out_q8, int qstride,
                           int pos0, int win, int cap_a, float scale,
                           int n_tok, int H, int KV, int D, int layer) {
    if (!g || !g->krn_attn_flash_tq4 || n_tok < 1) return -1;
    int32_t ldq = ld_q, ldg = ld_gate, ldo = ld_out;
    int32_t p0 = pos0, w = win, cap = cap_a;
    int32_t nt = n_tok, h_dim = H, kv_dim = KV, d_dim = D, lyr = layer;
    ZE_PTR(g->krn_attn_flash_tq4, 0, q);
    ZE_ARG(g->krn_attn_flash_tq4, 1, ldq);
    ZE_PTR(g->krn_attn_flash_tq4, 2, kc);
    ZE_PTR(g->krn_attn_flash_tq4, 3, vc);
    ZE_PTR(g->krn_attn_flash_tq4, 4, gate);
    ZE_ARG(g->krn_attn_flash_tq4, 5, ldg);
    ZE_PTR(g->krn_attn_flash_tq4, 6, out);
    ZE_ARG(g->krn_attn_flash_tq4, 7, ldo);
    ZE_PTR(g->krn_attn_flash_tq4, 8, out_f16);
    ZE_ARG(g->krn_attn_flash_tq4, 9, p0);
    ZE_ARG(g->krn_attn_flash_tq4, 10, w);
    ZE_ARG(g->krn_attn_flash_tq4, 11, cap);
    ZE_ARG(g->krn_attn_flash_tq4, 12, scale);
    ZE_ARG(g->krn_attn_flash_tq4, 13, nt);
    ZE_ARG(g->krn_attn_flash_tq4, 14, h_dim);
    ZE_ARG(g->krn_attn_flash_tq4, 15, kv_dim);
    ZE_ARG(g->krn_attn_flash_tq4, 16, d_dim);
    ZE_ARG(g->krn_attn_flash_tq4, 17, lyr);
    ze_group_count_t gc = { (uint32_t)H, (uint32_t)((n_tok + 7) / 8), 1 };
    if (g_ze.CommandListAppendLaunchKernel(g->cl, g->krn_attn_flash_tq4, &gc, NULL, 0, NULL) != ZE_RESULT_SUCCESS)
        return -1;
    if (xellm_gpu_barrier(g) != 0) return -1;
    if (out_q8 && out) {
        return xellm_gpu_quant(g, out, ld_out, out_q8, qstride, n_tok, H * D);
    }
    return 0;
}

int xellm_gpu_attn_flash(xellm_gpu *g, const float *q, int ld_q,
                       const void *kc, const void *vc,
                       const float *gate, int ld_gate,
                       float *out, int ld_out, void *out_f16,
                       int pos0, int win, int cap_a, float scale,
                       int n_tok, int H, int KV, int D) {
    return xellm_gpu_attn_flash_q8(g, q, ld_q, kc, vc, gate, ld_gate,
                                 out, ld_out, out_f16, NULL, 0,
                                 pos0, win, cap_a, scale, n_tok, H, KV, D);
}

int xellm_gpu_mm_f16_async(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                         const void *ha, int ld_ha, int n_tok) {
    if (!g || !g->krn_f16_systolic || n_tasks < 1 || n_tasks > 4 || n_tok < 1) return -1;
    for (int i = 0; i < n_tasks; i++)
        if (!tasks[i].m->fp16_b) return -1;

    const int rtile = 128;
    const void *b_ptr[4] = { NULL, NULL, NULL, NULL };
    void *y[4] = { NULL, NULL, NULL, NULL };
    int32_t wg_end[4] = { 0 }, out_rows[4] = { 0 }, ldy[4] = { 0 };
    int32_t cum_wg = 0;
    for (int i = 0; i < 4; i++) {
        const mm_task *t = &tasks[i < n_tasks ? i : 0];
        b_ptr[i] = t->m->fp16_b;
        y[i] = t->y;
        out_rows[i] = i < n_tasks ? t->m->out : 0;
        ldy[i] = t->ld;
        if (i < n_tasks) cum_wg += (t->m->out + rtile - 1) / rtile;
        wg_end[i] = cum_wg;
    }
    if (cum_wg <= 0) return 0;
    int32_t K = tasks[0].m->in;
    int32_t nt = n_tok, ld = ld_ha;

    for (uint32_t i = 0; i < 4; i++) {
        ZE_PTR(g->krn_f16_systolic, i * 2 + 0, b_ptr[i]);
        ZE_PTR(g->krn_f16_systolic, i * 2 + 1, y[i]);
    }
    ZE_PTR(g->krn_f16_systolic, 8, ha);
    ZE_ARG(g->krn_f16_systolic, 9, ld);
    g_ze.KernelSetArgumentValue(g->krn_f16_systolic, 10, sizeof(int32_t) * 4, wg_end);
    g_ze.KernelSetArgumentValue(g->krn_f16_systolic, 11, sizeof(int32_t) * 4, out_rows);
    g_ze.KernelSetArgumentValue(g->krn_f16_systolic, 12, sizeof(int32_t) * 4, ldy);
    ZE_ARG(g->krn_f16_systolic, 13, K);
    ZE_ARG(g->krn_f16_systolic, 14, nt);

    ZE_LAUNCH_B(g, g->krn_f16_systolic, (uint32_t)((n_tok + 63) / 64), (uint32_t)cum_wg, 1);
}

int xellm_gpu_mm_f16(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                   const void *ha, int ld_ha, int n_tok) {
    if (xellm_gpu_mm_f16_async(g, tasks, n_tasks, ha, ld_ha, n_tok) != 0) return -1;
    return xellm_gpu_sync(g);
}

static int gpu_mm_q_f16_batch(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                              const void *ha, int ld_ha, int n_tok, int do_barrier) {
    int type = tasks[0].m->type;
    if (type == GT_BF16) {
        int bf16_xmx_ok = (g->krn_bf16_f16_8 && g->krn_bf16_f16_16 && g->krn_bf16_f16_64);
        for (int i = 0; i < n_tasks && bf16_xmx_ok; i++) {
            if (tasks[i].m->in % QK != 0) bf16_xmx_ok = 0;
        }
        if (!bf16_xmx_ok) {
            ze_kernel_handle_t krn = g->krn_bf16_f16;
            if (!krn) return -1;
            for (int i = 0; i < n_tasks; i++) {
                const mm_task *t = &tasks[i];
                if (!t->m->qs) return -1;
                int32_t out_rows = t->m->out, k_dim = t->m->in, ld = ld_ha, ldy = t->ld, nt = n_tok;
                if (out_rows <= 0) continue;
                g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &t->m->qs);
                ZE_PTR(krn, 1, ha);
                g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &t->y);
                ZE_ARG(krn, 3, out_rows); ZE_ARG(krn, 4, k_dim); ZE_ARG(krn, 5, ld);
                ZE_ARG(krn, 6, ldy);      ZE_ARG(krn, 7, nt);
                ZE_LAUNCH(g, krn, (uint32_t)((out_rows + 7) / 8), (uint32_t)n_tok, 1);
            }
            return do_barrier ? xellm_gpu_barrier(g) : 0;
        }
    }
    ze_kernel_handle_t ngen_k64 =
        (type == GT_Q4_0) ? g->krn_q4_0_ngen_64 :
        ((type == GT_Q4_1 || type == GT_Q4_K) ? g->krn_q4_1_ngen_64 :
        ((type == GT_Q8_0 && g->ngen_q8) ? g->krn_q8_0_ngen_64 : NULL));
    ze_kernel_handle_t ngen_k32 =
        (type == GT_Q4_0) ? g->krn_q4_0_ngen_32 :
        ((type == GT_Q4_1 || type == GT_Q4_K) ? g->krn_q4_1_ngen_32 :
        ((type == GT_Q8_0 && g->ngen_q8) ? g->krn_q8_0_ngen_32 : NULL));
    int ngen_wg_m = 0;
    ze_kernel_handle_t ngen_krn = NULL;
    if (n_tok >= 256 && (n_tok % 64) == 0 && ngen_k64) {
        ngen_krn = ngen_k64;
        ngen_wg_m = 64;
    } else if (n_tok >= 256 && (n_tok % 32) == 0 && ngen_k32) {
        ngen_krn = ngen_k32;
        ngen_wg_m = 32;
    }
    if (ngen_krn && (tasks[0].m->in % 32) == 0) {
        int all_ok = 1;
        for (int i = 0; i < n_tasks; i++) {
            const mm_task *t = &tasks[i];
            if (!t->m->qs || !t->m->d || (t->m->out % 128) != 0 || t->m->in != tasks[0].m->in) {
                all_ok = 0;
                break;
            }
        }
        if (all_ok) {
            int32_t m32 = n_tok, k32 = tasks[0].m->in, ld_a32 = ld_ha;
            for (int i = 0; i < n_tasks; i++) {
                const mm_task *t = &tasks[i];
                int32_t n32 = t->m->out, ld_c32 = t->ld;
                ZE_PTR(ngen_krn, 0, ha);
                ZE_PTR(ngen_krn, 1, t->m->qs);
                ZE_PTR(ngen_krn, 2, t->m->d);
                ZE_PTR(ngen_krn, 3, t->y);
                ZE_ARG(ngen_krn, 4, m32);
                ZE_ARG(ngen_krn, 5, n32);
                ZE_ARG(ngen_krn, 6, k32);
                ZE_ARG(ngen_krn, 7, ld_a32);
                ZE_ARG(ngen_krn, 8, ld_c32);
                ZE_LAUNCH(g, ngen_krn, (uint32_t)(n_tok / ngen_wg_m), (uint32_t)(t->m->out / 128), 1);
            }
            return do_barrier ? xellm_gpu_barrier(g) : 0;
        }
    }
    const gpu_mm_entry *e = gpu_mm_lookup(g_mm_f16_tbl, sizeof(g_mm_f16_tbl) / sizeof(g_mm_f16_tbl[0]), type, n_tok);
    return gpu_mm_launch_4(g, e, 1, tasks, n_tasks, ha, ld_ha, n_tok, do_barrier);
}

int xellm_gpu_mm_q_f16_async(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                           const void *ha, int ld_ha, int n_tok) {
    return gpu_mm_dispatch_tasks(g, tasks, n_tasks, ha, ld_ha, n_tok, 1, gpu_mm_q_f16_batch);
}

int xellm_gpu_mm_q_f16_nobarrier_async(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                                     const void *ha, int ld_ha, int n_tok) {
    return gpu_mm_dispatch_tasks(g, tasks, n_tasks, ha, ld_ha, n_tok, 0, gpu_mm_q_f16_batch);
}

int xellm_gpu_mm_q_f16(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                     const void *ha, int ld_ha, int n_tok) {
    if (xellm_gpu_mm_q_f16_async(g, tasks, n_tasks, ha, ld_ha, n_tok) != 0) return -1;
    return xellm_gpu_sync(g);
}

int xellm_gpu_gu_2d_enabled(const xellm_gpu *g) { return g && g->gu_2d != 0; }
void xellm_gpu_set_gu_2d(xellm_gpu *g, int mode) { if (g) g->gu_2d = mode; }

/* 2D kernel tile: 16 subgroups = GU2D_MSG token x (16/GU2D_MSG) column subgroups of 8 cols. */
/* Keep in sync with GU2D_MSG/GU2D_TT in gpu.cl. */
#define GU2D_MSG 2
#define GU2D_TT  4
#define GU2D_COL_TILE (8 * 16 / GU2D_MSG)
#define GU2D_TOKW (8 * GU2D_MSG * GU2D_TT)
int xellm_gpu_mm_q4_f16_gate_up_act_async(xellm_gpu *g, const qmat *gate, const qmat *up,
                                        const void *ha, int ld_ha,
                                        void *dst_f16, int ld_dst, int n_tok, int act_type) {
    if (!g || !gate || !up || !ha || !dst_f16 || n_tok < 1) return -1;
    if (gate->type != up->type || (gate->type != GT_Q4_0 && gate->type != GT_Q8_0)) return -1;
    if (!gate->qs || !gate->d || !up->qs || !up->d) return -1;
    if (gate->in != up->in || gate->out != up->out) return -1;
    const int is_q8 = gate->type == GT_Q8_0;
    ze_kernel_handle_t krn = NULL;
    uint32_t col_tile = 128, tok_tile = 64;
    /* Q8_0 has no 1D fused kernel, so the 2D one is always used (vs. 2 GEMMs + silu_mul);
     * Q4_0 keeps the faster 1D kernel unless XELLM_GPU_GU_2D=2 forces 2D (A/B experiments). */
    if (g->gu_2d && n_tok >= g->gu_2d_min && (is_q8 || g->gu_2d >= 2)) {
        krn = is_q8 ? g->krn_q8_f16_gu_2d : g->krn_q4_f16_gu_2d;
        col_tile = GU2D_COL_TILE;
        tok_tile = GU2D_TOKW;
    }
    if (!krn) {
        if (is_q8) return -1;
        krn = g->krn_q4_f16_gate_up_act_64;
        col_tile = 128; tok_tile = 64;
    }
    if (!krn) return -1;
    int32_t ldd = ld_dst, lda = ld_ha, nt = n_tok, nb = gate->in / QK, ff = gate->out, at = act_type;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &gate->qs);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &gate->d);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &up->qs);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &up->d);
    ZE_PTR(krn, 4, ha);
    ZE_PTR(krn, 5, dst_f16);
    ZE_ARG(krn, 6, ldd);
    ZE_ARG(krn, 7, lda);
    ZE_ARG(krn, 8, nt);
    ZE_ARG(krn, 9, nb);
    ZE_ARG(krn, 10, ff);
    ZE_ARG(krn, 11, at);
    ZE_LAUNCH_B(g, krn, (uint32_t)((n_tok + tok_tile - 1) / tok_tile), (uint32_t)((ff + col_tile - 1) / col_tile), 1);
}

static int gpu_mm_q_f32_batch(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                              const void *fa, int ld_fa, int n_tok, int do_barrier) {
    const gpu_mm_entry *e = gpu_mm_lookup(g_mm_f32_tbl, sizeof(g_mm_f32_tbl) / sizeof(g_mm_f32_tbl[0]),
                                          tasks[0].m->type, n_tok);
    return gpu_mm_launch_4(g, e, 1, tasks, n_tasks, fa, ld_fa, n_tok, do_barrier);
}

int xellm_gpu_mm_q_f32_async(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                           const float *fa, int ld_fa, int n_tok) {
    return gpu_mm_dispatch_tasks(g, tasks, n_tasks, fa, ld_fa, n_tok, 1, gpu_mm_q_f32_batch);
}

int xellm_gpu_mm_q_f32(xellm_gpu *g, const mm_task *tasks, int n_tasks,
                     const float *fa, int ld_fa, int n_tok) {
    if (xellm_gpu_mm_q_f32_async(g, tasks, n_tasks, fa, ld_fa, n_tok) != 0) return -1;
    return xellm_gpu_sync(g);
}

int xellm_gpu_mm_q4_f32_gate_up_act_async(xellm_gpu *g, const qmat *gate, const qmat *up,
                                        const float *fa, int ld_fa,
                                        float *dst_f32, int ld_dst, int n_tok, int act_type) {
    if (!g || !g->krn_q4_f32_gate_up_act_64 || !gate || !up || !fa || !dst_f32 || n_tok < 1) return -1;
    if (gate->type != GT_Q4_0 || up->type != GT_Q4_0 || !gate->qs || !gate->d || !up->qs || !up->d) return -1;
    if (gate->in != up->in || gate->out != up->out) return -1;
    int32_t ldd = ld_dst, lda = ld_fa, nt = n_tok, nb = gate->in / QK, ff = gate->out, at = act_type;
    ze_kernel_handle_t krn = g->krn_q4_f32_gate_up_act_64;
    g_ze.KernelSetArgumentValue(krn, 0, sizeof(void *), &gate->qs);
    g_ze.KernelSetArgumentValue(krn, 1, sizeof(void *), &gate->d);
    g_ze.KernelSetArgumentValue(krn, 2, sizeof(void *), &up->qs);
    g_ze.KernelSetArgumentValue(krn, 3, sizeof(void *), &up->d);
    ZE_PTR(krn, 4, fa);
    ZE_PTR(krn, 5, dst_f32);
    ZE_ARG(krn, 6, ldd);
    ZE_ARG(krn, 7, lda);
    ZE_ARG(krn, 8, nt);
    ZE_ARG(krn, 9, nb);
    ZE_ARG(krn, 10, ff);
    ZE_ARG(krn, 11, at);
    ZE_LAUNCH_B(g, krn, (uint32_t)((n_tok + 63) / 64), (uint32_t)((ff + 127) / 128), 1);
}

int xellm_gpu_rmsnorm_f32(xellm_gpu *g, const float *x, int ldx, const float *w,
                        float *dst, int ld_dst, int n_tok, int E, float eps) {
    if (!g || !g->krn_rmsnorm_f32 || n_tok < 1) return -1;
    int32_t nt = n_tok, e_dim = E, ld_x = ldx, ld_d = ld_dst;
    ze_kernel_handle_t krn = g->krn_rmsnorm_f32;
    ZE_PTR(krn, 0, x);
    ZE_ARG(krn, 1, ld_x);
    ZE_PTR(krn, 2, w);
    ZE_PTR(krn, 3, dst);
    ZE_ARG(krn, 4, ld_d);
    ZE_ARG(krn, 5, nt);
    ZE_ARG(krn, 6, e_dim);
    ZE_ARG(krn, 7, eps);
    ZE_LAUNCH_B(g, krn, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_fused_add_rmsnorm_scale_f32(xellm_gpu *g, float *x, int ldx,
                                        const float *res, int ld_res,
                                        const float *post_w, const float *next_w,
                                        float *dst, int ld_dst, int n_tok, int E, float eps, float out_scale) {
    if (!g || !g->krn_fused_add_rmsnorm_f32 || n_tok < 1) return -1;
    int32_t nt = n_tok, e_dim = E, ld_x = ldx, ld_r = ld_res, ld_d = ld_dst;
    ze_kernel_handle_t krn = g->krn_fused_add_rmsnorm_f32;
    ZE_PTR(krn, 0, x);
    ZE_ARG(krn, 1, ld_x);
    ZE_PTR(krn, 2, res);
    ZE_ARG(krn, 3, ld_r);
    ZE_PTR(krn, 4, post_w);
    ZE_PTR(krn, 5, next_w);
    ZE_PTR(krn, 6, dst);
    ZE_ARG(krn, 7, ld_d);
    ZE_ARG(krn, 8, nt);
    ZE_ARG(krn, 9, e_dim);
    ZE_ARG(krn, 10, eps);
    ZE_ARG(krn, 11, out_scale);
    ZE_LAUNCH_B(g, krn, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_fused_add_rmsnorm_f32(xellm_gpu *g, float *x, int ldx,
                                  const float *res, int ld_res,
                                  const float *post_w, const float *next_w,
                                  float *dst, int ld_dst, int n_tok, int E, float eps) {
    return xellm_gpu_fused_add_rmsnorm_scale_f32(g, x, ldx, res, ld_res, post_w, next_w, dst, ld_dst, n_tok, E, eps, 1.0f);
}

int xellm_gpu_act_mul_f32(xellm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                        float *dst, int ld_dst, int n_tok, int FF, int act_type) {
    if (!g || !g->krn_silu_mul_f32 || n_tok < 1) return -1;
    int32_t ldg = ld_gate, ldu = ld_up, ldd = ld_dst, nt = n_tok, ff = FF, at = act_type;
    ze_kernel_handle_t krn = g->krn_silu_mul_f32;
    ZE_PTR(krn, 0, gate);
    ZE_ARG(krn, 1, ldg);
    ZE_PTR(krn, 2, up);
    ZE_ARG(krn, 3, ldu);
    ZE_PTR(krn, 4, dst);
    ZE_ARG(krn, 5, ldd);
    ZE_ARG(krn, 6, nt);
    ZE_ARG(krn, 7, ff);
    ZE_ARG(krn, 8, at);
    ZE_LAUNCH_B(g, krn, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_gdn_prep_alpha_beta_f32(xellm_gpu *g, const float *fa, int ld_fa,
                                    const float *alpha_w, const float *beta_w,
                                    const float *ssm_dt, const float *ssm_a,
                                    float *decay_out, float *beta_out,
                                    int n_tok, int E, int H_v) {
    if (!g || !g->krn_gdn_prep_f32 || n_tok < 1) return -1;
    int32_t ldf = ld_fa, nt = n_tok, e_dim = E, hv = H_v;
    ze_kernel_handle_t krn = g->krn_gdn_prep_f32;
    ZE_PTR(krn, 0, fa);
    ZE_ARG(krn, 1, ldf);
    ZE_PTR(krn, 2, alpha_w);
    ZE_PTR(krn, 3, beta_w);
    ZE_PTR(krn, 4, ssm_dt);
    ZE_PTR(krn, 5, ssm_a);
    ZE_PTR(krn, 6, decay_out);
    ZE_PTR(krn, 7, beta_out);
    ZE_ARG(krn, 8, nt);
    ZE_ARG(krn, 9, e_dim);
    ZE_ARG(krn, 10, hv);
    ZE_LAUNCH_B(g, krn, (uint32_t)H_v, (uint32_t)n_tok, 1);
}

int xellm_gpu_rmsnorm_f16(xellm_gpu *g, const float *x, int ldx, const float *w,
                        void *dst, int ld_dst, int n_tok, int E, float eps) {
    if (!g || !g->krn_rmsnorm_f16 || n_tok < 1) return -1;
    int32_t nt = n_tok, e_dim = E, ld_x = ldx, ld_d = ld_dst;
    ZE_PTR(g->krn_rmsnorm_f16, 0, x);
    ZE_ARG(g->krn_rmsnorm_f16, 1, ld_x);
    ZE_PTR(g->krn_rmsnorm_f16, 2, w);
    ZE_PTR(g->krn_rmsnorm_f16, 3, dst);
    ZE_ARG(g->krn_rmsnorm_f16, 4, ld_d);
    ZE_ARG(g->krn_rmsnorm_f16, 5, nt);
    ZE_ARG(g->krn_rmsnorm_f16, 6, e_dim);
    ZE_ARG(g->krn_rmsnorm_f16, 7, eps);
    ZE_LAUNCH_B(g, g->krn_rmsnorm_f16, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_fused_add_rmsnorm_scale_f16(xellm_gpu *g, float *x, int ldx,
                                        const float *res, int ld_res,
                                        const float *post_w, const float *next_w,
                                        void *dst, int ld_dst, int n_tok, int E, float eps, float out_scale) {
    if (!g || !g->krn_fused_add_rmsnorm_f16 || n_tok < 1) return -1;
    int32_t lx = ldx, lr = ld_res, ld = ld_dst, nt = n_tok, e_dim = E;
    ZE_PTR(g->krn_fused_add_rmsnorm_f16, 0, x);
    ZE_ARG(g->krn_fused_add_rmsnorm_f16, 1, lx);
    ZE_PTR(g->krn_fused_add_rmsnorm_f16, 2, res);
    ZE_ARG(g->krn_fused_add_rmsnorm_f16, 3, lr);
    ZE_PTR(g->krn_fused_add_rmsnorm_f16, 4, post_w);
    ZE_PTR(g->krn_fused_add_rmsnorm_f16, 5, next_w);
    ZE_PTR(g->krn_fused_add_rmsnorm_f16, 6, dst);
    ZE_ARG(g->krn_fused_add_rmsnorm_f16, 7, ld);
    ZE_ARG(g->krn_fused_add_rmsnorm_f16, 8, nt);
    ZE_ARG(g->krn_fused_add_rmsnorm_f16, 9, e_dim);
    ZE_ARG(g->krn_fused_add_rmsnorm_f16, 10, eps);
    ZE_ARG(g->krn_fused_add_rmsnorm_f16, 11, out_scale);
    ZE_LAUNCH_B(g, g->krn_fused_add_rmsnorm_f16, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_fused_add_rmsnorm_f16(xellm_gpu *g, float *x, int ldx,
                                  const float *res, int ld_res,
                                  const float *post_w, const float *next_w,
                                  void *dst, int ld_dst, int n_tok, int E, float eps) {
    return xellm_gpu_fused_add_rmsnorm_scale_f16(g, x, ldx, res, ld_res, post_w, next_w,
                                               dst, ld_dst, n_tok, E, eps, 1.0f);
}

int xellm_gpu_act_mul_f16(xellm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                        void *dst, int ld_dst, int n_tok, int FF, int act_type) {
    if (!g || !g->krn_silu_mul_f16 || n_tok < 1) return -1;
    int32_t nt = n_tok, ff_dim = FF, ldg = ld_gate, ldu = ld_up, ldd = ld_dst, act = act_type;
    ZE_PTR(g->krn_silu_mul_f16, 0, gate);
    ZE_ARG(g->krn_silu_mul_f16, 1, ldg);
    ZE_PTR(g->krn_silu_mul_f16, 2, up);
    ZE_ARG(g->krn_silu_mul_f16, 3, ldu);
    ZE_PTR(g->krn_silu_mul_f16, 4, dst);
    ZE_ARG(g->krn_silu_mul_f16, 5, ldd);
    ZE_ARG(g->krn_silu_mul_f16, 6, nt);
    ZE_ARG(g->krn_silu_mul_f16, 7, ff_dim);
    ZE_ARG(g->krn_silu_mul_f16, 8, act);
    ZE_LAUNCH_B(g, g->krn_silu_mul_f16, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_silu_mul_f16(xellm_gpu *g, const float *gate, int ld_gate, const float *up, int ld_up,
                         void *dst, int ld_dst, int n_tok, int FF) {
    return xellm_gpu_act_mul_f16(g, gate, ld_gate, up, ld_up, dst, ld_dst, n_tok, FF, 0);
}

int xellm_gpu_gemm_gate_up_act_f16_async(xellm_gpu *g, const void *ha, int ld_ha,
                                      const void *b_gate, const void *b_up,
                                      void *dst, int ld_dst, int n_tok, int K, int FF, int act_type) {
    if (!g || !g->krn_gemm_gate_up_silu_f16 || n_tok < 1) return -1;
    int32_t ld_a = ld_ha, ldd = ld_dst, nt = n_tok, k_dim = K, ff_dim = FF, act = act_type;
    ZE_PTR(g->krn_gemm_gate_up_silu_f16, 0, ha);
    ZE_ARG(g->krn_gemm_gate_up_silu_f16, 1, ld_a);
    ZE_PTR(g->krn_gemm_gate_up_silu_f16, 2, b_gate);
    ZE_PTR(g->krn_gemm_gate_up_silu_f16, 3, b_up);
    ZE_PTR(g->krn_gemm_gate_up_silu_f16, 4, dst);
    ZE_ARG(g->krn_gemm_gate_up_silu_f16, 5, ldd);
    ZE_ARG(g->krn_gemm_gate_up_silu_f16, 6, nt);
    ZE_ARG(g->krn_gemm_gate_up_silu_f16, 7, k_dim);
    ZE_ARG(g->krn_gemm_gate_up_silu_f16, 8, ff_dim);
    ZE_ARG(g->krn_gemm_gate_up_silu_f16, 9, act);
    ZE_LAUNCH_B(g, g->krn_gemm_gate_up_silu_f16, (uint32_t)((n_tok + 63) / 64), (uint32_t)((FF + 63) / 64), 1);
}

int xellm_gpu_gemm_gate_up_silu_f16_async(xellm_gpu *g, const void *ha, int ld_ha,
                                       const void *b_gate, const void *b_up,
                                       void *dst, int ld_dst, int n_tok, int K, int FF) {
    return xellm_gpu_gemm_gate_up_act_f16_async(g, ha, ld_ha, b_gate, b_up, dst, ld_dst, n_tok, K, FF, 0);
}

int xellm_gpu_quant_f16(xellm_gpu *g, const float *src, int ld_src,
                      void *dst, int ld_dst, int n_tok, int K) {
    if (!g || !g->krn_quant_f16 || n_tok < 1) return -1;
    int32_t nt = n_tok, k_dim = K, lds = ld_src, ldd = ld_dst;
    ZE_PTR(g->krn_quant_f16, 0, src);
    ZE_ARG(g->krn_quant_f16, 1, lds);
    ZE_PTR(g->krn_quant_f16, 2, dst);
    ZE_ARG(g->krn_quant_f16, 3, ldd);
    ZE_ARG(g->krn_quant_f16, 4, nt);
    ZE_ARG(g->krn_quant_f16, 5, k_dim);
    ZE_LAUNCH_B(g, g->krn_quant_f16, (uint32_t)n_tok, 1, 1);
}

int xellm_gpu_split_q_gate(xellm_gpu *g, const float *src, int ld_src, float *dst, int ld_dst,
                         int n_tok, int H, int D) {
    if (!g || !g->krn_split_q_gate || n_tok < 1) return -1;
    int32_t lds = ld_src, ldd = ld_dst, nt = n_tok, h_dim = H, d_dim = D;
    ZE_PTR(g->krn_split_q_gate, 0, src);
    ZE_ARG(g->krn_split_q_gate, 1, lds);
    ZE_PTR(g->krn_split_q_gate, 2, dst);
    ZE_ARG(g->krn_split_q_gate, 3, ldd);
    ZE_ARG(g->krn_split_q_gate, 4, nt);
    ZE_ARG(g->krn_split_q_gate, 5, h_dim);
    ZE_ARG(g->krn_split_q_gate, 6, d_dim);
    ZE_LAUNCH_B(g, g->krn_split_q_gate, (uint32_t)(n_tok * H), 1, 1);
}

static int launch_gdn_prep(xellm_gpu *g, ze_kernel_handle_t krn, const void *act, int32_t stride,
                           const float *alpha_w, const float *beta_w,
                           const float *ssm_dt, const float *ssm_a,
                           float *decay_out, float *beta_out,
                           int n_tok, int E, int H_v, uint32_t grid_x, uint32_t grid_y) {
    int32_t nt = n_tok, e_dim = E, hv = H_v;
    ZE_PTR(krn, 0, act);
    ZE_ARG(krn, 1, stride);
    ZE_PTR(krn, 2, alpha_w);
    ZE_PTR(krn, 3, beta_w);
    ZE_PTR(krn, 4, ssm_dt);
    ZE_PTR(krn, 5, ssm_a);
    ZE_PTR(krn, 6, decay_out);
    ZE_PTR(krn, 7, beta_out);
    ZE_ARG(krn, 8, nt);
    ZE_ARG(krn, 9, e_dim);
    ZE_ARG(krn, 10, hv);
    ZE_LAUNCH_B(g, krn, grid_x, grid_y, 1);
}

int xellm_gpu_gdn_prep_alpha_beta(xellm_gpu *g, const void *ha, int ld_ha,
                                const float *alpha_w, const float *beta_w,
                                const float *ssm_dt, const float *ssm_a,
                                float *decay_out, float *beta_out,
                                int n_tok, int E, int H_v) {
    if (!g || !g->krn_gdn_prep || n_tok < 1) return -1;
    return launch_gdn_prep(g, g->krn_gdn_prep, ha, (int32_t)ld_ha, alpha_w, beta_w,
                           ssm_dt, ssm_a, decay_out, beta_out, n_tok, E, H_v,
                           (uint32_t)H_v, (uint32_t)n_tok);
}

int xellm_gpu_gdn_prep_alpha_beta_q8(xellm_gpu *g, const block_q8 *qa, int qstride,
                                   const float *alpha_w, const float *beta_w,
                                   const float *ssm_dt, const float *ssm_a,
                                   float *decay_out, float *beta_out,
                                   int n_tok, int E, int H_v) {
    if (!g || !g->krn_gdn_prep_q8 || n_tok < 1) return -1;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    return launch_gdn_prep(g, g->krn_gdn_prep_q8, qa, qsb, alpha_w, beta_w,
                           ssm_dt, ssm_a, decay_out, beta_out, n_tok, E, H_v,
                           (uint32_t)((n_tok + 7) / 8), (uint32_t)((H_v + 15) / 16));
}

int xellm_gpu_gdn_prep_beta_alpha_proj(xellm_gpu *g, const float *ba,
                                     const float *ssm_dt, const float *ssm_a,
                                     float *decay_out, float *beta_out,
                                     int n_tok, int H_v) {
    if (!g || !g->krn_gdn_prep_beta_alpha_proj || n_tok < 1 || H_v < 1) return -1;
    int32_t nt = n_tok, hv = H_v;
    ze_kernel_handle_t krn = g->krn_gdn_prep_beta_alpha_proj;
    ZE_PTR(krn, 0, ba);
    ZE_PTR(krn, 1, ssm_dt);
    ZE_PTR(krn, 2, ssm_a);
    ZE_PTR(krn, 3, decay_out);
    ZE_PTR(krn, 4, beta_out);
    ZE_ARG(krn, 5, nt);
    ZE_ARG(krn, 6, hv);
    ZE_LAUNCH_B(g, krn, (uint32_t)((n_tok * H_v + 63) / 64), 1, 1);
}

int xellm_gpu_gdn_conv_silu(xellm_gpu *g, float *qkv, int ld_qkv,
                          float *conv_state, const float *conv_wt,
                          int n_tok, int C, int K) {
    if (!g || !g->krn_gdn_conv || n_tok < 1) return -1;
    int32_t ld = ld_qkv, nt = n_tok, c_dim = C, k_dim = K;
    ZE_PTR(g->krn_gdn_conv, 0, qkv);
    ZE_ARG(g->krn_gdn_conv, 1, ld);
    ZE_PTR(g->krn_gdn_conv, 2, conv_state);
    ZE_PTR(g->krn_gdn_conv, 3, conv_wt);
    ZE_ARG(g->krn_gdn_conv, 4, nt);
    ZE_ARG(g->krn_gdn_conv, 5, c_dim);
    ZE_ARG(g->krn_gdn_conv, 6, k_dim);
    ZE_LAUNCH_B(g, g->krn_gdn_conv, (uint32_t)((C + 63) / 64), 1, 1);
}

int xellm_gpu_gdn_l2_norm_qk(xellm_gpu *g, float *qkv, int ld_qkv,
                           int n_tok, int H_k, int S, float eps, float q_scale) {
    if (!g || !g->krn_gdn_l2 || n_tok < 1) return -1;
    int32_t ld = ld_qkv, nt = n_tok, hk = H_k, s_dim = S;
    ZE_PTR(g->krn_gdn_l2, 0, qkv);
    ZE_ARG(g->krn_gdn_l2, 1, ld);
    ZE_ARG(g->krn_gdn_l2, 2, nt);
    ZE_ARG(g->krn_gdn_l2, 3, hk);
    ZE_ARG(g->krn_gdn_l2, 4, s_dim);
    ZE_ARG(g->krn_gdn_l2, 5, eps);
    ZE_ARG(g->krn_gdn_l2, 6, q_scale);
    ZE_LAUNCH_B(g, g->krn_gdn_l2, (uint32_t)((n_tok * 2 * H_k + 7) / 8), 1, 1);
}

int xellm_gpu_gdn_recurrence(xellm_gpu *g, const float *q_in, int ld_q,
                           const float *k_in, int ld_k,
                           const float *v_in, int ld_v,
                           const float *decay, const float *beta,
                           float *state, float *out, int ld_out,
                           int n_tok, int H_k, int H_v, int S) {
    if (!g || !g->krn_gdn_rec || n_tok < 1) return -1;
    int32_t ldq = ld_q, ldk = ld_k, ldv = ld_v, ldo = ld_out;
    int32_t nt = n_tok, hk = H_k, hv = H_v, s_dim = S;
    ZE_PTR(g->krn_gdn_rec, 0, q_in);
    ZE_ARG(g->krn_gdn_rec, 1, ldq);
    ZE_PTR(g->krn_gdn_rec, 2, k_in);
    ZE_ARG(g->krn_gdn_rec, 3, ldk);
    ZE_PTR(g->krn_gdn_rec, 4, v_in);
    ZE_ARG(g->krn_gdn_rec, 5, ldv);
    ZE_PTR(g->krn_gdn_rec, 6, decay);
    ZE_PTR(g->krn_gdn_rec, 7, beta);
    ZE_PTR(g->krn_gdn_rec, 8, state);
    ZE_PTR(g->krn_gdn_rec, 9, out);
    ZE_ARG(g->krn_gdn_rec, 10, ldo);
    ZE_ARG(g->krn_gdn_rec, 11, nt);
    ZE_ARG(g->krn_gdn_rec, 12, hk);
    ZE_ARG(g->krn_gdn_rec, 13, hv);
    ZE_ARG(g->krn_gdn_rec, 14, s_dim);
    uint32_t rb = (S == 128) ? (uint32_t)((S + 15) / 16) : (uint32_t)((S + 7) / 8);
    ZE_LAUNCH_B(g, g->krn_gdn_rec, (uint32_t)H_v * rb, 1, 1);
}

int xellm_gpu_gdn_norm_gate_ex(xellm_gpu *g, const float *o, int ld_o,
                             const float *z, int ld_z, const float *nw,
                             void *ha, int ld_ha, float *out_f32, int ld_f32,
                             block_q8 *qa_out, int qstride,
                             int n_tok, int H_v, int S, float eps, int use_sigmoid) {
    if (!g || !g->krn_gdn_norm || n_tok < 1) return -1;
    int32_t ldo = ld_o, ldz = ld_z, ldh = ld_ha, ldf = ld_f32;
    int32_t qsb = qstride * (int32_t)sizeof(block_q8);
    int32_t nt = n_tok, hv = H_v, s_dim = S, us = use_sigmoid ? 1 : 0;
    ZE_PTR(g->krn_gdn_norm, 0, o);
    ZE_ARG(g->krn_gdn_norm, 1, ldo);
    ZE_PTR(g->krn_gdn_norm, 2, z);
    ZE_ARG(g->krn_gdn_norm, 3, ldz);
    ZE_PTR(g->krn_gdn_norm, 4, nw);
    ZE_PTR(g->krn_gdn_norm, 5, ha);
    ZE_ARG(g->krn_gdn_norm, 6, ldh);
    ZE_PTR(g->krn_gdn_norm, 7, out_f32);
    ZE_ARG(g->krn_gdn_norm, 8, ldf);
    ZE_PTR(g->krn_gdn_norm, 9, qa_out);
    ZE_ARG(g->krn_gdn_norm, 10, qsb);
    ZE_ARG(g->krn_gdn_norm, 11, nt);
    ZE_ARG(g->krn_gdn_norm, 12, hv);
    ZE_ARG(g->krn_gdn_norm, 13, s_dim);
    ZE_ARG(g->krn_gdn_norm, 14, eps);
    ZE_ARG(g->krn_gdn_norm, 15, us);
    ZE_LAUNCH_B(g, g->krn_gdn_norm, (uint32_t)((n_tok * H_v + 7) / 8), 1, 1);
}

int xellm_gpu_gdn_norm_gate(xellm_gpu *g, const float *o, int ld_o,
                          const float *z, int ld_z, const float *nw,
                          void *ha, int ld_ha, float *out_f32, int ld_f32,
                          block_q8 *qa_out, int qstride,
                          int n_tok, int H_v, int S, float eps) {
    return xellm_gpu_gdn_norm_gate_ex(g, o, ld_o, z, ld_z, nw, ha, ld_ha,
                                    out_f32, ld_f32, qa_out, qstride,
                                    n_tok, H_v, S, eps, 0);
}

#endif /* XELLM_HAVE_GPU */
