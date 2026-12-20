/* Engine invariants on the tiny synthetic model (real layout, small dims):
 * bitwise determinism across threads / kernels / chunking, exact rewind, error handling, sampler. */
#include "engine.h"
#include "engine_int.h"
#include "synth.h"
#include "check.h"
#include <math.h>
#include <string.h>
#include <sys/stat.h>

static xellm_model M;
static const char *PATH = "build/test-engine.gguf";
#define V 512

static int32_t toks[96];
static void make_tokens(void) { for (int i = 0; i < 96; i++) toks[i] = (int32_t)((i * 7919u + 13u) % V); }

static xellm_engine *mk_engine(int nt, int batch) {
    xellm_engine *e = xellm_engine_new(&M, nt, batch, 0);
    if (!e) { fprintf(stderr, "engine init failed\n"); exit(1); }
    return e;
}
static int all_finite(const float *x, int n) { for (int i = 0; i < n; i++) if (!isfinite(x[i])) return 0; return 1; }
static int same(const float *a, const float *b) { return memcmp(a, b, sizeof(float) * V) == 0; }
static float lg_ref[V];

/* Dense Sylvester matrix oracle, independent of the butterfly implementation. */
static void had_reference(const float *x, float *y, int n, int block, const int8_t *sign, int inverse) {
    for (int base = 0; base < n; base += block) {
        for (int r = 0; r < block; r++) {
            double sum = 0;
            for (int c = 0; c < block; c++) {
                unsigned bits = (unsigned)(r & c), parity = 0;
                while (bits) { parity ^= bits & 1u; bits >>= 1; }
                sum += (parity ? -1.0 : 1.0) * x[base + c] * (inverse ? 1 : sign[base + c]);
            }
            y[base + r] = (float)(sum / sqrt((double)block)) * (inverse ? sign[base + r] : 1);
        }
    }
}

static void check_bonsai_dot_parity(float got, int type, const void *row_w, const float *x,
                                    const block_q8 *qx, int n, int q8_mode) {
    float weights[256];
    quant_dequant_row(type, row_w, weights, n);
    double sum = 0.0, sum_q8 = 0.0, bnd = 0.0;
    const int nb32 = n / QK;
    for (int b32 = 0; b32 < nb32; b32++) {
        double bl1 = 0.0;
        for (int j = 0; j < QK; j++) {
            int i = b32 * QK + j;
            sum += (double)weights[i] * x[i];
            if (q8_mode) {
                sum_q8 += (double)weights[i] * ((double)qx[b32].d * qx[b32].qs[j]);
                bl1 += fabs((double)weights[i]);
            }
        }
        if (q8_mode) bnd += bl1 * (0.52 * fabs((double)qx[b32].d) + 1e-6);
    }
    if (q8_mode) {
        CHECK(fabs(got - sum_q8) < 1e-4 * (fabs(sum_q8) + 1.0));
        CHECK(fabs(got - sum) < bnd + 1e-4);
    } else {
        CHECK(fabs(got - sum) < 1e-5);
    }
}

static void test_bonsai_runtime(void) {
    enum { N = 256, B = 128, ROWS = 3, NB32 = N / QK, NB128 = N / QK_PTQ1_0 };
    int8_t signs[N]; float src[2][N], expected[N], actual[N], grouped[N], weights[N];
    for (int i = 0; i < N; i++) {
        signs[i] = (i % 7 < 3) ? -1 : 1;
        src[0][i] = sinf((float)i * 0.13f); src[1][i] = cosf((float)i * 0.19f);
    }
    memcpy(actual, src[0], sizeof actual);
    had_reference(src[0], expected, N, B, signs, 0);
    xellm_hadamard(actual, N, B, signs, 0);
    for (int i = 0; i < N; i++) CHECK(fabsf(actual[i] - expected[i]) < 2e-6f);
    xellm_hadamard(actual, N, B, signs, 1);
    for (int i = 0; i < N; i++) CHECK(fabsf(actual[i] - src[0][i]) < 2e-6f);

    block_ptq1_0 w[ROWS * N / B];
    for (int b = 0; b < ROWS * N / B; b++) {
        for (int k = 0; k < 24; k++) w[b].qs[k] = (uint8_t)((k * 17 + b * 29) % 243);
        w[b].qh[0] = (uint8_t)(b * 7); w[b].qh[1] = (uint8_t)(80 - b);
        w[b].d = lf_f32_to_f16(0.125f + b * 0.03125f);
    }
    block_q4_0 qw[NB32];
    for (int b = 0; b < NB32; b++) {
        qw[b].d = lf_f32_to_f16(0.0625f);
        for (int k = 0; k < 16; k++) qw[b].qs[k] = (uint8_t)(b * 13 + k);
    }
    uint8_t  ptq_qs[NB32 * 64];
    uint16_t ptq_d[NB128 * 8];
    uint8_t  q4_qs[NB32 * 128];
    uint16_t q4_d[NB32 * 8];
    repack_ptq1_0(w, NB32, ROWS, ptq_qs, ptq_d);
    repack_q4_0(qw, NB32, 1, q4_qs, q4_d);

    xellm_model model = M;
    model.had_block = B;
    model.cfg.gdn_v_grouped = 1; model.cfg.kind[0] = L_GDN;
    model.cfg.ssm_n_group = 2; model.cfg.ssm_dt_rank = 4;
    model.layer[0].out_proj = (qmat){ .w = w, .qs = ptq_qs, .d = ptq_d, .in = N, .out = ROWS,
                                      .type = GT_PTQ1_0, .had_sign = signs, .had_block = B };
    xellm_engine *e = xellm_engine_new(&model, 2, 2, 0);
    CHECK(e != NULL);
    if (!e) return;
    CHECK(e->fp16 == 0);
    xellm_engine_set_fp16(e, 0); xellm_engine_set_gpu(e, 2);
    CHECK(e->fp16 == 0 && !xellm_engine_gpu_active(e));

    qmat plain = { .w = qw, .qs = q4_qs, .d = q4_d, .in = N, .out = 1, .type = GT_Q4_0 };
    float out[2][ROWS], plain_out[2];
    mm_task tasks[] = { { &model.layer[0].out_proj, &out[0][0], ROWS }, { &plain, plain_out, 1 } };
    float norm[N]; for (int i = 0; i < N; i++) norm[i] = 1.0f;
    model.embd = w; model.embd_type = GT_PTQ1_0; model.embd_had_sign = signs;
    model.output_w = w; model.output_type = GT_PTQ1_0; model.out_norm = norm;
    model.output_qm = model.layer[0].out_proj; model.cfg.n_vocab = ROWS;

    /* Test repacked Q8 (fp16=0 across n=1 dot8 & n=2 gemm8) and --fp16 (fp16=1, n=2) */
    const int mode_fp16[3] = { 0, 0, 1 };
    const int mode_n[3]    = { 1, 2, 2 };
    for (int mi = 0; mi < 3; mi++) {
        int fp16 = mode_fp16[mi], n = mode_n[mi];
        xellm_engine_set_fp16(e, fp16);
        CHECK(e->fp16 == fp16);

        xellm_fwd_ctx f = { .engine = e, .model = &model, .cfg = &model.cfg, .layer_w = &model.layer[0], .n_tok = n, .layer = 0 };
        for (int t = 0; t < n; t++) memcpy(e->act_f32_buf + (size_t)t * e->maxk, src[t], sizeof src[t]);
        ops_mm(&f, tasks, 2);
        for (int t = 0; t < n; t++) {
            /* Four tiled heads become [0,2,1,3], without changing recurrence indexing. */
            const int order[] = { 0, 2, 1, 3 };
            for (int h = 0; h < 4; h++) memcpy(grouped + h * 64, src[t] + order[h] * 64, 64 * sizeof(float));
            had_reference(grouped, expected, N, B, signs, 0);
            block_q8 qexp[NB32], qsrc[NB32];
            if (!fp16) { quantize_q8(expected, qexp, N); quantize_q8(src[t], qsrc, N); }
            for (int r = 0; r < ROWS; r++)
                check_bonsai_dot_parity(out[t][r], GT_PTQ1_0, w + r * N / B, expected, qexp, N, !fp16);
            check_bonsai_dot_parity(plain_out[t], GT_Q4_0, qw, src[t], qsrc, N, !fp16);
            CHECK(memcmp(e->act_f32_buf + (size_t)t * e->maxk, src[t], sizeof src[t]) == 0);
        }

        memcpy(e->act_x, src, (size_t)n * sizeof src[0]);
        f.all_logits = 1;
        ops_head(&f, &out[0][0]);
        for (int t = 0; t < n; t++) {
            ops_rmsnorm(src[t], norm, actual, N, model.cfg.eps);
            CHECK(memcmp(e->hlast + t * N, actual, sizeof actual) == 0);
            had_reference(actual, expected, N, B, signs, 0);
            block_q8 qexp[NB32];
            if (!fp16) quantize_q8(expected, qexp, N);
            for (int r = 0; r < ROWS; r++)
                check_bonsai_dot_parity(out[t][r], GT_PTQ1_0, w + r * N / B, expected, qexp, N, !fp16);
        }
    }

    int32_t token = 1;
    ops_embed_to(&model, &token, 1, 1.0f, actual, N);
    quant_dequant_row(GT_PTQ1_0, w + N / B, weights, N);
    had_reference(weights, expected, N, B, signs, 1);
    for (int i = 0; i < N; i++) CHECK(fabsf(actual[i] - expected[i]) < 2e-6f);

    /* FFN-only timing classification, grouped preparation and disabled/reset behavior. */
    model.layer[0].ffn_gate = model.layer[0].out_proj;
    model.layer[0].ffn_up = model.layer[0].out_proj;
    model.layer[0].ffn_down = model.layer[0].out_proj;
    xellm_engine_set_fp16(e, 0);
    xellm_fwd_ctx pf = { .engine = e, .model = &model, .cfg = &model.cfg, .layer_w = &model.layer[0], .n_tok = 2 };
    float gu[2][ROWS], up[2][ROWS], reference[2][ROWS];
    mm_task gu_tasks[] = { { &model.layer[0].ffn_gate, &gu[0][0], ROWS },
                          { &model.layer[0].ffn_up, &up[0][0], ROWS } };
    for (int t = 0; t < 2; t++) memcpy(e->act_f32_buf + (size_t)t * e->maxk, src[t], sizeof src[t]);
    ops_mm(&pf, gu_tasks, 2);
    memcpy(reference, gu, sizeof gu);
    CHECK(e->ffn_prof[0][2].calls == 0);
    xellm_engine_set_profile(e, 1);
    ops_mm(&pf, gu_tasks, 2);
    CHECK(memcmp(reference, gu, sizeof gu) == 0);
    CHECK(memcmp(gu, up, sizeof gu) == 0);
    CHECK(e->ffn_prof[0][2].calls == 1 && e->ffn_prof[0][2].matrices == 2);
    CHECK(e->ffn_prof[0][2].in == N && e->ffn_prof[0][2].out == 2 * ROWS);
    CHECK(e->ffn_prof[0][2].prep > 0 && e->ffn_prof[0][2].gemm > 0);
    CHECK(e->ffn_prof[0][2].weight_bytes == 2 * (NB32 * 64 + NB128 * 8 * 2));
    mm_task dn = { &model.layer[0].ffn_down, &gu[0][0], ROWS };
    ops_mm(&pf, &dn, 1);
    CHECK(e->ffn_prof[1][2].calls == 1 && e->ffn_prof[0][2].calls == 1);
    xellm_engine_reset_profile(e);
    CHECK(e->ffn_prof[0][2].calls == 0 && e->ffn_prof[1][2].weight_bytes == 0);
    xellm_engine_set_profile(e, 0);
    xellm_engine_free(e);
}

static void test_gpu_min_n(void) {
    const char *env = getenv("XELLM_GPU_MIN_N");
    char *saved = env ? strdup(env) : NULL;
    unsetenv("XELLM_GPU_MIN_N");
    xellm_engine *e = mk_engine(1, 64);
    CHECK(e->gpu_min_n == 32);
    CHECK(e->gpu_head == 0);
    xellm_engine_set_gpu_head(e, 1);
    CHECK(e->gpu_head == 1);
    xellm_engine_set_gpu_head(e, 0);
    CHECK(e->gpu_head == 0);
    setenv("XELLM_GPU_MIN_N", "7", 1);
    xellm_engine_set_gpu_min_n(e, 0);
    CHECK(e->gpu_min_n == 7);
    xellm_engine_set_gpu_min_n(e, 3);
    CHECK(e->gpu_min_n == 3);
    xellm_engine_set_gpu_min_n(e, -1);
    CHECK(e->gpu_min_n == 7);
    xellm_engine_free(e);
    e = mk_engine(1, 64);
    CHECK(e->gpu_min_n == 7);
    setenv("XELLM_GPU_MIN_N", "0", 1);
    xellm_engine_set_gpu_min_n(e, 0);
    CHECK(e->gpu_min_n == 32);
    xellm_engine_set_gpu_min_n(NULL, 3);
    xellm_engine_free(e);
    if (saved) { setenv("XELLM_GPU_MIN_N", saved, 1); free(saved); }
    else unsetenv("XELLM_GPU_MIN_N");

    /* Default GPU activation path is --act-f16, with --act-q8 / XELLM_ACT_Q8=1 opt-in */
    const char *env_q8 = getenv("XELLM_ACT_Q8");
    const char *env_f16 = getenv("XELLM_ACT_F16");
    char *saved_q8 = env_q8 ? strdup(env_q8) : NULL;
    char *saved_f16 = env_f16 ? strdup(env_f16) : NULL;
    unsetenv("XELLM_ACT_Q8");
    unsetenv("XELLM_ACT_F16");
    e = mk_engine(1, 64);
    CHECK(e->act_f16 == 1);
    xellm_engine_set_act_f16(e, 0);
    CHECK(e->act_f16 == 0);
    xellm_engine_set_act_f16(e, 1);
    CHECK(e->act_f16 == 1);
    setenv("XELLM_ACT_Q8", "1", 1);
    xellm_engine_set_act_f16(e, -1);
    CHECK(e->act_f16 == 0);
    unsetenv("XELLM_ACT_Q8");
    setenv("XELLM_ACT_F16", "0", 1);
    xellm_engine_set_act_f16(e, -1);
    CHECK(e->act_f16 == 0);
    xellm_engine_free(e);
    if (saved_q8) { setenv("XELLM_ACT_Q8", saved_q8, 1); free(saved_q8); }
    else unsetenv("XELLM_ACT_Q8");
    if (saved_f16) { setenv("XELLM_ACT_F16", saved_f16, 1); free(saved_f16); }
    else unsetenv("XELLM_ACT_F16");
}

static void feed_all(xellm_session *s, int n, float *out) { CHECK(xellm_forward(s, toks, n, out) == 0); }

static void test_determinism(void) {
    float a[V], b[V], c[V];
    xellm_engine *e1 = mk_engine(1, 64); xellm_session *s1 = xellm_session_new(e1, 128);
    feed_all(s1, 90, a);
    CHECK(all_finite(a, V));
    memcpy(lg_ref, a, sizeof a);
    float mx = 0, mn = 0; for (int i = 0; i < V; i++) { if (a[i] > mx) mx = a[i]; if (a[i] < mn) mn = a[i]; }
    CHECK_MSG(mx - mn > 1e-3f, "logits are degenerate (range %g)", mx - mn);

    for (int nt = 2; nt <= 3; nt++) {                       /* thread count must not change a single bit */
        xellm_engine *e = mk_engine(nt, 64); xellm_session *s = xellm_session_new(e, 128);
        feed_all(s, 90, b);
        CHECK_MSG(same(a, b), "threads=%d differs", nt);
        xellm_session_free(s); xellm_engine_free(e);
    }
    xellm_session_free(s1); xellm_engine_free(e1);

    const char *kernels[] = { "ref", "avx2", "vnni" };      /* neither may the dot kernel */
    for (int k = 0; k < 3; k++) {
        setenv("XELLM_KERNEL", kernels[k], 1);
        xellm_engine *e = mk_engine(2, 64); xellm_session *s = xellm_session_new(e, 128);
        feed_all(s, 90, c);
        CHECK_MSG(same(a, c), "kernel=%s (picked %s) differs", kernels[k], xellm_engine_kernel(e));
        xellm_session_free(s); xellm_engine_free(e);
    }
    unsetenv("XELLM_KERNEL");

    {   /* Intel Level Zero XMX GPU DPAS (forced across all batch sizes, if present) must also match bit-for-bit */
        xellm_engine *e = mk_engine(2, 64);
        xellm_engine_set_gpu(e, 2);
        if (xellm_engine_gpu_active(e)) {
            xellm_session *s = xellm_session_new(e, 128);
            feed_all(s, 90, c);
            CHECK_MSG(same(a, c), "gpu xmx (%s) batch=64 differs", xellm_engine_kernel(e));
            xellm_session_reset(s);
            for (int i = 0; i < 90; i++)
                CHECK(xellm_forward(s, toks + i, 1, i == 89 ? c : NULL) == 0);
            CHECK_MSG(same(a, c), "gpu xmx (%s) batch=1 differs", xellm_engine_kernel(e));
            xellm_session_free(s);
        }
        xellm_engine_free(e);
    }
}

static void test_chunking(void) {
    float b[V];
    /* token by token, odd chunk sizes, and a batch smaller than the prompt (internal chunking,
     * including 90 = 24+24+24+18 which transitions from GPU XMX chunks to a CPU tail chunk) */
    const int sizes[] = { 1, 3, 7, 24, 90 };
    for (unsigned k = 0; k < sizeof sizes / sizeof *sizes; k++) {
        int cs = sizes[k]; xellm_engine *e = mk_engine(2, 24); xellm_session *s = xellm_session_new(e, 128);
        for (int off = 0; off < 90; off += cs) {
            int n = 90 - off < cs ? 90 - off : cs;
            CHECK(xellm_forward(s, toks + off, n, off + n == 90 ? b : NULL) == 0);
        }
        CHECK(xellm_session_pos(s) == 90);
        CHECK_MSG(same(lg_ref, b), "chunk size %d differs from single prefill", cs);
        xellm_session_free(s); xellm_engine_free(e);
    }
}

static void test_checkpoint(void) {
    xellm_engine *e = mk_engine(2, 32); xellm_session *s = xellm_session_new(e, 128);
    float l1[V], l2[V], l3[V];
    feed_all(s, 20, NULL);
    xellm_ckpt *ck = xellm_ckpt_save(s);
    CHECK(ck && xellm_ckpt_pos(ck) == 20);
    printf("checkpoint size: %zu bytes (conv state only; KV is truncated by position)\n", xellm_ckpt_bytes(ck));
    CHECK(xellm_forward(s, toks + 20, 40, l1) == 0);          /* run well past the SWA window */
    CHECK(xellm_ckpt_restore(s, ck) == 0 && xellm_session_pos(s) == 20);
    CHECK(xellm_forward(s, toks + 20, 40, l2) == 0);
    CHECK_MSG(same(l1, l2), "replay after restore is not bit-identical");

    /* diverge from the checkpoint's prefix, then a later checkpoint must be refused */
    CHECK(xellm_ckpt_restore(s, ck) == 0);
    int32_t other[5] = { 3, 4, 5, 6, 7 };
    CHECK(xellm_forward(s, other, 5, NULL) == 0);
    xellm_ckpt *late = xellm_ckpt_save(s);                       /* pos 25, prefix = toks[0..20) + other */
    CHECK(xellm_ckpt_restore(s, ck) == 0);                     /* ck is still a valid prefix of this history */
    CHECK(xellm_forward(s, toks + 20, 3, NULL) == 0);          /* different continuation: pos 23 */
    CHECK_MSG(xellm_ckpt_restore(s, late) != 0, "stale checkpoint (pos beyond current) accepted");
    CHECK(xellm_forward(s, toks + 23, 10, NULL) == 0);         /* pos 33 >= 25 but token prefix differs */
    CHECK_MSG(xellm_ckpt_restore(s, late) != 0, "checkpoint with diverged prefix accepted");
    CHECK(xellm_session_pos(s) == 33);                         /* failed restore leaves the session untouched */

    /* restoring into a different session with the same prefix is allowed and exact */
    xellm_session *s2 = xellm_session_new(e, 128);
    feed_all(s2, 20, NULL);
    xellm_ckpt *ck2 = xellm_ckpt_save(s2);
    CHECK(xellm_forward(s2, toks + 20, 40, l3) == 0);
    CHECK(same(l1, l3));
    CHECK(xellm_ckpt_restore(s2, ck2) == 0 && xellm_ckpt_restore(s2, ck) == 0);
    xellm_ckpt_free(ck); xellm_ckpt_free(ck2); xellm_ckpt_free(late);
    xellm_session_free(s); xellm_session_free(s2); xellm_engine_free(e);
}

static void test_errors(void) {
    xellm_engine *e = mk_engine(2, 8); xellm_session *s = xellm_session_new(e, 16);
    float lg[V];
    int32_t bad1[2] = { 1, V }, bad2[2] = { 1, -1 }, ok[4] = { 1, 2, 3, 4 };
    CHECK(xellm_forward(s, bad1, 2, lg) == -1 && xellm_session_pos(s) == 0);
    CHECK(xellm_forward(s, bad2, 2, lg) == -1 && xellm_session_pos(s) == 0);
    CHECK(xellm_forward(s, ok, 0, lg) == -1 && xellm_forward(s, NULL, 1, lg) == -1);
    CHECK(xellm_forward(s, toks, 17, lg) == -2 && xellm_session_pos(s) == 0);     /* ctx 16 */
    CHECK(xellm_forward(s, toks, 16, lg) == 0 && xellm_session_pos(s) == 16);
    CHECK(xellm_forward(s, ok, 1, lg) == -2 && xellm_session_pos(s) == 16);
    xellm_session_reset(s);
    CHECK(xellm_session_pos(s) == 0 && xellm_forward(s, toks, 16, lg) == 0);
    CHECK(xellm_session_new(e, -1) == NULL);
    xellm_session_free(s); xellm_engine_free(e);
}

static void test_fake_fill(void) {
    xellm_engine *e = mk_engine(2, 32); xellm_session *s = xellm_session_new(e, 256);
    float lg[V];
    xellm_session_fake_fill(s, 200, 1);
    CHECK(xellm_session_pos(s) == 200);
    CHECK(xellm_forward(s, toks, 8, lg) == 0 && all_finite(lg, V));
    CHECK(xellm_session_state_bytes(s) > 0);
    xellm_session_free(s); xellm_engine_free(e);
}

static void test_sampler(void) {
    float lg[V]; for (int i = 0; i < V; i++) lg[i] = (float)(i % 17) * 0.1f;
    lg[300] = 9.0f;
    xellm_sampler sp; xellm_sampler_init(&sp, 0.0f, 40, 0.95f, 0.0f, 1.0f, 64, 1);
    CHECK(xellm_sample(&sp, lg, V) == 300);
    xellm_sampler_init(&sp, 1.0f, 1, 1.0f, 0.0f, 1.0f, 64, 5);
    for (int i = 0; i < 50; i++) CHECK(xellm_sample(&sp, lg, V) == 300);          /* top-k 1 */
    xellm_sampler_init(&sp, 1.0f, 40, 0.01f, 0.0f, 1.0f, 64, 5);
    for (int i = 0; i < 50; i++) CHECK(xellm_sample(&sp, lg, V) == 300);          /* tiny top-p */
    float two[V]; for (int i = 0; i < V; i++) two[i] = -50.0f; two[10] = 0.0f; two[20] = 0.0f;
    int c10 = 0, c20 = 0, other = 0;
    xellm_sampler_init(&sp, 1.0f, 0, 1.0f, 0.0f, 1.0f, 64, 99);
    for (int i = 0; i < 2000; i++) { int t = xellm_sample(&sp, two, V); if (t == 10) c10++; else if (t == 20) c20++; else other++; }
    CHECK_MSG(c10 > 800 && c20 > 800 && other == 0, "c10=%d c20=%d other=%d", c10, c20, other);

    /* Test min-p cutoff */
    float mp_lg[V]; for (int i = 0; i < V; i++) mp_lg[i] = -100.0f;
    mp_lg[100] = 10.0f;
    mp_lg[200] = 9.0f; /* 9.0 < 10.0 + log(0.5) ≈ 9.307 */
    xellm_sampler_init(&sp, 1.0f, 50, 1.0f, 0.5f, 1.0f, 64, 1);
    for (int i = 0; i < 50; i++) CHECK(xellm_sample(&sp, mp_lg, V) == 100);

    /* Test repeat penalty */
    float rp_lg[V]; for (int i = 0; i < V; i++) rp_lg[i] = -100.0f;
    rp_lg[50] = 10.0f;
    rp_lg[60] = 9.2f;
    xellm_sampler_init(&sp, 0.0f, 50, 1.0f, 0.0f, 1.2f, 64, 1);
    xellm_sampler_accept(&sp, 50); /* 50 penalized: 10.0 / 1.2 ≈ 8.33 < 9.2 */
    CHECK(xellm_sample(&sp, rp_lg, V) == 60);

    /* After reset, 50 wins again */
    rp_lg[50] = 10.0f; rp_lg[60] = 9.2f;
    xellm_sampler_reset(&sp);
    CHECK(xellm_sample(&sp, rp_lg, V) == 50);
}

static void test_long_flash_decoding(void) {
    /* 300 tokens crosses XELLM_KV_CHUNK=256, testing multi-chunk Flash-Decoding (n=1) vs PP FlashAttention */
    int32_t lt[300];
    for (int i = 0; i < 300; i++) lt[i] = (int32_t)((i * 7919u + 13u) % V);
    float ref[V], got[V];
    xellm_engine *e1 = mk_engine(1, 300); xellm_session *s1 = xellm_session_new(e1, 320);
    CHECK(xellm_forward(s1, lt, 300, ref) == 0);
    xellm_session_free(s1); xellm_engine_free(e1);

    xellm_engine *e3 = mk_engine(3, 128); xellm_session *s3 = xellm_session_new(e3, 320);
    CHECK(xellm_forward(s3, lt, 290, NULL) == 0);
    for (int i = 290; i < 300; i++)
        CHECK(xellm_forward(s3, &lt[i], 1, i == 299 ? got : NULL) == 0);
    CHECK_MSG(same(ref, got), "multi-chunk Flash-Decoding (T=300, nt=3) differs from single-thread prefill");
    xellm_session_free(s3); xellm_engine_free(e3);
}

static void test_dynamic_batch(void) {
    /* Verify dynamic power-of-2 batch scaling and SWA KV ring wraparound remapping. */
    int32_t tok_dyn[200];
    for (int i = 0; i < 200; i++) tok_dyn[i] = (int32_t)((i * 2654435761u + 7u) % V);

    float ref[V], got[V];
    xellm_engine *er = mk_engine(1, 200);
    xellm_session *sr = xellm_session_new(er, 256);
    CHECK(xellm_forward(sr, tok_dyn, 200, ref) == 0);
    xellm_session_free(sr);
    xellm_engine_free(er);

    xellm_engine *ed = mk_engine(2, 0);
    int b0 = xellm_engine_batch(ed), bmax = xellm_engine_max_batch(ed);
    CHECK(b0 >= 1 && (b0 & (b0 - 1)) == 0);
    CHECK(bmax >= b0 && (bmax & (bmax - 1)) == 0);
    CHECK(bmax >= 256);

    xellm_session *sd = xellm_session_new(ed, 256);
    CHECK(xellm_session_batch(sd) == bmax);
    /* Advance past SWA window (8) while batch is still initial (64), then grow batch past 64 -> 256. */
    CHECK(xellm_forward(sd, tok_dyn, 15, NULL) == 0);
    CHECK(xellm_forward(sd, tok_dyn + 15, 185, got) == 0);
    int b1 = xellm_engine_batch(ed);
    CHECK(b1 >= 256 && (b1 & (b1 - 1)) == 0);
    CHECK_MSG(same(ref, got), "dynamic pow2 batch (SWA wrap + grow) differs from reference");
    xellm_session_free(sd);
    xellm_engine_free(ed);
}

static void test_abort(void) {
    xellm_engine *e = mk_engine(1, 0);
    xellm_session *s = xellm_session_new(e, 64);
    float *lg = malloc(sizeof(float) * M.cfg.n_vocab);
    int32_t prompt[16];
    for (int i = 0; i < 16; i++) prompt[i] = (i % (M.cfg.n_vocab - 3)) + 3;

    volatile sig_atomic_t ab = 1;
    xellm_session_set_abort(s, &ab);
    CHECK(xellm_forward(s, prompt, 16, lg) == -3);
    CHECK(xellm_session_pos(s) == 0);

    ab = 0;
    CHECK(xellm_forward(s, prompt, 16, lg) == 0);
    CHECK(xellm_session_pos(s) == 16);

    xellm_session_set_abort(s, NULL);
    free(lg);
    xellm_session_free(s);
    xellm_engine_free(e);
}

static void test_all_pos_logits(void) {
    const int vocab = M.cfg.n_vocab;
    const int N = 16;
    int32_t prompt[16];
    for (int i = 0; i < N; i++) prompt[i] = (i * 7 + 3) % (vocab - 3) + 3;

    xellm_engine *e1 = mk_engine(1, 0);
    xellm_session *s1 = xellm_session_new(e1, 64);
    float *all_lg = malloc(sizeof(float) * (size_t)N * (size_t)vocab);
    CHECK(xellm_forward_spec(s1, prompt, N, all_lg, NULL) == 0);

    xellm_engine *e2 = mk_engine(1, 0);
    xellm_session *s2 = xellm_session_new(e2, 64);
    float *step_lg = malloc(sizeof(float) * (size_t)vocab);
    for (int i = 0; i < N; i++) {
        CHECK(xellm_forward(s2, &prompt[i], 1, step_lg) == 0);
        CHECK_MSG(same(all_lg + (size_t)i * (size_t)vocab, step_lg), "all_pos logit mismatch vs 1-tok step");
    }
    free(all_lg);
    free(step_lg);
    xellm_session_free(s1); xellm_engine_free(e1);
    xellm_session_free(s2); xellm_engine_free(e2);
}

static void test_inkling2(int looped) {
    const char *ipath = looped ? "build/test-ink2-loop.gguf" : "build/test-ink2.gguf";
    char err[256];
    xellm_model im;
    CHECK_MSG(synth_write_inkling2(ipath, 42u + (uint32_t)looped, looped, err, sizeof err) == 0, "%s", err);
    CHECK_MSG(xellm_model_open(&im, ipath, err, sizeof err) == 0, "%s", err);
    const int iv = im.cfg.n_vocab;
    CHECK(iv == 60 && im.cfg.n_vocab_padded == 64);
    CHECK(im.cfg.arch == (looped ? ARCH_INKLING2_LOOP : ARCH_INKLING2));
    CHECK(im.cfg.n_layer == (looped ? 10 : 6));

    int32_t itoks[20];
    for (int i = 0; i < 20; i++) itoks[i] = (i * 13 + 5) % iv;

    float *lg_pp = calloc((size_t)iv, sizeof(float));
    float *lg_1b1 = calloc((size_t)iv, sizeof(float));
    float *lg_nt4 = calloc((size_t)iv, sizeof(float));
    float *lg_fp16 = calloc((size_t)iv, sizeof(float));

    xellm_engine *e1 = xellm_engine_new(&im, 1, 16, 0);
    xellm_engine_set_gpu(e1, 0);
    CHECK(xellm_engine_gpu_active(e1) == 0);
    xellm_session *s1 = xellm_session_new(e1, 64);
    CHECK(xellm_forward(s1, itoks, 20, lg_pp) == 0);
    CHECK(all_finite(lg_pp, iv));

    /* 1-by-1 decode parity */
    xellm_session_reset(s1);
    for (int i = 0; i < 20; i++) {
        CHECK(xellm_forward(s1, &itoks[i], 1, lg_1b1) == 0);
    }
    double max_diff = 0.0;
    for (int i = 0; i < iv; i++) {
        double d = fabs((double)lg_pp[i] - (double)lg_1b1[i]);
        if (d > max_diff) max_diff = d;
    }
    CHECK_MSG(max_diff < 1e-4, "inkling2 looped=%d pp vs 1b1 max_diff=%g", looped, max_diff);

    /* Multi-thread determinism */
    xellm_engine *e4 = xellm_engine_new(&im, 4, 16, 0);
    xellm_engine_set_gpu(e4, 0);
    xellm_session *s4 = xellm_session_new(e4, 64);
    CHECK(xellm_forward(s4, itoks, 20, lg_nt4) == 0);
    double nt_diff = 0.0;
    for (int i = 0; i < iv; i++) {
        double d = fabs((double)lg_pp[i] - (double)lg_nt4[i]);
        if (d > nt_diff) nt_diff = d;
    }
    CHECK_MSG(nt_diff < 1e-5, "inkling2 looped=%d nt1 vs nt4 diff=%g", looped, nt_diff);

    /* Checkpoint save/restore parity */
    xellm_session_reset(s1);
    CHECK(xellm_forward(s1, itoks, 12, NULL) == 0);
    xellm_ckpt *ck = xellm_ckpt_save(s1);
    CHECK(ck != NULL && xellm_ckpt_pos(ck) == 12);
    CHECK(xellm_forward(s1, itoks + 12, 8, lg_1b1) == 0);
    CHECK(xellm_ckpt_restore(s1, ck) == 0);
    CHECK(xellm_session_pos(s1) == 12);
    CHECK(xellm_forward(s1, itoks + 12, 8, lg_nt4) == 0);
    CHECK_MSG(memcmp(lg_1b1, lg_nt4, (size_t)iv * sizeof(float)) == 0, "inkling2 ckpt restore mismatch");
    xellm_ckpt_free(ck);

    /* Speculative conv_snaps + rollback parity */
    xellm_session_reset(s1);
    CHECK(xellm_forward(s1, itoks, 10, NULL) == 0);
    size_t cbytes = xellm_session_conv_bytes(s1);
    CHECK(cbytes > 0);
    float *snaps = malloc(6 * cbytes);
    CHECK(xellm_forward_spec(s1, itoks + 10, 6, NULL, snaps) == 0);
    xellm_session_rollback(s1, 12, snaps + (size_t)1 * (cbytes / sizeof(float)));
    CHECK(xellm_session_pos(s1) == 12);
    CHECK(xellm_forward(s1, itoks + 12, 8, lg_nt4) == 0);
    CHECK_MSG(memcmp(lg_1b1, lg_nt4, (size_t)iv * sizeof(float)) == 0, "inkling2 rollback mismatch");
    free(snaps);

    /* --fp16 precision mode */
    xellm_session_reset(s1);
    xellm_engine_set_fp16(e1, 1);
    CHECK(xellm_forward(s1, itoks, 20, lg_fp16) == 0);
    CHECK(all_finite(lg_fp16, iv));

    /* GPU --act-f16 XMX + hybrid MoE parity (prefill + decode + checkpoint/rollback) */
    if (xellm_gpu_available()) {
        xellm_engine *eg = xellm_engine_new(&im, 4, 16, 0);
        CHECK(eg != NULL);
        xellm_engine_set_gpu(eg, 2);
        xellm_engine_set_act_f16(eg, 1);
        CHECK(xellm_engine_gpu_active(eg) == 1);
        xellm_session *sg = xellm_session_new(eg, 64);
        CHECK(sg != NULL);

        float *lg_gpu = calloc((size_t)iv, sizeof(float));
        float *lg_mix = calloc((size_t)iv, sizeof(float));
        CHECK(xellm_forward(sg, itoks, 20, lg_gpu) == 0);
        CHECK(all_finite(lg_gpu, iv));

        double dot = 0.0, na = 0.0, nb = 0.0, gmax = 0.0;
        for (int i = 0; i < iv; i++) {
            double a = lg_pp[i], b = lg_gpu[i];
            dot += a * b; na += a * a; nb += b * b;
            double d = fabs(a - b);
            if (d > gmax) gmax = d;
        }
        double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-12);
        double cos_min = looped ? 0.975 : 0.995;
        CHECK_MSG(cos_sim > cos_min, "inkling2 looped=%d GPU vs CPU cos=%.6f max_diff=%g", looped, cos_sim, gmax);

        /* Hybrid: GPU prefill (12) + 1-by-1 decode (8) */
        xellm_session_reset(sg);
        xellm_engine_set_gpu(eg, 1);
        xellm_engine_set_gpu_min_n(eg, 4);
        CHECK(xellm_forward(sg, itoks, 12, NULL) == 0);
        xellm_ckpt *gck = xellm_ckpt_save(sg);
        CHECK(gck != NULL);
        for (int i = 12; i < 20; i++) CHECK(xellm_forward(sg, &itoks[i], 1, lg_mix) == 0);
        double dot2 = 0.0, na2 = 0.0, nb2 = 0.0;
        for (int i = 0; i < iv; i++) {
            double a = lg_pp[i], b = lg_mix[i];
            dot2 += a * b; na2 += a * a; nb2 += b * b;
        }
        double cos2 = dot2 / (sqrt(na2) * sqrt(nb2) + 1e-12);
        CHECK_MSG(cos2 > cos_min, "inkling2 looped=%d GPU prefill + CPU decode cos=%.6f", looped, cos2);

        /* Checkpoint restore after GPU prefill */
        CHECK(xellm_ckpt_restore(sg, gck) == 0);
        float *lg_mix2 = calloc((size_t)iv, sizeof(float));
        for (int i = 12; i < 20; i++) CHECK(xellm_forward(sg, &itoks[i], 1, lg_mix2) == 0);
        CHECK_MSG(memcmp(lg_mix, lg_mix2, (size_t)iv * sizeof(float)) == 0, "inkling2 GPU ckpt restore mismatch");
        xellm_ckpt_free(gck);

        free(lg_gpu); free(lg_mix); free(lg_mix2);
        xellm_session_free(sg); xellm_engine_free(eg);
    }

    free(lg_pp); free(lg_1b1); free(lg_nt4); free(lg_fp16);
    xellm_session_free(s4); xellm_engine_free(e4);
    xellm_session_free(s1); xellm_engine_free(e1);
    xellm_model_close(&im);
    remove(ipath);
}

typedef struct {
    int stage_idx;
    int seen[4];
    int last_done[4];
    int bad;
} open_prog_state;

static void on_open_progress(void *user, const char *stage, size_t cur, size_t total) {
    open_prog_state *st = (open_prog_state *)user;
    static const char *names[4] = { "gguf", "alloc", "repack", "vectors" };
    int idx = -1;
    for (int i = 0; i < 4; i++) {
        if (stage && !strcmp(stage, names[i])) { idx = i; break; }
    }
    if (idx < 0 || total == 0 || cur > total || idx < st->stage_idx) {
        st->bad = 1;
        return;
    }
    st->stage_idx = idx;
    st->seen[idx] = 1;
    if (cur == total) st->last_done[idx] = 1;
}

typedef struct {
    int count;
    int expected_n;
    int bad;
} layer_cb_rec;

static void on_layer_cb_rec(void *user, int cur_layer, int n_layers) {
    layer_cb_rec *r = (layer_cb_rec *)user;
    r->count++;
    if (n_layers != r->expected_n || cur_layer != r->count) r->bad = 1;
}

static void test_gpu_layer_cb(void) {
    if (!xellm_gpu_available()) return;
    const char *gpath = "build/test-engine-gpu-cb.gguf";
    char err[256];
    synth_spec sp = synth_spec_tiny();
    sp.n_head = 2;
    sp.n_kv_head = 2;
    sp.head_dim = 128;
    xellm_model gm;
    CHECK(synth_write(gpath, &sp, err, sizeof err) == 0);
    CHECK(xellm_model_open(&gm, gpath, err, sizeof err) == 0);

    /* Test all three GPU prefill paths: gpu_pipe (0), gpu_act_f16 (1), gpu_act_f32 (2). */
    for (int mode = 0; mode < 3; mode++) {
        xellm_engine *e = xellm_engine_new(&gm, 2, 64, 0);
        CHECK(e != NULL);
        xellm_engine_set_gpu(e, 2);
        xellm_engine_set_gpu_min_n(e, 4);
        xellm_engine_set_act_f16(e, mode == 1 ? 1 : 0);
        xellm_engine_set_act_f32(e, mode == 2 ? 1 : 0);
        if (xellm_engine_gpu_active(e)) {
            xellm_session *s = xellm_session_new(e, 64);
            CHECK(s != NULL);
            layer_cb_rec rec = { 0, gm.cfg.n_layer, 0 };
            xellm_session_set_layer_cb(s, on_layer_cb_rec, &rec);
            CHECK(xellm_forward(s, toks, 8, NULL) == 0);
            xellm_session_set_layer_cb(s, NULL, NULL);
            CHECK_MSG(rec.bad == 0 && rec.count == gm.cfg.n_layer,
                      "gpu mode=%d layer_cb bad=%d count=%d expected=%d",
                      mode, rec.bad, rec.count, gm.cfg.n_layer);
            xellm_session_free(s);
        }
        xellm_engine_free(e);
    }

    xellm_model_close(&gm);
    remove(gpath);
}

static void test_model_open_progress(void) {
    xellm_model pm;
    char err[256];
    open_prog_state pst = { 0 };
    CHECK(xellm_model_open_ex(&pm, PATH, err, sizeof err, on_open_progress, &pst) == 0);
    CHECK(pst.bad == 0);
    for (int i = 0; i < 4; i++) {
        CHECK(pst.seen[i] == 1);
        CHECK(pst.last_done[i] == 1);
    }
    xellm_model_close(&pm);
}

static void test_profile_boundaries(void) {
    xellm_engine *e = xellm_engine_new(&M, 1, 8, 0);
    CHECK(e != NULL); if (!e) return;
    xellm_session *s = xellm_session_new(e, 32);
    CHECK(s != NULL); if (!s) { xellm_engine_free(e); return; }
    float logits[2 * V];
    xellm_engine_set_profile(e, 1);
    CHECK(xellm_forward(s, toks, 2, logits) == 0);
    CHECK(e->mtp_prof.forward_wall > 0);
    xellm_engine_reset_profile(e);
    CHECK(e->mtp_prof.forward_wall == 0 && e->mtp_prof.draft_wall == 0);
    CHECK(xellm_forward_spec(s, toks + 2, 2, logits, NULL) == 0);
    CHECK(e->mtp_prof.verify_wall > 0);
    xellm_session_rollback(s, 2, NULL);
    CHECK(e->mtp_prof.rollback_wall > 0);
    xellm_engine_set_profile(e, 0);
    double before = e->mtp_prof.forward_wall;
    CHECK(xellm_forward(s, toks, 1, logits) == 0);
    CHECK(e->mtp_prof.forward_wall == before);
    xellm_session_free(s); xellm_engine_free(e);
}

static void test_gdn_norm_reuse(void) {
    xellm_engine *e = xellm_engine_new(&M, 2, 8, 0);
    CHECK(e != NULL); if (!e) return;
    xellm_engine_set_fp16(e, 1);
    xellm_config c = M.cfg; c.ssm_dt_rank = 3;
    const int E = c.n_embd;
    float *aw = malloc(3 * E * sizeof(float)), *bw = malloc(3 * E * sizeof(float));
    CHECK(aw && bw); if (!aw || !bw) { free(aw); free(bw); xellm_engine_free(e); return; }
    for (int i = 0; i < 3 * E; i++) { aw[i] = sinf(i * 0.13f) * 0.001f; bw[i] = cosf(i * 0.1f) * 0.01f; }
    float dt[] = {-21, 0, 21}, a[] = {-0.1f, -0.5f, -1};
    xellm_layer layer = { .attn_norm = M.layer[0].attn_norm, .ssm_alpha = aw, .ssm_beta = bw, .ssm_dt = dt, .ssm_a = a };
    xellm_fwd_ctx f = { .engine = e, .model = &M, .cfg = &c, .layer_w = &layer };
    for (int n = 1; n <= 8; n++) {
        f.n_tok = n;
        for (int i = 0; i < n * E; i++) e->act_x[i] = sinf(i * 0.017f);
        ops_norm_quant(&f, e->act_x, E, layer.attn_norm);
        float d[24], b[24], rd[24], rb[24];
        ops_gdn_prep_alpha_beta(&f, rd, rb);
        ops_gdn_prep_from_norm(&f, e->act_f32_buf, e->maxk, d, b);
        CHECK(memcmp(d, rd, n * 3 * sizeof(float)) == 0);
        CHECK(memcmp(b, rb, n * 3 * sizeof(float)) == 0);
    }
    free(aw); free(bw); xellm_engine_free(e);
}

static void test_gdn_project_exact(void) {
    const int widths[] = {16, 31, 128, 5120};
    const float offsets[] = {-24.0f, 0.0f, 20.0f, 24.0f};
    float x[8 * 5120], aw[5120], bw[5120];
    for (int i = 0; i < 8 * 5120; i++) x[i] = sinf(i * 0.13f);
    for (int i = 0; i < 5120; i++) {
        aw[i] = (i % 19 - 9) * 0.001f;
        bw[i] = (i % 23 - 11) * 0.002f;
    }
    for (unsigned w = 0; w < sizeof widths / sizeof *widths; w++)
        for (int n = 1; n <= 8; n++)
            for (unsigned o = 0; o < sizeof offsets / sizeof *offsets; o++) {
                float d[8 * 3], b[8 * 3], rd[8 * 3], rb[8 * 3];
                for (int i = 0; i < 24; i++) d[i] = b[i] = rd[i] = rb[i] = -123.0f;
                ops_gdn_project(x, aw, bw, widths[w], n, offsets[o], -0.5f, rd, rb, 3, 0);
                ops_gdn_project(x, aw, bw, widths[w], n, offsets[o], -0.5f, d, b, 3, 1);
                CHECK(memcmp(d, rd, sizeof d) == 0);
                CHECK(memcmp(b, rb, sizeof b) == 0);
            }
}

static void test_tq4_engine(void) {
    /* Verify --kv-tq4 memory reduction, logit parity vs FP16, and GPU vs CPU parity */
    xellm_engine_cfg cfg_f16 = xellm_engine_cfg_default();
    cfg_f16.nthreads = 2; cfg_f16.max_batch = 32; cfg_f16.gpu_mode = 0; cfg_f16.kv_f16 = 1;
    xellm_engine *ef = xellm_engine_create(&M, &cfg_f16);
    xellm_session *sf = xellm_session_new(ef, 256);

    xellm_engine_cfg cfg_tq4 = xellm_engine_cfg_default();
    cfg_tq4.nthreads = 2; cfg_tq4.max_batch = 32; cfg_tq4.gpu_mode = 0; cfg_tq4.kv_tq4 = 1;
    xellm_engine *et = xellm_engine_create(&M, &cfg_tq4);
    xellm_session *st = xellm_session_new(et, 256);

    CHECK(xellm_session_kv_fmt(sf) == XELLM_KV_FMT_F16);
    CHECK(xellm_session_kv_fmt(st) == XELLM_KV_FMT_TQ4);
    CHECK_MSG(xellm_session_state_bytes(st) < xellm_session_state_bytes(sf),
              "tq4 state_bytes=%zu should be < f16 state_bytes=%zu",
              xellm_session_state_bytes(st), xellm_session_state_bytes(sf));

    float lg_f16[V], lg_tq4[V];
    CHECK(xellm_forward(sf, toks, 64, lg_f16) == 0);
    CHECK(xellm_forward(st, toks, 64, lg_tq4) == 0);
    /* Decode 1 token as well to exercise Flash-Decoding */
    CHECK(xellm_forward(sf, toks + 64, 1, lg_f16) == 0);
    CHECK(xellm_forward(st, toks + 64, 1, lg_tq4) == 0);

    double dot = 0, nf = 0, nt = 0, sq_diff = 0;
    for (int i = 0; i < V; i++) {
        dot += (double)lg_f16[i] * lg_tq4[i];
        nf += (double)lg_f16[i] * lg_f16[i];
        nt += (double)lg_tq4[i] * lg_tq4[i];
        double d = (double)lg_f16[i] - lg_tq4[i];
        sq_diff += d * d;
    }
    double cos_sim = dot / sqrt(nf * nt);
    double rel_rms = sqrt(sq_diff / nf);
    CHECK_MSG(cos_sim >= 0.995 && rel_rms <= 0.08,
              "tq4 vs f16 parity cos=%.5f rel_rms=%.5f", cos_sim, rel_rms);

    /* GPU vs CPU parity with TQ4 if GPU is available */
    xellm_engine_cfg cfg_gpu = cfg_tq4;
    cfg_gpu.gpu_mode = 2;
    xellm_engine *eg = xellm_engine_create(&M, &cfg_gpu);
    if (eg && xellm_engine_gpu_active(eg)) {
        xellm_session *sg = xellm_session_new(eg, 256);
        float lg_gpu[V];
        CHECK(xellm_forward(sg, toks, 64, lg_gpu) == 0);
        CHECK(xellm_forward(sg, toks + 64, 1, lg_gpu) == 0);
        double gdot = 0, gsq = 0, gn = 0;
        for (int i = 0; i < V; i++) {
            gdot += (double)lg_tq4[i] * lg_gpu[i];
            gn += (double)lg_tq4[i] * lg_tq4[i];
            double d = (double)lg_tq4[i] - lg_gpu[i];
            gsq += d * d;
        }
        double gcos = gdot / sqrt(gn * gdot + 1e-12);
        double grel = sqrt(gsq / (gn + 1e-12));
        (void)gcos;
        CHECK_MSG(grel <= 0.05, "tq4 gpu vs cpu rel_rms=%.5f", grel);
        xellm_session_free(sg);
    }
    xellm_engine_free(eg);
    xellm_session_free(sf); xellm_engine_free(ef);
    xellm_session_free(st); xellm_engine_free(et);
}

int main(void) {
    mkdir("build", 0777);
    char err[256]; synth_spec sp = synth_spec_tiny();
    if (synth_write(PATH, &sp, err, sizeof err) || xellm_model_open(&M, PATH, err, sizeof err)) { fprintf(stderr, "setup: %s\n", err); return 1; }
    make_tokens();
    test_bonsai_runtime();
    test_gdn_project_exact();
    test_gdn_norm_reuse();
    test_profile_boundaries();
    test_gpu_min_n();
    /* make the SWA layers really mask: window of 8 while the prompt is 90 long */
    for (int l = 0; l < M.cfg.n_layer; l++) if (M.cfg.kind[l] == L_ATTN && M.cfg.window[l]) M.cfg.window[l] = 8;
    test_determinism(); test_chunking(); test_checkpoint(); test_errors(); test_fake_fill(); test_sampler(); test_long_flash_decoding(); test_dynamic_batch(); test_abort(); test_all_pos_logits();
    test_model_open_progress();
    test_gpu_layer_cb();
    test_tq4_engine();
    {
        xellm_model_mem_stats ms;
        xellm_model_mem_breakdown(&M, &ms);
        CHECK(ms.ram_trunk_bytes > 0);
        CHECK(ms.mmap_embd_bytes > 0);
        CHECK(ms.ram_total_bytes == ms.ram_trunk_bytes + ms.ram_head_bytes + ms.ram_moe_bytes + ms.ram_mtp_bytes);
        CHECK(ms.mmap_total_bytes == ms.mmap_embd_bytes + ms.mmap_ple_bytes + ms.mmap_moe_bytes + ms.mmap_other_bytes);
        CHECK(ms.moe_n_expert == 0);
    }
    xellm_model_close(&M); remove(PATH);
    test_inkling2(0);
    test_inkling2(1);
    DONE("test_engine");
}
