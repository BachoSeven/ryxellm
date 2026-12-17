#define _GNU_SOURCE
#include "engine_int.h"
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static int cmp(const void *a,const void *b) { double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y); }
static int bench_norm_reuse(void) {
    const int E = 5120, H = 48, LD = 17408;
    float *w = malloc((size_t)E * H * 2 * sizeof(float));
    float *x = malloc(8 * E * sizeof(float)), *norm = malloc(E * sizeof(float));
    float *scratch = malloc(8 * E * sizeof(float)), *xn = malloc(8 * LD * sizeof(float));
    if (!w || !x || !norm || !scratch || !xn) return 1;
    float dt[48], a[48], d[384], b[384], rd[384], rb[384];
    for (int i = 0; i < E * H * 2; i++) w[i] = sinf(i * 0.01f) * 0.001f;
    for (int i = 0; i < E * 8; i++) x[i] = cosf(i * 0.03f);
    for (int i = 0; i < E; i++) norm[i] = 1.0f;
    for (int h = 0; h < H; h++) { dt[h] = 0.1f; a[h] = -0.5f; }
    xellm_config c = { .n_embd = E, .ssm_dt_rank = H, .eps = 1e-6f };
    xellm_layer layer = { .attn_norm = norm, .ssm_alpha = w, .ssm_beta = w + E * H, .ssm_dt = dt, .ssm_a = a };
    puts("threads,n,sequence,arm,sample,ns_per_stage");
    for (int threads = 1; threads <= 10; threads += 9) {
        xellm_engine e = { .pool = pool_create(threads, 1), .act_x = x }; e.scratch_b[2] = scratch;
        if (!e.pool) return 1;
        xellm_fwd_ctx f = { .engine = &e, .cfg = &c, .layer_w = &layer };
        for (int n = 1; n <= 4; n++) {
            f.n_tok = n;
            for (int t = 0; t < n; t++) ops_rmsnorm(x + t * E, norm, xn + t * LD, E, c.eps);
            ops_gdn_prep_alpha_beta(&f, rd, rb);
            ops_gdn_prep_from_norm(&f, xn, LD, d, b);
            if (memcmp(d, rd, n * H * sizeof(float)) || memcmp(b, rb, n * H * sizeof(float))) return 2;
            for (int seq = 0; seq < 2; seq++) for (int arm = 0; arm < 3; arm++)
                for (int sample = -1; sample < 6; sample++) {
                    double start = now();
                    for (int r = 0; r < 128; r++) {
                        if (arm == 1) ops_gdn_prep_from_norm(&f, xn, LD, d, b);
                        else ops_gdn_prep_alpha_beta(&f, d, b);
                    }
                    if (sample >= 0) printf("%d,%d,%d,%s,%d,%.3f\n", threads, n, seq, arm == 1 ? "candidate" : "control", sample, (now()-start)*1e9/128);
                }
        }
        pool_destroy(e.pool);
    }
    free(w); free(x); free(norm); free(scratch); free(xn); return 0;
}

static void *alloc64_touched(size_t bytes) {
    void *p = NULL;
    size_t sz = bytes ? bytes : 64;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    volatile uint8_t *vp = (volatile uint8_t *)p;
    for (size_t i = 0; i < sz; i += 4096) vp[i] = 0;
    if (sz > 0) vp[sz - 1] = 0;
    return p;
}

static size_t read_llc_bytes(void) {
    FILE *f = fopen("/sys/devices/system/cpu/cpu0/cache/index3/size", "r");
    if (!f) return 24u * 1024u * 1024u;
    unsigned long val = 0;
    char unit = 0;
    int ok = fscanf(f, "%lu%c", &val, &unit);
    fclose(f);
    if (ok < 1 || val == 0) return 24u * 1024u * 1024u;
    if (ok >= 2 && (unit == 'K' || unit == 'k')) return (size_t)val * 1024u;
    if (ok >= 2 && (unit == 'M' || unit == 'm')) return (size_t)val * 1024u * 1024u;
    return (size_t)val;
}

static void read_thp_status(char *buf, size_t cap) {
    snprintf(buf, cap, "unknown");
    FILE *f = fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
    if (!f) return;
    if (fgets(buf, (int)cap, f)) {
        size_t len = strlen(buf);
        while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = 0;
    }
    fclose(f);
}

static int cpu_core_perf(int cpu) {
    char path[128];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/acpi_cppc/highest_perf", cpu);
    FILE *f = fopen(path, "r");
    int v = -1;
    if (f) {
        if (fscanf(f, "%d", &v) != 1) v = -1;
        fclose(f);
    }
    return v;
}

typedef struct { int cpus[64]; } aff_diag_t;
static void aff_diag_job(void *ctx, int tid, int nth) {
    (void)nth;
    aff_diag_t *d = ctx;
    if (tid < 64) d->cpus[tid] = sched_getcpu();
}

static void print_pool_affinity(pool *p) {
    int nt = pool_size(p);
    aff_diag_t d;
    memset(&d, -1, sizeof d);
    pool_run(p, aff_diag_job, &d);
    printf("affinity nt=%d:", nt);
    for (int i = 0; i < nt && i < 64; i++) {
        int perf = d.cpus[i] >= 0 ? cpu_core_perf(d.cpus[i]) : -1;
        const char *kind = perf >= 80 ? "P" : (perf >= 50 ? "E" : (perf > 0 ? "LPE" : "?"));
        printf(" t%d=cpu%d(%s)", i, d.cpus[i], kind);
    }
    putchar('\n');
}

static void init_ptq_repacked(int in, int out, int8_t *had_sign, int had_block,
                              uint8_t **qs_out, uint16_t **d_out,
                              size_t *qs_bytes_out, size_t *d_bytes_out,
                              block_ptq1_0 **raw_out, uint64_t seed) {
    const int nb128 = in / QK_PTQ1_0;
    const int nb32 = in / QK;
    const int groups = (out + 7) / 8;
    size_t raw_bytes = (size_t)out * nb128 * sizeof(block_ptq1_0);
    size_t qs_bytes = (size_t)groups * nb32 * 64;
    size_t d_bytes = (size_t)groups * nb128 * 8 * sizeof(uint16_t);
    block_ptq1_0 *raw = malloc(raw_bytes);
    uint8_t *qs = alloc64_touched(qs_bytes);
    uint16_t *d = alloc64_touched(d_bytes);
    if (!raw || !qs || !d) { fprintf(stderr, "OOM in init_ptq_repacked\n"); exit(1); }
    for (int r = 0; r < out; r++) {
        for (int b = 0; b < nb128; b++) {
            size_t idx = (size_t)r * nb128 + b;
            uint64_t h = seed ^ (idx * 0x9e3779b97f4a7c15ULL);
            float scale = 0.00625f * (float)(1 + (int)((h >> 3) % 13)) * ((h & 1) ? 1.0f : -1.0f);
            raw[idx].d = lf_f32_to_f16(scale);
            for (int j = 0; j < 24; j++)
                raw[idx].qs[j] = (uint8_t)(((((int)((h + (uint64_t)j * 29) % 243)) * 256) + 242) / 243);
            for (int j = 0; j < 2; j++)
                raw[idx].qh[j] = (uint8_t)(((((int)((h + (uint64_t)j * 17) % 81)) * 768) + 242) / 243);
        }
    }
    if (had_sign && had_block > 0) {
        for (int i = 0; i < in; i++)
            had_sign[i] = ((i * 37 + (int)(seed & 0xff)) & 1) ? 1 : -1;
    }
    repack_ptq1_0(raw, nb32, out, qs, d);
    *qs_out = qs;
    *d_out = d;
    if (qs_bytes_out) *qs_bytes_out = qs_bytes;
    if (d_bytes_out) *d_bytes_out = d_bytes;
    if (raw_out) *raw_out = raw; else free(raw);
}

static int check_ptq_exactness(int nt) {
    const int in = 5120, had_block = 128;
    const int test_outs[] = { 19, 25, 5120, 17408 };
    const int test_ns[] = { 1, 3, 4, 5, 8 };
    xellm_model m1, mn;
    memset(&m1, 0, sizeof m1); memset(&mn, 0, sizeof mn);
    m1.had_block = had_block; mn.had_block = had_block;
    xellm_engine e1, en;
    memset(&e1, 0, sizeof e1); memset(&en, 0, sizeof en);
    e1.pool = pool_create(1, 1);
    en.pool = pool_create(nt, 1);
    e1.maxk = in; en.maxk = in;
    e1.qstride = in / QK; en.qstride = in / QK;
    e1.act_f32_buf = alloc64_touched(8 * (size_t)in * sizeof(float));
    en.act_f32_buf = alloc64_touched(8 * (size_t)in * sizeof(float));
    e1.had = alloc64_touched(16 * (size_t)in * sizeof(float));
    en.had = alloc64_touched(16 * (size_t)in * sizeof(float));
    e1.act_q8 = alloc64_touched(8 * (size_t)(in / QK) * sizeof(block_q8));
    en.act_q8 = alloc64_touched(8 * (size_t)(in / QK) * sizeof(block_q8));
    int8_t *had_sign = malloc((size_t)in);
    for (int t = 0; t < 8; t++) {
        for (int i = 0; i < in; i++) {
            float v = sinf((float)(t * in + i) * 0.017f) + 0.25f * cosf((float)i * 0.11f);
            e1.act_f32_buf[(size_t)t * in + i] = v;
            en.act_f32_buf[(size_t)t * in + i] = v;
        }
    }
    for (size_t oi = 0; oi < sizeof(test_outs) / sizeof(test_outs[0]); oi++) {
        int out = test_outs[oi];
        int ld = out + 64;
        uint8_t *qs0 = NULL, *qs1 = NULL;
        uint16_t *d0 = NULL, *d1 = NULL;
        init_ptq_repacked(in, out, had_sign, had_block, &qs0, &d0, NULL, NULL, NULL, 0x1234ULL + oi);
        init_ptq_repacked(in, out, had_sign, had_block, &qs1, &d1, NULL, NULL, NULL, 0x5678ULL + oi);
        qmat qm0 = { .qs = qs0, .d = d0, .in = in, .out = out, .type = GT_PTQ1_0, .had_sign = had_sign, .had_block = had_block };
        qmat qm1 = { .qs = qs1, .d = d1, .in = in, .out = out, .type = GT_PTQ1_0, .had_sign = had_sign, .had_block = had_block };
        float *y1_a = alloc64_touched(8 * (size_t)ld * sizeof(float));
        float *y1_b = alloc64_touched(8 * (size_t)ld * sizeof(float));
        float *yn_a = alloc64_touched(8 * (size_t)ld * sizeof(float));
        float *yn_b = alloc64_touched(8 * (size_t)ld * sizeof(float));
        float *yn_iso_a = alloc64_touched(8 * (size_t)ld * sizeof(float));
        float *yn_iso_b = alloc64_touched(8 * (size_t)ld * sizeof(float));
        for (size_t ni = 0; ni < sizeof(test_ns) / sizeof(test_ns[0]); ni++) {
            int n = test_ns[ni];
            memset(y1_a, 0xa5, 8 * (size_t)ld * sizeof(float));
            memset(y1_b, 0xa5, 8 * (size_t)ld * sizeof(float));
            memset(yn_a, 0xa5, 8 * (size_t)ld * sizeof(float));
            memset(yn_b, 0xa5, 8 * (size_t)ld * sizeof(float));
            memset(yn_iso_a, 0xa5, 8 * (size_t)ld * sizeof(float));
            memset(yn_iso_b, 0xa5, 8 * (size_t)ld * sizeof(float));
            mm_task t1[2] = { { &qm0, y1_a, ld }, { &qm1, y1_b, ld } };
            mm_task tn[2] = { { &qm0, yn_a, ld }, { &qm1, yn_b, ld } };
            mm_task tn_iso[2] = { { &qm0, yn_iso_a, ld }, { &qm1, yn_iso_b, ld } };
            xellm_fwd_ctx f1 = { .engine = &e1, .model = &m1, .n_tok = n, .qstride = in / QK };
            xellm_fwd_ctx fn = { .engine = &en, .model = &mn, .n_tok = n, .qstride = in / QK };
            ops_mm(&f1, t1, 2);
            ops_mm(&fn, tn, 2);
            if (memcmp(y1_a, yn_a, (size_t)n * ld * sizeof(float)) ||
                memcmp(y1_b, yn_b, (size_t)n * ld * sizeof(float))) {
                fprintf(stderr, "EXACTNESS FAIL (prep+gemm nt=1 vs nt=%d) out=%d n=%d\n", nt, out, n);
                return 1;
            }
            xellm_fwd_ctx fn_iso = { .engine = &en, .model = &mn, .n_tok = n, .qstride = in / QK, .no_had = 1 };
            ops_mm(&fn_iso, tn_iso, 2);
            if (memcmp(yn_a, yn_iso_a, (size_t)n * ld * sizeof(float)) ||
                memcmp(yn_b, yn_iso_b, (size_t)n * ld * sizeof(float))) {
                fprintf(stderr, "EXACTNESS FAIL (prep+gemm vs isolated_gemm) out=%d n=%d\n", out, n);
                return 1;
            }
        }
        free(qs0); free(d0); free(qs1); free(d1);
        free(y1_a); free(y1_b); free(yn_a); free(yn_b); free(yn_iso_a); free(yn_iso_b);
    }
    pool_destroy(e1.pool); pool_destroy(en.pool);
    free(e1.act_f32_buf); free(en.act_f32_buf); free(e1.had); free(en.had); free(e1.act_q8); free(en.act_q8); free(had_sign);
    return 0;
}

/* Diagnostic pass using production pool_next_guided to measure per-worker balance */
typedef struct {
    pool *p;
    const mm_task *t;
    int nt, total, n, qstride, max_g, min_g;
    const block_q8 *qa;
    double busy_ns[64];
    int chunks[64], rows[64];
} pool_diag_j_t;

static void pool_diag_job(void *ctx, int tid, int nth) {
    (void)nth;
    pool_diag_j_t *j = ctx;
    double t0 = now();
    int lo, hi, chunks = 0, rows = 0;
    while (pool_next_guided(j->p, j->total, j->max_g, j->min_g, &lo, &hi)) {
        chunks++;
        rows += (hi - lo);
        for (int tb = 0; tb < j->n; tb += 32) {
            int nbt = j->n - tb < 32 ? j->n - tb : 32;
            const block_q8 *aq = j->qa + (size_t)tb * j->qstride;
            int base = 0, ti = 0;
            for (int r = lo; r < hi;) {
                while (r >= base + j->t[ti].m->out) { base += j->t[ti].m->out; ti++; }
                const mm_task *tk = &j->t[ti];
                int row = r - base, nb = tk->m->in / QK;
                int avail = tk->m->out - row;
                if (hi - r < avail) avail = hi - r;
                const int g = row >> 3;
                const size_t qs_step = (size_t)nb * 64, d_step = (size_t)(nb / 4) * 8;
                const uint8_t *wqs = tk->m->qs + (size_t)g * qs_step;
                const uint16_t *wd = tk->m->d + (size_t)g * d_step;
                float *yt = tk->y + (size_t)tb * tk->ld + row;
                if ((row & 7) == 0 && avail >= 16) {
                    gemm16_ptq1_0(nb, wqs, wd, wqs + qs_step, wd + d_step, aq, j->qstride, nbt, yt, tk->ld);
                    r += 16;
                } else if ((row & 7) == 0 && avail >= 8) {
                    gemm8_ptq1_0(nb, wqs, wd, aq, j->qstride, nbt, yt, tk->ld, 0, 8);
                    r += 8;
                } else {
                    int take = avail < 8 - (row & 7) ? avail : 8 - (row & 7);
                    gemm8_ptq1_0(nb, wqs, wd, aq, j->qstride, nbt, yt, tk->ld, row & 7, take);
                    r += take;
                }
            }
        }
    }
    if (tid < 64) {
        j->busy_ns[tid] += (now() - t0) * 1e9;
        j->chunks[tid] += chunks;
        j->rows[tid] += rows;
    }
}

typedef struct {
    const char *name;
    int n_mats;
    int in, out, ld, n;
    int reps;
} ffn_shape_t;

static int bench_grouped_ffn(int argc, char **argv) {
    int nt = 10;
    int do_cached = 1;
    int do_diag = 1;
    int samples = 6;
    const char *only = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--samples") && i + 1 < argc) samples = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-cached")) do_cached = 0;
        else if (!strcmp(argv[i], "--no-diag")) do_diag = 0;
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return 2; }
    }
    if (samples < 1 || samples > 32) samples = 6;

    if (check_ptq_exactness(nt) != 0) return 1;
    printf("exactness=PASS (bitwise nt=1 vs nt=%d, prep+gemm vs isolated_gemm, tail rows, padded ld)\n", nt);

    size_t llc_bytes = read_llc_bytes();
    char thp[128];
    read_thp_status(thp, sizeof thp);
    const size_t cap_bytes = 512u * 1024u * 1024u;
    printf("env llc_mib=%.2f cap_mib=512.00 align=64 thp=\"%s\" default_nt=%d\n",
           (double)llc_bytes / (1024.0 * 1024.0), thp, pool_default_threads());

    const ffn_shape_t shapes[] = {
        { "gate_up", 2, 5120,  17408, 17408,    4, 16 },
        { "down_n1", 1, 17408, 5120,  5120,     1, 32 },
        { "down_n2", 1, 17408, 5120,  5120,     2, 32 },
        { "down_n3", 1, 17408, 5120,  5120,     3, 32 },
        { "down_n4", 1, 17408, 5120,  5120,     4, 32 },
        { "down_n5", 1, 17408, 5120,  5120,     5, 32 },
        { "down_n8", 1, 17408, 5120,  5120,     8, 24 },
        { "down_n4_pad", 1, 17408, 5120, 5120 + 64, 4, 32 },
    };

    xellm_model model;
    memset(&model, 0, sizeof model);
    model.had_block = 128;

    xellm_engine eng;
    memset(&eng, 0, sizeof eng);
    eng.pool = pool_create(nt, 1);
    if (!eng.pool) return 1;
    eng.maxk = 17408;
    eng.act_f32_buf = alloc64_touched(8 * (size_t)eng.maxk * sizeof(float));
    eng.had = alloc64_touched(16 * (size_t)eng.maxk * sizeof(float));
    eng.act_q8 = alloc64_touched(8 * (size_t)(eng.maxk / QK) * sizeof(block_q8));
    float *y0 = alloc64_touched(8 * (size_t)17472 * sizeof(float));
    float *y1 = alloc64_touched(8 * (size_t)17472 * sizeof(float));
    int8_t *had_sign = malloc(17408);
    if (!eng.act_f32_buf || !eng.had || !eng.act_q8 || !y0 || !y1 || !had_sign) return 1;
    for (int t = 0; t < 8; t++)
        for (int i = 0; i < eng.maxk; i++)
            eng.act_f32_buf[(size_t)t * eng.maxk + i] = sinf((float)(t * 17408 + i) * 0.013f);

    print_pool_affinity(eng.pool);
    puts("shape,mode,stage,nt,n,ld,ring,total_mib,llc_mult,cap_constrained,median_ms,min_ms,max_ms,repacked_gbps");

    volatile float sink = 0.0f;
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        const ffn_shape_t *sh = &shapes[si];
        if (only && !strcmp(only, "gateup") && strcmp(sh->name, "gate_up")) continue;
        if (only && !strcmp(only, "down") && !strncmp(sh->name, "gate_up", 7)) continue;

        const int nb32 = sh->in / QK, nb128 = sh->in / QK_PTQ1_0, groups = (sh->out + 7) / 8;
        const size_t qs_bytes = (size_t)groups * nb32 * 64;
        const size_t d_bytes = (size_t)groups * nb128 * 8 * sizeof(uint16_t);
        const size_t slot_bytes = (size_t)sh->n_mats * (qs_bytes + d_bytes);
        int ring = (int)((4 * llc_bytes + slot_bytes - 1) / slot_bytes);
        if (ring < 3) ring = 3;
        int cap_constrained = 0;
        if ((size_t)ring * slot_bytes > cap_bytes) {
            ring = (int)(cap_bytes / slot_bytes);
            if (ring < 1) ring = 1;
            cap_constrained = 1;
        }

        uint8_t *base_qs[2] = { NULL, NULL };
        uint16_t *base_d[2] = { NULL, NULL };
        for (int m = 0; m < sh->n_mats; m++)
            init_ptq_repacked(sh->in, sh->out, had_sign, 128, &base_qs[m], &base_d[m], NULL, NULL, NULL, 0x9000ULL + si * 2 + m);

        size_t n_slots = (size_t)(ring > 0 ? ring : 1) * (size_t)sh->n_mats;
        qmat *qm = calloc(n_slots, sizeof(qmat));
        uint8_t **rqs = calloc(n_slots, sizeof(uint8_t *));
        uint16_t **rd = calloc(n_slots, sizeof(uint16_t *));
        for (int s = 0; s < ring; s++) {
            for (int m = 0; m < sh->n_mats; m++) {
                int idx = s * sh->n_mats + m;
                if (s == 0) {
                    rqs[idx] = base_qs[m];
                    rd[idx] = base_d[m];
                } else {
                    rqs[idx] = alloc64_touched(qs_bytes);
                    rd[idx] = alloc64_touched(d_bytes);
                    memcpy(rqs[idx], base_qs[m], qs_bytes);
                    memcpy(rd[idx], base_d[m], d_bytes);
                }
                qm[idx] = (qmat){ .qs = rqs[idx], .d = rd[idx], .in = sh->in, .out = sh->out,
                                  .type = GT_PTQ1_0, .had_sign = had_sign, .had_block = 128 };
            }
        }

        /* Pre-populate qa for isolated_gemm */
        eng.qstride = sh->in / QK;
        for (int t = 0; t < sh->n; t++) {
            float *dst = eng.had + (size_t)t * eng.maxk;
            memcpy(dst, eng.act_f32_buf + (size_t)t * eng.maxk, (size_t)sh->in * sizeof(float));
            xellm_hadamard(dst, sh->in, 128, had_sign, 0);
            quantize_q8(dst, eng.act_q8 + (size_t)t * eng.qstride, sh->in);
        }

        for (int mode = 0; mode < (do_cached ? 2 : 1); mode++) {
            int eff_ring = (mode == 0) ? ring : 1;
            double total_mib = (double)((size_t)eff_ring * slot_bytes) / (1024.0 * 1024.0);
            double llc_mult = (double)((size_t)eff_ring * slot_bytes) / (double)llc_bytes;
            for (int stage = 0; stage < 2; stage++) {
                xellm_fwd_ctx fw = { .engine = &eng, .model = &model, .n_tok = sh->n, .qstride = sh->in / QK, .no_had = stage };
                double times[32];
                for (int sample = -1; sample < samples; sample++) {
                    int nreps = (sample < 0) ? 4 : sh->reps;
                    double t0 = now();
                    for (int r = 0; r < nreps; r++) {
                        int slot = r % eff_ring;
                        mm_task tasks[2] = {
                            { &qm[slot * sh->n_mats + 0], y0, sh->ld },
                            { &qm[slot * sh->n_mats + (sh->n_mats > 1 ? 1 : 0)], y1, sh->ld }
                        };
                        ops_mm(&fw, tasks, sh->n_mats);
                        sink += y0[0] + (sh->n_mats > 1 ? y1[0] : 0.0f);
                    }
                    double elapsed_ms = (now() - t0) * 1000.0 / nreps;
                    if (sample >= 0) times[sample] = elapsed_ms;
                }
                qsort(times, (size_t)samples, sizeof(double), cmp);
                double med = (samples & 1) ? times[samples / 2] : 0.5 * (times[samples / 2 - 1] + times[samples / 2]);
                double gbps = ((double)slot_bytes / (med * 1e-3)) / 1e9;
                printf("%s,%s,%s,%d,%d,%d,%d,%.2f,%.2f,%d,%.4f,%.4f,%.4f,%.2f\n",
                       sh->name, mode == 0 ? "stream" : "cached", stage == 0 ? "prep_gemm" : "isolated_gemm",
                       nt, sh->n, sh->ld, eff_ring, total_mib, llc_mult, cap_constrained,
                       med, times[0], times[samples - 1], gbps);
                fflush(stdout);
            }
        }

        if (do_diag && (!strcmp(sh->name, "gate_up") || !strcmp(sh->name, "down_n4"))) {
            pool_diag_j_t dj;
            memset(&dj, 0, sizeof dj);
            dj.p = eng.pool; dj.nt = sh->n_mats; dj.total = sh->n_mats * sh->out;
            dj.n = sh->n; dj.qstride = sh->in / QK; dj.max_g = 64; dj.min_g = 16; dj.qa = eng.act_q8;
            double wall_ns = 0.0;
            for (int r = 0; r < sh->reps; r++) {
                int slot = r % ring;
                mm_task tasks[2] = {
                    { &qm[slot * sh->n_mats + 0], y0, sh->ld },
                    { &qm[slot * sh->n_mats + (sh->n_mats > 1 ? 1 : 0)], y1, sh->ld }
                };
                dj.t = tasks;
                double t0 = now();
                pool_run(eng.pool, pool_diag_job, &dj);
                wall_ns += (now() - t0) * 1e9;
            }
            printf("diag_%s wall_ms=%.4f", sh->name, wall_ns / (1e6 * sh->reps));
            for (int t = 0; t < nt && t < 64; t++) {
                double busy_ms = dj.busy_ns[t] / (1e6 * sh->reps);
                double wait_ms = (wall_ns - dj.busy_ns[t]) / (1e6 * sh->reps);
                printf(" [t%d:busy=%.3f,wait=%.3f,rows=%.0f,chk=%.1f]",
                       t, busy_ms, wait_ms > 0 ? wait_ms : 0.0,
                       (double)dj.rows[t] / sh->reps, (double)dj.chunks[t] / sh->reps);
            }
            putchar('\n');
        }

        for (int s = 0; s < ring; s++)
            for (int m = 0; m < sh->n_mats; m++) { free(rqs[s * sh->n_mats + m]); free(rd[s * sh->n_mats + m]); }
        free(qm); free(rqs); free(rd);
    }

    fprintf(stderr, "checksum %g\n", sink);
    pool_destroy(eng.pool);
    free(eng.act_f32_buf); free(eng.had); free(eng.act_q8); free(y0); free(y1); free(had_sign);
    return 0;
}

#if defined(__AVX2__)
static inline __m256 sw_load_f16x8(const uint16_t *d) {
#if defined(__F16C__)
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)d));
#else
    float tmp[8];
    for (int r = 0; r < 8; r++) tmp[r] = lf_f16_to_f32(d[r]);
    return _mm256_loadu_ps(tmp);
#endif
}
static inline int32_t sw_load_i32(const int8_t *p) { int32_t v; memcpy(&v, p, 4); return v; }
static inline __m256i sw_dp_u8_i8(__m256i acc, __m256i u, __m256i s) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(acc, u, s);
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(acc, u, s);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
#endif
}

static void gemm16_ptq1_0_4_pf(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                               const uint8_t *wqs1, const uint16_t *wd1,
                               const block_q8 *a, int astride, float *y, int ldy, int pf_blk) {
    const int nb128 = nb32 / 4;
    const __m256i m2 = _mm256_set1_epi8(3);
    __m256 sum0[4], sum1[4];
    for (int t = 0; t < 4; t++) { sum0[t] = _mm256_setzero_ps(); sum1[t] = _mm256_setzero_ps(); }
    const block_q8 *a0 = a, *a1 = a + astride, *a2 = a + 2 * astride, *a3 = a + 3 * astride;
    for (int b128 = 0; b128 < nb128; b128++) {
        __m256 bsum00 = _mm256_setzero_ps(), bsum01 = _mm256_setzero_ps(), bsum02 = _mm256_setzero_ps(), bsum03 = _mm256_setzero_ps();
        __m256 bsum10 = _mm256_setzero_ps(), bsum11 = _mm256_setzero_ps(), bsum12 = _mm256_setzero_ps(), bsum13 = _mm256_setzero_ps();
        if (pf_blk > 0 && (b128 & 1) == 0) {
            int wd_ahead = (pf_blk + 3) / 4;
            if (wd_ahead < 2) wd_ahead = 2;
            _mm_prefetch((const char *)(wd0 + (size_t)(b128 + wd_ahead) * 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(wd1 + (size_t)(b128 + wd_ahead) * 8), _MM_HINT_T0);
        }
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs0 = wqs0 + (size_t)b * 64, *qs1 = wqs1 + (size_t)b * 64;
            if (pf_blk > 0) {
                _mm_prefetch((const char *)(qs0 + (size_t)pf_blk * 64), _MM_HINT_T0);
                _mm_prefetch((const char *)(qs1 + (size_t)pf_blk * 64), _MM_HINT_T0);
            }
            const int8_t *qa0 = a0[b].qs, *qa1 = a1[b].qs, *qa2 = a2[b].qs, *qa3 = a3[b].qs;
            __m256i ac0 = _mm256_set1_epi32(-(int32_t)a0[b].sigma);
            __m256i ac1 = _mm256_set1_epi32(-(int32_t)a1[b].sigma);
            __m256i ac2 = _mm256_set1_epi32(-(int32_t)a2[b].sigma);
            __m256i ac3 = _mm256_set1_epi32(-(int32_t)a3[b].sigma);
            __m256i p = _mm256_loadu_si256((const __m256i *)qs0);
            for (int k = 0; k < 4; k++) {
                __m256i u = _mm256_and_si256(k ? _mm256_srli_epi16(p, k * 2) : p, m2);
                int off = k * 8;
                ac0 = sw_dp_u8_i8(ac0, u, _mm256_set1_epi32(sw_load_i32(qa0 + off)));
                ac1 = sw_dp_u8_i8(ac1, u, _mm256_set1_epi32(sw_load_i32(qa1 + off)));
                ac2 = sw_dp_u8_i8(ac2, u, _mm256_set1_epi32(sw_load_i32(qa2 + off)));
                ac3 = sw_dp_u8_i8(ac3, u, _mm256_set1_epi32(sw_load_i32(qa3 + off)));
            }
            p = _mm256_loadu_si256((const __m256i *)(qs0 + 32));
            for (int k = 0; k < 4; k++) {
                __m256i u = _mm256_and_si256(k ? _mm256_srli_epi16(p, k * 2) : p, m2);
                int off = k * 8 + 4;
                ac0 = sw_dp_u8_i8(ac0, u, _mm256_set1_epi32(sw_load_i32(qa0 + off)));
                ac1 = sw_dp_u8_i8(ac1, u, _mm256_set1_epi32(sw_load_i32(qa1 + off)));
                ac2 = sw_dp_u8_i8(ac2, u, _mm256_set1_epi32(sw_load_i32(qa2 + off)));
                ac3 = sw_dp_u8_i8(ac3, u, _mm256_set1_epi32(sw_load_i32(qa3 + off)));
            }
            bsum00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac0), _mm256_set1_ps(a0[b].d), bsum00);
            bsum01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac1), _mm256_set1_ps(a1[b].d), bsum01);
            bsum02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac2), _mm256_set1_ps(a2[b].d), bsum02);
            bsum03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac3), _mm256_set1_ps(a3[b].d), bsum03);

            ac0 = _mm256_set1_epi32(-(int32_t)a0[b].sigma);
            ac1 = _mm256_set1_epi32(-(int32_t)a1[b].sigma);
            ac2 = _mm256_set1_epi32(-(int32_t)a2[b].sigma);
            ac3 = _mm256_set1_epi32(-(int32_t)a3[b].sigma);
            p = _mm256_loadu_si256((const __m256i *)qs1);
            for (int k = 0; k < 4; k++) {
                __m256i u = _mm256_and_si256(k ? _mm256_srli_epi16(p, k * 2) : p, m2);
                int off = k * 8;
                ac0 = sw_dp_u8_i8(ac0, u, _mm256_set1_epi32(sw_load_i32(qa0 + off)));
                ac1 = sw_dp_u8_i8(ac1, u, _mm256_set1_epi32(sw_load_i32(qa1 + off)));
                ac2 = sw_dp_u8_i8(ac2, u, _mm256_set1_epi32(sw_load_i32(qa2 + off)));
                ac3 = sw_dp_u8_i8(ac3, u, _mm256_set1_epi32(sw_load_i32(qa3 + off)));
            }
            p = _mm256_loadu_si256((const __m256i *)(qs1 + 32));
            for (int k = 0; k < 4; k++) {
                __m256i u = _mm256_and_si256(k ? _mm256_srli_epi16(p, k * 2) : p, m2);
                int off = k * 8 + 4;
                ac0 = sw_dp_u8_i8(ac0, u, _mm256_set1_epi32(sw_load_i32(qa0 + off)));
                ac1 = sw_dp_u8_i8(ac1, u, _mm256_set1_epi32(sw_load_i32(qa1 + off)));
                ac2 = sw_dp_u8_i8(ac2, u, _mm256_set1_epi32(sw_load_i32(qa2 + off)));
                ac3 = sw_dp_u8_i8(ac3, u, _mm256_set1_epi32(sw_load_i32(qa3 + off)));
            }
            bsum10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac0), _mm256_set1_ps(a0[b].d), bsum10);
            bsum11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac1), _mm256_set1_ps(a1[b].d), bsum11);
            bsum12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac2), _mm256_set1_ps(a2[b].d), bsum12);
            bsum13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac3), _mm256_set1_ps(a3[b].d), bsum13);
        }
        __m256 w0 = sw_load_f16x8(wd0 + (size_t)b128 * 8), w1 = sw_load_f16x8(wd1 + (size_t)b128 * 8);
        sum0[0] = _mm256_fmadd_ps(bsum00, w0, sum0[0]); sum1[0] = _mm256_fmadd_ps(bsum10, w1, sum1[0]);
        sum0[1] = _mm256_fmadd_ps(bsum01, w0, sum0[1]); sum1[1] = _mm256_fmadd_ps(bsum11, w1, sum1[1]);
        sum0[2] = _mm256_fmadd_ps(bsum02, w0, sum0[2]); sum1[2] = _mm256_fmadd_ps(bsum12, w1, sum1[2]);
        sum0[3] = _mm256_fmadd_ps(bsum03, w0, sum0[3]); sum1[3] = _mm256_fmadd_ps(bsum13, w1, sum1[3]);
    }
    for (int t = 0; t < 4; t++) {
        _mm256_storeu_ps(y + (size_t)t * ldy, sum0[t]);
        _mm256_storeu_ps(y + (size_t)t * ldy + 8, sum1[t]);
    }
}

#ifndef RP_PF_BLK
#define RP_PF_BLK 12
#endif

__attribute__((noinline))
static void gemm16_ptq1_0_4_cand1(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                                  const uint8_t *wqs1, const uint16_t *wd1,
                                  const block_q8 *a, int astride, float *y, int ldy) {
    const int nb128 = nb32 / 4;
    const __m256i m2 = _mm256_set1_epi8(3);
    __m256 sum0[4], sum1[4];
    for (int t = 0; t < 4; t++) { sum0[t] = _mm256_setzero_ps(); sum1[t] = _mm256_setzero_ps(); }
    const block_q8 *a0 = a, *a1 = a + astride, *a2 = a + 2 * astride, *a3 = a + 3 * astride;
    for (int b128 = 0; b128 < nb128; b128++) {
        __m256 bsum00 = _mm256_setzero_ps(), bsum01 = _mm256_setzero_ps(), bsum02 = _mm256_setzero_ps(), bsum03 = _mm256_setzero_ps();
        __m256 bsum10 = _mm256_setzero_ps(), bsum11 = _mm256_setzero_ps(), bsum12 = _mm256_setzero_ps(), bsum13 = _mm256_setzero_ps();
        if ((b128 & 1) == 0) {
            _mm_prefetch((const char *)(wd0 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(wd1 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
        }
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs0 = wqs0 + (size_t)b * 64, *qs1 = wqs1 + (size_t)b * 64;
            _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 64), _MM_HINT_T0);
            const int8_t *qa0 = a0[b].qs, *qa1 = a1[b].qs, *qa2 = a2[b].qs, *qa3 = a3[b].qs;
            __m256i ac00 = _mm256_set1_epi32(-(int32_t)a0[b].sigma), ac10 = ac00;
            __m256i ac01 = _mm256_set1_epi32(-(int32_t)a1[b].sigma), ac11 = ac01;
            __m256i ac02 = _mm256_set1_epi32(-(int32_t)a2[b].sigma), ac12 = ac02;
            __m256i ac03 = _mm256_set1_epi32(-(int32_t)a3[b].sigma), ac13 = ac03;

            __m256i p0 = _mm256_loadu_si256((const __m256i *)qs0);
            __m256i p1 = _mm256_loadu_si256((const __m256i *)qs1);
            for (int k = 0; k < 4; k++) {
                int off = k * 8;
                __m256i q0 = _mm256_set1_epi32(sw_load_i32(qa0 + off));
                __m256i q1 = _mm256_set1_epi32(sw_load_i32(qa1 + off));
                __m256i q2 = _mm256_set1_epi32(sw_load_i32(qa2 + off));
                __m256i q3 = _mm256_set1_epi32(sw_load_i32(qa3 + off));
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0, k * 2) : p0, m2);
                ac00 = sw_dp_u8_i8(ac00, u0, q0);
                ac01 = sw_dp_u8_i8(ac01, u0, q1);
                ac02 = sw_dp_u8_i8(ac02, u0, q2);
                ac03 = sw_dp_u8_i8(ac03, u0, q3);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1, k * 2) : p1, m2);
                ac10 = sw_dp_u8_i8(ac10, u1, q0);
                ac11 = sw_dp_u8_i8(ac11, u1, q1);
                ac12 = sw_dp_u8_i8(ac12, u1, q2);
                ac13 = sw_dp_u8_i8(ac13, u1, q3);
            }
            p0 = _mm256_loadu_si256((const __m256i *)(qs0 + 32));
            p1 = _mm256_loadu_si256((const __m256i *)(qs1 + 32));
            for (int k = 0; k < 4; k++) {
                int off = k * 8 + 4;
                __m256i q0 = _mm256_set1_epi32(sw_load_i32(qa0 + off));
                __m256i q1 = _mm256_set1_epi32(sw_load_i32(qa1 + off));
                __m256i q2 = _mm256_set1_epi32(sw_load_i32(qa2 + off));
                __m256i q3 = _mm256_set1_epi32(sw_load_i32(qa3 + off));
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0, k * 2) : p0, m2);
                ac00 = sw_dp_u8_i8(ac00, u0, q0);
                ac01 = sw_dp_u8_i8(ac01, u0, q1);
                ac02 = sw_dp_u8_i8(ac02, u0, q2);
                ac03 = sw_dp_u8_i8(ac03, u0, q3);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1, k * 2) : p1, m2);
                ac10 = sw_dp_u8_i8(ac10, u1, q0);
                ac11 = sw_dp_u8_i8(ac11, u1, q1);
                ac12 = sw_dp_u8_i8(ac12, u1, q2);
                ac13 = sw_dp_u8_i8(ac13, u1, q3);
            }
            __m256 d0 = _mm256_set1_ps(a0[b].d), d1 = _mm256_set1_ps(a1[b].d);
            __m256 d2 = _mm256_set1_ps(a2[b].d), d3 = _mm256_set1_ps(a3[b].d);
            bsum00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac00), d0, bsum00);
            bsum01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac01), d1, bsum01);
            bsum02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac02), d2, bsum02);
            bsum03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac03), d3, bsum03);
            bsum10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac10), d0, bsum10);
            bsum11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac11), d1, bsum11);
            bsum12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac12), d2, bsum12);
            bsum13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac13), d3, bsum13);
        }
        __m256 w0 = sw_load_f16x8(wd0 + (size_t)b128 * 8), w1 = sw_load_f16x8(wd1 + (size_t)b128 * 8);
        sum0[0] = _mm256_fmadd_ps(bsum00, w0, sum0[0]); sum1[0] = _mm256_fmadd_ps(bsum10, w1, sum1[0]);
        sum0[1] = _mm256_fmadd_ps(bsum01, w0, sum0[1]); sum1[1] = _mm256_fmadd_ps(bsum11, w1, sum1[1]);
        sum0[2] = _mm256_fmadd_ps(bsum02, w0, sum0[2]); sum1[2] = _mm256_fmadd_ps(bsum12, w1, sum1[2]);
        sum0[3] = _mm256_fmadd_ps(bsum03, w0, sum0[3]); sum1[3] = _mm256_fmadd_ps(bsum13, w1, sum1[3]);
    }
    for (int t = 0; t < 4; t++) {
        _mm256_storeu_ps(y + (size_t)t * ldy, sum0[t]);
        _mm256_storeu_ps(y + (size_t)t * ldy + 8, sum1[t]);
    }
}

__attribute__((noinline))
static void gemm16_ptq1_0_4_cand2(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                                  const uint8_t *wqs1, const uint16_t *wd1,
                                  const block_q8 *a, int astride, float *y, int ldy) {
    const int nb128 = nb32 / 4;
    const __m256i m2 = _mm256_set1_epi8(3);
    __m256 sum0[4], sum1[4];
    for (int t = 0; t < 4; t++) { sum0[t] = _mm256_setzero_ps(); sum1[t] = _mm256_setzero_ps(); }
    const block_q8 *a0 = a, *a1 = a + astride, *a2 = a + 2 * astride, *a3 = a + 3 * astride;
    for (int b128 = 0; b128 < nb128; b128++) {
        __m256 bsum00 = _mm256_setzero_ps(), bsum01 = _mm256_setzero_ps(), bsum02 = _mm256_setzero_ps(), bsum03 = _mm256_setzero_ps();
        __m256 bsum10 = _mm256_setzero_ps(), bsum11 = _mm256_setzero_ps(), bsum12 = _mm256_setzero_ps(), bsum13 = _mm256_setzero_ps();
        if ((b128 & 1) == 0) {
            _mm_prefetch((const char *)(wd0 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(wd1 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
        }
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs0 = wqs0 + (size_t)b * 64, *qs1 = wqs1 + (size_t)b * 64;
            _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 64), _MM_HINT_T0);
            const int8_t *qa0 = a0[b].qs, *qa1 = a1[b].qs, *qa2 = a2[b].qs, *qa3 = a3[b].qs;
            __m256i ac00 = _mm256_set1_epi32(-(int32_t)a0[b].sigma), ac10 = ac00;
            __m256i ac01 = _mm256_set1_epi32(-(int32_t)a1[b].sigma), ac11 = ac01;
            __m256i ac02 = _mm256_set1_epi32(-(int32_t)a2[b].sigma), ac12 = ac02;
            __m256i ac03 = _mm256_set1_epi32(-(int32_t)a3[b].sigma), ac13 = ac03;

            __m256i p0 = _mm256_loadu_si256((const __m256i *)qs0);
            __m256i p1 = _mm256_loadu_si256((const __m256i *)qs1);
            for (int k = 0; k < 4; k++) {
                int off = k * 8;
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0, k * 2) : p0, m2);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1, k * 2) : p1, m2);
                __m256i q = _mm256_set1_epi32(sw_load_i32(qa0 + off));
                ac00 = sw_dp_u8_i8(ac00, u0, q); ac10 = sw_dp_u8_i8(ac10, u1, q);
                q = _mm256_set1_epi32(sw_load_i32(qa1 + off));
                ac01 = sw_dp_u8_i8(ac01, u0, q); ac11 = sw_dp_u8_i8(ac11, u1, q);
                q = _mm256_set1_epi32(sw_load_i32(qa2 + off));
                ac02 = sw_dp_u8_i8(ac02, u0, q); ac12 = sw_dp_u8_i8(ac12, u1, q);
                q = _mm256_set1_epi32(sw_load_i32(qa3 + off));
                ac03 = sw_dp_u8_i8(ac03, u0, q); ac13 = sw_dp_u8_i8(ac13, u1, q);
            }
            p0 = _mm256_loadu_si256((const __m256i *)(qs0 + 32));
            p1 = _mm256_loadu_si256((const __m256i *)(qs1 + 32));
            for (int k = 0; k < 4; k++) {
                int off = k * 8 + 4;
                __m256i u0 = _mm256_and_si256(k ? _mm256_srli_epi16(p0, k * 2) : p0, m2);
                __m256i u1 = _mm256_and_si256(k ? _mm256_srli_epi16(p1, k * 2) : p1, m2);
                __m256i q = _mm256_set1_epi32(sw_load_i32(qa0 + off));
                ac00 = sw_dp_u8_i8(ac00, u0, q); ac10 = sw_dp_u8_i8(ac10, u1, q);
                q = _mm256_set1_epi32(sw_load_i32(qa1 + off));
                ac01 = sw_dp_u8_i8(ac01, u0, q); ac11 = sw_dp_u8_i8(ac11, u1, q);
                q = _mm256_set1_epi32(sw_load_i32(qa2 + off));
                ac02 = sw_dp_u8_i8(ac02, u0, q); ac12 = sw_dp_u8_i8(ac12, u1, q);
                q = _mm256_set1_epi32(sw_load_i32(qa3 + off));
                ac03 = sw_dp_u8_i8(ac03, u0, q); ac13 = sw_dp_u8_i8(ac13, u1, q);
            }
            __m256 d0 = _mm256_set1_ps(a0[b].d), d1 = _mm256_set1_ps(a1[b].d);
            __m256 d2 = _mm256_set1_ps(a2[b].d), d3 = _mm256_set1_ps(a3[b].d);
            bsum00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac00), d0, bsum00);
            bsum01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac01), d1, bsum01);
            bsum02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac02), d2, bsum02);
            bsum03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac03), d3, bsum03);
            bsum10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac10), d0, bsum10);
            bsum11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac11), d1, bsum11);
            bsum12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac12), d2, bsum12);
            bsum13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac13), d3, bsum13);
        }
        __m256 w0 = sw_load_f16x8(wd0 + (size_t)b128 * 8), w1 = sw_load_f16x8(wd1 + (size_t)b128 * 8);
        sum0[0] = _mm256_fmadd_ps(bsum00, w0, sum0[0]); sum1[0] = _mm256_fmadd_ps(bsum10, w1, sum1[0]);
        sum0[1] = _mm256_fmadd_ps(bsum01, w0, sum0[1]); sum1[1] = _mm256_fmadd_ps(bsum11, w1, sum1[1]);
        sum0[2] = _mm256_fmadd_ps(bsum02, w0, sum0[2]); sum1[2] = _mm256_fmadd_ps(bsum12, w1, sum1[2]);
        sum0[3] = _mm256_fmadd_ps(bsum03, w0, sum0[3]); sum1[3] = _mm256_fmadd_ps(bsum13, w1, sum1[3]);
    }
    for (int t = 0; t < 4; t++) {
        _mm256_storeu_ps(y + (size_t)t * ldy, sum0[t]);
        _mm256_storeu_ps(y + (size_t)t * ldy + 8, sum1[t]);
    }
}

__attribute__((noinline))
static void gemm16_ptq1_0_4_cand3(int nb32, const uint8_t *wqs0, const uint16_t *wd0,
                                  const uint8_t *wqs1, const uint16_t *wd1,
                                  const block_q8 *a, int astride, float *y, int ldy) {
    const int nb128 = nb32 / 4;
    const __m256i m2 = _mm256_set1_epi8(3);
    __m256 sum0[4], sum1[4];
    for (int t = 0; t < 4; t++) { sum0[t] = _mm256_setzero_ps(); sum1[t] = _mm256_setzero_ps(); }
    const block_q8 *a0 = a, *a1 = a + astride, *a2 = a + 2 * astride, *a3 = a + 3 * astride;
    for (int b128 = 0; b128 < nb128; b128++) {
        if ((b128 & 1) == 0) {
            _mm_prefetch((const char *)(wd0 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
            _mm_prefetch((const char *)(wd1 + (size_t)(b128 + 4) * 8), _MM_HINT_T0);
        }
        __m256 bsum00 = _mm256_setzero_ps(), bsum01 = _mm256_setzero_ps(), bsum02 = _mm256_setzero_ps(), bsum03 = _mm256_setzero_ps();
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs0 = wqs0 + (size_t)b * 64;
            _mm_prefetch((const char *)(qs0 + RP_PF_BLK * 64), _MM_HINT_T0);
            const int8_t *qa0 = a0[b].qs, *qa1 = a1[b].qs, *qa2 = a2[b].qs, *qa3 = a3[b].qs;
            __m256i ac0 = _mm256_set1_epi32(-(int32_t)a0[b].sigma);
            __m256i ac1 = _mm256_set1_epi32(-(int32_t)a1[b].sigma);
            __m256i ac2 = _mm256_set1_epi32(-(int32_t)a2[b].sigma);
            __m256i ac3 = _mm256_set1_epi32(-(int32_t)a3[b].sigma);
            __m256i p = _mm256_loadu_si256((const __m256i *)qs0);
            for (int k = 0; k < 4; k++) {
                __m256i u = _mm256_and_si256(k ? _mm256_srli_epi16(p, k * 2) : p, m2);
                int off = k * 8;
                ac0 = sw_dp_u8_i8(ac0, u, _mm256_set1_epi32(sw_load_i32(qa0 + off)));
                ac1 = sw_dp_u8_i8(ac1, u, _mm256_set1_epi32(sw_load_i32(qa1 + off)));
                ac2 = sw_dp_u8_i8(ac2, u, _mm256_set1_epi32(sw_load_i32(qa2 + off)));
                ac3 = sw_dp_u8_i8(ac3, u, _mm256_set1_epi32(sw_load_i32(qa3 + off)));
            }
            p = _mm256_loadu_si256((const __m256i *)(qs0 + 32));
            for (int k = 0; k < 4; k++) {
                __m256i u = _mm256_and_si256(k ? _mm256_srli_epi16(p, k * 2) : p, m2);
                int off = k * 8 + 4;
                ac0 = sw_dp_u8_i8(ac0, u, _mm256_set1_epi32(sw_load_i32(qa0 + off)));
                ac1 = sw_dp_u8_i8(ac1, u, _mm256_set1_epi32(sw_load_i32(qa1 + off)));
                ac2 = sw_dp_u8_i8(ac2, u, _mm256_set1_epi32(sw_load_i32(qa2 + off)));
                ac3 = sw_dp_u8_i8(ac3, u, _mm256_set1_epi32(sw_load_i32(qa3 + off)));
            }
            bsum00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac0), _mm256_set1_ps(a0[b].d), bsum00);
            bsum01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac1), _mm256_set1_ps(a1[b].d), bsum01);
            bsum02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac2), _mm256_set1_ps(a2[b].d), bsum02);
            bsum03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac3), _mm256_set1_ps(a3[b].d), bsum03);
        }
        __m256 w0 = sw_load_f16x8(wd0 + (size_t)b128 * 8);
        sum0[0] = _mm256_fmadd_ps(bsum00, w0, sum0[0]);
        sum0[1] = _mm256_fmadd_ps(bsum01, w0, sum0[1]);
        sum0[2] = _mm256_fmadd_ps(bsum02, w0, sum0[2]);
        sum0[3] = _mm256_fmadd_ps(bsum03, w0, sum0[3]);

        __m256 bsum10 = _mm256_setzero_ps(), bsum11 = _mm256_setzero_ps(), bsum12 = _mm256_setzero_ps(), bsum13 = _mm256_setzero_ps();
        for (int s = 0; s < 4; s++) {
            int b = b128 * 4 + s;
            const uint8_t *qs1 = wqs1 + (size_t)b * 64;
            _mm_prefetch((const char *)(qs1 + RP_PF_BLK * 64), _MM_HINT_T0);
            const int8_t *qa0 = a0[b].qs, *qa1 = a1[b].qs, *qa2 = a2[b].qs, *qa3 = a3[b].qs;
            __m256i ac0 = _mm256_set1_epi32(-(int32_t)a0[b].sigma);
            __m256i ac1 = _mm256_set1_epi32(-(int32_t)a1[b].sigma);
            __m256i ac2 = _mm256_set1_epi32(-(int32_t)a2[b].sigma);
            __m256i ac3 = _mm256_set1_epi32(-(int32_t)a3[b].sigma);
            __m256i p = _mm256_loadu_si256((const __m256i *)qs1);
            for (int k = 0; k < 4; k++) {
                __m256i u = _mm256_and_si256(k ? _mm256_srli_epi16(p, k * 2) : p, m2);
                int off = k * 8;
                ac0 = sw_dp_u8_i8(ac0, u, _mm256_set1_epi32(sw_load_i32(qa0 + off)));
                ac1 = sw_dp_u8_i8(ac1, u, _mm256_set1_epi32(sw_load_i32(qa1 + off)));
                ac2 = sw_dp_u8_i8(ac2, u, _mm256_set1_epi32(sw_load_i32(qa2 + off)));
                ac3 = sw_dp_u8_i8(ac3, u, _mm256_set1_epi32(sw_load_i32(qa3 + off)));
            }
            p = _mm256_loadu_si256((const __m256i *)(qs1 + 32));
            for (int k = 0; k < 4; k++) {
                __m256i u = _mm256_and_si256(k ? _mm256_srli_epi16(p, k * 2) : p, m2);
                int off = k * 8 + 4;
                ac0 = sw_dp_u8_i8(ac0, u, _mm256_set1_epi32(sw_load_i32(qa0 + off)));
                ac1 = sw_dp_u8_i8(ac1, u, _mm256_set1_epi32(sw_load_i32(qa1 + off)));
                ac2 = sw_dp_u8_i8(ac2, u, _mm256_set1_epi32(sw_load_i32(qa2 + off)));
                ac3 = sw_dp_u8_i8(ac3, u, _mm256_set1_epi32(sw_load_i32(qa3 + off)));
            }
            bsum10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac0), _mm256_set1_ps(a0[b].d), bsum10);
            bsum11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac1), _mm256_set1_ps(a1[b].d), bsum11);
            bsum12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac2), _mm256_set1_ps(a2[b].d), bsum12);
            bsum13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ac3), _mm256_set1_ps(a3[b].d), bsum13);
        }
        __m256 w1 = sw_load_f16x8(wd1 + (size_t)b128 * 8);
        sum1[0] = _mm256_fmadd_ps(bsum10, w1, sum1[0]);
        sum1[1] = _mm256_fmadd_ps(bsum11, w1, sum1[1]);
        sum1[2] = _mm256_fmadd_ps(bsum12, w1, sum1[2]);
        sum1[3] = _mm256_fmadd_ps(bsum13, w1, sum1[3]);
    }
    for (int t = 0; t < 4; t++) {
        _mm256_storeu_ps(y + (size_t)t * ldy, sum0[t]);
        _mm256_storeu_ps(y + (size_t)t * ldy + 8, sum1[t]);
    }
}
#endif

typedef struct {
    pool *p;
    const mm_task *t;
    int nt, total, n, qstride, max_g, min_g, pf_blk;
    const block_q8 *qa;
    int cand_id;
} cand_mm_j_t;

static void cand_mm_job(void *ctx, int tid, int nth) {
    (void)tid; (void)nth;
    cand_mm_j_t *j = ctx;
    int lo, hi;
    while (pool_next_guided(j->p, j->total, j->max_g, j->min_g, &lo, &hi)) {
        for (int tb = 0; tb < j->n; tb += 32) {
            int nbt = j->n - tb < 32 ? j->n - tb : 32;
            const block_q8 *aq = j->qa + (size_t)tb * j->qstride;
            int base = 0, ti = 0;
            for (int r = lo; r < hi;) {
                while (r >= base + j->t[ti].m->out) { base += j->t[ti].m->out; ti++; }
                const mm_task *tk = &j->t[ti];
                int row = r - base, nb = tk->m->in / QK;
                int avail = tk->m->out - row;
                if (hi - r < avail) avail = hi - r;
                const int g = row >> 3;
                const size_t qs_step = (size_t)nb * 64, d_step = (size_t)(nb / 4) * 8;
                const uint8_t *wqs = tk->m->qs + (size_t)g * qs_step;
                const uint16_t *wd = tk->m->d + (size_t)g * d_step;
                float *yt = tk->y + (size_t)tb * tk->ld + row;
                if ((row & 7) == 0 && avail >= 16) {
#if defined(__AVX2__)
                    if (j->cand_id > 0 && nbt >= 4) {
                        int t4 = 0;
                        for (; t4 + 4 <= nbt; t4 += 4) {
                            const block_q8 *a4 = aq + (size_t)t4 * j->qstride;
                            float *y4 = yt + (size_t)t4 * tk->ld;
                            if (j->cand_id == 1)
                                gemm16_ptq1_0_4_cand1(nb, wqs, wd, wqs + qs_step, wd + d_step, a4, j->qstride, y4, tk->ld);
                            else if (j->cand_id == 2)
                                gemm16_ptq1_0_4_cand2(nb, wqs, wd, wqs + qs_step, wd + d_step, a4, j->qstride, y4, tk->ld);
                            else
                                gemm16_ptq1_0_4_cand3(nb, wqs, wd, wqs + qs_step, wd + d_step, a4, j->qstride, y4, tk->ld);
                        }
                        if (t4 < nbt)
                            gemm16_ptq1_0(nb, wqs, wd, wqs + qs_step, wd + d_step,
                                          aq + (size_t)t4 * j->qstride, j->qstride, nbt - t4, yt + (size_t)t4 * tk->ld, tk->ld);
                    } else if (j->pf_blk >= 0 && nbt == 4) {
                        gemm16_ptq1_0_4_pf(nb, wqs, wd, wqs + qs_step, wd + d_step, aq, j->qstride, yt, tk->ld, j->pf_blk);
                    } else
#endif
                        gemm16_ptq1_0(nb, wqs, wd, wqs + qs_step, wd + d_step, aq, j->qstride, nbt, yt, tk->ld);
                    r += 16;
                } else if ((row & 7) == 0 && avail >= 8) {
                    gemm8_ptq1_0(nb, wqs, wd, aq, j->qstride, nbt, yt, tk->ld, 0, 8);
                    r += 8;
                } else {
                    int take = avail < 8 - (row & 7) ? avail : 8 - (row & 7);
                    gemm8_ptq1_0(nb, wqs, wd, aq, j->qstride, nbt, yt, tk->ld, row & 7, take);
                    r += take;
                }
            }
        }
    }
}

static int bench_sweep_sched_pf(int mode, int nt) {
    /* mode 1: workers (6,8,10,12 vs 10); mode 2: grain; mode 3: prefetch */
    const int samples = 6;
    size_t llc_bytes = read_llc_bytes();
    xellm_model model;
    memset(&model, 0, sizeof model);
    model.had_block = 128;

    const ffn_shape_t shapes[2] = {
        { "gate_up", 2, 5120,  17408, 17408, 4, 16 },
        { "down_n4", 1, 17408, 5120,  5120,  4, 32 },
    };

    float *fa = alloc64_touched(4 * (size_t)17408 * sizeof(float));
    float *had = alloc64_touched(16 * (size_t)17408 * sizeof(float));
    block_q8 *qa = alloc64_touched(4 * (size_t)(17408 / QK) * sizeof(block_q8));
    float *y0 = alloc64_touched(4 * (size_t)17408 * sizeof(float));
    float *y1 = alloc64_touched(4 * (size_t)17408 * sizeof(float));
    float *ref0 = alloc64_touched(4 * (size_t)17408 * sizeof(float));
    float *ref1 = alloc64_touched(4 * (size_t)17408 * sizeof(float));
    int8_t *had_sign = malloc(17408);
    if (!fa || !had || !qa || !y0 || !y1 || !ref0 || !ref1 || !had_sign) return 1;
    for (int t = 0; t < 4; t++)
        for (int i = 0; i < 17408; i++)
            fa[(size_t)t * 17408 + i] = sinf((float)(t * 17408 + i) * 0.013f);

    /* Allocate rings for both shapes */
    int rings[2];
    qmat *qms[2];
    uint8_t **rqss[2];
    uint16_t **rds[2];
    for (int si = 0; si < 2; si++) {
        const ffn_shape_t *sh = &shapes[si];
        const int nb32 = sh->in / QK, nb128 = sh->in / QK_PTQ1_0, groups = (sh->out + 7) / 8;
        const size_t qs_bytes = (size_t)groups * nb32 * 64;
        const size_t d_bytes = (size_t)groups * nb128 * 8 * sizeof(uint16_t);
        const size_t slot_bytes = (size_t)sh->n_mats * (qs_bytes + d_bytes);
        int ring = (int)((4 * llc_bytes + slot_bytes - 1) / slot_bytes);
        if (ring < 3) ring = 3;
        rings[si] = ring;
        size_t n_slots = (size_t)ring * (size_t)sh->n_mats;
        qms[si] = calloc(n_slots, sizeof(qmat));
        rqss[si] = calloc(n_slots, sizeof(uint8_t *));
        rds[si] = calloc(n_slots, sizeof(uint16_t *));
        for (int m = 0; m < sh->n_mats; m++) {
            uint8_t *bqs = NULL; uint16_t *bd = NULL;
            init_ptq_repacked(sh->in, sh->out, had_sign, 128, &bqs, &bd, NULL, NULL, NULL, 0xA000ULL + (uint64_t)(si * 2 + m));
            for (int s = 0; s < ring; s++) {
                int idx = s * sh->n_mats + m;
                if (s == 0) { rqss[si][idx] = bqs; rds[si][idx] = bd; }
                else {
                    rqss[si][idx] = alloc64_touched(qs_bytes);
                    rds[si][idx] = alloc64_touched(d_bytes);
                    memcpy(rqss[si][idx], bqs, qs_bytes);
                    memcpy(rds[si][idx], bd, d_bytes);
                }
                qms[si][idx] = (qmat){ .qs = rqss[si][idx], .d = rds[si][idx], .in = sh->in, .out = sh->out,
                                       .type = GT_PTQ1_0, .had_sign = had_sign, .had_block = 128 };
            }
        }
    }

    volatile float sink = 0.0f;
    puts("exp,shape,param,arm,nt,max_g,min_g,pf_blk,median_ms,min_ms,max_ms,delta_vs_ctrl_pct");

    if (mode == 1) {
        const int ws[] = { 6, 8, 10, 12 };
        pool *p_ctrl = pool_create(10, 1);
        for (size_t wi = 0; wi < 4; wi++) {
            int w = ws[wi];
            pool *p_cand = (w == 10) ? p_ctrl : pool_create(w, 1);
            print_pool_affinity(p_cand);
            for (int si = 0; si < 2; si++) {
                const ffn_shape_t *sh = &shapes[si];
                xellm_engine e = { .pool = NULL, .maxk = 17408, .qstride = sh->in / QK, .act_f32_buf = fa, .had = had, .act_q8 = qa };
                for (int t = 0; t < sh->n; t++) {
                    memcpy(had + (size_t)t * 17408, fa + (size_t)t * 17408, (size_t)sh->in * sizeof(float));
                    xellm_hadamard(had + (size_t)t * 17408, sh->in, 128, had_sign, 0);
                    quantize_q8(had + (size_t)t * 17408, qa + (size_t)t * e.qstride, sh->in);
                }
                double arm_med[3];
                for (int arm = 0; arm < 3; arm++) {
                    e.pool = (arm == 1) ? p_cand : p_ctrl;
                    xellm_fwd_ctx fw = { .engine = &e, .model = &model, .n_tok = sh->n, .qstride = e.qstride, .no_had = 1 };
                    double times[6];
                    for (int sample = -1; sample < samples; sample++) {
                        int nreps = (sample < 0) ? 4 : sh->reps;
                        double t0 = now();
                        for (int r = 0; r < nreps; r++) {
                            int slot = r % rings[si];
                            mm_task tasks[2] = {
                                { &qms[si][slot * sh->n_mats + 0], y0, sh->ld },
                                { &qms[si][slot * sh->n_mats + (sh->n_mats > 1 ? 1 : 0)], y1, sh->ld }
                            };
                            ops_mm(&fw, tasks, sh->n_mats);
                            sink += y0[0] + (sh->n_mats > 1 ? y1[0] : 0.0f);
                        }
                        if (sample >= 0) times[sample] = (now() - t0) * 1000.0 / nreps;
                    }
                    qsort(times, 6, sizeof(double), cmp);
                    arm_med[arm] = 0.5 * (times[2] + times[3]);
                    double worst_ctrl = arm == 1 ? (arm_med[0] > 0 ? arm_med[0] : 1.0) : arm_med[arm];
                    double pct = arm == 1 ? (arm_med[0] - arm_med[1]) / worst_ctrl * 100.0 : 0.0;
                    printf("workers,%s,nt=%d,%s,%d,64,16,12,%.4f,%.4f,%.4f,%.2f\n",
                           sh->name, w, arm == 0 ? "ctrl1" : (arm == 1 ? "cand" : "ctrl2"),
                           arm == 1 ? w : 10, arm_med[arm], times[0], times[5], pct);
                }
                double max_c = arm_med[0] < arm_med[2] ? arm_med[0] : arm_med[2];
                printf("workers_summary,%s,nt=%d,speedup_vs_min_ctrl=%.2f%%\n",
                       sh->name, w, (max_c - arm_med[1]) / max_c * 100.0);
                fflush(stdout);
            }
            if (p_cand != p_ctrl) pool_destroy(p_cand);
        }
        pool_destroy(p_ctrl);
    } else {
        pool *p = pool_create(nt, 1);
        print_pool_affinity(p);
        const int grains[][2] = { {32,16}, {48,16}, {96,16}, {128,16}, {256,16}, {64,8}, {64,32}, {64,64} };
        const int pfs[] = { 0, 4, 8, 12, 16, 24 };
        int n_cases = (mode == 2) ? (int)(sizeof(grains) / sizeof(grains[0])) : (int)(sizeof(pfs) / sizeof(pfs[0]));
        for (int ci = 0; ci < n_cases; ci++) {
            int max_g = (mode == 2) ? grains[ci][0] : 64;
            int min_g = (mode == 2) ? grains[ci][1] : 16;
            int pf_blk = (mode == 3) ? pfs[ci] : -1;
            for (int si = 0; si < 2; si++) {
                const ffn_shape_t *sh = &shapes[si];
                xellm_engine e = { .pool = p, .maxk = 17408, .qstride = sh->in / QK, .act_f32_buf = fa, .had = had, .act_q8 = qa };
                for (int t = 0; t < sh->n; t++) {
                    memcpy(had + (size_t)t * 17408, fa + (size_t)t * 17408, (size_t)sh->in * sizeof(float));
                    xellm_hadamard(had + (size_t)t * 17408, sh->in, 128, had_sign, 0);
                    quantize_q8(had + (size_t)t * 17408, qa + (size_t)t * e.qstride, sh->in);
                }
                /* Bitwise exactness check vs ops_mm */
                mm_task rtasks[2] = {
                    { &qms[si][0], ref0, sh->ld },
                    { &qms[si][sh->n_mats > 1 ? 1 : 0], ref1, sh->ld }
                };
                xellm_fwd_ctx fw = { .engine = &e, .model = &model, .n_tok = sh->n, .qstride = e.qstride, .no_had = 1 };
                ops_mm(&fw, rtasks, sh->n_mats);
                mm_task ctasks[2] = {
                    { &qms[si][0], y0, sh->ld },
                    { &qms[si][sh->n_mats > 1 ? 1 : 0], y1, sh->ld }
                };
                cand_mm_j_t cj = { p, ctasks, sh->n_mats, sh->n_mats * sh->out, sh->n, e.qstride, max_g, min_g, pf_blk, qa, 0 };
                pool_run(p, cand_mm_job, &cj);
                if (memcmp(ref0, y0, (size_t)sh->n * sh->ld * sizeof(float)) ||
                    (sh->n_mats > 1 && memcmp(ref1, y1, (size_t)sh->n * sh->ld * sizeof(float)))) {
                    fprintf(stderr, "EXACTNESS FAIL mode=%d shape=%s max_g=%d min_g=%d pf=%d\n", mode, sh->name, max_g, min_g, pf_blk);
                    return 1;
                }
                double arm_med[3];
                for (int arm = 0; arm < 3; arm++) {
                    double times[6];
                    for (int sample = -1; sample < samples; sample++) {
                        int nreps = (sample < 0) ? 4 : sh->reps;
                        double t0 = now();
                        for (int r = 0; r < nreps; r++) {
                            int slot = r % rings[si];
                            mm_task tasks[2] = {
                                { &qms[si][slot * sh->n_mats + 0], y0, sh->ld },
                                { &qms[si][slot * sh->n_mats + (sh->n_mats > 1 ? 1 : 0)], y1, sh->ld }
                            };
                            if (arm == 1) {
                                cand_mm_j_t j = { p, tasks, sh->n_mats, sh->n_mats * sh->out, sh->n, e.qstride, max_g, min_g, pf_blk, qa, 0 };
                                pool_run(p, cand_mm_job, &j);
                            } else {
                                ops_mm(&fw, tasks, sh->n_mats);
                            }
                            sink += y0[0] + (sh->n_mats > 1 ? y1[0] : 0.0f);
                        }
                        if (sample >= 0) times[sample] = (now() - t0) * 1000.0 / nreps;
                    }
                    qsort(times, 6, sizeof(double), cmp);
                    arm_med[arm] = 0.5 * (times[2] + times[3]);
                    printf("%s,%s,g=%d/%d_pf=%d,%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.2f\n",
                           mode == 2 ? "grain" : "prefetch", sh->name, max_g, min_g, pf_blk < 0 ? 12 : pf_blk,
                           arm == 0 ? "ctrl1" : (arm == 1 ? "cand" : "ctrl2"), nt,
                           max_g, min_g, pf_blk < 0 ? 12 : pf_blk, arm_med[arm], times[0], times[5],
                           arm == 1 ? (arm_med[0] - arm_med[1]) / arm_med[0] * 100.0 : 0.0);
                }
                double min_c = arm_med[0] < arm_med[2] ? arm_med[0] : arm_med[2];
                printf("%s_summary,%s,g=%d/%d_pf=%d,speedup_vs_min_ctrl=%.2f%%\n",
                       mode == 2 ? "grain" : "prefetch", sh->name, max_g, min_g, pf_blk < 0 ? 12 : pf_blk,
                       (min_c - arm_med[1]) / min_c * 100.0);
                fflush(stdout);
            }
        }
        pool_destroy(p);
    }

    fprintf(stderr, "checksum %g\n", sink);
    for (int si = 0; si < 2; si++) {
        for (int s = 0; s < rings[si]; s++)
            for (int m = 0; m < shapes[si].n_mats; m++) { free(rqss[si][s * shapes[si].n_mats + m]); free(rds[si][s * shapes[si].n_mats + m]); }
        free(qms[si]); free(rqss[si]); free(rds[si]);
    }
    free(fa); free(had); free(qa); free(y0); free(y1); free(ref0); free(ref1); free(had_sign);
    return 0;
}

static int bench_3a(int argc, char **argv) {
    int nt = 10, samples = 6, seqs = 1, cand_only = 0, do_all_shapes = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--samples") && i + 1 < argc) samples = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seqs") && i + 1 < argc) seqs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cand") && i + 1 < argc) cand_only = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--all")) do_all_shapes = 1;
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return 2; }
    }
    size_t llc_bytes = read_llc_bytes();
    xellm_model model;
    memset(&model, 0, sizeof model);
    model.had_block = 128;

    const ffn_shape_t all_shapes[] = {
        { "gate_up",     2, 5120,  17408, 17408,      4, 16 },
        { "down_n4",     1, 17408, 5120,  5120,       4, 32 },
        { "down_n5",     1, 17408, 5120,  5120,       5, 32 },
        { "down_n8",     1, 17408, 5120,  5120,       8, 24 },
        { "down_n4_pad", 1, 17408, 5120,  5120 + 64,  4, 32 },
        { "down_n1",     1, 17408, 5120,  5120,       1, 32 },
        { "down_n2",     1, 17408, 5120,  5120,       2, 32 },
        { "down_n3",     1, 17408, 5120,  5120,       3, 32 },
    };
    int n_shapes = do_all_shapes ? 8 : 2;

    const int maxk = 17408, maxout = 17472;
    float *fa = alloc64_touched(8 * (size_t)maxk * sizeof(float));
    float *had = alloc64_touched(16 * (size_t)maxk * sizeof(float));
    block_q8 *qa = alloc64_touched(8 * (size_t)(maxk / QK) * sizeof(block_q8));
    float *y0 = alloc64_touched(8 * (size_t)maxout * sizeof(float));
    float *y1 = alloc64_touched(8 * (size_t)maxout * sizeof(float));
    float *ref0 = alloc64_touched(8 * (size_t)maxout * sizeof(float));
    float *ref1 = alloc64_touched(8 * (size_t)maxout * sizeof(float));
    int8_t *had_sign = malloc(maxk);
    if (!fa || !had || !qa || !y0 || !y1 || !ref0 || !ref1 || !had_sign) return 1;
    for (int i = 0; i < 8 * maxk; i++) fa[i] = sinf(i * 0.017f) * 1.3f + cosf(i * 0.005f) * 0.7f;
    for (int i = 0; i < maxk; i++) had_sign[i] = (i * 7 + 3) & 1 ? 1 : -1;

    xellm_engine e;
    memset(&e, 0, sizeof e);
    e.maxk = maxk; e.qstride = maxk / QK;
    e.act_f32_buf = fa; e.had = had; e.act_q8 = qa;
    for (int t = 0; t < 8; t++) quantize_q8(fa + (size_t)t * maxk, qa + (size_t)t * e.qstride, maxk);

    const size_t cap_bytes = 512u * 1024u * 1024u;
    const size_t min_stream = 4u * llc_bytes;
    qmat *qms[8]; uint8_t **rqss[8]; uint16_t **rds[8]; int rings[8];
    for (int si = 0; si < n_shapes; si++) {
        const ffn_shape_t *sh = &all_shapes[si];
        size_t one_bytes = (size_t)sh->n_mats * ((size_t)(sh->out / 8) * (size_t)(sh->in / QK) * 64 +
                           (size_t)(sh->out / 8) * (size_t)(sh->in / 128) * 8);
        int ring = (int)((min_stream + one_bytes - 1) / one_bytes);
        if (ring < 1) ring = 1;
        while (ring > 1 && (size_t)ring * one_bytes > cap_bytes / 3) ring--;
        rings[si] = ring;
        qms[si] = calloc((size_t)ring * sh->n_mats, sizeof(qmat));
        rqss[si] = calloc((size_t)ring * sh->n_mats, sizeof(uint8_t *));
        rds[si] = calloc((size_t)ring * sh->n_mats, sizeof(uint16_t *));
        for (int s = 0; s < ring; s++) for (int m = 0; m < sh->n_mats; m++) {
            size_t nqs = (size_t)(sh->out / 8) * (size_t)(sh->in / QK) * 64;
            size_t nd = (size_t)(sh->out / 8) * (size_t)(sh->in / 128) * 8;
            rqss[si][s * sh->n_mats + m] = alloc64_touched(nqs);
            rds[si][s * sh->n_mats + m] = alloc64_touched(nd * sizeof(uint16_t));
            uint8_t *qs = rqss[si][s * sh->n_mats + m];
            uint16_t *d = rds[si][s * sh->n_mats + m];
            uint32_t rng = 0x1234567u + (uint32_t)(si * 97 + s * 31 + m * 13);
            for (size_t k = 0; k < nqs; k += 8) { rng = rng * 1664525u + 1013904223u; uint64_t v = ((uint64_t)rng << 32) | (rng ^ 0x9e3779b9u); memcpy(qs + k, &v, 8); }
            for (size_t k = 0; k < nd; k++) { rng = rng * 1664525u + 1013904223u; d[k] = (uint16_t)(0x3800u + (rng & 0x03ffu)); }
            qms[si][s * sh->n_mats + m] = (qmat){ .type = GT_PTQ1_0, .in = sh->in, .out = sh->out, .qs = qs, .d = d, .had_sign = had_sign, .had_block = 128 };
        }
    }

    pool *p = pool_create(nt, 1);
    if (!p) return 1;
    e.pool = p;
    print_pool_affinity(p);

    /* Tail-row + nonuniform scale exactness check (in=512, out=53, ld=64, n=4) */
    {
        const int tin = 512, tout = 53, tld = 64, tn = 4;
        int tg = (tout + 7) / 8;
        size_t nqs = (size_t)tg * (tin / QK) * 64, nd = (size_t)tg * (tin / 128) * 8;
        uint8_t *tqs = alloc64_touched(nqs);
        uint16_t *td = alloc64_touched(nd * sizeof(uint16_t));
        float *tref = alloc64_touched(tn * tld * sizeof(float));
        float *tcand = alloc64_touched(tn * tld * sizeof(float));
        uint32_t rng = 0xdeadbeefu;
        for (size_t k = 0; k < nqs; k++) { rng = rng * 1664525u + 1013904223u; tqs[k] = (uint8_t)(rng >> 24); }
        for (size_t k = 0; k < nd; k++) { rng = rng * 1664525u + 1013904223u; td[k] = (uint16_t)(0x3000u + (rng & 0x0bffu)); }
        qmat tm = { .type = GT_PTQ1_0, .in = tin, .out = tout, .qs = tqs, .d = td, .had_sign = had_sign, .had_block = 128 };
        mm_task rtk = { &tm, tref, tld }, ctk = { &tm, tcand, tld };
        xellm_fwd_ctx fw = { .engine = &e, .model = &model, .n_tok = tn, .qstride = e.qstride, .no_had = 1 };
        memset(tref, 0, tn * tld * sizeof(float));
        ops_mm(&fw, &rtk, 1);
        for (int c = 1; c <= 3; c++) {
            if (cand_only && c != cand_only) continue;
            memset(tcand, 0, tn * tld * sizeof(float));
            cand_mm_j_t cj = { p, &ctk, 1, tout, tn, e.qstride, 64, 16, -1, qa, c };
            pool_run(p, cand_mm_job, &cj);
            if (memcmp(tref, tcand, tn * tld * sizeof(float))) {
                fprintf(stderr, "TAIL EXACTNESS FAIL cand=%d\n", c);
                return 1;
            }
        }
        free(tqs); free(td); free(tref); free(tcand);
    }

    puts("exp,cand,seq,shape,arm,nt,med_ms,min_ms,max_ms,speedup_vs_ctrl1_pct");
    volatile float sink = 0;
    for (int c = 1; c <= 3; c++) {
        if (cand_only && c != cand_only) continue;
        for (int si = 0; si < n_shapes; si++) {
            const ffn_shape_t *sh = &all_shapes[si];
            mm_task rtasks[2] = {
                { &qms[si][0], ref0, sh->ld },
                { &qms[si][sh->n_mats > 1 ? 1 : 0], ref1, sh->ld }
            };
            xellm_fwd_ctx fw = { .engine = &e, .model = &model, .n_tok = sh->n, .qstride = e.qstride, .no_had = 1 };
            memset(ref0, 0, (size_t)sh->n * sh->ld * sizeof(float));
            memset(ref1, 0, (size_t)sh->n * sh->ld * sizeof(float));
            memset(y0, 0, (size_t)sh->n * sh->ld * sizeof(float));
            memset(y1, 0, (size_t)sh->n * sh->ld * sizeof(float));
            ops_mm(&fw, rtasks, sh->n_mats);
            mm_task ctasks[2] = {
                { &qms[si][0], y0, sh->ld },
                { &qms[si][sh->n_mats > 1 ? 1 : 0], y1, sh->ld }
            };
            cand_mm_j_t cj = { p, ctasks, sh->n_mats, sh->n_mats * sh->out, sh->n, e.qstride, 64, 16, -1, qa, c };
            pool_run(p, cand_mm_job, &cj);
            if (memcmp(ref0, y0, (size_t)sh->n * sh->ld * sizeof(float)) ||
                (sh->n_mats > 1 && memcmp(ref1, y1, (size_t)sh->n * sh->ld * sizeof(float)))) {
                fprintf(stderr, "EXACTNESS FAIL cand=%d shape=%s\n", c, sh->name);
                return 1;
            }
            for (int seq = 0; seq < seqs; seq++) {
                double arm_med[3];
                for (int arm = 0; arm < 3; arm++) {
                    double times[32];
                    for (int sample = -1; sample < samples; sample++) {
                        int nreps = (sample < 0) ? 4 : sh->reps;
                        double t0 = now();
                        for (int r = 0; r < nreps; r++) {
                            int slot = r % rings[si];
                            mm_task tasks[2] = {
                                { &qms[si][slot * sh->n_mats + 0], y0, sh->ld },
                                { &qms[si][slot * sh->n_mats + (sh->n_mats > 1 ? 1 : 0)], y1, sh->ld }
                            };
                            if (arm == 1) {
                                cand_mm_j_t j = { p, tasks, sh->n_mats, sh->n_mats * sh->out, sh->n, e.qstride, 64, 16, -1, qa, c };
                                pool_run(p, cand_mm_job, &j);
                            } else {
                                ops_mm(&fw, tasks, sh->n_mats);
                            }
                            sink += y0[0] + (sh->n_mats > 1 ? y1[0] : 0.0f);
                        }
                        if (sample >= 0) times[sample] = (now() - t0) * 1000.0 / nreps;
                    }
                    qsort(times, samples, sizeof(double), cmp);
                    arm_med[arm] = (samples % 2 == 0) ? 0.5 * (times[samples / 2 - 1] + times[samples / 2]) : times[samples / 2];
                    printf("3a,cand%d,%d,%s,%s,%d,%.4f,%.4f,%.4f,%.2f\n",
                           c, seq, sh->name, arm == 0 ? "ctrl1" : (arm == 1 ? "cand" : "ctrl2"), nt,
                           arm_med[arm], times[0], times[samples - 1],
                           arm == 1 ? (arm_med[0] - arm_med[1]) / arm_med[0] * 100.0 : 0.0);
                }
                double min_c = arm_med[0] < arm_med[2] ? arm_med[0] : arm_med[2];
                printf("3a_summary,cand%d,%d,%s,speedup_vs_min_ctrl=%.2f%%\n",
                       c, seq, sh->name, (min_c - arm_med[1]) / min_c * 100.0);
                fflush(stdout);
            }
        }
    }
    fprintf(stderr, "checksum %g\n", sink);
    pool_destroy(p);
    for (int si = 0; si < n_shapes; si++) {
        for (int s = 0; s < rings[si]; s++)
            for (int m = 0; m < all_shapes[si].n_mats; m++) { free(rqss[si][s * all_shapes[si].n_mats + m]); free(rds[si][s * all_shapes[si].n_mats + m]); }
        free(qms[si]); free(rqss[si]); free(rds[si]);
    }
    free(fa); free(had); free(qa); free(y0); free(y1); free(ref0); free(ref1); free(had_sign);
    return 0;
}

int main(int argc,char **argv) {
    int sw_nt = 10;
    for (int i = 2; i < argc - 1; i++) if (!strcmp(argv[i], "--threads")) sw_nt = atoi(argv[i + 1]);
    if (argc >= 2 && !strcmp(argv[1], "--bench-3a")) return bench_3a(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "--sweep-workers")) return bench_sweep_sched_pf(1, sw_nt);
    if (argc >= 2 && !strcmp(argv[1], "--sweep-grain"))   return bench_sweep_sched_pf(2, sw_nt);
    if (argc >= 2 && !strcmp(argv[1], "--sweep-prefetch")) return bench_sweep_sched_pf(3, sw_nt);
    if (argc >= 2 && !strcmp(argv[1], "--grouped-ffn")) return bench_grouped_ffn(argc, argv);
    if (argc == 2 && !strcmp(argv[1], "--norm-reuse")) return bench_norm_reuse();
    if(argc>1) {
        if(!strcmp(argv[1],"--help")||!strcmp(argv[1],"-h")) {puts("Usage: bench_bonsai_mtp [--norm-reuse | --grouped-ffn ...]\nSynthetic exact projection/FFN benchmark; no model loaded.\n--norm-reuse   Compare full preparation with existing normalized inputs (1/10 threads).\n--grouped-ffn  Grouped Bonsai FFN PTQ1_0 benchmark (--threads N --samples N --no-cached --no-diag --only gateup|down).");return 0;}
        fputs("unknown argument; use --help\n",stderr);return 2;
    }
    const int E=5120, heads=48, reps=32;
    float *weights=malloc((size_t)E*heads*48*2*sizeof(float));
    float *x=malloc((size_t)E*4*sizeof(float));float d[4],b[4],rd[4],rb[4];
    if(!weights||!x)return 1;
    for(size_t i=0;i<(size_t)E*heads*48*2;i++)weights[i]=(float)((int)(i*17%193)-96)*0.000125f;
    for(int i=0;i<E*4;i++)x[i]=sinf(i*0.1f);
    puts("mode,n,arm,sample,ns_per_head");
    volatile float sink=0;
    for(int mode=0;mode<2;mode++)for(int n=1;n<=4;n++) {
        int layers=mode?48:1;
        for(int h=0;h<heads*layers;h++) {
            const float *w=weights+(size_t)h*E*2;
            ops_gdn_project(x,w,w+E,E,n,0.1f,-0.5f,rd,rb,1,0);
            ops_gdn_project(x,w,w+E,E,n,0.1f,-0.5f,d,b,1,1);
            if(memcmp(d,rd,n*sizeof(float))||memcmp(b,rb,n*sizeof(float))) {fprintf(stderr,"parity failed n=%d head=%d\n",n,h);return 1;}
        }
        for(int arm=0;arm<3;arm++) {
            double times[6];
            for(int sample=-1;sample<6;sample++) {
                double start=now();
                for(int r=0;r<(sample<0?2:reps);r++)for(int h=0;h<heads*layers;h++) {
                    const float *w=weights+(size_t)h*E*2;
                    ops_gdn_project(x,w,w+E,E,n,0.1f,-0.5f,d,b,1,arm==1);
                    sink+=d[0]+b[n-1];
                }
                if(sample>=0) {times[sample]=(now()-start)*1e9/(reps*heads*layers);printf("%s,%d,%s,%d,%.3f\n",mode?"stream":"cached",n,arm==1?"candidate":"control",sample,times[sample]);}
            }
            qsort(times,6,sizeof(double),cmp);
            fprintf(stderr,"%s n=%d arm=%d median=%.1f ns/head range=%.1f..%.1f\n",mode?"stream":"cached",n,arm,(times[2]+times[3])/2,times[0],times[5]);
        }
    }
    fprintf(stderr,"checksum %g\n",sink);free(weights);free(x);return 0;
}
