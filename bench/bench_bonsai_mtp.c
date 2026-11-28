#define _GNU_SOURCE
#include "../src/engine_int.h"
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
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
    lfm_config c = { .n_embd = E, .ssm_dt_rank = H, .eps = 1e-6f };
    lfm_layer layer = { .attn_norm = norm, .ssm_alpha = w, .ssm_beta = w + E * H, .ssm_dt = dt, .ssm_a = a };
    puts("threads,n,sequence,arm,sample,ns_per_stage");
    for (int threads = 1; threads <= 10; threads += 9) {
        lfm_engine e = { .pool = pool_create(threads, 1), .x = x }; e.b[2] = scratch;
        if (!e.pool) return 1;
        fw_t f = { .e = &e, .c = &c, .L = &layer };
        for (int n = 1; n <= 4; n++) {
            f.n = n;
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
    lfm_model m1, mn;
    memset(&m1, 0, sizeof m1); memset(&mn, 0, sizeof mn);
    m1.had_block = had_block; mn.had_block = had_block;
    lfm_engine e1, en;
    memset(&e1, 0, sizeof e1); memset(&en, 0, sizeof en);
    e1.pool = pool_create(1, 1);
    en.pool = pool_create(nt, 1);
    e1.maxk = in; en.maxk = in;
    e1.qstride = in / QK; en.qstride = in / QK;
    e1.fa = alloc64_touched(8 * (size_t)in * sizeof(float));
    en.fa = alloc64_touched(8 * (size_t)in * sizeof(float));
    e1.had = alloc64_touched(16 * (size_t)in * sizeof(float));
    en.had = alloc64_touched(16 * (size_t)in * sizeof(float));
    e1.qa = alloc64_touched(8 * (size_t)(in / QK) * sizeof(block_q8));
    en.qa = alloc64_touched(8 * (size_t)(in / QK) * sizeof(block_q8));
    int8_t *had_sign = malloc((size_t)in);
    for (int t = 0; t < 8; t++) {
        for (int i = 0; i < in; i++) {
            float v = sinf((float)(t * in + i) * 0.017f) + 0.25f * cosf((float)i * 0.11f);
            e1.fa[(size_t)t * in + i] = v;
            en.fa[(size_t)t * in + i] = v;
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
            fw_t f1 = { .e = &e1, .m = &m1, .n = n, .qstride = in / QK };
            fw_t fn = { .e = &en, .m = &mn, .n = n, .qstride = in / QK };
            ops_mm(&f1, t1, 2);
            ops_mm(&fn, tn, 2);
            if (memcmp(y1_a, yn_a, (size_t)n * ld * sizeof(float)) ||
                memcmp(y1_b, yn_b, (size_t)n * ld * sizeof(float))) {
                fprintf(stderr, "EXACTNESS FAIL (prep+gemm nt=1 vs nt=%d) out=%d n=%d\n", nt, out, n);
                return 1;
            }
            fw_t fn_iso = { .e = &en, .m = &mn, .n = n, .qstride = in / QK, .no_had = 1 };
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
    free(e1.fa); free(en.fa); free(e1.had); free(en.had); free(e1.qa); free(en.qa); free(had_sign);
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

    lfm_model model;
    memset(&model, 0, sizeof model);
    model.had_block = 128;

    lfm_engine eng;
    memset(&eng, 0, sizeof eng);
    eng.pool = pool_create(nt, 1);
    if (!eng.pool) return 1;
    eng.maxk = 17408;
    eng.fa = alloc64_touched(8 * (size_t)eng.maxk * sizeof(float));
    eng.had = alloc64_touched(16 * (size_t)eng.maxk * sizeof(float));
    eng.qa = alloc64_touched(8 * (size_t)(eng.maxk / QK) * sizeof(block_q8));
    float *y0 = alloc64_touched(8 * (size_t)17472 * sizeof(float));
    float *y1 = alloc64_touched(8 * (size_t)17472 * sizeof(float));
    int8_t *had_sign = malloc(17408);
    if (!eng.fa || !eng.had || !eng.qa || !y0 || !y1 || !had_sign) return 1;
    for (int t = 0; t < 8; t++)
        for (int i = 0; i < eng.maxk; i++)
            eng.fa[(size_t)t * eng.maxk + i] = sinf((float)(t * 17408 + i) * 0.013f);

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
            memcpy(dst, eng.fa + (size_t)t * eng.maxk, (size_t)sh->in * sizeof(float));
            lfm_hadamard(dst, sh->in, 128, had_sign, 0);
            quantize_q8(dst, eng.qa + (size_t)t * eng.qstride, sh->in);
        }

        for (int mode = 0; mode < (do_cached ? 2 : 1); mode++) {
            int eff_ring = (mode == 0) ? ring : 1;
            double total_mib = (double)((size_t)eff_ring * slot_bytes) / (1024.0 * 1024.0);
            double llc_mult = (double)((size_t)eff_ring * slot_bytes) / (double)llc_bytes;
            for (int stage = 0; stage < 2; stage++) {
                fw_t fw = { .e = &eng, .m = &model, .n = sh->n, .qstride = sh->in / QK, .no_had = stage };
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
            dj.n = sh->n; dj.qstride = sh->in / QK; dj.max_g = 64; dj.min_g = 16; dj.qa = eng.qa;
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
    free(eng.fa); free(eng.had); free(eng.qa); free(y0); free(y1); free(had_sign);
    return 0;
}

int main(int argc,char **argv) {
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
