#define _POSIX_C_SOURCE 200809L
#include "../src/engine_int.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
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

int main(int argc,char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--norm-reuse")) return bench_norm_reuse();
    if(argc>1) {
        if(!strcmp(argv[1],"--help")||!strcmp(argv[1],"-h")) {puts("Usage: bench_bonsai_mtp [--norm-reuse]\nSynthetic exact alpha/beta projection benchmark; no model loaded.\n--norm-reuse  Compare full preparation with existing normalized inputs (1/10 threads).\nReports six samples per control/candidate/control arm, cached and streaming.");return 0;}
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
