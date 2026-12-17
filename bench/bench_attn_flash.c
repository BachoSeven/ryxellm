#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "quant.h"
#include "gpu.h"

static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void cpu_attn_reference(
    const float *q, int ld_q,
    const uint16_t *kc,
    const uint16_t *vc,
    const float *gate, int ld_gate,
    float *out, int ld_out,
    int pos0, int win, int cap_a, float scale,
    int n_tok, int H, int KV, int D)
{
    int grp = H / KV;
    for (int t = 0; t < n_tok; t++) {
        int p = pos0 + t;
        int k_start = (win > 0 && p + 1 > win) ? p + 1 - win : 0;
        int k_end   = p + 1;

        for (int h = 0; h < H; h++) {
            int kvh = h / grp;
            const float *qh = q + (size_t)t * ld_q + (size_t)h * D;

            float m = -INFINITY;
            float l = 0.0f;
            float acc[512] = { 0 };

            for (int k = k_start; k < k_end; k++) {
                int slot = win > 0 ? (k % cap_a) : k;
                const uint16_t *kh = kc + ((size_t)slot * KV + kvh) * D;
                const uint16_t *vh = vc + ((size_t)slot * KV + kvh) * D;

                float score = 0.0f;
                for (int d = 0; d < D; d++) {
                    score += qh[d] * lf_f16_to_f32(kh[d]);
                }
                score *= scale;

                float m_new = score > m ? score : m;
                float alpha = expf(m - m_new);
                float beta  = expf(score - m_new);
                l = l * alpha + beta;
                m = m_new;

                for (int d = 0; d < D; d++) {
                    acc[d] = acc[d] * alpha + beta * lf_f16_to_f32(vh[d]);
                }
            }

            float g = gate ? sigmoid(gate[(size_t)t * ld_gate + h]) : 1.0f;
            float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
            float *out_h = out + (size_t)t * ld_out + (size_t)h * D;
            for (int d = 0; d < D; d++) {
                out_h[d] = acc[d] * inv_l * g;
            }
        }
    }
}

int main(void) {
    if (!xellm_gpu_available()) {
        fprintf(stderr, "GPU unavailable\n");
        return 1;
    }
    xellm_gpu *g = xellm_gpu_new();
    if (!g) {
        fprintf(stderr, "xellm_gpu_new failed\n");
        return 1;
    }

    printf("=================================================================================\n");
    printf("   Intel Arc Level Zero FlashAttention Microbenchmark (xellm_gpu_attn_flash)       \n");
    printf("=================================================================================\n");

    enum { MAX_TOK = 1024, MAX_POS = 2048, MAX_H = 16, MAX_KV = 8, MAX_D = 512 };
    int ig_q = 0, ig_g = 0, ig_kc = 0, ig_vc = 0, ig_out = 0;
    float *q      = xellm_gpu_alloc_host((size_t)MAX_TOK * MAX_H * MAX_D * sizeof(float), 64, &ig_q);
    float *gate   = xellm_gpu_alloc_host((size_t)MAX_TOK * MAX_H * sizeof(float), 64, &ig_g);
    uint16_t *kc  = xellm_gpu_alloc_host((size_t)MAX_POS * MAX_KV * MAX_D * sizeof(uint16_t), 64, &ig_kc);
    uint16_t *vc  = xellm_gpu_alloc_host((size_t)MAX_POS * MAX_KV * MAX_D * sizeof(uint16_t), 64, &ig_vc);
    float *out    = xellm_gpu_alloc_host((size_t)MAX_TOK * MAX_H * MAX_D * sizeof(float), 64, &ig_out);
    float *out_ref = malloc((size_t)64 * MAX_H * MAX_D * sizeof(float));

    uint64_t rnd = 123456789ull;
    for (size_t i = 0; i < (size_t)MAX_TOK * MAX_H * MAX_D; i++) {
        rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
        q[i] = (float)((int8_t)(rnd >> 24)) * 0.02f;
    }
    for (size_t i = 0; i < (size_t)MAX_TOK * MAX_H; i++) {
        rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
        gate[i] = (float)((int8_t)(rnd >> 24)) * 0.05f;
    }
    for (size_t i = 0; i < (size_t)MAX_POS * MAX_KV * MAX_D; i++) {
        rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
        kc[i] = lf_f32_to_f16((float)((int8_t)(rnd >> 24)) * 0.02f);
        rnd = rnd * 6364136223846793005ull + 1442695040888963407ull;
        vc[i] = lf_f32_to_f16((float)((int8_t)(rnd >> 24)) * 0.02f);
    }

    struct { int D; int H; int KV; int win; const char *name; } shapes[] = {
        { 128, 16, 4,    0, "D=128 H=16 KV=4 (full)" },
        { 256, 16, 4,    0, "D=256 H=16 KV=4 (Qwen3.5)" },
        { 256, 16, 8,    0, "D=256 H=16 KV=8 (Gemma-4 full)" },
        { 256, 16, 8,  512, "D=256 H=16 KV=8 (Gemma-4 SWA=512)" },
        { 256, 16, 8, 1024, "D=256 H=16 KV=8 (Gemma-4 SWA=1024)" },
        { 512, 16, 8,    0, "D=512 H=16 KV=8 (Gemma-4 glob)" },
    };
    const int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    const int n_list[] = { 128, 256, 512, 1024 };
    const int pos_list[] = { 0, 512, 1024 };

    printf("%-36s | %-5s | %-5s | %-9s | %-9s | %-10s\n",
           "Shape", "depth", "n_tok", "Time (ms)", "TFLOP/s", "Max Err");
    printf("-------------------------------------------------------------------------------------------\n");

    for (int si = 0; si < n_shapes; si++) {
        int D   = shapes[si].D;
        int H   = shapes[si].H;
        int KV  = shapes[si].KV;
        int win = shapes[si].win;
        float scale = 1.0f / sqrtf((float)D);
        int ld_q = H * D, ld_out = H * D;

        for (int pi = 0; pi < 3; pi++) {
            int pos0 = pos_list[pi];
            int ref_toks = 64;
            cpu_attn_reference(q, ld_q, kc, vc, gate, H, out_ref, ld_out,
                               pos0, win, MAX_POS, scale, ref_toks, H, KV, D);

            for (int ni = 0; ni < 4; ni++) {
                int n_tok = n_list[ni];
                double total_flops = 0.0;
                for (int t = 0; t < n_tok; t++) {
                    int p = pos0 + t;
                    int k_start = (win > 0 && p + 1 > win) ? p + 1 - win : 0;
                    int k_len = p + 1 - k_start;
                    total_flops += 4.0 * (double)D * (double)k_len * (double)H;
                }

                for (int w = 0; w < 2; w++) {
                    xellm_gpu_attn_flash(g, q, ld_q, kc, vc, gate, H, out, ld_out, NULL,
                                       pos0, win, MAX_POS, scale, n_tok, H, KV, D);
                    xellm_gpu_sync(g);
                }

                float max_err = 0.0f;
                for (size_t i = 0; i < (size_t)ref_toks * H * D; i++) {
                    float err = fabsf(out[i] - out_ref[i]);
                    if (err > max_err) max_err = err;
                }

                double best_s = 1e9;
                for (int r = 0; r < 3; r++) {
                    double t0 = get_time_sec();
                    xellm_gpu_attn_flash(g, q, ld_q, kc, vc, gate, H, out, ld_out, NULL,
                                       pos0, win, MAX_POS, scale, n_tok, H, KV, D);
                    xellm_gpu_sync(g);
                    double dt = get_time_sec() - t0;
                    if (dt < best_s) best_s = dt;
                }
                double tflops = (total_flops / best_s) * 1e-12;
                printf("%-36s | %5d | %5d | %6.3f ms | %6.2f T | %.3e\n",
                       shapes[si].name, pos0, n_tok, best_s * 1e3, tflops, max_err);
            }
        }
    }

    free(out_ref);
    xellm_gpu_free_host(out, ig_out);
    xellm_gpu_free_host(vc, ig_vc);
    xellm_gpu_free_host(kc, ig_kc);
    xellm_gpu_free_host(gate, ig_g);
    xellm_gpu_free_host(q, ig_q);
    xellm_gpu_free(g);
    return 0;
}
