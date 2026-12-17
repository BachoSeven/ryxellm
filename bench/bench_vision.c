#define _POSIX_C_SOURCE 200809L
#include "vision.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static xellm_image make_synth_image(int size) {
    xellm_image im = { .width = size, .height = size, .rgb = NULL };
    im.rgb = malloc((size_t)size * (size_t)size * 3);
    if (!im.rgb) return im;
    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x++) {
            int chk = (((x / 16) ^ (y / 16)) & 1) ? 40 : 0;
            uint8_t r = (uint8_t)((x * 255 / (size > 1 ? size - 1 : 1) + chk) & 255);
            uint8_t g = (uint8_t)((y * 255 / (size > 1 ? size - 1 : 1) + chk) & 255);
            uint8_t b = (uint8_t)(((x + y) * 127 / (size > 1 ? size - 1 : 1) + chk) & 255);
            size_t idx = ((size_t)y * (size_t)size + (size_t)x) * 3;
            im.rgb[idx + 0] = r;
            im.rgb[idx + 1] = g;
            im.rgb[idx + 2] = b;
        }
    }
    return im;
}

static xellm_vision *open_mode(const char *path, int is_qwen, int nthreads) {
    return is_qwen ? xellm_vision_open_qwen(path, nthreads) : xellm_vision_open(path, nthreads);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <mmproj.gguf> <lfm|qwen> <size> <reps> [threads]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    const char *mode_str = argv[2];
    int is_qwen = 0;
    if (strcmp(mode_str, "qwen") == 0) is_qwen = 1;
    else if (strcmp(mode_str, "lfm") != 0) {
        fprintf(stderr, "error: mode must be 'lfm' or 'qwen', got '%s'\n", mode_str);
        return 1;
    }
    int size = atoi(argv[3]);
    int reps = atoi(argv[4]);
    if (size <= 0 || reps <= 0) {
        fprintf(stderr, "error: size and reps must be > 0\n");
        return 1;
    }
    int nthreads = (argc >= 6) ? atoi(argv[5]) : (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (nthreads < 1) nthreads = 4;

    xellm_image im = make_synth_image(size);
    if (!im.rgb) {
        fprintf(stderr, "error: OOM allocating %dx%d image\n", size, size);
        return 1;
    }

    double *cpu_times = malloc((size_t)reps * sizeof(double));
    double *gpu_times = malloc((size_t)reps * sizeof(double));
    if (!cpu_times || !gpu_times) {
        free(cpu_times); free(gpu_times); xellm_image_free(&im);
        return 1;
    }

    /* 1. CPU reference */
    setenv("XELLM_VISION_GPU", "0", 1);
    double t0 = now_ms();
    xellm_vision *v_cpu = open_mode(path, is_qwen, nthreads);
    double open_cpu_ms = now_ms() - t0;
    if (!v_cpu) {
        fprintf(stderr, "error: failed to open %s (CPU)\n", path);
        free(cpu_times); free(gpu_times); xellm_image_free(&im);
        return 1;
    }
    xellm_vision_set_max_size(v_cpu, size);

    float *ref_embd = NULL;
    int ref_nv = 0, ref_gw = 0, ref_gh = 0;
    if (xellm_vision_encode(v_cpu, &im, &ref_embd, &ref_nv, &ref_gw, &ref_gh) != 0) {
        fprintf(stderr, "error: CPU encode warmup failed\n");
        xellm_vision_close(v_cpu); free(cpu_times); free(gpu_times); xellm_image_free(&im);
        return 1;
    }
    for (int r = 0; r < reps; r++) {
        float *tmp = NULL; int nv = 0, gw = 0, gh = 0;
        double ts = now_ms();
        int rc = xellm_vision_encode(v_cpu, &im, &tmp, &nv, &gw, &gh);
        cpu_times[r] = now_ms() - ts;
        free(tmp);
        if (rc != 0) {
            fprintf(stderr, "error: CPU encode rep %d failed\n", r);
            free(ref_embd); xellm_vision_close(v_cpu); free(cpu_times); free(gpu_times); xellm_image_free(&im);
            return 1;
        }
    }
    int proj_dim = xellm_vision_proj_dim(v_cpu);
    xellm_vision_close(v_cpu);

    /* 2. GPU run */
    setenv("XELLM_VISION_GPU", "1", 1);
    t0 = now_ms();
    xellm_vision *v_gpu = open_mode(path, is_qwen, nthreads);
    double open_gpu_ms = now_ms() - t0;
    if (!v_gpu) {
        fprintf(stderr, "error: failed to open %s (GPU)\n", path);
        free(ref_embd); free(cpu_times); free(gpu_times); xellm_image_free(&im);
        return 1;
    }
    xellm_vision_set_max_size(v_gpu, size);

    float *gpu_embd = NULL;
    int gpu_nv = 0, gpu_gw = 0, gpu_gh = 0;
    double tw = now_ms();
    if (xellm_vision_encode(v_gpu, &im, &gpu_embd, &gpu_nv, &gpu_gw, &gpu_gh) != 0) {
        fprintf(stderr, "error: GPU encode warmup failed\n");
        free(ref_embd); xellm_vision_close(v_gpu); free(cpu_times); free(gpu_times); xellm_image_free(&im);
        return 1;
    }
    double gpu_warmup_ms = now_ms() - tw;
    for (int r = 0; r < reps; r++) {
        float *tmp = NULL; int nv = 0, gw = 0, gh = 0;
        double ts = now_ms();
        int rc = xellm_vision_encode(v_gpu, &im, &tmp, &nv, &gw, &gh);
        gpu_times[r] = now_ms() - ts;
        free(tmp);
        if (rc != 0) {
            fprintf(stderr, "error: GPU encode rep %d failed\n", r);
            free(gpu_embd); free(ref_embd); xellm_vision_close(v_gpu); free(cpu_times); free(gpu_times); xellm_image_free(&im);
            return 1;
        }
    }
    xellm_vision_close(v_gpu);

    if (gpu_nv != ref_nv || gpu_gw != ref_gw || gpu_gh != ref_gh) {
        fprintf(stderr, "error: shape mismatch CPU (%d, %dx%d) vs GPU (%d, %dx%d)\n",
                ref_nv, ref_gw, ref_gh, gpu_nv, gpu_gw, gpu_gh);
        free(gpu_embd); free(ref_embd); free(cpu_times); free(gpu_times); xellm_image_free(&im);
        return 1;
    }

    size_t n_elems = (size_t)ref_nv * (size_t)proj_dim;
    double dot = 0.0, norm_ref = 0.0, norm_gpu = 0.0, diff_sq = 0.0, max_diff = 0.0;
    int non_finite = 0;
    for (size_t i = 0; i < n_elems; i++) {
        double a = ref_embd[i], b = gpu_embd[i];
        if (!isfinite(a) || !isfinite(b)) { non_finite++; continue; }
        double d = a - b;
        double ad = fabs(d);
        if (ad > max_diff) max_diff = ad;
        dot += a * b;
        norm_ref += a * a;
        norm_gpu += b * b;
        diff_sq += d * d;
    }
    double cosine = (norm_ref > 0.0 && norm_gpu > 0.0) ? dot / sqrt(norm_ref * norm_gpu) : 0.0;
    double rel_rms = (norm_ref > 0.0) ? sqrt(diff_sq / norm_ref) : 0.0;

    qsort(cpu_times, (size_t)reps, sizeof(double), cmp_double);
    qsort(gpu_times, (size_t)reps, sizeof(double), cmp_double);
    double cpu_med = cpu_times[reps / 2];
    double gpu_med = gpu_times[reps / 2];
    double speedup = gpu_med > 0.0 ? cpu_med / gpu_med : 0.0;

    printf("n_vis=%d grid=%dx%d proj_dim=%d cpu_ms=%.2f gpu_ms=%.2f gpu_warmup_ms=%.2f "
           "speedup=%.2f cosine=%.6f rel_rms=%.6f max_diff=%.6f open_cpu_ms=%.2f open_gpu_ms=%.2f non_finite=%d\n",
           ref_nv, ref_gw, ref_gh, proj_dim, cpu_med, gpu_med, gpu_warmup_ms,
           speedup, cosine, rel_rms, max_diff, open_cpu_ms, open_gpu_ms, non_finite);

    free(gpu_embd);
    free(ref_embd);
    free(cpu_times);
    free(gpu_times);
    xellm_image_free(&im);
    return non_finite > 0 ? 1 : 0;
}
