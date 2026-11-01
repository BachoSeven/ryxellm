/* Intel Level Zero XMX GPU backend (zero-copy USM Host-Cached + SPIR-V DPAS). */
#ifndef LFMX_GPU_H
#define LFMX_GPU_H
#include <stddef.h>
#include "model.h"

typedef struct lfm_gpu lfm_gpu;
typedef struct { const qmat *m; float *y; int ld; } mm_task;

/* Minimum batch size for automatic GPU XMX dispatch in hybrid mode (empirically tuned:
 * on Core Ultra 9 285H + Arc 140T, 14-core CPU VNNI wins for n <= 16 and XMX wins for n >= 24). */
#define LFM_GPU_MIN_N 24

/* Allocate zero-copy USM Host-Cached memory when Level Zero is available; falls back
 * transparently to aligned CPU memory (+ THP for >= 2 MiB). Sets *is_gpu = 1 if USM. */
void *lfm_gpu_alloc_host(size_t size, size_t align, int *is_gpu);
void  lfm_gpu_free_host(void *ptr, int is_gpu);

/* Returns 1 if an Intel Level Zero GPU with XMX DPAS support is initialized. */
int      lfm_gpu_available(void);
lfm_gpu *lfm_gpu_new(void);
void     lfm_gpu_free(lfm_gpu *g);

/* Parse LFMX_GPU environment default: 0 = off, 1 = auto, 2 = force. */
int lfm_gpu_env_mode(void);
int lfm_gpu_min_n(void);

/* Execute 1..4 Q4_0 x Q8_0 matrix multiplications sharing qa[0..n_tok-1] on XMX.
 * Returns 0 on success, non-zero on error. */
int lfm_gpu_mm(lfm_gpu *g, const mm_task *tasks, int n_tasks,
               const block_q8 *qa, int qstride, int n_tok);

#endif
