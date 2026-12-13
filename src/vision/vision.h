/* Vision encoders and multimodal projectors for LFM3-VL and Qwen3.5 OCR. */
#ifndef LFMX_VISION_H
#define LFMX_VISION_H
#include <signal.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int width, height;
    uint8_t *rgb; /* width * height * 3 bytes */
} lfm_image;

typedef struct lfm_vision lfm_vision;

int  lfm_image_load_file(const char *path, lfm_image *out);
int  lfm_image_load_mem(const void *data, size_t len, lfm_image *out);
int  lfm_image_load_data_url(const char *url, lfm_image *out);
int  lfm_image_load_clipboard(lfm_image *out, char *err, size_t err_cap);
int  lfm_image_resize(const lfm_image *src, int dst_w, int dst_h, lfm_image *out);
/* Pillow-style antialiased RGB bicubic resize, horizontal then vertical. */
int  lfm_image_resize_bicubic(const lfm_image *src, int dst_w, int dst_h, lfm_image *out);
int  lfm_image_write_ppm(const lfm_image *img, const char *path);
void lfm_image_free(lfm_image *img);

lfm_vision *lfm_vision_open(const char *mmproj_path, int nthreads);
lfm_vision *lfm_vision_open_qwen(const char *mmproj_path, int nthreads);
void        lfm_vision_close(lfm_vision *v);

void lfm_vision_target_size(const lfm_vision *v, int src_w, int src_h,
                            int *dst_w, int *dst_h, int *n_vis_tokens);
void lfm_vision_set_max_size(lfm_vision *v, int max_dim); /* <=0 disables cap */
void lfm_vision_set_progress(lfm_vision *v, void (*cb)(void *user, int step, int total), void *user);
void lfm_vision_set_abort(lfm_vision *v, const volatile sig_atomic_t *abort_flag);

/* Encodes image into [*n_tokens_out x projection_dim] float embeddings (caller frees *embd_out). */
int  lfm_vision_encode(lfm_vision *v, const lfm_image *img,
                       float **embd_out, int *n_tokens_out,
                       int *grid_w_out, int *grid_h_out);


int  lfm_vision_proj_dim(const lfm_vision *v);
int  lfm_vision_find_mmproj(const char *model_path, char *out, size_t cap);

#endif
