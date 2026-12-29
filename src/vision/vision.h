/* Vision encoders and multimodal projectors for LFM3-VL and Qwen3.5 OCR. */
#ifndef XELLM_VISION_H
#define XELLM_VISION_H
#include <signal.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int width, height;
    uint8_t *rgb; /* width * height * 3 bytes */
} xellm_image;

typedef struct xellm_vision xellm_vision;

int  xellm_image_load_file(const char *path, xellm_image *out);
int  xellm_image_load_mem(const void *data, size_t len, xellm_image *out);
int  xellm_image_load_data_url(const char *url, xellm_image *out);
int  xellm_image_load_clipboard(xellm_image *out, char *err, size_t err_cap);
int  xellm_image_resize(const xellm_image *src, int dst_w, int dst_h, xellm_image *out);
/* Pillow-style antialiased RGB bicubic resize, horizontal then vertical. */
int  xellm_image_resize_bicubic(const xellm_image *src, int dst_w, int dst_h, xellm_image *out);
int  xellm_image_write_ppm(const xellm_image *img, const char *path);
void xellm_image_free(xellm_image *img);

xellm_vision *xellm_vision_open(const char *mmproj_path, int nthreads);
xellm_vision *xellm_vision_open_ex(const char *mmproj_path, int nthreads,
                                   void (*load_cb)(void *user, int step, int total), void *load_user);
xellm_vision *xellm_vision_open_qwen(const char *mmproj_path, int nthreads);
xellm_vision *xellm_vision_open_qwen_ex(const char *mmproj_path, int nthreads,
                                        void (*load_cb)(void *user, int step, int total), void *load_user);
void        xellm_vision_close(xellm_vision *v);
int         xellm_vision_uses_mrope(const xellm_vision *v);

void xellm_vision_target_size(const xellm_vision *v, int src_w, int src_h,
                            int *dst_w, int *dst_h, int *n_vis_tokens);
void xellm_vision_set_max_size(xellm_vision *v, int max_dim); /* <=0 disables cap */
void xellm_vision_set_progress(xellm_vision *v, void (*cb)(void *user, int step, int total), void *user);
void xellm_vision_set_abort(xellm_vision *v, const volatile sig_atomic_t *abort_flag);

/* Encodes image into [*n_tokens_out x projection_dim] float embeddings (caller frees *embd_out). */
int  xellm_vision_encode(xellm_vision *v, const xellm_image *img,
                       float **embd_out, int *n_tokens_out,
                       int *grid_w_out, int *grid_h_out);


int  xellm_vision_proj_dim(const xellm_vision *v);
int  xellm_vision_find_mmproj(const char *model_path, char *out, size_t cap);

#endif
