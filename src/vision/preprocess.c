#include "vision_int.h"

void xellm_vision_target_size(const xellm_vision *v, int src_w, int src_h,
                            int *dst_w, int *dst_h, int *n_vis_tokens) {
    int ps = v ? v->patch_size : 16;
    int ms = v ? v->merge_size : 2;
    int align = ps * ms;
    if (v && v->arch == VIS_ARCH_INKLING2 && v->image_size > 0) {
        int s = (v->image_size / align) * align;
        if (s < align) s = align;
        if (dst_w) *dst_w = s;
        if (dst_h) *dst_h = s;
        if (n_vis_tokens) *n_vis_tokens = (s / align) * (s / align);
        return;
    }
    double min_px = v ? (double)v->min_pixels : 65536.0;
    double max_px = v ? (double)v->max_pixels : 16777216.0;
    int max_dim = (v && v->max_dim > 0) ? v->max_dim : 0;
    double w = (double)(src_w > 0 ? src_w : align);
    double h = (double)(src_h > 0 ? src_h : align);
    double px = w * h;
    if (px < min_px) {
        double s = sqrt(min_px / px);
        w *= s; h *= s;
    } else if (px > max_px) {
        double s = sqrt(max_px / px);
        w *= s; h *= s;
    }
    if (max_dim > 0 && (w > max_dim || h > max_dim)) {
        double s = (double)max_dim / (w > h ? w : h);
        w *= s; h *= s;
    }
    int rw = (int)llround(w / align) * align;
    int rh = (int)llround(h / align) * align;
    if (rw < align) rw = align;
    if (rh < align) rh = align;
    if ((double)rw * (double)rh > max_px || (max_dim > 0 && (rw > max_dim || rh > max_dim))) {
        rw = ((int)(w / align)) * align;
        rh = ((int)(h / align)) * align;
        if (rw < align) rw = align;
        if (rh < align) rh = align;
    }
    if (dst_w) *dst_w = rw;
    if (dst_h) *dst_h = rh;
    if (n_vis_tokens) *n_vis_tokens = (rw / align) * (rh / align);
}

/* ---------- Preprocessing: Bicubic Resize & Normalize ---------- */

/* Qwen's RGB processor uses the Catmull–Rom bicubic kernel and antialiases
 * downsampling. Round and clamp to 8 bits after each separable pass. */
static double qwen_cubic_weight(double distance) {
    const double x = fabs(distance);
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

static int resize_qwen_axis(const uint8_t *src, uint8_t *dst, int width, int height,
                            int target, int vertical) {
    const int length = vertical ? height : width;
    const int lines = vertical ? width : height;
    const size_t step = vertical ? (size_t)width * 3 : 3;
    const size_t src_stride = vertical ? 3 : (size_t)width * 3;
    const size_t dst_stride = vertical ? 3 : (size_t)target * 3;
    const double scale = (double)length / target;
    const double filter_scale = fmax(1.0, scale);
    const double support = 2.0 * filter_scale;
    const double inv_filter_scale = 1.0 / filter_scale;
    /* Fixed-point coefficients match the RGB resampling reference. */
    const int32_t unit = 1 << 22;
    double *weights = malloc((size_t)length * sizeof(*weights));
    int32_t *coeffs = malloc((size_t)length * sizeof(*coeffs));
    if (!weights || !coeffs) {
        free(weights);
        free(coeffs);
        return -1;
    }
    for (int pos = 0; pos < target; pos++) {
        const double center = (pos + 0.5) * scale;
        const int lo = (int)fmax(0, center - support + 0.5);
        const int hi = (int)fmin(length, center + support + 0.5);
        double total = 0.0;
        for (int i = lo; i < hi; i++) {
            weights[i] = qwen_cubic_weight((i + 0.5 - center) * inv_filter_scale);
            total += weights[i];
        }
        for (int i = lo; i < hi; i++)
            coeffs[i] = (int32_t)lround((weights[i] / total) * unit);
        for (int line = 0; line < lines; line++) {
            const uint8_t *pixel = src + (size_t)line * src_stride + (size_t)lo * step;
            uint8_t *out = dst + (size_t)line * dst_stride + (size_t)pos * step;
            int64_t sum[3] = {unit / 2, unit / 2, unit / 2};
            for (int i = lo; i < hi; i++) {
                const uint8_t *sample = pixel + (size_t)(i - lo) * step;
                for (int c = 0; c < 3; c++) sum[c] += (int64_t)sample[c] * coeffs[i];
            }
            for (int c = 0; c < 3; c++) {
                int value = (int)(sum[c] / unit);
                out[c] = (uint8_t)(value < 0 ? 0 : (value > 255 ? 255 : value));
            }
        }
    }
    free(weights);
    free(coeffs);
    return 0;
}

int xellm_image_resize_bicubic(const xellm_image *src, int dw, int dh, xellm_image *out) {
    if (!src || !src->rgb || src->width <= 0 || src->height <= 0 || dw <= 0 || dh <= 0 || !out)
        return -1;
    const int sw = src->width, sh = src->height;
    uint8_t *rgb = malloc((size_t)dw * dh * 3);
    if (!rgb) return -1;
    uint8_t *tmp = NULL;
    const uint8_t *pixels = src->rgb;
    if (dw != sw) {
        tmp = dh != sh ? malloc((size_t)dw * sh * 3) : rgb;
        if (!tmp || resize_qwen_axis(pixels, tmp, sw, sh, dw, 0)) goto failed;
        pixels = tmp;
    }
    if (dh != sh) {
        if (resize_qwen_axis(pixels, rgb, dw, sh, dh, 1)) goto failed;
    } else if (dw == sw) {
        memcpy(rgb, src->rgb, (size_t)dw * dh * 3);
    }
    if (tmp != rgb) free(tmp);
    *out = (xellm_image){ .width = dw, .height = dh, .rgb = rgb };
    return 0;

failed:
    if (tmp != rgb) free(tmp);
    free(rgb);
    return -1;
}

static float *preprocess_qwen(const xellm_vision *v, const xellm_image *img, int dw, int dh) {
    xellm_image resized = {0};
    if (xellm_image_resize_bicubic(img, dw, dh, &resized)) return NULL;
    const size_t n = (size_t)dw * dh * 3;
    float *rgb = malloc(n * sizeof(*rgb));
    if (rgb) {
        for (size_t i = 0; i < n; i++) {
            const int c = i % 3;
            rgb[i] = ((float)resized.rgb[i] * (1.0f / 255.0f) - v->mean[c]) / v->std[c];
        }
    }
    xellm_image_free(&resized);
    return rgb;
}

static float bicubic_w(float x) {
    const float a = -0.75f;
    x = fabsf(x);
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f)  return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

static float *preprocess_bicubic(const xellm_vision *v, const xellm_image *img, int dw, int dh) {
    const int sw = img->width, sh = img->height;
    float *tmp = malloc((size_t)sh * dw * 3 * sizeof(float));
    float *dst = malloc((size_t)dh * dw * 3 * sizeof(float));
    if (!tmp || !dst) { free(tmp); free(dst); return NULL; }

    /* Horizontal pass */
    const float sx_scale = (float)sw / (float)dw;
    for (int x = 0; x < dw; x++) {
        float fx = ((float)x + 0.5f) * sx_scale - 0.5f;
        int ix = (int)floorf(fx);
        float t = fx - (float)ix;
        float w[4];
        int xs[4];
        for (int k = 0; k < 4; k++) {
            w[k] = bicubic_w(t - (float)(k - 1));
            int c = ix + (k - 1);
            xs[k] = c < 0 ? 0 : (c >= sw ? sw - 1 : c);
        }
        for (int y = 0; y < sh; y++) {
            const uint8_t *row = img->rgb + (size_t)y * sw * 3;
            float *out = tmp + ((size_t)y * dw + x) * 3;
            for (int ch = 0; ch < 3; ch++) {
                out[ch] = row[xs[0] * 3 + ch] * w[0] + row[xs[1] * 3 + ch] * w[1] +
                          row[xs[2] * 3 + ch] * w[2] + row[xs[3] * 3 + ch] * w[3];
            }
        }
    }

    /* Vertical pass + clamp + normalize */
    const float sy_scale = (float)sh / (float)dh;
    for (int y = 0; y < dh; y++) {
        float fy = ((float)y + 0.5f) * sy_scale - 0.5f;
        int iy = (int)floorf(fy);
        float t = fy - (float)iy;
        float w[4];
        int ys[4];
        for (int k = 0; k < 4; k++) {
            w[k] = bicubic_w(t - (float)(k - 1));
            int r = iy + (k - 1);
            ys[k] = r < 0 ? 0 : (r >= sh ? sh - 1 : r);
        }
        for (int x = 0; x < dw; x++) {
            float *out = dst + ((size_t)y * dw + x) * 3;
            for (int ch = 0; ch < 3; ch++) {
                float val = tmp[((size_t)ys[0] * dw + x) * 3 + ch] * w[0] +
                            tmp[((size_t)ys[1] * dw + x) * 3 + ch] * w[1] +
                            tmp[((size_t)ys[2] * dw + x) * 3 + ch] * w[2] +
                            tmp[((size_t)ys[3] * dw + x) * 3 + ch] * w[3];
                val /= 255.0f;
                if (val < 0.0f) val = 0.0f;
                if (val > 1.0f) val = 1.0f;
                out[ch] = (val - v->mean[ch]) / v->std[ch];
            }
        }
    }
    free(tmp);
    return dst;
}

float *xellm_vis_preprocess(const xellm_vision *v, const xellm_image *img, int dw, int dh) {
    return (v->arch == VIS_ARCH_QWEN3VL || v->arch == VIS_ARCH_GEMMA4)
        ? preprocess_qwen(v, img, dw, dh)
        : preprocess_bicubic(v, img, dw, dh);
}
