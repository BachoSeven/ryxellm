#include "check.h"
#include "../src/vision.h"
#include "../src/engine.h"
#include "../src/model.h"
#include "../src/synth.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    /* 1. PPM P6 / PGM P5 / Base64 data URL decoding */
    {
        uint8_t ppm[16 + 2 * 2 * 3];
        memcpy(ppm, "P6\n2 2\n255\n", 11);
        for (int i = 0; i < 12; i++) ppm[11 + i] = (uint8_t)(i * 20);
        lfm_image im = { 0 };
        CHECK(lfm_image_load_mem(ppm, 11 + 12, &im) == 0);
        CHECK(im.width == 2 && im.height == 2);
        CHECK(im.rgb[0] == 0 && im.rgb[11] == 220);
        lfm_image_free(&im);

        uint8_t pgm[16 + 4];
        memcpy(pgm, "P5\n2 2\n255\n", 11);
        pgm[11] = 10; pgm[12] = 20; pgm[13] = 30; pgm[14] = 40;
        CHECK(lfm_image_load_mem(pgm, 15, &im) == 0);
        CHECK(im.width == 2 && im.height == 2);
        CHECK(im.rgb[0] == 10 && im.rgb[1] == 10 && im.rgb[2] == 10 && im.rgb[9] == 40);
        lfm_image_free(&im);

        /* "P6\n1 1\n255\n\x01\x02\x03" -> base64 "UDYKMSAxCjI1NQoBAgM=" */
        CHECK(lfm_image_load_data_url("data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQoBAgM=", &im) == 0);
        CHECK(im.width == 1 && im.height == 1);
        CHECK(im.rgb[0] == 1 && im.rgb[1] == 2 && im.rgb[2] == 3);
        lfm_image_free(&im);
    }

    /* 2. Dynamic resolution & 32-px alignment */
    {
        int dw = 0, dh = 0, nv = 0;
        lfm_vision_target_size(NULL, 512, 512, &dw, &dh, &nv);
        CHECK(dw == 512 && dh == 512 && nv == 256);

        lfm_vision_target_size(NULL, 64, 64, &dw, &dh, &nv);
        CHECK(dw == 256 && dh == 256 && nv == 64); /* upscaled to min_pixels = 65536 */

        lfm_vision_target_size(NULL, 1000, 500, &dw, &dh, &nv);
        CHECK((dw % 32) == 0 && (dh % 32) == 0 && nv == (dw / 32) * (dh / 32));
    }

    /* 3. lfm_forward_embd parity with lfm_forward + checkpoint rewind */
    {
        const char *spath = "build/test-vision-synth.gguf";
        synth_spec sp = synth_spec_tiny();
        lfm_model m; char err[128] = { 0 };
        CHECK(synth_write(spath, &sp, err, sizeof err) == 0);
        CHECK(lfm_model_open(&m, spath, err, sizeof err) == 0);
        lfm_engine *e = lfm_engine_new(&m, 2, 32, 0);
        lfm_engine_set_gpu(e, 0);
        lfm_session *s1 = lfm_session_new(e, 64);
        lfm_session *s2 = lfm_session_new(e, 64);
        const int E = m.cfg.n_embd, V = m.cfg.n_vocab;
        float *lg1 = malloc((size_t)V * sizeof(float));
        float *lg2 = malloc((size_t)V * sizeof(float));
        int32_t toks[4] = { 1, 5, 10, 20 };

        CHECK(lfm_forward(s1, toks, 4, lg1) == 0);

        float *embd = malloc(2 * (size_t)E * sizeof(float));
        for (int i = 0; i < 2; i++)
            dequant_row_q6_K((const block_q6_K *)m.embd + (size_t)toks[1 + i] * (E / 256), embd + (size_t)i * E, E);

        CHECK(lfm_forward(s2, toks, 1, NULL) == 0);
        lfm_ckpt *ck = lfm_ckpt_save(s2);
        CHECK(ck != NULL);
        CHECK(lfm_forward_embd(s2, embd, 2, NULL) == 0);
        CHECK(lfm_forward(s2, toks + 3, 1, lg2) == 0);

        float max_diff = 0.0f;
        for (int i = 0; i < V; i++) {
            float d = fabsf(lg1[i] - lg2[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK_MSG(max_diff < 1e-3f, "max_diff=%g", max_diff);

        /* Verify checkpoint restore across multimodal forward */
        CHECK(lfm_ckpt_restore(s2, ck) == 0);
        CHECK(lfm_session_pos(s2) == 1);
        lfm_ckpt_free(ck);

        free(embd); free(lg1); free(lg2);
        lfm_session_free(s1); lfm_session_free(s2);
        lfm_engine_free(e); lfm_model_close(&m);
        remove(spath);
    }

    /* 4. Real mmproj GGUF smoke test if present */
    {
        char mm_path[1024] = { 0 };
        if (lfm_vision_find_mmproj("models/liquidai-lfm3-vl-2b-gguf/LFM3-VL-2B-QAD-Q4_0.gguf", mm_path, sizeof mm_path) == 0) {
            lfm_vision *vis = lfm_vision_open(mm_path, 4);
            CHECK(vis != NULL);
            if (vis) {
                CHECK(lfm_vision_proj_dim(vis) == 2048);
                lfm_image im = { .width = 128, .height = 128, .rgb = calloc(128 * 128 * 3, 1) };
                for (int i = 0; i < 128 * 128 * 3; i++) im.rgb[i] = (uint8_t)(i & 255);
                float *embd = NULL; int nv = 0, gw = 0, gh = 0;
                CHECK(lfm_vision_encode(vis, &im, &embd, &nv, &gw, &gh) == 0);
                CHECK(nv == 64 && gw == 8 && gh == 8 && embd != NULL);
                double sum_sq = 0.0;
                for (int i = 0; i < nv * 2048; i++) {
                    CHECK(isfinite(embd[i]));
                    sum_sq += (double)embd[i] * embd[i];
                }
                CHECK(sum_sq > 1.0);
                free(embd); free(im.rgb);
                lfm_vision_close(vis);
            }
        }
    }

    /* 1x1 red RGB PNG decoded via stb_image */
    {
        static const uint8_t png1x1[] = {
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
            0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
            0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53, 0xde,
            0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54,
            0x08, 0xd7, 0x63, 0xf8, 0xcf, 0xc0, 0x00, 0x00,
            0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d, 0xb0,
            0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44,
            0xae, 0x42, 0x60, 0x82
        };
        lfm_image pim = { 0 };
        CHECK(lfm_image_load_mem(png1x1, sizeof png1x1, &pim) == 0);
        CHECK(pim.width == 1 && pim.height == 1 && pim.rgb != NULL);
        CHECK(pim.rgb[0] == 255 && pim.rgb[1] == 0 && pim.rgb[2] == 0);
        lfm_image_free(&pim);
    }

    /* Pillow RGB bicubic fixtures for two-pass and single-axis resizing. */
    {
        static const uint8_t down[] = {
            77, 111, 152, 141, 105, 149, 122, 162, 131, 110, 147, 98,
            161, 136, 137, 133, 113, 121, 120, 113, 141, 101, 144, 124,
            93, 127, 98, 148, 112, 93, 129, 169, 140, 126, 163, 114,
        };
        static const uint8_t vertical[] = {
            23, 60, 105, 142, 179, 216, 139, 45, 90, 127, 164, 201,
            124, 161, 67, 112, 149, 186, 109, 146, 33, 142, 179, 152,
            189, 78, 115, 88, 164, 137, 174, 63, 100, 73, 110, 186,
            159, 196, 85, 58, 95, 152, 91, 128, 51, 88, 125, 162,
            207, 113, 36, 73, 110, 147, 192, 229, 135, 58, 95, 132,
            177, 214, 101,
        };
        uint8_t pixels[7 * 5 * 3];
        for (size_t i = 0; i < sizeof pixels; i++)
            pixels[i] = (uint8_t)(i * 37 + i / 7 * 19);
        const lfm_image src = { .width = 7, .height = 5, .rgb = pixels };
        lfm_image resized = {0};
        CHECK(lfm_image_resize_bicubic(&src, 4, 3, &resized) == 0);
        CHECK(resized.rgb && resized.width == 4 && resized.height == 3 &&
              !memcmp(resized.rgb, down, sizeof down));
        lfm_image_free(&resized);
        CHECK(lfm_image_resize_bicubic(&src, 7, 3, &resized) == 0);
        CHECK(resized.rgb && resized.width == 7 && resized.height == 3 &&
              !memcmp(resized.rgb, vertical, sizeof vertical));
        lfm_image_free(&resized);
    }

    DONE("test_vision");
}
