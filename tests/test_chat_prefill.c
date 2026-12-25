/* End-to-end regression tests for chat prefill progress ([vis] & [pp] unification and monotonicity). */
#define _GNU_SOURCE
#include "chat_worker_int.h"
#include "synth.h"
#include "check.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void w32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wstr(FILE *f, const char *s) { w64(f, strlen(s)); fwrite(s, 1, strlen(s), f); }

static void write_chat_tok_gguf(const char *path) {
    uint16_t b2u[256];
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int ok = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        b2u[b] = ok ? (uint16_t)b : (uint16_t)(256 + n++);
    }
    const char *extra[] = {
        "<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
        "<|message_user|>", "<|message_model|>", "<|content_image|>", "<|content_text|>",
        "<|end_message|>", "<think>", "</think>"
    };
    const int n_extra = (int)(sizeof extra / sizeof *extra);
    const int n_tok = 256 + n_extra;

    FILE *f = fopen(path, "wb");
    CHECK(f != NULL);
    fwrite("GGUF", 1, 4, f); w32(f, 3); w64(f, 0); w64(f, 6);
    wstr(f, "tokenizer.ggml.pre"); w32(f, GV_STR); wstr(f, "lfm2");
    wstr(f, "tokenizer.ggml.bos_token_id"); w32(f, GV_U32); w32(f, 256);
    wstr(f, "tokenizer.ggml.eos_token_id"); w32(f, GV_U32); w32(f, 258);
    wstr(f, "tokenizer.ggml.tokens"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, (uint64_t)n_tok);
    for (int b = 0; b < 256; b++) {
        char u[4] = { 0 };
        uint16_t cp = b2u[b];
        if (cp < 0x80) u[0] = (char)cp;
        else { u[0] = (char)(0xC0 | (cp >> 6)); u[1] = (char)(0x80 | (cp & 0x3F)); }
        wstr(f, u);
    }
    for (int i = 0; i < n_extra; i++) wstr(f, extra[i]);

    wstr(f, "tokenizer.ggml.token_type"); w32(f, GV_ARR); w32(f, GV_I32); w64(f, (uint64_t)n_tok);
    for (int i = 0; i < n_tok; i++) w32(f, i >= 256 ? 3u : 1u);
    wstr(f, "tokenizer.ggml.merges"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, 0);
    char pad[32] = { 0 };
    fwrite(pad, 1, sizeof pad, f);
    fclose(f);
}

typedef struct {
    char name[96];
    int type, n_dims;
    int64_t ne[4];
    uint8_t *data;
    size_t nbytes, offset;
} vis_ten_t;

static void vis_add_f32(vis_ten_t *arr, int *n, const char *name, int nd,
                        int64_t d0, int64_t d1, int64_t d2, float fill) {
    vis_ten_t *t = &arr[(*n)++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->type = GT_F32;
    t->n_dims = nd;
    t->ne[0] = d0; t->ne[1] = d1; t->ne[2] = d2; t->ne[3] = 1;
    size_t elems = (size_t)d0 * (nd > 1 ? (size_t)d1 : 1) * (nd > 2 ? (size_t)d2 : 1);
    t->nbytes = elems * sizeof(float);
    t->data = malloc(t->nbytes);
    CHECK(t->data != NULL);
    float *p = (float *)(void *)t->data;
    for (size_t i = 0; i < elems; i++) p[i] = fill;
}

/* Tiny gemma4uv vision GGUF projecting to proj_dim=256 (matching synth_spec_tiny). */
static void write_synth_vis_g4(const char *path, int proj_dim) {
    const int ps = 16, mps = 48, pdim = 3 * mps * mps, E = 32, pos_len = 16;
    vis_ten_t t[12];
    int nt = 0;
    vis_add_f32(t, &nt, "v.patch_norm.1.weight",      1, pdim, 1, 1, 1.0f);
    vis_add_f32(t, &nt, "v.patch_norm.1.bias",        1, pdim, 1, 1, 0.0f);
    vis_add_f32(t, &nt, "v.patch_embd.weight",        2, pdim, E, 1, 0.01f);
    vis_add_f32(t, &nt, "v.patch_embd.bias",          1, E, 1, 1, 0.0f);
    vis_add_f32(t, &nt, "v.patch_norm.2.weight",      1, E, 1, 1, 1.0f);
    vis_add_f32(t, &nt, "v.patch_norm.2.bias",        1, E, 1, 1, 0.0f);
    vis_add_f32(t, &nt, "v.position_embd.weight",     3, E, pos_len, 2, 0.01f);
    vis_add_f32(t, &nt, "v.patch_norm.3.weight",      1, E, 1, 1, 1.0f);
    vis_add_f32(t, &nt, "v.patch_norm.3.bias",        1, E, 1, 1, 0.0f);
    vis_add_f32(t, &nt, "mm.input_projection.weight", 2, E, proj_dim, 1, 0.02f);

    FILE *f = fopen(path, "wb");
    CHECK(f != NULL);
    fwrite("GGUF", 1, 4, f); w32(f, 3); w64(f, (uint64_t)nt); w64(f, 7);
    wstr(f, "clip.vision.projector_type");    w32(f, GV_STR); wstr(f, "gemma4uv");
    wstr(f, "clip.vision.patch_size");        w32(f, GV_I32); w32(f, (uint32_t)ps);
    wstr(f, "clip.vision.embedding_length");  w32(f, GV_I32); w32(f, (uint32_t)E);
    wstr(f, "clip.vision.projection_dim");    w32(f, GV_I32); w32(f, (uint32_t)proj_dim);
    wstr(f, "clip.vision.block_count");       w32(f, GV_I32); w32(f, 0);
    wstr(f, "clip.vision.attention.head_count"); w32(f, GV_I32); w32(f, 1);
    wstr(f, "clip.vision.feed_forward_length");  w32(f, GV_I32); w32(f, 0);

    size_t off = 0;
    for (int i = 0; i < nt; i++) {
        t[i].offset = off;
        off = (off + t[i].nbytes + 31u) & ~(size_t)31u;
        wstr(f, t[i].name);
        w32(f, (uint32_t)t[i].n_dims);
        for (int d = 0; d < t[i].n_dims; d++) w64(f, (uint64_t)t[i].ne[d]);
        w32(f, (uint32_t)t[i].type);
        w64(f, t[i].offset);
    }
    long cur = ftell(f);
    size_t pad = (32u - ((size_t)cur & 31u)) & 31u;
    for (size_t i = 0; i < pad; i++) fputc(0, f);
    for (int i = 0; i < nt; i++) {
        fwrite(t[i].data, 1, t[i].nbytes, f);
        size_t tpad = (32u - (t[i].nbytes & 31u)) & 31u;
        for (size_t j = 0; j < tpad; j++) fputc(0, f);
        free(t[i].data);
    }
    fclose(f);
}

static void write_test_ppm(const char *path, int w, int h) {
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL);
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            uint8_t rgb[3] = { (uint8_t)(x & 255), (uint8_t)(y & 255), (uint8_t)((x + y) & 255) };
            fwrite(rgb, 1, 3, f);
        }
    fclose(f);
}

static int parse_bar_eighths(const char *buf, const char *tag, int *out_cols) {
    char needle[64];
    snprintf(needle, sizeof needle, "[%s \033[48;5;", tag);
    const char *bs = strstr(buf, needle);
    if (!bs) return -1;
    bs = strchr(bs, 'm');
    if (!bs) return -1;
    bs++;
    const char *be = strstr(bs, "\033[49m");
    if (!be) return -1;
    int score = 0, cols = 0;
    const unsigned char *p = (const unsigned char *)bs;
    const unsigned char *end = (const unsigned char *)be;
    while (p < end) {
        if (*p == ' ') {
            cols++; p++;
        } else if (p + 2 < end && p[0] == 0xe2 && p[1] == 0x96 && p[2] >= 0x81 && p[2] <= 0x88) {
            score += (int)(p[2] - 0x80);
            cols++;
            p += 3;
        } else {
            return -2;
        }
    }
    if (out_cols) *out_cols = cols;
    return score;
}

typedef struct {
    int vis_events, pp_events;
    int vis_first, vis_last, vis_total;
    int pp_first, pp_last, pp_total;
    int pp_zero_events;
    int pp_resets, vis_after_pp, bar_drops;
    int pp_final_score, vis_final_score, bar_cols;
} pp_audit;

static pp_audit audit_progress_queue(chat_event_queue *q, int max_ctx) {
    pp_audit a = { 0 };
    a.vis_first = a.pp_first = -1;

    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    chat_streamer st;
    memset(&st, 0, sizeof st);
    st.out = mem; st.tty = 1; st.cols = 120; st.pp_est_tps = 200.0;

    int prev_vis_step = -1, prev_vis_score = -1;
    int prev_pp_cur = -1, prev_pp_off = -1, prev_pp_score = -1;
    double pp_t0 = -1.0;

    chat_event_node *ev = chat_ev_q_pop_all(q);
    while (ev) {
        chat_event_node *nxt = ev->next;
        if (ev->type == CEV_PP_PROGRESS) {
            rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
            streamer_draw_pp_progress_ex(&st, ev->arg0, ev->arg1, ev->fval0,
                                         ev->ctx_pos, max_ctx,
                                         ev->chunk_off, ev->chunk_n,
                                         ev->cur_layer, ev->n_layers, ev->chunk_t0);
            fflush(mem); buf[sz] = 0;
            int cols = 0;
            if (ev->n_layers < 0) {
                if (a.pp_events > 0) a.vis_after_pp++;
                int sc = parse_bar_eighths(buf, "vis", &cols);
                CHECK(cols == 30 && sc >= 0);
                if (a.vis_events == 0) { a.vis_first = ev->arg0; a.vis_total = ev->arg1; }
                else {
                    if (ev->arg1 != a.vis_total || ev->arg0 < prev_vis_step) a.pp_resets++;
                    if (sc < prev_vis_score) a.bar_drops++;
                }
                a.vis_last = ev->arg0;
                a.vis_final_score = sc;
                prev_vis_step = ev->arg0;
                prev_vis_score = sc;
                a.vis_events++;
            } else {
                int sc = parse_bar_eighths(buf, "pp", &cols);
                CHECK(cols == 30 && sc >= 0);
                a.bar_cols = cols;
                if (ev->arg0 == 0 && ev->cur_layer == 0) a.pp_zero_events++;
                if (a.pp_events == 0) {
                    a.pp_first = ev->arg0;
                    a.pp_total = ev->arg1;
                    pp_t0 = ev->fval0;
                } else {
                    if (ev->arg1 != a.pp_total || fabs(ev->fval0 - pp_t0) > 1e-6 ||
                        ev->arg0 < prev_pp_cur || ev->chunk_off < prev_pp_off) {
                        a.pp_resets++;
                    }
                    if (sc < prev_pp_score) a.bar_drops++;
                }
                a.pp_last = ev->arg0;
                a.pp_final_score = sc;
                prev_pp_cur = ev->arg0;
                prev_pp_off = ev->chunk_off;
                prev_pp_score = sc;
                a.pp_events++;
            }
        }
        chat_ev_node_free(ev);
        ev = nxt;
    }
    fclose(mem);
    free(buf);
    return a;
}

int main(void) {
    const char *mpath = "build/test-chat-prefill-model.gguf";
    const char *tpath = "build/test-chat-prefill-tok.gguf";
    const char *vpath = "build/test-chat-prefill-vis.gguf";
    const char *ipath1 = "build/test-chat-prefill-img1.ppm";
    const char *ipath2 = "build/test-chat-prefill-img2.ppm";
    const char *q4path = "build/test-chat-prefill-q4.gguf";

    char err[256] = { 0 };
    synth_spec sp = synth_spec_tiny();
    CHECK(synth_write(mpath, &sp, err, sizeof err) == 0);
    write_chat_tok_gguf(tpath);
    write_synth_vis_g4(vpath, sp.n_embd);
    write_test_ppm(ipath1, 96, 96);   /* 2x2 grid -> 4 vision tokens */
    write_test_ppm(ipath2, 192, 192); /* 4x4 grid -> 16 vision tokens (> max_batch=4!) */

    xellm_model m;
    CHECK(xellm_model_open(&m, mpath, err, sizeof err) == 0);
    gguf_file tg;
    CHECK(gguf_open(&tg, tpath, err, sizeof err) == 0);
    xellm_tok *tk = xellm_tok_new(&tg);
    CHECK(tk != NULL);
    xellm_vision *vis = xellm_vision_open(vpath, 2);
    CHECK(vis != NULL);

    xellm_engine *e = xellm_engine_new(&m, 2, 4, 0); /* fixed max_batch=4 to stress multi-chunk & sub-chunking */
    CHECK(e != NULL);
    xellm_engine_set_gpu(e, 0);
    xellm_session *s = xellm_session_new(e, 256);
    CHECK(s != NULL);

    float *logits = malloc((size_t)m.cfg.n_vocab * sizeof(float));
    CHECK(logits != NULL);
    xellm_sampler samp;
    xellm_sampler_init(&samp, 0.0f, 1, 1.0f, 0.0f, 1.0f, 0, 1);

    chat_state cs;
    memset(&cs, 0, sizeof cs);
    cs.model = &m; cs.engine = e; cs.pp_speed_scale = 1.0;

    volatile sig_atomic_t abort_flag = 0;
    chat_event_queue evq;
    chat_ev_q_init(&evq, -1);

    /* 1. Multi-chunk text prefill (12 tokens, batch=4 -> 3 chunks): single 0/12 start, strictly monotonic. */
    {
        xellm_session_reset(s);
        chat_turn_worker_args w = {
            .model = &m, .session = s, .tok = tk, .sampler = &samp, .logits = logits,
            .state = &cs, .tty = 1, .abort_flag = &abort_flag, .ev_queue = &evq,
        };
        int32_t ids[12] = { 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76 };
        CHECK(chat_prefill_ids(&w, ids, 12, logits, 1) == 0);
        CHECK(xellm_session_pos(s) == 12);

        pp_audit a = audit_progress_queue(&evq, 256);
        CHECK_MSG(a.vis_events == 0 && a.pp_events > 3, "vis=%d pp=%d", a.vis_events, a.pp_events);
        CHECK_MSG(a.pp_zero_events == 1, "expected 1 initial 0/N event, got %d", a.pp_zero_events);
        CHECK(a.pp_first == 0 && a.pp_last == 12 && a.pp_total == 12);
        CHECK_MSG(a.pp_resets == 0 && a.bar_drops == 0, "resets=%d drops=%d", a.pp_resets, a.bar_drops);
        CHECK(a.pp_final_score == a.bar_cols * 8);
    }

    /* 2. Single staged image + text prompt: [vis] 0->100%, then ONE unified [pp] 0->grand_total (NO double raise!). */
    {
        xellm_session_reset(s);
        xellm_chat_fmt fmt;
        xellm_get_chat_fmt(XELLM_CHAT_CHATML, &fmt);
        staged_image staged[16];
        memset(staged, 0, sizeof staged);
        int n_staged = 0;
        char imsg[256] = { 0 };
        CHECK(stage_image_file(vis, ipath1, staged, &n_staged, imsg, sizeof imsg, NULL) == 0);
        CHECK(n_staged == 1);

        chat_turn_worker_args w = {
            .model = &m, .session = s, .tok = tk, .vision = vis, .sampler = &samp, .logits = logits,
            .state = &cs, .fmt = &fmt, .ctx = 256, .think = 0, .tty = 1,
            .line = "Summarize this chart.", .staged_imgs = staged, .n_staged = &n_staged,
            .abort_flag = &abort_flag, .ev_queue = &evq,
        };
        int pos0 = xellm_session_pos(s);
        CHECK(worker_feed_user_prompt_and_open_asst(&w) == 0);
        int delta = xellm_session_pos(s) - pos0;
        CHECK(n_staged == 0);
        CHECK(delta > 10);

        pp_audit a = audit_progress_queue(&evq, 256);
        CHECK_MSG(a.vis_events >= 2 && a.vis_first == 0 && a.vis_last == a.vis_total &&
                  a.vis_final_score == 30 * 8 && a.vis_after_pp == 0,
                  "vis: n=%d first=%d last=%d/%d score=%d after_pp=%d",
                  a.vis_events, a.vis_first, a.vis_last, a.vis_total, a.vis_final_score, a.vis_after_pp);
        CHECK_MSG(a.pp_events >= 4 && a.pp_zero_events == 1 && a.pp_first == 0 &&
                  a.pp_last == delta && a.pp_total == delta &&
                  a.pp_resets == 0 && a.bar_drops == 0 && a.pp_final_score == 30 * 8,
                  "pp: n=%d zeros=%d first=%d last=%d/%d delta=%d resets=%d drops=%d score=%d",
                  a.pp_events, a.pp_zero_events, a.pp_first, a.pp_last, a.pp_total, delta,
                  a.pp_resets, a.bar_drops, a.pp_final_score);
    }

    /* 3. Multi-image (2 staged images, second has nv=16 > max_batch=4 -> forces internal sub-chunking!) + Inkling-2 framing. */
    {
        xellm_session_reset(s);
        xellm_chat_fmt fmt;
        xellm_get_chat_fmt(XELLM_CHAT_INKLING2, &fmt);
        staged_image staged[16];
        memset(staged, 0, sizeof staged);
        int n_staged = 0;
        char imsg[256] = { 0 };
        CHECK(stage_image_file(vis, ipath1, staged, &n_staged, imsg, sizeof imsg, NULL) == 0);
        CHECK(stage_image_file(vis, ipath2, staged, &n_staged, imsg, sizeof imsg, NULL) == 0);
        CHECK(n_staged == 2);

        chat_turn_worker_args w = {
            .model = &m, .session = s, .tok = tk, .vision = vis, .sampler = &samp, .logits = logits,
            .state = &cs, .fmt = &fmt, .ctx = 256, .think = 0, .tty = 1,
            .line = "Compare both images.", .staged_imgs = staged, .n_staged = &n_staged,
            .abort_flag = &abort_flag, .ev_queue = &evq,
        };
        int pos0 = xellm_session_pos(s);
        CHECK(worker_feed_user_prompt_and_open_asst(&w) == 0);
        int delta = xellm_session_pos(s) - pos0;
        CHECK(n_staged == 0);
        CHECK(delta >= 25);

        pp_audit a = audit_progress_queue(&evq, 256);
        CHECK_MSG(a.vis_events >= 4 && a.vis_first == 0 && a.vis_last == a.vis_total &&
                  a.vis_final_score == 30 * 8 && a.vis_after_pp == 0,
                  "multi-vis: n=%d first=%d last=%d/%d score=%d after_pp=%d",
                  a.vis_events, a.vis_first, a.vis_last, a.vis_total, a.vis_final_score, a.vis_after_pp);
        CHECK_MSG(a.pp_events >= 10 && a.pp_zero_events == 1 && a.pp_first == 0 &&
                  a.pp_last == delta && a.pp_total == delta &&
                  a.pp_resets == 0 && a.bar_drops == 0 && a.pp_final_score == 30 * 8,
                  "multi-pp: n=%d zeros=%d first=%d last=%d/%d delta=%d resets=%d drops=%d score=%d",
                  a.pp_events, a.pp_zero_events, a.pp_first, a.pp_last, a.pp_total, delta,
                  a.pp_resets, a.bar_drops, a.pp_final_score);
    }

    /* 4. MoE pp speed estimator sanity (Qwen4 MoE has n_ff == 0, n_expert > 0). */
    {
        CHECK(synth_write_qwen4exp(q4path, 77u, 0, err, sizeof err) == 0);
        xellm_model q4m;
        CHECK(xellm_model_open(&q4m, q4path, err, sizeof err) == 0);
        CHECK(q4m.cfg.n_expert > 0 && q4m.cfg.n_ff_exp > 0);
        xellm_engine *q4e = xellm_engine_new(&q4m, 2, 16, 0);
        CHECK(q4e != NULL);
        xellm_engine_set_gpu(q4e, 0);
        double est = xellm_estimate_pp_tps(&q4m, q4e, 112, 866);
        CHECK_MSG(isfinite(est) && est > 1.0 && est < 20000.0, "qwen4 moe est=%g", est);
        xellm_engine_free(q4e);
        xellm_model_close(&q4m);
    }

    chat_ev_q_destroy(&evq);
    free(cs.tok_hist);
    free(logits);
    xellm_session_free(s);
    xellm_engine_free(e);
    xellm_vision_close(vis);
    xellm_tok_free(tk);
    gguf_close(&tg);
    xellm_model_close(&m);

    remove(mpath); remove(tpath); remove(vpath);
    remove(ipath1); remove(ipath2); remove(q4path);
    DONE("test_chat_prefill");
}
