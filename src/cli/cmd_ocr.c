#define _GNU_SOURCE
#include "cli_commands.h"
#include "tok.h"
#include "ocr_output.h"
#include "sbuf.h"
#include "vision.h"
#include <errno.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int ocr_terminal(int fd, const xellm_cli_opts *o) {
    const char *term = getenv("TERM");
    return !o->raw && isatty(fd) && (!term || strcmp(term, "dumb"));
}

static void ocr_projector_progress(void *opaque, int step, int total) {
    char lbl[48];
    snprintf(lbl, sizeof lbl, "projector %d/%d", step, total);
    chat_load_bar_update_ex(opaque, 66.0, 6.0, step, total, lbl);
}

static void ocr_vision_progress(void *opaque, int step, int total) {
    chat_load_bar_update_ex(opaque, 72, 18, step, total, "encoding image");
}

static int ocr_session_pos(const void *session) {
    return xellm_session_pos(session);
}

int cmd_ocr(xellm_model *m, const xellm_cli_opts *o, chat_load_bar *progress) {
    if (m->cfg.arch != ARCH_QWEN35 || !m->cfg.mrope_sections[0] ||
        o->n_images != 1 || o->ids || (o->has_n && o->n_predict < 1)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: OCR requires a Qwen3.5 vision model, one --image, and a positive output limit\n");
        return 2;
    }

    chat_load_bar_update(progress, 66, "loading projector");
    char mm_buf[1024];
    const char *mm = resolve_mmproj(o, mm_buf, sizeof mm_buf);
    xellm_vision *vision = mm ? xellm_vision_open_qwen_ex(mm, o->threads, ocr_projector_progress, progress) : NULL;
    xellm_image image = {0};
    xellm_tok *tok = NULL;
    xellm_engine *engine = NULL;
    xellm_session *session = NULL;
    float *embd = NULL, *logits = NULL;
    char *suffix = NULL, *stem = NULL, *output_md = NULL;
    xellm_sbuf markdown = {0};
    xellm_ocr_stream live = { .image = &image };
    int streaming = 0;
    const int tty = ocr_terminal(STDOUT_FILENO, o);
    int32_t *tail = NULL;
    int result = 1;
    if (!vision || xellm_vision_proj_dim(vision) != m->cfg.n_embd) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: OCR requires a matching Qwen vision projector (--mmproj)\n");
        goto done;
    }
    if (o->ocr_dir || o->ocr_output_md) {
        const char *input = o->images[0];
        const char *base = strrchr(input, '/');
        base = base ? base + 1 : input;
        const char *dot = strrchr(base, '.');
        const char *end = dot && dot != base ? dot : base + strlen(base);
        if (end == base || !strcmp(base, ".") || !strcmp(base, "..")) {
            chat_load_bar_clear(progress);
            fprintf(stderr, "error: cannot derive an OCR output path from the image filename\n");
            goto done;
        }
        if (o->ocr_dir) {
            stem = strndup(base, (size_t)(end - base));
            if (!stem) {
                fprintf(stderr, "error: cannot allocate OCR output path\n");
                goto done;
            }
            if (access(stem, F_OK) == 0) {
                chat_load_bar_clear(progress);
                fprintf(stderr, "error: OCR output directory '%s' already exists\n", stem);
                goto done;
            }
        }
        if (o->ocr_output_md) {
            const size_t len = (size_t)(end - input);
            output_md = malloc(len + sizeof ".md");
            if (!output_md) {
                fprintf(stderr, "error: cannot allocate OCR output path\n");
                goto done;
            }
            memcpy(output_md, input, len);
            memcpy(output_md + len, ".md", sizeof ".md");
            struct stat st;
            if (lstat(output_md, &st) == 0) {
                chat_load_bar_clear(progress);
                fprintf(stderr, "error: OCR output file '%s' already exists\n", output_md);
                goto done;
            }
        }
    }
    if (xellm_image_load_file(o->images[0], &image)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot load image '%s'\n", o->images[0]);
        goto done;
    }
    xellm_vision_set_max_size(vision, o->has_image_max_size ? o->image_max_size : 2048);
    xellm_vision_set_abort(vision, &g_stop);
    if (progress->enabled) xellm_vision_set_progress(vision, ocr_vision_progress, progress);

    const char *instruction = o->prompt ? o->prompt : "grounding";
    const char *assistant = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    size_t suffix_size = strlen(instruction) + strlen(assistant) + 1;
    suffix = malloc(suffix_size);
    tail = malloc(suffix_size * sizeof *tail);
    tok = xellm_tok_new(&m->gguf);
    if (!suffix || !tail || !tok) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot initialize OCR prompt\n");
        goto done;
    }
    snprintf(suffix, suffix_size, "%s%s", instruction, assistant);
    int32_t prefix[32], vision_end;
    int np = xellm_tok_encode(tok, "<|im_start|>user\n<|vision_start|>", -1, 1, prefix, 32);
    int ns = xellm_tok_encode(tok, suffix, -1, 1, tail, (int)suffix_size);
    if (np < 1 || ns < 1 || xellm_tok_encode(tok, "<|vision_end|>", -1, 1, &vision_end, 1) != 1) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot tokenize OCR prompt\n");
        goto done;
    }
    int ctx = o->ctx > 0 ? o->ctx : 18000;
    int max_tokens = o->has_n ? o->n_predict : 4096;
    int nv = 0, width, height;
    xellm_vision_target_size(vision, image.width, image.height, NULL, NULL, &nv);
    if ((int64_t)np + nv + 1 + ns + max_tokens > ctx) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: --ctx %d is too small for the OCR prompt and output limit\n", ctx);
        goto done;
    }
    if (xellm_vision_encode(vision, &image, &embd, &nv, &width, &height)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot encode OCR image\n");
        goto done;
    }
    chat_load_bar_update(progress, 91, "preparing decoder");
    engine = opts_create_engine(m, o);
    if (engine) {
        session = xellm_session_new(engine, ctx);
    }
    logits = malloc((size_t)m->cfg.n_vocab * sizeof(float));
    if (!session || !logits) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: cannot allocate OCR session\n");
        goto done;
    }
    xellm_session_set_abort(session, &g_stop);
    chat_load_bar_update(progress, 94, "prefill");
    double prefill_start = cli_now();
    if (xellm_forward(session, prefix, np, NULL) ||
        xellm_forward_qwen_image(session, embd, width, height) ||
        xellm_forward(session, &vision_end, 1, NULL) ||
        xellm_forward(session, tail, ns, logits)) {
        chat_load_bar_clear(progress);
        fprintf(stderr, "error: OCR prefill failed\n");
        goto done;
    }

    double gen_start = cli_now();
    chat_load_bar_update(progress, 100, "ready");
    chat_load_bar_clear(progress);
    if (tty) {
        int prefill_tokens = xellm_session_pos(session);
        streamer_init(&live.renderer, stdout, 1, 0, 0, prefill_tokens,
                      prefill_tokens / (gen_start - prefill_start), ctx, ocr_session_pos, session, gen_start);
        live.renderer.title = "xellm ocr";
        live.renderer.preserve_math = 1;
        streaming = 1;
    }

    xellm_sampler sampler;
    xellm_sampler_init(&sampler, o->has_temp ? o->temp : 0.0f, 0, 1.0f, 0.0f, 1.0f, 0, o->seed);
    for (int i = 0; i < max_tokens && !g_stop; i++) {
        int32_t id = xellm_sample(&sampler, logits, m->cfg.n_vocab);
        if (xellm_tok_is_eos(tok, id)) break;
        char piece[256];
        int len = xellm_tok_decode(tok, id, 0, piece, sizeof piece);
        if (len > 0 && (stem || output_md || !tty) && xellm_sbuf_append(&markdown, piece, (size_t)len)) {
            chat_load_bar_clear(progress);
            fprintf(stderr, "error: cannot buffer OCR output\n");
            goto done;
        }
        if (streaming && len > 0) {
            if (xellm_ocr_stream_write(&live, piece, len)) {
                xellm_ocr_stream_finish(&live);
                streaming = 0;
                fprintf(stderr, "error: cannot render OCR output\n");
                goto done;
            }
            if (cli_now() - live.renderer.t_last_stat >= 0.10) {
                streamer_draw_footer(&live.renderer, i + 1);
                fflush(stdout);
            }
        }
        if (i + 1 < max_tokens && xellm_forward(session, &id, 1, logits)) {
            if (streaming) {
                xellm_ocr_stream_finish(&live);
                streaming = 0;
            }
            fprintf(stderr, "error: OCR decode failed\n");
            goto done;
        }
    }
    if (streaming) {
        xellm_ocr_stream_finish(&live);
        streaming = 0;
    }
    const char *text = markdown.data ? markdown.data : "";
    if ((stem || !tty) && xellm_ocr_write(text, &image, stem)) {
        fprintf(stderr, "error: cannot write OCR output\n");
        goto done;
    }
    if (output_md && xellm_ocr_write_file(text, &image, output_md)) {
        fprintf(stderr, "error: cannot write OCR output '%s': %s\n", output_md, strerror(errno));
        goto done;
    }
    if (output_md) fprintf(stderr, "OCR output: %s\n", output_md);
    result = 0;
done:
    chat_load_bar_clear(progress);
    xellm_sbuf_free(&markdown);
    free(stem);
    free(output_md);
    free(logits);
    xellm_session_free(session);
    xellm_engine_free(engine);
    free(tail);
    free(suffix);
    xellm_tok_free(tok);
    free(embd);
    xellm_image_free(&image);
    xellm_vision_close(vision);
    return result;
}
