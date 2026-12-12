#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "cli_opts.h"
#include "chat_fmt.h"
#include "engine.h"
#include "gen_stream.h"
#include "model.h"
#include "quant.h"
#include "sbuf.h"
#include "streamer.h"
#include "tok.h"
#include "tools.h"
#include "memtree.h"
#include "vendor/stb_ds.h"
#include "vision.h"
#include <limits.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <readline/history.h>
#include <readline/readline.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
#include "cmd_bench.h"

int cmd_bench(lfm_model *m, const opts *o) {
    lfm_engine *e = lfm_engine_new_ex(m, o->threads, o->batch, o->pin, o->cpu_list);
    lfm_engine_set_fp16(e, o->fp16);
    lfm_engine_set_act_f16(e, o->act_f16);
    lfm_engine_set_act_f32(e, o->act_f32);
    lfm_engine_set_kv_f16(e, o->kv_f16);
    if (o->gpu >= 0) lfm_engine_set_gpu(e, o->gpu);
    lfm_engine_set_gpu_min_n(e, o->gpu_min_n);
    lfm_engine_set_gpu_head(e, o->gpu_head);
    lfm_engine_set_profile(e, o->profile);
    if (!e) { fprintf(stderr, "engine init failed\n"); return 1; }
    const int V = m->cfg.n_vocab;
    float *lg = malloc(sizeof(float) * (size_t)V);
    int32_t *tok = malloc(sizeof(int32_t) * (size_t)(o->pp > 1 ? o->pp : 1));
    for (int i = 0; i < o->pp; i++) tok[i] = (int32_t)((i * 2654435761u) % (unsigned)V);
    if (o->batch > 0)
        printf("kernel=%s threads=%d batch=%d  (synthetic/real weights; throughput only)\n",
               lfm_engine_kernel(e), lfm_engine_threads(e), lfm_engine_batch(e));
    else
        printf("kernel=%s threads=%d batch=auto(<=%d)  (synthetic/real weights; throughput only)\n",
               lfm_engine_kernel(e), lfm_engine_threads(e), lfm_engine_max_batch(e));
    for (const char *p = o->depth; *p;) {
        char *end; int depth = (int)strtol(p, &end, 10);
        if (end == p) break;
        p = *end == ',' ? end + 1 : end;
        int ctx = depth + o->pp + o->tg + 8;
        lfm_session *s = lfm_session_new(e, ctx);
        if (!s) { fprintf(stderr, "session alloc failed for ctx %d\n", ctx); break; }
        lfm_engine_reset_profile(e);
        double pp[16], tg[16]; int reps = o->reps > 16 ? 16 : o->reps < 1 ? 1 : o->reps;
        for (int r = 0; r < reps; r++) {
            lfm_session_reset(s); lfm_session_fake_fill(s, depth, 7);
            double t0 = now();
            if (o->pp > 0) lfm_forward(s, tok, o->pp, lg);
            double t1 = now();
            int32_t nt = 1;
            for (int i = 0; i < o->tg; i++) { lfm_forward(s, &nt, 1, lg); nt = (nt * 1103515245 + 12345) & 0x7fffffff; nt %= V; }
            double t2 = now();
            pp[r] = o->pp > 0 ? o->pp / (t1 - t0) : 0.0;
            tg[r] = o->tg > 0 ? o->tg / (t2 - t1) : 0.0;
        }
        printf("depth %6d: pp%-4d %8.2f tok/s   tg%-3d %7.2f tok/s   (median of %d)\n", depth, o->pp, median(pp, reps), o->tg, median(tg, reps), reps);
        if (o->profile) lfm_engine_print_profile(e, stdout);
        lfm_session_free(s);
    }
    free(lg); free(tok); lfm_engine_free(e);
    return 0;
}

int cmd_debug_markdown_renderer(double tps, int theme_override) {
    int tty = isatty(STDOUT_FILENO);
    chat_streamer st;
    streamer_init(&st, stdout, tty, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
    if (theme_override >= 0) st.is_light = theme_override;

    const char *sample =
        "# Overview of lfmolith\n\n"
        "This is a demonstration of the streaming **markdown renderer** with *italic emphasis*, "
        "and inline code `lfm_forward(session, tokens, n, logits)`.\n\n"
        "## C Inference Kernel\n\n"
        "```c\n"
        "#include <stdio.h>\n"
        "#include \"engine.h\"\n\n"
        "int main(void) {\n"
        "    printf(\"Fast quantized inference ready!\\n\");\n"
        "    return 0;\n"
        "}\n"
        "```\n\n"
        "And a Python example:\n\n"
        "```python\n"
        "def benchmark(model, tokens=64):\n"
        "    print(f\"Running decode benchmark for {tokens} tokens...\")\n"
        "    return 62.04\n"
        "```\n\n"
        "### Key Capabilities\n\n"
        "* AVX2 and AVX-VNNI quantized matrix multiplication\n"
        "* Automatic light/dark terminal detection via OSC 11 and COLORFGBG\n"
        "* Full-width code block rectangles with right-aligned language badges\n"
        "* Blue background with pure white text for headings\n\n";

    long delay_ns = (tps > 0.1) ? (long)(1e9 / tps) : 3000000;
    size_t slen = strlen(sample);
    for (size_t i = 0; i < slen; ) {
        size_t chunk = 1 + (rand() % 4);
        if (i + chunk > slen) chunk = slen - i;
        while (i + chunk < slen && ((unsigned char)sample[i + chunk] & 0xc0) == 0x80) chunk++;
        streamer_write(&st, sample + i, (int)chunk);
        i += chunk;
        if (tty) {
            fflush(stdout);
            struct timespec ts = { 0, delay_ns };
            nanosleep(&ts, NULL);
        }
    }
    streamer_finish(&st);
    return 0;
}

static void debug_stream_text(chat_streamer *st, const char *text, int chunk_max, long delay_ns) {
    int tty = st->tty;
    size_t len = strlen(text);
    for (size_t i = 0; i < len; ) {
        size_t c = 1 + (rand() % (chunk_max > 1 ? chunk_max : 1));
        if (i + c > len) c = len - i;
        /* Never split a multibyte UTF-8 codepoint across streaming chunks */
        while (i + c < len && ((unsigned char)text[i + c] & 0xc0) == 0x80) c++;
        st->gen++;
        streamer_write(st, text + i, (int)c);
        i += c;
        streamer_draw_footer(st, st->gen);
        if (tty && delay_ns > 0) { struct timespec ts = { 0, delay_ns }; nanosleep(&ts, NULL); }
    }
}

int cmd_debug_tool_renderer(display_mode mode, double tps, int theme_override) {
    int tty = isatty(STDOUT_FILENO);
    chat_streamer st;
    streamer_init(&st, stdout, tty, 1, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
    st.disp_mode = mode;
    if (theme_override >= 0) st.is_light = theme_override;

    if (tps <= 0.1) tps = 25.0;
    long delay_tok = (long)(1e9 / tps);
    long delay_tc = delay_tok / 2;
    if (delay_tc > 40000000) delay_tc = 40000000;
    if (delay_tc < 5000000) delay_tc = 5000000;
    long delay_pp = delay_tok / 2;
    if (delay_pp > 30000000) delay_pp = 30000000;
    if (delay_pp < 5000000) delay_pp = 5000000;

    /* Step 1: Reasoning before first tool call */
    const char *think1 =
        "The user is asking to inspect the streamer implementation and verify tool calling behavior.\n"
        "First, let's explore the repository structure to locate where tool rendering is handled.\n"
        "We have several tools at our disposal:\n"
        "- glob_files: find matching source files across subdirectories\n"
        "- grep_files: search for identifiers and pattern occurrences\n"
        "- read: inspect specific file contents within bounded line ranges\n"
        "Before reading function bodies, let's list the relevant header files in src/.\n"
        "Let's invoke glob_files for pattern 'src/*.h' to discover the available interfaces.\n";
    debug_stream_text(&st, think1, 5, delay_tok);

    /* Step 2: First tool call (glob_files) */
    streamer_on_tool_call_start(&st);
    tool_renderer tr1;
    tool_renderer_init(&tr1, &st);
    tr1.in_flight = 1;

    const char *chunks1[] = {
        "<tool_call>\n<function=glob",
        "_files>\n<parameter=pattern>src/*.h",
        "</parameter>\n</tool_call>"
    };
    char tc_buf1[512] = { 0 };
    for (size_t i = 0; i < sizeof(chunks1) / sizeof(chunks1[0]); i++) {
        strcat(tc_buf1, chunks1[i]);
        if (tty) {
            tool_renderer_update_stream(&tr1, tc_buf1);
            struct timespec ts = { 0, delay_tc };
            nanosleep(&ts, NULL);
        }
    }
    if (!tty) tool_renderer_update_stream(&tr1, tc_buf1);

    const char *res1 =
        "src/engine.h\n"
        "src/gguf.h\n"
        "src/model.h\n"
        "src/ops.h\n"
        "src/pool.h\n"
        "src/quant.h\n"
        "src/streamer.h\n"
        "src/synth.h\n"
        "src/tok.h\n"
        "src/tools.h\n";
    tool_renderer_set_response(&tr1, res1);
    if (tty) { struct timespec ts = { 0, delay_tok }; nanosleep(&ts, NULL); }

    if (tty) {
        for (int p = 1; p <= 3; p++) {
            tool_call_pp_callback(&tr1, p * 32, 96, streamer_now() - 0.05, 0, 4096);
            struct timespec ts = { 0, delay_pp };
            nanosleep(&ts, NULL);
        }
    }
    tool_renderer_finish(&tr1);

    /* Step 3: Reasoning before second tool call */
    streamer_on_tool_call_end(&st, 1, 96, 2150.0);
    const char *think2 =
        "From the header list, src/streamer.h and src/tools.h are the core components.\n"
        "Let's inspect src/streamer.h to see how tool call rendering and display modes are implemented.\n"
        "Specifically, I want to verify:\n"
        "1. The display_mode enumeration (compact, standard, full)\n"
        "2. How tool parameters are extracted and formatted inline\n"
        "3. The progress callback and status line integration\n"
        "Let's read lines 1 through 35 of src/streamer.h to examine the definitions.\n";
    debug_stream_text(&st, think2, 5, delay_tok);

    /* Step 4: Second tool call (read) */
    streamer_on_tool_call_start(&st);
    tool_renderer tr2;
    tool_renderer_init(&tr2, &st);
    tr2.in_flight = 1;

    const char *chunks2[] = {
        "<tool_call>\n<function=read",
        "_file>\n<parameter=path>src/st",
        "reamer.h</parameter>\n<parameter=offset>1</parameter>\n",
        "<parameter=limit>35</parameter>\n</tool_call>"
    };
    char tc_buf2[512] = { 0 };
    for (size_t i = 0; i < sizeof(chunks2) / sizeof(chunks2[0]); i++) {
        strcat(tc_buf2, chunks2[i]);
        if (tty) {
            tool_renderer_update_stream(&tr2, tc_buf2);
            struct timespec ts = { 0, delay_tc };
            nanosleep(&ts, NULL);
        }
    }
    if (!tty) tool_renderer_update_stream(&tr2, tc_buf2);

    const char *res2 =
        "1: /* Minimal streaming markdown renderer and live status line */\n"
        "2: #ifndef LFMX_STREAMER_H\n"
        "3: #define LFMX_STREAMER_H\n"
        "4: #include <stdio.h>\n"
        "5: #include <stdlib.h>\n"
        "6: #include \"tools.h\"\n"
        "7: #include <string.h>\n"
        "8: #include <time.h>\n"
        "9: #include <unistd.h>\n"
        "10: #include <sys/ioctl.h>\n"
        "24: typedef enum {\n"
        "25:     DISPLAY_MODE_STANDARD = 0,\n"
        "26:     DISPLAY_MODE_FULL,\n"
        "27:     DISPLAY_MODE_COMPACT,\n"
        "28:     DISPLAY_MODE_COUNT\n"
        "29: } display_mode;\n"
        "30: \n"
        "31: static inline const char *display_mode_name(display_mode mode);\n"
        "32: static inline int display_mode_parse(const char *str, display_mode *out);\n";
    tool_renderer_set_response(&tr2, res2);
    if (tty) { struct timespec ts = { 0, delay_tok }; nanosleep(&ts, NULL); }

    if (tty) {
        for (int p = 1; p <= 4; p++) {
            tool_call_pp_callback(&tr2, p * 64, 256, streamer_now() - 0.1, 0, 4096);
            struct timespec ts = { 0, delay_pp };
            nanosleep(&ts, NULL);
        }
    }
    tool_renderer_finish(&tr2);

    /* Step 5: Reasoning before third tool call */
    streamer_on_tool_call_end(&st, 1, 256, 1920.4);
    const char *think3 =
        "Now that we see the display_mode definitions and structs, let's search for\n"
        "where tool_param_val_color is implemented and how short parameters are handled.\n"
        "I need to locate the definition of tool_param_val_color and all its call sites.\n"
        "Let's use grep_files with pattern 'tool_param_val_color' in src/.\n"
        "This will confirm whether numbers and strings are styled consistently.\n";
    debug_stream_text(&st, think3, 5, delay_tok);

    /* Step 6: Third tool call (grep_files) */
    streamer_on_tool_call_start(&st);
    tool_renderer tr3;
    tool_renderer_init(&tr3, &st);
    tr3.in_flight = 1;

    const char *chunks3[] = {
        "<tool_call>\n<function=grep",
        "_files>\n<parameter=pattern>tool_param_val_color",
        "</parameter>\n<parameter=path>src",
        "</parameter>\n</tool_call>"
    };
    char tc_buf3[512] = { 0 };
    for (size_t i = 0; i < sizeof(chunks3) / sizeof(chunks3[0]); i++) {
        strcat(tc_buf3, chunks3[i]);
        if (tty) {
            tool_renderer_update_stream(&tr3, tc_buf3);
            struct timespec ts = { 0, delay_tc };
            nanosleep(&ts, NULL);
        }
    }
    if (!tty) tool_renderer_update_stream(&tr3, tc_buf3);

    const char *res3 =
        "src/streamer.h:880: static inline const char *tool_param_val_color(const char *val)\n"
        "src/streamer.h:933:                 tool_param_val_color(val_buf),\n"
        "src/streamer.h:1037:                 tool_param_val_color(val_buf),\n";
    tool_renderer_set_response(&tr3, res3);
    if (tty) { struct timespec ts = { 0, delay_tok }; nanosleep(&ts, NULL); }

    if (tty) {
        for (int p = 1; p <= 3; p++) {
            tool_call_pp_callback(&tr3, p * 42, 128, streamer_now() - 0.1, 0, 4096);
            struct timespec ts = { 0, delay_pp };
            nanosleep(&ts, NULL);
        }
    }
    tool_renderer_finish(&tr3);

    /* Step 7: Reasoning before fourth tool call */
    streamer_on_tool_call_end(&st, 1, 128, 2240.0);
    const char *think4 =
        "The grep results show that tool_param_val_color is defined at line 880 of src/streamer.h\n"
        "and referenced in tool_renderer_render and streamer_render_tool_call.\n"
        "Let's read the implementation around line 880 to verify color codes.\n"
        "Specifically, numbers should use blue escape sequences (\\033[34m).\n"
        "Let's call read on src/streamer.h with line range 878 to 898.\n";
    debug_stream_text(&st, think4, 5, delay_tok);

    /* Step 8: Fourth tool call (read) */
    streamer_on_tool_call_start(&st);
    tool_renderer tr4;
    tool_renderer_init(&tr4, &st);
    tr4.in_flight = 1;

    const char *chunks4[] = {
        "<tool_call>\n<function=read",
        "_file>\n<parameter=path>src/streamer.h",
        "</parameter>\n<parameter=offset>878</parameter>\n",
        "<parameter=limit>21</parameter>\n</tool_call>"
    };
    char tc_buf4[512] = { 0 };
    for (size_t i = 0; i < sizeof(chunks4) / sizeof(chunks4[0]); i++) {
        strcat(tc_buf4, chunks4[i]);
        if (tty) {
            tool_renderer_update_stream(&tr4, tc_buf4);
            struct timespec ts = { 0, delay_tc };
            nanosleep(&ts, NULL);
        }
    }
    if (!tty) tool_renderer_update_stream(&tr4, tc_buf4);

    const char *res4 =
        "878: static inline const char *tool_param_val_color(const char *val) {\n"
        "879:     if (!val || !*val) return \"\\033[0m\";\n"
        "880:     char *end = NULL;\n"
        "881:     (void)strtod(val, &end);\n"
        "882:     if (end && *end == '\\0') return \"\\033[34m\"; /* numbers in blue */\n"
        "883:     return \"\\033[32m\"; /* default strings in green */\n"
        "884: }\n";
    tool_renderer_set_response(&tr4, res4);
    if (tty) { struct timespec ts = { 0, delay_tok }; nanosleep(&ts, NULL); }

    if (tty) {
        for (int p = 1; p <= 3; p++) {
            tool_call_pp_callback(&tr4, p * 40, 120, streamer_now() - 0.05, 0, 4096);
            struct timespec ts = { 0, delay_pp };
            nanosleep(&ts, NULL);
        }
    }
    tool_renderer_finish(&tr4);

    /* Step 9: Final reasoning */
    streamer_on_tool_call_end(&st, 1, 120, 2400.0);
    const char *think5 =
        "All components have been thoroughly inspected and verified:\n"
        "- glob_files revealed all available header files in src/\n"
        "- read confirmed display_mode enum and structure declarations\n"
        "- grep_files tracked down all parameter styling call sites\n"
        "- Second read confirmed numbers are highlighted in blue (\\033[34m)\n"
        "I have sufficient information to provide a comprehensive response.\n"
        "</think>\n";
    debug_stream_text(&st, think5, 5, delay_tok);

    /* Step 10: Final markdown output */
    const char *resp =
        "# Analysis of streamer.h\n\n"
        "The streaming tool renderer is configured with the following characteristics:\n\n"
        "* **Display Modes**: Supports `compact`, `standard`, and `full` rendering.\n"
        "* **Thinking Traces**: Rendered with black hourglass icons `⧖`/`⧗`, with rolling 5-line previews.\n"
        "* **Tool Calling**: `○` in flight and `●` completed, with inline short parameters and blue numbers.\n"
        "* **Verification**: Verified across `glob_files`, `grep_files`, and `read`.\n\n"
        "```c\n"
        "/* tool_param_val_color: returns blue for numbers, green for strings */\n"
        "if (end && *end == '\\0') return \"\\033[34m\";\n"
        "```\n";
    debug_stream_text(&st, resp, 4, delay_tok);

    streamer_finish(&st);
    return 0;
}

static void debug_sleep_ns(long ns) {
    if (ns <= 0) return;
    struct timespec ts;
    ts.tv_sec = ns / 1000000000L;
    ts.tv_nsec = ns % 1000000000L;
    nanosleep(&ts, NULL);
}

static void debug_stream_tool_call(chat_streamer *st, const char *raw_xml, long delay_tok, int tty, int resume_think) {
    streamer_on_tool_call_start(st);
    tool_renderer tr;
    tool_renderer_init(&tr, st);
    tr.in_flight = 1;

    size_t len = strlen(raw_xml);
    char *buf = malloc(len + 1);
    if (buf) {
        size_t pos = 0;
        if (tty) {
            while (pos < len) {
                size_t step = 4;
                if (pos + step > len) step = len - pos;
                /* avoid splitting a multi-byte UTF-8 sequence */
                while (pos + step < len && (((unsigned char)raw_xml[pos + step] & 0xc0) == 0x80))
                    step++;
                pos += step;
                memcpy(buf, raw_xml, pos);
                buf[pos] = '\0';
                tool_renderer_update_stream(&tr, buf);
                debug_sleep_ns(delay_tok);
            }
        } else {
            memcpy(buf, raw_xml, len + 1);
            tool_renderer_update_stream(&tr, buf);
        }
        tool_call tc;
        memset(&tc, 0, sizeof tc);
        if (tools_parse_call(buf, &tc)) {
            char resp[256];
            tools_execute(&tc, resp, sizeof resp);
            tool_renderer_set_response(&tr, resp);
        }
        tool_call_free(&tc);
        free(buf);
    }
    tool_renderer_finish(&tr);
    streamer_on_tool_call_end(st, resume_think, 32, 1200.0);
}

int cmd_debug_edits(display_mode mode, double tps, int theme_override) {
    int tty = isatty(STDOUT_FILENO);
    const char *demo_c = "/tmp/lfmolith_debug_edits_demo.c";
    const char *demo_h = "/tmp/lfmolith_debug_edits_helper.h";

    remove(demo_c);
    remove(demo_h);
    tools_vfs_discard();
    tools_set_flags(LFM_TOOLS_READ | LFM_TOOLS_WRITE);

    FILE *fp = fopen(demo_c, "w");
    if (!fp) {
        fprintf(stderr, "error: failed to create %s\n", demo_c);
        return 1;
    }
    fputs(
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        "\n"
        "typedef struct {\n"
        "    int max_tokens;\n"
        "    double temp;\n"
        "    int use_cache;\n"
        "} engine_cfg;\n"
        "\n"
        "static int compute_budget(const engine_cfg *cfg, int prompt_len) {\n"
        "    if (!cfg || prompt_len < 0) return 0;\n"
        "    int avail = cfg->max_tokens - prompt_len;\n"
        "    if (avail < 16) avail = 16;\n"
        "    return avail;\n"
        "}\n"
        "\n"
        "static void log_cfg(const engine_cfg *cfg) {\n"
        "    if (!cfg) return;\n"
        "    printf(\"max=%d temp=%.2f cache=%d\\n\",\n"
        "           cfg->max_tokens, cfg->temp, cfg->use_cache);\n"
        "}\n",
        fp);
    fclose(fp);

    if (tps <= 0.1) tps = 25.0;
    long delay_tok = (long)(1e9 / tps);
    if (delay_tok < 100000L) delay_tok = 100000L;

    printf("\033[1;32m▶ \033[0mRefactor compute_budget, update log_cfg, and add helper header\n");

    chat_streamer st;
    streamer_init(&st, stdout, tty, 1, 0, 128, 850.0, 4096, NULL, NULL, streamer_now());
    st.disp_mode = mode;
    if (theme_override >= 0) st.is_light = theme_override;

    /* Brief thinking + intro message before first edit */
    debug_stream_text(&st,
        "I'll reserve 8 safety tokens in compute_budget and bump the floor to 32, "
        "then add a tag parameter to log_cfg and create the helper header.\n</think>\n"
        "I'll update `compute_budget` first.",
        4, delay_tok);

    /* 1. Streaming edit: oldString only (pure red '-') -> live word-diff with +-1 context */
    const char *raw_tc1 =
        "<tool_call>\n<function=edit>\n"
        "<parameter=path>/tmp/lfmolith_debug_edits_demo.c</parameter>\n"
        "<parameter=oldString>    int avail = cfg->max_tokens - prompt_len;\n"
        "    if (avail < 16) avail = 16;</parameter>\n"
        "<parameter=newString>    int avail = cfg->max_tokens - prompt_len - 8;\n"
        "    if (avail < 32) avail = 32;</parameter>\n"
        "</tool_call>";
    debug_stream_tool_call(&st, raw_tc1, delay_tok, tty, 0);

    /* Assistant message between tool calls */
    debug_stream_text(&st,
        "Updated `compute_budget`. Next I'll add a `tag` parameter to `log_cfg` and create the helper header.",
        4, delay_tok);

    /* 2. Streaming multi-hunk word-level edit on the same file */
    const char *raw_tc2 =
        "<tool_call>\n<function=edit>\n"
        "<parameter=path>/tmp/lfmolith_debug_edits_demo.c</parameter>\n"
        "<parameter=oldString>static void log_cfg(const engine_cfg *cfg) {\n"
        "    if (!cfg) return;\n"
        "    printf(\"max=%d temp=%.2f cache=%d\\n\",\n"
        "           cfg->max_tokens, cfg->temp, cfg->use_cache);\n"
        "}</parameter>\n"
        "<parameter=newString>static void log_cfg(const engine_cfg *cfg, const char *tag) {\n"
        "    if (!cfg) return;\n"
        "    printf(\"[%s] max=%d temp=%.2f cache=%d\\n\",\n"
        "           tag ? tag : \"cfg\", cfg->max_tokens, cfg->temp, cfg->use_cache);\n"
        "}</parameter>\n"
        "</tool_call>";
    debug_stream_tool_call(&st, raw_tc2, delay_tok, tty, 0);

    /* 3. Streaming write_file (new file) */
    const char *raw_tc3 =
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>/tmp/lfmolith_debug_edits_helper.h</parameter>\n"
        "<parameter=content>#ifndef LFM_DEBUG_EDITS_HELPER_H\n"
        "#define LFM_DEBUG_EDITS_HELPER_H\n\n"
        "static inline int clamp_budget(int v, int lo) { return v < lo ? lo : v; }\n\n"
        "#endif\n</parameter>\n"
        "</tool_call>";
    debug_stream_tool_call(&st, raw_tc3, delay_tok, tty, 1);

    /* Finish thinking and stream final assistant reply */
    debug_stream_text(&st,
        "All three edits are buffered cleanly in the VFS.\n</think>\n"
        "Done! Buffered updates to `compute_budget`, `log_cfg`, and the new helper header. "
        "Run `/diff` to inspect or `/ok` to apply.\n",
        4, delay_tok);
    streamer_finish(&st);

    /* 4. /diff (2-line context) */
    printf("\033[1;32m▶ \033[0m/diff\n");
    char diff_out[16384];
    tools_vfs_diff_pretty(st.is_light, 1, diff_out, sizeof diff_out);
    fputs(diff_out, stdout);

    /* 5. /ok (/approve) */
    printf("\033[1;32m▶ \033[0m/ok\n");
    char apply_out[4096];
    tools_vfs_apply_pretty(1, apply_out, sizeof apply_out);
    fputs(apply_out, stdout);

    tools_vfs_discard();
    remove(demo_c);
    remove(demo_h);
    streamer_finish(&st);
    return 0;
}

typedef struct {
    double t_run0;
    long total_pp_toks;
    double total_pp_s;
    long total_tg_toks;
    double total_tg_s;
    int max_pos;
} tps_tracker;

static void emit_tps_csv(const char *event, int turn_step, int gen_tok, int ctx_pos,
                         int tokens, double dt_s, double avg_tps, double elapsed_s,
                         const char *phase, const char *detail) {
    char clean_detail[64] = { 0 };
    if (detail && *detail) {
        size_t j = 0;
        for (size_t i = 0; detail[i] && j + 1 < sizeof(clean_detail); i++) {
            char c = detail[i];
            if (c == ',' || c == '\r' || c == '\n') c = '_';
            clean_detail[j++] = c;
        }
        clean_detail[j] = 0;
    }
    double tps = (dt_s > 0.0) ? ((double)tokens / dt_s) : 0.0;
    printf("%s,%d,%d,%d,%d,%.3f,%.2f,%.2f,%.4f,%s,%s\n",
           event, turn_step, gen_tok, ctx_pos, tokens,
           dt_s * 1e3, tps, avg_tps, elapsed_s,
           phase ? phase : "", clean_detail);
    fflush(stdout);
}

static int feed_ids_tps(lfm_session *s, const int32_t *all_ids, int total_toks,
                        float *lg, lfm_sampler *sp, tps_tracker *trk,
                        int turn_step, int gen_tok, const char *phase, const char *detail) {
    int pos0 = lfm_session_pos(s);
    if (trk->max_pos > 0) {
        int rem = trk->max_pos - pos0;
        if (rem <= 0) return 0;
        if (total_toks > rem) total_toks = rem;
    }
    if (total_toks <= 0) return 0;
    if (sp) lfm_sampler_accept_many(sp, all_ids, total_toks);
    int chunk_size = lfm_session_batch(s);
    if (chunk_size < 1) chunk_size = 256;
    double t0 = now();
    int rc = 0;
    for (int off = 0; off < total_toks; off += chunk_size) {
        if (g_stop) { rc = -1; break; }
        int cn = (total_toks - off < chunk_size) ? (total_toks - off) : chunk_size;
        float *cur_lg = (off + cn == total_toks) ? lg : NULL;
        rc = lfm_forward(s, all_ids + off, cn, cur_lg);
        if (rc) break;
    }
    double t1 = now();
    int pp_toks = lfm_session_pos(s) - pos0;
    if (pp_toks > 0) {
        double dt = t1 - t0;
        trk->total_pp_toks += pp_toks;
        trk->total_pp_s += dt;
        double avg_pp = (trk->total_pp_s > 0.0) ? ((double)trk->total_pp_toks / trk->total_pp_s) : 0.0;
        emit_tps_csv("pp", turn_step, gen_tok, lfm_session_pos(s),
                     pp_toks, dt, avg_pp, t1 - trk->t_run0, phase, detail);
    }
    return rc;
}

static int feed_texts_tps(lfm_session *s, const lfm_tok *tk, int32_t prepend_bos,
                          const char **texts, int n_texts, float *lg, lfm_sampler *sp,
                          tps_tracker *trk, int turn_step, int gen_tok,
                          const char *phase, const char *detail) {
    size_t total_chars = 0;
    for (int i = 0; i < n_texts; i++) {
        if (texts[i]) total_chars += strlen(texts[i]);
    }
    int cap = (int)total_chars + 32;
    int32_t *all_ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (!all_ids) return -1;
    int total_toks = 0;
    if (prepend_bos >= 0) {
        all_ids[total_toks++] = prepend_bos;
    }
    for (int i = 0; i < n_texts; i++) {
        if (!texts[i] || !*texts[i]) continue;
        int n = lfm_tok_encode(tk, texts[i], -1, 1, all_ids + total_toks, cap - total_toks);
        if (n > 0) total_toks += n;
    }
    int rc = feed_ids_tps(s, all_ids, total_toks, lg, sp, trk, turn_step, gen_tok, phase, detail);
    free(all_ids);
    return rc;
}

static int feed_tool_tps(lfm_session *s, const lfm_tok *tk, const lfm_chat_fmt *fmt,
                         const char *formatted, const char *result, const char *continuation,
                         float *lg, lfm_sampler *sp, tps_tracker *trk,
                         int turn_step, int gen_tok, const char *name) {
    if (fmt->style != LFM_CHAT_QWEN4) {
        const char *texts[] = { formatted, continuation };
        return feed_texts_tps(s, tk, -1, texts, 2, lg, sp, trk, turn_step, gen_tok, "tool", name);
    }
    size_t cap = strlen(result) + (continuation ? strlen(continuation) : 0) + 64;
    if (cap > INT_MAX) return -1;
    int32_t *ids = malloc(cap * sizeof(*ids));
    if (!ids) return -1;
    int n = lfm_encode_qwen4_tool_result(tk, result, 1, ids, (int)cap);
    if (n >= 0 && continuation) {
        int more = lfm_tok_encode(tk, continuation, -1, 1, ids + n, (int)cap - n);
        n = (more < 0 || more > (int)cap - n) ? -1 : n + more;
    }
    int rc = n < 0 ? -1 : feed_ids_tps(s, ids, n, lg, sp, trk, turn_step, gen_tok, "tool", name);
    free(ids);
    return rc;
}

static void mask_logit_id(float *lg, int V, int32_t id) {
    if (id >= 0 && id < V) lg[id] = -1e30f;
}

static void bench_format_memtree_turn_only(const lfm_chat_fmt *fmt, const char *marker,
                                           int after_tool_resp, lfm_sbuf *out) {
    if (!fmt || !out) return;
    const char *mk = marker ? marker : "";
    if (fmt->style == LFM_CHAT_INKLING2) {
        lfm_sbuf_printf(out, "<|message_system|><|content_text|>%s<|end_message|>", mk);
    } else if (fmt->style == LFM_CHAT_GEMMA4) {
        if (after_tool_resp) lfm_sbuf_puts(out, "<turn|>\n");
        lfm_sbuf_printf(out, "<|turn>system\n%s<turn|>\n", mk);
    } else if (fmt->style == LFM_CHAT_QWEN4) {
        lfm_sbuf_printf(out, "<|im_start|>system\n%s<|im_end|>\n", mk);
    } else if (fmt->style == LFM_CHAT_QWEN35) {
        lfm_sbuf_printf(out, "<|im_start|>user\n%s\n<|im_end|>\n", mk);
    } else {
        lfm_sbuf_printf(out, "<|im_start|>system\n%s\n<|im_end|>\n", mk);
    }
}

static void bench_format_memtree_turn_prefix(const lfm_chat_fmt *fmt, int think, const char *marker,
                                             int after_tool_resp, lfm_sbuf *out) {
    if (!fmt || !out) return;
    bench_format_memtree_turn_only(fmt, marker, after_tool_resp, out);
    if (fmt->style == LFM_CHAT_GEMMA4) {
        lfm_sbuf_puts(out, "<|turn>model\n");
        if (!think) lfm_sbuf_puts(out, "<|channel>thought\n<channel|>");
    } else {
        const char *asst = chat_asst_continue(fmt, think);
        if (asst) lfm_sbuf_puts(out, asst);
    }
}

int cmd_debug_tps(lfm_model *m, const opts *o) {
    if (!o->prompt && !o->ids) {
        fprintf(stderr, "error: debug tps requires -p PROMPT or --ids ID,...\n");
        return 2;
    }
    lfm_tok *tk = o->prompt ? lfm_tok_new(&m->gguf) : NULL;
    if (o->prompt && !tk) {
        fprintf(stderr, "error: model has no BPE tokenizer in GGUF metadata (use --ids)\n");
        return 1;
    }

    int ctx, topk, penalty_last_n;
    float temp, topp, minp, repeat_penalty;
    opts_resolve_sampling(m, o, 0.1f, &ctx, &temp, &topk, &topp, &minp, &repeat_penalty, &penalty_last_n);
    int max_tokens = o->has_n ? o->n : (o->ids ? 32 : 0);
    int has_tools = (tk && o->tools_flags != 0);
    if (has_tools) tools_set_flags(o->tools_flags);
    lfm_memtree *mt = (has_tools && (o->tools_flags & LFM_TOOLS_MEMTREE)) ? memtree_new() : NULL;
    if (mt) tools_set_memtree(mt);
    const int V = m->cfg.n_vocab;

    lfm_engine *e = lfm_engine_new_ex(m, o->threads, o->batch, o->pin, o->cpu_list);
    if (!e) { lfm_tok_free(tk); fprintf(stderr, "error: engine init failed\n"); return 1; }
    lfm_engine_set_fp16(e, o->fp16);
    lfm_engine_set_act_f16(e, o->act_f16);
    lfm_engine_set_act_f32(e, o->act_f32);
    lfm_engine_set_kv_f16(e, o->kv_f16);
    if (o->gpu >= 0) lfm_engine_set_gpu(e, o->gpu);
    lfm_engine_set_gpu_min_n(e, o->gpu_min_n);
    lfm_engine_set_gpu_head(e, o->gpu_head);

    lfm_session *s = lfm_session_new(e, ctx);
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!s || !lg) {
        free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
        fprintf(stderr, "error: out of memory allocating session (ctx=%d)\n", ctx);
        return 1;
    }

    lfm_sampler sp;
    lfm_sampler_init(&sp, temp, topk, topp, minp, repeat_penalty, penalty_last_n, o->seed);

    struct sigaction sa = { 0 };
    sa.sa_handler = on_sigint;
    sigaction(SIGINT, &sa, NULL);
    g_stop = 0;
    lfm_session_set_abort(s, &g_stop);

    if (o->header) {
        printf("event,turn_step,gen_tok,ctx_pos,tokens,dt_ms,tps,avg_tps,elapsed_s,phase,detail\n");
        fflush(stdout);
    }

    tps_tracker trk = { .t_run0 = now(), .max_pos = o->max_pos };
    int rc = 0;

    lfm_chat_fmt fmt;
    tools_get_chat_fmt(model_chat_style(m), &fmt);
    lfm_think_cfg think_cfg;
    lfm_think_init(&think_cfg, fmt.style, o->think, o->think_effort, o->think_budget);
    int think = think_cfg.enabled;

    if (o->ids) {
        int32_t *ids = NULL;
        int n_ids = parse_ids(o->ids, &ids);
        if (n_ids < 1) {
            fprintf(stderr, "error: invalid --ids '%s'\n", o->ids);
            if (mt) { tools_set_memtree(NULL); memtree_free(mt); }
            free(ids); free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
            return 2;
        }
        rc = feed_ids_tps(s, ids, n_ids, lg, &sp, &trk, 0, 0, "user", "ids");
        free(ids);
    } else {
        int32_t bos = lfm_tok_add_bos(tk) ? lfm_tok_bos(tk) : -1;
        if ((fmt.think_sys_marker && (think || fmt.style == LFM_CHAT_QWEN4)) || has_tools || (o->system && *o->system)) {
            char sys_open[32];
            snprintf(sys_open, sizeof sys_open, fmt.turn_open_fmt, "system");
            const char *sys_texts[14];
            int ns = 0;
            sys_texts[ns++] = sys_open;
            if (fmt.style == LFM_CHAT_QWEN4) {
                sys_texts[ns++] = lfm_qwen4_effort_marker(think_cfg.effort_val);
                if (has_tools || (o->system && *o->system)) sys_texts[ns++] = "\n\n";
            } else if (fmt.think_sys_marker && think) {
                sys_texts[ns++] = fmt.think_sys_marker;
            }
            if (o->system && *o->system && fmt.style == LFM_CHAT_GEMMA4) sys_texts[ns++] = o->system;
            if (has_tools) {
                sys_texts[ns++] = tools_schema_for_style(fmt.style, o->tools_flags);
                const char *path_guide = tools_file_path_guide(o->tools_flags);
                if (path_guide) {
                    sys_texts[ns++] = "\n\n";
                    sys_texts[ns++] = path_guide;
                }
                if (o->tools_flags & LFM_TOOLS_MEMTREE) {
                    sys_texts[ns++] = "\n";
                    sys_texts[ns++] = tools_memtree_sys_guide_for(o->memtree_mode);
                }
                if (fmt.style == LFM_CHAT_QWEN4) {
                    if (o->system && *o->system) sys_texts[ns++] = "\n\n";
                } else if (fmt.style != LFM_CHAT_GEMMA4) {
                    sys_texts[ns++] = "\n";
                }
            }
            if (o->system && *o->system && fmt.style != LFM_CHAT_GEMMA4) sys_texts[ns++] = o->system;
            sys_texts[ns++] = fmt.turn_close;
            rc = feed_texts_tps(s, tk, bos, sys_texts, ns, NULL, &sp, &trk, 0, 0, "system", "init");
            bos = -1;
        }
        if (!rc && mt) {
            memtree_attach_ckpt(mt, 0, lfm_ckpt_save(s), &sp, 0, lfm_session_pos(s), 1);
        }
        if (!rc) {
            if (mt) {
                memtree_begin_user_turn(mt);
                const char *p_texts[3] = {
                    chat_user_open(&fmt),
                    o->prompts[0],
                    fmt.turn_close
                };
                rc = feed_texts_tps(s, tk, bos, p_texts, 3, NULL, &sp, &trk, 0, 0, "user", "prompt");
                if (!rc) {
                    int u = memtree_push_child(mt);
                    memtree_set_user(mt, u, o->prompts[0]);
                    memtree_attach_ckpt(mt, u, lfm_ckpt_save(s), &sp, 0, lfm_session_pos(s), 0);
                    int a = memtree_push_child(mt);
                    char marker[256];
                    memtree_format_marker(mt, a, NULL, NULL, marker, sizeof marker);
                    lfm_sbuf pfx;
                    lfm_sbuf_init(&pfx);
                    bench_format_memtree_turn_prefix(&fmt, think, marker, 0, &pfx);
                    const char *seg = pfx.data ? pfx.data : "";
                    rc = feed_texts_tps(s, tk, -1, &seg, 1, lg, &sp, &trk, 0, 0, "system", "node");
                    lfm_sbuf_free(&pfx);
                }
            } else {
                const char *p_texts[3] = {
                    chat_user_open(&fmt),
                    o->prompts[0],
                    chat_user_to_asst_suffix(&fmt, think)
                };
                rc = feed_texts_tps(s, tk, bos, p_texts, 3, lg, &sp, &trk, 0, 0, "user", "prompt");
            }
        }
    }

    if (rc) {
        fprintf(stderr, "error: prompt prefill failed (%d)\n", rc);
        if (mt) { tools_set_memtree(NULL); memtree_free(mt); }
        free(lg); lfm_session_free(s); lfm_engine_free(e); lfm_tok_free(tk);
        return 1;
    }

    int32_t tc_start_tok = -1, tc_end_tok = -1, tc_yield_tok = -1;
    int32_t think_end_ids[8];
    int n_think_end = 0;
    if (tk) {
        if (has_tools) {
            if (lfm_tok_encode(tk, fmt.tool_open, (int)strlen(fmt.tool_open), 1, &tc_start_tok, 1) != 1) tc_start_tok = -1;
            if (lfm_tok_encode(tk, fmt.tool_close, (int)strlen(fmt.tool_close), 1, &tc_end_tok, 1) != 1) tc_end_tok = -1;
            if (fmt.tool_resp_yield &&
                lfm_tok_encode(tk, fmt.tool_resp_yield, (int)strlen(fmt.tool_resp_yield), 1, &tc_yield_tok, 1) != 1) {
                tc_yield_tok = -1;
            }
        }
        n_think_end = lfm_tok_encode(tk, fmt.think_close, (int)strlen(fmt.think_close), 1, think_end_ids, 8);
    }

    int n_turns = o->ids ? 1 : (o->n_prompts > 0 ? o->n_prompts : 1);
    int turn_step = 0;
    int gen = 0;
    int hit_eos = 0;

    for (int p_idx = 0; p_idx < n_turns; p_idx++) {
        int forced_compact_done = 0;
        int deferred_user_prompt = 0;
        int start_in_tool_call = 0;
        if (p_idx > 0) {
            if (g_stop || !hit_eos) break;
            if (max_tokens > 0 && gen >= max_tokens) break;
            if (o->max_pos > 0 && lfm_session_pos(s) >= o->max_pos) break;
            turn_step++;
            char uopen_next[64];
            snprintf(uopen_next, sizeof uopen_next, "%s%s", fmt.turn_close, chat_user_open(&fmt));
            if (mt && o->memtree_max_ctx > 0 &&
                lfm_session_pos(s) >= o->memtree_max_ctx &&
                memtree_cur_node(mt) > 0) {
                memtree_begin_user_turn(mt);
                char notice[512];
                memtree_format_forced_rewind_prompt(mt, lfm_session_pos(s), o->memtree_max_ctx,
                                                    notice, sizeof notice);
                lfm_sbuf pfx;
                lfm_sbuf_init(&pfx);
                lfm_sbuf_puts(&pfx, fmt.turn_close);
                bench_format_memtree_turn_prefix(&fmt, 0, notice, 0, &pfx);
                lfm_sbuf_puts(&pfx, memtree_forced_rewind_call_prefix(fmt.style));
                const char *seg = pfx.data ? pfx.data : "";
                int prc = feed_texts_tps(s, tk, -1, &seg, 1, lg, &sp, &trk,
                                         turn_step, gen, "system", "forced_rewind");
                lfm_sbuf_free(&pfx);
                if (prc != 0) break;
                forced_compact_done = 1;
                deferred_user_prompt = 1;
                start_in_tool_call = 1;
            } else if (mt) {
                memtree_begin_user_turn(mt);
                const char *p_texts[3] = { uopen_next, o->prompts[p_idx], fmt.turn_close };
                if (feed_texts_tps(s, tk, -1, p_texts, 3, NULL, &sp, &trk,
                                   turn_step, gen, "user", "prompt") != 0) {
                    break;
                }
                int u = memtree_push_child(mt);
                memtree_set_user(mt, u, o->prompts[p_idx]);
                memtree_attach_ckpt(mt, u, lfm_ckpt_save(s), &sp, 0, lfm_session_pos(s), 0);
                int a = memtree_push_child(mt);
                char marker[256];
                memtree_format_marker(mt, a, NULL, NULL, marker, sizeof marker);
                lfm_sbuf pfx;
                lfm_sbuf_init(&pfx);
                bench_format_memtree_turn_prefix(&fmt, think, marker, 0, &pfx);
                const char *seg = pfx.data ? pfx.data : "";
                int prc = feed_texts_tps(s, tk, -1, &seg, 1, lg, &sp, &trk,
                                         turn_step, gen, "system", "node");
                lfm_sbuf_free(&pfx);
                if (prc != 0) break;
            } else {
                const char *p_texts[3] = {
                    uopen_next,
                    o->prompts[p_idx],
                    chat_user_to_asst_suffix(&fmt, think)
                };
                if (feed_texts_tps(s, tk, -1, p_texts, 3, lg, &sp, &trk,
                                   turn_step, gen, "user", "prompt") != 0) {
                    break;
                }
            }
        }

        int in_think = (!start_in_tool_call && tk && think && fmt.style != LFM_CHAT_GEMMA4) ? 1 : 0;
        int think_toks = 0;
        int in_tool_call = start_in_tool_call;
        lfm_sbuf tc_buf;
        lfm_sbuf_init(&tc_buf);
        lfm_sbuf_puts(&tc_buf, start_in_tool_call ? memtree_forced_rewind_call_prefix(fmt.style) : "");
        char think_tail[96];
        int tail_len = 0;
        think_tail[0] = 0;
        hit_eos = 0;

        while (!g_stop &&
               (max_tokens <= 0 || gen < max_tokens) &&
               (o->max_pos <= 0 || lfm_session_pos(s) < o->max_pos)) {
            double ts0 = now();

            if (tk && o->min_think > 0 && in_think && !in_tool_call && think_toks < o->min_think) {
                mask_logit_id(lg, V, lfm_tok_eos(tk));
                mask_logit_id(lg, V, lfm_tok_im_end(tk));
                mask_logit_id(lg, V, lfm_tok_eot(tk));
                if (tc_start_tok >= 0) mask_logit_id(lg, V, tc_start_tok);
                if (tc_yield_tok >= 0) mask_logit_id(lg, V, tc_yield_tok);
                if (n_think_end == 1) {
                    mask_logit_id(lg, V, think_end_ids[0]);
                } else if (n_think_end > 1 && tail_len >= 2 && strstr(think_tail, "</") != NULL) {
                    for (int k = 0; k < n_think_end; k++) mask_logit_id(lg, V, think_end_ids[k]);
                }
            }

            int32_t tok = lfm_sample(&sp, lg, V);
            int is_eos = tk ? lfm_tok_is_eos(tk, tok) : 0;
            int is_tool_yield = (tk && has_tools && !in_tool_call && tc_yield_tok >= 0 && tok == tc_yield_tok);
            if ((is_eos || is_tool_yield) && !in_tool_call) {
                hit_eos = 1;
                break;
            }

            char raw_str[256] = { 0 };
            int raw_len = 0;
            char buf[256] = { 0 };
            int bl = 0;
            if (tk) {
                raw_len = lfm_tok_decode(tk, tok, 0, raw_str, sizeof raw_str);
                if (raw_len < 0) raw_len = 0;
                raw_str[raw_len] = 0;
                bl = lfm_tok_decode(tk, tok, 1, buf, sizeof buf);
                if (bl < 0) bl = 0;
                buf[bl] = 0;
            }

            if (has_tools && !in_tool_call && !in_think) {
                if ((tc_start_tok >= 0 && tok == tc_start_tok) ||
                    strstr(raw_str, fmt.tool_open) != NULL || strstr(buf, fmt.tool_open) != NULL) {
                    in_tool_call = 1;
                    in_think = 0;
                    tc_buf.len = 0;
                    if (tc_buf.data) tc_buf.data[0] = 0;
                    const char *src = strstr(buf, fmt.tool_open) ? buf : raw_str;
                    int src_len = (src == buf) ? bl : raw_len;
                    const char *tc_in_src = strstr(src, fmt.tool_open);
                    if (tc_in_src) {
                        size_t offset = (size_t)(tc_in_src - src);
                        if (src_len > (int)offset) {
                            lfm_sbuf_append(&tc_buf, tc_in_src, (size_t)(src_len - (int)offset));
                        }
                    } else {
                        lfm_sbuf_puts(&tc_buf, fmt.tool_open);
                    }
                }
            } else if (in_tool_call && !is_eos) {
                const char *chunk = (bl > 0) ? buf : raw_str;
                int clen = (bl > 0) ? bl : raw_len;
                if (clen > 0) {
                    lfm_sbuf_append(&tc_buf, chunk, (size_t)clen);
                }
            }

            const char *phase = in_tool_call ? "tool_call" : (in_think ? "think" : "text");

            if (tk && !in_tool_call && raw_len > 0) {
                if (tail_len + raw_len >= (int)sizeof(think_tail)) {
                    int keep = 24;
                    if (keep > tail_len) keep = tail_len;
                    memmove(think_tail, think_tail + tail_len - keep, (size_t)keep);
                    tail_len = keep;
                }
                int copy_n = raw_len;
                if (tail_len + copy_n >= (int)sizeof(think_tail)) {
                    copy_n = (int)sizeof(think_tail) - tail_len - 1;
                }
                if (copy_n > 0) {
                    memcpy(think_tail + tail_len, raw_str, (size_t)copy_n);
                    tail_len += copy_n;
                    think_tail[tail_len] = 0;
                }
                if (in_think) {
                    think_toks++;
                    if ((n_think_end == 1 && tok == think_end_ids[0]) || strstr(think_tail, fmt.think_close) != NULL) {
                        in_think = 0;
                        tail_len = 0;
                        think_tail[0] = 0;
                    }
                } else if (strstr(think_tail, fmt.think_open) != NULL) {
                    in_think = 1;
                    tail_len = 0;
                    think_tail[0] = 0;
                }
            } else if (in_think) {
                think_toks++;
            }
            if (mt && !in_tool_call && bl > 0) {
                int cur_n = memtree_cur_node(mt);
                if (in_think) memtree_append_think(mt, cur_n, buf, (size_t)bl);
                else memtree_append_answer(mt, cur_n, buf, (size_t)bl);
            }

            if (lfm_forward(s, &tok, 1, lg)) break;
            double ts1 = now();
            double dt = ts1 - ts0;
            gen++;
            trk.total_tg_toks++;
            trk.total_tg_s += dt;
            double avg_tg = (trk.total_tg_s > 0.0) ? ((double)trk.total_tg_toks / trk.total_tg_s) : 0.0;
            emit_tps_csv("tg", turn_step, gen, lfm_session_pos(s),
                         1, dt, avg_tg, ts1 - trk.t_run0, phase, "");

            if (in_tool_call) {
                int tool_ended = (is_eos || (tc_end_tok >= 0 && tok == tc_end_tok) || (tc_buf.data && strstr(tc_buf.data, fmt.tool_close) != NULL));
                if (tool_ended) {
                    in_tool_call = 0;
                    if ((max_tokens > 0 && gen >= max_tokens) ||
                        (o->max_pos > 0 && lfm_session_pos(s) >= o->max_pos)) {
                        break;
                    }
                    tool_call tc = { 0 };
                    const char *tcd = tc_buf.data ? tc_buf.data : "";
                    int parsed = tools_parse_call(tcd, &tc);
                    if (!parsed && tools_parse_streaming(tcd, &tc) && tc.func_name && tc.func_name[0]) {
                        parsed = 1;
                    }
                    tc_buf.len = 0;
                    if (tc_buf.data) tc_buf.data[0] = 0;
                    if (parsed) {
                        if (mt && !strcmp(tc.func_name, "rewind")) {
                            const char *rw_target = tool_get_param(&tc, "target", "");
                            const char *rw_note = tool_get_param(&tc, "note", "");
                            int cur_n = memtree_cur_node(mt);
                            memtree_add_tool_call(mt, cur_n, "rewind", rw_target);
                            int target_idx = -1;
                            char rw_err[512] = { 0 };
                            if (memtree_validate_rewind(mt, rw_target, &target_idx, rw_err, sizeof rw_err) == 0) {
                                lfm_ckpt *rw_ck = NULL;
                                lfm_sampler rw_sp;
                                int rw_hist_len = 0;
                                char from_path[64] = { 0 };
                                int trc = -1;
                                if (memtree_apply_rewind(mt, target_idx, rw_note, &rw_ck, &rw_sp,
                                                         &rw_hist_len, from_path, sizeof from_path) == 0 &&
                                    rw_ck && lfm_ckpt_restore(s, rw_ck) == 0) {
                                    sp = rw_sp;
                                    int next_n = memtree_push_child(mt);
                                    if (next_n >= 0) {
                                        char rw_from[64] = { 0 };
                                        char *rw_note_alloc = memtree_consume_rewind_info_alloc(mt, rw_from, sizeof rw_from);
                                        char *marker = memtree_format_marker_alloc(mt, next_n, rw_from, rw_note_alloc);
                                        lfm_sbuf pfx;
                                        lfm_sbuf_init(&pfx);
                                        if (deferred_user_prompt) {
                                            bench_format_memtree_turn_only(&fmt, marker ? marker : "", 0, &pfx);
                                        } else {
                                            bench_format_memtree_turn_prefix(&fmt, think, marker ? marker : "", 0, &pfx);
                                        }
                                        free(marker);
                                        free(rw_note_alloc);
                                        const char *seg = pfx.data ? pfx.data : "";
                                        turn_step++;
                                        trc = feed_texts_tps(s, tk, -1, &seg, 1,
                                                             deferred_user_prompt ? NULL : lg,
                                                             &sp, &trk,
                                                             turn_step, gen, "tool", "rewind");
                                        lfm_sbuf_free(&pfx);
                                        if (trc == 0 && deferred_user_prompt) {
                                            const char *p_texts[3] = { chat_user_open(&fmt), o->prompts[p_idx], fmt.turn_close };
                                            trc = feed_texts_tps(s, tk, -1, p_texts, 3, NULL, &sp, &trk,
                                                                 turn_step, gen, "user", "prompt");
                                            if (trc == 0) {
                                                int u = memtree_push_child(mt);
                                                memtree_set_user(mt, u, o->prompts[p_idx]);
                                                memtree_attach_ckpt(mt, u, lfm_ckpt_save(s), &sp, 0, lfm_session_pos(s), 0);
                                                int a = memtree_push_child(mt);
                                                char m2[256];
                                                memtree_format_marker(mt, a, NULL, NULL, m2, sizeof m2);
                                                lfm_sbuf pfx2;
                                                lfm_sbuf_init(&pfx2);
                                                bench_format_memtree_turn_prefix(&fmt, think, m2, 0, &pfx2);
                                                const char *seg2 = pfx2.data ? pfx2.data : "";
                                                trc = feed_texts_tps(s, tk, -1, &seg2, 1, lg, &sp, &trk,
                                                                     turn_step, gen, "system", "node");
                                                lfm_sbuf_free(&pfx2);
                                            }
                                            deferred_user_prompt = 0;
                                        }
                                    }
                                }
                                tool_call_free(&tc);
                                if (trc) break;
                                in_think = think ? 1 : 0;
                                tail_len = 0;
                                think_tail[0] = 0;
                                continue;
                            }
                            turn_step++;
                            lfm_sbuf tres;
                            lfm_sbuf_init(&tres);
                            lfm_format_tool_response(&tres, &fmt, tc.func_name, rw_err, 0, 1);
                            memtree_add_tool_result(mt, cur_n, tc.func_name, rw_err);
                            int trc = feed_tool_tps(s, tk, &fmt, tres.data, rw_err, NULL, NULL,
                                                    &sp, &trk, turn_step, gen, tc.func_name);
                            lfm_sbuf_free(&tres);
                            if (!trc) {
                                const lfm_memtree_node *cn = memtree_get_node(mt, cur_n);
                                memtree_attach_ckpt(mt, cur_n, lfm_ckpt_save(s), &sp, 0,
                                                    lfm_session_pos(s), (cn && cn->ckpt_name) ? 1 : 0);
                                int next_n = memtree_push_child(mt);
                                char marker[256];
                                memtree_format_marker(mt, next_n, NULL, NULL, marker, sizeof marker);
                                lfm_sbuf pfx;
                                lfm_sbuf_init(&pfx);
                                bench_format_memtree_turn_prefix(&fmt, think, marker, 1, &pfx);
                                const char *seg = pfx.data ? pfx.data : "";
                                trc = feed_texts_tps(s, tk, -1, &seg, 1, lg, &sp, &trk,
                                                     turn_step, gen, "system", "node");
                                lfm_sbuf_free(&pfx);
                            }
                            tool_call_free(&tc);
                            if (trc) break;
                            in_think = think ? 1 : 0;
                            tail_len = 0;
                            think_tail[0] = 0;
                            continue;
                        }
                        char *res = malloc(65536);
                        if (!res) { tool_call_free(&tc); break; }
                        tools_execute(&tc, res, 65536);
                        turn_step++;
                        lfm_sbuf tres;
                        lfm_sbuf_init(&tres);
                        lfm_format_tool_response(&tres, &fmt, tc.func_name, res, 0, 1);
                        int trc = 0;
                        int triggered_mid_rewind = 0;
                        if (mt) {
                            int cur_n = memtree_cur_node(mt);
                            memtree_add_tool_call(mt, cur_n, tc.func_name, "");
                            memtree_add_tool_result(mt, cur_n, tc.func_name, res);
                            trc = feed_tool_tps(s, tk, &fmt, tres.data, res, NULL, NULL,
                                                &sp, &trk, turn_step, gen, tc.func_name);
                            if (!trc) {
                                const lfm_memtree_node *cn = memtree_get_node(mt, cur_n);
                                memtree_attach_ckpt(mt, cur_n, lfm_ckpt_save(s), &sp, 0,
                                                    lfm_session_pos(s), (cn && cn->ckpt_name) ? 1 : 0);
                                int next_n = memtree_push_child(mt);
                                lfm_sbuf pfx;
                                lfm_sbuf_init(&pfx);
                                if (o->memtree_max_ctx > 0 && !forced_compact_done &&
                                    lfm_session_pos(s) >= o->memtree_max_ctx) {
                                    forced_compact_done = 1;
                                    triggered_mid_rewind = 1;
                                    char notice[512];
                                    memtree_format_forced_rewind_prompt(mt, lfm_session_pos(s), o->memtree_max_ctx,
                                                                        notice, sizeof notice);
                                    bench_format_memtree_turn_prefix(&fmt, 0, notice, 1, &pfx);
                                    lfm_sbuf_puts(&pfx, memtree_forced_rewind_call_prefix(fmt.style));
                                } else {
                                    char marker[256];
                                    memtree_format_marker(mt, next_n, NULL, NULL, marker, sizeof marker);
                                    bench_format_memtree_turn_prefix(&fmt, think, marker, 1, &pfx);
                                }
                                const char *seg = pfx.data ? pfx.data : "";
                                trc = feed_texts_tps(s, tk, -1, &seg, 1, lg, &sp, &trk,
                                                     turn_step, gen, "system",
                                                     triggered_mid_rewind ? "forced_rewind" : "node");
                                lfm_sbuf_free(&pfx);
                            }
                        } else {
                            const char *continuation = fmt.style == LFM_CHAT_GEMMA4
                                ? (think ? fmt.think_open : NULL) : chat_asst_continue(&fmt, think);
                            trc = feed_tool_tps(s, tk, &fmt, tres.data, res, continuation, lg,
                                                &sp, &trk, turn_step, gen, tc.func_name);
                        }
                        lfm_sbuf_free(&tres);
                        free(res);
                        tool_call_free(&tc);
                        if (trc) break;
                        if (triggered_mid_rewind) {
                            in_tool_call = 1;
                            in_think = 0;
                            tc_buf.len = 0;
                            if (tc_buf.data) tc_buf.data[0] = 0;
                            lfm_sbuf_puts(&tc_buf, memtree_forced_rewind_call_prefix(fmt.style));
                        } else {
                            in_think = think ? 1 : 0;
                        }
                        tail_len = 0;
                        think_tail[0] = 0;
                    } else {
                        tool_call_free(&tc);
                        if (is_eos) {
                            hit_eos = 1;
                            break;
                        }
                    }
                }
            }
        }
        lfm_sbuf_free(&tc_buf);
        if (mt && hit_eos) {
            int cur_n = memtree_cur_node(mt);
            const lfm_memtree_node *cn = memtree_get_node(mt, cur_n);
            memtree_attach_ckpt(mt, cur_n, lfm_ckpt_save(s), &sp, 0,
                                lfm_session_pos(s), (cn && cn->ckpt_name) ? 1 : 0);
        }
    }

    if (mt) {
        tools_set_memtree(NULL);
        memtree_free(mt);
    }
    free(lg);
    lfm_session_free(s);
    lfm_engine_free(e);
    lfm_tok_free(tk);
    return 0;
}

