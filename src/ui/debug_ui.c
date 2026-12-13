#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "cmd_bench.h"
#include "streamer.h"
#include "tools.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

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

