#include "streamer.h"
#include "chat_ui.h"
#include "chat_fmt.h"
#include "check.h"
#include <string.h>

static int mock_session_pos(const void *p) {
    (void)p;
    return 100;
}

static int count_substr(const char *haystack, const char *needle);

static void test_markdown_formatting(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);

    /* Test bold */
    const char *s_bold = "Here is **bold text** done.\n";
    streamer_write(&st, s_bold, (int)strlen(s_bold));
    fflush(mem);
    CHECK(strstr(buf, "\033[1mbold text\033[22m") != NULL);

    /* Test italic */
    const char *s_italic = "Here is *italic text* done.\n";
    streamer_write(&st, s_italic, (int)strlen(s_italic));
    fflush(mem);
    CHECK(strstr(buf, "\033[3mitalic text\033[23m") != NULL);

    /* Test inline code */
    const char *s_code = "Here is `some_code()` inline.\n";
    streamer_write(&st, s_code, (int)strlen(s_code));
    fflush(mem);
    CHECK(strstr(buf, CODE_STYLE_LIGHT "some_code()" CODE_RESET) != NULL);

    /* Test heading */
    const char *s_head = "# Section Title\n";
    streamer_write(&st, s_head, (int)strlen(s_head));
    fflush(mem);
    CHECK(strstr(buf, HEADING_STYLE " # Section Title " HEADING_RESET) != NULL);

    /* Test code block */
    const char *s_block = "```c\nint x = 42;\n```\n";
    streamer_write(&st, s_block, (int)strlen(s_block));
    fflush(mem);
    CHECK(strstr(buf, " c ") != NULL);
    CHECK(strstr(buf, "int x = 42;") != NULL);
    CHECK(strstr(buf, "  int x = 42;") == NULL);

    streamer_finish(&st);
    fclose(mem);
    free(buf);
}

static void test_soft_wrapping(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.cols = 30; // small terminal width to test wrapping

    const char *words[] = {
        "This", " is", " a", " test", " of", " the", " streaming", " word",
        " wrapper", " to", " make", " sure", " words", " do", " not",
        " overflow", " columns.", "\n", NULL
    };
    for (int i = 0; words[i]; i++) {
        streamer_write(&st, words[i], (int)strlen(words[i]));
    }

    streamer_finish(&st);
    fclose(mem);

    /* Check that wrap newline was emitted at least once */
    CHECK(strstr(buf, "\033[0m\r\n\033[2K\r\n\033[A\r") != NULL);
    free(buf);
}

static void test_pp_progress(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    memset(&st, 0, sizeof st);
    st.out = mem;
    st.tty = 1;
    st.pp_est_tps = 200.0;

    /* 1. Initial cur=0 uses microbenchmark prior for ETA and marks estimates with ~ */
    streamer_draw_pp_progress(&st, 0, 100, streamer_now(), 150, 1024);
    fflush(mem);
    CHECK(strstr(buf, "[pp ") != NULL);
    CHECK(strstr(buf, "[pp [") == NULL);
    CHECK(strstr(buf, "0.0s/~0.5s") != NULL);
    CHECK(strstr(buf, "0/100 @ ~200.0 tok/s") != NULL);
    CHECK(strstr(buf, "ctx 150/1024") != NULL);

    /* 2. Incoming pp progress blends timing and shows stopping message when queued */
    rewind(mem);
    buf[0] = 0;
    st.stopping = 1;
    streamer_draw_pp_progress(&st, 50, 100, streamer_now() - 0.5, 150, 1024);
    fflush(mem);
    CHECK(strstr(buf, "[pp ") != NULL);
    CHECK(strstr(buf, "[pp [") == NULL);
    CHECK(strstr(buf, "0.5s/~") != NULL);
    CHECK(strstr(buf, "50/100") != NULL);
    CHECK(strstr(buf, "stopping... (Ctrl+C to abort)") != NULL);

    fclose(mem);
    free(buf);
}

static void test_dark_code_style(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.is_light = 0; /* Force dark mode */

    const char *s_code = "`test`\n";
    streamer_write(&st, s_code, (int)strlen(s_code));
    fflush(mem);
    CHECK(strstr(buf, CODE_STYLE_DARK "test" CODE_RESET) != NULL);

    streamer_finish(&st);
    fclose(mem);
    free(buf);
}

static void test_streaming_headings(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);

    /* Test 1: '#' split across token boundary */
    streamer_write(&st, "\n", 1);
    streamer_write(&st, "###", 3);
    streamer_write(&st, " Streamed Title\n", 16);
    fflush(mem);
    CHECK(strstr(buf, HEADING_STYLE " ### Streamed Title " HEADING_RESET) != NULL);

    /* Test 2: multiple consecutive '#' tokens */
    streamer_write(&st, "##", 2);
    streamer_write(&st, "#", 1);
    streamer_write(&st, " Multi Chunk Title\n", 19);
    fflush(mem);
    CHECK(strstr(buf, HEADING_STYLE " ### Multi Chunk Title " HEADING_RESET) != NULL);

    /* Test 3: indented heading */
    streamer_write(&st, "  ## Indented Title\n", 20);
    fflush(mem);
    CHECK(strstr(buf, HEADING_STYLE " ## Indented Title " HEADING_RESET) != NULL);

    /* Test 4: non-heading #include should NOT have heading style */
    streamer_write(&st, "#include <stdio.h>\n", 19);
    fflush(mem);
    CHECK(strstr(buf, "#include <stdio.h>") != NULL);

    streamer_finish(&st);
    fclose(mem);
    free(buf);
}

static void test_streaming_reasoning(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    /* init with think=1, raw=0 */
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);

    const char *toks[] = {
        "Analyzing", " request\n",
        "Finding", " best", " solution\n",
        "Done", " thinking\n",
        "</think>\nNow here is the answer.\n"
    };
    for (size_t i = 0; i < sizeof(toks) / sizeof(toks[0]); i++) {
        streamer_write(&st, toks[i], (int)strlen(toks[i]));
        streamer_draw_footer(&st, (int)i + 1);
    }
    streamer_finish(&st);
    fflush(mem);

    /* Verify hourglass symbol ⧖ in black and all reasoning lines dimmed (including line 0) */
    CHECK(strstr(buf, "\033[30m⧖\033[0m\033[2m Analyzing request\033[0m\n") != NULL);
    CHECK(strstr(buf, "⧖ ...") == NULL);
    CHECK(strstr(buf, "\033[2m") != NULL);
    CHECK(strstr(buf, "Finding best solution") != NULL);
    CHECK(strstr(buf, "Now here is the answer.") != NULL);

    fclose(mem);
    free(buf);

    /* Test scrolling reasoning (>= 5 lines) replaces first 3 chars with "..." */
    buf = NULL;
    sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    const char *scroll_toks[] = {
        "line 1\n", "line 2\n", "line 3\n", "line 4\n",
        "line 5\n", "line 6\n", "line 7\n", "</think>\nDone.\n"
    };
    for (size_t i = 0; i < sizeof(scroll_toks) / sizeof(scroll_toks[0]); i++) {
        streamer_write(&st, scroll_toks[i], (int)strlen(scroll_toks[i]));
        streamer_draw_footer(&st, (int)i + 1);
    }
    streamer_finish(&st);
    fflush(mem);

    /* Should contain "⧖" in black and "...e 4" (replacing "lin" with "...") */
    CHECK(strstr(buf, "\033[30m⧖\033[0m\033[2m ...") != NULL);
    CHECK(strstr(buf, "...e 4") != NULL);
    fclose(mem);
    free(buf);

    /* Test markdown inside thinking rendered dimmed */
    buf = NULL;
    sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    const char *think_md[] = {
        "Let's test `inline_code()` and **bold_idea**\n",
        "# Header in thought\n",
        "</think>\nDone.\n"
    };
    for (size_t i = 0; i < sizeof(think_md) / sizeof(think_md[0]); i++) {
        streamer_write(&st, think_md[i], (int)strlen(think_md[i]));
    }
    streamer_finish(&st);
    fflush(mem);

    /* Verify dimmed inline code, bold, and heading in thinking output */
    markdown_palette dpal = streamer_get_palette(1, 1);
    CHECK(strstr(buf, dpal.code_style) != NULL);
    CHECK(strstr(buf, dpal.bold_style) != NULL);
    CHECK(strstr(buf, dpal.heading_style) != NULL);
    fclose(mem);
    free(buf);
}

static void test_streaming_tool_call(void) {
    /* Test streaming XML parsing */
    const char *tc_xml = "<tool_call>\n<function=read>\n<parameter=path>src/main.c</parameter>\n<parameter=start_line>1</parameter>\n</tool_call>";
    tool_call tc = { 0 };
    int ok = tools_parse_streaming(tc_xml, &tc);
    CHECK(ok == 1);
    CHECK(!strcmp(tc.func_name, "read"));
    CHECK(tc.n_params == 2);
    CHECK(!strcmp(tc.params[0].name, "path"));
    CHECK(!strcmp(tc.params[0].value, "src/main.c"));
    CHECK(!strcmp(tc.params[1].name, "start_line"));
    CHECK(!strcmp(tc.params[1].value, "1"));
    tool_call_free(&tc);

    /* Test response preview formatting (4+4 lines, not dimmed) */
    char preview[1024];
    const char *long_res =
        "line 1\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7\nline 8\nline 9\nline 10\nline 11\nline 12\n";
    format_response_preview(long_res, 76, preview, sizeof(preview));
    CHECK(strstr(preview, "line 1") != NULL);
    CHECK(strstr(preview, "line 4") != NULL);
    CHECK(strstr(preview, "4 lines omitted") != NULL);
    CHECK(strstr(preview, "line 9") != NULL);
    CHECK(strstr(preview, "line 12") != NULL);
    CHECK(strstr(preview, "\033[2m") == NULL); /* verify not dimmed */

    /* Test tool renderer rendering */
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);

    tool_renderer tr;
    tool_renderer_init(&tr, &st);
    tool_renderer_update_stream(&tr, tc_xml);
    fflush(mem);
    CHECK(strstr(buf, "○") != NULL); /* in-flight unfilled circle */
    CHECK(strstr(buf, "read") != NULL);
    CHECK(strstr(buf, "\033[36mpath\033[0m") != NULL);
    CHECK(strstr(buf, "\033[32msrc/main.c\033[0m") != NULL);
    CHECK(strstr(buf, "\033[36mstart_line\033[0m") != NULL);
    CHECK(strstr(buf, "\033[34m1\033[0m") != NULL);

    tool_renderer_set_response(&tr, long_res);
    tool_renderer_finish(&tr);
    fflush(mem);
    CHECK(strstr(buf, "●") != NULL); /* finished filled circle */
    /* Live pp progress is ephemeral: nothing persistent after finish */
    CHECK(tr.progress_line[0] == 0);

    tool_call_free(&tr.tc);
    streamer_finish(&st);
    fclose(mem);
    free(buf);
}

static void test_long_thinking_trace(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);

    /* Generate >20KB of reasoning to exceed the old 8KB static buffer */
    char chunk[256];
    for (int i = 0; i < 200; i++) {
        snprintf(chunk, sizeof(chunk), "Step %03d: Let's consider another angle for this complex algorithm derivation.\n", i);
        streamer_write(&st, chunk, (int)strlen(chunk));
    }

    CHECK(st.think_len > 15000);
    CHECK(st.think_cap >= 16384);

    const char *close_tag = "</think>\nFinal answer ready.\n";
    streamer_write(&st, close_tag, (int)strlen(close_tag));
    fflush(mem);

    /* The final rendered thinking lines must contain the late steps, not frozen at early steps */
    CHECK(strstr(buf, "Step 199") != NULL);
    CHECK(strstr(buf, "Final answer ready.") != NULL);

    streamer_finish(&st);
    CHECK(st.think_buf == NULL);
    fclose(mem);
    free(buf);
}

static void test_line_count_tracking(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.conv_lines = 10; /* simulate starting turn at conversation line 10 */

    /* 3 lines of assistant text with newlines */
    const char *text = "Line 1\nLine 2\nLine 3\n";
    streamer_write(&st, text, (int)strlen(text));
    CHECK(streamer_total_lines(&st) == 3);
    CHECK(streamer_conv_lines(&st) == 13);

    /* Text ending without newline */
    const char *tail = "Line 4 partial";
    streamer_write(&st, tail, (int)strlen(tail));
    CHECK(streamer_total_lines(&st) == 3);

    /* Finish should finalize the open line */
    streamer_finish(&st);
    CHECK(streamer_total_lines(&st) == 4);
    CHECK(streamer_conv_lines(&st) == 14);
    fclose(mem);
    free(buf);

    /* Test thinking block line tracking */
    buf = NULL;
    sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.conv_lines = 20;

    const char *think_text = "think 1\nthink 2\nthink 3\nthink 4\nthink 5\nthink 6\n</think>\nDone.\n";
    streamer_write(&st, think_text, (int)strlen(think_text));
    streamer_finish(&st);

    /* 4 finalized thinking rows + 1 separator blank line after </think> + 1 "Done.\n" = 6 lines */
    CHECK(streamer_total_lines(&st) == 6);
    CHECK(streamer_conv_lines(&st) == 26);
    fclose(mem);
    free(buf);
}

static void test_display_modes(void) {
    /* 1. Enum names */
    CHECK(!strcmp(display_mode_name(DISPLAY_MODE_STANDARD), "standard"));
    CHECK(!strcmp(display_mode_name(DISPLAY_MODE_FULL), "full"));
    CHECK(!strcmp(display_mode_name(DISPLAY_MODE_COMPACT), "compact"));

    /* 2. Compact tool rendering (render_compact_tool_line) */
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    tool_call tc = { 0 };
    tool_call_set_func(&tc, "read", 4);
    tool_call_add_param(&tc, "path", 4, "src/main.c", 10);
    tool_call_add_param(&tc, "start_line", 10, "10", 2);
    tool_call_add_param(&tc, "end_line", 8, "25", 2);

    render_compact_tool_line(mem, &tc, "line 1\nline 2\nline 3\n");
    fflush(mem);
    CHECK(strstr(buf, "●") != NULL);
    CHECK(strstr(buf, "read") != NULL);
    CHECK(strstr(buf, "src/main.c") != NULL);
    CHECK(strstr(buf, ":10-25") != NULL);
    CHECK(strstr(buf, "(3 lines)") != NULL);
    fclose(mem);
    free(buf);

    /* read with end_line=-1 (whole file and negative slice) */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    tool_call_free(&tc);
    tool_call_set_func(&tc, "read", 4);
    tool_call_add_param(&tc, "path", 4, "src/main.c", 10);
    tool_call_add_param(&tc, "start_line", 10, "1", 1);
    tool_call_add_param(&tc, "end_line", 8, "-1", 2);
    render_compact_tool_line(mem, &tc, "line 1\nline 2\n");
    fflush(mem);
    CHECK(strstr(buf, "src/main.c\033[0m \033[2m(2 lines)") != NULL);
    fclose(mem);
    free(buf);

    buf = NULL;
    mem = open_memstream(&buf, &sz);
    tool_call_free(&tc);
    tool_call_set_func(&tc, "read", 4);
    tool_call_add_param(&tc, "path", 4, "src/main.c", 10);
    tool_call_add_param(&tc, "start_line", 10, "-10", 3);
    tool_call_add_param(&tc, "end_line", 8, "-1", 2);
    render_compact_tool_line(mem, &tc, "line 1\nline 2\n");
    fflush(mem);
    CHECK(strstr(buf, ":-10..EOF") != NULL);
    fclose(mem);
    free(buf);

    /* glob_files */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    tool_call_free(&tc);
    tool_call_set_func(&tc, "glob_files", 10);
    tool_call_add_param(&tc, "pattern", 7, "*.c", 3);
    tool_call_add_param(&tc, "path", 4, "src", 3);
    render_compact_tool_line(mem, &tc, "src/main.c\nsrc/engine.c\n");
    fflush(mem);
    CHECK(strstr(buf, "glob_files") != NULL);
    CHECK(strstr(buf, "\"*.c\"") != NULL);
    CHECK(strstr(buf, "src") != NULL);
    CHECK(strstr(buf, "(2 files)") != NULL);
    fclose(mem);
    free(buf);
    tool_call_free(&tc);

    /* grep_files */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    tool_call_free(&tc);
    tool_call_set_func(&tc, "grep_files", 10);
    tool_call_add_param(&tc, "pattern", 7, "streamer", 8);
    tool_call_add_param(&tc, "path", 4, "src", 3);
    render_compact_tool_line(mem, &tc, "line1\nline2\nline3\nline4\n");
    fflush(mem);
    CHECK(strstr(buf, "grep_files") != NULL);
    CHECK(strstr(buf, "\"streamer\"") != NULL);
    CHECK(strstr(buf, "src") != NULL);
    CHECK(strstr(buf, "(4 matches)") != NULL);
    fclose(mem);
    free(buf);

    /* Generic tool */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    tool_call_free(&tc);
    tool_call_set_func(&tc, "bash", 4);
    tool_call_add_param(&tc, "command", 7, "echo hi", 7);
    render_compact_tool_line(mem, &tc, "hi\n");
    fflush(mem);
    CHECK(strstr(buf, "bash") != NULL);
    CHECK(strstr(buf, "command=echo hi") != NULL);
    CHECK(strstr(buf, "(3 bytes)") != NULL);
    fclose(mem);
    free(buf);

    /* 3. streamer_render_think_block */
    const char *think_text = "think 1\nthink 2\nthink 3\nthink 4\nthink 5\nthink 6\nthink 7\n";
    int think_len = (int)strlen(think_text);

    /* COMPACT mode: single line with duration, whole first line black */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    int lines = streamer_render_think_block(mem, 80, 0, DISPLAY_MODE_COMPACT, think_text, think_len, 2.34);
    fflush(mem);
    CHECK(lines == 1);
    CHECK(strstr(buf, "\033[30m⧖ Thought for 2.3s\033[0m\n") != NULL);
    fclose(mem);
    free(buf);

    /* STANDARD mode (< 5 lines): icon black, first line dimmed, no "..." */
    const char *short_think = "short 1\nshort 2\nshort 3\nshort 4\n";
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    lines = streamer_render_think_block(mem, 80, 0, DISPLAY_MODE_STANDARD, short_think, (int)strlen(short_think), 1.0);
    fflush(mem);
    CHECK(lines == 4);
    CHECK(strstr(buf, "\033[30m⧖\033[0m\033[2m short 1\033[0m\n") != NULL);
    CHECK(strstr(buf, "\033[2m  short 4\033[0m\n") != NULL);
    CHECK(strstr(buf, "...") == NULL);
    fclose(mem);
    free(buf);

    /* STANDARD mode (>= 5 lines): tail 4 lines with "..." indicator, icon black, text dimmed */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    lines = streamer_render_think_block(mem, 80, 0, DISPLAY_MODE_STANDARD, think_text, think_len, 2.34);
    fflush(mem);
    CHECK(lines == 4);
    CHECK(strstr(buf, "\033[30m⧖\033[0m\033[2m ...") != NULL);
    CHECK(strstr(buf, "think 7") != NULL);
    fclose(mem);
    free(buf);

    /* FULL mode: all 7 lines, only icon black, line 0 and rest dimmed */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    lines = streamer_render_think_block(mem, 80, 0, DISPLAY_MODE_FULL, think_text, think_len, 2.34);
    fflush(mem);
    CHECK(lines == 7);
    CHECK(strstr(buf, "\033[30m⧖\033[0m\033[2m think 1\033[0m\n") != NULL);
    CHECK(strstr(buf, "\033[2m  think 7\033[0m\n") != NULL);
    fclose(mem);
    free(buf);

    /* 4. streamer_render_tool_call across modes */
    const char *long_res = "l1\nl2\nl3\nl4\nl5\nl6\nl7\nl8\nl9\nl10\nl11\nl12\n";
    tool_call_free(&tc);
    tool_call_set_func(&tc, "read", 4);
    tool_call_add_param(&tc, "path", 4, "src/foo.c", 9);

    display_mode dm;
    CHECK(display_mode_parse("compact", &dm) == 0 && dm == DISPLAY_MODE_COMPACT);
    CHECK(display_mode_parse("STANDARD", &dm) == 0 && dm == DISPLAY_MODE_STANDARD);
    CHECK(display_mode_parse("Full", &dm) == 0 && dm == DISPLAY_MODE_FULL);
    CHECK(display_mode_parse("invalid", &dm) == -1);
    CHECK(display_mode_parse(NULL, &dm) == -1);

    /* COMPACT */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    lines = streamer_render_tool_call(mem, 80, DISPLAY_MODE_COMPACT, &tc, long_res);
    fflush(mem);
    CHECK(lines == 1);
    CHECK(strstr(buf, "read") != NULL);
    CHECK(strstr(buf, "(12 lines)") != NULL);
    fclose(mem);
    free(buf);

    /* STANDARD: 1 name+param + 9 preview lines (4 head + 1 omitted + 4 tail) = 10 lines */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    lines = streamer_render_tool_call(mem, 80, DISPLAY_MODE_STANDARD, &tc, long_res);
    fflush(mem);
    CHECK(lines == 10);
    CHECK(strstr(buf, "4 lines omitted") != NULL);
    fclose(mem);
    free(buf);

    /* FULL: 1 name+param + 12 response lines = 13 lines */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    lines = streamer_render_tool_call(mem, 80, DISPLAY_MODE_FULL, &tc, long_res);
    fflush(mem);
    CHECK(lines == 13);
    CHECK(strstr(buf, "4 lines omitted") == NULL);
    CHECK(strstr(buf, "  l1\n") != NULL);
    CHECK(strstr(buf, "  l12\n") != NULL);
    fclose(mem);
    free(buf);
    tool_call_free(&tc);

    /* 5. Streaming in COMPACT mode: live line is dimmed with black icon while reasoning, only black when done showing duration */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    chat_streamer st;
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.disp_mode = DISPLAY_MODE_COMPACT;
    streamer_write(&st, "first compact **bold** line\n", 28);
    fflush(mem);
    /* In compact mode, live line has black icon and dimmed reasoning text */
    CHECK((strstr(buf, "\033[30m⧖\033[0m\033[2m first compact ") != NULL) ||
          (strstr(buf, "\033[30m⧗\033[0m\033[2m first compact ") != NULL));
    CHECK(strstr(buf, "\033[22;2m line\033[0m\n") != NULL);
    streamer_write(&st, "step 2\nstep 3\n</think>\nDone.\n", 28);
    streamer_finish(&st);
    fflush(mem);

    /* In compact mode: 1 line for "Thought for" (colored black) + 1 separator blank line + 1 "Done.\n" = 3 lines */
    CHECK(streamer_total_lines(&st) == 3);
    CHECK(strstr(buf, "\033[30m⧖ Thought for") != NULL);
    CHECK(strstr(buf, "Done.") != NULL);

    fclose(mem);
    free(buf);

    /* 6. Streaming in FULL mode: thinking blocks are NOT collapsed to 5 lines */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.disp_mode = DISPLAY_MODE_FULL;
    const char *full_think = "<think>\nstep 1\nstep 2\nstep 3\nstep 4\nstep 5\nstep 6\nstep 7\nstep 8\n</think>\nDone.\n";
    streamer_write(&st, full_think, (int)strlen(full_think));
    streamer_finish(&st);
    fflush(mem);

    /* In full mode: 8 lines for thinking (leading blank line trimmed) + 1 separator blank line + 1 "Done.\n" = 10 lines */
    CHECK(streamer_total_lines(&st) == 10);
    CHECK(strstr(buf, "\033[30m⧖\033[0m\033[2m step 1\033[0m\n") != NULL);
    CHECK(strstr(buf, "\033[2m  step 2\033[0m\n") != NULL);
    CHECK(strstr(buf, "step 8") != NULL);
    CHECK(strstr(buf, "Thought for") == NULL);
    CHECK(strstr(buf, "...") == NULL);
    fclose(mem);
    free(buf);

    /* 7. Wrapped first line in FULL mode: icon black, first line and continuation dimmed */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    lines = streamer_render_think_block(mem, 24, 0, DISPLAY_MODE_FULL,
                                        "This gives environment details for the engine", 45, 1.2);
    fflush(mem);
    CHECK(lines >= 2);
    CHECK(strstr(buf, "\033[30m⧖\033[0m\033[2m This gives") != NULL);
    CHECK(strstr(buf, "\033[30m⧖\033[0m This gives") == NULL);
    fclose(mem);
    free(buf);

    /* 8. Compact mode tool prompt processing progress */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.disp_mode = DISPLAY_MODE_COMPACT;
    tool_renderer tr_c;
    tool_renderer_init(&tr_c, &st);
    tool_renderer_update_stream(&tr_c, "<tool_call>\n<function=read>\n<parameter=path>foo.c</parameter>\n</tool_call>");
    tool_renderer_set_response(&tr_c, "int main(){}\n");
    tool_call_pp_callback(&tr_c, 50, 100, streamer_now() - 0.1, 0, 4096);
    fflush(mem);
    CHECK(strstr(buf, "[pp \033[48;5;") != NULL);
    CHECK(strstr(buf, "[pp [") == NULL);
    CHECK(strstr(buf, "50/100") != NULL);
    {
        const char *bs = strstr(buf, "[pp \033[48;5;");
        CHECK(bs != NULL);
        bs = strchr(bs, 'm');
        CHECK(bs != NULL);
        bs++;
        const char *be = strstr(bs, "\033[49m");
        CHECK(be != NULL);
        size_t bl = (size_t)(be - bs);
        char bar_only[256];
        CHECK(bl < sizeof bar_only);
        memcpy(bar_only, bs, bl);
        bar_only[bl] = 0;
        CHECK(count_substr(bar_only, "\xe2\x96\x88") == 10);
        CHECK(count_substr(bar_only, " ") == 10);
        CHECK(count_substr(bar_only, "\xc2\xb7") == 0);
    }
    tool_call_free(&tr_c.tc);
    streamer_finish(&st);
    fclose(mem);
    free(buf);
}

static void test_live_display_mode_toggle(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.disp_mode = DISPLAY_MODE_STANDARD;

    /* Start thinking */
    streamer_write(&st, "<think>step 1\nstep 2\nstep 3\nstep 4\nstep 5\nstep 6\nstep 7\n", 56);
    CHECK(st.in_think == 1);
    CHECK(st.think_rendered_lines == 4);

    /* Live toggle to FULL */
    st.disp_mode = DISPLAY_MODE_FULL;
    streamer_render_think(&st);
    CHECK(st.think_rendered_lines == 7);

    /* Live toggle to COMPACT */
    st.disp_mode = DISPLAY_MODE_COMPACT;
    streamer_render_think(&st);
    CHECK(st.think_rendered_lines == 1);

    /* Live toggle back to STANDARD */
    st.disp_mode = DISPLAY_MODE_STANDARD;
    streamer_render_think(&st);
    CHECK(st.think_rendered_lines == 4);

    /* Live toggle tool renderer during flight and response */
    tool_renderer tr;
    tool_renderer_init(&tr, &st);
    tool_renderer_update_stream(&tr, "<tool_call>\n<function=read>\n<parameter=path>main.c</parameter>\n");
    tool_renderer_set_response(&tr, "line 1\nline 2\nline 3\nline 4\nline 5\n");
    CHECK(tr.rendered_lines > 1);

    /* Switch to compact */
    st.disp_mode = DISPLAY_MODE_COMPACT;
    tool_renderer_render(&tr);
    CHECK(tr.rendered_lines == 1);

    /* Switch back to standard */
    st.disp_mode = DISPLAY_MODE_STANDARD;
    tool_renderer_render(&tr);
    CHECK(tr.rendered_lines > 1);

    tool_call_free(&tr.tc);
    streamer_finish(&st);
    fclose(mem);
    free(buf);
}

static void test_unclosed_thinking_finish(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    const char *toks = "Analyzing request\nStill thinking...\n";
    streamer_write(&st, toks, (int)strlen(toks));
    CHECK(st.in_think == 1);

    /* When streamer_finish is called without </think>, it finalizes thinking cleanly */
    streamer_finish(&st);
    CHECK(st.in_think == 0);

    fclose(mem);
    free(buf);
}

static void test_multi_tool_and_intermediate_text(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);

    /* 1. Intermediate chat message */
    const char *msg = "I will inspect both files to compare them:\n";
    streamer_write(&st, msg, (int)strlen(msg));

    /* 2. Tool 1 */
    tool_renderer tr1;
    tool_renderer_init(&tr1, &st);
    tool_renderer_update_stream(&tr1, "<tool_call>\n<function=read>\n<parameter=path>src/model.c</parameter>\n</tool_call>");
    tool_renderer_set_response(&tr1, "1: #include \"model.h\"\n");
    tool_renderer_finish(&tr1);

    /* 3. Tool 2 */
    tool_renderer tr2;
    tool_renderer_init(&tr2, &st);
    tool_renderer_update_stream(&tr2, "<tool_call>\n<function=read>\n<parameter=path>src/tools.h</parameter>\n</tool_call>");
    tool_renderer_set_response(&tr2, "1: #include \"tools.h\"\n");
    tool_renderer_finish(&tr2);

    streamer_finish(&st);
    fflush(mem);

    CHECK(strstr(buf, "I will inspect both files") != NULL);
    CHECK(strstr(buf, "src/model.c") != NULL);
    CHECK(strstr(buf, "src/tools.h") != NULL);

    tool_call_free(&tr1.tc);
    tool_call_free(&tr2.tc);
    fclose(mem);
    free(buf);
}

static void test_tool_call_end_footer_and_answer(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);

    /* Simulate tool call end */
    streamer_on_tool_call_end(&st, 0, 80, 450.0);
    CHECK(st.in_think == 0);
    CHECK(st.pp_toks == 80);
    CHECK(st.pp_speed == 450.0);

    /* Model streams markdown response */
    const char *ans = "Based on the tool results, here is the answer.\n";
    streamer_write(&st, ans, (int)strlen(ans));
    CHECK(st.in_think == 0);

    /* Live footer update */
    streamer_draw_footer(&st, 25);
    CHECK(st.gen == 25);

    streamer_finish(&st);
    fflush(mem);

    CHECK(strstr(buf, "Based on the tool results, here is the answer.") != NULL);

    fclose(mem);
    free(buf);
}

static void test_thinking_multi_turn_tool_flow(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    CHECK(st.in_think == 1);

    /* 1. Reasoning before tool 1 */
    const char *th1 = "The user wants me to read the readme. Let's use glob_files to find README files.\n";
    streamer_write(&st, th1, (int)strlen(th1));
    CHECK(st.in_think == 1);

    /* 2. Tool 1 start closes reasoning in streamer */
    streamer_on_tool_call_start(&st);
    CHECK(st.in_think == 0);

    /* Tool 1 runs and ends with think continuation enabled */
    streamer_on_tool_call_end(&st, 1, 40, 500.0);
    CHECK(st.in_think == 1);

    /* 3. Tool 2 start without reasoning closes think state */
    streamer_on_tool_call_start(&st);
    CHECK(st.in_think == 0);

    /* Tool 2 runs and ends with think continuation enabled */
    streamer_on_tool_call_end(&st, 1, 90, 550.0);
    CHECK(st.in_think == 1);

    /* 4. Post-tool reasoning ending with </think> */
    const char *th2 = "The user asked read the readme. I have read README.md.\n</think>\n";
    streamer_write(&st, th2, (int)strlen(th2));
    CHECK(st.in_think == 0);

    /* 5. Final markdown answer */
    const char *ans = "## xellm\n\nA self-contained C inference engine.\n";
    streamer_write(&st, ans, (int)strlen(ans));
    CHECK(st.in_think == 0);

    streamer_finish(&st);
    fflush(mem);

    /* Ensure </think> tag never leaked into terminal output */
    CHECK(strstr(buf, "</think>") == NULL);
    /* Ensure answer text rendered cleanly */
    CHECK(strstr(buf, "A self-contained C inference engine.") != NULL);

    fclose(mem);
    free(buf);

    /* 6. Whitespace between </think> and tool call is omitted (no extra blank lines) */
    buf = NULL;
    sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    streamer_write(&st, "step 1\n</think>\n\n", 17);
    int lines_after_think = st.total_lines;
    streamer_on_tool_call_start(&st);
    CHECK(st.total_lines == lines_after_think);
    CHECK(st.n_post_think_ws == 0);
    streamer_finish(&st);
    fclose(mem);
    free(buf);
}

static void test_stray_think_end_ignored(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    CHECK(st.in_think == 0);

    /* Text contains a stray </think> while st.in_think == 0 */
    const char *txt = "Here is the summary.</think>And continuation.\n";
    streamer_write(&st, txt, (int)strlen(txt));

    streamer_finish(&st);
    fflush(mem);

    /* </think> tag must be swallowed, never printed to output */
    CHECK(strstr(buf, "</think>") == NULL);
    CHECK(strstr(buf, "Here is the summary.") != NULL);
    CHECK(strstr(buf, "And continuation.") != NULL);

    fclose(mem);
    free(buf);
}

static void test_markdown_line_width_and_code_block_comments(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 100, 50.0, 1000, NULL, NULL, 0.0);
    st.cols = 120;

    const char *md =
        "## Build, test, run\n\n"
        "```sh\n"
        "# Download the GGUF model (~1 GB)\n"
        "hf download LiquidAI/LFM3-VL-2B-GGUF LFM3-VL-2B-QAD-Q4_0.gguf --local-dir ./model\n\n"
        "make                       # ./bin/xellm, ./tools/mkgguf\n"
        "make check                 # 6 test suites (needs no model)\n"
        "```\n"
        "After building, run `#1` or `make check`.\n";

    int len = (int)strlen(md);
    for (int i = 0; i < len; ) {
        int take = 1 + (i % 5);
        if (i + take > len) take = len - i;
        streamer_write(&st, md + i, take);
        i += take;
    }
    streamer_finish(&st);
    fflush(mem);

    /* 1. Actual heading must be present */
    CHECK(strstr(buf, "Build, test, run") != NULL);

    /* 2. Code comments inside code block must NOT have heading style */
    const char *heading_s = "\033[1;38;2;255;255;255;48;2;30;100;210m";
    const char *first_h = strstr(buf, heading_s);
    CHECK(first_h != NULL);
    /* There should be only 1 heading in the entire output */
    const char *second_h = strstr(first_h + strlen(heading_s), heading_s);
    CHECK(second_h == NULL);

    /* 3. Code content must be present */
    CHECK(strstr(buf, "make check") != NULL);
    CHECK(strstr(buf, "# ./bin/xellm") != NULL);

    fclose(mem);
    free(buf);
}

static int count_substr(const char *haystack, const char *needle) {
    if (!haystack || !needle || !*needle) return 0;
    int c = 0;
    size_t nlen = strlen(needle);
    const char *p = haystack;
    while ((p = strstr(p, needle)) != NULL) {
        c++;
        p += nlen;
    }
    return c;
}

static void test_sync_output_and_multiline_clear(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.sync_output = 1;

    /* Stream multi-line thinking and finish thinking */
    streamer_write(&st, "line 1\nline 2\n", 14);
    streamer_write(&st, "line 3\n</think>\nAnswer text.\n", 29);

    /* Tool renderer with sync_output = 1 */
    tool_renderer tr;
    tool_renderer_init(&tr, &st);
    tool_renderer_update_stream(&tr, "<tool_call>\n<function=read>\n<parameter=path>src/main.c</parameter>\n</tool_call>");
    tool_renderer_set_response(&tr, "1: int main(void) {}\n2: return 0;\n");
    tool_renderer_finish(&tr);

    streamer_finish(&st);
    fflush(mem);

    int n_begin = count_substr(buf, SYNC_BEGIN_SEQ);
    int n_end = count_substr(buf, SYNC_END_SEQ);
    CHECK(n_begin >= 4);
    CHECK(n_begin == n_end);
    CHECK(*streamer_global_sync_depth() == 0);
    /* Multi-line clear sequence must be present */
    CHECK(strstr(buf, "\033[2A\r\033[J") != NULL);

    tool_call_free(&tr.tc);
    fclose(mem);
    free(buf);
}

static void test_line_tracker_reflow_and_redraw(void) {
    term_line_tracker lt = { 0 };

    /* 1. Startup banner of 100 visible chars + prompt of 60 visible chars */
    line_tracker_push(&lt, 100);
    line_tracker_add_text(&lt, "0123456789012345678901234567890123456789012345678901234567", 2, 80);
    CHECK(lt.count == 2);

    /* At 120 cols: 100 -> 1 row, 60 -> 1 row => 2 physical rows */
    CHECK(line_tracker_phys_rows(&lt, 120) == 2);
    /* At 80 cols: 100 -> 2 rows, 60 -> 1 row => 3 physical rows */
    CHECK(line_tracker_phys_rows(&lt, 80) == 3);
    /* At 40 cols: 100 -> 3 rows, 60 -> 2 rows => 5 physical rows */
    CHECK(line_tracker_phys_rows(&lt, 40) == 5);

    /* 2. Streamer writes lines into lt without +1 drift on streamer_finish when ending with \n */
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.cols = 80;
    st.lines = &lt;

    streamer_write(&st, "First response line.\nSecond response line.\n", 43);
    streamer_finish(&st);
    CHECK(st.total_lines == 2);
    CHECK(lt.count == 4);
    CHECK(line_tracker_phys_rows(&lt, 80) == 5);

    /* 3. streamer_clear_for_redraw viewport vs full scrollback clear */
    rewind(mem);
    buf[0] = 0;
    streamer_clear_for_redraw(mem, 5, 0);
    fflush(mem);
    CHECK(strstr(buf, "\033[5A\r\033[J") != NULL);

    char *buf2 = NULL;
    size_t sz2 = 0;
    FILE *mem2 = open_memstream(&buf2, &sz2);
    CHECK(mem2 != NULL);
    streamer_clear_for_redraw(mem2, 5, 1);
    fflush(mem2);
    CHECK(strstr(buf2, "\033[H\033[2J\033[3J") != NULL);

    fclose(mem);
    fclose(mem2);
    free(buf);
    free(buf2);
    line_tracker_free(&lt);
}

static void test_footer_spec_stats(void) {
    char fbuf[256];

    /* 1. When both ngram and mtp are inactive, omit both sections */
    streamer_format_footer(fbuf, sizeof fbuf, 32, 1200.0, 50, 75.0, 0, 0, 0, 0, NULL, 82, 2048);
    CHECK(!strcmp(fbuf, "[pp 32 @ 1200.0 tok/s | tg 50 @ 75.0 tok/s | ctx 82/2048]"));
    CHECK(strstr(fbuf, "ngram") == NULL);
    CHECK(strstr(fbuf, "mtp") == NULL);

    /* 2. Ngram-only drafts */
    streamer_format_footer(fbuf, sizeof fbuf, 32, 1200.0, 50, 75.0, 14, 20, 0, 0, NULL, 82, 2048);
    CHECK(!strcmp(fbuf, "[pp 32 @ 1200.0 tok/s | tg 50 @ 75.0 tok/s | ngram 14/20 (70.0%) | ctx 82/2048]"));

    /* 3. MTP-only drafts: 0 accepted out of 5 drafted */
    streamer_format_footer(fbuf, sizeof fbuf, 32, 1200.0, 50, 75.0, 0, 0, 0, 5, "mtp", 82, 2048);
    CHECK(!strcmp(fbuf, "[pp 32 @ 1200.0 tok/s | tg 50 @ 75.0 tok/s | mtp 0/5 (0.0%) | ctx 82/2048]"));

    /* 4. Combined ngram and mtp drafts */
    streamer_format_footer(fbuf, sizeof fbuf, 32, 1200.0, 50, 75.0, 8, 8, 6, 12, "mtp", 82, 2048);
    CHECK(!strcmp(fbuf, "[pp 32 @ 1200.0 tok/s | tg 50 @ 75.0 tok/s | ngram 8/8 (100.0%) | mtp 6/12 (50.0%) | ctx 82/2048]"));

    /* 4b. DSpark label when active */
    streamer_format_footer(fbuf, sizeof fbuf, 16, 514.6, 605, 85.8, 0, 0, 389, 743, "dspark", 622, 262144);
    CHECK(!strcmp(fbuf, "[pp 16 @ 514.6 tok/s | tg 605 @ 85.8 tok/s | dspark 389/743 (52.4%) | ctx 622/262144]"));

    /* 5. Live streamer_draw_footer rendering with separated ngram and mtp stats */
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 32, 1200.0, 2048, mock_session_pos, NULL, 0.0);
    st.cols = 120;
    st.spec_draft = 16;
    st.spec_accept = 12;
    st.mtp_draft = 10;
    st.mtp_accept = 7;
    streamer_draw_footer(&st, 40);
    fflush(mem);

    CHECK(strstr(buf, "ngram 12/16 (75.0%) | mtp 7/10 (70.0%)") != NULL);
    CHECK(strstr(buf, "[pp 32 @ 1200.0 tok/s | tg 40 @ ") != NULL);

    fclose(mem);
    free(buf);
}

typedef struct {
    char buf[512];
    int len;
} text_cap_t;

static void cap_on_text(void *user, const char *text, int len) {
    text_cap_t *c = (text_cap_t *)user;
    if (!c || len <= 0) return;
    int avail = (int)sizeof(c->buf) - 1 - c->len;
    int n = len < avail ? len : avail;
    if (n > 0) {
        memcpy(c->buf + c->len, text, (size_t)n);
        c->len += n;
        c->buf[c->len] = 0;
    }
}

static void test_gemma4_think_channel_tags(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    text_cap_t tcap = { {0}, 0 };
    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    streamer_set_think_tags(&st, "<|channel>thought\n", "<channel|>");
    st.on_text_cb = cap_on_text;
    st.text_user = &tcap;
    CHECK(st.in_think == 0);

    /* Open tag split across 3 tokens: "<|channel>", "thought", "\n" */
    streamer_write(&st, "<|channel>", 10);
    CHECK(st.in_think == 0);
    streamer_write(&st, "thought", 7);
    CHECK(st.in_think == 0);
    streamer_write(&st, "\nNeed 2+2.", 10);
    CHECK(st.in_think == 1);
    CHECK(st.think_len > 0);
    CHECK(strstr(st.think_buf, "Need 2+2.") != NULL);
    CHECK(tcap.len == 0);

    /* Close tag split across chunks: "<chan", "nel|>Answer" */
    streamer_write(&st, "<chan", 5);
    CHECK(st.in_think == 1);
    streamer_write(&st, "nel|>Answer", 11);
    CHECK(st.in_think == 0);

    /* Post-tool continuation think block + stray split <channel|> outside think */
    streamer_on_tool_call_start(&st);
    streamer_on_tool_call_end(&st, 1, 20, 50.0);
    CHECK(st.in_think == 1);
    streamer_write(&st, "Post-tool thought", 17);
    streamer_write(&st, "<channel|>", 10);
    CHECK(st.in_think == 0);
    streamer_write(&st, "Final!", 6);
    streamer_write(&st, "<channel", 8);
    streamer_write(&st, "|>", 2);

    /* Out-of-band finish_think discards partial close tag prefix in pending */
    streamer_on_tool_call_end(&st, 1, 25, 50.0);
    streamer_write(&st, "More", 4);
    streamer_write(&st, "<chan", 5);
    streamer_finish_think(&st);
    CHECK(st.in_think == 0);
    CHECK(st.n_pending == 0);

    streamer_finish(&st);
    fclose(mem);
    CHECK(strstr(buf, "Answer") != NULL);
    CHECK(strstr(buf, "Final!") != NULL);
    CHECK(strstr(buf, "<|channel>") == NULL);
    CHECK(strstr(buf, "<channel|>") == NULL);
    CHECK(strcmp(tcap.buf, "AnswerFinal!") == 0);
    free(buf);
}

static void test_tool_renderer_streaming_wrap_and_newlines(void) {
    /* 1. streamer_on_tool_call_start after inline text without trailing \n starts tool on fresh line */
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 50.0, 1000, mock_session_pos, NULL, 0.0);
    st.cols = 60;
    streamer_write(&st, "Checking files", 14);
    streamer_on_tool_call_start(&st);
    CHECK(st.at_line_start == 1);
    CHECK(st.col == 0);

    /* 2. Progressive Qwen3.5 streaming with partial </parameter and newline must stay within counted rows */
    tool_renderer tr;
    tool_renderer_init(&tr, &st);
    tool_renderer_update_stream(&tr, "<tool_call>\n<function=glob_files>\n<parameter=pattern>\n**/*\n</");
    CHECK(tr.rendered_lines == 1);
    tool_renderer_update_stream(&tr, "<tool_call>\n<function=glob_files>\n<parameter=pattern>\n**/*\n</parameter>\n<parameter=path>\n.\n</pa");
    CHECK(tr.rendered_lines == 1);
    tool_renderer_update_stream(&tr, "<tool_call>\n<function=glob_files>\n<parameter=pattern>\n**/*\n</parameter>\n<parameter=path>\n.\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>");
    CHECK(tr.rendered_lines == 1);
    tool_renderer_finish(&tr);
    tool_call_free(&tr.tc);
    streamer_finish(&st);
    fclose(mem);

    /* Every clear sequence before re-render must erase all previous rows; count '\r' or check no leaked \n inside params */
    CHECK(strstr(buf, "**/*\n") == NULL);
    free(buf);

    /* 3. Long parameter wrapping across columns must count physical rows accurately */
    buf = NULL;
    mem = open_memstream(&buf, &sz);
    streamer_init(&st, mem, 1, 0, 0, 10, 50.0, 1000, mock_session_pos, NULL, 0.0);
    st.cols = 30;
    tool_renderer_init(&tr, &st);
    tool_renderer_update_stream(&tr,
        "<tool_call>\n<function=grep_files>\n<parameter=pattern>\nvery_long_pattern_exceeding_thirty_columns\n</parameter>\n</function>\n</tool_call>");
    /* "○ grep_files pattern very_long_pattern_exceeding_thirty_columns" is > 60 cols at cols=30 -> 3 physical rows */
    CHECK(tr.rendered_lines >= 2);
    tool_renderer_finish(&tr);
    tool_call_free(&tr.tc);
    streamer_finish(&st);
    fclose(mem);
    free(buf);
}

static void test_live_footer_nonzero_tps(void) {
    /* (a) streamer_draw_pp_progress with total <= 0 emits nothing */
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    memset(&st, 0, sizeof st);
    st.out = mem;
    st.tty = 1;
    streamer_draw_pp_progress(&st, 0, 0, streamer_now(), 0, 1024);
    streamer_draw_pp_progress(&st, 0, -5, streamer_now(), 0, 1024);
    fflush(mem);
    CHECK(sz == 0);
    CHECK(strstr(buf, "0/0 @ 0.0 tok/s") == NULL);
    fclose(mem);
    free(buf);

    /* (b) streamer_on_tool_call_end followed by streamer_draw_footer_ex with preserved t_start renders non-zero tg tok/s */
    buf = NULL;
    sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.t_start = streamer_now() - 0.5;
    st.gen = 15;
    st.ctx = 4096;
    streamer_on_tool_call_end(&st, 0, 42, 321.0);
    rewind(mem);
    buf[0] = 0;
    streamer_draw_footer_ex(&st, 16, 0);
    fflush(mem);
    CHECK(strstr(buf, "tg 16 @ ") != NULL);
    CHECK(strstr(buf, "tg 16 @ 0.0 tok/s") == NULL);
    streamer_finish(&st);
    fclose(mem);
    free(buf);

    /* (c) streamer_write inside <think> with st.gen = 1 and st.t_start < streamer_now() renders non-zero tg tok/s */
    buf = NULL;
    sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.t_start = streamer_now() - 0.1;
    st.gen = 1;
    streamer_write(&st, "<think>Hello", 12);
    fflush(mem);
    CHECK(strstr(buf, "tg 1 @ ") != NULL);
    CHECK(strstr(buf, "tg 1 @ 0.0 tok/s") == NULL);
    streamer_finish(&st);
    fclose(mem);
    free(buf);
}

static void test_utf8_full_think_wrapping(void) {
    /* Multibyte UTF-8 sequences (3-byte em-dash and 2-byte accented chars) must never split mid-codepoint */
    const char *txt = "café—resumé—αβγδεζηθικλμνξ";
    int tlen = (int)strlen(txt);
    think_text_row rows[16];
    int total = 0;
    int n = streamer_wrap_rows(txt, tlen, 10, rows, 16, &total);
    CHECK(n >= 3);
    CHECK(total == n);
    for (int i = 0; i < n; i++) {
        CHECK(rows[i].len > 0);
        CHECK(((unsigned char)rows[i].p[0] & 0xC0) != 0x80);
        const char *endp = rows[i].p + rows[i].len;
        if (endp < txt + tlen) CHECK(((unsigned char)*endp & 0xC0) != 0x80);
        CHECK(utf8_visible_cols(rows[i].p, rows[i].len) <= 10);
    }

    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    int rendered = streamer_render_think_block(mem, 14, 0, DISPLAY_MODE_FULL, txt, tlen, 0.5);
    fflush(mem);
    CHECK(rendered == n);
    CHECK(strstr(buf, "café") != NULL);
    CHECK(strstr(buf, "αβγ") != NULL);

    /* Toggling FULL -> COMPACT -> STANDARD with UTF-8 content updates think_rendered_lines cleanly */
    chat_streamer st;
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.cols = 20;
    st.disp_mode = DISPLAY_MODE_FULL;
    streamer_write(&st, txt, tlen);
    CHECK(st.think_rendered_lines >= 2);
    st.disp_mode = DISPLAY_MODE_COMPACT;
    streamer_render_think(&st);
    CHECK(st.think_rendered_lines == 1);
    st.disp_mode = DISPLAY_MODE_STANDARD;
    streamer_render_think(&st);
    CHECK(st.think_rendered_lines >= 2);
    streamer_finish(&st);
    fclose(mem);
    free(buf);
}

static void test_think_trim_and_post_think_ws(void) {
    /* 1. Short (<4 line) thinking with leading/trailing blank lines renders only content lines */
    const char *padded_think = "\n  \nFirst thought line\nSecond thought line\n\n";
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    int lines = streamer_render_think_block(mem, 80, 0, DISPLAY_MODE_STANDARD,
                                            padded_think, (int)strlen(padded_think), 0.5);
    fflush(mem);
    CHECK(lines == 2);
    CHECK(strstr(buf, "\033[30m⧖\033[0m\033[2m First thought line\033[0m\n") != NULL);
    CHECK(strstr(buf, "\033[2m  Second thought line\033[0m\n") != NULL);
    CHECK(strstr(buf, "...") == NULL);
    fclose(mem);
    free(buf);

    /* Same in FULL mode */
    buf = NULL;
    sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    lines = streamer_render_think_block(mem, 80, 0, DISPLAY_MODE_FULL,
                                        padded_think, (int)strlen(padded_think), 0.5);
    fflush(mem);
    CHECK(lines == 2);
    CHECK(strstr(buf, "\033[30m⧖\033[0m\033[2m First thought line\033[0m\n") != NULL);
    CHECK(strstr(buf, "\033[2m  Second thought line\033[0m\n") != NULL);
    fclose(mem);
    free(buf);

    /* 2. Live streaming: <think>\nline 1\nline 2\n\n</think>\n\nHiii! emits 0 blank lines */
    buf = NULL;
    sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    text_cap_t tcap = { {0}, 0 };
    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.disp_mode = DISPLAY_MODE_STANDARD;
    st.on_text_cb = cap_on_text;
    st.text_user = &tcap;

    const char *s1 = "<think>\nline 1\nline 2\n\n</think>\n\nHiii!\n";
    streamer_write(&st, s1, (int)strlen(s1));
    streamer_finish(&st);
    fflush(mem);

    /* 2 think rows + 1 separator blank line + 1 "Hiii!\n" = 4 lines total */
    CHECK(streamer_total_lines(&st) == 4);
    CHECK(strcmp(tcap.buf, "Hiii!\n") == 0);
    CHECK(strstr(buf, "\033[30m⧖\033[0m\033[2m line 1\033[0m\n") != NULL);
    CHECK(strstr(buf, "\033[2m  line 2\033[0m\n") != NULL);
    CHECK(strstr(buf, "Hiii!") != NULL);
    fclose(mem);
    free(buf);

    /* 3. </think>\n\n    indented preserves leading spaces after the last \n */
    buf = NULL;
    sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    memset(&tcap, 0, sizeof(tcap));
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.disp_mode = DISPLAY_MODE_STANDARD;
    st.on_text_cb = cap_on_text;
    st.text_user = &tcap;

    const char *s2 = "quick thought\n</think>\n\n    indented\n";
    streamer_write(&st, s2, (int)strlen(s2));
    streamer_finish(&st);
    fflush(mem);

    /* 1 think row + 1 separator blank line + 1 "    indented\n" = 3 lines total */
    CHECK(streamer_total_lines(&st) == 3);
    CHECK(strcmp(tcap.buf, "    indented\n") == 0);
    CHECK(strstr(buf, "    indented") != NULL);
    fclose(mem);
    free(buf);

    /* 4. </think>   no-newline whitespace strips leading spaces; all-whitespace think stays clean */
    buf = NULL;
    sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    memset(&tcap, 0, sizeof(tcap));
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.disp_mode = DISPLAY_MODE_STANDARD;
    st.on_text_cb = cap_on_text;
    st.text_user = &tcap;

    streamer_write(&st, "  \n\n", 4);
    CHECK(st.think_rendered_lines == 0);
    streamer_write(&st, "</think>   Hello\n", 17);
    streamer_finish(&st);
    fflush(mem);

    CHECK(streamer_total_lines(&st) == 1);
    CHECK(strcmp(tcap.buf, "Hello\n") == 0);
    fclose(mem);
    free(buf);
}

static void test_pp_progress_two_tone_and_layers(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    memset(&st, 0, sizeof st);
    st.out = mem;
    st.tty = 1;
    st.pp_est_tps = 500.0;
    double now = streamer_now();

    /* 1. Slow batch (>= 500ms) with active layer progress: two-tone 20-col bar + detailed format */
    streamer_draw_pp_progress_ex(&st, 768, 2048, now - 0.8, 1024, 4096,
                                 512, 512, 12, 24, now - 0.6);
    fflush(mem);
    CHECK(strstr(buf, "512 (+ 512 \xc3\x97 12/24) / 2048") != NULL);
    CHECK(strstr(buf, "\033[36m") == NULL);
    CHECK(strstr(buf, "[pp [") == NULL);
    {
        const char *bs = strstr(buf, "[pp \033[48;5;");
        CHECK(bs != NULL);
        bs = strchr(bs, 'm');
        CHECK(bs != NULL);
        bs++;
        const char *be = strstr(bs, "\033[49m");
        CHECK(be != NULL);
        size_t bl = (size_t)(be - bs);
        char bar_only[256];
        CHECK(bl < sizeof bar_only);
        memcpy(bar_only, bs, bl);
        bar_only[bl] = 0;
        int n_solid = count_substr(bar_only, "\xe2\x96\x88");
        int n_active = count_substr(bar_only, "\xe2\x96\x84");
        int n_rem = count_substr(bar_only, " ");
        CHECK(n_solid == 8);
        CHECK(n_active == 7);
        CHECK(n_rem == 15);
        CHECK(n_solid + n_active + n_rem == 30);
    }

    /* 2. Fast batch (< 500ms): compact cur/total format, still renders vertical-fill active chunk */
    rewind(mem);
    buf[0] = 0;
    streamer_draw_pp_progress_ex(&st, 768, 2048, now - 0.1, 1024, 4096,
                                 512, 512, 12, 24, now - 0.1);
    fflush(mem);
    CHECK(strstr(buf, "768/2048") != NULL);
    CHECK(strstr(buf, "\xc3\x97") == NULL);
    CHECK(count_substr(buf, "\xe2\x96\x84") == 7);

    /* 3. Chunk completion (cur_layer == 0): no active vertical segment, solid fill + spaces */
    rewind(mem);
    buf[0] = 0;
    streamer_draw_pp_progress_ex(&st, 1024, 2048, now - 0.8, 1024, 4096,
                                 1024, 0, 0, 0, now - 0.8);
    fflush(mem);
    CHECK(strstr(buf, "1024/2048") != NULL);
    {
        const char *bs = strstr(buf, "[pp \033[48;5;");
        CHECK(bs != NULL);
        bs = strchr(bs, 'm');
        CHECK(bs != NULL);
        bs++;
        const char *be = strstr(bs, "\033[49m");
        CHECK(be != NULL);
        size_t bl = (size_t)(be - bs);
        char bar_only[256];
        CHECK(bl < sizeof bar_only);
        memcpy(bar_only, bs, bl);
        bar_only[bl] = 0;
        CHECK(count_substr(bar_only, "\xe2\x96\x88") == 15);
        CHECK(count_substr(bar_only, "\xe2\x96\x84") == 0);
        CHECK(count_substr(bar_only, "\xe2\x96\x81") == 0);
        CHECK(count_substr(bar_only, " ") == 15);
    }

    /* 4. Terminal width clamping prevents wrapping on narrow terminals */
    rewind(mem);
    buf[0] = 0;
    st.cols = 85;
    streamer_draw_pp_progress_ex(&st, 768, 2048, now - 0.8, 1024, 4096,
                                 512, 512, 12, 24, now - 0.6);
    fflush(mem);
    const char *line_start = strstr(buf, "[pp ");
    CHECK(line_start != NULL);
    const char *line_end = strstr(line_start, "\033[0m");
    CHECK(line_end != NULL);
    int vis_w = utf8_visible_cols(line_start, (int)(line_end - line_start));
    CHECK(vis_w <= st.cols);
    {
        const char *bs = line_start + 4;
        const char *be = strchr(bs, ' ');
        CHECK(be != NULL);
        size_t bl = (size_t)(be - bs);
        char bar_only[256];
        CHECK(bl < sizeof bar_only);
        memcpy(bar_only, bs, bl);
        bar_only[bl] = 0;
        int clamped_bar = count_substr(bar_only, "\xe2\x96\x88") +
                          count_substr(bar_only, "\xe2\x96\x84") +
                          count_substr(bar_only, "\xe2\x96\x81");
        CHECK(clamped_bar > 0 && clamped_bar < 20);
    }

    fclose(mem);
    free(buf);
}

static void test_streamer_format_vbar(void) {
    char bar[256];
    static const char *const vbars[9] = {
        " ",
        "\xe2\x96\x81", "\xe2\x96\x82", "\xe2\x96\x83", "\xe2\x96\x84",
        "\xe2\x96\x85", "\xe2\x96\x86", "\xe2\x96\x87", "\xe2\x96\x88"
    };

    /* 1. Completed + vertically rising active span (lv = 0..8) + empty remainder */
    for (int lv = 0; lv <= 8; lv++) {
        streamer_format_vbar(bar, sizeof bar, 20, 0.25, 0.50, lv);
        CHECK(utf8_visible_cols(bar, (int)strlen(bar)) == 20);
        int n_solid = count_substr(bar, "\xe2\x96\x88");
        int n_rem = count_substr(bar, " ");
        if (lv == 0) {
            CHECK(n_solid == 5);
            CHECK(n_rem == 15);
        } else if (lv == 8) {
            CHECK(n_solid == 10);
            CHECK(n_rem == 10);
        } else {
            CHECK(n_solid == 5);
            CHECK(count_substr(bar, vbars[lv]) == 5);
            CHECK(n_rem == 10);
        }
    }

    /* 2. Sub-column active span still gets at least 1 active col when solid_cols < bar_width */
    streamer_format_vbar(bar, sizeof bar, 20, 0.25, 0.26, 4);
    CHECK(utf8_visible_cols(bar, (int)strlen(bar)) == 20);
    CHECK(count_substr(bar, "\xe2\x96\x88") == 5);
    CHECK(count_substr(bar, "\xe2\x96\x84") == 1);
    CHECK(count_substr(bar, " ") == 14);

    /* 3. Edge clamping: out-of-range fractions, levels, inverted active_end, zero width */
    streamer_format_vbar(bar, sizeof bar, 20, -0.5, 1.5, 99);
    CHECK(utf8_visible_cols(bar, (int)strlen(bar)) == 20);
    CHECK(count_substr(bar, "\xe2\x96\x88") == 20);

    streamer_format_vbar(bar, sizeof bar, 20, 0.5, 0.2, -3);
    CHECK(utf8_visible_cols(bar, (int)strlen(bar)) == 20);
    CHECK(count_substr(bar, "\xe2\x96\x88") == 10);
    CHECK(count_substr(bar, " ") == 10);

    streamer_format_vbar(bar, sizeof bar, 20, 1.2, 1.5, 4);
    CHECK(utf8_visible_cols(bar, (int)strlen(bar)) == 20);
    CHECK(count_substr(bar, "\xe2\x96\x88") == 20);

    streamer_format_vbar(bar, sizeof bar, 0, 0.5, 0.8, 4);
    CHECK(bar[0] == '\0');

    /* 4. Monotonic chunk-end transition: lv=8 at chunk end == lv=0 at next chunk start */
    char bar_end[256], bar_next[256];
    streamer_format_vbar(bar_end, sizeof bar_end, 20, 0.0, 512.0 / 1500.0, 8);
    streamer_format_vbar(bar_next, sizeof bar_next, 20, 512.0 / 1500.0, 512.0 / 1500.0, 0);
    CHECK(count_substr(bar_end, "\xe2\x96\x88") == 7);
    CHECK(count_substr(bar_next, "\xe2\x96\x88") == 7);
    CHECK(strcmp(bar_end, bar_next) == 0);

    /* 5. streamer_format_vbar_smooth() monotonicity across 0.00..1.00 */
    int prev_score = -1;
    for (int i = 0; i <= 200; i++) {
        double frac = (double)i / 200.0;
        streamer_format_vbar_smooth(bar, sizeof bar, 20, frac);
        CHECK(utf8_visible_cols(bar, (int)strlen(bar)) == 20);
        int n_solid = count_substr(bar, "\xe2\x96\x88");
        int active_lv = 0;
        for (int lv = 1; lv <= 7; lv++) {
            if (count_substr(bar, vbars[lv]) > 0) {
                CHECK(count_substr(bar, vbars[lv]) == 1);
                active_lv = lv;
            }
        }
        int score = n_solid * 8 + active_lv;
        CHECK(score >= prev_score);
        prev_score = score;
        if (i == 0) CHECK(score == 0);
        if (i == 200) CHECK(score == 20 * 8);
    }

    /* 6. streamer_vbar_bg() returns dark/light ANSI background codes */
    CHECK(strcmp(streamer_vbar_bg(0), "\033[48;5;236m") == 0);
    CHECK(strcmp(streamer_vbar_bg(1), "\033[48;5;254m") == 0);
}

static void test_live_edit_and_write_diff_preview(void) {
    /* 1. Streaming edit: old_text arrives first (red -), then new_text (green + word diff) */
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.disp_mode = DISPLAY_MODE_STANDARD;
    st.cols = 80;
    tool_renderer tr;
    tool_renderer_init(&tr, &st);

    tool_renderer_update_stream(&tr,
        "<tool_call>\n<function=edit>\n"
        "<parameter=path>src/app.c</parameter>\n"
        "<parameter=start_line>42</parameter>\n"
        "<parameter=old_text>int val = old_fn(x);");
    fflush(mem);
    CHECK(strstr(buf, "edit") != NULL);
    CHECK(strstr(buf, "src/app.c") != NULL);
    CHECK(strstr(buf, " 42 ") != NULL);
    CHECK(strstr(buf, "\033[31m-\033[0m") != NULL);
    CHECK(strstr(buf, "old_fn") != NULL);
    CHECK(strstr(buf, "\033[0m\n") != NULL);

    /* Now new_text streams in */
    tool_renderer_update_stream(&tr,
        "<tool_call>\n<function=edit>\n"
        "<parameter=path>src/app.c</parameter>\n"
        "<parameter=start_line>42</parameter>\n"
        "<parameter=old_text>int val = old_fn(x);</parameter>\n"
        "<parameter=new_text>int val = new_fn(x);</parameter>\n"
        "</function>\n</tool_call>");
    tool_renderer_finish(&tr);
    fflush(mem);
    CHECK(strstr(buf, "\033[32m+\033[0m") != NULL);
    CHECK(strstr(buf, "\033[1mnew_fn") != NULL);
    fclose(mem);
    free(buf);

    /* 2. write_file in STANDARD mode caps at 14 lines; FULL mode shows all lines */
    tool_call tc;
    memset(&tc, 0, sizeof tc);
    tool_call_set_func(&tc, "write_file", 10);
    const char *path = "build/nonexistent_pretty_diff_test.txt";
    tool_call_add_param(&tc, "path", 4, path, strlen(path));
    const char *twenty_lines =
        "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12\n13\n14\n15\n16\n17\n18\n19\n20\n";
    tool_call_add_param(&tc, "content", 7, twenty_lines, strlen(twenty_lines));

    const char *result = "ok: created 'build/nonexistent_pretty_diff_test.txt' (20 lines, 51 bytes)";
    buf = NULL; sz = 0;
    mem = open_memstream(&buf, &sz);
    render_compact_tool_line(mem, &tc, result);
    fclose(mem);
    CHECK(strstr(buf, "(20 lines, buffered)") != NULL);
    free(buf);

    buf = NULL; sz = 0;
    mem = open_memstream(&buf, &sz);
    int lines_std = streamer_render_tool_call(mem, 80, DISPLAY_MODE_STANDARD, &tc, result);
    fflush(mem);
    CHECK(lines_std > 10);
    CHECK(strstr(buf, "+6 more lines") != NULL);
    CHECK(strstr(buf, "\033[32m+\033[0m") != NULL);
    fclose(mem);
    free(buf);

    buf = NULL; sz = 0;
    mem = open_memstream(&buf, &sz);
    int lines_full = streamer_render_tool_call(mem, 80, DISPLAY_MODE_FULL, &tc, result);
    fflush(mem);
    CHECK(lines_full >= 21);
    CHECK(strstr(buf, "more lines") == NULL);
    CHECK(strstr(buf, " 20 ") != NULL);
    fclose(mem);
    free(buf);
    tool_call_free(&tc);
}

static void test_themed_tool_rerender_and_refresh(void) {
    /* Refresh respects COLORFGBG in non-tty test environment */
    const char *orig_cfg = getenv("COLORFGBG");
    char *saved_cfg = orig_cfg ? strdup(orig_cfg) : NULL;

    setenv("COLORFGBG", "15;0", 1);
    CHECK(streamer_refresh_light_theme() == 0);
    CHECK(streamer_detect_light_theme() == 0);

    setenv("COLORFGBG", "0;15", 1);
    CHECK(streamer_refresh_light_theme() == 1);
    CHECK(streamer_detect_light_theme() == 1);

    if (saved_cfg) {
        setenv("COLORFGBG", saved_cfg, 1);
        free(saved_cfg);
    } else {
        unsetenv("COLORFGBG");
    }
    streamer_refresh_light_theme();

    /* streamer_render_tool_call_themed renders distinct light/dark diff palettes */
    tool_call tc;
    memset(&tc, 0, sizeof tc);
    tool_call_set_func(&tc, "edit", 4);
    tool_call_add_param(&tc, "path", 4, "src/demo.c", 10);
    tool_call_add_param(&tc, "old_text", 8, "int a = 1;\n", 11);
    tool_call_add_param(&tc, "new_text", 8, "int a = 2;\n", 11);

    char *buf_light = NULL; size_t sz_light = 0;
    FILE *ml = open_memstream(&buf_light, &sz_light);
    int lines_l = streamer_render_tool_call_themed(ml, 80, 1, DISPLAY_MODE_STANDARD, &tc, "ok", NULL);
    fflush(ml);
    fclose(ml);

    char *buf_dark = NULL; size_t sz_dark = 0;
    FILE *md = open_memstream(&buf_dark, &sz_dark);
    int lines_d = streamer_render_tool_call_themed(md, 80, 0, DISPLAY_MODE_STANDARD, &tc, "ok", NULL);
    fflush(md);
    fclose(md);

    CHECK(lines_l > 2);
    CHECK(lines_l == lines_d);
    CHECK(strcmp(buf_light, buf_dark) != 0);
    CHECK(strstr(buf_light, "48;2;255;220;220;38;2;55;15;15m") != NULL);
    CHECK(strstr(buf_light, "48;2;218;245;218;38;2;15;55;15m") != NULL);
    CHECK(strstr(buf_dark, "48;2;72;28;28;38;2;245;215;215m") != NULL);
    CHECK(strstr(buf_dark, "48;2;24;68;32;38;2;215;245;215m") != NULL);

    free(buf_light);
    free(buf_dark);
    tool_call_free(&tc);

    /* edit preview on existing file includes +-1 surrounding context line */
    const char *tmp_path = "build/xellm_test_edit_ctx.txt";
    FILE *tf = fopen(tmp_path, "w");
    CHECK(tf != NULL);
    fputs("ctx_far_before\nctx_before\ntarget_old\nctx_after\nctx_far_after\n", tf);
    fclose(tf);

    tool_call etc;
    memset(&etc, 0, sizeof etc);
    tool_call_set_func(&etc, "edit", 4);
    tool_call_add_param(&etc, "path", 4, tmp_path, strlen(tmp_path));
    tool_call_add_param(&etc, "old_text", 8, "target_old\n", 11);
    tool_call_add_param(&etc, "new_text", 8, "target_new\n", 11);

    char *ebuf = NULL; size_t esz = 0;
    FILE *em = open_memstream(&ebuf, &esz);
    streamer_render_tool_call_themed(em, 80, 0, DISPLAY_MODE_STANDARD, &etc, "ok", NULL);
    fflush(em);
    fclose(em);

    CHECK(strstr(ebuf, "ctx_before") != NULL);
    CHECK(strstr(ebuf, "ctx_after") != NULL);
    CHECK(strstr(ebuf, "ctx_far_before") == NULL);
    CHECK(strstr(ebuf, "ctx_far_after") == NULL);
    CHECK(strstr(ebuf, "  2 ") != NULL);
    CHECK(strstr(ebuf, "  3 ") != NULL);
    CHECK(strstr(ebuf, "  4 ") != NULL);

    free(ebuf);

    /* FULL mode also includes +-1 context + real line numbers */
    ebuf = NULL; esz = 0;
    em = open_memstream(&ebuf, &esz);
    streamer_render_tool_call_themed(em, 80, 0, DISPLAY_MODE_FULL, &etc, "ok", NULL);
    fflush(em);
    fclose(em);
    CHECK(strstr(ebuf, "ctx_before") != NULL);
    CHECK(strstr(ebuf, "ctx_after") != NULL);
    CHECK(strstr(ebuf, "  2 ") != NULL);
    free(ebuf);

    /* COMPACT mode renders compact 1-line summary with 0 context lines */
    ebuf = NULL; esz = 0;
    em = open_memstream(&ebuf, &esz);
    int lines_cmp = streamer_render_tool_call_themed(em, 80, 0, DISPLAY_MODE_COMPACT, &etc, "ok", NULL);
    fflush(em);
    fclose(em);
    CHECK(lines_cmp == 1);
    CHECK(strstr(ebuf, "edit") != NULL);
    CHECK(strstr(ebuf, "ctx_before") == NULL);
    CHECK(strstr(ebuf, "ctx_after") == NULL);
    free(ebuf);
    tool_call_free(&etc);

    /* Mid-line old_text without leading/trailing newlines still gets +-1 context */
    FILE *tf2 = fopen(tmp_path, "w");
    CHECK(tf2 != NULL);
    fputs("l1\nl2\nl3\nl4\nctx_b\nprefix old_mid suffix\nctx_a\n", tf2);
    fclose(tf2);

    tool_call mtc;
    memset(&mtc, 0, sizeof mtc);
    tool_call_set_func(&mtc, "edit", 4);
    tool_call_add_param(&mtc, "path", 4, tmp_path, strlen(tmp_path));
    tool_call_add_param(&mtc, "old_text", 8, "old_mid", 7);
    tool_call_add_param(&mtc, "new_text", 8, "new_mid", 7);

    ebuf = NULL; esz = 0;
    em = open_memstream(&ebuf, &esz);
    streamer_render_tool_call_themed(em, 80, 0, DISPLAY_MODE_STANDARD, &mtc, "ok", NULL);
    fflush(em);
    fclose(em);
    CHECK(strstr(ebuf, "ctx_b") != NULL);
    CHECK(strstr(ebuf, "ctx_a") != NULL);
    CHECK(strstr(ebuf, "  5 ") != NULL);
    CHECK(strstr(ebuf, "  6 ") != NULL);
    CHECK(strstr(ebuf, "  7 ") != NULL);
    free(ebuf);
    tool_call_free(&mtc);

    /* Streaming edit with old_text-only does not match file or glitch with context/word-diff */
    ebuf = NULL; esz = 0;
    em = open_memstream(&ebuf, &esz);
    chat_streamer est;
    streamer_init(&est, em, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    est.disp_mode = DISPLAY_MODE_STANDARD;
    est.cols = 80;
    tool_renderer etr;
    tool_renderer_init(&etr, &est);

    char stream_xml[512];
    snprintf(stream_xml, sizeof stream_xml,
             "<tool_call>\n<function=edit>\n"
             "<parameter=path>%s</parameter>\n"
             "<parameter=old_text>old_mid", tmp_path);
    tool_renderer_update_stream(&etr, stream_xml);
    fflush(em);
    CHECK(strstr(ebuf, "\033[31m-\033[0m") != NULL);
    CHECK(strstr(ebuf, "old_mid") != NULL);
    CHECK(strstr(ebuf, "ctx_b") == NULL);
    CHECK(strstr(ebuf, "ctx_a") == NULL);
    CHECK(strstr(ebuf, "  5 ") == NULL);

    snprintf(stream_xml, sizeof stream_xml,
             "<tool_call>\n<function=edit>\n"
             "<parameter=path>%s</parameter>\n"
             "<parameter=old_text>old_mid</parameter>\n"
             "<parameter=new_text>new_mid</parameter>\n"
             "</function>\n</tool_call>", tmp_path);
    tool_renderer_update_stream(&etr, stream_xml);
    tool_renderer_finish(&etr);
    fflush(em);
    CHECK(strstr(ebuf, "ctx_b") != NULL);
    CHECK(strstr(ebuf, "ctx_a") != NULL);
    CHECK(strstr(ebuf, "  6 ") != NULL);
    CHECK(strstr(ebuf, "\033[32m+\033[0m") != NULL);
    fclose(em);
    free(ebuf);

    remove(tmp_path);
}

static void test_inkling2_post_tool_think_no_leak(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    streamer_set_think_tags(&st, "<|content_thinking|>", "<|end_message|>");
    CHECK(st.in_think == 0);

    const char *turn1 = "<|content_thinking|>First thought<|end_message|>"
                        "<|message_model|><|content_text|>Checking structure.<|end_message|>"
                        "<|message_model|>";
    streamer_write(&st, turn1, (int)strlen(turn1));
    CHECK(st.in_think == 0);

    streamer_on_tool_call_start(&st);
    CHECK(st.in_think == 0);

    /* Inkling2 post-tool prefill ends with <|message_model|>, so resume_think is 0 */
    streamer_on_tool_call_end(&st, 0, 40, 500.0);
    CHECK(st.in_think == 0);

    const char *turn2 = "<|content_thinking|>Analyzing tool output<|end_message|>"
                        "<|message_model|><|content_text|>Done.<|end_message|>";
    streamer_write(&st, turn2, (int)strlen(turn2));
    CHECK(st.in_think == 0);

    streamer_finish(&st);
    fflush(mem);

    CHECK(strstr(buf, "<|content_thinking|>") == NULL);
    CHECK(strstr(buf, "<|content_text|>") == NULL);
    CHECK(strstr(buf, "<|message_model|>") == NULL);
    CHECK(strstr(buf, "<|end_message|>") == NULL);
    CHECK(strstr(buf, "Checking structure.") != NULL);
    CHECK(strstr(buf, "Done.") != NULL);

    fclose(mem);
    free(buf);
}

static void test_inkling2_tool_card_no_leaked_name(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    streamer_set_think_tags(&st, "<|content_thinking|>", "<|end_message|>");

    const char *pre = "<|content_text|>Inspecting structure.<|end_message|><|message_model|>";
    streamer_write(&st, pre, (int)strlen(pre));
    streamer_on_tool_call_start(&st);

    tool_renderer tr;
    tool_renderer_init(&tr, &st);
    tool_renderer_update_stream(&tr, "<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"src/main.c\"}}<|end_message|>");
    tool_renderer_finish(&tr);

    streamer_on_tool_call_end(&st, 0, 20, 400.0);
    streamer_on_tool_call_start(&st);

    tool_renderer tr2;
    tool_renderer_init(&tr2, &st);
    tool_renderer_update_stream(&tr2, "<|content_invoke_tool_json|>{\"name\":\"glob_files\",\"args\":{\"pattern\":\"*.c\"}}<|end_message|>");
    tool_renderer_finish(&tr2);

    streamer_finish(&st);
    fflush(mem);

    const char *txt = strstr(buf, "Inspecting structure.");
    CHECK(txt != NULL);
    /* No leaked "read" immediately attached to "Inspecting structure." */
    CHECK(strstr(buf, "structure.read") == NULL);
    CHECK(strstr(buf, "<|content_text|>") == NULL);
    CHECK(strstr(buf, "<|message_model|>") == NULL);
    CHECK(strstr(buf, "<|end_message|>") == NULL);
    CHECK(strstr(buf, "read") != NULL);
    CHECK(strstr(buf, "glob_files") != NULL);

    fclose(mem);
    free(buf);
}

static void test_display_spec_highlighting(void) {
    /* 1. Palette matrix: light/dark x normal/dim x none/ngram/mtp/ngram_match */
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_NONE, 0, 0), "") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_NONE, 1, 1), "") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_NGRAM, 1, 0), "\033[48;2;255;205;145m") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_NGRAM, 1, 1), "\033[48;2;252;222;185m") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_MTP, 1, 0), "\033[48;2;222;246;224m") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_MTP, 1, 1), "\033[48;2;237;248;238m") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_NGRAM_MATCH, 1, 0), "\033[48;2;255;240;185m") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_NGRAM_MATCH, 1, 1), "\033[48;2;255;245;210m") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_NGRAM, 0, 0), "\033[48;2;96;58;18m") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_NGRAM, 0, 1), "\033[48;2;72;44;16m") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_MTP, 0, 0), "\033[48;2;26;58;32m") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_MTP, 0, 1), "\033[48;2;22;44;26m") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_NGRAM_MATCH, 0, 0), "\033[48;2;64;52;20m") == 0);
    CHECK(strcmp(streamer_spec_bg(SPEC_SRC_NGRAM_MATCH, 0, 1), "\033[48;2;48;40;18m") == 0);
    for (int l = 0; l <= 1; l++) {
        for (int d = 0; d <= 1; d++) {
            const char *ng = streamer_spec_bg(SPEC_SRC_NGRAM, l, d);
            const char *mt = streamer_spec_bg(SPEC_SRC_MTP, l, d);
            const char *nm = streamer_spec_bg(SPEC_SRC_NGRAM_MATCH, l, d);
            CHECK(ng[0] && mt[0] && nm[0]);
            CHECK(strcmp(ng, mt) != 0 && strcmp(ng, nm) != 0 && strcmp(mt, nm) != 0);

            CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_NONE, l, d, 1), "") == 0);
            const char *cng = streamer_spec_bg_ex(SPEC_SRC_NGRAM, l, d, 1);
            const char *cmt = streamer_spec_bg_ex(SPEC_SRC_MTP, l, d, 1);
            const char *cnm = streamer_spec_bg_ex(SPEC_SRC_NGRAM_MATCH, l, d, 1);
            CHECK(cng[0] && cmt[0] && cnm[0]);
            CHECK(strcmp(cng, cmt) != 0 && strcmp(cng, cnm) != 0 && strcmp(cmt, cnm) != 0);
            CHECK(strcmp(cng, ng) != 0 && strcmp(cmt, mt) != 0 && strcmp(cnm, nm) != 0);
        }
    }
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_NGRAM, 1, 0, 1), "\033[48;2;246;223;198m") == 0);
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_NGRAM, 1, 1, 1), "\033[48;2;242;230;216m") == 0);
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_MTP, 1, 0, 1), "\033[48;2;228;241;229m") == 0);
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_MTP, 1, 1, 1), "\033[48;2;234;240;234m") == 0);
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_NGRAM_MATCH, 1, 0, 1), "\033[48;2;246;241;230m") == 0);
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_NGRAM_MATCH, 1, 1, 1), "\033[48;2;243;241;234m") == 0);
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_NGRAM, 0, 0, 1), "\033[48;2;70;54;38m") == 0);
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_NGRAM, 0, 1, 1), "\033[48;2;53;43;33m") == 0);
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_MTP, 0, 0, 1), "\033[48;2;36;55;45m") == 0);
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_MTP, 0, 1, 1), "\033[48;2;30;44;38m") == 0);
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_NGRAM_MATCH, 0, 0, 1), "\033[48;2;51;47;39m") == 0);
    CHECK(strcmp(streamer_spec_bg_ex(SPEC_SRC_NGRAM_MATCH, 0, 1, 1), "\033[48;2;40;37;33m") == 0);

    /* 2. Formatted mode: <think> + normal text + newline + bold + inline code + fenced code block */
    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        chat_streamer st;
        streamer_init(&st, mem, 1, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
        st.cols = 80;
        st.is_light = 0;
        st.display_spec = 1;
        st.disp_mode = DISPLAY_MODE_FULL;

        streamer_write_ex(&st, "<think>base ", 12, SPEC_SRC_NONE);
        streamer_write_ex(&st, "ng_think ", 9, SPEC_SRC_NGRAM);
        streamer_write_ex(&st, "mtp_think", 9, SPEC_SRC_MTP);
        streamer_write_ex(&st, "</think>\n", 9, SPEC_SRC_NONE);

        streamer_write_ex(&st, "plain ", 6, SPEC_SRC_NONE);
        streamer_write_ex(&st, "ngram", 5, SPEC_SRC_NGRAM);
        streamer_write_ex(&st, "\n", 1, SPEC_SRC_NGRAM);
        streamer_write_ex(&st, "**", 2, SPEC_SRC_NONE);
        streamer_write_ex(&st, "bold_mtp", 8, SPEC_SRC_MTP);
        streamer_write_ex(&st, "** `", 4, SPEC_SRC_NONE);
        streamer_write_ex(&st, "ic_ng", 5, SPEC_SRC_NGRAM);
        streamer_write_ex(&st, "_base`\n", 7, SPEC_SRC_NONE);

        /* Fenced code block with mixed NONE, MTP, NGRAM, and trailing NONE */
        streamer_write_ex(&st, "```c\n", 5, SPEC_SRC_NONE);
        streamer_write_ex(&st, "int ", 4, SPEC_SRC_NONE);
        streamer_write_ex(&st, "x", 1, SPEC_SRC_MTP);
        streamer_write_ex(&st, " = ", 3, SPEC_SRC_NONE);
        streamer_write_ex(&st, "42", 2, SPEC_SRC_NGRAM);
        streamer_write_ex(&st, ";\n", 2, SPEC_SRC_NONE);
        streamer_write_ex(&st, "```\n", 4, SPEC_SRC_NONE);
        streamer_finish(&st);
        fflush(mem);

        /* Dim spec bg inside thinking block */
        CHECK(strstr(buf, "\033[48;2;72;44;16mng_think \033[49m") != NULL);
        CHECK(strstr(buf, "\033[48;2;22;44;26mmtp_think\033[49m") != NULL);
        /* Normal spec bg outside thinking, closed before \n */
        CHECK(strstr(buf, "\033[48;2;96;58;18mngram\033[49m") != NULL);
        /* Bold preserves spec bg */
        CHECK(strstr(buf, "\033[48;2;26;58;32mbold_mtp\033[49m") != NULL);
        /* Inline code applies blended spec bg on top of code_style and restores code_style (not \033[49m) */
        CHECK(strstr(buf, "\033[48;2;70;54;38mic_ng" CODE_STYLE_DARK "_base" CODE_RESET) != NULL);
        /* Fenced code block applies blended spec bg on top of code_style and restores code_style */
        const char *cb_mtp = strstr(buf, "\033[48;2;36;55;45mx" CODE_STYLE_DARK);
        CHECK(cb_mtp != NULL);
        const char *cb_ng = cb_mtp ? strstr(cb_mtp, "\033[48;2;70;54;38m42" CODE_STYLE_DARK) : NULL;
        CHECK(cb_ng != NULL);
        /* Code block resets cleanly before \n (code_reset appears before \r\n) */
        const char *cb_reset = strstr(cb_ng, CODE_RESET);
        const char *cb_nl = strstr(cb_ng, "\n");
        CHECK(cb_reset != NULL && cb_nl != NULL && cb_reset < cb_nl);
        /* No bg bleed across \n: \033[49m must appear before \r\n */
        const char *ng = strstr(buf, "\033[48;2;96;58;18mngram\033[49m");
        CHECK(ng != NULL);
        const char *nl_after = strstr(ng, "\n");
        CHECK(nl_after != NULL && nl_after > ng + 5);

        fclose(mem);
        free(buf);
    }

    /* 3. --raw mode: highlights <think> tags/body and normal text */
    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        chat_streamer st;
        streamer_init(&st, mem, 1, 0, 1, 0, 0.0, 4096, NULL, NULL, streamer_now());
        st.cols = 80;
        st.is_light = 1;
        st.display_spec = 1;

        streamer_write_ex(&st, "<think>", 7, SPEC_SRC_NGRAM);
        streamer_write_ex(&st, "raw_mtp", 7, SPEC_SRC_MTP);
        streamer_write_ex(&st, "</think>", 8, SPEC_SRC_NGRAM);
        streamer_write_ex(&st, "out\n", 4, SPEC_SRC_MTP);
        streamer_finish(&st);
        fflush(mem);

        CHECK(strstr(buf, "\033[48;2;252;222;185m<think>\033[49m") != NULL);
        CHECK(strstr(buf, "\033[48;2;237;248;238mraw_mtp\033[49m") != NULL);
        CHECK(strstr(buf, "\033[48;2;252;222;185m</think>\033[49m") != NULL);
        CHECK(strstr(buf, "\033[48;2;222;246;224mout\033[49m") != NULL);

        fclose(mem);
        free(buf);
    }

    /* 4. streamer_mark_recent_src: upgrades SPEC_SRC_NONE without overwriting earlier accepted tokens */
    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        chat_streamer st;
        streamer_init(&st, mem, 1, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
        st.cols = 80;
        st.is_light = 0;
        st.display_spec = 1;
        st.disp_mode = DISPLAY_MODE_FULL;

        streamer_write_ex(&st, "<think>", 7, SPEC_SRC_NONE);
        streamer_write_ex(&st, "mtp", 3, SPEC_SRC_MTP);
        streamer_write_ex(&st, "trig", 4, SPEC_SRC_NONE);
        /* Mark last 6 bytes (covers "trig" and tail of "mtp"): only "trig" should become NGRAM_MATCH */
        streamer_mark_recent_src(&st, 6, SPEC_SRC_NGRAM_MATCH);
        CHECK(st.think_src != NULL && st.think_len == 7);
        CHECK(st.think_src[0] == SPEC_SRC_MTP);
        CHECK(st.think_src[1] == SPEC_SRC_MTP);
        CHECK(st.think_src[2] == SPEC_SRC_MTP);
        CHECK(st.think_src[3] == SPEC_SRC_NGRAM_MATCH);
        CHECK(st.think_src[4] == SPEC_SRC_NGRAM_MATCH);
        CHECK(st.think_src[5] == SPEC_SRC_NGRAM_MATCH);
        CHECK(st.think_src[6] == SPEC_SRC_NGRAM_MATCH);
        streamer_write_ex(&st, "draft", 5, SPEC_SRC_NGRAM);
        streamer_write_ex(&st, "</think>\n", 9, SPEC_SRC_NONE);
        streamer_finish(&st);
        fflush(mem);

        CHECK(strstr(buf, "\033[48;2;48;40;18mtrig\033[49m") != NULL);
        CHECK(strstr(buf, "\033[48;2;72;44;16mdraft\033[49m") != NULL);

        fclose(mem);
        free(buf);
    }

    /* 5. streamer_render_markdown_slice_src inside inline code */
    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        markdown_palette pal = streamer_get_palette(0, 0);
        const char *line = "`a_b`";
        const uint8_t src[5] = { SPEC_SRC_NONE, SPEC_SRC_NGRAM_MATCH, SPEC_SRC_NONE, SPEC_SRC_MTP, SPEC_SRC_NONE };
        streamer_render_markdown_slice_src(mem, line, src, 5, &pal, 1, 0);
        fflush(mem);
        CHECK(strstr(buf, CODE_STYLE_DARK "\033[48;2;51;47;39ma" CODE_STYLE_DARK "_" "\033[48;2;36;55;45mb" CODE_RESET) != NULL);
        fclose(mem);
        free(buf);
    }

    /* 6. Live tail redraw outside <think>: single-line Markdown prose */
    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        chat_streamer st;
        streamer_init(&st, mem, 1, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
        st.cols = 80;
        st.is_light = 0;
        st.display_spec = 1;

        streamer_write_ex(&st, "mtp ", 4, SPEC_SRC_MTP);
        streamer_write_ex(&st, "**trig**", 8, SPEC_SRC_NONE);
        fflush(mem);
        size_t before_mark = sz;

        streamer_mark_recent_src(&st, 10, SPEC_SRC_NGRAM_MATCH);
        fflush(mem);
        const char *redraw = buf + before_mark;
        CHECK(strstr(redraw, "\r\033[J") != NULL);
        CHECK(strstr(redraw, "\033[48;2;64;52;20mtrig\033[49m") != NULL);
        CHECK(st.md_tail[1].src[0] == SPEC_SRC_MTP);
        CHECK(st.md_tail[1].src[6] == SPEC_SRC_NGRAM_MATCH);

        streamer_finish(&st);
        fclose(mem);
        free(buf);
    }

    /* 7. Live tail redraw outside <think>: cross-line trigger (md_tail[0] -> md_tail[1]) */
    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        chat_streamer st;
        streamer_init(&st, mem, 1, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
        st.cols = 80;
        st.is_light = 0;
        st.display_spec = 1;

        streamer_write_ex(&st, "first line_a\nline_b", 19, SPEC_SRC_NONE);
        fflush(mem);
        size_t before_mark = sz;

        /* Last 13 bytes = "line_a\nline_b" */
        streamer_mark_recent_src(&st, 13, SPEC_SRC_NGRAM_MATCH);
        fflush(mem);
        const char *redraw = buf + before_mark;
        CHECK(strstr(redraw, "\033[1A\r\033[J") != NULL);
        const char *la = strstr(redraw, "\033[48;2;64;52;20mline_a\033[49m");
        CHECK(la != NULL);
        const char *lb = la ? strstr(la, "\033[48;2;64;52;20mline_b\033[49m") : NULL;
        CHECK(lb != NULL);

        streamer_finish(&st);
        fclose(mem);
        free(buf);
    }

    /* 8. Live tail redraw outside <think>: inside fenced code block */
    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        chat_streamer st;
        streamer_init(&st, mem, 1, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
        st.cols = 80;
        st.is_light = 0;
        st.display_spec = 1;

        streamer_write_ex(&st, "```python\n", 10, SPEC_SRC_NONE);
        streamer_write_ex(&st, "def foo():", 10, SPEC_SRC_NONE);
        fflush(mem);
        size_t before_mark = sz;

        streamer_mark_recent_src(&st, 6, SPEC_SRC_NGRAM_MATCH);
        fflush(mem);
        const char *redraw = buf + before_mark;
        CHECK(strstr(redraw, "\r\033[J") != NULL);
        CHECK(strstr(redraw, CODE_STYLE_DARK "def \033[48;2;51;47;39mfoo():") != NULL);

        streamer_finish(&st);
        fclose(mem);
        free(buf);
    }
}

static void test_fenced_code_block_header_and_padding(void) {
    /* 1. Fenced code block with language tag emits own top header line (+1 line) */
    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        term_line_tracker lt = {0};
        chat_streamer st;
        streamer_init(&st, mem, 1, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
        st.cols = 20;
        st.lines = &lt;

        const char *md = "```python\nprint(1)\n```\n";
        streamer_write(&st, md, (int)strlen(md));
        streamer_finish(&st);
        fflush(mem);

        const char *hdr = strstr(buf, "\033[2m python \033[22m");
        const char *body = strstr(buf, "print(1)");
        CHECK(hdr != NULL);
        CHECK(body != NULL);
        CHECK(hdr < body);
        /* Header line must end with a newline before the first code line */
        const char *nl_after_hdr = strchr(hdr, '\n');
        CHECK(nl_after_hdr != NULL && nl_after_hdr < body);

        /* 1 header line + 1 code line = 2 lines */
        CHECK(streamer_total_lines(&st) == 2);
        CHECK(streamer_conv_lines(&st) == 2);
        CHECK(lt.count == 2);
        CHECK(lt.widths[0] == 8); /* " python " */
        CHECK(lt.widths[1] == 8); /* "print(1)" */

        line_tracker_free(&lt);
        fclose(mem);
        free(buf);
    }

    /* 2. Bare fenced code block without language tag emits no extra header line */
    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        term_line_tracker lt = {0};
        chat_streamer st;
        streamer_init(&st, mem, 1, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
        st.cols = 20;
        st.lines = &lt;

        const char *md = "```\nprint(1)\n```\n";
        streamer_write(&st, md, (int)strlen(md));
        streamer_finish(&st);
        fflush(mem);

        CHECK(strstr(buf, "\033[22m") == NULL);
        CHECK(strstr(buf, "print(1)") != NULL);
        CHECK(streamer_total_lines(&st) == 1);
        CHECK(streamer_conv_lines(&st) == 1);
        CHECK(lt.count == 1);
        CHECK(lt.widths[0] == 8);

        line_tracker_free(&lt);
        fclose(mem);
        free(buf);
    }

    /* 3. Code block wraps at cols - 1 (1-space right padding) */
    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        term_line_tracker lt = {0};
        chat_streamer st;
        streamer_init(&st, mem, 1, 0, 0, 0, 0.0, 4096, NULL, NULL, streamer_now());
        st.cols = 10;
        st.lines = &lt;

        /* 10 chars 'abcdefghij': with cols=10 and 1-space right padding (wrap at col >= 9),
         * 'abcdefghi' (9 chars) fits on line 1, 'j' wraps to line 2. */
        const char *md = "```\nabcdefghij\n```\n";
        streamer_write(&st, md, (int)strlen(md));
        streamer_finish(&st);
        fflush(mem);

        CHECK(streamer_total_lines(&st) == 2);
        CHECK(lt.count == 2);
        CHECK(lt.widths[0] == 9);
        CHECK(lt.widths[1] == 1);

        line_tracker_free(&lt);
        fclose(mem);
        free(buf);
    }
}

static void test_tool_renderer_orig_cache(void) {
    char p1[] = "build/xellm_tr_cache_1_XXXXXX";
    char p2[] = "build/xellm_tr_cache_2_XXXXXX";
    int fd1 = mkstemp(p1);
    int fd2 = mkstemp(p2);
    CHECK(fd1 >= 0 && fd2 >= 0);

    FILE *f1 = fdopen(fd1, "w");
    FILE *f2 = fdopen(fd2, "w");
    CHECK(f1 != NULL && f2 != NULL);
    fputs("line1\nold_a\nline3\n", f1);
    fputs("alpha\nold_b\ngamma\n", f2);
    fclose(f1);
    fclose(f2);

    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.disp_mode = DISPLAY_MODE_STANDARD;
    st.cols = 80;

    tool_renderer tr;
    tool_renderer_init(&tr, &st);
    CHECK(tr.orig_loaded == 0);
    CHECK(tr.orig_path == NULL);
    CHECK(tr.orig_buf == NULL);

    char xml[1024];
    snprintf(xml, sizeof xml,
             "<tool_call>\n<function=edit>\n"
             "<parameter=path>%s</parameter>\n"
             "<parameter=old_text>old_a</parameter>\n"
             "<parameter=new_text>new_a", p1);
    tool_renderer_update_stream(&tr, xml);
    CHECK(tr.orig_loaded == 1);
    CHECK(tr.orig_path != NULL && strcmp(tr.orig_path, p1) == 0);
    CHECK(tr.orig_buf != NULL && strstr(tr.orig_buf, "old_a") != NULL);
    const char *cached_ptr = tr.orig_buf;

    /* Overwrite p1 on disk; repeated streaming updates on the same path must use cached orig_buf */
    f1 = fopen(p1, "w");
    CHECK(f1 != NULL);
    fputs("MODIFIED_ON_DISK\n", f1);
    fclose(f1);

    snprintf(xml, sizeof xml,
             "<tool_call>\n<function=edit>\n"
             "<parameter=path>%s</parameter>\n"
             "<parameter=old_text>old_a</parameter>\n"
             "<parameter=new_text>new_a2</parameter>\n"
             "</function>\n</tool_call>", p1);
    tool_renderer_update_stream(&tr, xml);
    CHECK(tr.orig_buf == cached_ptr);
    CHECK(strstr(tr.orig_buf, "old_a") != NULL);
    CHECK(strstr(tr.orig_buf, "MODIFIED_ON_DISK") == NULL);

    /* Changing path must invalidate and reload orig_buf */
    snprintf(xml, sizeof xml,
             "<tool_call>\n<function=edit>\n"
             "<parameter=path>%s</parameter>\n"
             "<parameter=old_text>old_b</parameter>\n"
             "<parameter=new_text>new_b", p2);
    tool_renderer_update_stream(&tr, xml);
    CHECK(tr.orig_loaded == 1);
    CHECK(tr.orig_path != NULL && strcmp(tr.orig_path, p2) == 0);
    CHECK(tr.orig_buf != NULL && strstr(tr.orig_buf, "old_b") != NULL);

    /* tool_renderer_finish must free and clear the cache */
    tool_renderer_finish(&tr);
    CHECK(tr.orig_loaded == 0);
    CHECK(tr.orig_path == NULL);
    CHECK(tr.orig_buf == NULL);

    /* write_file caching + tool_renderer_reset + tool_renderer_free */
    tool_renderer_reset(&tr);
    snprintf(xml, sizeof xml,
             "<tool_call>\n<function=write_file>\n"
             "<parameter=path>%s</parameter>\n"
             "<parameter=content>hello", p1);
    tool_renderer_update_stream(&tr, xml);
    CHECK(tr.orig_loaded == 1);
    CHECK(tr.orig_path != NULL && strcmp(tr.orig_path, p1) == 0);
    CHECK(tr.orig_buf != NULL && strstr(tr.orig_buf, "MODIFIED_ON_DISK") != NULL);

    unlink(p1);
    snprintf(xml, sizeof xml,
             "<tool_call>\n<function=write_file>\n"
             "<parameter=path>%s</parameter>\n"
             "<parameter=content>hello world", p1);
    tool_renderer_update_stream(&tr, xml);
    CHECK(tr.orig_buf != NULL && strstr(tr.orig_buf, "MODIFIED_ON_DISK") != NULL);

    tool_renderer_reset(&tr);
    CHECK(tr.orig_loaded == 0);
    CHECK(tr.orig_path == NULL);
    CHECK(tr.orig_buf == NULL);

    /* Nonexistent file after reset caches orig_loaded = 1 with orig_buf = NULL */
    tool_renderer_update_stream(&tr, xml);
    CHECK(tr.orig_loaded == 1);
    CHECK(tr.orig_path != NULL && strcmp(tr.orig_path, p1) == 0);
    CHECK(tr.orig_buf == NULL);

    tool_renderer_free(&tr);
    CHECK(tr.orig_loaded == 0);
    CHECK(tr.orig_path == NULL);
    CHECK(tr.orig_buf == NULL);

    unlink(p2);
    fclose(mem);
    free(buf);
}

static void test_qwen4_tool_response_and_think_transition(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    xellm_chat_fmt fmt;
    xellm_get_chat_fmt(XELLM_CHAT_QWEN4, &fmt);

    chat_streamer st;
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    streamer_set_think_tags(&st, fmt.think_open, fmt.think_close);
    CHECK(st.in_think == 1);

    /* Initial thinking before read */
    const char *th1 = "Let's read README.md to understand the project.\n</think>\n";
    streamer_write(&st, th1, (int)strlen(th1));
    CHECK(st.in_think == 0);

    /* Tool call starts and ends with Qwen4 <think> continuation */
    streamer_on_tool_call_start(&st);
    CHECK(st.in_think == 0);
    streamer_on_tool_call_end(&st, 1, 45, 500.0);
    CHECK(st.in_think == 1);

    /* Post-tool thinking closes cleanly with </think> split across tokens */
    streamer_write(&st, "Got README contents.</", 22);
    CHECK(st.in_think == 1);
    streamer_write(&st, "think>\n", 7);
    CHECK(st.in_think == 0);

    /* Final answer prose must render outside thinking mode (not dimmed) */
    const char *ans = "The README notes that this is a standalone C inference engine.\n\nWhat would you like to do next?\n";
    streamer_write(&st, ans, (int)strlen(ans));
    CHECK(st.in_think == 0);

    streamer_finish(&st);
    fflush(mem);

    CHECK(strstr(buf, "</think>") == NULL);
    CHECK(strstr(buf, "The README notes") != NULL);
    CHECK(strstr(buf, "What would you like to do next?") != NULL);

    fclose(mem);
    free(buf);
}

static void test_think_close_no_newline_before_heading(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    xellm_chat_fmt fmt;
    xellm_get_chat_fmt(XELLM_CHAT_QWEN4, &fmt);

    chat_streamer st;
    streamer_init(&st, mem, 1, 1, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    streamer_set_think_tags(&st, fmt.think_open, fmt.think_close);
    CHECK(st.in_think == 1);

    const char *s = "the project.</think># Project Overview: xellm\n";
    streamer_write(&st, s, (int)strlen(s));
    CHECK(st.in_think == 0);

    streamer_finish(&st);
    fflush(mem);

    CHECK(strstr(buf, "</think>") == NULL);
    const char *hd = strstr(buf, HEADING_STYLE " # Project Overview: xellm " HEADING_RESET);
    CHECK(hd != NULL);
    /* Dimmed styling must not leak into or after the heading */
    CHECK(strstr(hd, "\033[2m") == NULL);

    fclose(mem);
    free(buf);

    /* Also verify raw TTY mode clears dim (\033[0m) and inserts a newline after closing think tag */
    buf = NULL;
    sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    streamer_init_ex(&st, mem, 1, 1, 1, fmt.think_open, fmt.think_close, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    streamer_write(&st, s, (int)strlen(s));
    CHECK(st.in_think == 0);
    streamer_finish(&st);
    fflush(mem);
    const char *tc = strstr(buf, "</think>\033[0m");
    const char *hd_raw = strstr(buf, "# Project Overview: xellm");
    CHECK(tc != NULL && hd_raw != NULL && hd_raw > tc);
    const char *nl = strchr(tc, '\n');
    CHECK(nl != NULL && nl < hd_raw);
    fclose(mem);
    free(buf);
}

static void test_nontty_think_no_ansi_escapes(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    xellm_chat_fmt fmt;
    xellm_get_chat_fmt(XELLM_CHAT_QWEN4, &fmt);

    chat_streamer st;
    streamer_init(&st, mem, 0, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    streamer_set_think_tags(&st, fmt.think_open, fmt.think_close);

    const char *s = "<think>step 1\nstep 2</think>Final answer.\n";
    streamer_write(&st, s, (int)strlen(s));
    CHECK(st.in_think == 0);

    streamer_finish(&st);
    fflush(mem);

    CHECK(strstr(buf, "\033[") == NULL);
    CHECK(strstr(buf, "<think>") != NULL);
    CHECK(strstr(buf, "</think>") != NULL);
    CHECK(strstr(buf, "step 1") != NULL);
    CHECK(strstr(buf, "Final answer.") != NULL);

    fclose(mem);
    free(buf);
}

static void test_rewind_tool_rendering(void) {
    CHECK(tool_param_is_short("rewind", "target") == 1);
    CHECK(tool_param_is_short("rewind", "note") == 0);

    /* 1. Streaming in-flight rewind renders purple note below header */
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 0, 0, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.cols = 80;
    st.disp_mode = DISPLAY_MODE_STANDARD;

    tool_renderer tr;
    tool_renderer_init(&tr, &st);
    tool_renderer_update_stream(&tr,
        "<tool_call>\n<function=rewind>\n<parameter=target>0.1</parameter>\n"
        "<parameter=note>First line\nSecond line</parameter>\n</function>\n</tool_call>");
    fflush(mem);

    CHECK(strstr(buf, "\033[33m○\033[0m \033[1mrewind\033[0m \033[36mtarget\033[0m \033[34m0.1\033[0m\n") != NULL);
    CHECK(strstr(buf, "  \033[35mFirst line\033[0m\n") != NULL);
    CHECK(strstr(buf, "  \033[35mSecond line\033[0m\n") != NULL);
    CHECK(strstr(buf, "\033[36mnote\033[0m") == NULL);

    /* 2. Completed with [rewound] suppresses redundant [rewound] response */
    tool_renderer_set_response(&tr, "[rewound]");
    tool_renderer_finish(&tr);
    fflush(mem);

    const char *done_hdr = strstr(buf, "\033[32m●\033[0m \033[1mrewind\033[0m \033[36mtarget\033[0m \033[34m0.1\033[0m\n");
    CHECK(done_hdr != NULL);
    CHECK(strstr(done_hdr, "  \033[35mFirst line\033[0m\n") != NULL);
    CHECK(strstr(done_hdr, "[rewound]") == NULL);

    tool_renderer_free(&tr);
    streamer_finish(&st);
    fclose(mem);
    free(buf);

    /* 3. Static render_tool_call: [rewound] suppressed in FULL/STANDARD, error preserved */
    tool_call tc;
    memset(&tc, 0, sizeof tc);
    tc.func_name = strdup("rewind");
    const char *rw_note = "Branch note line 1\nBranch note line 2";
    tool_call_add_param(&tc, "target", 6, "0.1", 3);
    tool_call_add_param(&tc, "note", 4, rw_note, strlen(rw_note));

    buf = NULL; sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    int lines_std = streamer_render_tool_call(mem, 80, DISPLAY_MODE_STANDARD, &tc, "[rewound]");
    fflush(mem);
    CHECK(lines_std == 3);
    CHECK(strstr(buf, "  \033[35mBranch note line 1\033[0m\n") != NULL);
    CHECK(strstr(buf, "  \033[35mBranch note line 2\033[0m\n") != NULL);
    CHECK(strstr(buf, "[rewound]") == NULL);
    fclose(mem);
    free(buf);

    buf = NULL; sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    int lines_err = streamer_render_tool_call(mem, 80, DISPLAY_MODE_FULL, &tc, "error: unknown checkpoint");
    fflush(mem);
    CHECK(lines_err == 4);
    CHECK(strstr(buf, "  \033[35mBranch note line 1\033[0m\n") != NULL);
    CHECK(strstr(buf, "error: unknown checkpoint") != NULL);
    fclose(mem);
    free(buf);

    /* 4. Compact mode */
    buf = NULL; sz = 0;
    mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    int lines_cmp = streamer_render_tool_call(mem, 80, DISPLAY_MODE_COMPACT, &tc, "[rewound]");
    fflush(mem);
    CHECK(lines_cmp == 1);
    CHECK(strstr(buf, "\033[32m●\033[0m \033[1mrewind\033[0m \033[36m0.1\033[0m \033[35mBranch note line 1") != NULL);
    fclose(mem);
    free(buf);

    tool_call_free(&tc);
}

/* =========================================================================
 * Deterministic VT100/ANSI screen-grid emulator & --raw overlay test suite
 * ========================================================================= */
#define VT_MAX_ROWS 64
#define VT_MAX_COLS 160

enum {
    VT_BOLD       = 1 << 0,
    VT_DIM        = 1 << 1,
    VT_ITALIC     = 1 << 2,
    VT_FG_GREEN   = 1 << 3,
    VT_FG_MAGENTA = 1 << 4,
    VT_FG_CYAN    = 1 << 5,
    VT_FG_RGB     = 1 << 6,
    VT_BG         = 1 << 7,
};

typedef struct {
    char ch;
    uint32_t attr;
} vt_cell;

typedef struct {
    int rows, cols;
    int r, c;
    int sr, sc;
    int onlcr;
    uint32_t cur_attr;
    vt_cell cells[VT_MAX_ROWS][VT_MAX_COLS];
} vt_screen;

static void vt_screen_init(vt_screen *vt, int rows, int cols) {
    memset(vt, 0, sizeof *vt);
    vt->rows = rows < VT_MAX_ROWS ? rows : VT_MAX_ROWS;
    vt->cols = cols < VT_MAX_COLS ? cols : VT_MAX_COLS;
    for (int r = 0; r < vt->rows; r++)
        for (int c = 0; c < vt->cols; c++)
            vt->cells[r][c].ch = ' ';
}

static void vt_scroll_up(vt_screen *vt) {
    for (int r = 1; r < vt->rows; r++)
        memcpy(vt->cells[r - 1], vt->cells[r], sizeof(vt->cells[0]));
    for (int c = 0; c < vt->cols; c++) {
        vt->cells[vt->rows - 1][c].ch = ' ';
        vt->cells[vt->rows - 1][c].attr = 0;
    }
}

static void vt_apply_sgr(vt_screen *vt, const int *p, int n) {
    if (n == 0) { vt->cur_attr = 0; return; }
    for (int i = 0; i < n; i++) {
        int v = p[i];
        if (v == 0) vt->cur_attr = 0;
        else if (v == 1) vt->cur_attr |= VT_BOLD;
        else if (v == 2) vt->cur_attr |= VT_DIM;
        else if (v == 3) vt->cur_attr |= VT_ITALIC;
        else if (v == 22) vt->cur_attr &= ~(uint32_t)(VT_BOLD | VT_DIM);
        else if (v == 23) vt->cur_attr &= ~(uint32_t)VT_ITALIC;
        else if (v == 32) { vt->cur_attr &= ~(uint32_t)(VT_FG_MAGENTA | VT_FG_CYAN | VT_FG_RGB); vt->cur_attr |= VT_FG_GREEN; }
        else if (v == 35) { vt->cur_attr &= ~(uint32_t)(VT_FG_GREEN | VT_FG_CYAN | VT_FG_RGB); vt->cur_attr |= VT_FG_MAGENTA; }
        else if (v == 36) { vt->cur_attr &= ~(uint32_t)(VT_FG_GREEN | VT_FG_MAGENTA | VT_FG_RGB); vt->cur_attr |= VT_FG_CYAN; }
        else if (v == 39) vt->cur_attr &= ~(uint32_t)(VT_FG_GREEN | VT_FG_MAGENTA | VT_FG_CYAN | VT_FG_RGB);
        else if (v == 49) vt->cur_attr &= ~(uint32_t)VT_BG;
        else if (v == 38 && i + 4 < n && p[i + 1] == 2) {
            vt->cur_attr &= ~(uint32_t)(VT_FG_GREEN | VT_FG_MAGENTA | VT_FG_CYAN);
            vt->cur_attr |= VT_FG_RGB;
            i += 4;
        } else if (v == 48 && i + 4 < n && p[i + 1] == 2) {
            vt->cur_attr |= VT_BG;
            i += 4;
        }
    }
}

static void vt_screen_feed(vt_screen *vt, const char *s, size_t len) {
    for (size_t i = 0; i < len; ) {
        unsigned char ch = (unsigned char)s[i];
        if (ch == '\033' && i + 1 < len) {
            if (s[i + 1] == '7') { vt->sr = vt->r; vt->sc = vt->c; i += 2; continue; }
            if (s[i + 1] == '8') { vt->r = vt->sr; vt->c = vt->sc; i += 2; continue; }
            if (s[i + 1] == ']') {
                i += 2;
                while (i < len && s[i] != '\007') i++;
                if (i < len) i++;
                continue;
            }
            if (s[i + 1] == '[') {
                i += 2;
                int priv = (i < len && s[i] == '?') ? (i++, 1) : 0;
                int params[16] = {0}, np = 0, cur = 0, has_d = 0;
                while (i < len && ((s[i] >= '0' && s[i] <= '9') || s[i] == ';')) {
                    if (s[i] == ';') {
                        if (np < 16) params[np++] = cur;
                        cur = 0; has_d = 0;
                    } else {
                        cur = cur * 10 + (s[i] - '0');
                        has_d = 1;
                    }
                    i++;
                }
                if (has_d && np < 16) params[np++] = cur;
                char cmd = (i < len) ? s[i++] : 0;
                if (priv) continue;
                if (cmd == 'm') vt_apply_sgr(vt, params, np);
                else if (cmd == 'A') {
                    int n = (np > 0 && params[0] > 0) ? params[0] : 1;
                    vt->r = (vt->r - n >= 0) ? (vt->r - n) : 0;
                } else if (cmd == 'C') {
                    int n = (np > 0 && params[0] > 0) ? params[0] : 1;
                    vt->c = (vt->c + n < vt->cols) ? (vt->c + n) : (vt->cols - 1);
                } else if (cmd == 'K') {
                    int mode = np > 0 ? params[0] : 0;
                    int c0 = (mode == 0) ? vt->c : 0;
                    int c1 = (mode == 1) ? (vt->c + 1) : vt->cols;
                    for (int c = c0; c < c1 && c < vt->cols; c++) {
                        vt->cells[vt->r][c].ch = ' ';
                        vt->cells[vt->r][c].attr = 0;
                    }
                } else if (cmd == 'J') {
                    int mode = np > 0 ? params[0] : 0;
                    int r0 = (mode == 2) ? 0 : vt->r;
                    for (int r = r0; r < vt->rows; r++) {
                        int c0 = (r == vt->r && mode == 0) ? vt->c : 0;
                        for (int c = c0; c < vt->cols; c++) {
                            vt->cells[r][c].ch = ' ';
                            vt->cells[r][c].attr = 0;
                        }
                    }
                }
                continue;
            }
        }
        i++;
        if (ch == '\r') { vt->c = 0; continue; }
        if (ch == '\n') {
            if (vt->onlcr) vt->c = 0;
            if (vt->r + 1 < vt->rows) vt->r++;
            else vt_scroll_up(vt);
            continue;
        }
        if (vt->onlcr && (ch & 0xc0) == 0x80) continue;
        if (vt->c >= vt->cols) {
            vt->c = 0;
            if (vt->r + 1 < vt->rows) vt->r++;
            else vt_scroll_up(vt);
        }
        vt->cells[vt->r][vt->c].ch = (char)ch;
        vt->cells[vt->r][vt->c].attr = vt->cur_attr;
        vt->c++;
    }
}

static void vt_row_text(const vt_screen *vt, int r, char *out, size_t cap) {
    int end = vt->cols;
    while (end > 0 && vt->cells[r][end - 1].ch == ' ') end--;
    size_t n = (size_t)end < cap - 1 ? (size_t)end : cap - 1;
    for (size_t c = 0; c < n; c++) out[c] = vt->cells[r][c].ch;
    out[n] = 0;
}

static int vt_find_substr(const vt_screen *vt, const char *needle, int *out_r, int *out_c) {
    char rowbuf[VT_MAX_COLS + 1];
    for (int r = 0; r < vt->rows; r++) {
        vt_row_text(vt, r, rowbuf, sizeof rowbuf);
        const char *hit = strstr(rowbuf, needle);
        if (hit) {
            if (out_r) *out_r = r;
            if (out_c) *out_c = (int)(hit - rowbuf);
            return 1;
        }
    }
    return 0;
}

static size_t vt_extract_text(const vt_screen *vt, char *out, size_t cap) {
    int last_row = -1;
    for (int r = 0; r < vt->rows; r++) {
        for (int c = 0; c < vt->cols; c++) {
            if (vt->cells[r][c].ch != ' ') {
                last_row = r;
                break;
            }
        }
    }
    size_t j = 0;
    for (int r = 0; r <= last_row; r++) {
        int last_col = -1;
        for (int c = 0; c < vt->cols; c++) {
            if (vt->cells[r][c].ch != ' ') last_col = c;
        }
        for (int c = 0; c <= last_col && j + 1 < cap; c++) {
            out[j++] = vt->cells[r][c].ch;
        }
        if (j + 1 < cap) out[j++] = '\n';
    }
    out[j] = '\0';
    return j;
}

static void test_raw_overlay_verbatim_fidelity(void) {
    const char *input =
        "# H1\n"
        "## H2\n"
        "### Section\n"
        "Text with **bold**, *italic*, and `inline`.\n"
        "* bullet item\n"
        "```c\n"
        "int x = 1;\n"
        "```\n";
    size_t in_len = strlen(input);

    for (int chunk = 1; chunk <= 3; chunk++) {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        CHECK(mem != NULL);

        chat_streamer st;
        streamer_init_ex(&st, mem, 1, 0, 1, NULL, NULL, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
        st.cols = 80;
        for (size_t off = 0; off < in_len; off += (size_t)chunk) {
            int n = (int)((off + (size_t)chunk <= in_len) ? (size_t)chunk : (in_len - off));
            streamer_write(&st, input + off, n);
        }
        streamer_finish(&st);
        fflush(mem);

        vt_screen vt;
        vt_screen_init(&vt, 24, 80);
        vt_screen_feed(&vt, buf, sz);

        char stripped[2048];
        vt_extract_text(&vt, stripped, sizeof stripped);
        CHECK(strcmp(stripped, input) == 0);

        int r = 0, c = 0;
        CHECK(vt_find_substr(&vt, "### Section", &r, &c));
        CHECK((vt.cells[r][c].attr & (VT_BOLD | VT_BG)) == (VT_BOLD | VT_BG));

        CHECK(vt_find_substr(&vt, "**bold**", &r, &c));
        CHECK((vt.cells[r][c + 2].attr & VT_BOLD) != 0);

        CHECK(vt_find_substr(&vt, "*italic*", &r, &c));
        CHECK((vt.cells[r][c + 1].attr & VT_ITALIC) != 0);

        CHECK(vt_find_substr(&vt, "`inline`", &r, &c));
        CHECK((vt.cells[r][c + 1].attr & VT_BG) != 0);

        CHECK(vt_find_substr(&vt, "```c", &r, &c));
        CHECK((vt.cells[r][c].attr & (VT_DIM | VT_BG)) == (VT_DIM | VT_BG));

        CHECK(vt_find_substr(&vt, "int x = 1;", &r, &c));
        CHECK((vt.cells[r][c].attr & VT_BG) != 0);

        CHECK(vt_find_substr(&vt, "* bullet item", &r, &c));

        fclose(mem);
        free(buf);
    }
}

static void test_raw_think_tags_all_styles(void) {
    int fmts[3] = { XELLM_CHAT_QWEN4, XELLM_CHAT_GEMMA4, XELLM_CHAT_INKLING2 };
    for (int fi = 0; fi < 3; fi++) {
        xellm_chat_fmt fmt;
        xellm_get_chat_fmt(fmts[fi], &fmt);

        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        CHECK(mem != NULL);
        chat_streamer st;
        streamer_init_ex(&st, mem, 1, 1, 1, fmt.think_open, fmt.think_close,
                         10, 100.0, 500, mock_session_pos, NULL, 0.0);
        CHECK(st.in_think == 1);

        const char *body = "reasoning line\n";
        streamer_write(&st, body, (int)strlen(body));
        streamer_write(&st, fmt.think_close, (int)strlen(fmt.think_close));
        CHECK(st.in_think == 0);
        streamer_write(&st, "Answer\n", 7);
        streamer_finish(&st);
        fflush(mem);

        vt_screen vt;
        vt_screen_init(&vt, 24, 80);
        vt_screen_feed(&vt, buf, sz);

        char expected[512];
        snprintf(expected, sizeof expected, "%s%s%s\nAnswer\n", fmt.think_open, body, fmt.think_close);
        char stripped[512];
        vt_extract_text(&vt, stripped, sizeof stripped);
        CHECK(strcmp(stripped, expected) == 0);

        int r = 0, c = 0;
        CHECK(vt_find_substr(&vt, "reasoning line", &r, &c));
        CHECK((vt.cells[r][c].attr & VT_DIM) != 0);
        CHECK(vt_find_substr(&vt, "Answer", &r, &c));
        CHECK((vt.cells[r][c].attr & VT_DIM) == 0);

        fclose(mem);
        free(buf);
    }
}

static void test_raw_tool_write_streaming_and_colors(void) {
    const char *tc =
        "<tool_call><function=rewind><parameter=target>1</parameter>"
        "<parameter=note>exact facts</parameter></function></tool_call>\n";
    size_t tc_len = strlen(tc);

    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init_ex(&st, mem, 1, 0, 1, NULL, NULL, 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    st.cols = 160;
    streamer_on_tool_call_start(&st);
    for (size_t i = 0; i < tc_len; i += 2) {
        int n = (i + 2 <= tc_len) ? 2 : (int)(tc_len - i);
        streamer_write_raw_tool(&st, tc + i, n, SPEC_SRC_NONE);
    }
    streamer_finish(&st);
    fflush(mem);

    vt_screen vt;
    vt_screen_init(&vt, 24, 160);
    vt_screen_feed(&vt, buf, sz);

    char stripped[512];
    vt_extract_text(&vt, stripped, sizeof stripped);
    CHECK(strcmp(stripped, tc) == 0);

    int r = 0, c = 0;
    CHECK(vt_find_substr(&vt, "<tool_call>", &r, &c));
    CHECK((vt.cells[r][c].attr & VT_FG_CYAN) != 0);
    CHECK(vt_find_substr(&vt, "rewind", &r, &c));
    CHECK((vt.cells[r][c].attr & (VT_BOLD | VT_FG_CYAN)) == (VT_BOLD | VT_FG_CYAN));
    CHECK(vt_find_substr(&vt, ">1<", &r, &c));
    CHECK((vt.cells[r][c + 1].attr & VT_FG_GREEN) != 0);
    CHECK(vt_find_substr(&vt, "exact facts", &r, &c));
    CHECK((vt.cells[r][c].attr & VT_FG_MAGENTA) != 0);
    CHECK(!vt_find_substr(&vt, "[tg", NULL, NULL));
    CHECK(!vt_find_substr(&vt, "[pp", NULL, NULL));

    fclose(mem);
    free(buf);
}

static void test_raw_zero_ghost_footers_on_vt_screen(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init_ex(&st, mem, 1, 0, 1, NULL, NULL, 32, 1000.0, 4096, mock_session_pos, NULL, streamer_now() - 0.5);
    st.cols = 40;
    const char *long_line = "This is a wrapped line that exceeds forty columns easily in the terminal.\n";
    streamer_write(&st, long_line, (int)strlen(long_line));
    streamer_draw_footer(&st, 12);

    streamer_on_tool_call_start(&st);
    const char *tc = "<tool_call><function=read><parameter=path>README.md</parameter></function></tool_call>\n";
    streamer_write_raw_tool(&st, tc, (int)strlen(tc), SPEC_SRC_NONE);
    streamer_draw_footer(&st, 24);
    streamer_clear_footer(&st);

    fputs("<tool_response>ok</tool_response>\n", mem);
    streamer_on_tool_call_end(&st, 0, 64, 1500.0);
    streamer_write(&st, "Done.\n", 6);
    streamer_finish(&st);
    fflush(mem);

    vt_screen vt;
    vt_screen_init(&vt, 24, 40);
    vt_screen_feed(&vt, buf, sz);

    CHECK(!vt_find_substr(&vt, "[tg", NULL, NULL));
    CHECK(!vt_find_substr(&vt, "[pp", NULL, NULL));
    CHECK(vt_find_substr(&vt, "Done.", NULL, NULL));

    fclose(mem);
    free(buf);
}

static void test_raw_nontty_zero_ansi(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init_ex(&st, mem, 0, 1, 1, "<think>", "</think>", 10, 100.0, 500, mock_session_pos, NULL, 0.0);
    const char *p1 = "<think>thought</think>### Title\n**bold** `code`\n";
    streamer_write_ex(&st, p1, (int)strlen(p1), SPEC_SRC_MTP);
    streamer_on_tool_call_start(&st);
    const char *tc = "<tool_call><function=rewind><parameter=note>n</parameter></function></tool_call>\n";
    streamer_write_raw_tool(&st, tc, (int)strlen(tc), SPEC_SRC_NGRAM);
    streamer_clear_footer(&st);
    streamer_on_tool_call_end(&st, 0, 20, 200.0);
    streamer_write(&st, "Final.\n", 7);
    streamer_finish(&st);
    fflush(mem);

    CHECK(memchr(buf, '\033', sz) == NULL);

    fclose(mem);
    free(buf);
}

static void test_raw_bottom_scroll_no_staircase(void) {
    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        CHECK(mem != NULL);

        chat_streamer st;
        streamer_init_ex(&st, mem, 1, 0, 1, NULL, NULL, 32, 1000.0, 4096, mock_session_pos, NULL, streamer_now() - 0.5);
        st.cols = 80;

        /* Print 8 lines so a 6-row terminal is pinned at the bottom row (row 5) */
        for (int i = 0; i < 8; i++) {
            char line[32];
            int n = snprintf(line, sizeof line, "line %d\n", i);
            streamer_write(&st, line, n);
        }

        streamer_on_tool_call_start(&st);
        const char *chunks[] = {
            "<tool_call>\n",
            "<function=grep_files>\n",
            "<parameter=pattern>\n",
            "qwen3\\.5\n",
            "</parameter>\n",
            "</",
            "function",
            ">\n",
            "</tool_call>\n"
        };
        int gen = 1;
        for (size_t i = 0; i < sizeof(chunks) / sizeof(chunks[0]); i++) {
            streamer_write_raw_tool(&st, chunks[i], (int)strlen(chunks[i]), SPEC_SRC_NONE);
            streamer_draw_footer(&st, gen++);
        }
        streamer_clear_footer(&st);
        streamer_finish(&st);
        fflush(mem);

        vt_screen vt;
        vt_screen_init(&vt, 6, 80);
        vt_screen_feed(&vt, buf, sz);

        CHECK(vt_find_substr(&vt, "</function>", NULL, NULL));
        CHECK(!vt_find_substr(&vt, "[pp", NULL, NULL));
        CHECK(!vt_find_substr(&vt, "[tg", NULL, NULL));

        fclose(mem);
        free(buf);
    }

    {
        char *buf = NULL;
        size_t sz = 0;
        FILE *mem = open_memstream(&buf, &sz);
        CHECK(mem != NULL);

        chat_streamer st;
        streamer_init_ex(&st, mem, 1, 1, 1, "<think>", "</think>", 12, 1000.0, 262144, mock_session_pos, NULL, streamer_now() - 0.5);
        st.cols = 40;

        for (int i = 0; i < 6; i++) {
            char line[32];
            int n = snprintf(line, sizeof line, "pre %d\n", i);
            streamer_write(&st, line, n);
        }

        streamer_draw_pp_progress(&st, 12, 12, streamer_now() - 0.2, 1621, 262144);
        streamer_clear_footer(&st);
        const char *think_txt = "<think>Wrapping raw think text across forty columns without leaving any PP bar tail.</think>\n";
        streamer_write(&st, think_txt, (int)strlen(think_txt));
        streamer_finish(&st);
        fflush(mem);

        vt_screen vt;
        vt_screen_init(&vt, 6, 40);
        vt_screen_feed(&vt, buf, sz);

        CHECK(!vt_find_substr(&vt, "[pp", NULL, NULL));
        CHECK(!vt_find_substr(&vt, "262144", NULL, NULL));
        CHECK(vt_find_substr(&vt, "</think>", NULL, NULL));

        fclose(mem);
        free(buf);
    }
}

static void test_full_think_interrupt_footer_no_duplicate_line(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    streamer_init(&st, mem, 1, 1, 0, 13, 37.8, 1048576, mock_session_pos, NULL, streamer_now() - 70.0);
    st.cols = 134;
    st.disp_mode = DISPLAY_MODE_FULL;
    st.gen = 1527;
    st.spec_accept = 55;
    st.spec_draft = 194;
    st.mtp_accept = 487;
    st.mtp_draft = 790;

    const char *p1 =
        "Hmm, actually the emotional logic: For twenty years, Peter has posted letters to The Causeway, Wray, knowing no one lives there, ";
    const char *p2 =
        "because the alternative -- that the address is dead -- is unbearable. He writes to his sister Verity after a falling out. Then the ";
    const char *p3 =
        "village was drowned/moved. He kept writing. The post office stopped receiving mail for the drowned houses";

    streamer_write(&st, p1, (int)strlen(p1));
    streamer_write(&st, p2, (int)strlen(p2));
    streamer_write(&st, p3, (int)strlen(p3));
    streamer_render_think(&st);

    /* Simulate first Ctrl+C: stopping suffix makes unclamped footer 139 cols > 134 cols */
    st.stopping = 1;
    streamer_draw_footer(&st, 1527);
    streamer_finish(&st);
    fflush(mem);

    vt_screen vt;
    vt_screen_init(&vt, 20, 134);
    vt.onlcr = 1;
    vt_screen_feed(&vt, buf, sz);

    char flat[4096];
    vt_extract_text(&vt, flat, sizeof flat);
    CHECK(count_substr(flat, "because the alternative") == 1);
    CHECK(count_substr(flat, "village was drowned/moved.") == 1);
    CHECK(!vt_find_substr(&vt, "stopping...", NULL, NULL));

    fclose(mem);
    free(buf);
}

static int parse_progress_bar_eighths(const char *buf, const char *tag, int *out_cols) {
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

static void test_pp_progress_monotonicity_and_vis_separation(void) {
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);

    chat_streamer st;
    memset(&st, 0, sizeof st);
    st.out = mem;
    st.tty = 1;
    st.cols = 120;
    st.pp_est_tps = 3000.0;
    double now = streamer_now();

    /* 1. Zero timer-tick creep while [pp] is waiting on layer 0 (even with huge prior). */
    double dts[5] = { 0.0, 0.1, 0.5, 1.5, 5.0 };
    for (int i = 0; i < 5; i++) {
        rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
        streamer_draw_pp_progress_ex(&st, 0, 3090, now - dts[i], 100, 8192, 0, 1024, 0, 0, now - dts[i]);
        fflush(mem); buf[sz] = 0;
        int cols = 0;
        int sc = parse_progress_bar_eighths(buf, "pp", &cols);
        CHECK(cols == 30 && sc == 0);
        CHECK(strstr(buf, "[vis ") == NULL);
    }

    /* 2. Clean [vis] vs [pp] separation, zero step-0 timer creep, and full 100% reach. */
    for (int i = 0; i < 4; i++) {
        rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
        streamer_draw_pp_progress_ex(&st, 0, 29, now - dts[i], 100, 8192, 0, 0, 0, -1, now - dts[i]);
        fflush(mem); buf[sz] = 0;
        int cols = 0;
        int sc = parse_progress_bar_eighths(buf, "vis", &cols);
        CHECK(cols == 30 && sc == 0);
        CHECK(strstr(buf, "[pp ") == NULL);
    }
    int prev_vis = -1;
    for (int step = 0; step <= 29; step++) {
        rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
        streamer_draw_pp_progress_ex(&st, step, 29, now - 0.5, 100, 8192, step, 0, 0, -1, now - 0.5);
        fflush(mem); buf[sz] = 0;
        int cols = 0;
        int sc = parse_progress_bar_eighths(buf, "vis", &cols);
        CHECK(cols == 30 && sc >= prev_vis);
        if (step == 0) CHECK(sc == 0);
        if (step == 29) CHECK(sc == 30 * 8);
        prev_vis = sc;
    }

    /* 3. Multi-chunk [pp] with tiny tail (3090 = 1024+1024+1024+18): strictly monotonic, no premature 100%. */
    const int chunks[4][2] = { { 0, 1024 }, { 1024, 1024 }, { 2048, 1024 }, { 3072, 18 } };
    int prev_pp = -1;
    for (int ci = 0; ci < 4; ci++) {
        int off = chunks[ci][0], cn = chunks[ci][1];
        if (ci == 0) {
            rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
            streamer_draw_pp_progress_ex(&st, 0, 3090, now - 1.0, 100, 8192, 0, cn, 0, 0, now - 1.0);
            fflush(mem); buf[sz] = 0;
            int cols = 0, sc = parse_progress_bar_eighths(buf, "pp", &cols);
            CHECK(cols == 30 && sc == 0);
            prev_pp = sc;
        }
        for (int l = 1; l <= 40; l++) {
            int cur_i = off + (int)(((double)cn * (double)l) / 40.0 + 0.5);
            rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
            streamer_draw_pp_progress_ex(&st, cur_i, 3090, now - 2.0, 100 + off, 8192, off, cn, l, 40, now - 0.5);
            fflush(mem); buf[sz] = 0;
            int cols = 0, sc = parse_progress_bar_eighths(buf, "pp", &cols);
            CHECK(cols == 30 && sc >= prev_pp);
            if (ci == 0 && l == 1) CHECK(sc > 0);
            if (ci == 2 && l == 40) CHECK(sc < 30 * 8); /* chunk 3 must not hit 100% before tail chunk 4 */
            prev_pp = sc;
        }
        rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
        streamer_draw_pp_progress_ex(&st, off + cn, 3090, now - 2.0, 100 + off + cn, 8192, off + cn, 0, 0, 0, now - 2.0);
        fflush(mem); buf[sz] = 0;
        int cols = 0, sc = parse_progress_bar_eighths(buf, "pp", &cols);
        CHECK(cols == 30 && sc >= prev_pp);
        if (ci < 3) CHECK(sc < 30 * 8);
        else CHECK(sc == 30 * 8);
        prev_pp = sc;
    }

    /* 4. Unified multi-segment image+text prefill (both 3+112+18 and sub-column prefix 3+279+18). */
    const int cases[2][3] = { { 3, 112, 18 }, { 3, 279, 18 } };
    for (int tc = 0; tc < 2; tc++) {
        int tot = cases[tc][0] + cases[tc][1] + cases[tc][2];
        int off = 0, prev = -1;
        rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
        streamer_draw_pp_progress_ex(&st, 0, tot, now - 0.1, 100, 8192, 0, cases[tc][0], 0, 0, now - 0.1);
        fflush(mem); buf[sz] = 0;
        int cols = 0;
        prev = parse_progress_bar_eighths(buf, "pp", &cols);
        CHECK(cols == 30 && prev == 0);
        for (int si = 0; si < 3; si++) {
            int cn = cases[tc][si];
            for (int l = 1; l <= 40; l++) {
                int cur_i = off + (int)(((double)cn * (double)l) / 40.0 + 0.5);
                rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
                streamer_draw_pp_progress_ex(&st, cur_i, tot, now - 1.0, 100 + off, 8192, off, cn, l, 40, now - 0.4);
                fflush(mem); buf[sz] = 0;
                int sc = parse_progress_bar_eighths(buf, "pp", &cols);
                CHECK_MSG(cols == 30 && sc >= prev, "tc=%d seg=%d l=%d sc=%d prev=%d", tc, si, l, sc, prev);
                prev = sc;
            }
            off += cn;
            rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
            streamer_draw_pp_progress_ex(&st, off, tot, now - 1.0, 100 + off, 8192, off, 0, 0, 0, now - 1.0);
            fflush(mem); buf[sz] = 0;
            int sc = parse_progress_bar_eighths(buf, "pp", &cols);
            CHECK_MSG(cols == 30 && sc >= prev, "tc=%d seg_end=%d sc=%d prev=%d", tc, si, sc, prev);
            prev = sc;
        }
        CHECK(prev == 30 * 8);
    }

    /* 5. chat_load_bar_update_ex never visually regresses when a later stage passes lower base_pct. */
    rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
    chat_load_bar lb;
    chat_load_bar_init(&lb, "synth.gguf", mem, "xellm chat", 1);
    chat_load_bar_update(&lb, 95, "sys prompt (cached)");
    fflush(mem); buf[sz] = 0;
    int c1 = 0, sc1 = parse_progress_bar_eighths(buf, "loading synth.gguf", &c1);
    CHECK(c1 > 0 && sc1 > 0);
    rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
    lb.t_last = 0.0;
    chat_load_bar_update_ex(&lb, 80.0, 20.0, 1, 20, "effort 1/20");
    fflush(mem); buf[sz] = 0;
    int c2 = 0, sc2 = parse_progress_bar_eighths(buf, "loading synth.gguf", &c2);
    CHECK(c2 == c1 && sc2 >= sc1);

    fclose(mem);
    free(buf);
}

static void test_streamer_format_piece_bar(void) {
    char out[512];

    /* 1. All-0 pieces (<15% -> empty space) */
    uint8_t zeros[16] = { 0 };
    streamer_format_piece_bar(out, sizeof out, 8, zeros, 16, 0);
    CHECK(strstr(out, "\033") == NULL);
    CHECK(strcmp(out, "        ") == 0);
    CHECK(utf8_visible_cols(out, (int)strlen(out)) == 8);

    /* 2. All-100 pieces (100% -> █, no green ANSI) */
    uint8_t full[12];
    memset(full, 100, sizeof full);
    streamer_format_piece_bar(out, sizeof out, 10, full, 12, 1);
    CHECK(strstr(out, "\033[0;32m") == NULL);
    CHECK(count_substr(out, "\xe2\x96\x88") == 10); /* █ */
    CHECK(utf8_visible_cols(out, (int)strlen(out)) == 10);

    /* 3. Mixed thresholds: 100 -> █, 66-99 -> ▓, 33-65 -> ▒, 15-32 -> ░, <15 -> ' ' */
    uint8_t mixed[5] = { 100, 95, 50, 20, 0 };
    streamer_format_piece_bar(out, sizeof out, 5, mixed, 5, 0);
    CHECK(strcmp(out, "\xe2\x96\x88\xe2\x96\x93\xe2\x96\x92\xe2\x96\x91 ") == 0);
    CHECK(utf8_visible_cols(out, (int)strlen(out)) == 5);

    /* Upsampling (5 pieces -> 10 cells) doubles each cell cleanly */
    streamer_format_piece_bar(out, sizeof out, 10, mixed, 5, 0);
    CHECK(strcmp(out, "\xe2\x96\x88\xe2\x96\x88\xe2\x96\x93\xe2\x96\x93"
                      "\xe2\x96\x92\xe2\x96\x92\xe2\x96\x91\xe2\x96\x91  ") == 0);

    /* 4. Zero width & small cap safety */
    streamer_format_piece_bar(out, sizeof out, 0, full, 12, 1);
    CHECK(out[0] == '\0');
    char tiny[8];
    streamer_format_piece_bar(tiny, sizeof tiny, 10, full, 12, 0);
    CHECK(strlen(tiny) < sizeof tiny);
    CHECK(count_substr(tiny, "\xe2\x96\x88") == 2); /* 2 * 3 bytes + NUL = 7 <= 8 */

    /* 5. Width clamping & PP-bar styling in streamer_draw_warmup_progress */
    char *buf = NULL;
    size_t sz = 0;
    FILE *mem = open_memstream(&buf, &sz);
    CHECK(mem != NULL);
    chat_streamer st;
    memset(&st, 0, sizeof st);
    st.out = mem;
    st.tty = 1;
    st.cols = 80;
    streamer_draw_warmup_progress(&st, mixed, 5, (size_t)1800u << 20, (size_t)2700u << 20, 1);
    fflush(mem);
    CHECK(strstr(buf, "warming weights ") != NULL);
    CHECK(strstr(buf, "\033[49m") != NULL);
    CHECK(strstr(buf, "\033[0;32m") == NULL);
    CHECK(strstr(buf, "67%") != NULL);
    CHECK(strstr(buf, "GiB)") != NULL);
    CHECK(utf8_visible_cols(buf, (int)strlen(buf)) < 80);

    /* Very narrow terminal omits bar cleanly instead of overflowing */
    rewind(mem); if (buf && sz > 0) memset(buf, 0, sz);
    st.cols = 34;
    streamer_draw_warmup_progress(&st, mixed, 4, (size_t)1800u << 20, (size_t)2700u << 20, 1);
    fflush(mem);
    CHECK(strstr(buf, "warming weights 67%") != NULL);
    CHECK(strstr(buf, "warming weights [") == NULL);

    fclose(mem);
    free(buf);
}

int main(void) {
    test_markdown_formatting();
    test_dark_code_style();
    test_streaming_headings();
    test_soft_wrapping();
    test_pp_progress();
    test_streaming_reasoning();
    test_streaming_tool_call();
    test_long_thinking_trace();
    test_line_count_tracking();
    test_display_modes();
    test_live_display_mode_toggle();
    test_unclosed_thinking_finish();
    test_multi_tool_and_intermediate_text();
    test_tool_call_end_footer_and_answer();
    test_thinking_multi_turn_tool_flow();
    test_stray_think_end_ignored();
    test_markdown_line_width_and_code_block_comments();
    test_sync_output_and_multiline_clear();
    test_line_tracker_reflow_and_redraw();
    test_footer_spec_stats();
    test_gemma4_think_channel_tags();
    test_tool_renderer_streaming_wrap_and_newlines();
    test_live_footer_nonzero_tps();
    test_utf8_full_think_wrapping();
    test_think_trim_and_post_think_ws();
    test_pp_progress_two_tone_and_layers();
    test_pp_progress_monotonicity_and_vis_separation();
    test_streamer_format_vbar();
    test_streamer_format_piece_bar();
    test_live_edit_and_write_diff_preview();
    test_themed_tool_rerender_and_refresh();
    test_inkling2_post_tool_think_no_leak();
    test_inkling2_tool_card_no_leaked_name();
    test_display_spec_highlighting();
    test_fenced_code_block_header_and_padding();
    test_tool_renderer_orig_cache();
    test_qwen4_tool_response_and_think_transition();
    test_think_close_no_newline_before_heading();
    test_nontty_think_no_ansi_escapes();
    test_rewind_tool_rendering();
    test_raw_overlay_verbatim_fidelity();
    test_raw_think_tags_all_styles();
    test_raw_tool_write_streaming_and_colors();
    test_raw_zero_ghost_footers_on_vt_screen();
    test_raw_nontty_zero_ansi();
    test_raw_bottom_scroll_no_staircase();
    test_full_think_interrupt_footer_no_duplicate_line();
    DONE("test_streamer");
}
