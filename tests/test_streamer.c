#include "../src/streamer.h"
#include "check.h"
#include <string.h>

static int mock_session_pos(const void *p) {
    (void)p;
    return 100;
}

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

    streamer_draw_pp_progress(&st, 50, 100, streamer_now() - 0.5, 150, 1024);
    fflush(mem);
    CHECK(strstr(buf, "[pp [") != NULL);
    CHECK(strstr(buf, "50/100") != NULL);
    CHECK(strstr(buf, "ctx 150/1024") != NULL);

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

    /* Verify hourglass symbol ⧖ and dim gray reasoning */
    CHECK(strstr(buf, "⧖") != NULL);
    CHECK(strstr(buf, "\033[2m") != NULL);
    CHECK(strstr(buf, "Finding best solution") != NULL);
    CHECK(strstr(buf, "Now here is the answer.") != NULL);

    fclose(mem);
    free(buf);
}

static void test_streaming_tool_call(void) {
    /* Test streaming XML parsing */
    const char *tc_xml = "<tool_call>\n<function=read_file>\n<parameter=path>src/main.c</parameter>\n<parameter=start_line>1</parameter>\n</tool_call>";
    tool_call tc;
    int ok = tools_parse_streaming(tc_xml, &tc);
    CHECK(ok == 1);
    CHECK(!strcmp(tc.func_name, "read_file"));
    CHECK(tc.n_params == 2);
    CHECK(!strcmp(tc.params[0].name, "path"));
    CHECK(!strcmp(tc.params[0].value, "src/main.c"));
    CHECK(!strcmp(tc.params[1].name, "start_line"));
    CHECK(!strcmp(tc.params[1].value, "1"));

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
    CHECK(strstr(buf, "read_file") != NULL);
    CHECK(strstr(buf, "\033[36mpath\033[0m") != NULL);
    CHECK(strstr(buf, "\033[32msrc/main.c\033[0m") != NULL);
    CHECK(strstr(buf, "\033[36mstart_line\033[0m") != NULL);
    CHECK(strstr(buf, "\033[33m1\033[0m") != NULL);

    tool_renderer_set_response(&tr, long_res);
    tool_renderer_finish(&tr, 64, 1800.0);
    fflush(mem);
    CHECK(strstr(buf, "●") != NULL); /* finished filled circle */
    CHECK(strstr(buf, "[pp 64 @ 1800.0 tok/s]") != NULL);

    streamer_finish(&st);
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
    DONE("test_streamer");
}
