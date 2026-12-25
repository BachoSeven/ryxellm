#include "chat_fmt.h"
#include "tools.h"
#include "gen_stream.h"
#include "vendor/json.h"
#include "check.h"
#include <string.h>
#include <unistd.h>

static void test_schema(void) {
    const char *s = tools_read_schema();
    CHECK(s != NULL);
    CHECK(strstr(s, "<tools>") != NULL);
    CHECK(strstr(s, "read") != NULL);
    CHECK(strstr(s, "glob_files") != NULL);
    CHECK(strstr(s, "grep_files") != NULL);
    CHECK(strstr(s, "\"limit\"") != NULL);
    CHECK(strstr(s, "\"include_ignored\"") != NULL);
    CHECK(strstr(s, "max_results") == NULL);
    CHECK(strstr(s, "max_matches") == NULL);
    CHECK(strstr(s, "</tools>") != NULL);
}

static void test_parse(void) {
    const char *xml =
        "Some thought\n"
        "<tool_call>\n"
        "<function=read>\n"
        "<parameter=path>\n"
        "src/main.c\n"
        "</parameter>\n"
        "<parameter=start_line>\n"
        "10\n"
        "</parameter>\n"
        "<parameter=end_line>\n"
        "25\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n";

    tool_call tc = {0};
    CHECK(tools_parse_call(xml, &tc) == 1);
    CHECK(!strcmp(tc.func_name, "read"));
    CHECK(tc.n_params == 3);
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "src/main.c"));
    CHECK(!strcmp(tool_get_param(&tc, "start_line", ""), "10"));
    CHECK(!strcmp(tool_get_param(&tc, "end_line", ""), "25"));
    CHECK(!strcmp(tool_get_param(&tc, "missing", "default"), "default"));

    /* Incomplete / invalid XML */
    CHECK(tools_parse_call("<tool_call>", &tc) == 0);
    CHECK(tools_parse_call("<tool_call><function=foo></tool_call>", &tc) == 0);

    /* Tool call omitting </function> */
    const char *xml_no_fn_close = "<tool_call>\n<function=read>\n<parameter=path>src/engine_int.h</parameter>\n</tool_call>";
    CHECK(tools_parse_call(xml_no_fn_close, &tc) == 1);
    CHECK(!strcmp(tc.func_name, "read"));
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "src/engine_int.h"));

    /* Tool call with name attributes */
    const char *xml_attrs = "<tool_call>\n<function name=\"read\">\n<parameter name=\"path\">src/engine_int.h</parameter>\n</tool_call>";
    CHECK(tools_parse_call(xml_attrs, &tc) == 1);
    CHECK(!strcmp(tc.func_name, "read"));
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "src/engine_int.h"));

    /* Multiple sequential tool calls */
    const char *xml_multi =
        "<tool_call>\n<function=read>\n<parameter=path>src/model.c</parameter>\n</tool_call>\n"
        "<tool_call>\n<function=read>\n<parameter=path>src/tools.h</parameter>\n</tool_call>";
    tool_call tc1 = {0}, tc2 = {0};
    CHECK(tools_parse_call(xml_multi, &tc1) == 1);
    CHECK(!strcmp(tool_get_param(&tc1, "path", ""), "src/model.c"));
    const char *second = strstr(xml_multi, "</tool_call>") + 12;
    CHECK(tools_parse_call(second, &tc2) == 1);
    CHECK(!strcmp(tool_get_param(&tc2, "path", ""), "src/tools.h"));
    tool_call_free(&tc);
    tool_call_free(&tc1);
    tool_call_free(&tc2);
}

static void make_tc3(tool_call *tc, const char *fn,
                     const char *k0, const char *v0,
                     const char *k1, const char *v1,
                     const char *k2, const char *v2) {
    tool_call_free(tc);
    tool_call_set_func(tc, fn, strlen(fn));
    if (k0) tool_call_add_param(tc, k0, strlen(k0), v0, strlen(v0));
    if (k1) tool_call_add_param(tc, k1, strlen(k1), v1, strlen(v1));
    if (k2) tool_call_add_param(tc, k2, strlen(k2), v2, strlen(v2));
}

static void test_exec_read_file(void) {
    tool_call tc = {0};
    make_tc3(&tc, "read", "path", "src/agent/tools/tools.h", "start_line", "1", "end_line", "5");

    char out[8192] = {0};
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strncmp(out, "1: ", 3) == 0);
    CHECK(strstr(out, "\n5: ") != NULL);
    CHECK(strstr(out, "\n6: ") == NULL);

    /* Non-existent file */
    make_tc3(&tc, "read", "path", "nonexistent_file_12345.xyz", "start_line", "1", "end_line", "5");
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) != 0);
    CHECK(strstr(out, "error") != NULL);

    /* end_line omitted on file with >20 lines (src/agent/tools/tools.h has 79 lines) */
    make_tc3(&tc, "read", "path", "src/agent/tools/tools.h", "start_line", "1", NULL, NULL);
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strncmp(out, "1: ", 3) == 0);
    CHECK(strstr(out, "\n21: ") != NULL);
    CHECK(strstr(out, "\n22: ") == NULL);
    CHECK(strstr(out, "Use offset=22") != NULL);
    CHECK(strstr(out, "Showing lines 1-21") != NULL);

    /* limit omitted defaults to 15 lines */
    make_tc3(&tc, "read", "path", "src/agent/tools/tools.h", NULL, NULL, NULL, NULL);
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strncmp(out, "1: ", 3) == 0);
    CHECK(strstr(out, "\n15: ") != NULL);
    CHECK(strstr(out, "\n16: ") == NULL);
    CHECK(strstr(out, "Use offset=16") != NULL);
    CHECK(strstr(out, "Showing lines 1-15") != NULL);

    make_tc3(&tc, "read", "path", "./src/agent/tools/tools.h", "offset", "4", "limit", "2");
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(!strncmp(out, "4: ", 3) && strstr(out, "\n5: ") && !strstr(out, "\n6: "));
    CHECK(strstr(out, "Use offset=6") != NULL);
    make_tc3(&tc, "read", "path", "../outside", NULL, NULL, NULL, NULL);
    CHECK(tools_execute(&tc, out, sizeof out) != 0);
    make_tc3(&tc, "read", "path", "/etc/passwd", NULL, NULL, NULL, NULL);
    CHECK(tools_execute(&tc, out, sizeof out) != 0);

    make_tc3(&tc, "read", "path", "src/agent/tools/tools.h", "offset", "1", "limit", "100");
    char page[185];
    CHECK(tools_execute(&tc, page, sizeof page) == 0);
    CHECK(!strncmp(page, "1: /*", 5) && !strstr(page, "\n2: ") && strstr(page, "Use offset=2"));

    /* end_line = -1 reads whole file (both with start_line omitted and start_line = 1) */
    make_tc3(&tc, "read", "path", "src/agent/tools/tools.h", "end_line", "-1", NULL, NULL);
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strncmp(out, "1: ", 3) == 0);
    CHECK(strstr(out, "\n97: #endif") != NULL);
    CHECK(strstr(out, "total lines") == NULL);

    /* Negative start_line and end_line: last 5 lines (-5..-1) of 97-line src/agent/tools/tools.h -> lines 93..97 */
    make_tc3(&tc, "read", "path", "src/agent/tools/tools.h", "start_line", "-5", "end_line", "-1");
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "\n92:") == NULL);
    CHECK(strncmp(out, "93: ", 4) == 0);
    CHECK(strstr(out, "\n97: #endif") != NULL);
    CHECK(strstr(out, "total lines") == NULL);

    /* Negative slice excluding last line (-5..-2) -> lines 93..96 with has_more notice */
    make_tc3(&tc, "read", "path", "src/agent/tools/tools.h", "start_line", "-5", "end_line", "-2");
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strncmp(out, "93: ", 4) == 0);
    CHECK(strstr(out, "\n96:") != NULL);
    CHECK(strstr(out, "\n97:") == NULL);
    CHECK(strstr(out, "lines 93-96 of 97") != NULL);

    /* Negative start_line with omitted end_line (-4 -> 94..97) */
    make_tc3(&tc, "read", "path", "src/agent/tools/tools.h", "start_line", "-4", NULL, NULL);
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "\n93:") == NULL);
    CHECK(strncmp(out, "94: ", 4) == 0);
    CHECK(strstr(out, "\n97: #endif") != NULL);

    /* Negative start_line exceeding file length clamps to 1 (-100..-1 -> 1..97) */
    make_tc3(&tc, "read", "path", "src/agent/tools/tools.h", "start_line", "-100", "end_line", "-1");
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strncmp(out, "1: ", 3) == 0);
    CHECK(strstr(out, "\n97: #endif") != NULL);

    /* Inverted negative range (-2..-5 -> empty range) */
    make_tc3(&tc, "read", "path", "src/agent/tools/tools.h", "start_line", "-2", "end_line", "-5");
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "empty range") != NULL);

    /* File without trailing newline with negative indices */
    const char *tmp_notrail = "build/test_xellm_notrail.txt";
    FILE *f_nt = fopen(tmp_notrail, "wb");
    if (f_nt) {
        fputs("one\ntwo\nthree\nfour\nfive\nsix\nseven\nalpha\n\tbeta\n\n gamma", f_nt);
        fclose(f_nt);
        make_tc3(&tc, "read", "path", tmp_notrail, "start_line", "-3", "end_line", "-1");
        memset(out, 0, sizeof out);
        CHECK(tools_execute(&tc, out, sizeof out) == 0);
        CHECK(strncmp(out, "9: \tbeta\n", 9) == 0);
        CHECK(strstr(out, "\n10: \n") != NULL);
        CHECK(strstr(out, "\n11:  gamma") != NULL && !strstr(out, "Use offset="));
        unlink(tmp_notrail);
    }

    /* Binary file: ELF binary */
    make_tc3(&tc, "read", "path", "bin/xellm", NULL, NULL, NULL, NULL);
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) != 0);
    CHECK(strstr(out, "binary file") != NULL);
    CHECK(strstr(out, "magic:") != NULL);
    CHECK(strstr(out, "mime:") != NULL);
    CHECK(strstr(out, "ELF") != NULL);

    /* Synthetic PNG file */
    const char *tmp_png = "build/test_xellm_sample.png";
    FILE *f_png = fopen(tmp_png, "wb");
    if (f_png) {
        const unsigned char png_hdr[] = "\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00";
        fwrite(png_hdr, 1, sizeof(png_hdr) - 1, f_png);
        fclose(f_png);
        make_tc3(&tc, "read", "path", tmp_png, NULL, NULL, NULL, NULL);
        memset(out, 0, sizeof out);
        CHECK(tools_execute(&tc, out, sizeof out) != 0);
        CHECK(strstr(out, "binary file") != NULL);
        CHECK(strstr(out, "image/png") != NULL);
        unlink(tmp_png);
    }
    tool_call_free(&tc);
}

static void test_exec_glob(void) {
    tool_call tc = {0};
    make_tc3(&tc, "glob_files", "pattern", "src/**/*.h", "limit", "50", NULL, NULL);

    char out[4096] = {0};
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "src/agent/tools/tools.h") != NULL);
    CHECK(strstr(out, "src/core/quant.h") != NULL);

    /* VCS ignore test: test binaries in tests/ are git-ignored */
    make_tc3(&tc, "glob_files", "pattern", "test_*", "path", "tests", "limit", "100");
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "tests/test_tools.c") != NULL);
    /* Compiled binary tests/test_tools should be ignored */
    CHECK(strstr(out, "tests/test_tools\n") == NULL);

    /* With include_ignored: true, ignored test binary should appear */
    tool_call_add_param(&tc, "include_ignored", 15, "true", 4);
    tool_call_add_param(&tc, "limit", 5, "100", 3);
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "tests/test_tools.c") != NULL);
    CHECK(strstr(out, "tests/test_tools\n") != NULL);

    /* Limit test with hint message */
    make_tc3(&tc, "glob_files", "pattern", "*.c", "limit", "3", NULL, NULL);
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "... [Limit of 3 results reached. Use the 'limit' parameter to see more results if needed]") != NULL);

    /* Default limit of 15 */
    make_tc3(&tc, "glob_files", "pattern", "*.c", NULL, NULL, NULL, NULL);
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "... [Limit of 15 results reached. Use the 'limit' parameter to see more results if needed]") != NULL);
    tool_call_free(&tc);
}

static void test_exec_grep(void) {
    tool_call tc = {0};
    make_tc3(&tc, "grep_files", "pattern", "tools_read_schema", "path", "src", NULL, NULL);

    char out[4096] = {0};
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "src/agent/tools/tools.h:") != NULL);
    CHECK(strstr(out, "tools_read_schema") != NULL);

    /* Regex test: outline markdown headers with ^#+ */
    make_tc3(&tc, "grep_files", "pattern", "^#+", "path", "docs/NOTES.md", NULL, NULL);
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "docs/NOTES.md:1: # xellm notes") != NULL);
    CHECK(strstr(out, "## Verified") != NULL);

    /* Limit test with hint message */
    make_tc3(&tc, "grep_files", "pattern", "include", "path", "src", "limit", "5");
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "... [Limit of 5 results reached. Use the 'limit' parameter to see more results if needed]") != NULL);

    /* VCS ignore test with dummy file in build/ */
    FILE *fign = fopen("build/test_dummy_ignore.txt", "w");
    if (fign) {
        fputs("VCS_IGNORE_MARKER_TEST_12345\n", fign);
        fclose(fign);

        /* Default: build/ is ignored by VCS */
        make_tc3(&tc, "grep_files", "pattern", "VCS_IGNORE_MARKER_TEST_12345", "path", "build", NULL, NULL);
        memset(out, 0, sizeof out);
        CHECK(tools_execute(&tc, out, sizeof out) == 0);
        CHECK(strstr(out, "No matches found") != NULL);

        /* include_ignored: true searches build/ */
        tool_call_add_param(&tc, "include_ignored", 15, "true", 4);
        memset(out, 0, sizeof out);
        CHECK(tools_execute(&tc, out, sizeof out) == 0);
        CHECK(strstr(out, "VCS_IGNORE_MARKER_TEST_12345") != NULL);

        unlink("build/test_dummy_ignore.txt");
    }
    tool_call_free(&tc);
}

static void test_gemma4_tools_and_fmt(void) {
    xellm_chat_fmt fmt;
    xellm_get_chat_fmt(XELLM_CHAT_GEMMA4, &fmt);
    CHECK(fmt.style == XELLM_CHAT_GEMMA4);
    CHECK(!strcmp(fmt.asst_role, "model"));
    CHECK(!strcmp(fmt.think_open, "<|channel>thought\n"));
    CHECK(!strcmp(fmt.think_close, "<channel|>"));
    CHECK(!strcmp(fmt.tool_open, "<|tool_call>"));
    CHECK(!strcmp(fmt.tool_close, "<tool_call|>"));
    CHECK(!strcmp(fmt.tool_resp_yield, "<|tool_response>"));

    const char *schema = tools_read_schema_for_style(XELLM_CHAT_GEMMA4);
    CHECK(strstr(schema, "<|tool>declaration:read{") != NULL);
    CHECK(strstr(schema, "declaration:glob_files{") != NULL);
    CHECK(strstr(schema, "declaration:grep_files{") != NULL);
    CHECK(strstr(schema, "<|\"|>") != NULL);

    /* Full Gemma-4 DSL tool call with commas and quotes inside string value */
    const char *g4_call =
        "<|channel>thought\nLet me check.<channel|>"
        "<|tool_call>call:grep_files{include_ignored:false,limit:5,path:<|\"|>src,tools<|\"|>,pattern:<|\"|>a\"b\\c<|\"|>}<tool_call|>";
    tool_call tc = {0};
    CHECK(tools_parse_call(g4_call, &tc) == 1);
    CHECK(!strcmp(tc.func_name, "grep_files"));
    CHECK(tc.n_params == 4);
    CHECK(!strcmp(tool_get_param(&tc, "include_ignored", ""), "false"));
    CHECK(!strcmp(tool_get_param(&tc, "limit", ""), "5"));
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "src,tools"));
    CHECK(!strcmp(tool_get_param(&tc, "pattern", ""), "a\"b\\c"));

    /* Streaming partial Gemma-4 DSL */
    const char *g4_partial = "<|tool_call>call:read{path:<|\"|>src/tools.h";
    CHECK(tools_parse_call(g4_partial, &tc) == 0);
    CHECK(tools_parse_streaming(g4_partial, &tc) == 1);
    CHECK(!strcmp(tc.func_name, "read"));
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "src/tools.h"));

    /* JSON conversion */
    char nm[64] = {0}, js[512] = {0};
    CHECK(tools_gemma4_call_to_json(g4_call, strlen(g4_call), nm, sizeof nm, js, sizeof js) == 1);
    CHECK(!strcmp(nm, "grep_files"));
    CHECK(strstr(js, "\"include_ignored\":false") != NULL);
    CHECK(strstr(js, "\"limit\":5") != NULL);
    CHECK(strstr(js, "\"path\":\"src,tools\"") != NULL);
    CHECK(strstr(js, "\"pattern\":\"a\\\"b\\\\c\"") != NULL);

    /* Standard double-quoted value containing a comma */
    const char *g4_quoted = "<|tool_call>call:grep_files{path:\"a,b\",limit:3}<tool_call|>";
    CHECK(tools_parse_call(g4_quoted, &tc) == 1);
    CHECK(tc.n_params == 2);
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "a,b"));
    CHECK(!strcmp(tool_get_param(&tc, "limit", ""), "3"));
    tool_call_free(&tc);
}

static void test_qwen35_tools_and_fmt(void) {
    xellm_chat_fmt fmt;
    xellm_get_chat_fmt(XELLM_CHAT_QWEN35, &fmt);
    CHECK(fmt.style == XELLM_CHAT_QWEN35);
    CHECK(!strcmp(fmt.asst_role, "assistant"));
    CHECK(!strcmp(fmt.think_open, "<think>"));
    CHECK(!strcmp(fmt.think_close, "</think>"));
    CHECK(!strcmp(fmt.tool_open, "<tool_call>"));
    CHECK(!strcmp(fmt.tool_close, "</tool_call>"));
    CHECK(fmt.tool_resp_yield == NULL);

    const char *schema = tools_read_schema_for_style(XELLM_CHAT_QWEN35);
    CHECK(strstr(schema, "# Tools") != NULL);
    CHECK(strstr(schema, "<tools>") != NULL);
    CHECK(strstr(schema, "<function=example_function>") != NULL);

    const char *qwen_call =
        "<tool_call>\n"
        "<function=read>\n"
        "<parameter=path>\n"
        "src/chat_fmt.h\n"
        "</parameter>\n"
        "<parameter=start_line>\n"
        "1\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>";
    tool_call tc = {0};
    CHECK(tools_parse_call(qwen_call, &tc) == 1);
    CHECK(!strcmp(tc.func_name, "read"));
    CHECK(tc.n_params == 2);
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "src/chat_fmt.h"));
    CHECK(!strcmp(tool_get_param(&tc, "start_line", ""), "1"));
    tool_call_free(&tc);
}

static void test_qwen4_tools_and_fmt(void) {
    xellm_chat_fmt fmt;
    xellm_get_chat_fmt(XELLM_CHAT_QWEN4, &fmt);
    CHECK(fmt.style == XELLM_CHAT_QWEN4);
    CHECK(!strcmp(fmt.asst_role, "assistant"));
    CHECK(!strcmp(fmt.think_sys_marker, "Reasoning effort is set to high."));
    CHECK(!strcmp(fmt.think_open, "<think>"));
    CHECK(!strcmp(fmt.think_close, "</think>"));
    CHECK(!strcmp(fmt.tool_open, "<tool_call>"));
    CHECK(!strcmp(fmt.tool_close, "</tool_call>"));
    CHECK(fmt.tool_resp_yield == NULL);

    const char *schema = tools_read_schema_for_style(XELLM_CHAT_QWEN4);
    CHECK(strstr(schema, "# Tools") != NULL);
    CHECK(strstr(schema, "within <tools></tools> XML tags") != NULL);
    CHECK(strstr(schema, "<function={function-name}>") != NULL);
    CHECK(strstr(schema, "<IMPORTANT>") == NULL);

    xellm_sbuf out;
    xellm_sbuf_init(&out);
    xellm_format_tool_response(&out, &fmt, "read", "1: # xellm\n", 0, 1);
    CHECK(out.data != NULL);
    CHECK(!strcmp(out.data, "<|im_end|>\n<|im_start|>tool\n1: # xellm\n<|im_end|>\n"));
    CHECK(strstr(out.data, "<tool_response>") == NULL);
    CHECK(strstr(out.data, "<|im_start|>user") == NULL);
    xellm_sbuf_free(&out);

    xellm_sbuf_init(&out);
    xellm_format_tool_response(&out, &fmt, "read", "hello", 0, 2);
    xellm_format_tool_response(&out, &fmt, "glob_files", "a.c", 1, 2);
    CHECK(!strcmp(out.data,
                  "<|im_end|>\n<|im_start|>tool\nhello\n<|im_end|>\n"
                  "<|im_start|>tool\na.c\n<|im_end|>\n"));
    xellm_sbuf_free(&out);
}

static void test_streaming_partial_tags_and_abort(void) {
    tool_call tc = {0};

    /* Partial XML closing tag prefixes must not leave trailing newline or </... in value */
    const char *xml_p1 = "<tool_call>\n<function=glob_files>\n<parameter=pattern>\n**/*\n</";
    CHECK(tools_parse_streaming(xml_p1, &tc) == 1);
    CHECK(!strcmp(tc.func_name, "glob_files"));
    CHECK(tc.n_params == 1);
    CHECK(!strcmp(tool_get_param(&tc, "pattern", ""), "**/*"));

    const char *xml_p2 =
        "<tool_call>\n<function=glob_files>\n"
        "<parameter=pattern>\n**/*\n</parameter>\n"
        "<parameter=path>\n.\n</pa";
    CHECK(tools_parse_streaming(xml_p2, &tc) == 1);
    CHECK(tc.n_params == 2);
    CHECK(!strcmp(tool_get_param(&tc, "pattern", ""), "**/*"));
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "."));

    /* Multi-line raw text before closing parameter */
    const char *xml_p3 = "<tool_call>\n<function=grep_files>\n<parameter=pattern>\nfoo\n</parameter";
    CHECK(tools_parse_streaming(xml_p3, &tc) == 1);
    CHECK(!strcmp(tool_get_param(&tc, "pattern", ""), "foo"));

    /* Gemma4 streaming partial delimiter <|" and <tool_call| */
    const char *g4_p1 = "<|tool_call>call:glob_files{limit:50,path:<|\"|>src<|";
    CHECK(tools_parse_streaming(g4_p1, &tc) == 1);
    CHECK(!strcmp(tc.func_name, "glob_files"));
    CHECK(!strcmp(tool_get_param(&tc, "limit", ""), "50"));
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "src"));

    const char *g4_p2 = "<|tool_call>call:read{path:<|\"|>Makefile<|\"|>";
    CHECK(tools_parse_streaming(g4_p2, &tc) == 1);
    CHECK(!strcmp(tc.func_name, "read"));
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "Makefile"));

    /* Abort flag stops read/glob/grep cleanly */
    volatile sig_atomic_t ab = 1;
    tools_set_abort(&ab);
    make_tc3(&tc, "glob_files", "pattern", "**/*", NULL, NULL, NULL, NULL);
    char out[4096];
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == -1);
    CHECK(strstr(out, "[aborted]") != NULL);
    tools_set_abort(NULL);
    tool_call_free(&tc);
}

static void test_dynamic_tool_params(void) {
    char *big = malloc(12000);
    CHECK(big != NULL);
    int pos = snprintf(big, 12000, "<tool_call>\n<function=edit>\n");
    for (int i = 0; i < 20; i++) {
        pos += snprintf(big + pos, (size_t)(12000 - pos), "<parameter=k%d>v%d</parameter>\n", i, i);
    }
    pos += snprintf(big + pos, (size_t)(12000 - pos), "<parameter=replacement>");
    for (int i = 0; i < 4096; i++) big[pos++] = 'A';
    pos += snprintf(big + pos, (size_t)(12000 - pos), "</parameter>\n</tool_call>");

    tool_call tc = {0};
    CHECK(tools_parse_call(big, &tc) == 1);
    CHECK(!strcmp(tc.func_name, "edit"));
    CHECK(tc.n_params == 21);
    CHECK(!strcmp(tool_get_param(&tc, "k19", ""), "v19"));
    const char *rep = tool_get_param(&tc, "replacement", "");
    CHECK((int)strlen(rep) == 4096);
    CHECK(rep[0] == 'A' && rep[4095] == 'A');

    tool_call cp = {0};
    CHECK(tool_call_copy(&cp, &tc) == 0);
    CHECK(cp.n_params == 21);
    CHECK((int)strlen(tool_get_param(&cp, "replacement", "")) == 4096);

    tool_call_free(&tc);
    tool_call_free(&cp);
    free(big);
}

static void test_inkling2_chat_fmt(void) {
    xellm_chat_fmt fmt;
    xellm_get_chat_fmt(XELLM_CHAT_INKLING2, &fmt);
    CHECK(fmt.style == XELLM_CHAT_INKLING2);
    CHECK(!strcmp(fmt.asst_role, "model"));
    CHECK(!strcmp(fmt.think_open, "<|content_thinking|>"));
    CHECK(!strcmp(fmt.think_close, "<|end_message|>"));
    CHECK(!strcmp(fmt.tool_open, "<|content_invoke_tool_json|>"));
    CHECK(!strcmp(fmt.tool_close, "<|end_message|>"));

    const char *schema = tools_read_schema_for_style(XELLM_CHAT_INKLING2);
    CHECK(schema && schema[0] == '[');
    CHECK(strstr(schema, "\"name\":\"read\"") != NULL);

    schema = tools_schema_for_style(XELLM_CHAT_INKLING2, XELLM_TOOLS_READ | XELLM_TOOLS_WRITE);
    struct json_value_s *parsed = json_parse(schema, strlen(schema));
    CHECK(parsed != NULL);
    free(parsed);

    tool_call tc = {0};
    const char *raw = "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"src/main.c\",\"start_line\":10}}<|end_message|>";
    CHECK(tools_parse_call(raw, &tc) == 1);
    CHECK(tc.func_name && !strcmp(tc.func_name, "read"));
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "src/main.c"));
    CHECK(!strcmp(tool_get_param(&tc, "start_line", ""), "10"));
    tool_call_free(&tc);

    const char *partial = "<|content_invoke_tool_json|>{\"name\":\"glob_files\",\"args\":{\"pattern\":\"*.c\"";
    CHECK(tools_parse_streaming(partial, &tc) == 1);
    CHECK(tc.func_name && !strcmp(tc.func_name, "glob_files"));
    CHECK(!strcmp(tool_get_param(&tc, "pattern", ""), "*.c"));
    tool_call_free(&tc);

    /* Flat top-level params (no "args" wrapper) and "arguments" alias */
    const char *flat = "<|content_invoke_tool_json|>{\"name\":\"glob_files\",\"description\":\"List files\",\"limit\":50,\"pattern\":\"*\"}<|end_message|>";
    CHECK(tools_parse_call(flat, &tc) == 1);
    CHECK(tc.func_name && !strcmp(tc.func_name, "glob_files"));
    CHECK(!strcmp(tool_get_param(&tc, "pattern", ""), "*"));
    CHECK(!strcmp(tool_get_param(&tc, "limit", ""), "50"));
    CHECK(tool_get_param(&tc, "description", NULL) == NULL);
    tool_call_free(&tc);

    const char *with_arguments = "<|content_invoke_tool_json|>{\"name\":\"read\",\"arguments\":{\"path\":\"README.md\",\"limit\":10}}<|end_message|>";
    CHECK(tools_parse_call(with_arguments, &tc) == 1);
    CHECK(tc.func_name && !strcmp(tc.func_name, "read"));
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "README.md"));
    CHECK(!strcmp(tool_get_param(&tc, "limit", ""), "10"));
    tool_call_free(&tc);
}

static void test_think_cfg_and_utf8(void) {
    xellm_think_cfg cfg;
    char msg[256], sbuf[64];

    /* Inkling-2 default + llama.cpp effort_map aliases & floats */
    xellm_think_init(&cfg, XELLM_CHAT_INKLING2, 1, NULL, -1);
    CHECK(cfg.enabled == 1 && cfg.budget == -1);
    CHECK(!strcmp(cfg.effort_name, "high"));
    CHECK(!strcmp(cfg.effort_val, "0.9"));
    xellm_think_format_short(&cfg, XELLM_CHAT_INKLING2, sbuf, sizeof sbuf);
    CHECK(!strcmp(sbuf, "high (0.9)"));
    xellm_think_format_status(&cfg, XELLM_CHAT_INKLING2, msg, sizeof msg);
    CHECK(strstr(msg, "high (0.9)") != NULL && strstr(msg, "minimal") != NULL && strstr(msg, "xhigh") != NULL);

    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "off", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 0 && !strcmp(cfg.effort_val, "0"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "none", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 0 && !strcmp(cfg.effort_val, "0"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "minimal", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && !strcmp(cfg.effort_val, "0.1"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "low", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && !strcmp(cfg.effort_val, "0.2"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "medium", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && !strcmp(cfg.effort_val, "0.7"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "on", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && !strcmp(cfg.effort_val, "0.9"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "xhigh", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && !strcmp(cfg.effort_val, "0.99"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "max", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && !strcmp(cfg.effort_val, "0.99"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "0%", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 0 && cfg.budget == 0 && !strcmp(cfg.effort_val, "0"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "25%", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == -1 && !strcmp(cfg.effort_val, "0.25"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "50%", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == -1 && !strcmp(cfg.effort_val, "0.5"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "90%", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == -1 && !strcmp(cfg.effort_val, "0.9"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "100%", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == -1 && !strcmp(cfg.effort_val, "0.99"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "105%", msg, sizeof msg) != 0);
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "-5%", msg, sizeof msg) != 0);
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "0.50", msg, sizeof msg) != 0);
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "1.2", msg, sizeof msg) != 0);
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "-0.1", msg, sizeof msg) != 0);

    /* Qwen4 effort levels: off | low | high (default) | xhigh + optional token budget */
    xellm_think_init(&cfg, XELLM_CHAT_QWEN4, 1, NULL, -1);
    CHECK(cfg.enabled == 1 && cfg.budget == -1);
    CHECK(!strcmp(cfg.effort_name, "high") && !strcmp(cfg.effort_val, "high"));
    CHECK(!strcmp(xellm_qwen4_effort_marker(cfg.effort_val), "Reasoning effort is set to high."));
    xellm_think_format_short(&cfg, XELLM_CHAT_QWEN4, sbuf, sizeof sbuf);
    CHECK(!strcmp(sbuf, "high"));
    xellm_think_format_status(&cfg, XELLM_CHAT_QWEN4, msg, sizeof msg);
    CHECK(strstr(msg, "off|low|high|xhigh") != NULL);

    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_QWEN4, "off", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 0 && !strcmp(cfg.effort_val, "off"));
    CHECK(!strcmp(xellm_qwen4_effort_marker(cfg.effort_val), "Reasoning effort is set to off."));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_QWEN4, "low", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && !strcmp(cfg.effort_val, "low"));
    CHECK(!strcmp(xellm_qwen4_effort_marker(cfg.effort_val), "Reasoning effort is set to low."));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_QWEN4, "xhigh", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && !strcmp(cfg.effort_val, "xhigh"));
    CHECK(!strcmp(xellm_qwen4_effort_marker(cfg.effort_val), "Reasoning effort is set to xhigh."));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_QWEN4, "on", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && !strcmp(cfg.effort_val, "high"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_QWEN4, "256", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == 256 && !strcmp(cfg.effort_val, "high"));
    xellm_think_format_short(&cfg, XELLM_CHAT_QWEN4, sbuf, sizeof sbuf);
    CHECK(!strcmp(sbuf, "high (max 256 tok)"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_QWEN4, "medium", msg, sizeof msg) != 0);
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_QWEN4, "minimal", msg, sizeof msg) != 0);

    /* Binary models: token budget + helpful rejection on effort names */
    xellm_think_init(&cfg, XELLM_CHAT_CHATML, 1, NULL, -1);
    CHECK(cfg.enabled == 1 && cfg.budget == -1);
    xellm_think_format_short(&cfg, XELLM_CHAT_CHATML, sbuf, sizeof sbuf);
    CHECK(!strcmp(sbuf, "on"));
    xellm_think_format_status(&cfg, XELLM_CHAT_CHATML, msg, sizeof msg);
    CHECK(strstr(msg, "max token count") != NULL);

    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_CHATML, "low", msg, sizeof msg) != 0);
    CHECK(strstr(msg, "max token count") != NULL);
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_CHATML, "256", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == 256);
    xellm_think_format_short(&cfg, XELLM_CHAT_CHATML, sbuf, sizeof sbuf);
    CHECK(!strcmp(sbuf, "max 256 tok"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_CHATML, "off", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 0 && cfg.budget == 0);
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_CHATML, "unlimited", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == -1);

    /* Token budget k/K suffix helper */
    int tok_out = -1;
    CHECK(xellm_parse_tok_budget("1k", &tok_out) == 0 && tok_out == 1024);
    CHECK(xellm_parse_tok_budget("2K", &tok_out) == 0 && tok_out == 2048);
    CHECK(xellm_parse_tok_budget("1.5k", &tok_out) == 0 && tok_out == 1536);
    CHECK(xellm_parse_tok_budget("0.5k", &tok_out) == 0 && tok_out == 512);
    CHECK(xellm_parse_tok_budget("512", &tok_out) == 0 && tok_out == 512);
    CHECK(xellm_parse_tok_budget("0", &tok_out) == 0 && tok_out == 0);
    CHECK(xellm_parse_tok_budget("-1k", &tok_out) != 0);
    CHECK(xellm_parse_tok_budget("1km", &tok_out) != 0);
    CHECK(xellm_parse_tok_budget("abc", &tok_out) != 0);
    CHECK(xellm_parse_tok_budget("", &tok_out) != 0);

    /* k/K suffix across all model styles + Inkling2 50% vs 512 / 1k disambiguation */
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_QWEN4, "1.5k", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == 1536);
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_CHATML, "2K", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == 2048);
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "50%", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == -1 && !strcmp(cfg.effort_val, "0.5"));
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "512", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == 512);
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "0.5k", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == 512);
    CHECK(xellm_think_parse_arg(&cfg, XELLM_CHAT_INKLING2, "1k", msg, sizeof msg) == 0);
    CHECK(cfg.enabled == 1 && cfg.budget == 1024);

    /* UTF-8 completeness check */
    CHECK(xellm_utf8_complete("hello", 5) == 1);
    CHECK(xellm_utf8_complete("café", (int)strlen("café")) == 1);
    CHECK(xellm_utf8_complete("—", 3) == 1);
    CHECK(xellm_utf8_complete("—", 2) == 0);
    CHECK(xellm_utf8_complete("é", 1) == 0);
    CHECK(xellm_utf8_complete("😊", 4) == 1);
    CHECK(xellm_utf8_complete("😊", 3) == 0);
}

static void exec_mock_xml(const char *xml, char *out, size_t cap) {
    tool_call tc = {0};
    CHECK(tools_parse_call(xml, &tc) == 1);
    tools_execute(&tc, out, cap);
    tool_call_free(&tc);
}

static int exec_mock_xml_rc(const char *xml, char *out, size_t cap) {
    tool_call tc = {0};
    CHECK(tools_parse_call(xml, &tc) == 1);
    int rc = tools_execute(&tc, out, cap);
    tool_call_free(&tc);
    return rc;
}

static void test_schema_flags_and_gating(void) {
    /* Verify read-only vs read+write across all 5 styles */
    xellm_chat_style styles[] = {
        XELLM_CHAT_CHATML, XELLM_CHAT_GEMMA4, XELLM_CHAT_QWEN35, XELLM_CHAT_INKLING2, XELLM_CHAT_QWEN4
    };
    for (int i = 0; i < 5; i++) {
        const char *sr = tools_schema_for_style(styles[i], XELLM_TOOLS_READ);
        CHECK(sr != NULL && strstr(sr, "read") != NULL);
        CHECK(strstr(sr, "write_file") == NULL);
        CHECK(strstr(sr, "edit") == NULL);

        const char *sw = tools_schema_for_style(styles[i], XELLM_TOOLS_WRITE);
        CHECK(sw != NULL && strstr(sw, "read") == NULL);
        CHECK(strstr(sw, "write_file") != NULL);
        CHECK(strstr(sw, "edit") != NULL);

        const char *srw = tools_schema_for_style(styles[i], XELLM_TOOLS_READ | XELLM_TOOLS_WRITE);
        CHECK(srw != NULL && strstr(srw, "read") != NULL);
        CHECK(strstr(srw, "glob_files") != NULL);
        CHECK(strstr(srw, "grep_files") != NULL);
        CHECK(strstr(srw, "write_file") != NULL);
        CHECK(strstr(srw, "edit") != NULL);
        CHECK(!strstr(srw, "/approve") && !strstr(srw, "buffered") && !strstr(srw, "staged"));
    }

    /* Gating: write_file / edit fail when XELLM_TOOLS_WRITE is off */
    char out[1024];
    tools_set_flags(XELLM_TOOLS_READ);
    CHECK(tools_get_flags() == XELLM_TOOLS_READ);
    tool_call tc = {0};
    make_tc3(&tc, "write_file", "path", "foo.txt", "content", "hi", NULL, NULL);
    CHECK(tools_execute(&tc, out, sizeof out) != 0);
    CHECK(strstr(out, "disabled") != NULL);
    make_tc3(&tc, "edit", "path", "foo.txt", "old_text", "a", "new_text", "b");
    CHECK(tools_execute(&tc, out, sizeof out) != 0);
    CHECK(strstr(out, "disabled") != NULL);

    /* Gating: read fails when XELLM_TOOLS_READ is off */
    tools_set_flags(XELLM_TOOLS_WRITE);
    make_tc3(&tc, "read", "path", "src/agent/tools/tools.h", NULL, NULL, NULL, NULL);
    CHECK(tools_execute(&tc, out, sizeof out) != 0);
    CHECK(strstr(out, "disabled") != NULL);

    tools_set_flags(XELLM_TOOLS_READ);
    tool_call_free(&tc);
}

static void test_mock_workflow_write_and_approve(void) {
    char orig_cwd[1024];
    CHECK(getcwd(orig_cwd, sizeof orig_cwd) != NULL);
    char tmpl[] = "/tmp/xellm_vfs_t1_XXXXXX";
    char *tmp = mkdtemp(tmpl);
    CHECK(tmp != NULL);
    CHECK(chdir(tmp) == 0);

    tools_vfs_discard();
    tools_set_flags(XELLM_TOOLS_READ | XELLM_TOOLS_WRITE);
    char out[8192];

    /* Step 1: model calls write_file to create a new virtual file in a subdir */
    int rc = exec_mock_xml_rc(
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>sub/hello.txt</parameter>\n"
        "<parameter=content>line one\nmagic_token_42\nline three\n</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(rc == 0);
    CHECK(!strcmp(out, "ok: created 'sub/hello.txt' (3 lines, 34 bytes)"));
    CHECK(tools_vfs_count() == 1);
    /* Must NOT exist on disk yet */
    CHECK(access("sub/hello.txt", F_OK) != 0);

    /* Step 2: glob_files sees the new virtual file */
    exec_mock_xml(
        "<tool_call>\n<function=glob_files>\n"
        "<parameter=pattern>*.txt</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(strstr(out, "sub/hello.txt") != NULL);

    /* Step 3: read with ./ prefix normalizes path and reads VFS buffer */
    exec_mock_xml(
        "<tool_call>\n<function=read>\n"
        "<parameter=path>./sub/hello.txt</parameter>\n"
        "<parameter=end_line>-1</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(strstr(out, "1: line one") != NULL);
    CHECK(strstr(out, "\n2: magic_token_42") != NULL);
    CHECK(strstr(out, "\n3: line three") != NULL);

    /* Step 4: grep_files finds magic_token_42 in the virtual file */
    exec_mock_xml(
        "<tool_call>\n<function=grep_files>\n"
        "<parameter=pattern>magic_token_42</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(strstr(out, "sub/hello.txt:2: magic_token_42") != NULL);

    CHECK(symlink("/tmp", "escape") == 0);
    const char *blocked[] = { "read", "glob_files", "grep_files", "write_file", "edit" };
    for (size_t i = 0; i < sizeof blocked / sizeof blocked[0]; i++) {
        tool_call call = {0};
        make_tc3(&call, blocked[i], "path", "escape/file.txt", "pattern", "*", "content", "x");
        CHECK(tools_execute(&call, out, sizeof out) != 0);
        CHECK(strstr(out, "path must be relative") != NULL);
        tool_call_free(&call);
    }
    CHECK(unlink("escape") == 0);
    CHECK(exec_mock_xml_rc(
        "<tool_call><function=edit><parameter=path>sub/../sub/hello.txt</parameter>"
        "<parameter=oldString>line one</parameter><parameter=newString>\n  line ONE\n</parameter>"
        "</function></tool_call>", out, sizeof out) == 0);
    CHECK(tools_vfs_count() == 1);

    /* Step 5: summary & diff before approve */
    CHECK(tools_vfs_summary(out, sizeof out) == 1);
    CHECK(strstr(out, "[A] sub/hello.txt") != NULL);
    CHECK(tools_vfs_diff(out, sizeof out) == 1);
    CHECK(strstr(out, "+++ b/sub/hello.txt") != NULL);
    CHECK(strstr(out, "+magic_token_42") != NULL);

    CHECK(symlink("/tmp", "sub") == 0);
    CHECK(tools_vfs_apply(out, sizeof out) < 0);
    CHECK(tools_vfs_count() == 1);
    CHECK(unlink("sub") == 0);

    /* Step 6: /approve (tools_vfs_apply) writes to disk & clears VFS */
    CHECK(tools_vfs_apply(out, sizeof out) == 1);
    CHECK(tools_vfs_count() == 0);
    CHECK(strstr(out, "applied: sub/hello.txt") != NULL);
    CHECK(access("sub/hello.txt", F_OK) == 0);

    FILE *f = fopen("sub/hello.txt", "rb");
    CHECK(f != NULL);
    char disk[256] = {0};
    size_t nr = fread(disk, 1, sizeof disk - 1, f);
    fclose(f);
    CHECK(nr > 0);
    CHECK(!strcmp(disk, "  line ONE\nmagic_token_42\nline three\n"));

    unlink("sub/hello.txt");
    rmdir("sub");
    CHECK(chdir(orig_cwd) == 0);
    rmdir(tmp);
    tools_set_flags(XELLM_TOOLS_READ);
}

static void test_edit_creates_nested_file(void) {
    char cwd[1024], tmpl[] = "/tmp/xellm_edit_create_XXXXXX", out[2048];
    CHECK(getcwd(cwd, sizeof cwd) != NULL);
    CHECK(mkdtemp(tmpl) != NULL && chdir(tmpl) == 0);
    tools_set_flags(XELLM_TOOLS_READ | XELLM_TOOLS_WRITE);
    const char *create =
        "<tool_call><function=edit><parameter=path>new/nested/file.txt</parameter>"
        "<parameter=oldString></parameter><parameter=newString>first line</parameter>"
        "</function></tool_call>";
    CHECK(exec_mock_xml_rc(create, out, sizeof out) == 0);
    CHECK(!strcmp(out, "ok: created 'new/nested/file.txt'"));
    CHECK(access("new", F_OK) != 0);
    CHECK(exec_mock_xml_rc(
        "<tool_call><function=read><parameter=path>./new/nested/file.txt</parameter>"
        "<parameter=offset>1</parameter></function></tool_call>", out, sizeof out) == 0);
    CHECK(strstr(out, "1: first line") != NULL);
    CHECK(tools_vfs_apply(out, sizeof out) == 1);
    CHECK(access("new/nested/file.txt", F_OK) == 0);
    CHECK(exec_mock_xml_rc(create, out, sizeof out) != 0);
    CHECK(tools_vfs_count() == 0);
    CHECK(exec_mock_xml_rc(
        "<tool_call><function=edit><parameter=path>new/nested/raced.txt</parameter>"
        "<parameter=oldString></parameter><parameter=newString>staged text</parameter>"
        "</function></tool_call>", out, sizeof out) == 0);
    FILE *other = fopen("new/nested/raced.txt", "wb");
    CHECK(other != NULL);
    CHECK(fputs("external text", other) >= 0 && fclose(other) == 0);
    CHECK(tools_vfs_apply(out, sizeof out) < 0);
    tools_vfs_discard();
    other = fopen("new/nested/raced.txt", "rb");
    CHECK(other != NULL && fgets(out, sizeof out, other) && !strcmp(out, "external text"));
    CHECK(fclose(other) == 0 && unlink("new/nested/raced.txt") == 0);
    CHECK(unlink("new/nested/file.txt") == 0);
    CHECK(rmdir("new/nested") == 0 && rmdir("new") == 0);
    CHECK(chdir(cwd) == 0 && rmdir(tmpl) == 0);
    tools_set_flags(XELLM_TOOLS_READ);
}

static void test_mock_workflow_edit_and_discard(void) {
    char orig_cwd[1024];
    CHECK(getcwd(orig_cwd, sizeof orig_cwd) != NULL);
    char tmpl[] = "/tmp/xellm_vfs_t2_XXXXXX";
    char *tmp = mkdtemp(tmpl);
    CHECK(tmp != NULL);
    CHECK(chdir(tmp) == 0);

    const char *initial = "alpha\nfoo = 1\nbar = 2\nfoo = 3\nomega\n";
    FILE *f = fopen("app.c", "wb");
    CHECK(f != NULL);
    fwrite(initial, 1, strlen(initial), f);
    fclose(f);

    tools_vfs_discard();
    tools_set_flags(XELLM_TOOLS_READ | XELLM_TOOLS_WRITE);
    char out[8192];

    /* 0-match old_text -> explicit error */
    int rc = exec_mock_xml_rc(
        "<tool_call>\n<function=edit>\n"
        "<parameter=path>app.c</parameter>\n"
        "<parameter=old_text>nonexistent_xyz</parameter>\n"
        "<parameter=new_text>zzz</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(rc != 0);
    CHECK(strstr(out, "not found") != NULL);
    CHECK(tools_vfs_count() == 0);

    /* Ambiguous multi-match with replace_all=false -> explicit error */
    rc = exec_mock_xml_rc(
        "<tool_call>\n<function=edit>\n"
        "<parameter=path>app.c</parameter>\n"
        "<parameter=old_text>foo</parameter>\n"
        "<parameter=new_text>baz</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(rc != 0);
    CHECK(strstr(out, "matched 2 times") != NULL);
    CHECK(tools_vfs_count() == 0);

    /* Scoped search-and-replace on line 2 only -> succeeds */
    rc = exec_mock_xml_rc(
        "<tool_call>\n<function=edit>\n"
        "<parameter=path>app.c</parameter>\n"
        "<parameter=old_text>foo</parameter>\n"
        "<parameter=new_text>scoped_foo</parameter>\n"
        "<parameter=start_line>2</parameter>\n"
        "<parameter=end_line>2</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(rc == 0);
    CHECK(tools_vfs_count() == 1);

    /* XML arguments may spell replaceAll as True. */
    rc = exec_mock_xml_rc(
        "<tool_call>\n<function=edit>\n"
        "<parameter=path>app.c</parameter>\n"
        "<parameter=oldString>=</parameter>\n"
        "<parameter=newString>:=</parameter>\n"
        "<parameter=replaceAll>True</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(rc == 0);
    CHECK(!strcmp(out, "ok: edited 'app.c' (3 replacements, 5 lines)"));

    /* grep_files sees updated VFS content, NOT stale disk content */
    exec_mock_xml(
        "<tool_call>\n<function=grep_files>\n"
        "<parameter=pattern>scoped_foo := 1</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(strstr(out, "app.c:2: scoped_foo := 1") != NULL);

    /* Line-range edit out of bounds -> explicit error */
    rc = exec_mock_xml_rc(
        "<tool_call>\n<function=edit>\n"
        "<parameter=path>app.c</parameter>\n"
        "<parameter=start_line>10</parameter>\n"
        "<parameter=end_line>12</parameter>\n"
        "<parameter=new_text>oops</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(rc != 0);
    CHECK(strstr(out, "out of bounds") != NULL);

    /* Valid line-range edit on line 1 */
    rc = exec_mock_xml_rc(
        "<tool_call>\n<function=edit>\n"
        "<parameter=path>app.c</parameter>\n"
        "<parameter=start_line>1</parameter>\n"
        "<parameter=end_line>1</parameter>\n"
        "<parameter=new_text>ALPHA_V2</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(rc == 0);

    /* read shows updated numbered lines */
    exec_mock_xml(
        "<tool_call>\n<function=read>\n"
        "<parameter=path>app.c</parameter>\n"
        "<parameter=end_line>-1</parameter>\n"
        "</function>\n</tool_call>",
        out, sizeof out);
    CHECK(strstr(out, "1: ALPHA_V2") != NULL);
    CHECK(strstr(out, "\n2: scoped_foo := 1") != NULL);
    CHECK(strstr(out, "\n4: foo := 3") != NULL);

    /* diff shows --- a/app.c and +++ b/app.c */
    CHECK(tools_vfs_diff(out, sizeof out) == 1);
    CHECK(strstr(out, "--- a/app.c") != NULL);
    CHECK(strstr(out, "+++ b/app.c") != NULL);
    CHECK(strstr(out, "-alpha") != NULL);
    CHECK(strstr(out, "+ALPHA_V2") != NULL);

    /* Discard leaves disk completely untouched */
    tools_vfs_discard();
    CHECK(tools_vfs_count() == 0);
    f = fopen("app.c", "rb");
    CHECK(f != NULL);
    char disk[256] = {0};
    fread(disk, 1, sizeof disk - 1, f);
    fclose(f);
    CHECK(!strcmp(disk, initial));

    unlink("app.c");
    CHECK(chdir(orig_cwd) == 0);
    rmdir(tmp);
    tools_set_flags(XELLM_TOOLS_READ);
}

static void test_pretty_diff_formatter(void) {
    const char *old_txt =
        "line 1\nline 2\nline 3\nint x = foo_old(1);\nline 5\nline 6\n"
        "line 7\nline 8\nline 9\nline 10\nint y = bar_old(2);\nline 12\nline 13\n";
    const char *new_txt =
        "line 1\nline 2\nline 3\nint x = foo_new(1);\nline 5\nline 6\n"
        "line 7\nline 8\nline 9\nline 10\nint y = bar_new(2);\nline 12\nline 13\n";

    char out[8192];
    int n = tools_format_diff_pretty("src/demo.c", old_txt, new_txt, 0, 1, 2,
                                     0 /* dark */, 1 /* color */, 0 /* max_lines */,
                                     out, sizeof out);
    CHECK(n > 0);
    /* Header has bold path and +2 -2, NO @@ hunk header */
    CHECK(strstr(out, "\033[1msrc/demo.c\033[0m") != NULL);
    CHECK(strstr(out, "\033[32m+2\033[0m") != NULL);
    CHECK(strstr(out, "\033[31m-2\033[0m") != NULL);
    CHECK(strstr(out, "@@") == NULL);
    /* 2-line context around line 4 (lines 2,3 and 5,6), line 1 omitted, separator before line 9 */
    CHECK(strstr(out, "line 1\n") == NULL);
    CHECK(strstr(out, "line 2\n") != NULL);
    CHECK(strstr(out, "line 6\n") != NULL);
    CHECK(strstr(out, "line 7\n") == NULL);
    CHECK(strstr(out, "\xc2\xb7\xc2\xb7\xc2\xb7") != NULL);
    /* Word-level highlight ANSI codes (dark theme) and line resets */
    CHECK(strstr(out, "\033[48;2;72;28;28;38;2;245;215;215m") != NULL);
    CHECK(strstr(out, "\033[48;2;145;45;45;38;2;255;245;245m\033[1mfoo_old") != NULL);
    CHECK(strstr(out, "\033[48;2;24;68;32;38;2;215;245;215m") != NULL);
    CHECK(strstr(out, "\033[48;2;42;130;58;38;2;240;255;240m\033[1mfoo_new") != NULL);
    CHECK(strstr(out, "\033[0m\n") != NULL);

    /* Light theme colors */
    n = tools_format_diff_pretty(NULL, "hello world\n", "hello there\n", 0, 10, 2,
                                 1 /* light */, 1 /* color */, 0, out, sizeof out);
    CHECK(n > 0);
    CHECK(strstr(out, " 10 ") != NULL);
    CHECK(strstr(out, "\033[48;2;255;220;220;38;2;55;15;15m") != NULL);
    CHECK(strstr(out, "\033[48;2;255;140;140;38;2;30;0;0m\033[1mworld") != NULL);
    CHECK(strstr(out, "\033[48;2;218;245;218;38;2;15;55;15m") != NULL);
    CHECK(strstr(out, "\033[48;2;130;220;130;38;2;0;30;0m\033[1mthere") != NULL);

    /* max_lines truncation */
    n = tools_format_diff_pretty("new.txt", "", "a\nb\nc\nd\ne\n", 1, 1, 2,
                                 0, 1, 3, out, sizeof out);
    CHECK(n > 0);
    CHECK(strstr(out, "(new)") != NULL);
    CHECK(strstr(out, "+2 more lines") != NULL);

    /* edit schema puts oldString before newString */
    const char *sch = tools_schema_for(XELLM_TOOLS_READ | XELLM_TOOLS_WRITE);
    const char *p_old = strstr(sch, "\"oldString\"");
    const char *p_new = strstr(sch, "\"newString\"");
    CHECK(p_old != NULL && p_new != NULL && p_old < p_new);
}

int main(void) {
    test_schema();
    test_parse();
    test_exec_read_file();
    test_exec_glob();
    test_inkling2_chat_fmt();
    test_exec_grep();
    test_gemma4_tools_and_fmt();
    test_qwen35_tools_and_fmt();
    test_qwen4_tools_and_fmt();
    test_streaming_partial_tags_and_abort();
    test_dynamic_tool_params();
    test_think_cfg_and_utf8();
    test_schema_flags_and_gating();
    test_mock_workflow_write_and_approve();
    test_mock_workflow_edit_and_discard();
    test_edit_creates_nested_file();
    test_pretty_diff_formatter();
    DONE("test_tools");
}
