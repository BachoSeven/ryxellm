#include "../src/tools.h"
#include "check.h"
#include <string.h>

static void test_schema(void) {
    const char *s = tools_read_schema();
    CHECK(s != NULL);
    CHECK(strstr(s, "<tools>") != NULL);
    CHECK(strstr(s, "read_file") != NULL);
    CHECK(strstr(s, "glob_files") != NULL);
    CHECK(strstr(s, "grep_files") != NULL);
    CHECK(strstr(s, "</tools>") != NULL);
}

static void test_parse(void) {
    const char *xml =
        "Some thought\n"
        "<tool_call>\n"
        "<function=read_file>\n"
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

    tool_call tc;
    CHECK(tools_parse_call(xml, &tc) == 1);
    CHECK(!strcmp(tc.func_name, "read_file"));
    CHECK(tc.n_params == 3);
    CHECK(!strcmp(tool_get_param(&tc, "path", ""), "src/main.c"));
    CHECK(!strcmp(tool_get_param(&tc, "start_line", ""), "10"));
    CHECK(!strcmp(tool_get_param(&tc, "end_line", ""), "25"));
    CHECK(!strcmp(tool_get_param(&tc, "missing", "default"), "default"));

    /* Incomplete / invalid XML */
    CHECK(tools_parse_call("<tool_call>", &tc) == 0);
    CHECK(tools_parse_call("<tool_call><function=foo></tool_call>", &tc) == 0);
}

static void test_exec_read_file(void) {
    tool_call tc;
    memset(&tc, 0, sizeof tc);
    strcpy(tc.func_name, "read_file");
    strcpy(tc.params[0].name, "path");
    strcpy(tc.params[0].value, "src/tools.h");
    strcpy(tc.params[1].name, "start_line");
    strcpy(tc.params[1].value, "1");
    strcpy(tc.params[2].name, "end_line");
    strcpy(tc.params[2].value, "5");
    tc.n_params = 3;

    char out[4096] = {0};
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "1 |") != NULL);
    CHECK(strstr(out, "5 |") != NULL);
    CHECK(strstr(out, "6 |") == NULL);

    /* Non-existent file */
    strcpy(tc.params[0].value, "nonexistent_file_12345.xyz");
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) != 0);
    CHECK(strstr(out, "error") != NULL);
}

static void test_exec_glob(void) {
    tool_call tc;
    memset(&tc, 0, sizeof tc);
    strcpy(tc.func_name, "glob_files");
    strcpy(tc.params[0].name, "pattern");
    strcpy(tc.params[0].value, "src/*.h");
    tc.n_params = 1;

    char out[4096] = {0};
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "src/tools.h") != NULL);
    CHECK(strstr(out, "src/quant.h") != NULL);
}

static void test_exec_grep(void) {
    tool_call tc;
    memset(&tc, 0, sizeof tc);
    strcpy(tc.func_name, "grep_files");
    strcpy(tc.params[0].name, "pattern");
    strcpy(tc.params[0].value, "tools_read_schema");
    strcpy(tc.params[1].name, "path");
    strcpy(tc.params[1].value, "src");
    tc.n_params = 2;

    char out[4096] = {0};
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "src/tools.h:") != NULL);
    CHECK(strstr(out, "tools_read_schema") != NULL);

    /* Regex test: outline markdown headers with ^#+ */
    memset(&tc, 0, sizeof tc);
    strcpy(tc.func_name, "grep_files");
    strcpy(tc.params[0].name, "pattern");
    strcpy(tc.params[0].value, "^#+");
    strcpy(tc.params[1].name, "path");
    strcpy(tc.params[1].value, "docs/NOTES.md");
    tc.n_params = 2;
    memset(out, 0, sizeof out);
    CHECK(tools_execute(&tc, out, sizeof out) == 0);
    CHECK(strstr(out, "docs/NOTES.md:1: # lfmx notes") != NULL);
    CHECK(strstr(out, "## Verified") != NULL);
}

int main(void) {
    test_schema();
    test_parse();
    test_exec_read_file();
    test_exec_glob();
    test_exec_grep();
    DONE("test_tools");
}
