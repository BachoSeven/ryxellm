#define _GNU_SOURCE
#include "cli_commands.h"
#include "streamer.h"
#include <string.h>

int cmd_debug(int argc, char **argv) {
    const char *sub = NULL;
    display_mode disp = DISPLAY_MODE_STANDARD;
    double tps = 25.0;
    int tps_set = 0;
    int theme_override = -1;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (is_help(a)) {
            usage_debug(stdout);
            return 0;
        }
        if (a[0] != '-') {
            if (sub) {
                fprintf(stderr, "error: unexpected extra argument '%s'\n", a);
                return 2;
            }
            sub = a;
            continue;
        }
        if (!strcmp(a, "--light")) { theme_override = 1; continue; }
        if (!strcmp(a, "--dark") || !strcmp(a, "--no-light")) { theme_override = 0; continue; }

        size_t len = strcspn(a, "=");
        int display = len == 9 && !strncmp(a, "--display", len);
        int theme = len == 7 && !strncmp(a, "--theme", len);
        int speed = (len == 5 && !strncmp(a, "--tps", len)) ||
                    (len == 8 && !strncmp(a, "--tg-tps", len));
        if (!display && !theme && !speed) {
            fprintf(stderr, "error: unknown debug option '%s'\n", a);
            return 2;
        }
        const char *v = a[len] ? a + len + 1 : argv[++i];
        if (!v) {
            fprintf(stderr, "error: %s requires a value\n", a);
            return 2;
        }
        if (display) {
            if (display_mode_parse(v, &disp) != 0) {
                fprintf(stderr, "error: invalid --display '%s' (expected compact, standard or full)\n", v);
                return 2;
            }
        } else if (theme) {
            if (!strcmp(v, "light")) theme_override = 1;
            else if (!strcmp(v, "dark")) theme_override = 0;
            else {
                fprintf(stderr, "error: invalid --theme '%s' (expected light or dark)\n", v);
                return 2;
            }
        } else {
            if (cli_parse_double(v, &tps) != 0 || tps <= 0.0) {
                fprintf(stderr, "error: invalid tps value '%s'\n", v);
                return 2;
            }
            tps_set = 1;
        }
    }
    if (sub && !strcmp(sub, "markdown-renderer")) {
        return cmd_debug_markdown_renderer(tps_set ? tps : 0.0, theme_override);
    }
    if (sub && !strcmp(sub, "tool-renderer")) {
        return cmd_debug_tool_renderer(disp, tps, theme_override);
    }
    if (sub && (!strcmp(sub, "edits") || !strcmp(sub, "diff"))) {
        return cmd_debug_edits(disp, tps, theme_override);
    }
    usage_debug(stderr);
    return 2;
}

void usage_debug(FILE *f) {
    fprintf(f,
        "Usage:\n"
        "  xellm debug markdown-renderer [--tps N] [--theme THEME]\n"
        "  xellm debug tool-renderer [--display MODE] [--tps N] [--theme THEME]\n"
        "  xellm debug edits [--display MODE] [--tps N] [--theme THEME]\n"
        "  xellm debug tps [options] MODEL.gguf (-p PROMPT | --ids ID,...)\n\n"
        "Subcommands:\n"
        "  markdown-renderer  Stream sample markdown through the terminal renderer\n"
        "  tool-renderer      Stream sample thinking + tool calls through the renderer\n"
        "  edits              Showcase streaming edit, write_file, /diff, and /ok\n"
        "  tps                Run inference/agentic loop printing only pp and tg CSV speed data\n\n"
        "Renderer Options:\n"
        "      --display MODE   Display mode: compact, standard, full (default: standard)\n"
        "      --tps, --tg-tps N Token generation speed in tokens/s (default: 25)\n"
        "      --theme THEME    Theme override: light, dark (default: auto-detected)\n"
        "      --light, --dark  Shorthand for --theme light / --theme dark\n"
        "      --no-light       Shorthand for --theme dark\n\n"
        "Example: xellm debug markdown-renderer --tps 25 --theme dark\n\n"
        "Run 'xellm debug tps --help' for tps telemetry options.\n");
}
