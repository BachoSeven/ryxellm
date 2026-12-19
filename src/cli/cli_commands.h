#ifndef XELLM_CLI_COMMANDS_H
#define XELLM_CLI_COMMANDS_H

#include "cli_opts.h"
#include "chat_ui.h"
#include <time.h>

static inline double cli_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int cmd_bench(xellm_model *m, const xellm_cli_opts *o);
int cmd_debug_tps(xellm_model *m, const xellm_cli_opts *o);
int cmd_cache(int argc, char **argv);
void usage_cache(FILE *f);
int cmd_run(xellm_model *m, const xellm_cli_opts *o);
int cmd_serve(xellm_model *m, const xellm_cli_opts *o);
int cmd_logits(xellm_model *m, const xellm_cli_opts *o);
int cmd_ocr(xellm_model *m, const xellm_cli_opts *o, chat_load_bar *progress);
int ocr_terminal(int fd, const xellm_cli_opts *o);
int cmd_debug(int argc, char **argv);
void usage_debug(FILE *f);

#endif
