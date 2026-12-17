#ifndef XELLM_CMD_BENCH_H
#define XELLM_CMD_BENCH_H

#include "model.h"

struct xellm_cli_opts;
int cmd_bench(xellm_model *m, const struct xellm_cli_opts *o);
int cmd_debug_tps(xellm_model *m, const struct xellm_cli_opts *o);

#endif
