#ifndef LFM_CMD_BENCH_H
#define LFM_CMD_BENCH_H

#include "model.h"

struct lfm_cli_opts;
int cmd_bench(lfm_model *m, const struct lfm_cli_opts *o);
int cmd_debug_tps(lfm_model *m, const struct lfm_cli_opts *o);

#endif
