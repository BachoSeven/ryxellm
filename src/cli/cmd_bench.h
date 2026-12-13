#ifndef LFM_CMD_BENCH_H
#define LFM_CMD_BENCH_H

#include "model.h"

struct opts;
int cmd_bench(lfm_model *m, const struct opts *o);
int cmd_debug_tps(lfm_model *m, const struct opts *o);

#endif
