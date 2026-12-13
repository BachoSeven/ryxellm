#ifndef LFM_CMD_BENCH_H
#define LFM_CMD_BENCH_H

#include "model.h"
#include "streamer.h"

struct opts;
int cmd_bench(lfm_model *m, const struct opts *o);
int cmd_debug_markdown_renderer(double tps, int theme_override);
int cmd_debug_tool_renderer(display_mode mode, double tps, int theme_override);
int cmd_debug_edits(display_mode mode, double tps, int theme_override);
int cmd_debug_tps(lfm_model *m, const struct opts *o);

#endif
