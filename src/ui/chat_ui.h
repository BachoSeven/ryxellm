#ifndef XELLM_CHAT_UI_H
#define XELLM_CHAT_UI_H

#include "model.h"
#include "streamer.h"
#include <stdio.h>

typedef struct {
    int enabled;
    FILE *out;
    const char *title;
    double t0;
    double t_last;
    int last_pct;
    double last_frac;
    char model_name[128];
    char last_label[64];
} chat_load_bar;

void chat_load_bar_init(chat_load_bar *lb, const char *model_path, FILE *out, const char *title, int enabled);
void chat_load_bar_update_ex(chat_load_bar *lb, double base_pct, double span_pct,
                             int cur_step, int total_steps, const char *label);
void chat_load_bar_update(chat_load_bar *lb, int pct, const char *label);
void chat_load_bar_clear(chat_load_bar *lb);
void chat_load_model_cb(void *user, const char *stage, size_t cur, size_t total);

struct xellm_cli_opts;
int cmd_chat(xellm_model *m, const struct xellm_cli_opts *o, chat_load_bar *lb);
int cmd_debug_markdown_renderer(double tps, int theme_override);
int cmd_debug_tool_renderer(display_mode mode, double tps, int theme_override);
int cmd_debug_edits(display_mode mode, double tps, int theme_override);

#endif
