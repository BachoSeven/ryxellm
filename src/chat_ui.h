#ifndef LFM_CHAT_UI_H
#define LFM_CHAT_UI_H

#include "model.h"

typedef struct {
    int enabled;
    double t0;
    double t_last;
    int last_pct;
    double last_frac;
    char model_name[128];
    char last_label[64];
} chat_load_bar;

void chat_load_bar_init(chat_load_bar *lb, const char *model_path, int enabled);
void chat_load_bar_update_ex(chat_load_bar *lb, double base_pct, double span_pct,
                             int cur_step, int total_steps, const char *label);
void chat_load_bar_update(chat_load_bar *lb, int pct, const char *label);
void chat_load_bar_clear(chat_load_bar *lb);
void chat_load_model_cb(void *user, const char *stage, size_t cur, size_t total);

struct opts;
int cmd_chat(lfm_model *m, const struct opts *o, chat_load_bar *lb);

#endif
