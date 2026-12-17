/* Terminal probe, theme detection, line tracking, progress bars & UTF-8 helpers. */
#ifndef XELLM_TERM_H
#define XELLM_TERM_H

#include "streamer.h"
#include "chat_ui.h"

int  term_effective_col(int col, int cols);
void term_move_back_up(FILE *out, int col, int cols);
int  term_clamp_bar_width(int term_cols, const char *prefix, const char *suffix, int want_width);
int  utf8_skip_ansi_seq(const char *s, int i, int len);
const char *term_shorten_home(const char *path, char *buf, size_t cap);

#endif
