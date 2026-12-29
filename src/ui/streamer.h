/* Minimal streaming markdown renderer and live status line for xellm chat */
#ifndef XELLM_STREAMER_H
#define XELLM_STREAMER_H

#define _GNU_SOURCE
#include "gen_stream.h"
#include "tools.h"
#include <ctype.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#define CODE_STYLE_LIGHT "\033[48;2;235;235;235;38;2;16;16;16m"
#define CODE_STYLE_DARK  "\033[48;2;48;52;60;38;2;235;235;235m"
#define CODE_RESET       "\033[49;39m"

#define HEADING_STYLE    "\033[1;38;2;255;255;255;48;2;30;100;210m"
#define HEADING_RESET    "\033[22;39;49m"
#define HEADING_CODE_LIGHT "\033[1;48;2;75;125;200;38;2;255;255;255m"
#define HEADING_CODE_DARK  "\033[1;48;2;52;88;155;38;2;245;248;255m"

/* DEC Private Mode 2026: Synchronized Output (BSU / ESU) for flicker-free terminal updates */
#define SYNC_BEGIN_SEQ   "\033[?2026h"
#define SYNC_END_SEQ     "\033[?2026l"

/* Tracks the visible column width of each emitted \n-terminated line so that
 * physical terminal rows can be recomputed accurately after terminal width reflows. */
typedef struct {
    int *widths;
    int count;
    int cap;
} term_line_tracker;

void line_tracker_reset(term_line_tracker *lt);

void line_tracker_free(term_line_tracker *lt);

void line_tracker_push(term_line_tracker *lt, int width);

int line_tracker_phys_rows(const term_line_tracker *lt, int cols);

typedef enum {
    DISPLAY_MODE_STANDARD = 0,
    DISPLAY_MODE_FULL,
    DISPLAY_MODE_COMPACT,
    DISPLAY_MODE_COUNT
} display_mode;

const char *display_mode_name(display_mode mode);

int display_mode_parse(const char *str, display_mode *out);

typedef struct {
    int is_dim;
    const char *base_style;     /* e.g. "\033[2m" for dim, "" for normal */
    const char *heading_style;  /* e.g. muted blue for dim, bright blue for normal */
    const char *heading_reset;
    const char *heading_code_style;
    const char *code_style;     /* e.g. dimmed code bg for dim, normal code bg for normal */
    const char *code_reset;
    const char *bold_style;     /* "\033[1m" */
    const char *bold_reset;     /* "\033[22;2m" for dim, "\033[22m" for normal */
    const char *italic_style;   /* "\033[3m" */
    const char *italic_reset;   /* "\033[23;2m" for dim, "\033[23m" for normal */
} markdown_palette;

markdown_palette streamer_get_palette(int is_light, int is_dim);

typedef enum {
    SPEC_SRC_NONE = 0,
    SPEC_SRC_NGRAM = 1,
    SPEC_SRC_MTP = 2,
    SPEC_SRC_NGRAM_MATCH = 3
} spec_src_t;

const char *streamer_spec_bg_ex(spec_src_t src, int is_light, int is_dim, int is_code);
const char *streamer_spec_bg(spec_src_t src, int is_light, int is_dim);

typedef struct {
    int in_bold;
    int in_italic;
    int in_inline_code;
    int in_code_block;
    int code_line_start;
    int in_heading;
    int at_line_start;
    int col;
} md_line_state;

typedef struct {
    char *buf;
    uint8_t *src;
    int len;
    int cap;
    int vis_rows;
    md_line_state state;
} md_tail_line;

typedef struct {
    int in_tag;          /* 1 if inside '<...>' tag */
    int in_func_name;    /* 1 if inside '<function=NAME>' after '=' */
    int in_param_name;   /* 1 if inside '<parameter=NAME>' after '=' */
    int is_rewind_func;  /* 1 if current function is 'rewind' */
    int is_note_param;   /* 1 if current parameter is 'note' */
    int in_param_val;    /* 1 if between '<parameter=...>' and '</parameter>' */
    char tag_buf[64];    /* accumulates tag name or func/param name */
    int tag_len;
} raw_tool_state;

typedef struct {
    FILE *out;
    int tty;
    int raw;
    int cols;
    int col;
    int is_light;
    int in_think;
    int think_rendered_lines;
    char *think_buf;
    uint8_t *think_src;
    int think_len;
    int think_cap;
    void (*pp_cb)(void *user, int cur, int total, double t0, int ctx_pos, int max_ctx);
    void *pp_user;
    int in_code_block;
    int code_line_start;
    int is_first_code_line;
    char code_lang[32];
    int in_inline_code;
    int is_bold;
    int is_italic;
    int is_heading;
    int at_line_start;
    int preserve_math, math_delimiter, math_escape;
    int dim_literal, italic_caption;
    const char *title;
    double t_last_stat;
    int pp_toks;
    double pp_speed;
    int ctx;
    double t_start;
    int gen;
    int spec_draft;
    int spec_accept;
    int mtp_draft;
    int mtp_accept;
    int dspark;
    int (*get_pos_fn)(const void *);
    const void *session_ptr;
    char pending[32];
    uint8_t pending_src[32];
    int n_pending;
    char post_think_ws[64];
    int n_post_think_ws;
    int just_finished_think;
    int total_lines; /* lines committed by this streamer */
    int conv_lines;  /* full conversation lines count */
    display_mode disp_mode;
    double t_think_start;
    double think_duration;
    void (*on_think_finish_cb)(void *user, const char *think_text, int len, double duration);
    void (*on_think_finish_src_cb)(void *user, const char *think_text, const uint8_t *think_src, int len, double duration);
    void *think_finish_user;
    int sync_output; /* 1 if terminal supports DEC Mode 2026 synchronized output */
    term_line_tracker *lines; /* optional line-width tracker for reflow-compensated redraws */
    const char *think_open;  /* optional override (default "<think>") */
    const char *think_close; /* optional override (default "</think>") */
    void (*on_text_cb)(void *user, const char *text, int len);
    void (*on_text_src_cb)(void *user, const char *text, const uint8_t *src, int len);
    void *text_user;
    double pp_est_tps;       /* microbenchmark + live-corrected pp tok/s prior */
    int stopping;            /* 1 when polite stop is queued after first Ctrl+C */
    int display_spec;        /* 1 to highlight accepted speculative tokens */
    spec_src_t cur_spec_src; /* origin of current token being streamed */
    md_tail_line md_tail[2]; /* 2-logical-line rolling tail for live n-gram repaint */
    int md_cur_rows;         /* visual rows emitted on active md_tail[1] so far */
    int md_replay;           /* 1 during temporary tail replay */
    raw_tool_state raw_tool; /* streaming overlay state for --raw tool calls */
    xellm_stream_parser parser; /* pure tag/UTF-8 stream parser */
} chat_streamer;

const char *streamer_think_open(const chat_streamer *st);

const char *streamer_think_close(const chat_streamer *st);

void streamer_set_think_tags(chat_streamer *st, const char *open_tag, const char *close_tag);

int streamer_total_lines(const chat_streamer *st);

int streamer_conv_lines(const chat_streamer *st);

int streamer_get_terminal_cols(void);

int streamer_get_terminal_rows(void);

void streamer_update_cols(chat_streamer *st);

int streamer_detect_light_theme(void);

int streamer_refresh_light_theme(void);

int streamer_detect_sync_output(void);

int *streamer_global_sync_depth(void);

void term_sync_begin(FILE *out, int sync_enabled);

void term_sync_end(FILE *out, int sync_enabled);

void streamer_sync_begin(chat_streamer *st);

void streamer_sync_end(chat_streamer *st);

void streamer_clear_lines(FILE *out, int lines_up, int clear_cur_line, int always_erase_below);

void streamer_clear_for_redraw(FILE *out, int lines_up, int force_full_clear);

const char *streamer_code_style(const chat_streamer *st);

void streamer_reapply_styles(chat_streamer *st);

void streamer_newline(chat_streamer *st);

double streamer_now(void);

const char *streamer_vbar_bg(int is_light);

void streamer_format_vbar(char *out, size_t cap, int bar_width, double solid_frac, double active_end_frac, int active_lv);

void streamer_format_vbar_smooth(char *out, size_t cap, int bar_width, double frac);

void streamer_format_piece_bar(char *out, size_t cap, int bar_width,
                               const uint8_t *pieces, int n_pieces, int use_ansi);

void streamer_draw_warmup_progress(chat_streamer *st, const uint8_t *pieces, int n_pieces,
                                   size_t done_bytes, size_t total_bytes, int on_cur_line);

void streamer_draw_pp_progress(chat_streamer *st, int cur, int total, double t0, int ctx_pos, int max_ctx);

void streamer_draw_pp_progress_ex(chat_streamer *st, int cur, int total, double t0, int ctx_pos, int max_ctx,
                                  int chunk_off, int chunk_n, int cur_layer, int n_layers, double chunk_t0);

void streamer_render_think(chat_streamer *st);

void streamer_format_footer(char *buf, size_t cap, int pp_toks, double pp_speed,
                                          int gen, double tg_speed, int spec_accept, int spec_draft,
                                          int mtp_accept, int mtp_draft, const char *spec_label,
                                          int ctx_pos, int max_ctx);

void streamer_draw_footer_ex(chat_streamer *st, int gen, int on_cur_line);

void streamer_draw_footer(chat_streamer *st, int gen);

typedef struct {
    const char *p;
    int len;
} think_text_row;

int utf8_char_len(unsigned char c);

int utf8_skip_chars(const char *p, int len, int n_chars);

int utf8_visible_cols(const char *s, int len);

int line_tracker_add_text(term_line_tracker *lt, const char *text, int first_prefix_cols, int cols);

int streamer_wrap_rows(const char *text, int text_len, int max_w, think_text_row *rows, int max_rows, int *total_rows_out);

void streamer_render_markdown_slice(FILE *out, const char *p, int len, const markdown_palette *pal, int at_line_start);

void streamer_render_markdown_slice_src(FILE *out, const char *p, const uint8_t *src, int len, const markdown_palette *pal, int at_line_start, int is_light);

void streamer_append_think(chat_streamer *st, const char *p, int len);

int streamer_render_full_think(FILE *out, const char *text, int text_len, int max_w, const markdown_palette *pal, const char *hg);

int streamer_render_full_think_ex_src(FILE *out, const char *text, const uint8_t *src, int text_len, int max_w, const markdown_palette *pal, const char *hg, term_line_tracker *lt, int is_light);

int streamer_render_full_think_ex(FILE *out, const char *text, int text_len, int max_w, const markdown_palette *pal, const char *hg, term_line_tracker *lt);

int streamer_render_think_block_ex_src(FILE *out, int cols, int is_light, display_mode mode, const char *think_text, const uint8_t *think_src, int think_len, double duration, term_line_tracker *lt);

int streamer_render_think_block_ex(FILE *out, int cols, int is_light, display_mode mode, const char *think_text, int think_len, double duration, term_line_tracker *lt);

int streamer_render_think_block(FILE *out, int cols, int is_light, display_mode mode, const char *think_text, int think_len, double duration);

void streamer_finish_think(chat_streamer *st);

typedef struct {
    chat_streamer *st;
    tool_call tc;
    char resp_preview[2048];
    const char *full_resp;
    char progress_line[256];
    int rendered_lines;
    int in_flight;
    char *orig_path;
    char *orig_buf;
    int orig_loaded;
} tool_renderer;

int tool_phys_rows(int vis_cols, int cols);

/* Copy UTF-8 text into dst as a single-line safe value (collapsing \r/\n/\t/ctrl to space)
 * truncated at max_chars UTF-8 codepoints (or truncated cleanly before buffer end). */
void tool_sanitize_inline(const char *src, char *dst, size_t cap, int max_chars);

void render_compact_tool_line(FILE *out, const tool_call *tc, const char *res);

void tool_renderer_init(tool_renderer *tr, chat_streamer *st);

void tool_renderer_reset(tool_renderer *tr);

void tool_renderer_free(tool_renderer *tr);

int tool_param_is_short(const char *fn, const char *param_name);

const char *tool_param_val_color(const char *v);

void format_response_preview(const char *res, int max_w, char *out, size_t out_sz);

int tool_renderer_render(tool_renderer *tr);

void tool_renderer_update_stream(tool_renderer *tr, const char *tc_buf);

void tool_renderer_set_response(tool_renderer *tr, const char *res);

int streamer_render_tool_call_themed(FILE *out, int cols, int is_light, display_mode mode, const tool_call *tc, const char *res, term_line_tracker *lt);

int streamer_render_tool_call_ex(FILE *out, int cols, display_mode mode, const tool_call *tc, const char *res, term_line_tracker *lt);

int streamer_render_tool_call(FILE *out, int cols, display_mode mode, const tool_call *tc, const char *res);

void tool_renderer_finish(tool_renderer *tr);

void tool_call_pp_callback(void *user, int cur, int total, double t0, int ctx_pos, int max_ctx);

void streamer_init_ex(chat_streamer *st, FILE *out, int tty, int think, int raw,
                      const char *think_open, const char *think_close,
                      int pp_toks, double pp_speed, int ctx,
                      int (*get_pos_fn)(const void *), const void *session_ptr, double t_start);

void streamer_init(chat_streamer *st, FILE *out, int tty, int think, int raw, int pp_toks, double pp_speed,
                                 int ctx, int (*get_pos_fn)(const void *), const void *session_ptr, double t_start);

void streamer_clear_footer(chat_streamer *st);

void streamer_write_raw_tool(chat_streamer *st, const char *s, int len, spec_src_t src);

void streamer_flush_post_think_ws(chat_streamer *st);

void streamer_on_tool_call_start(chat_streamer *st);

void streamer_on_tool_call_end(chat_streamer *st, int think, int pp_res_toks, double pp_speed);

void streamer_finish(chat_streamer *st);

void streamer_write_ex(chat_streamer *st, const char *raw_buf, int raw_len, spec_src_t src);

void streamer_mark_recent_src(chat_streamer *st, int n_bytes, spec_src_t src);

void streamer_write(chat_streamer *st, const char *raw_buf, int raw_len);

#endif
