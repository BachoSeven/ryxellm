/* Internal declarations shared across src/ui/ modules. */
#ifndef XELLM_UI_INT_H
#define XELLM_UI_INT_H

#include "term.h"
#include "cli_opts.h"
#include "chat_fmt.h"
#include "dspark.h"
#include "kv_cache.h"
#include "engine.h"
#include "memtree.h"
#include "registry.h"
#include "sbuf.h"
#include "tok.h"
#include "vision.h"
#include <pthread.h>
#include <signal.h>

#ifndef XELLM_DA_RESERVE
#define XELLM_DA_RESERVE(ptr, cap, need) do { \
    if ((need) > (cap)) { \
        int _ncap = (cap) ? (cap) * 2 : 16; \
        while (_ncap < (need)) _ncap *= 2; \
        void *_np = realloc((ptr), sizeof(*(ptr)) * (size_t)_ncap); \
        if (_np) { (ptr) = _np; (cap) = _ncap; } \
    } \
} while (0)
#endif

/* md.c internal helpers */
void md_tail_reset(chat_streamer *st);
void md_tail_free(chat_streamer *st);
void md_tail_record_step(chat_streamer *st, const char *start, const uint8_t *src, int len);
void md_emit_on_text(chat_streamer *st, const char *p, const uint8_t *src_p, int len);
void streamer_emit_raw_with_spec_bg(chat_streamer *st, const char *s, const uint8_t *src_p, int len, int is_dim);
void streamer_append_think_src(chat_streamer *st, const char *p, const uint8_t *src, int len);
void streamer_finish_think_impl(chat_streamer *st, int flush_parser);
void streamer_render_text_chunk(chat_streamer *st, const char *raw_buf, const uint8_t *raw_src, int raw_len);

/* tool_card.c internal helpers */
void chat_render_diff_block(FILE *out, int is_light, int cols,
                            const tools_vfs_diff_item *items, int n_items,
                            term_line_tracker *lt);

/* Chat log & renderer state */
typedef enum {
    BLK_USER,
    BLK_THINK,
    BLK_TOOL,
    BLK_TEXT,
    BLK_NOTICE,
    BLK_STATS,
    BLK_DIFF
} chat_block_type;

typedef struct {
    chat_block_type type;
    union {
        struct { char *text; } user;
        struct { char *text; uint8_t *src; int len, cap; double duration; } think;
        struct { tool_call tc; char *resp; int in_flight; tool_renderer tr; } tool;
        struct { char *text; uint8_t *src; int len, cap; } text;
        struct { char *text; int dim; } notice;
        struct {
            int pp_toks; double pp_speed; int gen_toks; double tg_speed;
            int spec_draft, spec_accept, mtp_draft, mtp_accept, ctx_pos, max_ctx;
        } stats;
        struct { tools_vfs_diff_item *items; int n_items; } diff;
    } u;
} chat_block;

typedef struct {
    chat_block *blocks;
    int n_blocks, cap_blocks;
    int *turn_starts;
    int n_turns, cap_turns;
} chat_log;

typedef enum { FOOTER_NONE = 0, FOOTER_PP, FOOTER_GEN } live_footer_type;

typedef struct {
    live_footer_type type;
    int stopping;
    struct {
        struct {
            int cur, total; double t0, est_tps; int ctx_pos, max_ctx, drawn;
            int chunk_off, chunk_n, cur_layer, n_layers; double chunk_t0;
        } pp;
        struct {
            int pp_toks; double pp_speed; int gen; double t_start;
            int spec_draft, spec_accept, mtp_draft, mtp_accept, ctx_pos, max_ctx, on_cur_line;
        } gen;
    } u;
} live_footer;

typedef struct {
    display_mode mode;
    int is_light, theme_override, sync_output, cols, tty, raw, display_spec, think, has_tools;
    xellm_tools_ctx tools_ctx;
    int memtree_mode, memtree_max_ctx, has_mtp_avail, has_dspark_avail, has_vision;
    int conv_lines, scrolled_viewport, extra_up, show_mode_msg, show_theme_msg;
    term_line_tracker lines;
    xellm_think_cfg think_cfg;
    int ngram, mtp, dspark, ngram_n, ngram_draft, mtp_draft;
    float mtp_p_min;
    const xellm_chat_fmt *fmt;
    chat_streamer streamer;
} chat_renderer;

typedef struct {
    chat_log log;
    chat_renderer renderer;
    int ngram, mtp, dspark, ngram_n, ngram_draft, mtp_draft;
    float mtp_p_min;
    int32_t *tok_hist;
    int tok_hist_len, tok_hist_cap;
    const xellm_model *model;
    const xellm_engine *engine;
    xellm_kv_cache *kv_cache;
    double pp_speed_scale;
    char active_ink_effort_val[16];
} chat_state;

typedef struct {
    chat_state *state;
    const xellm_chat_fmt *fmt;
    int tty, raw, think, ctx;
    live_footer footer;
    int in_gen_phase, in_tool_call, turn_block0, n_pending_tools;
    int pp_toks, pp_chunk_off, pp_chunk_n;
    double prefill_start, gen_start, tool_pause_t0, t_last_tool_render;
    int ui_ctx_pos, worker_done;
    int tok_lens[16];
    int tok_lens_head, tok_lens_count;
} chat_ui_turn_state;

/* Async turn worker & event queue */
typedef enum {
    CEV_PP_PROGRESS = 0, CEV_GEN_BEGIN, CEV_THINK_FORCE_CLOSE, CEV_TOKEN_TEXT,
    CEV_NGRAM_MATCH, CEV_STATS_TICK, CEV_TOOL_START, CEV_TOOL_STREAM, CEV_TOOL_DONE,
    CEV_TOOL_PREFILL_BEGIN, CEV_TOOL_PREFILL_END, CEV_MEMTREE_REWIND,
    CEV_MEMTREE_MARKER, CEV_TURN_DONE
} chat_event_type;

typedef struct { tool_call call; char *resp; } chat_event_tool_result;

typedef struct chat_event_node {
    chat_event_type type;
    int arg0, arg1, arg2;
    int spec_draft, spec_accept, mtp_draft, mtp_accept, ctx_pos;
    int chunk_off, chunk_n, cur_layer, n_layers;
    double fval0, fval1, chunk_t0;
    char *text; int text_len;
    char *text2; int text2_len;
    tool_call call;
    chat_event_tool_result *tools;
    int n_tools;
    spec_src_t spec_src;
    struct chat_event_node *next;
} chat_event_node;

typedef struct {
    pthread_mutex_t mu;
    chat_event_node *head, *tail;
    int wake_fd;
} chat_event_queue;

typedef enum {
    TURN_OUTCOME_OK = 0, TURN_OUTCOME_ABORTED_PREFILL, TURN_OUTCOME_ERR_PREFILL,
    TURN_OUTCOME_ABORTED_GEN, TURN_OUTCOME_ERR_TOOL_PREFILL
} turn_outcome;

typedef struct {
    char path[1024], label[256];
    int width, height, disp_w, disp_h, n_vis, is_temp;
} staged_image;

typedef struct {
    const xellm_model *model;
    xellm_session *session;
    const xellm_tok *tok;
    xellm_vision *vision;
    xellm_sampler *sampler;
    float *logits, *spec_logits, *conv_snaps;
    size_t conv_bytes;
    chat_state *state;
    const xellm_chat_fmt *fmt;
    int ctx, think, think_budget;
    char ink_effort_update[96], ink_effort_before[16], ink_effort_target[16];
    int tty, has_tools;
    xellm_tools_ctx tools_ctx;
    int32_t tc_start_tok, tc_end_tok, tc_yield_tok;
    int ngram_on, mtp_on, dspark_on, ngram, max_draft, max_mtp;
    float mtp_p_min;
    char *line;
    staged_image *staged_imgs;
    int *n_staged;
    xellm_ckpt *turn_ckpt;
    xellm_sampler pre_turn_sampler;
    int pre_turn_hist_len;
    xellm_memtree *memtree;
    int pre_turn_mt_node, memtree_max_ctx, forced_rewind_active, deferred_user_prompt;
    const volatile sig_atomic_t *abort_flag;
    chat_event_queue *ev_queue;
    turn_outcome outcome;
    int err_rc, pp_toks, gen_toks, hit_eos;
    double t_start, t_prefill_end, t_gen_end;
    int spec_draft, spec_accept, mtp_draft, mtp_accept, final_ctx_pos;
} chat_turn_worker_args;

typedef struct {
    xellm_ckpt *ck;
    int tok_hist_len, mt_node;
    char ink_effort_val[16];
} chat_ckpt_entry;

typedef struct {
    pthread_t thr;
    chat_turn_worker_args wargs;
    chat_event_queue evq;
    int ev_pipe[2];
    volatile sig_atomic_t abort_flag;
    int n_staged_copy, turn_start_idx, keep_turn;
} active_turn;

typedef enum {
    SLASH_VIS_ALL = 0, SLASH_VIS_INK, SLASH_VIS_NON_INK, SLASH_VIS_DSPARK,
    SLASH_VIS_MTP, SLASH_VIS_SPEC, SLASH_VIS_WRITE, SLASH_VIS_MEMTREE, SLASH_VIS_VISION,
} slash_visibility;

typedef struct chat_repl_ctx chat_repl_ctx;

typedef struct {
    const char *name, *alias, *help, *card_sig, *card_desc, *card_key;
    slash_visibility vis;
    int pre_track;
    int (*handler)(chat_repl_ctx *ctx, const char *arg, const char *raw_line);
} slash_command;

struct chat_repl_ctx {
    xellm_model *model;
    xellm_session *session;
    const xellm_cli_opts *opts;
    xellm_tok *tok;
    xellm_chat_fmt *fmt;
    xellm_sampler *sampler;
    xellm_ckpt **base_ckpt;
    xellm_sampler *base_sampler;
    int *base_hist_len;
    xellm_ckpt *pre_effort_ckpt;
    xellm_sampler *pre_effort_sampler;
    int pre_effort_hist_len;
    char *base_effort_val;
    size_t base_effort_cap;
    char *active_qwen4_effort;
    size_t active_qwen4_cap;
    xellm_think_cfg *think_cfg;
    int *think, *raw;
    int32_t bos;
    int has_tools, tools_flags;
    xellm_dspark_model **dspark_model;
    int has_dspark_avail, has_mtp_avail;
    int *max_mtp, *ngram, *max_draft, *max_verify, vocab_size;
    float **spec_logits, **conv_snaps;
    size_t *conv_bytes;
    int *spec_alloc_slots;
    xellm_vision *vision;
    staged_image *staged_imgs;
    int *n_staged;
    xellm_memtree *memtree;
    chat_state *state;
    active_turn **pending_turn;
    chat_ckpt_entry **history;
    int *n_hist, *cap_hist;
    int tty, term_cols;
};

/* live_tui.c */
void chat_log_clear(chat_log *log);
void chat_log_free(chat_log *log);
void chat_log_truncate(chat_log *log, int n_blocks);
void chat_log_push_turn(chat_log *log, int start_idx);
void log_add_user(chat_log *log, const char *text);
void log_add_think(chat_log *log, const char *text, int len, double duration);
chat_block *chat_log_active_tool(chat_log *log);
void log_add_notice(chat_log *log, const char *text, int dim);
void log_add_stats(chat_log *log, int pp_toks, double pp_speed, int gen_toks, double tg_speed,
                   int spec_draft, int spec_accept, int mtp_draft, int mtp_accept,
                   int ctx_pos, int max_ctx);
void log_add_diff(chat_log *log, tools_vfs_diff_item *items, int n_items);
void chat_update_pp_calibration(chat_state *cs, int toks, int ctx_pos, double dt);
void chat_push_tokens(chat_state *cs, const int32_t *toks, int n);
void chat_push_token(chat_state *cs, int32_t tok);
void chat_print_startup_card(const xellm_model *m, const xellm_engine *e, const chat_renderer *r,
                             const char *model_path, int ctx, float temp, float topp,
                             int topk, float repeat_penalty, int cols);
void chat_emit_notice(chat_state *cs, const char *msg, int dim, int record_in_log);
void chat_renderer_redraw(chat_state *cs, chat_ui_turn_state *ui);
int  chat_check_auto_theme(chat_state *cs);
void ui_handle_event(chat_ui_turn_state *ui, const chat_event_node *ev);
void live_footer_render(const live_footer *lf, chat_streamer *st);

/* slash.c */
int  slash_vis_ok(slash_visibility v, int is_ink, int has_dspark, int has_mtp, int tools_flags, int has_vision);
void cmd_print_row(const char *sig, const char *desc, const char *shortcut);
const slash_command *chat_slash_cmds(size_t *n_out);
const slash_command *match_slash_cmd(const char *line, const char **arg_out);
void chat_sync_spec_windows(const xellm_model *m, const xellm_session *s, const xellm_cli_opts *o,
                            chat_state *cs, int *max_mtp_out, int *ngram_out,
                            int *max_draft_out, int *max_verify_out);

/* chat_worker.c */
void chat_ev_node_free(chat_event_node *n);
void chat_ev_q_init(chat_event_queue *q, int wake_fd);
void chat_ev_q_destroy(chat_event_queue *q);
chat_event_node *chat_ev_q_pop_all(chat_event_queue *q);
int  feed_text(xellm_session *s, const xellm_tok *tk, const char *str, float *lg, xellm_sampler *sp,
               chat_state *cs);
int  append_encoded_text(const xellm_tok *tk, const char *str, int32_t **ids, int *len, int *cap);
void clear_staged_images(staged_image *staged, int *n_staged);
int  stage_image_file(const xellm_vision *vis, const char *path, staged_image *staged, int *n_staged,
                      char *err, size_t err_cap, xellm_image *out_im);
int  stage_image_clipboard(const xellm_vision *vis, staged_image *staged, int *n_staged,
                           char *err, size_t err_cap, xellm_image *out_im);
void *chat_worker_fn(void *arg);

/* chat.c */
extern volatile sig_atomic_t g_chat_sigint;
int  chat_check_sigint(void);
void chat_term_restore(void);
void chat_term_enter_raw(void);
void qwen4_rebuild_effort_kv(xellm_session *s, const xellm_tok *tk, const xellm_chat_fmt *fmt,
                             chat_state *cs, xellm_sampler *sp, xellm_ckpt **base_ckpt,
                             xellm_sampler *base_sp, int *base_hist_len, xellm_memtree *mt,
                             const char *new_effort_val, int32_t bos,
                             int has_tools, int tools_flags, int memtree_mode,
                             const char *sys_prompt);
void join_pending_turn(active_turn **pt, xellm_session *s, chat_state *cs,
                       int *n_staged, chat_ckpt_entry **history, int *n_hist,
                       int *cap_hist, int keep_turn);

#endif
