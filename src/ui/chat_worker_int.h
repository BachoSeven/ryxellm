#ifndef XELLM_CHAT_WORKER_INT_H
#define XELLM_CHAT_WORKER_INT_H

#include "chat_int.h"

typedef struct { int await_content; xellm_sbuf hdr_buf; } inkling_header_state;

typedef struct {
    chat_turn_worker_args *worker;
    xellm_gen_runner *runner;
    xellm_think_tail_state think_tail;
    inkling_header_state ink;
    tool_call *pending;
    xellm_sbuf tc_buf;
    int n_pending, hit_eos, in_tool_call;
    int think_toks, think_budget_wait;
    char think_utf8_tail[8];
    int think_utf8_tail_len, aborted_mid_tool, tool_prefill_err;
    double t_last_tc_stream;
    size_t tc_raw_sent_len;
    int forced_compact_done, ngram_match_pushed;
    double last_tok_t;
    int memw_tok_seen;
} chat_ui_gen_ctx;

/* Prefill and turn transitions. */
int chat_prefill_ids(chat_turn_worker_args *w, const int32_t *all_ids, int total_toks,
                     float *lg, int emit_pp);
int chat_prefill_texts(chat_turn_worker_args *w, const char **texts, int n_texts,
                       float *lg, int emit_pp);
void format_memtree_turn_prefix(const xellm_chat_fmt *fmt, int think, const char *marker,
                                       int after_tool_resp, xellm_sbuf *out);
int worker_feed_user_prompt_and_open_asst(chat_turn_worker_args *w);
int worker_prefill_forced_rewind(chat_turn_worker_args *w, int after_tool_resp);
int chat_prefill_memtree_marker(chat_turn_worker_args *w, int node, int after_tool_resp);
int worker_run_initial_prefill(chat_turn_worker_args *w);
void chat_ui_reset_think(chat_ui_gen_ctx *gc, int in_think);
void chat_ui_reset_ink(chat_ui_gen_ctx *gc, int await);

/* Tool call handling. */
void chat_ui_clear_pending_tools(chat_ui_gen_ctx *gc);
void chat_ui_start_forced_rewind(chat_ui_gen_ctx *gc, int gen);
int chat_ui_start_tool(chat_ui_gen_ctx *gc, int32_t tok, const char *buf, int bl, int gen);
xellm_gen_action chat_ui_consume_tool_token(chat_ui_gen_ctx *gc, int32_t tok, const char *buf, int bl,
                                            int gen, int just_started, int is_eos, spec_src_t src);
int chat_ui_exec_pending_tools(chat_ui_gen_ctx *gc);

/* Events published by the worker. */
void push_ev_pp_prog_ex(chat_event_queue *q, int cur, int total, int ctx_pos, double t0, double exact_cur,
                               int chunk_off, int chunk_n, int cur_layer, int n_layers, double chunk_t0);
void push_ev_gen_begin(chat_event_queue *q, int pp_toks, int ctx_pos, double t0, double t1);
void push_ev_simple(chat_event_queue *q, chat_event_type type);
void push_ev_tok_text(chat_event_queue *q, const char *txt, int len, int gen,
                             int in_tc, int n_pend,
                             int sd, int sa, int md, int ma, int ctx_pos,
                             spec_src_t spec_src);
void push_ev_stats(chat_event_queue *q, int gen, int sd, int sa, int md, int ma, int ctx_pos);
void push_ev_tool_start(chat_event_queue *q, const char *pre, int pre_len,
                               const char *tc_buf, int tc_len,
                               const char *delta, int delta_len, int gen);
void push_ev_tool_stream(chat_event_queue *q, const char *tc_buf, int tc_len,
                                const char *delta, int delta_len, int gen,
                                spec_src_t spec_src);
void push_ev_ngram_match(chat_event_queue *q, int n_toks);
void push_ev_tool_done(chat_event_queue *q, int parsed, const tool_call *tc);
void push_ev_tool_prefill_begin(chat_event_queue *q, int n_tools,
                                       const tool_call *tcs, char **resps, int has_mt);
void push_ev_tool_prefill_end(chat_event_queue *q, int think, int pp_toks, double pp_speed, int ctx_pos);
void push_ev_memtree_rewind(chat_event_queue *q, const char *from_path, const char *to_path,
                                   const char *to_ckpt_name, const char *new_path,
                                   int saved_toks, int ctx_pos,
                                   const char *raw_turn, int raw_turn_len);
void push_ev_memtree_marker(chat_event_queue *q, const char *raw_turn, int len, int emit_asst);
void push_ev_warmup(chat_event_queue *q, const uint8_t *pieces, int n_pieces,
                    size_t done_bytes, size_t total_bytes);
void push_ev_notice(chat_event_queue *q, const char *msg, int dim);
void push_ev_turn_done(chat_event_queue *q, turn_outcome outcome, int rc,
                              int pp_toks, int gen, int hit_eos, int ctx_pos,
                              double t0, double t1);

#endif
