#ifndef LFM_GEN_STREAM_H
#define LFM_GEN_STREAM_H

#include "chat_fmt.h"
#include "engine.h"
#include "sbuf.h"
#include "tok.h"
#include <stdint.h>

typedef struct {
    int  in_think;
    char tail[64];
    int  tail_len;
} lfm_think_tail_state;

void lfm_think_tail_init(lfm_think_tail_state *st, int initial_in_think);
void lfm_think_tail_update(lfm_think_tail_state *st, const char *buf, int bl, const lfm_chat_fmt *fmt);

/* Append formatted tool-response wrapper for a single tool result (index `idx` of `n_total`). */
void lfm_format_tool_response(lfm_sbuf *out, const lfm_chat_fmt *fmt,
                              const char *func_name, const char *result,
                              int idx, int n_total);

/* Encode a Qwen4 tool turn with literal payload bytes. */
int lfm_encode_qwen4_tool_result(const lfm_tok *tk, const char *result, int first,
                                 int32_t *out, int cap);

/* Format memtree system turn wrapper / prefix for continuation. */
void lfm_format_memtree_turn_only(const lfm_chat_fmt *fmt, const char *marker,
                                  int after_tool_resp, lfm_sbuf *out);
void lfm_format_memtree_turn_prefix(const lfm_chat_fmt *fmt, int think, const char *marker,
                                    int after_tool_resp, const char *asst_cont, lfm_sbuf *out);

/* ---------------- Pure Composable Stream Parser ---------------- */

typedef enum {
    LFM_PEV_TEXT = 0,
    LFM_PEV_THINK_START,
    LFM_PEV_THINK_TEXT,
    LFM_PEV_THINK_END,
    LFM_PEV_TOOL_START,
    LFM_PEV_TOOL_TEXT,
    LFM_PEV_TOOL_END,
    LFM_PEV_RAW
} lfm_parse_ev_kind;

typedef struct {
    lfm_parse_ev_kind kind;
    const char       *text;
    const uint8_t    *src;   /* per-byte spec_src parallel to text (never NULL) */
    int               len;
} lfm_parse_event;

typedef void (*lfm_parse_sink)(void *ctx, const lfm_parse_event *ev);

typedef struct {
    lfm_chat_fmt   fmt;
    int            parse_think;
    int            parse_tools;
    int            strip_inkling_tags;
    int            hold_incomplete_utf8;
    int            in_think;
    int            in_tool;
    char           pending[1024];
    uint8_t        pending_src[1024];
    int            pending_len;
    lfm_parse_sink sink;
    void          *sink_ctx;
} lfm_stream_parser;

void lfm_stream_parser_init(lfm_stream_parser *p, const lfm_chat_fmt *fmt,
                            int initial_in_think, lfm_parse_sink sink, void *sink_ctx);
void lfm_stream_parser_feed(lfm_stream_parser *p, const char *data, const uint8_t *src, int len);
void lfm_stream_parser_flush(lfm_stream_parser *p);

/* ---------------- Composable Generation Runner ---------------- */

typedef enum {
    LFM_GEN_EV_TOKEN = 0,
    LFM_GEN_EV_SPEC_ACCEPT,
    LFM_GEN_EV_STOP
} lfm_gen_ev_kind;

typedef enum {
    LFM_GEN_SRC_NONE = 0,
    LFM_GEN_SRC_NGRAM = 1,
    LFM_GEN_SRC_MTP = 2,
    LFM_GEN_SRC_DSPARK = 3
} lfm_gen_src;

typedef enum {
    LFM_GEN_STOP_NONE = 0,
    LFM_GEN_STOP_MAX_TOKENS,
    LFM_GEN_STOP_EOS,
    LFM_GEN_STOP_USER,
    LFM_GEN_STOP_ABORT,
    LFM_GEN_STOP_FORWARD_ERR
} lfm_gen_stop_reason;

typedef enum {
    LFM_GEN_CONT = 0,
    LFM_GEN_STOP_NOW = 1,
    LFM_GEN_STOP_EOS_ACT = 2,
    LFM_GEN_BREAK_SPEC = 3,
    LFM_GEN_TURN_RESET = 4
} lfm_gen_action;

typedef struct {
    lfm_gen_ev_kind kind;
    union {
        struct {
            int32_t     id;
            int         spec_src;
            const char *piece;
            int         piece_len;
            int         gen_idx;
        } tok;
        struct {
            int drafted;
            int accepted;
            int src;
        } spec;
        struct {
            int reason;
        } stop;
    } u;
} lfm_gen_ev;

typedef int  (*lfm_gen_ev_cb)(void *ctx, const lfm_gen_ev *ev);
typedef void (*lfm_gen_pre_sample_cb)(void *ctx, float *logits, int n_vocab);
typedef int  (*lfm_gen_filter_draft_cb)(void *ctx, const int32_t *drafts, int K);

typedef struct {
    lfm_session   *session;
    const lfm_tok *tok;
    lfm_sampler   *sampler;
    float         *logits;
    int            vocab_size;
    int            max_tokens;      /* <= 0 means unlimited */
    int            stop_on_eos;     /* 1: auto-stop on lfm_tok_is_eos */

    /* Speculative decoding */
    int            ngram_on;
    int            ngram_n;
    int            ngram_draft;
    int            mtp_on;
    int            dspark_on;
    int            max_mtp;
    float          mtp_p_min;       /* < 0 for auto */
    float         *spec_lg;
    float         *conv_snaps;
    size_t         conv_bytes;

    /* Initial n-gram token history */
    const int32_t *init_hist;
    int            init_hist_len;

    const volatile int *abort_flag;

    lfm_gen_ev_cb           on_ev;
    lfm_gen_pre_sample_cb   pre_sample;
    lfm_gen_filter_draft_cb filter_draft;
    void                   *ctx;
} lfm_gen_cfg;

typedef struct {
    lfm_gen_cfg cfg;
    int         gen;
    int         spec_draft;
    int         spec_accept;
    int         mtp_draft;
    int         mtp_accept;
    int         ngram;
    int         max_draft;
    int         have_next_tok;
    int32_t     next_tok;
    int32_t    *hist;
    int         hist_len;
    int         hist_cap;
    int         stopped;
    int         stop_reason;
    int         cycles;
    int         full_cycles;
    int         reject_cycles;
    int         fallback_cycles;
    int         accepted_hist[17];
} lfm_gen_runner;

void lfm_gen_runner_init(lfm_gen_runner *r, const lfm_gen_cfg *cfg);
void lfm_gen_runner_free(lfm_gen_runner *r);
void lfm_gen_runner_set_hist(lfm_gen_runner *r, const int32_t *ids, int n);
void lfm_gen_runner_push_hist(lfm_gen_runner *r, const int32_t *ids, int n);
int  lfm_gen_runner_step(lfm_gen_runner *r);
int  lfm_gen_runner_run(lfm_gen_runner *r);

#endif
