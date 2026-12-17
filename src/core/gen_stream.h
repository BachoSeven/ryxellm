#ifndef XELLM_GEN_STREAM_H
#define XELLM_GEN_STREAM_H

#include "chat_fmt.h"
#include "engine.h"
#include "sbuf.h"
#include "tok.h"
#include <stdint.h>

typedef struct {
    int  in_think;
    char tail[64];
    int  tail_len;
} xellm_think_tail_state;

void xellm_think_tail_init(xellm_think_tail_state *st, int initial_in_think);
void xellm_think_tail_update(xellm_think_tail_state *st, const char *buf, int bl, const xellm_chat_fmt *fmt);

/* Append formatted tool-response wrapper for a single tool result (index `idx` of `n_total`). */
void xellm_format_tool_response(xellm_sbuf *out, const xellm_chat_fmt *fmt,
                              const char *func_name, const char *result,
                              int idx, int n_total);

/* Encode a Qwen4 tool turn with literal payload bytes. */
int xellm_encode_qwen4_tool_result(const xellm_tok *tk, const char *result, int first,
                                 int32_t *out, int cap);

/* Format memtree system turn wrapper / prefix for continuation. */
void xellm_format_memtree_turn_only(const xellm_chat_fmt *fmt, const char *marker,
                                  int after_tool_resp, xellm_sbuf *out);
void xellm_format_memtree_turn_prefix(const xellm_chat_fmt *fmt, int think, const char *marker,
                                    int after_tool_resp, const char *asst_cont, xellm_sbuf *out);

/* ---------------- Pure Composable Stream Parser ---------------- */

typedef enum {
    XELLM_PEV_TEXT = 0,
    XELLM_PEV_THINK_START,
    XELLM_PEV_THINK_TEXT,
    XELLM_PEV_THINK_END,
    XELLM_PEV_TOOL_START,
    XELLM_PEV_TOOL_TEXT,
    XELLM_PEV_TOOL_END,
    XELLM_PEV_RAW
} xellm_parse_ev_kind;

typedef struct {
    xellm_parse_ev_kind kind;
    const char       *text;
    const uint8_t    *src;   /* per-byte spec_src parallel to text (never NULL) */
    int               len;
} xellm_parse_event;

typedef void (*xellm_parse_sink)(void *ctx, const xellm_parse_event *ev);

typedef struct {
    xellm_chat_fmt   fmt;
    int            parse_think;
    int            parse_tools;
    int            strip_inkling_tags;
    int            hold_incomplete_utf8;
    int            in_think;
    int            in_tool;
    char           pending[1024];
    uint8_t        pending_src[1024];
    int            pending_len;
    xellm_parse_sink sink;
    void          *sink_ctx;
} xellm_stream_parser;

void xellm_stream_parser_init(xellm_stream_parser *p, const xellm_chat_fmt *fmt,
                            int initial_in_think, xellm_parse_sink sink, void *sink_ctx);
void xellm_stream_parser_feed(xellm_stream_parser *p, const char *data, const uint8_t *src, int len);
void xellm_stream_parser_flush(xellm_stream_parser *p);

/* ---------------- Composable Generation Runner ---------------- */

typedef enum {
    XELLM_GEN_EV_TOKEN = 0,
    XELLM_GEN_EV_SPEC_ACCEPT,
    XELLM_GEN_EV_STOP
} xellm_gen_ev_kind;

typedef enum {
    XELLM_GEN_SRC_NONE = 0,
    XELLM_GEN_SRC_NGRAM = 1,
    XELLM_GEN_SRC_MTP = 2,
    XELLM_GEN_SRC_DSPARK = 3
} xellm_gen_src;

typedef enum {
    XELLM_GEN_STOP_NONE = 0,
    XELLM_GEN_STOP_MAX_TOKENS,
    XELLM_GEN_STOP_EOS,
    XELLM_GEN_STOP_USER,
    XELLM_GEN_STOP_ABORT,
    XELLM_GEN_STOP_FORWARD_ERR
} xellm_gen_stop_reason;

typedef enum {
    XELLM_GEN_CONT = 0,
    XELLM_GEN_STOP_NOW = 1,
    XELLM_GEN_STOP_EOS_ACT = 2,
    XELLM_GEN_BREAK_SPEC = 3,
    XELLM_GEN_TURN_RESET = 4
} xellm_gen_action;

typedef struct {
    xellm_gen_ev_kind kind;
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
} xellm_gen_ev;

typedef int  (*xellm_gen_ev_cb)(void *ctx, const xellm_gen_ev *ev);
typedef void (*xellm_gen_pre_sample_cb)(void *ctx, float *logits, int n_vocab);
typedef int  (*xellm_gen_filter_draft_cb)(void *ctx, const int32_t *drafts, int K);

typedef struct {
    xellm_session   *session;
    const xellm_tok *tok;
    xellm_sampler   *sampler;
    float         *logits;
    int            vocab_size;
    int            max_tokens;      /* <= 0 means unlimited */
    int            stop_on_eos;     /* 1: auto-stop on xellm_tok_is_eos */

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

    xellm_gen_ev_cb           on_ev;
    xellm_gen_pre_sample_cb   pre_sample;
    xellm_gen_filter_draft_cb filter_draft;
    void                   *ctx;
} xellm_gen_cfg;

typedef struct {
    xellm_gen_cfg cfg;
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
} xellm_gen_runner;

void xellm_gen_runner_init(xellm_gen_runner *r, const xellm_gen_cfg *cfg);
void xellm_gen_runner_free(xellm_gen_runner *r);
void xellm_gen_runner_set_hist(xellm_gen_runner *r, const int32_t *ids, int n);
void xellm_gen_runner_push_hist(xellm_gen_runner *r, const int32_t *ids, int n);
int  xellm_gen_runner_step(xellm_gen_runner *r);
int  xellm_gen_runner_run(xellm_gen_runner *r);

#endif
