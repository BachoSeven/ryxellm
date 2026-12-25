/* Model-aware chat template tags & formatting conventions (ChatML / Gemma-4). */
#ifndef XELLM_CHAT_FMT_H
#define XELLM_CHAT_FMT_H
#include "sbuf.h"
#include <stddef.h>

typedef enum {
    XELLM_CHAT_CHATML = 0,
    XELLM_CHAT_GEMMA4 = 1,
    XELLM_CHAT_QWEN35 = 2,
    XELLM_CHAT_INKLING2 = 3,
    XELLM_CHAT_QWEN4 = 4
} xellm_chat_style;

typedef struct {
    xellm_chat_style style;
    const char *turn_open_fmt;    /* "<|im_start|>%s\n" or "<|turn>%s\n" */
    const char *turn_close;       /* "<|im_end|>\n" or "<turn|>\n" */
    const char *asst_role;        /* "assistant" or "model" */
    const char *think_sys_marker; /* NULL or "<|think|>\n" */
    const char *think_open;       /* "<think>" or "<|channel>thought\n" */
    const char *think_close;      /* "</think>" or "<channel|>" */
    const char *tool_open;        /* "<tool_call>" or "<|tool_call>" */
    const char *tool_close;       /* "</tool_call>" or "<tool_call|>" */
    const char *tool_resp_yield;  /* NULL or "<|tool_response>" */
} xellm_chat_fmt;

typedef struct {
    int enabled;          /* 0 = off, 1 = on */
    int budget;           /* -1 = unlimited, 0 = off, >0 = max thinking tokens (binary models) */
    char effort_name[16]; /* Inkling-2: "off", "minimal", "low", "medium", "high", "xhigh", "max", or float str */
    char effort_val[16];  /* Inkling-2 numeric string: "0", "0.1", "0.2", "0.7", "0.9", "0.99", etc. */
} xellm_think_cfg;

void xellm_think_init(xellm_think_cfg *cfg, xellm_chat_style style, int enabled,
                    const char *effort_arg, int budget_arg);
int  xellm_parse_tok_budget(const char *s, int *out);
int  xellm_think_parse_arg(xellm_think_cfg *cfg, xellm_chat_style style, const char *arg,
                         char *msg, size_t msg_cap);
void xellm_think_format_short(const xellm_think_cfg *cfg, xellm_chat_style style, char *buf, size_t cap);
void xellm_think_format_status(const xellm_think_cfg *cfg, xellm_chat_style style, char *buf, size_t cap);
const char *xellm_qwen4_effort_marker(const char *effort);

typedef struct {
    const char *img_open;        /* token(s) before image embeddings */
    const char *img_close;       /* token(s) after image embeddings */
    const char *img_placeholder; /* single placeholder token in OpenAI prompt templates */
    const char *user_img_open;   /* per-image user turn prefix (NULL -> use chat_user_open once) */
    const char *user_text_open;  /* prefix after images before user text (NULL -> none) */
    int use_mrope;               /* 1 -> 2D M-RoPE image span (Qwen3.5 / Qwen4) */
} xellm_chat_img_fmt;

void xellm_get_chat_fmt(xellm_chat_style style, xellm_chat_fmt *fmt);
const xellm_chat_img_fmt *xellm_get_chat_img_fmt(xellm_chat_style style);
const char *chat_user_open(const xellm_chat_fmt *fmt);
const char *chat_asst_continue(const xellm_chat_fmt *fmt, int think);
const char *chat_user_to_asst_suffix(const xellm_chat_fmt *fmt, int think);

#endif
