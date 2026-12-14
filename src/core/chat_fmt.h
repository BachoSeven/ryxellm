/* Model-aware chat template tags & formatting conventions (ChatML / Gemma-4). */
#ifndef LFMX_CHAT_FMT_H
#define LFMX_CHAT_FMT_H
#include "sbuf.h"
#include <stddef.h>

typedef enum {
    LFM_CHAT_CHATML = 0,
    LFM_CHAT_GEMMA4 = 1,
    LFM_CHAT_QWEN35 = 2,
    LFM_CHAT_INKLING2 = 3,
    LFM_CHAT_QWEN4 = 4
} lfm_chat_style;

typedef struct {
    lfm_chat_style style;
    const char *turn_open_fmt;    /* "<|im_start|>%s\n" or "<|turn>%s\n" */
    const char *turn_close;       /* "<|im_end|>\n" or "<turn|>\n" */
    const char *asst_role;        /* "assistant" or "model" */
    const char *think_sys_marker; /* NULL or "<|think|>\n" */
    const char *think_open;       /* "<think>" or "<|channel>thought\n" */
    const char *think_close;      /* "</think>" or "<channel|>" */
    const char *tool_open;        /* "<tool_call>" or "<|tool_call>" */
    const char *tool_close;       /* "</tool_call>" or "<tool_call|>" */
    const char *tool_resp_yield;  /* NULL or "<|tool_response>" */
} lfm_chat_fmt;

typedef struct {
    int enabled;          /* 0 = off, 1 = on */
    int budget;           /* -1 = unlimited, 0 = off, >0 = max thinking tokens (binary models) */
    char effort_name[16]; /* Inkling-2: "off", "minimal", "low", "medium", "high", "xhigh", "max", or float str */
    char effort_val[16];  /* Inkling-2 numeric string: "0", "0.1", "0.2", "0.7", "0.9", "0.99", etc. */
} lfm_think_cfg;

void lfm_think_init(lfm_think_cfg *cfg, lfm_chat_style style, int enabled,
                    const char *effort_arg, int budget_arg);
int  lfm_parse_tok_budget(const char *s, int *out);
int  lfm_think_parse_arg(lfm_think_cfg *cfg, lfm_chat_style style, const char *arg,
                         char *msg, size_t msg_cap);
void lfm_think_format_short(const lfm_think_cfg *cfg, lfm_chat_style style, char *buf, size_t cap);
void lfm_think_format_status(const lfm_think_cfg *cfg, lfm_chat_style style, char *buf, size_t cap);
const char *lfm_qwen4_effort_marker(const char *effort);

void lfm_get_chat_fmt(lfm_chat_style style, lfm_chat_fmt *fmt);
const char *chat_user_open(const lfm_chat_fmt *fmt);
const char *chat_asst_continue(const lfm_chat_fmt *fmt, int think);
const char *chat_user_to_asst_suffix(const lfm_chat_fmt *fmt, int think);

#endif
