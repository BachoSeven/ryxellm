/* Internal shared ChatML base and per-model formatting hooks. */
#ifndef XELLM_CHAT_BASE_H
#define XELLM_CHAT_BASE_H

#include "chat_fmt.h"

void xellm_think_set(xellm_think_cfg *cfg, int enabled, int budget, const char *name, const char *val);

/* Qwen4 formatting/effort hooks (src/models/qwen4/qwen4_fmt.c) */
const char *xellm_qwen4_tool_prefix(int first);
const char *xellm_qwen4_tool_suffix(const char *res);
int  xellm_qwen4_think_parse(xellm_think_cfg *cfg, const char *a, char *msg, size_t msg_cap);
void xellm_qwen4_think_format_short(const xellm_think_cfg *cfg, char *buf, size_t cap);
void xellm_qwen4_think_format_status(const xellm_think_cfg *cfg, char *buf, size_t cap);

/* Inkling-2 formatting/effort hooks (src/models/inkling2/inkling2_fmt.c) */
int  xellm_inkling2_think_parse(xellm_think_cfg *cfg, const char *a, char *msg, size_t msg_cap);
void xellm_inkling2_think_format_short(const xellm_think_cfg *cfg, char *buf, size_t cap);
void xellm_inkling2_think_format_status(const xellm_think_cfg *cfg, char *buf, size_t cap);

#endif
