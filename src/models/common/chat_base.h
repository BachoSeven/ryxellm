/* Internal shared ChatML base and per-model formatting hooks. */
#ifndef LFMX_CHAT_BASE_H
#define LFMX_CHAT_BASE_H

#include "chat_fmt.h"

void lfm_think_set(lfm_think_cfg *cfg, int enabled, int budget, const char *name, const char *val);

/* Qwen4 formatting/effort hooks (src/models/qwen4/qwen4_fmt.c) */
const char *lfm_qwen4_tool_prefix(int first);
const char *lfm_qwen4_tool_suffix(const char *res);
int  lfm_qwen4_think_parse(lfm_think_cfg *cfg, const char *a, char *msg, size_t msg_cap);
void lfm_qwen4_think_format_short(const lfm_think_cfg *cfg, char *buf, size_t cap);
void lfm_qwen4_think_format_status(const lfm_think_cfg *cfg, char *buf, size_t cap);

/* Inkling-2 formatting/effort hooks (src/models/inkling2/inkling2_fmt.c) */
int  lfm_inkling2_think_parse(lfm_think_cfg *cfg, const char *a, char *msg, size_t msg_cap);
void lfm_inkling2_think_format_short(const lfm_think_cfg *cfg, char *buf, size_t cap);
void lfm_inkling2_think_format_status(const lfm_think_cfg *cfg, char *buf, size_t cap);

#endif
