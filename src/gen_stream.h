#ifndef LFM_GEN_STREAM_H
#define LFM_GEN_STREAM_H

#include "chat_fmt.h"
#include "sbuf.h"
#include "tok.h"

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

#endif
