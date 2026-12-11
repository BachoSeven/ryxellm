#include "gen_stream.h"
#include <string.h>

void lfm_think_tail_init(lfm_think_tail_state *st, int initial_in_think) {
    if (!st) return;
    st->in_think = initial_in_think;
    st->tail[0] = '\0';
    st->tail_len = 0;
}

void lfm_think_tail_update(lfm_think_tail_state *st, const char *buf, int bl, const lfm_chat_fmt *fmt) {
    if (!st || !buf || bl <= 0 || !fmt) return;
    int tlen = st->tail_len;
    for (int i = 0; i < bl; i++) {
        if (tlen < 63) {
            st->tail[tlen++] = buf[i];
        } else {
            memmove(st->tail, st->tail + 1, 62);
            st->tail[62] = buf[i];
        }
        st->tail[tlen] = '\0';
        if (st->in_think && fmt->think_close && fmt->think_close[0] && strstr(st->tail, fmt->think_close)) {
            st->in_think = 0;
            tlen = 0;
            st->tail[0] = '\0';
        } else if (!st->in_think && fmt->think_open && fmt->think_open[0] && strstr(st->tail, fmt->think_open)) {
            st->in_think = 1;
            tlen = 0;
            st->tail[0] = '\0';
        }
    }
    st->tail_len = tlen;
}

static const char *qwen4_tool_prefix(int first) {
    return first ? "<|im_end|>\n<|im_start|>tool\n" : "<|im_start|>tool\n";
}

static const char *qwen4_tool_suffix(const char *result) {
    const size_t len = strlen(result);
    return len && result[len - 1] == '\n' ? "<|im_end|>\n" : "\n<|im_end|>\n";
}

int lfm_encode_qwen4_tool_result(const lfm_tok *tk, const char *result, int first,
                                 int32_t *out, int cap) {
    if (!result) result = "";
    const char *pieces[] = { qwen4_tool_prefix(first), result, qwen4_tool_suffix(result) };
    int total = 0;
    for (int i = 0; i < 3; i++) {
        int n = lfm_tok_encode(tk, pieces[i], -1, i != 1, out + total, cap - total);
        if (n < 0 || n > cap - total) return -1;
        total += n;
    }
    return total;
}

void lfm_format_tool_response(lfm_sbuf *out, const lfm_chat_fmt *fmt,
                              const char *func_name, const char *result,
                              int idx, int n_total) {
    if (!out || !fmt) return;
    const char *res = result ? result : "";
    if (fmt->style == LFM_CHAT_GEMMA4) {
        lfm_sbuf_printf(out, "<|tool_response>response:%.64s{value:<|\"|>%s<|\"|>}<tool_response|>",
                        func_name ? func_name : "", res);
    } else if (fmt->style == LFM_CHAT_QWEN35) {
        lfm_sbuf_puts(out, (idx == 0) ? "<|im_end|>\n<|im_start|>user\n<tool_response>\n" : "\n<tool_response>\n");
        lfm_sbuf_puts(out, res);
        lfm_sbuf_puts(out, (idx + 1 == n_total) ? "\n</tool_response><|im_end|>\n" : "\n</tool_response>");
    } else if (fmt->style == LFM_CHAT_QWEN4) {
        lfm_sbuf_puts(out, qwen4_tool_prefix(idx == 0));
        lfm_sbuf_puts(out, res);
        lfm_sbuf_puts(out, qwen4_tool_suffix(res));
    } else {
        lfm_sbuf_puts(out, (idx == 0) ? "<|im_end|>\n<|im_start|>tool\n<tool_response>\n"
                                      : "<|im_start|>tool\n<tool_response>\n");
        lfm_sbuf_puts(out, res);
        lfm_sbuf_puts(out, "\n</tool_response><|im_end|>\n");
    }
}
