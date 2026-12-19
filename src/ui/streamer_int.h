/* Internal declarations shared across streamer, markdown, and tool-card UI modules. */
#ifndef XELLM_STREAMER_INT_H
#define XELLM_STREAMER_INT_H

#include "term.h"
#include "streamer.h"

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

int streamer_build_live_footer(const chat_streamer *st, int gen, double tn,
                               char *fbuf, size_t fcap, double *out_tps, int *out_pos);

/* Markdown and thinking renderers. */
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

#endif
