#define _POSIX_C_SOURCE 200809L
#include "chat_worker_int.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char *dup_slice(const char *s, int len) {
    if (!s || len <= 0) return NULL;
    char *p = malloc((size_t)len + 1);
    if (p) { memcpy(p, s, (size_t)len); p[len] = 0; }
    return p;
}

void chat_ev_node_free(chat_event_node *n) {
    if (!n) return;
    free(n->text);
    free(n->text2);
    tool_call_free(&n->call);
    if (n->tools) {
        for (int i = 0; i < n->n_tools; i++) {
            tool_call_free(&n->tools[i].call);
            free(n->tools[i].resp);
        }
        free(n->tools);
    }
    free(n);
}

void chat_ev_q_init(chat_event_queue *q, int wake_fd) {
    memset(q, 0, sizeof *q);
    pthread_mutex_init(&q->mu, NULL);
    q->wake_fd = wake_fd;
}

void chat_ev_q_destroy(chat_event_queue *q) {
    pthread_mutex_lock(&q->mu);
    chat_event_node *cur = q->head;
    q->head = q->tail = NULL;
    pthread_mutex_unlock(&q->mu);
    while (cur) {
        chat_event_node *nxt = cur->next;
        chat_ev_node_free(cur);
        cur = nxt;
    }
    pthread_mutex_destroy(&q->mu);
}

static void chat_ev_q_push(chat_event_queue *q, chat_event_node *n) {
    if (!q || !n) { chat_ev_node_free(n); return; }
    n->next = NULL;
    pthread_mutex_lock(&q->mu);
    if (q->tail) q->tail->next = n;
    else q->head = n;
    q->tail = n;
    pthread_mutex_unlock(&q->mu);
    if (q->wake_fd >= 0) {
        ssize_t r = write(q->wake_fd, "E", 1);
        (void)r;
    }
}

chat_event_node *chat_ev_q_pop_all(chat_event_queue *q) {
    if (!q) return NULL;
    pthread_mutex_lock(&q->mu);
    chat_event_node *head = q->head;
    q->head = q->tail = NULL;
    pthread_mutex_unlock(&q->mu);
    return head;
}

static chat_event_node *ev_alloc(chat_event_type type) {
    chat_event_node *n = calloc(1, sizeof *n);
    if (n) n->type = type;
    return n;
}

static void ev_set_slice(char **dst, int *dlen, const char *s, int len) {
    *dst = dup_slice(s, len);
    *dlen = *dst ? len : 0;
}

#define PUSH_EV_NEW(q, type) \
    chat_event_node *n = ev_alloc(type); \
    if (!n) return

void push_ev_pp_prog_ex(chat_event_queue *q, int cur, int total, int ctx_pos, double t0, double exact_cur,
                               int chunk_off, int chunk_n, int cur_layer, int n_layers, double chunk_t0) {
    if (!q) return;
    PUSH_EV_NEW(q, CEV_PP_PROGRESS);
    n->arg0 = cur; n->arg1 = total; n->ctx_pos = ctx_pos; n->fval0 = t0; n->fval1 = exact_cur;
    n->chunk_off = chunk_off; n->chunk_n = chunk_n;
    n->cur_layer = cur_layer; n->n_layers = n_layers; n->chunk_t0 = chunk_t0;
    chat_ev_q_push(q, n);
}

void push_ev_gen_begin(chat_event_queue *q, int pp_toks, int ctx_pos, double t0, double t1) {
    PUSH_EV_NEW(q, CEV_GEN_BEGIN);
    n->arg0 = pp_toks; n->ctx_pos = ctx_pos; n->fval0 = t0; n->fval1 = t1;
    chat_ev_q_push(q, n);
}

void push_ev_simple(chat_event_queue *q, chat_event_type type) {
    PUSH_EV_NEW(q, type);
    chat_ev_q_push(q, n);
}

void push_ev_tok_text(chat_event_queue *q, const char *txt, int len, int gen,
                             int in_tc, int n_pend,
                             int sd, int sa, int md, int ma, int ctx_pos,
                             spec_src_t spec_src) {
    PUSH_EV_NEW(q, CEV_TOKEN_TEXT);
    ev_set_slice(&n->text, &n->text_len, txt, len);
    n->arg0 = gen; n->arg1 = in_tc; n->arg2 = n_pend;
    n->spec_draft = sd; n->spec_accept = sa;
    n->mtp_draft = md; n->mtp_accept = ma;
    n->ctx_pos = ctx_pos; n->spec_src = spec_src;
    chat_ev_q_push(q, n);
}

void push_ev_stats(chat_event_queue *q, int gen, int sd, int sa, int md, int ma, int ctx_pos) {
    PUSH_EV_NEW(q, CEV_STATS_TICK);
    n->arg0 = gen;
    n->spec_draft = sd; n->spec_accept = sa;
    n->mtp_draft = md; n->mtp_accept = ma;
    n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

void push_ev_tool_start(chat_event_queue *q, const char *pre, int pre_len,
                               const char *tc_buf, int tc_len,
                               const char *delta, int delta_len, int gen) {
    PUSH_EV_NEW(q, CEV_TOOL_START);
    n->arg0 = gen;
    ev_set_slice(&n->text, &n->text_len, tc_buf, tc_len);
    if (pre && pre_len > 0) { ev_set_slice(&n->text2, &n->text2_len, pre, pre_len); n->arg1 = 1; }
    else if (delta && delta_len > 0) { ev_set_slice(&n->text2, &n->text2_len, delta, delta_len); n->arg1 = 0; }
    chat_ev_q_push(q, n);
}

void push_ev_tool_stream(chat_event_queue *q, const char *tc_buf, int tc_len,
                                const char *delta, int delta_len, int gen,
                                spec_src_t spec_src) {
    PUSH_EV_NEW(q, CEV_TOOL_STREAM);
    n->arg0 = gen;
    ev_set_slice(&n->text, &n->text_len, tc_buf, tc_len);
    ev_set_slice(&n->text2, &n->text2_len, delta, delta_len);
    n->spec_src = spec_src;
    chat_ev_q_push(q, n);
}

void push_ev_ngram_match(chat_event_queue *q, int n_toks) {
    PUSH_EV_NEW(q, CEV_NGRAM_MATCH);
    n->arg0 = n_toks;
    chat_ev_q_push(q, n);
}

void push_ev_tool_done(chat_event_queue *q, int parsed, const tool_call *tc) {
    PUSH_EV_NEW(q, CEV_TOOL_DONE);
    n->arg0 = parsed;
    if (tc) tool_call_copy(&n->call, tc);
    chat_ev_q_push(q, n);
}

void push_ev_tool_prefill_begin(chat_event_queue *q, int n_tools,
                                       const tool_call *tcs, char **resps, int has_mt) {
    chat_event_node *n = ev_alloc(CEV_TOOL_PREFILL_BEGIN);
    if (!n) return;
    n->arg0 = has_mt ? 1 : 0;
    n->n_tools = n_tools;
    if (n_tools > 0) {
        n->tools = calloc((size_t)n_tools, sizeof(chat_event_tool_result));
        if (n->tools) {
            for (int i = 0; i < n_tools; i++) {
                tool_call_copy(&n->tools[i].call, &tcs[i]);
                n->tools[i].resp = resps[i] ? strdup(resps[i]) : NULL;
            }
        }
    }
    chat_ev_q_push(q, n);
}

void push_ev_tool_prefill_end(chat_event_queue *q, int think, int pp_toks, double pp_speed, int ctx_pos) {
    chat_event_node *n = ev_alloc(CEV_TOOL_PREFILL_END);
    if (!n) return;
    n->arg0 = think; n->arg1 = pp_toks; n->fval0 = pp_speed; n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

void push_ev_memtree_rewind(chat_event_queue *q, const char *from_path, const char *to_path,
                                   const char *to_ckpt_name, const char *new_path,
                                   int saved_toks, int ctx_pos,
                                   const char *raw_turn, int raw_turn_len) {
    chat_event_node *n = ev_alloc(CEV_MEMTREE_REWIND);
    if (!n) return;
    xellm_sbuf sb;
    xellm_sbuf_init(&sb);
    if (to_path && !strcmp(to_path, "0")) {
        xellm_sbuf_printf(&sb, "\xe2\x86\xba compact %s \xe2\x86\x92 0 (root)", from_path ? from_path : "");
    } else {
        xellm_sbuf_printf(&sb, "\xe2\x86\xba rewind %s \xe2\x86\x92 %s",
                        from_path ? from_path : "", to_path ? to_path : "");
        if (to_ckpt_name && *to_ckpt_name) xellm_sbuf_printf(&sb, " (%s)", to_ckpt_name);
    }
    xellm_sbuf_printf(&sb, " \xc2\xb7 branch %s", new_path ? new_path : "");
    if (saved_toks > 0) xellm_sbuf_printf(&sb, " (-%d tok saved)", saved_toks);
    n->text = sb.data; n->text_len = (int)sb.len;
    n->text2 = dup_slice(raw_turn, raw_turn_len);
    n->text2_len = n->text2 ? raw_turn_len : 0;
    n->ctx_pos = ctx_pos;
    chat_ev_q_push(q, n);
}

void push_ev_memtree_marker(chat_event_queue *q, const char *raw_turn, int len, int emit_asst) {
    chat_event_node *n = ev_alloc(CEV_MEMTREE_MARKER);
    if (!n) return;
    n->text = dup_slice(raw_turn, len);
    n->text_len = n->text ? len : 0;
    n->arg0 = emit_asst;
    chat_ev_q_push(q, n);
}

void push_ev_warmup(chat_event_queue *q, const uint8_t *pieces, int n_pieces,
                    size_t done_bytes, size_t total_bytes) {
    if (!q) return;
    PUSH_EV_NEW(q, CEV_WARMUP);
    if (n_pieces < 0) n_pieces = 0;
    if (n_pieces > MEMW_MAX_PIECES) n_pieces = MEMW_MAX_PIECES;
    if (pieces && n_pieces > 0) memcpy(n->pieces, pieces, (size_t)n_pieces);
    n->n_pieces = n_pieces;
    n->done_bytes = done_bytes;
    n->total_bytes = total_bytes;
    chat_ev_q_push(q, n);
}

void push_ev_notice(chat_event_queue *q, const char *msg, int dim) {
    if (!q || !msg || !*msg) return;
    PUSH_EV_NEW(q, CEV_NOTICE);
    int len = (int)strlen(msg);
    ev_set_slice(&n->text, &n->text_len, msg, len);
    n->arg0 = dim;
    chat_ev_q_push(q, n);
}

void push_ev_turn_done(chat_event_queue *q, turn_outcome outcome, int rc,
                              int pp_toks, int gen, int hit_eos, int ctx_pos,
                              double t0, double t1) {
    chat_event_node *n = ev_alloc(CEV_TURN_DONE);
    if (!n) return;
    n->arg0 = (int)outcome; n->arg1 = rc; n->arg2 = hit_eos;
    n->spec_draft = pp_toks; n->spec_accept = gen;
    n->ctx_pos = ctx_pos; n->fval0 = t0; n->fval1 = t1;
    chat_ev_q_push(q, n);
}
