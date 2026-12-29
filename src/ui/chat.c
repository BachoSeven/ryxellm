#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "chat_int.h"
#include "model_spec.h"
#include "vendor/stb_ds.h"
#include <ctype.h>
#include <errno.h>
#include <pthread.h>
#include <readline/history.h>
#include <readline/readline.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <unistd.h>

static chat_state *g_chat_ctx = NULL;
static const xellm_chat_cfg *g_chat_cfg = NULL;
static struct termios g_orig_termios;
static int g_term_raw_active = 0;

static int on_ctrl_o(int count, int key) {
    (void)count; (void)key;
    if (g_chat_ctx && !g_chat_ctx->renderer.raw && !g_chat_ctx->renderer.streamer.raw) {
        int cols = streamer_get_terminal_cols();
        if (cols < 10) cols = 80;
        chat_check_auto_theme(g_chat_ctx);
        g_chat_ctx->renderer.mode = (g_chat_ctx->renderer.mode + 1) % DISPLAY_MODE_COUNT;
        g_chat_ctx->renderer.extra_up = (rl_line_buffer && cols > 0) ? (2 + rl_point) / cols : 0;
        g_chat_ctx->renderer.show_mode_msg = 1;
        chat_renderer_redraw(g_chat_ctx, NULL);
        rl_on_new_line();
        rl_redisplay();
    }
    return 0;
}

static int on_ctrl_v(int count, int key) {
    (void)count; (void)key;
    rl_replace_line("/image clipboard", 0);
    rl_point = rl_end;
    rl_redisplay();
    return rl_newline(1, '\n');
}

static int check_sigint(void) {
    if (g_chat_cfg && g_chat_cfg->stop_flag && *g_chat_cfg->stop_flag) { rl_done = 1; return 0; }
    if (g_chat_ctx && g_chat_ctx->renderer.tty) {
        int cur_cols = streamer_get_terminal_cols();
        if (cur_cols >= 10 && cur_cols != g_chat_ctx->renderer.cols) {
            if (g_chat_ctx->renderer.raw || g_chat_ctx->renderer.streamer.raw) {
                g_chat_ctx->renderer.cols = cur_cols;
                g_chat_ctx->renderer.streamer.cols = cur_cols;
                return 0;
            }
            chat_check_auto_theme(g_chat_ctx);
            g_chat_ctx->renderer.extra_up = (rl_line_buffer && cur_cols > 0) ? (2 + rl_point) / cur_cols : 0;
            g_chat_ctx->renderer.show_mode_msg = 0;
            chat_renderer_redraw(g_chat_ctx, NULL);
            rl_on_new_line();
            rl_redisplay();
        }
    }
    return 0;
}

static void chat_term_restore(void) {
    int *d = streamer_global_sync_depth();
    if (*d > 0) {
        *d = 0;
        if (g_chat_ctx && g_chat_ctx->renderer.sync_output) {
            fputs(SYNC_END_SEQ, stdout);
            fflush(stdout);
        }
    }
    if (g_term_raw_active) {
        tcsetattr(STDIN_FILENO, TCSANOW, &g_orig_termios);
        g_term_raw_active = 0;
    }
}

static void chat_term_enter_raw(void) {
    if (!isatty(STDIN_FILENO) || g_term_raw_active) return;
    if (tcgetattr(STDIN_FILENO, &g_orig_termios) == 0) {
        struct termios raw_t = g_orig_termios;
        raw_t.c_lflag &= ~(ICANON | ECHO | IEXTEN);
#if defined(VDISCARD) && defined(_POSIX_VDISABLE)
        raw_t.c_cc[VDISCARD] = _POSIX_VDISABLE;
#endif
        raw_t.c_cc[VMIN] = 0;
        raw_t.c_cc[VTIME] = 0;
        if (tcsetattr(STDIN_FILENO, TCSANOW, &raw_t) == 0) g_term_raw_active = 1;
    }
}

static void build_chatml_sys_ids(const xellm_tok *tk, const xellm_chat_fmt *fmt, const char *effort_val,
                                 int32_t bos, int has_tools, int tools_flags, int memtree_mode,
                                 const char *sys_prompt, int32_t **out_ids, int *out_n) {
    int32_t *sys_ids = NULL;
    int n_sys = 0, cap_sys = 0;
    if (bos >= 0) {
        cap_sys = 512;
        sys_ids = malloc(sizeof(int32_t) * (size_t)cap_sys);
        if (sys_ids) sys_ids[n_sys++] = bos;
    }
    if (fmt->think_sys_marker || has_tools || (sys_prompt && *sys_prompt)) {
        char sys_open[32];
        snprintf(sys_open, sizeof sys_open, fmt->turn_open_fmt, "system");
        append_encoded_text(tk, sys_open, &sys_ids, &n_sys, &cap_sys);
        if (fmt->style == XELLM_CHAT_QWEN4) {
            append_encoded_text(tk, xellm_qwen4_effort_marker(effort_val), &sys_ids, &n_sys, &cap_sys);
            if (has_tools || (sys_prompt && *sys_prompt)) append_encoded_text(tk, "\n\n", &sys_ids, &n_sys, &cap_sys);
        } else if (fmt->think_sys_marker) {
            append_encoded_text(tk, fmt->think_sys_marker, &sys_ids, &n_sys, &cap_sys);
        }
        if (sys_prompt && *sys_prompt && fmt->style == XELLM_CHAT_GEMMA4) {
            append_encoded_text(tk, sys_prompt, &sys_ids, &n_sys, &cap_sys);
        }
        if (has_tools) {
            append_encoded_text(tk, tools_schema_for_style(fmt->style, tools_flags), &sys_ids, &n_sys, &cap_sys);
            const char *path_guide = tools_file_path_guide(tools_flags);
            if (path_guide) {
                append_encoded_text(tk, "\n\n", &sys_ids, &n_sys, &cap_sys);
                append_encoded_text(tk, path_guide, &sys_ids, &n_sys, &cap_sys);
            }
            if (tools_flags & XELLM_TOOLS_MEMTREE) {
                append_encoded_text(tk, "\n", &sys_ids, &n_sys, &cap_sys);
                append_encoded_text(tk, tools_memtree_sys_guide_for(memtree_mode), &sys_ids, &n_sys, &cap_sys);
            }
            if (fmt->style == XELLM_CHAT_QWEN4) {
                if (sys_prompt && *sys_prompt) append_encoded_text(tk, "\n\n", &sys_ids, &n_sys, &cap_sys);
            } else if (fmt->style != XELLM_CHAT_GEMMA4) {
                append_encoded_text(tk, "\n", &sys_ids, &n_sys, &cap_sys);
            }
        }
        if (sys_prompt && *sys_prompt && fmt->style != XELLM_CHAT_GEMMA4) {
            append_encoded_text(tk, sys_prompt, &sys_ids, &n_sys, &cap_sys);
        }
        append_encoded_text(tk, fmt->turn_close, &sys_ids, &n_sys, &cap_sys);
    }
    *out_ids = sys_ids;
    *out_n = n_sys;
}

static void forward_ids_chunked(xellm_session *s, const int32_t *ids, int n) {
    if (!ids || n <= 0) return;
    int sb = xellm_session_batch(s);
    if (sb < 1) sb = 1;
    for (int off = 0; off < n; off += sb) {
        int cn = (n - off < sb) ? (n - off) : sb;
        xellm_forward(s, ids + off, cn, NULL);
    }
}

void qwen4_rebuild_effort_kv(xellm_session *s, const xellm_tok *tk, const xellm_chat_fmt *fmt,
                             chat_state *cs, xellm_sampler *sp, xellm_ckpt **base_ckpt,
                             xellm_sampler *base_sp, int *base_hist_len, xellm_memtree *mt,
                             const char *new_effort_val, int32_t bos,
                             int has_tools, int tools_flags, int memtree_mode,
                             const char *sys_prompt) {
    int tail_len = cs->tok_hist_len - *base_hist_len;
    int32_t *tail_toks = NULL;
    if (tail_len > 0 && cs->tok_hist) {
        tail_toks = malloc(sizeof(int32_t) * (size_t)tail_len);
        if (tail_toks) memcpy(tail_toks, cs->tok_hist + *base_hist_len, sizeof(int32_t) * (size_t)tail_len);
        else tail_len = 0;
    } else {
        tail_len = 0;
    }

    xellm_session_reset(s);
    xellm_sampler_reset(sp);
    cs->tok_hist_len = 0;

    int32_t *sys_ids = NULL;
    int n_sys = 0;
    build_chatml_sys_ids(tk, fmt, new_effort_val, bos, has_tools, tools_flags, memtree_mode, sys_prompt, &sys_ids, &n_sys);
    if (n_sys > 0 && sys_ids) {
        xellm_sampler_accept_many(sp, sys_ids, n_sys);
        chat_push_tokens(cs, sys_ids, n_sys);
        forward_ids_chunked(s, sys_ids, n_sys);
    }
    free(sys_ids);

    xellm_ckpt_free(*base_ckpt);
    *base_ckpt = xellm_ckpt_save(s);
    *base_sp = *sp;
    *base_hist_len = cs->tok_hist_len;

    if (tail_len > 0 && tail_toks) {
        xellm_sampler_accept_many(sp, tail_toks, tail_len);
        chat_push_tokens(cs, tail_toks, tail_len);
        forward_ids_chunked(s, tail_toks, tail_len);
    }
    free(tail_toks);
    if (mt) {
        memtree_invalidate_all_ckpts(mt);
        int cur = memtree_cur_node(mt);
        memtree_attach_ckpt(mt, cur, xellm_ckpt_save(s), sp, cs->tok_hist_len, xellm_session_pos(s), cur == 0 ? 1 : 0);
    }
}

void join_pending_turn(active_turn **pt, xellm_session *s, chat_state *cs,
                       int *n_staged, chat_ckpt_entry **history, int *n_hist,
                       int *cap_hist, int keep_turn) {
    if (!pt || !*pt) return;
    active_turn *t = *pt;
    t->abort_flag = 1;
    pthread_join(t->thr, NULL);
    xellm_session_set_abort(s, g_chat_cfg ? (const volatile sig_atomic_t *)g_chat_cfg->stop_flag : NULL);
    chat_event_node *rem = chat_ev_q_pop_all(&t->evq);
    while (rem) {
        chat_event_node *nxt = rem->next;
        chat_ev_node_free(rem);
        rem = nxt;
    }
    chat_ev_q_destroy(&t->evq);
    close(t->ev_pipe[0]);
    close(t->ev_pipe[1]);
    *n_staged = t->n_staged_copy;
    if (t->wargs.outcome != TURN_OUTCOME_ABORTED_PREFILL &&
        t->wargs.outcome != TURN_OUTCOME_ERR_PREFILL) {
        if (keep_turn && t->keep_turn) {
            chat_log_push_turn(&cs->log, t->turn_start_idx);
            if (t->wargs.ink_effort_target[0]) {
                snprintf(cs->active_ink_effort_val, sizeof cs->active_ink_effort_val, "%s", t->wargs.ink_effort_target);
            }
            XELLM_DA_RESERVE(*history, *cap_hist, *n_hist + 1);
            if (*n_hist < *cap_hist && *history) {
                (*history)[*n_hist].tok_hist_len = t->wargs.pre_turn_hist_len;
                (*history)[*n_hist].mt_node = t->wargs.pre_turn_mt_node;
                snprintf((*history)[*n_hist].ink_effort_val, sizeof (*history)[*n_hist].ink_effort_val,
                         "%s", t->wargs.ink_effort_before);
                (*history)[(*n_hist)++].ck = t->wargs.turn_ckpt;
            } else {
                xellm_ckpt_free(t->wargs.turn_ckpt);
            }
        } else {
            if (t->wargs.memtree && t->wargs.pre_turn_mt_node >= 0) memtree_truncate_after(t->wargs.memtree, t->wargs.pre_turn_mt_node);
            if (t->wargs.turn_ckpt) {
                xellm_ckpt_restore(s, t->wargs.turn_ckpt);
                *t->wargs.sampler = t->wargs.pre_turn_sampler;
                cs->tok_hist_len = t->wargs.pre_turn_hist_len;
                xellm_ckpt_free(t->wargs.turn_ckpt);
            }
        }
    } else {
        if (t->wargs.memtree && t->wargs.pre_turn_mt_node >= 0) memtree_truncate_after(t->wargs.memtree, t->wargs.pre_turn_mt_node);
        if (t->wargs.turn_ckpt) xellm_ckpt_free(t->wargs.turn_ckpt);
    }
    free(t);
    *pt = NULL;
}

typedef struct { chat_load_bar *lb; int prev_layer, chunks_done, n_chunks; } chat_load_sys_state;

static void chat_load_sys_cb(void *user, int cur_layer, int n_layers) {
    chat_load_sys_state *st = (chat_load_sys_state *)user;
    if (!st || !st->lb || !st->lb->enabled || n_layers <= 0) return;
    if (cur_layer <= st->prev_layer && st->prev_layer > 0) st->chunks_done++;
    st->prev_layer = cur_layer;
    int n_chunks = (st->n_chunks > 0) ? st->n_chunks : 1;
    double span = 20.0 / (double)n_chunks;
    double base = 80.0 + (double)st->chunks_done * span;
    if (base > 100.0) base = 100.0;
    if (base + span > 100.0) span = 100.0 - base;
    char lbl[32];
    snprintf(lbl, sizeof lbl, "sys prompt %d/%d", cur_layer, n_layers);
    chat_load_bar_update_ex(st->lb, base, span, cur_layer, n_layers, lbl);
}

static void chat_prefill_system_prompt(xellm_session *s, xellm_tok *tk, const xellm_chat_cfg *cfg,
                                     const xellm_chat_fmt *fmt, const xellm_think_cfg *think_cfg,
                                     xellm_sampler *sp, chat_state *cs, chat_load_bar *lb,
                                     int32_t bos, int has_tools, int tools_flags,
                                     xellm_ckpt **pre_effort_ckpt, xellm_sampler *pre_effort_sp,
                                     int *pre_effort_hist_len, char *base_effort_val, size_t base_effort_cap,
                                     char *active_qwen4_effort, size_t qwen4_effort_cap) {
    if (fmt->style == XELLM_CHAT_INKLING2) {
        int32_t *pre_ids = NULL;
        int n_pre = 0, cap_pre = 0;
        if (bos >= 0) {
            cap_pre = 512;
            pre_ids = malloc(sizeof(int32_t) * (size_t)cap_pre);
            if (pre_ids) pre_ids[n_pre++] = bos;
        }
        if (has_tools) {
            append_encoded_text(tk, "<|message_system|>tool_declare<|content_xml|>", &pre_ids, &n_pre, &cap_pre);
            append_encoded_text(tk, tools_schema_for_style(fmt->style, tools_flags), &pre_ids, &n_pre, &cap_pre);
            append_encoded_text(tk, "<|end_message|>", &pre_ids, &n_pre, &cap_pre);
            const char *path_guide = tools_file_path_guide(tools_flags);
            if (path_guide) {
                append_encoded_text(tk, "<|message_system|><|content_text|>", &pre_ids, &n_pre, &cap_pre);
                append_encoded_text(tk, path_guide, &pre_ids, &n_pre, &cap_pre);
                append_encoded_text(tk, "<|end_message|>", &pre_ids, &n_pre, &cap_pre);
            }
            if (tools_flags & XELLM_TOOLS_MEMTREE) {
                append_encoded_text(tk, "<|message_system|><|content_text|>", &pre_ids, &n_pre, &cap_pre);
                append_encoded_text(tk, tools_memtree_sys_guide_for(cfg->memtree_mode), &pre_ids, &n_pre, &cap_pre);
                append_encoded_text(tk, "<|end_message|>", &pre_ids, &n_pre, &cap_pre);
            }
        }
        if (cfg->system && *cfg->system) {
            append_encoded_text(tk, "<|message_system|><|content_text|>", &pre_ids, &n_pre, &cap_pre);
            append_encoded_text(tk, cfg->system, &pre_ids, &n_pre, &cap_pre);
            append_encoded_text(tk, "<|end_message|>", &pre_ids, &n_pre, &cap_pre);
        }
        if (n_pre > 0 && pre_ids) {
            xellm_sampler_accept_many(sp, pre_ids, n_pre);
            chat_push_tokens(cs, pre_ids, n_pre);
            int hit = cs->kv_cache ? xellm_kv_cache_restore(cs->kv_cache, s, pre_ids, n_pre) : 0;
            if (hit < 0) hit = 0;
            if (hit < n_pre) {
                chat_load_bar_update(lb, 80, "sys prompt");
                int sb = xellm_session_batch(s);
                if (sb < 1) sb = 1;
                int rem = n_pre - hit;
                chat_load_sys_state sys_prog = { lb, 0, 0, (rem + sb - 1) / sb };
                xellm_session_set_layer_cb(s, chat_load_sys_cb, &sys_prog);
                int split = cs->kv_cache ? xellm_kv_cache_split_hint(cs->kv_cache, s, pre_ids, n_pre, hit) : 0;
                if (split > hit && split < n_pre) {
                    xellm_forward(s, pre_ids + hit, split - hit, NULL);
                    xellm_kv_cache_save_tok(cs->kv_cache, s, tk, pre_ids, split);
                    xellm_forward(s, pre_ids + split, n_pre - split, NULL);
                } else {
                    xellm_forward(s, pre_ids + hit, rem, NULL);
                }
                xellm_session_set_layer_cb(s, NULL, NULL);
                if (cs->kv_cache) xellm_kv_cache_save_tok(cs->kv_cache, s, tk, pre_ids, n_pre);
            } else {
                chat_load_bar_update(lb, 95, "sys prompt (cached)");
            }
        }
        free(pre_ids);
        *pre_effort_ckpt = xellm_ckpt_save(s);
        *pre_effort_sp = *sp;
        *pre_effort_hist_len = cs->tok_hist_len;

        int32_t *eff_ids = NULL;
        int n_eff = 0, cap_eff = 0;
        append_encoded_text(tk, "<|message_system|><|content_text|>Thinking effort level: ", &eff_ids, &n_eff, &cap_eff);
        append_encoded_text(tk, think_cfg->effort_val, &eff_ids, &n_eff, &cap_eff);
        append_encoded_text(tk, "<|end_message|>", &eff_ids, &n_eff, &cap_eff);
        if (n_eff > 0 && eff_ids) {
            xellm_sampler_accept_many(sp, eff_ids, n_eff);
            chat_push_tokens(cs, eff_ids, n_eff);
            if (n_pre == 0) chat_load_bar_update(lb, 80, "sys prompt");
            chat_load_sys_state eff_prog = { lb, 0, 0, 1 };
            xellm_session_set_layer_cb(s, chat_load_sys_cb, &eff_prog);
            xellm_forward(s, eff_ids, n_eff, NULL);
            xellm_session_set_layer_cb(s, NULL, NULL);
        }
        free(eff_ids);
        snprintf(base_effort_val, base_effort_cap, "%s", think_cfg->effort_val);
        snprintf(cs->active_ink_effort_val, sizeof cs->active_ink_effort_val, "%s", think_cfg->effort_val);
        return;
    }

    int32_t *sys_ids = NULL;
    int n_sys = 0;
    build_chatml_sys_ids(tk, fmt, think_cfg->effort_val, bos, has_tools, tools_flags, cfg->memtree_mode, cfg->system, &sys_ids, &n_sys);
    if (n_sys > 0 && sys_ids) {
        xellm_sampler_accept_many(sp, sys_ids, n_sys);
        chat_push_tokens(cs, sys_ids, n_sys);
        int hit = cs->kv_cache ? xellm_kv_cache_restore(cs->kv_cache, s, sys_ids, n_sys) : 0;
        if (hit < 0) hit = 0;
        if (hit < n_sys) {
            chat_load_bar_update(lb, 80, "sys prompt");
            int sb = xellm_session_batch(s);
            if (sb < 1) sb = 1;
            int rem = n_sys - hit;
            chat_load_sys_state sys_prog = { lb, 0, 0, (rem + sb - 1) / sb };
            xellm_session_set_layer_cb(s, chat_load_sys_cb, &sys_prog);
            int split = cs->kv_cache ? xellm_kv_cache_split_hint(cs->kv_cache, s, sys_ids, n_sys, hit) : 0;
            if (split > hit && split < n_sys) {
                xellm_forward(s, sys_ids + hit, split - hit, NULL);
                xellm_kv_cache_save_tok(cs->kv_cache, s, tk, sys_ids, split);
                xellm_forward(s, sys_ids + split, n_sys - split, NULL);
            } else {
                xellm_forward(s, sys_ids + hit, rem, NULL);
            }
            xellm_session_set_layer_cb(s, NULL, NULL);
            if (cs->kv_cache) xellm_kv_cache_save_tok(cs->kv_cache, s, tk, sys_ids, n_sys);
        } else {
            chat_load_bar_update(lb, 95, "sys prompt (cached)");
        }
    }
    free(sys_ids);
    if (fmt->style == XELLM_CHAT_QWEN4) snprintf(active_qwen4_effort, qwen4_effort_cap, "%s", think_cfg->effort_val);
}

static void chat_init_readline(int tty, xellm_vision *vis, char *hist_path, size_t hist_cap) {
    if (!tty) return;
    const char *home = getenv("HOME");
    if (home && *home) {
        snprintf(hist_path, hist_cap, "%s/.xellm_history", home);
        read_history(hist_path);
    }
    rl_initialize();
    rl_variable_bind("bind-tty-special-chars", "off");
    static const struct { const char *seq; const char *fn; } g_rl_keys[] = {
        { "\033[3~",     "delete-char"        }, /* Delete / Canc */
        { "\x08",        "backward-kill-word" }, /* Ctrl+Backspace (legacy BS) */
        { "\033[127;5u", "backward-kill-word" }, /* Ctrl+Backspace (CSI-u) */
        { "\033[8;5u",   "backward-kill-word" }, /* Ctrl+Backspace (xterm/kitty alt) */
        { "\033[3;5~",   "kill-word"          }, /* Ctrl+Delete / Ctrl+Canc */
        { "\033[1;5D",   "backward-word"      }, /* Ctrl+Left */
        { "\033[5D",     "backward-word"      }, /* Ctrl+Left (legacy) */
        { "\033[1;5C",   "forward-word"       }, /* Ctrl+Right */
        { "\033[5C",     "forward-word"       }, /* Ctrl+Right (legacy) */
        { "\033[H",      "beginning-of-line"  }, /* Home */
        { "\033[1~",     "beginning-of-line"  }, /* Home (VT) */
        { "\033OH",      "beginning-of-line"  }, /* Home (app cursor) */
        { "\033[F",      "end-of-line"        }, /* End */
        { "\033[4~",     "end-of-line"        }, /* End (VT) */
        { "\033OF",      "end-of-line"        }, /* End (app cursor) */
    };
    for (size_t i = 0; i < sizeof(g_rl_keys) / sizeof(g_rl_keys[0]); i++) {
        rl_command_func_t *fn = rl_named_function(g_rl_keys[i].fn);
        if (fn) rl_bind_keyseq(g_rl_keys[i].seq, fn);
    }
    rl_attempted_completion_function = chat_completion;
    rl_event_hook = check_sigint;
    rl_bind_key(15, on_ctrl_o);
    rl_bind_keyseq("\033[111;5u", on_ctrl_o);
    if (vis) {
        rl_bind_key(22, on_ctrl_v);
        rl_bind_keyseq("\033[118;5u", on_ctrl_v);
    }
}

static char *chat_read_input_line(int tty, chat_state *cs, active_turn **pending_turn,
                                  xellm_session *s, const staged_image *staged_imgs, int *n_staged,
                                  chat_ckpt_entry **history, int *n_hist, int *cap_hist,
                                  double last_aggressive_abort_t) {
    char *line = NULL;
    if (tty) {
        if (*pending_turn == NULL && chat_check_auto_theme(cs)) chat_renderer_redraw(cs, NULL);
        for (int ii = 0; ii < *n_staged; ii++) {
            fprintf(stderr, "\033[2m[image %d: %s (%dx%d -> %dx%d -> %d tokens)]\033[0m\n",
                    ii + 1, staged_imgs[ii].label, staged_imgs[ii].width, staged_imgs[ii].height,
                    staged_imgs[ii].disp_w, staged_imgs[ii].disp_h, staged_imgs[ii].n_vis);
        }
        line = readline("\001\033[1;32m\002▶ \001\033[0m\002");
        int stopped = (g_chat_cfg && g_chat_cfg->stop_flag && *g_chat_cfg->stop_flag);
        if (stopped || !line) {
            if (stopped && (*pending_turn != NULL ||
                           (last_aggressive_abort_t > 0.0 && streamer_now() - last_aggressive_abort_t < 2.0))) {
                chat_term_restore();
                free(line);
                fputc('\n', stdout); fflush(stdout);
                _exit(130);
            }
            join_pending_turn(pending_turn, s, cs, n_staged, history, n_hist, cap_hist, 1);
            free(line);
            fputc('\n', stdout);
            return NULL;
        }
        return line;
    }
    size_t lcap = 0;
    ssize_t ll = getline(&line, &lcap, stdin);
    if ((g_chat_cfg && g_chat_cfg->stop_flag && *g_chat_cfg->stop_flag) || ll < 0) {
        join_pending_turn(pending_turn, s, cs, n_staged, history, n_hist, cap_hist, 1);
        free(line);
        return NULL;
    }
    while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = 0;
    return line;
}

static void chat_handle_aggressive_abort(active_turn *turn, chat_ui_turn_state *ui,
                                         chat_state *cs, int tty, int raw, int turn_start_idx) {
    turn->keep_turn = ui->in_gen_phase ? 1 : 0;
    if (!tty) return;
    int active_extra = 0;
    if (ui->in_gen_phase) {
        if (cs->renderer.streamer.in_think && !cs->renderer.streamer.raw) active_extra = cs->renderer.streamer.think_rendered_lines;
        else if (ui->in_tool_call && !cs->renderer.streamer.raw) {
            chat_block *ab = chat_log_active_tool(&cs->log);
            if (ab) active_extra = ab->u.tool.tr.rendered_lines;
        } else if (cs->renderer.streamer.col > 0 && cs->renderer.cols > 0) active_extra = (cs->renderer.streamer.col - 1) / cs->renderer.cols;
    }
    cs->renderer.extra_up += active_extra;
    if (!ui->in_gen_phase) {
        chat_log_truncate(&cs->log, turn_start_idx);
    } else {
        if (ui->in_tool_call || ui->footer.type == FOOTER_PP) {
            for (int bi = cs->log.n_blocks - 1; bi >= turn_start_idx; bi--) {
                if (cs->log.blocks[bi].type == BLK_TOOL) { chat_log_truncate(&cs->log, bi); break; }
            }
        } else if (cs->renderer.streamer.in_think && cs->renderer.streamer.think_buf && cs->renderer.streamer.think_len > 0) {
            log_add_think(&cs->log, cs->renderer.streamer.think_buf, cs->renderer.streamer.think_len, 0.0);
        }
        log_add_notice(&cs->log, "[aborted]", 0);
    }
    free(cs->renderer.streamer.think_buf); cs->renderer.streamer.think_buf = NULL;
    cs->renderer.streamer.in_think = 0; cs->renderer.streamer.think_len = 0; cs->renderer.streamer.think_cap = 0;
    cs->renderer.streamer.think_rendered_lines = 0; cs->renderer.streamer.stopping = 0;
    chat_term_restore();
    if (!raw) chat_renderer_redraw(cs, NULL);
    else { fputs("\n[aborted]\n", stdout); fflush(stdout); }
}

static void chat_poll_turn(active_turn *turn, chat_ui_turn_state *ui, chat_state *cs,
                           const xellm_chat_cfg *cfg, int tty, int raw, int turn_start_idx,
                           double *last_aggressive_abort_t, int *ui_aggressive_abort) {
    int abort_stage = 0, tty_in_closed = 0;
    while (!ui->worker_done) {
        struct pollfd pfds[3];
        int nfds = 0;
        int idx_ev = nfds++;
        pfds[idx_ev].fd = turn->ev_pipe[0]; pfds[idx_ev].events = POLLIN; pfds[idx_ev].revents = 0;
        int idx_sig = -1;
        if (cfg->sig_pipe && cfg->sig_pipe[0] >= 0) {
            idx_sig = nfds++;
            pfds[idx_sig].fd = cfg->sig_pipe[0]; pfds[idx_sig].events = POLLIN; pfds[idx_sig].revents = 0;
        }
        int idx_in = -1;
        if (tty && !tty_in_closed) {
            idx_in = nfds++;
            pfds[idx_in].fd = STDIN_FILENO; pfds[idx_in].events = POLLIN; pfds[idx_in].revents = 0;
        }
        (void)poll(pfds, (nfds_t)nfds, 50);

        int got_interrupt = (cfg->stop_flag && *cfg->stop_flag != 0);
        if (idx_sig >= 0 && (pfds[idx_sig].revents & POLLIN)) {
            if (cfg->drain_pipe_fd) cfg->drain_pipe_fd(cfg->sig_pipe[0]);
            got_interrupt = 1;
        }
        int n_toggle = 0;
        if (idx_in >= 0) {
            if (pfds[idx_in].revents & POLLIN) {
                unsigned char buf[64];
                ssize_t nr;
                int got_any = 0;
                while ((nr = read(STDIN_FILENO, buf, sizeof buf)) > 0) {
                    got_any = 1;
                    for (ssize_t bi = 0; bi < nr; bi++) {
                        if (buf[bi] == 3) { got_interrupt = 1; if (cfg->stop_flag) *cfg->stop_flag = 1; }
                        else if (buf[bi] == 15) n_toggle++;
                        else if (buf[bi] == 27 && bi + 7 < nr && !memcmp(buf + bi, "\033[111;5u", 8)) { n_toggle++; bi += 7; }
                    }
                }
                if (!got_any && nr == 0) tty_in_closed = 1;
            }
            if (pfds[idx_in].revents & (POLLERR | POLLHUP | POLLNVAL)) tty_in_closed = 1;
        }

        if (got_interrupt) {
            if (cfg->stop_flag) *cfg->stop_flag = 0;
            if (cfg->drain_pipe_fd && cfg->sig_pipe) cfg->drain_pipe_fd(cfg->sig_pipe[0]);
            if (abort_stage == 0) {
                abort_stage = 1; turn->abort_flag = 1;
                ui->footer.stopping = 1; cs->renderer.streamer.stopping = 1;
                if (tty) { live_footer_render(&ui->footer, &cs->renderer.streamer); fflush(stdout); }
            } else if (abort_stage == 1) {
                abort_stage = 2; turn->abort_flag = 2;
                *last_aggressive_abort_t = streamer_now();
                *ui_aggressive_abort = 1;
                chat_handle_aggressive_abort(turn, ui, cs, tty, raw, turn_start_idx);
                break;
            }
        }

        if (pfds[idx_ev].revents & (POLLIN | POLLHUP)) {
            if (cfg->drain_pipe_fd) cfg->drain_pipe_fd(turn->ev_pipe[0]);
            chat_event_node *batch = chat_ev_q_pop_all(&turn->evq);
            while (batch) {
                chat_event_node *nxt = batch->next;
                if (!raw && tty && batch->type == CEV_TOOL_STREAM) {
                    while (nxt && nxt->type == CEV_TOOL_STREAM) {
                        chat_ev_node_free(batch);
                        batch = nxt;
                        nxt = batch->next;
                    }
                } else if (tty && batch->type == CEV_WARMUP) {
                    while (nxt && nxt->type == CEV_WARMUP) {
                        chat_ev_node_free(batch);
                        batch = nxt;
                        nxt = batch->next;
                    }
                } else if (tty && batch->type == CEV_PP_PROGRESS) {
                    while (nxt && nxt->type == CEV_PP_PROGRESS &&
                           (batch->n_layers < 0) == (nxt->n_layers < 0)) {
                        if (nxt->ctx_pos <= 0 && batch->ctx_pos > 0) nxt->ctx_pos = batch->ctx_pos;
                        chat_ev_node_free(batch);
                        batch = nxt;
                        nxt = batch->next;
                    }
                }
                ui_handle_event(ui, batch);
                chat_ev_node_free(batch);
                batch = nxt;
            }
        }

        if (tty) {
            int cur_cols = streamer_get_terminal_cols();
            int resized = (!raw && cur_cols >= 10 && cur_cols != cs->renderer.cols);
            if (!ui->in_gen_phase) {
                if (n_toggle > 0) {
                    for (int k = 0; k < n_toggle; k++) cs->renderer.mode = (cs->renderer.mode + 1) % DISPLAY_MODE_COUNT;
                    cs->renderer.streamer.disp_mode = cs->renderer.mode;
                    if (!raw) chat_renderer_redraw(cs, ui);
                    else live_footer_render(&ui->footer, &cs->renderer.streamer);
                } else if (ui->footer.type == FOOTER_PP && ui->footer.u.pp.drawn && streamer_now() - cs->renderer.streamer.t_last_stat >= 0.08) {
                    live_footer_render(&ui->footer, &cs->renderer.streamer);
                }
            } else if (!raw && (n_toggle > 0 || resized)) {
                for (int k = 0; k < n_toggle; k++) cs->renderer.mode = (cs->renderer.mode + 1) % DISPLAY_MODE_COUNT;
                cs->renderer.streamer.disp_mode = cs->renderer.mode;
                chat_renderer_redraw(cs, ui);
            } else if (((ui->footer.type == FOOTER_PP && ui->footer.u.pp.drawn) || ui->footer.type == FOOTER_GEN) &&
                       streamer_now() - cs->renderer.streamer.t_last_stat >= 0.08) {
                live_footer_render(&ui->footer, &cs->renderer.streamer);
            }
        }
    }
}

static int chat_finish_turn(const chat_turn_worker_args *wargs, chat_ui_turn_state *ui,
                            chat_state *cs, int tty, int raw, int ctx,
                            int turn_start_idx, int lines_count_pre, int conv_lines_pre,
                            int term_cols, xellm_memtree *mt,
                            chat_ckpt_entry **history, int *n_hist, int *cap_hist) {
    if (wargs->outcome == TURN_OUTCOME_ABORTED_PREFILL || wargs->outcome == TURN_OUTCOME_ERR_PREFILL) {
        if (mt && wargs->pre_turn_mt_node >= 0) memtree_truncate_after(mt, wargs->pre_turn_mt_node);
        if (tty) fputs("\0337\r\n\033[2K\0338", stdout);
        if (wargs->outcome == TURN_OUTCOME_ERR_PREFILL) {
            char ebuf[128];
            snprintf(ebuf, sizeof ebuf, "[context overflow or error (%d); use /reset or /undo]", wargs->err_rc);
            chat_emit_notice(cs, ebuf, 0, tty);
            if (!tty) { chat_log_truncate(&cs->log, turn_start_idx); cs->renderer.lines.count = lines_count_pre; cs->renderer.conv_lines = conv_lines_pre; }
        } else {
            if (tty) { chat_emit_notice(cs, "[interrupted]", 0, 1); cs->renderer.conv_lines = line_tracker_phys_rows(&cs->renderer.lines, term_cols); }
            else { chat_log_truncate(&cs->log, turn_start_idx); cs->renderer.lines.count = lines_count_pre; cs->renderer.conv_lines = conv_lines_pre; }
        }
        return (wargs->outcome == TURN_OUTCOME_ABORTED_PREFILL && g_chat_cfg && g_chat_cfg->stop_flag && *g_chat_cfg->stop_flag && !tty) ? -1 : 1;
    }

    chat_log_push_turn(&cs->log, turn_start_idx);
    if (wargs->ink_effort_target[0])
        snprintf(cs->active_ink_effort_val, sizeof cs->active_ink_effort_val, "%s", wargs->ink_effort_target);
    XELLM_DA_RESERVE(*history, *cap_hist, *n_hist + 1);
    if (*n_hist < *cap_hist && *history) {
        (*history)[*n_hist].tok_hist_len = wargs->pre_turn_hist_len;
        (*history)[*n_hist].mt_node = wargs->pre_turn_mt_node;
        snprintf((*history)[*n_hist].ink_effort_val, sizeof (*history)[*n_hist].ink_effort_val, "%s", wargs->ink_effort_before);
        (*history)[(*n_hist)++].ck = wargs->turn_ckpt;
    } else {
        xellm_ckpt_free(wargs->turn_ckpt);
    }

    if (ui->in_gen_phase) streamer_finish(&cs->renderer.streamer);
    if (wargs->outcome == TURN_OUTCOME_ERR_TOOL_PREFILL && tty) {
        fputs("\0337\r\n\033[2K\0338", stdout);
        chat_emit_notice(cs, "[context overflow during tool response]", 0, 1);
    } else if (wargs->outcome == TURN_OUTCOME_ABORTED_GEN && tty) {
        chat_emit_notice(cs, "[interrupted]", 0, 1);
    } else if (wargs->outcome == TURN_OUTCOME_OK && !wargs->hit_eos && tty) {
        char smsg[96];
        snprintf(smsg, sizeof smsg, "[stopped: context full (%d)]", ctx);
        chat_emit_notice(cs, smsg, 0, 1);
    }

    if (ui->in_gen_phase) {
        int has_text = 0;
        for (int i = ui->turn_block0; i < cs->log.n_blocks; i++) {
            if (cs->log.blocks[i].type == BLK_TEXT && cs->log.blocks[i].u.text.len > 0) { has_text = 1; break; }
        }
        if (!has_text && cs->log.n_blocks > ui->turn_block0 && cs->log.blocks[cs->log.n_blocks - 1].type == BLK_THINK) {
            chat_block *last_b = &cs->log.blocks[cs->log.n_blocks - 1];
            if (last_b->u.think.text && last_b->u.think.len > 0) {
                char *txt = last_b->u.think.text;
                int tlen = last_b->u.think.len, tcap = last_b->u.think.cap;
                last_b->type = BLK_TEXT;
                last_b->u.text.text = txt; last_b->u.text.len = tlen; last_b->u.text.cap = tcap;
                if (tty && !raw) {
                    cs->renderer.show_mode_msg = 0;
                    chat_renderer_redraw(cs, NULL);
                    cs->renderer.streamer.conv_lines = cs->renderer.conv_lines;
                }
            }
        }
    }

    double t2 = wargs->t_gen_end;
    int stat_pp_toks = (ui->in_gen_phase && cs->renderer.streamer.pp_toks > 0) ? cs->renderer.streamer.pp_toks : wargs->pp_toks;
    double stat_pp_speed = (ui->in_gen_phase && cs->renderer.streamer.pp_toks > 0)
                               ? cs->renderer.streamer.pp_speed
                               : ((wargs->t_prefill_end > wargs->t_start) ? (wargs->pp_toks / (wargs->t_prefill_end - wargs->t_start)) : 0.0);
    int final_gen = wargs->gen_toks;
    double tg_spd = final_gen > 0 ? final_gen / (t2 - wargs->t_prefill_end) : 0.0;
    if (tty && (ui->in_gen_phase || final_gen > 0)) {
        char sbuf[256];
        streamer_format_footer(sbuf, sizeof sbuf, stat_pp_toks, stat_pp_speed, final_gen, tg_spd,
                               wargs->spec_accept, wargs->spec_draft, wargs->mtp_accept, wargs->mtp_draft,
                               wargs->dspark_on ? "dspark" : "mtp", wargs->final_ctx_pos, ctx);
        fprintf(stdout, "\033[2m%s\033[0m\n", sbuf); fflush(stdout);
        line_tracker_push(&cs->renderer.lines, utf8_visible_cols(sbuf, (int)strlen(sbuf)));
        log_add_stats(&cs->log, stat_pp_toks, stat_pp_speed, final_gen, tg_spd,
                      wargs->spec_draft, wargs->spec_accept, wargs->mtp_draft, wargs->mtp_accept,
                      wargs->dspark_on, wargs->final_ctx_pos, ctx);
    }
    if (tty && tools_vfs_count() > 0) {
        int pvc = tools_vfs_count();
        char pvbuf[160];
        snprintf(pvbuf, sizeof pvbuf, "[%d pending write%s — /approve (/ok) to apply, /diff, /discard]",
                 pvc, pvc == 1 ? "" : "s");
        chat_emit_notice(cs, pvbuf, 1, 0);
    }
    cs->renderer.conv_lines = line_tracker_phys_rows(&cs->renderer.lines, cs->renderer.cols);
    int term_rows = streamer_get_terminal_rows();
    if (term_rows > 1 && cs->renderer.conv_lines >= term_rows - 1) cs->renderer.scrolled_viewport = 1;
    return (g_chat_cfg && g_chat_cfg->stop_flag && *g_chat_cfg->stop_flag && !tty) ? -1 : 0;
}

static void print_shell_arg(FILE *f, const char *s) {
    int safe = (*s != '\0');
    for (const unsigned char *p = (const unsigned char *)s; *p && safe; p++) {
        if (!isalnum(*p) && !strchr("/:._-+=@", (int)*p)) safe = 0;
    }
    if (safe) { fputs(s, f); return; }
    fputc('\'', f);
    for (const char *p = s; *p; p++) {
        if (*p == '\'') fputs("'\\''", f);
        else fputc(*p, f);
    }
    fputc('\'', f);
}

static int is_resume_managed_flag(const char *arg) {
    static const char *const managed[] = {
        "--spec", "--no-spec", "--mtp", "--no-mtp", "--dspark", "--no-dspark",
        "--ngram", "--no-ngram", "--with-vision", "--no-with-vision",
    };
    for (size_t i = 0; i < sizeof(managed) / sizeof(managed[0]); i++) {
        size_t len = strlen(managed[i]);
        if (!strncmp(arg, managed[i], len) && (arg[len] == '\0' || arg[len] == '=')) return 1;
    }
    return 0;
}

static void chat_print_resume(const xellm_chat_cfg *cfg, const chat_state *cs) {
    if (!cfg->resume_model || !*cfg->resume_model) return;
    fputs("Start a new chat with this model:\nxellm chat", stdout);
    for (int i = 0; i < cfg->resume_argc; i++) {
        const char *arg = cfg->resume_argv[i];
        if (!arg || is_resume_managed_flag(arg)) continue;
        fputc(' ', stdout);
        print_shell_arg(stdout, arg);
    }
    if (cs->ngram && (cs->mtp || cs->dspark)) {
        fputs(" --spec", stdout);
    } else {
        if (cs->mtp) fputs(" --mtp", stdout);
        if (cs->dspark) fputs(" --dspark", stdout);
        if (cs->ngram) fputs(" --ngram", stdout);
    }
    fputc(' ', stdout);
    print_shell_arg(stdout, cfg->resume_model);
    fputs("\n\n", stdout);
    fflush(stdout);
}

static void chat_vision_load_cb(void *user, int step, int total) {
    chat_load_bar *lb = (chat_load_bar *)user;
    if (!lb || total <= 0) return;
    char lbl[48];
    snprintf(lbl, sizeof lbl, "vision %d/%d", step, total);
    chat_load_bar_update_ex(lb, 79.0, 6.0, step, total, lbl);
}

int cmd_chat(xellm_model *m, const xellm_chat_cfg *cfg, chat_load_bar *lb) {
    chat_load_bar_update(lb, 66, "tokenizer");
    xellm_tok *tk = xellm_tok_new(&m->gguf);
    if (!tk) {
        chat_load_bar_clear(lb);
        fprintf(stderr, "model has no BPE tokenizer in GGUF metadata\n");
        return 1;
    }
    int ctx, topk, penalty_last_n;
    float temp, topp, minp, repeat_penalty;
    cfg->resolve_sampling(m, cfg->host_ctx, 0.1f, &ctx, &temp, &topk, &topp, &minp, &repeat_penalty, &penalty_last_n);
    int think = cfg->think, raw = cfg->raw;
    const int V = m->cfg.n_vocab;

    chat_load_bar_update(lb, 70, "engine & gpu");
    xellm_engine *e = cfg->create_engine(m, cfg->host_ctx);
    chat_load_bar_update(lb, 75, "session cache");
    xellm_session *s = e ? xellm_session_new(e, ctx) : NULL;
    float *lg = malloc(sizeof(float) * (size_t)V);
    if (!s || !lg) {
        chat_load_bar_clear(lb);
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    xellm_dspark_model *dspark_m = NULL;
    int dspark_on = cfg->dspark;
    if (dspark_on) chat_load_bar_update(lb, 77, "dspark drafter");
    if (cfg->init_dspark && cfg->init_dspark(m, s, cfg->host_ctx, &dspark_m, &dspark_on, cfg->dspark_explicit) < 0) {
        chat_load_bar_clear(lb);
        free(lg); xellm_session_free(s); xellm_engine_free(e); xellm_tok_free(tk);
        return 1;
    }
    int mtp_on = (!dspark_on || cfg->mtp_explicit) ? cfg->mtp : 0;
    if (mtp_on) chat_load_bar_update(lb, 78, "mtp head");
    if (cfg->init_mtp && cfg->init_mtp(m, s, cfg->host_ctx, &mtp_on, cfg->mtp_explicit) < 0) {
        chat_load_bar_clear(lb);
        xellm_dspark_free(dspark_m);
        free(lg); xellm_session_free(s); xellm_engine_free(e); xellm_tok_free(tk);
        return 1;
    }
    char mm_buf[1024] = { 0 };
    const char *mm_path = cfg->resolve_mmproj ? cfg->resolve_mmproj(cfg->host_ctx, mm_buf, sizeof mm_buf) : NULL;
    if (mm_path) chat_load_bar_update(lb, 79, "vision encoder");
    xellm_vision *vis = mm_path ? xellm_vision_open_ex(mm_path, cfg->threads, chat_vision_load_cb, lb) : NULL;
    if (mm_path && !vis && cfg->mmproj) {
        if (lb && lb->enabled) { fputs("\r\033[2K", stdout); fflush(stdout); }
        char sp_mm[512];
        fprintf(stderr, "warning: failed to load mmproj '%s'\n", term_shorten_home(mm_path, sp_mm, sizeof sp_mm));
    } else if (vis && xellm_vision_proj_dim(vis) != m->cfg.n_embd) {
        if (lb && lb->enabled) { fputs("\r\033[2K", stdout); fflush(stdout); }
        char sp_mm[512];
        fprintf(stderr, "warning: mmproj '%s' projection dim %d != model n_embd %d; disabling vision\n",
                term_shorten_home(mm_path, sp_mm, sizeof sp_mm), xellm_vision_proj_dim(vis), m->cfg.n_embd);
        xellm_vision_close(vis);
        vis = NULL;
    }
    if (vis) xellm_vision_set_max_size(vis, cfg->image_max_size);
    g_chat_has_vision = (vis != NULL);
    staged_image staged_imgs[16];
    int n_staged = 0;
    for (int ii = 0; ii < cfg->n_images; ii++) {
        char imsg[256];
        if (stage_image_file(vis, cfg->images[ii], staged_imgs, &n_staged, imsg, sizeof imsg, NULL) != 0)
            fprintf(stderr, "%s\n", imsg);
    }
    xellm_sampler sp;
    xellm_sampler_init(&sp, temp, topk, topp, minp, repeat_penalty, penalty_last_n, cfg->seed);

    int tty = isatty(STDIN_FILENO);
    if (cfg->make_nonblock_pipe && cfg->sig_pipe) cfg->make_nonblock_pipe(cfg->sig_pipe);
    if (cfg->on_sigint) {
        struct sigaction sa = { 0 }; sa.sa_handler = cfg->on_sigint; sigaction(SIGINT, &sa, NULL);
    }
    xellm_session_set_abort(s, (const volatile sig_atomic_t *)cfg->stop_flag);

    chat_state cs;
    memset(&cs, 0, sizeof cs);
    cs.model = m; cs.engine = e; cs.pp_speed_scale = 1.0;
    cs.renderer.mode = DISPLAY_MODE_STANDARD;
    if (cfg->display) display_mode_parse(cfg->display, &cs.renderer.mode);
    cs.renderer.tty = tty; cs.renderer.raw = raw; cs.renderer.display_spec = cfg->display_spec; cs.renderer.think = think;
    cs.ngram = cfg->ngram; cs.mtp = mtp_on; cs.dspark = dspark_on;
    cs.renderer.ngram = cs.ngram; cs.renderer.mtp = cs.mtp; cs.renderer.dspark = cs.dspark;
    cs.renderer.is_light = streamer_detect_light_theme();
    cs.renderer.theme_override = -1;
    cs.renderer.sync_output = tty ? streamer_detect_sync_output() : 0;
    cs.renderer.cols = streamer_get_terminal_cols();
    g_chat_ctx = &cs;
    g_chat_cfg = cfg;
    atexit(chat_term_restore);

    chat_ckpt_entry *history = NULL;
    int n_hist = 0, cap_hist = 0;

    int max_mtp = 0, ngram = 0, max_draft = 0, max_verify = 0;
    chat_sync_spec_windows(m, s, cfg, &cs, &max_mtp, &ngram, &max_draft, &max_verify);
    size_t conv_bytes = 0;
    float *spec_lg = NULL, *conv_snaps = NULL;
    int spec_alloc_slots = 0;
    if ((cs.ngram || cs.mtp || cs.dspark) && cfg->ensure_spec_bufs)
        cfg->ensure_spec_bufs(s, V, max_verify + 1, &spec_lg, &conv_snaps, &conv_bytes, &spec_alloc_slots);

    xellm_chat_fmt fmt;
    xellm_get_chat_fmt(xellm_model_chat_style(m), &fmt);
    cs.renderer.fmt = &fmt;

    int has_mtp_avail = cfg->has_mtp ? cfg->has_mtp(m, cfg->host_ctx) : 0;
    int has_dspark_avail = cfg->has_dspark ? cfg->has_dspark(m, cfg->host_ctx) : 0;
    int tools_flags = cfg->tools_flags, has_tools = (tools_flags != 0);
    xellm_memtree *mt = (tools_flags & XELLM_TOOLS_MEMTREE) ? memtree_new() : NULL;
    cs.renderer.has_tools = tools_flags;
    cs.renderer.memtree_mode = cfg->memtree_mode; cs.renderer.memtree_max_ctx = cfg->memtree_max_ctx;
    cs.renderer.has_mtp_avail = has_mtp_avail; cs.renderer.has_dspark_avail = has_dspark_avail;
    cs.renderer.has_vision = (vis != NULL);
    if (cfg->kv_cache != 0) {
        cs.kv_cache = xellm_kv_cache_open_configured(m, xellm_session_kv_fmt(s),
            xellm_engine_kv_cache_flags(e), cfg->kv_cache_dir, cfg->kv_cache_max);
    }
    g_chat_has_mtp = has_mtp_avail; g_chat_has_dspark = has_dspark_avail;
    g_chat_has_effort = (fmt.style == XELLM_CHAT_INKLING2) ? 1 : (fmt.style == XELLM_CHAT_QWEN4) ? 2 : 0;

    xellm_think_cfg think_cfg;
    xellm_think_init(&think_cfg, fmt.style, cfg->think, cfg->think_effort, cfg->think_budget);
    think = think_cfg.enabled;
    cs.renderer.think = think; cs.renderer.think_cfg = think_cfg;
    if (tty && cfg->think_effort && *cfg->think_effort) {
        xellm_think_cfg check_tmp = think_cfg;
        char wmsg[192] = { 0 };
        if (xellm_think_parse_arg(&check_tmp, fmt.style, cfg->think_effort, wmsg, sizeof wmsg) != 0 && *wmsg) {
            if (lb && lb->enabled) { fputs("\r\033[2K", stdout); fflush(stdout); }
            fprintf(stderr, "note: %s\n", wmsg);
        }
    }

    int32_t bos = xellm_tok_add_bos(tk) ? xellm_tok_bos(tk) : -1;
    xellm_ckpt *pre_effort_ckpt = NULL;
    xellm_sampler pre_effort_sp = sp;
    int pre_effort_hist_len = 0;
    char base_effort_val[16] = { 0 }, active_qwen4_effort[16] = { 0 };
    chat_prefill_system_prompt(s, tk, cfg, &fmt, &think_cfg, &sp, &cs, lb, bos, has_tools, tools_flags,
                               &pre_effort_ckpt, &pre_effort_sp, &pre_effort_hist_len,
                               base_effort_val, sizeof base_effort_val,
                               active_qwen4_effort, sizeof active_qwen4_effort);
    xellm_ckpt *base_ckpt = xellm_ckpt_save(s);
    xellm_sampler base_sp = sp;
    int base_hist_len = cs.tok_hist_len;
    if (mt) memtree_attach_ckpt(mt, 0, xellm_ckpt_save(s), &sp, cs.tok_hist_len, xellm_session_pos(s), 1);

    chat_load_bar_update(lb, 100, "ready");
    chat_load_bar_clear(lb);

    if (tty) {
        chat_print_startup_card(m, e, &cs.renderer, cfg->model_path, ctx, temp, topp, topk, repeat_penalty, cs.renderer.cols);
        fflush(stdout);
        cs.renderer.conv_lines = line_tracker_phys_rows(&cs.renderer.lines, cs.renderer.cols);
    }

    if (cfg->mem_watch != 0) {
        if (memw_init_model(&cs.mem_watch, m, 0) == 0) {
            cs.mem_watch.nthreads = cfg->threads;
            cs.mem_watch_on = 1;
            memw_status mst;
            memw_result mr = memw_sample(&cs.mem_watch, &mst);
            if (mr == MEMW_LOW_HEADROOM) {
                char wmsg[160];
                snprintf(wmsg, sizeof wmsg, "[low RAM headroom — weights %d%% resident; will warm before prefill]",
                         mst.res_pct);
                chat_emit_notice(&cs, wmsg, 1, 1);
            }
        }
    }

    int32_t tc_start_tok = -1, tc_end_tok = -1, tc_yield_tok = -1;
    if (has_tools) {
        if (xellm_tok_encode(tk, fmt.tool_open, (int)strlen(fmt.tool_open), 1, &tc_start_tok, 1) != 1) tc_start_tok = -1;
        if (xellm_tok_encode(tk, fmt.tool_close, (int)strlen(fmt.tool_close), 1, &tc_end_tok, 1) != 1) tc_end_tok = -1;
        if (fmt.tool_resp_yield &&
            xellm_tok_encode(tk, fmt.tool_resp_yield, (int)strlen(fmt.tool_resp_yield), 1, &tc_yield_tok, 1) != 1)
            tc_yield_tok = -1;
    }

    char hist_path[1024] = { 0 };
    chat_init_readline(tty, vis, hist_path, sizeof hist_path);

    active_turn *pending_turn = NULL;
    double last_aggressive_abort_t = 0.0;
    for (;;) {
        if (cfg->stop_flag) *cfg->stop_flag = 0;
        if (cfg->drain_pipe_fd && cfg->sig_pipe) cfg->drain_pipe_fd(cfg->sig_pipe[0]);
        char *line = chat_read_input_line(tty, &cs, &pending_turn, s, staged_imgs, &n_staged,
                                          &history, &n_hist, &cap_hist, last_aggressive_abort_t);
        if (!line) break;
        int term_cols = streamer_get_terminal_cols();
        if (term_cols < 10) term_cols = 80;
        cs.renderer.cols = term_cols;
        if (line[0] == 0) {
            if (tty) {
                line_tracker_push(&cs.renderer.lines, 2);
                cs.renderer.conv_lines = line_tracker_phys_rows(&cs.renderer.lines, term_cols);
            }
            free(line);
            continue;
        }
        if (tty) add_history(line);

        const char *slash_arg = NULL;
        const slash_command *scmd = match_slash_cmd(line, &slash_arg);
        if (scmd && scmd->pre_track) {
            chat_repl_ctx rctx = {
                .session = s, .cfg = cfg, .state = &cs, .n_staged = &n_staged, .pending_turn = &pending_turn,
                .history = &history, .n_hist = &n_hist, .cap_hist = &cap_hist,
            };
            int keep_going = scmd->handler(&rctx, slash_arg, line);
            free(line);
            if (!keep_going) break;
            continue;
        }

        int lines_count_pre = cs.renderer.lines.count, conv_lines_pre = cs.renderer.conv_lines;
        if (tty) {
            line_tracker_add_text(&cs.renderer.lines, line, 2, term_cols);
            cs.renderer.conv_lines = line_tracker_phys_rows(&cs.renderer.lines, term_cols);
        }

        if (scmd) {
            chat_repl_ctx rctx = {
                .model = m, .session = s, .cfg = cfg, .tok = tk, .fmt = &fmt, .sampler = &sp,
                .base_ckpt = &base_ckpt, .base_sampler = &base_sp, .base_hist_len = &base_hist_len,
                .pre_effort_ckpt = pre_effort_ckpt, .pre_effort_sampler = &pre_effort_sp,
                .pre_effort_hist_len = pre_effort_hist_len,
                .base_effort_val = base_effort_val, .base_effort_cap = sizeof base_effort_val,
                .active_qwen4_effort = active_qwen4_effort, .active_qwen4_cap = sizeof active_qwen4_effort,
                .think_cfg = &think_cfg, .think = &think, .raw = &raw,
                .bos = bos, .has_tools = has_tools, .tools_flags = tools_flags,
                .dspark_model = &dspark_m, .has_dspark_avail = has_dspark_avail, .has_mtp_avail = has_mtp_avail,
                .max_mtp = &max_mtp, .ngram = &ngram, .max_draft = &max_draft, .max_verify = &max_verify,
                .vocab_size = V, .spec_logits = &spec_lg, .conv_snaps = &conv_snaps,
                .conv_bytes = &conv_bytes, .spec_alloc_slots = &spec_alloc_slots,
                .vision = vis, .staged_imgs = staged_imgs, .n_staged = &n_staged, .memtree = mt,
                .state = &cs, .pending_turn = &pending_turn,
                .history = &history, .n_hist = &n_hist, .cap_hist = &cap_hist,
                .tty = tty, .term_cols = term_cols,
            };
            int keep_going = scmd->handler(&rctx, slash_arg, line);
            free(line);
            if (!keep_going) break;
            continue;
        }

        join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 1);

        int turn_start_idx = cs.log.n_blocks;
        log_add_user(&cs.log, line);
        xellm_ckpt *turn_ck = xellm_ckpt_save(s);

        active_turn *turn = calloc(1, sizeof *turn);
        if (!turn) {
            free(line); chat_log_truncate(&cs.log, turn_start_idx); xellm_ckpt_free(turn_ck);
            fprintf(stderr, "out of memory\n");
            break;
        }
        turn->ev_pipe[0] = turn->ev_pipe[1] = -1;
        if (cfg->make_nonblock_pipe && cfg->make_nonblock_pipe(turn->ev_pipe) != 0) {
            free(turn); free(line); chat_log_truncate(&cs.log, turn_start_idx); xellm_ckpt_free(turn_ck);
            fprintf(stderr, "error: pipe allocation failed\n");
            break;
        }
        chat_ev_q_init(&turn->evq, turn->ev_pipe[1]);
        turn->n_staged_copy = n_staged;
        turn->turn_start_idx = turn_start_idx;

        chat_ui_turn_state ui;
        memset(&ui, 0, sizeof ui);
        ui.state = &cs; ui.fmt = &fmt; ui.tty = tty; ui.raw = raw; ui.think = think; ui.ctx = ctx;
        ui.turn_block0 = cs.log.n_blocks; ui.footer.type = FOOTER_PP; ui.ui_ctx_pos = xellm_session_pos(s);
        cs.renderer.streamer.out = stdout; cs.renderer.streamer.tty = tty; cs.renderer.streamer.raw = raw;
        cs.renderer.streamer.disp_mode = cs.renderer.mode; cs.renderer.streamer.cols = cs.renderer.cols;
        cs.renderer.streamer.is_light = cs.renderer.is_light; cs.renderer.streamer.sync_output = cs.renderer.sync_output;

        if (tty) { fputs("\r\n\033[A\r", stdout); fflush(stdout); chat_term_enter_raw(); }

        turn->wargs.model = m; turn->wargs.session = s; turn->wargs.tok = tk; turn->wargs.vision = vis;
        turn->wargs.sampler = &sp; turn->wargs.logits = lg;
        turn->wargs.spec_logits = spec_lg; turn->wargs.conv_snaps = conv_snaps; turn->wargs.conv_bytes = conv_bytes;
        turn->wargs.state = &cs; turn->wargs.fmt = &fmt; turn->wargs.ctx = ctx;
        turn->wargs.think = think; turn->wargs.think_budget = think_cfg.budget;
        turn->wargs.ink_effort_update[0] = 0;
        if (fmt.style == XELLM_CHAT_INKLING2) {
            snprintf(turn->wargs.ink_effort_before, sizeof turn->wargs.ink_effort_before, "%s", cs.active_ink_effort_val);
            snprintf(turn->wargs.ink_effort_target, sizeof turn->wargs.ink_effort_target, "%s", think_cfg.effort_val);
            if (strcmp(think_cfg.effort_val, cs.active_ink_effort_val) != 0)
                snprintf(turn->wargs.ink_effort_update, sizeof turn->wargs.ink_effort_update,
                         "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", think_cfg.effort_val);
        } else {
            turn->wargs.ink_effort_before[0] = 0; turn->wargs.ink_effort_target[0] = 0;
        }
        turn->wargs.tty = tty; turn->wargs.has_tools = has_tools;
        turn->wargs.tools_ctx = (xellm_tools_ctx){ tools_flags, mt, NULL };
        turn->wargs.tc_start_tok = tc_start_tok; turn->wargs.tc_end_tok = tc_end_tok; turn->wargs.tc_yield_tok = tc_yield_tok;
        turn->wargs.ngram_on = cs.ngram; turn->wargs.mtp_on = cs.mtp; turn->wargs.dspark_on = cs.dspark;
        turn->wargs.ngram = ngram; turn->wargs.max_draft = max_draft; turn->wargs.max_mtp = max_mtp;
        turn->wargs.mtp_p_min = cfg->mtp_p_min >= 0.0f ? cfg->mtp_p_min : xellm_mtp_auto_p_min(max_mtp);
        turn->wargs.line = line; turn->wargs.staged_imgs = staged_imgs; turn->wargs.n_staged = &turn->n_staged_copy;
        turn->wargs.turn_ckpt = turn_ck; turn->wargs.memtree_max_ctx = cfg->memtree_max_ctx;
        turn->wargs.forced_rewind_active = 0; turn->wargs.deferred_user_prompt = 0;
        turn->wargs.pre_turn_sampler = sp; turn->wargs.pre_turn_hist_len = cs.tok_hist_len;
        turn->wargs.memtree = mt; turn->wargs.pre_turn_mt_node = mt ? memtree_cur_node(mt) : -1;
        turn->wargs.abort_flag = &turn->abort_flag; turn->wargs.ev_queue = &turn->evq;
        turn->wargs.mem_watch = cs.mem_watch_on ? &cs.mem_watch : NULL;

        int thr_err = pthread_create(&turn->thr, NULL, chat_worker_fn, &turn->wargs);
        if (thr_err != 0) {
            if (tty) chat_term_restore();
            chat_ev_q_destroy(&turn->evq);
            close(turn->ev_pipe[0]); close(turn->ev_pipe[1]);
            free(turn); free(line); chat_log_truncate(&cs.log, turn_start_idx); xellm_ckpt_free(turn_ck);
            fprintf(stderr, "error: pthread_create failed (%d)\n", thr_err);
            break;
        }

        int ui_aggressive_abort = 0;
        chat_poll_turn(turn, &ui, &cs, cfg, tty, raw, turn_start_idx, &last_aggressive_abort_t, &ui_aggressive_abort);
        if (ui_aggressive_abort && tty) {
            chat_term_restore();
            pending_turn = turn;
            cs.renderer.conv_lines = line_tracker_phys_rows(&cs.renderer.lines, term_cols);
            continue;
        }
        pthread_join(turn->thr, NULL);
        xellm_session_set_abort(s, (const volatile sig_atomic_t *)cfg->stop_flag);
        chat_ev_q_destroy(&turn->evq);
        close(turn->ev_pipe[0]); close(turn->ev_pipe[1]);
        n_staged = turn->n_staged_copy;
        chat_turn_worker_args wargs = turn->wargs;
        free(turn);
        if (tty) chat_term_restore();

        int frc = chat_finish_turn(&wargs, &ui, &cs, tty, raw, ctx, turn_start_idx,
                                   lines_count_pre, conv_lines_pre, term_cols, mt,
                                   &history, &n_hist, &cap_hist);
        if (frc < 0) break;
    }

    join_pending_turn(&pending_turn, s, &cs, &n_staged, &history, &n_hist, &cap_hist, 0);
    if (cs.mem_watch_on) memw_free(&cs.mem_watch);
    chat_log_free(&cs.log);
    line_tracker_free(&cs.renderer.lines);
    g_chat_ctx = NULL;
    g_chat_cfg = NULL;
    if (cfg->sig_pipe && cfg->sig_pipe[0] >= 0) { close(cfg->sig_pipe[0]); cfg->sig_pipe[0] = -1; }
    if (cfg->sig_pipe && cfg->sig_pipe[1] >= 0) { close(cfg->sig_pipe[1]); cfg->sig_pipe[1] = -1; }

    if (hist_path[0]) {
        write_history(hist_path);
        history_truncate_file(hist_path, 1000);
    }
    while (n_hist > 0) xellm_ckpt_free(history[--n_hist].ck);
    free(history);
    if (mt) memtree_free(mt);
    xellm_ckpt_free(pre_effort_ckpt);
    xellm_ckpt_free(base_ckpt);
    if (tty) {
        fprintf(stderr, "\033]0;\007");
        chat_print_resume(cfg, &cs);
    }
    clear_staged_images(staged_imgs, &n_staged);
    xellm_vision_close(vis);
    free(spec_lg); free(conv_snaps); free(cs.tok_hist);
    xellm_kv_cache_close(cs.kv_cache);
    free(lg); xellm_tok_free(tk); xellm_session_free(s); xellm_dspark_free(dspark_m); xellm_engine_free(e);
    return 0;
}
