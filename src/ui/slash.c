#define _GNU_SOURCE
#include "chat_int.h"
#include "terminal_image.h"
#include <readline/readline.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static int slash_parse_bool(const char *v) {
    if (!v) return 1;
    if (!strcmp(v, "1") || !strcasecmp(v, "true") || !strcasecmp(v, "yes") || !strcasecmp(v, "on")) return 1;
    if (!strcmp(v, "0") || !strcasecmp(v, "false") || !strcasecmp(v, "no") || !strcasecmp(v, "off")) return 0;
    return atoi(v) != 0;
}

int slash_vis_ok(slash_visibility v, int is_ink, int has_dspark, int has_mtp,
                 int tools_flags, int has_vision) {
    switch (v) {
        case SLASH_VIS_INK:     return is_ink;
        case SLASH_VIS_NON_INK: return !is_ink;
        case SLASH_VIS_DSPARK:  return has_dspark;
        case SLASH_VIS_MTP:     return has_mtp;
        case SLASH_VIS_SPEC:    return has_dspark || has_mtp;
        case SLASH_VIS_WRITE:   return (tools_flags & XELLM_TOOLS_WRITE) != 0;
        case SLASH_VIS_MEMTREE: return (tools_flags & XELLM_TOOLS_MEMTREE) != 0;
        case SLASH_VIS_VISION:  return has_vision;
        default:                return 1;
    }
}

void cmd_print_row(const char *sig, const char *desc, const char *shortcut) {
    int sig_w = utf8_visible_cols(sig, (int)strlen(sig));
    int sig_pad = 17 - sig_w;
    if (sig_pad < 2) sig_pad = 2;
    if (shortcut && shortcut[0]) {
        int dw = utf8_visible_cols(desc, (int)strlen(desc));
        int dpad = 47 - dw;
        if (dpad < 2) dpad = 2;
        fprintf(stdout, "  %s%*s%s%*s\033[2m%s\033[0m\n", sig, sig_pad, "", desc, dpad, "", shortcut);
    } else {
        fprintf(stdout, "  %s%*s%s\n", sig, sig_pad, "", desc);
    }
}

void chat_sync_spec_windows(const xellm_model *m, const xellm_session *s, const xellm_chat_cfg *cfg,
                            chat_state *cs, int *max_mtp_out, int *ngram_out,
                            int *max_draft_out, int *max_verify_out) {
    int max_mtp = cs->dspark ? (cfg->dspark_draft > 0 ? cfg->dspark_draft : xellm_dspark_default_draft(s))
                             : (cs->mtp ? (cfg->mtp_draft > 0 ? cfg->mtp_draft : xellm_mtp_default_draft(m)) : 0);
    if (cs->dspark && cs->mtp) {
        int md = cfg->mtp_draft > 0 ? cfg->mtp_draft : xellm_mtp_default_draft(m);
        if (md > max_mtp) max_mtp = md;
    }
    if (max_mtp > 15) max_mtp = 15;
    int ngram = 0, max_draft = 0;
    xellm_resolve_spec_windows(max_mtp, cfg->ngram_n, cfg->ngram_draft, &ngram, &max_draft);
    int max_verify = max_draft > max_mtp ? max_draft : max_mtp;
    float pmin = cfg->mtp_p_min >= 0.0f ? cfg->mtp_p_min : xellm_mtp_auto_p_min(max_mtp);
    cs->renderer.ngram_n = ngram;
    cs->renderer.ngram_draft = max_draft;
    cs->renderer.mtp_draft = max_mtp;
    cs->renderer.mtp_p_min = pmin;
    *max_mtp_out = max_mtp;
    *ngram_out = ngram;
    *max_draft_out = max_draft;
    *max_verify_out = max_verify;
}

static void chat_toggle_spec_cmd(const char *cmd, const char *arg,
                                 xellm_model *m, xellm_session *s, const xellm_chat_cfg *cfg,
                                 xellm_dspark_model **dspark_m, chat_state *cs,
                                 int has_dspark_avail, int has_mtp_avail,
                                 int *max_mtp, int *ngram, int *max_draft, int *max_verify,
                                 int V, float **spec_lg, float **conv_snaps,
                                 size_t *conv_bytes, int *spec_alloc_slots, int tty) {
    if (arg) {
        while (*arg == ' ') arg++;
        if (!*arg) arg = NULL;
    }
    char msg[128] = { 0 };

    if (!strcmp(cmd, "/spec")) {
        int val = arg ? slash_parse_bool(arg) : !(cs->ngram || cs->mtp || cs->dspark);
        cs->ngram = cs->renderer.ngram = val;
        if (val) {
            if (has_dspark_avail && cfg->init_dspark) {
                int req = 1;
                if (cfg->init_dspark(m, s, cfg->host_ctx, dspark_m, &req, 0) >= 0) cs->dspark = cs->renderer.dspark = req;
            }
            if (!cs->dspark && has_mtp_avail && cfg->init_mtp) {
                int req = 1;
                if (cfg->init_mtp(m, s, cfg->host_ctx, &req, 0) >= 0) cs->mtp = cs->renderer.mtp = req;
            }
        } else {
            cs->dspark = cs->renderer.dspark = 0;
            if (cs->mtp) xellm_session_set_mtp(s, 0);
            cs->mtp = cs->renderer.mtp = 0;
        }
        chat_sync_spec_windows(m, s, cfg, cs, max_mtp, ngram, max_draft, max_verify);
        if (val && cfg->ensure_spec_bufs) cfg->ensure_spec_bufs(s, V, *max_verify + 1, spec_lg, conv_snaps, conv_bytes, spec_alloc_slots);
        if (has_dspark_avail && (cs->dspark || !has_mtp_avail))
            snprintf(msg, sizeof msg, "[speculative decoding: ngram %s, dspark %s]", cs->ngram ? "on" : "off", cs->dspark ? "on" : "off");
        else if (has_mtp_avail)
            snprintf(msg, sizeof msg, "[speculative decoding: ngram %s, mtp %s]", cs->ngram ? "on" : "off", cs->mtp ? "on" : "off");
        else
            snprintf(msg, sizeof msg, "[ngram speculative decoding %s]", cs->ngram ? "on" : "off");
    } else if (!strcmp(cmd, "/ngram")) {
        int val = arg ? slash_parse_bool(arg) : !cs->ngram;
        cs->ngram = cs->renderer.ngram = val;
        chat_sync_spec_windows(m, s, cfg, cs, max_mtp, ngram, max_draft, max_verify);
        if (cs->ngram && cfg->ensure_spec_bufs) cfg->ensure_spec_bufs(s, V, *max_verify + 1, spec_lg, conv_snaps, conv_bytes, spec_alloc_slots);
        snprintf(msg, sizeof msg, "[ngram speculative decoding %s]", cs->ngram ? "on" : "off");
    } else if (!strcmp(cmd, "/mtp")) {
        int val = arg ? slash_parse_bool(arg) : !cs->mtp;
        if (!has_mtp_avail) {
            snprintf(msg, sizeof msg, "[MTP is not available for this model (no embedded NextN or companion mtp-*.gguf)]");
        } else {
            if (val && cfg->init_mtp) {
                int req = 1;
                cfg->init_mtp(m, s, cfg->host_ctx, &req, 1);
                cs->mtp = cs->renderer.mtp = req;
            } else {
                xellm_session_set_mtp(s, 0);
                cs->mtp = cs->renderer.mtp = 0;
            }
            chat_sync_spec_windows(m, s, cfg, cs, max_mtp, ngram, max_draft, max_verify);
            if (cs->mtp && cfg->ensure_spec_bufs) cfg->ensure_spec_bufs(s, V, *max_verify + 1, spec_lg, conv_snaps, conv_bytes, spec_alloc_slots);
            snprintf(msg, sizeof msg, "[MTP speculative decoding %s]", cs->mtp ? "on" : "off");
        }
    } else if (!strcmp(cmd, "/dspark")) {
        int val = arg ? slash_parse_bool(arg) : !cs->dspark;
        if (!has_dspark_avail) {
            snprintf(msg, sizeof msg, "[DSpark is not available for this model (no companion dspark-*.gguf)]");
        } else {
            if (val && cfg->init_dspark) {
                int req = 1;
                if (cfg->init_dspark(m, s, cfg->host_ctx, dspark_m, &req, 1) >= 0) cs->dspark = cs->renderer.dspark = req;
            } else {
                cs->dspark = cs->renderer.dspark = 0;
            }
            chat_sync_spec_windows(m, s, cfg, cs, max_mtp, ngram, max_draft, max_verify);
            if (cs->dspark && cfg->ensure_spec_bufs) cfg->ensure_spec_bufs(s, V, *max_verify + 1, spec_lg, conv_snaps, conv_bytes, spec_alloc_slots);
            snprintf(msg, sizeof msg, "[DSpark speculative decoding %s]", cs->dspark ? "on" : "off");
        }
    }
    if (tty) {
        if (!cs->renderer.raw) chat_renderer_redraw(cs, NULL);
        if (msg[0]) chat_emit_notice(cs, msg, 0, 1);
    }
}

static int slash_quit(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)arg; (void)raw_line;
    join_pending_turn(ctx->pending_turn, ctx->session, ctx->state, ctx->n_staged, ctx->history, ctx->n_hist, ctx->cap_hist, 0);
    return 0;
}

static int slash_display(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)raw_line;
    if (!*arg || !strcmp(arg, "next") || !strcmp(arg, "cycle")) {
        ctx->state->renderer.mode = (ctx->state->renderer.mode + 1) % DISPLAY_MODE_COUNT;
    } else if (display_mode_parse(arg, &ctx->state->renderer.mode) != 0) {
        if (ctx->tty) {
            char ebuf[160];
            snprintf(ebuf, sizeof ebuf, "[unknown display mode '%s'; use compact, standard, or full]", arg);
            chat_emit_notice(ctx->state, ebuf, 0, 1);
        }
        return 1;
    }
    ctx->state->renderer.show_mode_msg = 1;
    chat_renderer_redraw(ctx->state, NULL);
    return 1;
}

static int slash_theme(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    log_add_user(&ctx->state->log, raw_line);
    if (!*arg) {
        int probed = streamer_refresh_light_theme();
        if (ctx->state->renderer.theme_override < 0 && probed != ctx->state->renderer.is_light) ctx->state->renderer.is_light = probed;
        else { ctx->state->renderer.is_light = !ctx->state->renderer.is_light; ctx->state->renderer.theme_override = ctx->state->renderer.is_light; }
    } else if (!strcmp(arg, "light") || !strcmp(arg, "dark")) {
        ctx->state->renderer.theme_override = ctx->state->renderer.is_light = (arg[0] == 'l');
    } else if (!strcmp(arg, "auto")) {
        ctx->state->renderer.theme_override = -1;
        ctx->state->renderer.is_light = streamer_refresh_light_theme();
    } else {
        if (ctx->tty) {
            char ebuf[160];
            snprintf(ebuf, sizeof ebuf, "[unknown theme '%s'; use light, dark, or auto]", arg);
            chat_emit_notice(ctx->state, ebuf, 0, 1);
        }
        return 1;
    }
    ctx->state->renderer.streamer.is_light = ctx->state->renderer.is_light;
    ctx->state->renderer.show_theme_msg = 1;
    chat_renderer_redraw(ctx->state, NULL);
    return 1;
}

static int slash_lines(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)arg; (void)raw_line;
    if (ctx->tty) {
        char lbuf[96];
        snprintf(lbuf, sizeof lbuf, "[conversation lines: %d]", ctx->state->renderer.conv_lines);
        chat_emit_notice(ctx->state, lbuf, 0, 1);
    }
    return 1;
}

static int slash_reset(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)arg; (void)raw_line;
    join_pending_turn(ctx->pending_turn, ctx->session, ctx->state, ctx->n_staged, ctx->history, ctx->n_hist, ctx->cap_hist, 0);
    int vfs_disc = tools_vfs_count();
    if (vfs_disc > 0) tools_vfs_discard();
    clear_staged_images(ctx->staged_imgs, ctx->n_staged);
    while (*ctx->n_hist > 0) xellm_ckpt_free((*ctx->history)[--(*ctx->n_hist)].ck);
    chat_log_clear(&ctx->state->log);
    if (ctx->fmt->style == XELLM_CHAT_INKLING2 && ctx->pre_effort_ckpt &&
        strcmp(ctx->think_cfg->effort_val, ctx->base_effort_val) != 0) {
        ctx->state->tok_hist_len = ctx->pre_effort_hist_len;
        xellm_ckpt_restore(ctx->session, ctx->pre_effort_ckpt);
        *ctx->sampler = *ctx->pre_effort_sampler;
        int32_t *eff_ids = NULL;
        int n_eff = 0, cap_eff = 0;
        append_encoded_text(ctx->tok, "<|message_system|><|content_text|>Thinking effort level: ", &eff_ids, &n_eff, &cap_eff);
        append_encoded_text(ctx->tok, ctx->think_cfg->effort_val, &eff_ids, &n_eff, &cap_eff);
        append_encoded_text(ctx->tok, "<|end_message|>", &eff_ids, &n_eff, &cap_eff);
        if (n_eff > 0 && eff_ids) {
            xellm_sampler_accept_many(ctx->sampler, eff_ids, n_eff);
            chat_push_tokens(ctx->state, eff_ids, n_eff);
            xellm_forward(ctx->session, eff_ids, n_eff, NULL);
        }
        free(eff_ids);
        xellm_ckpt_free(*ctx->base_ckpt);
        *ctx->base_ckpt = xellm_ckpt_save(ctx->session);
        *ctx->base_sampler = *ctx->sampler;
        *ctx->base_hist_len = ctx->state->tok_hist_len;
        snprintf(ctx->base_effort_val, ctx->base_effort_cap, "%s", ctx->think_cfg->effort_val);
    } else {
        ctx->state->tok_hist_len = *ctx->base_hist_len;
        xellm_ckpt_restore(ctx->session, *ctx->base_ckpt);
        *ctx->sampler = *ctx->base_sampler;
    }
    if (ctx->fmt->style == XELLM_CHAT_INKLING2) {
        snprintf(ctx->state->active_ink_effort_val, sizeof ctx->state->active_ink_effort_val, "%s", ctx->base_effort_val);
    }
    if (ctx->memtree) {
        memtree_reset(ctx->memtree);
        memtree_attach_ckpt(ctx->memtree, 0, xellm_ckpt_save(ctx->session), ctx->sampler, ctx->state->tok_hist_len, xellm_session_pos(ctx->session), 1);
    }
    if (ctx->tty) {
        ctx->state->renderer.show_mode_msg = 0;
        chat_renderer_redraw(ctx->state, NULL);
        if (vfs_disc > 0) {
            char dbuf[96];
            snprintf(dbuf, sizeof dbuf, "[discarded %d pending write%s]", vfs_disc, vfs_disc == 1 ? "" : "s");
            chat_emit_notice(ctx->state, dbuf, 1, 0);
        }
        char rbuf[96];
        snprintf(rbuf, sizeof rbuf, "[reset to pos %d]", xellm_session_pos(ctx->session));
        chat_emit_notice(ctx->state, rbuf, 0, 1);
    } else {
        ctx->state->renderer.conv_lines = 0;
    }
    return 1;
}

static int slash_approve(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)arg;
    log_add_user(&ctx->state->log, raw_line);
    if (tools_vfs_count() == 0) {
        if (ctx->tty) chat_emit_notice(ctx->state, "[no pending writes]", 1, 1);
    } else {
        char abuf[8192];
        int rc = tools_vfs_apply_pretty(ctx->tty, abuf, sizeof abuf);
        if (ctx->tty) {
            size_t alen = strlen(abuf);
            if (alen > 0 && abuf[alen - 1] == '\n') abuf[alen - 1] = '\0';
            chat_emit_notice(ctx->state, abuf, 0, 1);
            ctx->state->renderer.conv_lines = line_tracker_phys_rows(&ctx->state->renderer.lines, ctx->term_cols);
        }
        (void)rc;
    }
    return 1;
}

static int slash_diff(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)arg;
    log_add_user(&ctx->state->log, raw_line);
    if (tools_vfs_count() == 0) {
        if (ctx->tty) chat_emit_notice(ctx->state, "[no pending writes]", 1, 1);
    } else if (ctx->tty) {
        tools_vfs_diff_item *items = NULL;
        int n_items = 0;
        if (tools_vfs_snapshot_diff(&items, &n_items) > 0 && items) {
            chat_render_diff_block(stderr, ctx->state->renderer.is_light, ctx->term_cols, items, n_items, &ctx->state->renderer.lines);
            log_add_diff(&ctx->state->log, items, n_items);
            ctx->state->renderer.conv_lines = line_tracker_phys_rows(&ctx->state->renderer.lines, ctx->term_cols);
        }
    }
    return 1;
}

static int slash_discard(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)arg;
    log_add_user(&ctx->state->log, raw_line);
    int cnt = tools_vfs_count();
    if (cnt == 0) {
        if (ctx->tty) chat_emit_notice(ctx->state, "[no pending writes]", 1, 1);
    } else {
        tools_vfs_discard();
        if (ctx->tty) {
            char dbuf[96];
            snprintf(dbuf, sizeof dbuf, "\xe2\x9c\x95 discarded %d pending write%s", cnt, cnt == 1 ? "" : "s");
            chat_emit_notice(ctx->state, dbuf, 1, 1);
            ctx->state->renderer.conv_lines = line_tracker_phys_rows(&ctx->state->renderer.lines, ctx->term_cols);
        }
    }
    return 1;
}

static int slash_undo(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)arg; (void)raw_line;
    join_pending_turn(ctx->pending_turn, ctx->session, ctx->state, ctx->n_staged, ctx->history, ctx->n_hist, ctx->cap_hist, 1);
    if (*ctx->n_hist > 0) {
        (*ctx->n_hist)--;
        int idx = *ctx->n_hist;
        xellm_ckpt *ck = (*ctx->history)[idx].ck;
        if (ctx->state->log.n_turns > 0) {
            chat_log_truncate(&ctx->state->log, ctx->state->log.turn_starts[--ctx->state->log.n_turns]);
        }
        ctx->state->tok_hist_len = (*ctx->history)[idx].tok_hist_len;
        if (ctx->fmt->style == XELLM_CHAT_INKLING2 && (*ctx->history)[idx].ink_effort_val[0]) {
            snprintf(ctx->state->active_ink_effort_val, sizeof ctx->state->active_ink_effort_val,
                     "%s", (*ctx->history)[idx].ink_effort_val);
        }
        xellm_ckpt_restore(ctx->session, ck);
        xellm_ckpt_free(ck);
        xellm_sampler_reset(ctx->sampler);
        if (ctx->memtree && (*ctx->history)[idx].mt_node >= 0) {
            memtree_undo_to_node(ctx->memtree, (*ctx->history)[idx].mt_node);
        }
        if (ctx->tty) {
            ctx->state->renderer.show_mode_msg = 0;
            chat_renderer_redraw(ctx->state, NULL);
            char ubuf[96];
            snprintf(ubuf, sizeof ubuf, "[rewound to pos %d | lines %d]", xellm_session_pos(ctx->session), ctx->state->renderer.conv_lines);
            chat_emit_notice(ctx->state, ubuf, 0, 1);
        }
    } else if (ctx->tty) {
        chat_emit_notice(ctx->state, "[nothing to undo]", 0, 1);
    }
    return 1;
}

static int slash_think(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)raw_line;
    char tbuf[256] = { 0 };
    if (!*arg) {
        xellm_think_format_status(ctx->think_cfg, ctx->fmt->style, tbuf, sizeof tbuf);
    } else {
        xellm_think_cfg next_cfg = *ctx->think_cfg;
        if (xellm_think_parse_arg(&next_cfg, ctx->fmt->style, arg, tbuf, sizeof tbuf) == 0) {
            *ctx->think_cfg = next_cfg;
            *ctx->think = ctx->think_cfg->enabled;
            ctx->state->renderer.think = *ctx->think;
            ctx->state->renderer.think_cfg = *ctx->think_cfg;
            if (ctx->fmt->style == XELLM_CHAT_QWEN4 &&
                strcmp(ctx->think_cfg->effort_val, ctx->active_qwen4_effort) != 0) {
                join_pending_turn(ctx->pending_turn, ctx->session, ctx->state, ctx->n_staged, ctx->history, ctx->n_hist, ctx->cap_hist, 1);
                qwen4_rebuild_effort_kv(ctx->session, ctx->tok, ctx->fmt, ctx->state, ctx->sampler,
                                        ctx->base_ckpt, ctx->base_sampler, ctx->base_hist_len,
                                        ctx->memtree, ctx->think_cfg->effort_val, ctx->bos, ctx->has_tools,
                                        ctx->tools_flags, ctx->cfg->memtree_mode, ctx->cfg->system);
                snprintf(ctx->active_qwen4_effort, ctx->active_qwen4_cap, "%s", ctx->think_cfg->effort_val);
            }
        }
    }
    if (ctx->tty && *tbuf) chat_emit_notice(ctx->state, tbuf, 0, 1);
    return 1;
}

static int slash_raw(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)raw_line;
    *ctx->raw = *arg ? slash_parse_bool(arg) : !*ctx->raw;
    ctx->state->renderer.raw = ctx->state->renderer.streamer.raw = *ctx->raw;
    if (ctx->tty) {
        char rbuf[64];
        snprintf(rbuf, sizeof rbuf, "[raw output %s]", *ctx->raw ? "on" : "off");
        chat_emit_notice(ctx->state, rbuf, 0, 1);
    }
    return 1;
}

static int slash_spec_toggle(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    char cmd[16];
    const char *sp = strchr(raw_line, ' ');
    size_t clen = sp ? (size_t)(sp - raw_line) : strlen(raw_line);
    if (clen >= sizeof cmd) clen = sizeof cmd - 1;
    memcpy(cmd, raw_line, clen);
    cmd[clen] = '\0';
    join_pending_turn(ctx->pending_turn, ctx->session, ctx->state, ctx->n_staged, ctx->history, ctx->n_hist, ctx->cap_hist, 1);
    chat_toggle_spec_cmd(cmd, (arg && *arg) ? arg : NULL, ctx->model, ctx->session, ctx->cfg, ctx->dspark_model, ctx->state,
                         ctx->has_dspark_avail, ctx->has_mtp_avail,
                         ctx->max_mtp, ctx->ngram, ctx->max_draft, ctx->max_verify,
                         ctx->vocab_size, ctx->spec_logits, ctx->conv_snaps, ctx->conv_bytes, ctx->spec_alloc_slots, ctx->tty);
    return 1;
}

static int slash_image(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)raw_line;
    join_pending_turn(ctx->pending_turn, ctx->session, ctx->state, ctx->n_staged, ctx->history, ctx->n_hist, ctx->cap_hist, 1);
    char ibuf[1280] = { 0 };
    xellm_image preview = { 0 };
    int show_preview = 0;
    if (!*arg || !strcmp(arg, "list")) {
        if (!ctx->vision) snprintf(ibuf, sizeof ibuf, "[this model does not support images (no mmproj loaded)]");
        else if (*ctx->n_staged == 0) snprintf(ibuf, sizeof ibuf, "[no images staged; usage: /image <path|clipboard>]");
        else snprintf(ibuf, sizeof ibuf, "[%d staged image(s); use /image clear to remove]", *ctx->n_staged);
    } else if (!strcmp(arg, "clear")) {
        clear_staged_images(ctx->staged_imgs, ctx->n_staged);
        snprintf(ibuf, sizeof ibuf, "[staged images cleared]");
    } else if (!strcmp(arg, "clipboard")) {
        if (stage_image_clipboard(ctx->vision, ctx->staged_imgs, ctx->n_staged, ibuf, sizeof ibuf, ctx->tty ? &preview : NULL) == 0)
            show_preview = ctx->tty;
    } else {
        if (stage_image_file(ctx->vision, arg, ctx->staged_imgs, ctx->n_staged, ibuf, sizeof ibuf, ctx->tty ? &preview : NULL) == 0)
            show_preview = ctx->tty;
    }
    if (ctx->tty && *ibuf) {
        chat_emit_notice(ctx->state, ibuf, 0, 1);
        if (show_preview) {
            int img_rows = xellm_terminal_image(stderr, preview.rgb, preview.width,
                                              preview.height, preview.width * 3, 10, 1);
            for (int r = 0; r < img_rows; r++) line_tracker_push(&ctx->state->renderer.lines, 1);
        }
        ctx->state->renderer.conv_lines = line_tracker_phys_rows(&ctx->state->renderer.lines, ctx->term_cols);
    }
    xellm_image_free(&preview);
    return 1;
}

static int slash_tree(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)arg; (void)raw_line;
    if (!ctx->memtree) {
        const char *msg = "[memtree not enabled; launch with --tools memtree]";
        if (ctx->tty) chat_emit_notice(ctx->state, msg, 1, 1);
        else { fprintf(stdout, "%s\n", msg); fflush(stdout); }
        return 1;
    }
    char *tbuf = malloc(16384);
    if (tbuf) {
        memtree_render_tree_pretty(ctx->memtree, ctx->tty, tbuf, 16384);
        size_t tlen = strlen(tbuf);
        if (tlen > 0 && tbuf[tlen - 1] == '\n') tbuf[tlen - 1] = '\0';
        if (ctx->tty) chat_emit_notice(ctx->state, tbuf, 0, 1);
        else { fprintf(stdout, "%s\n", tbuf); fflush(stdout); }
        free(tbuf);
    }
    return 1;
}

static int slash_help(chat_repl_ctx *ctx, const char *arg, const char *raw_line) {
    (void)arg; (void)raw_line;
    if (!ctx->tty) return 1;
    const char *think_help =
        (ctx->fmt->style == XELLM_CHAT_INKLING2)
            ? "  /think [level]     Show/set effort (off|minimal|low|medium|high|xhigh|max|0%..100%)\n"
        : (ctx->fmt->style == XELLM_CHAT_QWEN4)
            ? "  /think [level]     Show/set effort (off|low|high|xhigh|N)\n"
            : "  /think [off|on|N]  Show/set max thinking token budget\n";
    char hmsg[1536];
    int hpos = snprintf(hmsg, sizeof hmsg, "REPL Commands:\n");
    size_t n_cmds = 0;
    const slash_command *cmds = chat_slash_cmds(&n_cmds);
    int is_ink = (ctx->fmt->style == XELLM_CHAT_INKLING2);
    for (size_t i = 0; i < n_cmds; i++) {
        if (!cmds[i].help) continue;
        if (!slash_vis_ok(cmds[i].vis, is_ink, ctx->has_dspark_avail, ctx->has_mtp_avail,
                          ctx->tools_flags, ctx->vision != NULL)) continue;
        hpos += snprintf(hmsg + hpos, sizeof hmsg - (size_t)hpos, "%s",
                         cmds[i].handler == slash_think ? think_help : cmds[i].help);
    }
    chat_emit_notice(ctx->state, hmsg, 0, 1);
    return 1;
}

static const slash_command g_slash_cmds[] = {
    { "/reset",   "/clear",   "  /reset, /clear     Clear conversation history back to system prompt\n",
      "/reset", "Clear chat back to system prompt", NULL, SLASH_VIS_ALL, 0, slash_reset },
    { "/undo",    NULL,       "  /undo              Rewind last turn (exact conv + KV checkpoint restore)\n",
      "/undo", "Rewind last turn (exact KV + conv restore)", NULL, SLASH_VIS_ALL, 0, slash_undo },
    { "/display", NULL,       "  /display [mode]    Set/cycle display mode (compact, standard, full) [Ctrl-O]\n",
      "/display [mode]", "Cycle or set view (compact|standard|full)", "[Ctrl-O]", SLASH_VIS_ALL, 0, slash_display },
    { "/theme",   NULL,       "  /theme [mode]      Set or toggle theme (light, dark, auto)\n",
      NULL, NULL, NULL, SLASH_VIS_ALL, 0, slash_theme },
    { "/lines",   NULL,       "  /lines             Show line count of rendered conversation\n",
      NULL, NULL, NULL, SLASH_VIS_ALL, 0, slash_lines },
    { "/think",   NULL,       "think",
      "/think [level]", "Show/set effort (off|minimal|low|medium|high|xhigh|max)", NULL, SLASH_VIS_INK, 0, slash_think },
    { "/dspark",  NULL,       "  /dspark [on|off]   Toggle DSpark speculative decoding\n",
      "/dspark [on|off]", "Toggle DSpark speculative decoding", NULL, SLASH_VIS_DSPARK, 0, slash_spec_toggle },
    { "/mtp",     NULL,       "  /mtp [on|off]      Toggle Multi-Token Prediction speculative decoding\n",
      "/mtp [on|off]", "Toggle Multi-Token Prediction speculation", NULL, SLASH_VIS_MTP, 0, slash_spec_toggle },
    { "/spec",    NULL,       "  /spec [on|off]     Toggle all speculative decoding (/dspark or /mtp, and /ngram)\n",
      "/spec [on|off]", "Toggle all speculative decoding", NULL, SLASH_VIS_SPEC, 0, slash_spec_toggle },
    { "/ngram",   NULL,       "  /ngram [on|off]    Toggle prompt-lookup n-gram speculative decoding\n",
      "/ngram [on|off]", "Toggle prompt-lookup n-gram speculation", NULL, SLASH_VIS_ALL, 0, slash_spec_toggle },
    { "/raw",     NULL,       "  /raw [on|off]      Toggle raw tool calling / thinking output\n",
      "/raw", "Toggle raw token output", NULL, SLASH_VIS_ALL, 0, slash_raw },
    { "/approve", "/ok",      "  /approve, /ok      Apply pending VFS writes to disk\n",
      "/approve · /ok", "Apply pending VFS writes to disk (/diff, /discard)", NULL, SLASH_VIS_WRITE, 0, slash_approve },
    { "/diff",    NULL,       "  /diff              Preview pending VFS changes vs disk\n",
      NULL, NULL, NULL, SLASH_VIS_WRITE, 0, slash_diff },
    { "/discard", NULL,       "  /discard           Discard pending VFS writes without modifying disk\n",
      NULL, NULL, NULL, SLASH_VIS_WRITE, 0, slash_discard },
    { "/tree",    NULL,       "  /tree              Show conversation memory tree\n",
      "/tree", "Show conversation memory tree", NULL, SLASH_VIS_MEMTREE, 0, slash_tree },
    { "/image",   NULL,       "  /image <arg>       Stage image(s) (path|clipboard|list|clear) [Ctrl-V]\n",
      "/image <arg>", "Stage image (path|clipboard|list|clear)", "[Ctrl-V]", SLASH_VIS_VISION, 0, slash_image },
    { "/help",    NULL,       "  /help              Show REPL commands\n",
      "/help · /quit", "All commands · exit REPL", "[Ctrl-C]", SLASH_VIS_ALL, 0, slash_help },
    { "/exit",    "/quit",    "  /exit, /quit       Exit REPL (Ctrl+C interrupts current generation)",
      NULL, NULL, NULL, SLASH_VIS_ALL, 1, slash_quit },
};

const slash_command *chat_slash_cmds(size_t *n_out) {
    *n_out = sizeof g_slash_cmds / sizeof g_slash_cmds[0];
    return g_slash_cmds;
}

const slash_command *match_slash_cmd(const char *line, const char **arg_out) {
    if (line[0] != '/') return NULL;
    size_t n = sizeof g_slash_cmds / sizeof g_slash_cmds[0];
    for (size_t i = 0; i < n; i++) {
        const char *names[2] = { g_slash_cmds[i].name, g_slash_cmds[i].alias };
        for (int k = 0; k < 2 && names[k]; k++) {
            size_t len = strlen(names[k]);
            if (strncmp(line, names[k], len) == 0 && (line[len] == '\0' || line[len] == ' ')) {
                const char *arg = line + len;
                while (*arg == ' ') arg++;
                *arg_out = arg;
                return &g_slash_cmds[i];
            }
        }
    }
    return NULL;
}

int g_chat_has_vision = 0;
int g_chat_has_mtp = 0;
int g_chat_has_dspark = 0;
int g_chat_has_effort = 0;

static char *chat_cmd_generator(const char *text, int state) {
    static const char *cmds[] = {
        "/reset", "/undo", "/think", "/raw", "/display", "/theme", "/lines",
        "/spec", "/ngram", "/mtp", "/dspark", "/image", "/approve", "/ok", "/diff",
        "/discard", "/tree", "/quit", "/exit", "/help", "/clear", NULL
    };
    static int idx, len;
    if (!state) {
        idx = 0;
        len = (int)strlen(text);
    }
    const int tool_flags = tools_get_flags();
    while (cmds[idx]) {
        const char *name = cmds[idx++];
        if (!(tool_flags & XELLM_TOOLS_WRITE) &&
            (!strcmp(name, "/approve") || !strcmp(name, "/ok") || !strcmp(name, "/diff") ||
             !strcmp(name, "/discard"))) continue;
        if (!(tool_flags & XELLM_TOOLS_MEMTREE) && !strcmp(name, "/tree")) continue;
        if (!g_chat_has_vision && !strcmp(name, "/image")) continue;
        if (!g_chat_has_mtp && !strcmp(name, "/mtp")) continue;
        if (!g_chat_has_dspark && !strcmp(name, "/dspark")) continue;
        if (!g_chat_has_mtp && !g_chat_has_dspark && !strcmp(name, "/spec")) continue;
        if (strncmp(name, text, (size_t)len) == 0) {
            return strdup(name);
        }
    }
    return NULL;
}

static char *think_arg_generator(const char *text, int state) {
    static const char * const ink_effort_opts[] = {
        "off", "none", "minimal", "low", "medium", "high", "xhigh", "max", NULL
    };
    static const char * const q4_effort_opts[] = {
        "off", "low", "high", "xhigh", "on", "256", "512", "1024", NULL
    };
    static const char * const budget_opts[] = {
        "off", "on", "unlimited", "128", "256", "512", "1024", NULL
    };
    static int idx, len;
    const char * const *list = g_chat_has_effort == 1 ? ink_effort_opts :
                               g_chat_has_effort == 2 ? q4_effort_opts : budget_opts;
    if (!state) {
        idx = 0;
        len = (int)strlen(text);
    }
    while (list[idx]) {
        const char *name = list[idx++];
        if (strncmp(name, text, (size_t)len) == 0) {
            return strdup(name);
        }
    }
    return NULL;
}

static char *display_mode_generator(const char *text, int state) {
    static const char *modes[] = { "compact", "standard", "full", NULL };
    static int idx, len;
    if (!state) {
        idx = 0;
        len = (int)strlen(text);
    }
    while (modes[idx]) {
        const char *name = modes[idx++];
        if (strncmp(name, text, (size_t)len) == 0) {
            return strdup(name);
        }
    }
    return NULL;
}

static char *theme_arg_generator(const char *text, int state) {
    static const char *modes[] = { "light", "dark", "auto", NULL };
    static int idx, len;
    if (!state) {
        idx = 0;
        len = (int)strlen(text);
    }
    while (modes[idx]) {
        const char *name = modes[idx++];
        if (strncmp(name, text, (size_t)len) == 0) {
            return strdup(name);
        }
    }
    return NULL;
}

char **chat_completion(const char *text, int start, int end) {
    (void)end;
    if (start == 0 && text[0] == '/') {
        return rl_completion_matches(text, chat_cmd_generator);
    }
    if (start > 0 && rl_line_buffer && !strncmp(rl_line_buffer, "/display ", 9)) {
        return rl_completion_matches(text, display_mode_generator);
    }
    if (start > 0 && rl_line_buffer && !strncmp(rl_line_buffer, "/theme ", 7)) {
        return rl_completion_matches(text, theme_arg_generator);
    }
    if (start > 0 && rl_line_buffer && !strncmp(rl_line_buffer, "/think ", 7)) {
        return rl_completion_matches(text, think_arg_generator);
    }
    return NULL;
}
