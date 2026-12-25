#include "chat_base.h"
#include "gen_stream.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static const xellm_chat_fmt g_chat_fmt_table[] = {
    [XELLM_CHAT_CHATML] = {
        .style = XELLM_CHAT_CHATML,
        .turn_open_fmt = "<|im_start|>%s\n",
        .turn_close = "<|im_end|>\n",
        .asst_role = "assistant",
        .think_sys_marker = NULL,
        .think_open = "<think>",
        .think_close = "</think>",
        .tool_open = "<tool_call>",
        .tool_close = "</tool_call>",
        .tool_resp_yield = NULL,
    },
    [XELLM_CHAT_GEMMA4] = {
        .style = XELLM_CHAT_GEMMA4,
        .turn_open_fmt = "<|turn>%s\n",
        .turn_close = "<turn|>\n",
        .asst_role = "model",
        .think_sys_marker = "<|think|>\n",
        .think_open = "<|channel>thought\n",
        .think_close = "<channel|>",
        .tool_open = "<|tool_call>",
        .tool_close = "<tool_call|>",
        .tool_resp_yield = "<|tool_response>",
    },
    [XELLM_CHAT_QWEN35] = {
        .style = XELLM_CHAT_QWEN35,
        .turn_open_fmt = "<|im_start|>%s\n",
        .turn_close = "<|im_end|>\n",
        .asst_role = "assistant",
        .think_sys_marker = NULL,
        .think_open = "<think>",
        .think_close = "</think>",
        .tool_open = "<tool_call>",
        .tool_close = "</tool_call>",
        .tool_resp_yield = NULL,
    },
    [XELLM_CHAT_INKLING2] = {
        .style = XELLM_CHAT_INKLING2,
        .turn_open_fmt = "<|message_%s|><|content_text|>",
        .turn_close = "<|end_message|>",
        .asst_role = "model",
        .think_sys_marker = "Thinking effort level: 0.9",
        .think_open = "<|content_thinking|>",
        .think_close = "<|end_message|>",
        .tool_open = "<|content_invoke_tool_json|>",
        .tool_close = "<|end_message|>",
        .tool_resp_yield = NULL,
    },
    [XELLM_CHAT_QWEN4] = {
        .style = XELLM_CHAT_QWEN4,
        .turn_open_fmt = "<|im_start|>%s\n",
        .turn_close = "<|im_end|>\n",
        .asst_role = "assistant",
        .think_sys_marker = "Reasoning effort is set to high.",
        .think_open = "<think>",
        .think_close = "</think>",
        .tool_open = "<tool_call>",
        .tool_close = "</tool_call>",
        .tool_resp_yield = NULL,
    },
};

static const xellm_chat_img_fmt g_chat_img_fmt_table[] = {
    [XELLM_CHAT_CHATML] = {
        .img_open        = "<|vision_start|>",
        .img_close       = "<|vision_end|>",
        .img_placeholder = "<|image|>",
        .user_img_open   = NULL,
        .user_text_open  = NULL,
        .use_mrope       = 0,
    },
    [XELLM_CHAT_GEMMA4] = {
        .img_open        = "<|image>",
        .img_close       = "<image|>",
        .img_placeholder = "<|image|>",
        .user_img_open   = NULL,
        .user_text_open  = NULL,
        .use_mrope       = 0,
    },
    [XELLM_CHAT_QWEN35] = {
        .img_open        = "<|vision_start|>",
        .img_close       = "<|vision_end|>",
        .img_placeholder = "<|image_pad|>",
        .user_img_open   = NULL,
        .user_text_open  = NULL,
        .use_mrope       = 1,
    },
    [XELLM_CHAT_INKLING2] = {
        .img_open        = "<|content_image|>",
        .img_close       = "<|end_message|>",
        .img_placeholder = "<|unused_200054|>",
        .user_img_open   = "<|message_user|>",
        .user_text_open  = "<|message_user|><|content_text|>",
        .use_mrope       = 0,
    },
    [XELLM_CHAT_QWEN4] = {
        .img_open        = "<|vision_start|>",
        .img_close       = "<|vision_end|>",
        .img_placeholder = "<|image_pad|>",
        .user_img_open   = NULL,
        .user_text_open  = NULL,
        .use_mrope       = 1,
    },
};

void xellm_get_chat_fmt(xellm_chat_style style, xellm_chat_fmt *fmt) {
    if (!fmt) return;
    int idx = (int)style;
    if (idx < 0 || idx >= (int)(sizeof(g_chat_fmt_table) / sizeof(g_chat_fmt_table[0])))
        idx = XELLM_CHAT_CHATML;
    *fmt = g_chat_fmt_table[idx];
}

const xellm_chat_img_fmt *xellm_get_chat_img_fmt(xellm_chat_style style) {
    int idx = (int)style;
    if (idx < 0 || idx >= (int)(sizeof(g_chat_img_fmt_table) / sizeof(g_chat_img_fmt_table[0])))
        idx = XELLM_CHAT_CHATML;
    return &g_chat_img_fmt_table[idx];
}

const char *chat_user_open(const xellm_chat_fmt *fmt) {
    if (fmt && fmt->style == XELLM_CHAT_GEMMA4) return "<|turn>user\n";
    if (fmt && fmt->style == XELLM_CHAT_INKLING2) return "<|message_user|><|content_text|>";
    return "<|im_start|>user\n";
}

const char *chat_asst_continue(const xellm_chat_fmt *fmt, int think) {
    if (fmt && fmt->style == XELLM_CHAT_GEMMA4) return think ? fmt->think_open : NULL;
    if (fmt && fmt->style == XELLM_CHAT_INKLING2) return "<|message_model|>";
    if (fmt && fmt->style == XELLM_CHAT_QWEN35) {
        return think ? "<|im_start|>assistant\n<think>\n"
                     : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return think ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>";
}

const char *chat_user_to_asst_suffix(const xellm_chat_fmt *fmt, int think) {
    if (fmt && fmt->style == XELLM_CHAT_GEMMA4) {
        return think ? "<turn|>\n<|turn>model\n"
                     : "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    }
    if (fmt && fmt->style == XELLM_CHAT_INKLING2) return "<|end_message|><|message_model|>";
    if (fmt && fmt->style == XELLM_CHAT_QWEN35) {
        return think ? "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                     : "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    return think ? "<|im_end|>\n<|im_start|>assistant\n<think>"
                 : "<|im_end|>\n<|im_start|>assistant\n<think></think>";
}

int xellm_parse_tok_budget(const char *s, int *out) {
    if (!s || !*s || !out) return -1;
    errno = 0;
    char *end = NULL;
    double dv = strtod(s, &end);
    if (end && end != s && (*end == 'k' || *end == 'K') && end[1] == '\0') {
        if (errno == ERANGE || !isfinite(dv) || dv < 0.0) return -1;
        double scaled = dv * 1024.0;
        if (scaled > (double)INT_MAX) return -1;
        long long rounded = llround(scaled);
        if (rounded < 0 || rounded > INT_MAX) return -1;
        *out = (int)rounded;
        return 0;
    }
    errno = 0;
    end = NULL;
    long n = strtol(s, &end, 10);
    if (end && end != s && *end == '\0' && errno != ERANGE && n >= 0 && n <= INT_MAX) {
        *out = (int)n;
        return 0;
    }
    return -1;
}

void xellm_think_set(xellm_think_cfg *cfg, int enabled, int budget, const char *name, const char *val) {
    cfg->enabled = enabled;
    cfg->budget = budget;
    snprintf(cfg->effort_name, sizeof cfg->effort_name, "%s", name);
    snprintf(cfg->effort_val, sizeof cfg->effort_val, "%s", val);
}

void xellm_think_init(xellm_think_cfg *cfg, xellm_chat_style style, int enabled,
                    const char *effort_arg, int budget_arg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof *cfg);
    if (enabled) {
        xellm_think_set(cfg, 1, -1,
                      (style == XELLM_CHAT_INKLING2 || style == XELLM_CHAT_QWEN4) ? "high" : "on",
                      style == XELLM_CHAT_INKLING2 ? "0.9" : style == XELLM_CHAT_QWEN4 ? "high" : "1");
    } else {
        xellm_think_set(cfg, 0, 0, "off", style == XELLM_CHAT_QWEN4 ? "off" : "0");
    }
    if (effort_arg && *effort_arg) {
        xellm_think_cfg tmp = *cfg;
        char dummy[192];
        if (xellm_think_parse_arg(&tmp, style, effort_arg, dummy, sizeof dummy) == 0) {
            *cfg = tmp;
        } else if (!strcasecmp(effort_arg, "off") || !strcasecmp(effort_arg, "none")) {
            xellm_think_set(cfg, 0, 0, "off", style == XELLM_CHAT_QWEN4 ? "off" : "0");
        }
    }
    if (budget_arg >= 0) {
        if (budget_arg == 0)
            xellm_think_set(cfg, 0, 0, "off", style == XELLM_CHAT_QWEN4 ? "off" : "0");
        else {
            cfg->enabled = 1;
            cfg->budget = budget_arg;
        }
    }
}

int xellm_think_parse_arg(xellm_think_cfg *cfg, xellm_chat_style style, const char *arg,
                        char *msg, size_t msg_cap) {
    if (!cfg) return -1;
    char a[64] = { 0 };
    if (arg) {
        while (*arg == ' ' || *arg == '\t') arg++;
        size_t len = strlen(arg);
        while (len > 0 && (arg[len - 1] == ' ' || arg[len - 1] == '\t' ||
                           arg[len - 1] == '\r' || arg[len - 1] == '\n')) len--;
        if (len >= sizeof a) len = sizeof a - 1;
        if (len > 0) memcpy(a, arg, len);
        a[len] = 0;
    }
    if (!a[0]) { xellm_think_format_status(cfg, style, msg, msg_cap); return -1; }
    if (style == XELLM_CHAT_INKLING2) return xellm_inkling2_think_parse(cfg, a, msg, msg_cap);
    if (style == XELLM_CHAT_QWEN4)    return xellm_qwen4_think_parse(cfg, a, msg, msg_cap);

    if (!strcasecmp(a, "off") || !strcasecmp(a, "none")) {
        xellm_think_set(cfg, 0, 0, "off", "0");
        if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking off]");
        return 0;
    }
    if (!strcasecmp(a, "on") || !strcasecmp(a, "unlimited") || !strcasecmp(a, "default") || !strcmp(a, "-1")) {
        xellm_think_set(cfg, 1, -1, "on", "1");
        if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking on (unlimited)]");
        return 0;
    }
    if (!strcasecmp(a, "minimal") || !strcasecmp(a, "low") || !strcasecmp(a, "medium") ||
        !strcasecmp(a, "high") || !strcasecmp(a, "xhigh") || !strcasecmp(a, "max")) {
        if (msg && msg_cap > 0) {
            snprintf(msg, msg_cap,
                     "[this model does not support effort levels; thinking level is a max token count — use /think <off|on|N>, e.g. /think 256]");
        }
        return -1;
    }
    int tok_budget = 0;
    if (xellm_parse_tok_budget(a, &tok_budget) == 0) {
        if (tok_budget == 0) {
            xellm_think_set(cfg, 0, 0, "off", "0");
            if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking off]");
            return 0;
        }
        char vbuf[16];
        snprintf(vbuf, sizeof vbuf, "%d", tok_budget);
        xellm_think_set(cfg, 1, tok_budget, "budget", vbuf);
        if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking on (max %d tok)]", cfg->budget);
        return 0;
    }
    if (msg && msg_cap > 0) {
        snprintf(msg, msg_cap,
                 "[unknown /think value '%s'; this model uses a max token count — use /think <off|on|N>]", a);
    }
    return -1;
}

void xellm_think_format_short(const xellm_think_cfg *cfg, xellm_chat_style style, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    if (!cfg || !cfg->enabled) {
        snprintf(buf, cap, "off");
        return;
    }
    if (style == XELLM_CHAT_INKLING2) { xellm_inkling2_think_format_short(cfg, buf, cap); return; }
    if (style == XELLM_CHAT_QWEN4)    { xellm_qwen4_think_format_short(cfg, buf, cap); return; }
    if (cfg->budget > 0) snprintf(buf, cap, "max %d tok", cfg->budget);
    else                 snprintf(buf, cap, "on");
}

void xellm_think_format_status(const xellm_think_cfg *cfg, xellm_chat_style style, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    if (style == XELLM_CHAT_INKLING2) { xellm_inkling2_think_format_status(cfg, buf, cap); return; }
    if (style == XELLM_CHAT_QWEN4)    { xellm_qwen4_think_format_status(cfg, buf, cap); return; }
    if (!cfg || !cfg->enabled) {
        snprintf(buf, cap,
                 "[thinking: off — this model uses a max token count: /think <off|on|N>]");
    } else if (cfg->budget > 0) {
        snprintf(buf, cap,
                 "[thinking: max %d tok — this model uses a max token count: /think <off|on|N>]",
                 cfg->budget);
    } else {
        snprintf(buf, cap,
                 "[thinking: on (unlimited) — this model uses a max token count: /think <off|on|N>]");
    }
}

void xellm_format_tool_response(xellm_sbuf *out, const xellm_chat_fmt *fmt,
                              const char *func_name, const char *result,
                              int idx, int n_total) {
    if (!out || !fmt) return;
    const char *res = result ? result : "";
    if (fmt->style == XELLM_CHAT_GEMMA4) {
        xellm_sbuf_printf(out, "<|tool_response>response:%.64s{value:<|\"|>%s<|\"|>}<tool_response|>",
                        func_name ? func_name : "", res);
    } else if (fmt->style == XELLM_CHAT_QWEN35) {
        xellm_sbuf_puts(out, (idx == 0) ? "<|im_end|>\n<|im_start|>user\n<tool_response>\n" : "\n<tool_response>\n");
        xellm_sbuf_puts(out, res);
        xellm_sbuf_puts(out, (idx + 1 == n_total) ? "\n</tool_response><|im_end|>\n" : "\n</tool_response>");
    } else if (fmt->style == XELLM_CHAT_QWEN4) {
        xellm_sbuf_puts(out, xellm_qwen4_tool_prefix(idx == 0));
        xellm_sbuf_puts(out, res);
        xellm_sbuf_puts(out, xellm_qwen4_tool_suffix(res));
    } else {
        xellm_sbuf_puts(out, (idx == 0) ? "<|im_end|>\n<|im_start|>tool\n<tool_response>\n"
                                      : "<|im_start|>tool\n<tool_response>\n");
        xellm_sbuf_puts(out, res);
        xellm_sbuf_puts(out, "\n</tool_response><|im_end|>\n");
    }
}

void xellm_format_memtree_turn_only(const xellm_chat_fmt *fmt, const char *marker,
                                  int after_tool_resp, xellm_sbuf *out) {
    if (!fmt || !out) return;
    const char *mk = marker ? marker : "";
    if (fmt->style == XELLM_CHAT_INKLING2) {
        xellm_sbuf_printf(out, "<|message_system|><|content_text|>%s<|end_message|>", mk);
    } else if (fmt->style == XELLM_CHAT_GEMMA4) {
        if (after_tool_resp) xellm_sbuf_puts(out, "<turn|>\n");
        xellm_sbuf_printf(out, "<|turn>system\n%s<turn|>\n", mk);
    } else if (fmt->style == XELLM_CHAT_QWEN4) {
        xellm_sbuf_printf(out, "<|im_start|>system\n%s<|im_end|>\n", mk);
    } else if (fmt->style == XELLM_CHAT_QWEN35) {
        xellm_sbuf_printf(out, "<|im_start|>user\n%s\n<|im_end|>\n", mk);
    } else {
        xellm_sbuf_printf(out, "<|im_start|>system\n%s\n<|im_end|>\n", mk);
    }
}

void xellm_format_memtree_turn_prefix(const xellm_chat_fmt *fmt, int think, const char *marker,
                                    int after_tool_resp, const char *asst_cont, xellm_sbuf *out) {
    if (!fmt || !out) return;
    xellm_format_memtree_turn_only(fmt, marker, after_tool_resp, out);
    if (fmt->style == XELLM_CHAT_GEMMA4) {
        xellm_sbuf_puts(out, "<|turn>model\n");
        if (!think) xellm_sbuf_puts(out, "<|channel>thought\n<channel|>");
    } else if (asst_cont) {
        xellm_sbuf_puts(out, asst_cont);
    }
}
