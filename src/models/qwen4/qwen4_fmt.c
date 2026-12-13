#include "chat_base.h"
#include "gen_stream.h"
#include <stdio.h>
#include <string.h>
#include <strings.h>

const char *lfm_qwen4_tool_prefix(int first) {
    return first ? "<|im_end|>\n<|im_start|>tool\n" : "<|im_start|>tool\n";
}

const char *lfm_qwen4_tool_suffix(const char *res) {
    const size_t len = strlen(res);
    return len && res[len - 1] == '\n' ? "<|im_end|>\n" : "\n<|im_end|>\n";
}

int lfm_encode_qwen4_tool_result(const lfm_tok *tk, const char *result, int first,
                                 int32_t *out, int cap) {
    if (!result) result = "";
    const char *pieces[] = { lfm_qwen4_tool_prefix(first), result, lfm_qwen4_tool_suffix(result) };
    int total = 0;
    for (int i = 0; i < 3; i++) {
        int n = lfm_tok_encode(tk, pieces[i], -1, i != 1, out + total, cap - total);
        if (n < 0 || n > cap - total) return -1;
        total += n;
    }
    return total;
}

const char *lfm_qwen4_effort_marker(const char *effort) {
    if (!effort || !*effort) return "Reasoning effort is set to high.";
    if (!strcasecmp(effort, "off") || !strcasecmp(effort, "none") || !strcmp(effort, "0"))
        return "Reasoning effort is set to off.";
    if (!strcasecmp(effort, "low")) return "Reasoning effort is set to low.";
    if (!strcasecmp(effort, "xhigh") || !strcasecmp(effort, "max")) return "Reasoning effort is set to xhigh.";
    return "Reasoning effort is set to high.";
}

int lfm_qwen4_think_parse(lfm_think_cfg *cfg, const char *a, char *msg, size_t msg_cap) {
    static const struct {
        const char *alias;
        const char *val;
        int enabled;
    } q4_map[] = {
        { "off",       "off",   0 },
        { "none",      "off",   0 },
        { "low",       "low",   1 },
        { "high",      "high",  1 },
        { "on",        "high",  1 },
        { "default",   "high",  1 },
        { "unlimited", "high",  1 },
        { "xhigh",     "xhigh", 1 },
        { "max",       "xhigh", 1 },
    };
    for (size_t i = 0; i < sizeof(q4_map) / sizeof(q4_map[0]); i++) {
        if (!strcasecmp(a, q4_map[i].alias)) {
            lfm_think_set(cfg, q4_map[i].enabled, q4_map[i].enabled ? -1 : 0, q4_map[i].val, q4_map[i].val);
            if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: %s]", cfg->effort_val);
            return 0;
        }
    }
    if (!strcmp(a, "-1")) {
        lfm_think_set(cfg, 1, -1, "high", "high");
        if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: high]");
        return 0;
    }
    int tok_budget = 0;
    if (lfm_parse_tok_budget(a, &tok_budget) == 0) {
        if (tok_budget == 0) {
            lfm_think_set(cfg, 0, 0, "off", "off");
            if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: off]");
            return 0;
        }
        if (!cfg->effort_val[0] || !strcmp(cfg->effort_val, "off") || !strcmp(cfg->effort_val, "0"))
            lfm_think_set(cfg, 1, tok_budget, "high", "high");
        else { cfg->enabled = 1; cfg->budget = tok_budget; }
        if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: %s (max %d tok)]", cfg->effort_val, cfg->budget);
        return 0;
    }
    if (msg && msg_cap > 0) {
        snprintf(msg, msg_cap, "[unknown effort '%s'; use off|low|high|xhigh or a token budget N]", a);
    }
    return -1;
}

void lfm_qwen4_think_format_short(const lfm_think_cfg *cfg, char *buf, size_t cap) {
    if (cfg->budget > 0) snprintf(buf, cap, "%s (max %d tok)", cfg->effort_val, cfg->budget);
    else                 snprintf(buf, cap, "%s", cfg->effort_val);
}

void lfm_qwen4_think_format_status(const lfm_think_cfg *cfg, char *buf, size_t cap) {
    char sh[48];
    lfm_think_format_short(cfg, LFM_CHAT_QWEN4, sh, sizeof sh);
    snprintf(buf, cap, "[thinking effort: %s — usage: /think <off|low|high|xhigh|N>]", sh);
}
