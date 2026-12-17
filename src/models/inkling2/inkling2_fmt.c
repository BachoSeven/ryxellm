#include "chat_base.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

int xellm_inkling2_think_parse(xellm_think_cfg *cfg, const char *a, char *msg, size_t msg_cap) {
    static const struct {
        const char *alias;
        const char *name;
        const char *val;
        int enabled;
    } ink_map[] = {
        { "off",     "off",     "0",    0 },
        { "none",    "off",     "0",    0 },
        { "minimal", "minimal", "0.1",  1 },
        { "low",     "low",     "0.2",  1 },
        { "medium",  "medium",  "0.7",  1 },
        { "high",    "high",    "0.9",  1 },
        { "on",      "high",    "0.9",  1 },
        { "default", "high",    "0.9",  1 },
        { "xhigh",   "xhigh",   "0.99", 1 },
        { "max",     "max",     "0.99", 1 },
    };
    for (size_t i = 0; i < sizeof(ink_map) / sizeof(ink_map[0]); i++) {
        if (!strcasecmp(a, ink_map[i].alias)) {
            xellm_think_set(cfg, ink_map[i].enabled, ink_map[i].enabled ? -1 : 0, ink_map[i].name, ink_map[i].val);
            if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: %s (%s)]", cfg->effort_name, cfg->effort_val);
            return 0;
        }
    }
    size_t alen = strlen(a);
    if (alen > 0 && a[alen - 1] == '%') {
        char pbuf[64];
        memcpy(pbuf, a, alen - 1);
        pbuf[alen - 1] = 0;
        char *end = NULL;
        errno = 0;
        double pct = strtod(pbuf, &end);
        if (end && end != pbuf && *end == 0 && errno != ERANGE &&
            isfinite(pct) && pct >= 0.0 && pct <= 100.0) {
            if (pct <= 1e-6) {
                xellm_think_set(cfg, 0, 0, "off", "0");
                if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: off (0)]");
                return 0;
            }
            double v = pct / 100.0;
            if (v < 0.01) v = 0.01;
            if (v > 0.99) v = 0.99;
            char fbuf[16];
            snprintf(fbuf, sizeof fbuf, "%.4f", v);
            size_t fl = strlen(fbuf);
            while (fl > 0 && fbuf[fl - 1] == '0') fbuf[--fl] = 0;
            if (fl > 0 && fbuf[fl - 1] == '.') fbuf[--fl] = 0;
            xellm_think_set(cfg, 1, -1, a, fbuf);
            if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: %s (%s)]", cfg->effort_name, cfg->effort_val);
            return 0;
        }
        if (msg && msg_cap > 0)
            snprintf(msg, msg_cap, "[invalid effort '%s'; use off|minimal|low|medium|high|xhigh|max or 0%%..100%%]", a);
        return -1;
    }
    int tok_budget = 0;
    if (xellm_parse_tok_budget(a, &tok_budget) == 0) {
        if (tok_budget == 0) {
            xellm_think_set(cfg, 0, 0, "off", "0");
            if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: off (0)]");
            return 0;
        }
        if (!cfg->effort_val[0] || !strcmp(cfg->effort_val, "0"))
            xellm_think_set(cfg, 1, tok_budget, "high", "0.9");
        else { cfg->enabled = 1; cfg->budget = tok_budget; }
        if (msg && msg_cap > 0) snprintf(msg, msg_cap, "[thinking effort: %s (max %d tok)]", cfg->effort_name, cfg->budget);
        return 0;
    }
    if (msg && msg_cap > 0) {
        snprintf(msg, msg_cap,
                 "[unknown effort '%s'; use off|minimal|low|medium|high|xhigh|max or 0%%..100%%]", a);
    }
    return -1;
}

void xellm_inkling2_think_format_short(const xellm_think_cfg *cfg, char *buf, size_t cap) {
    if (strcmp(cfg->effort_name, cfg->effort_val) == 0)
        snprintf(buf, cap, "%s", cfg->effort_val);
    else
        snprintf(buf, cap, "%s (%s)", cfg->effort_name, cfg->effort_val);
}

void xellm_inkling2_think_format_status(const xellm_think_cfg *cfg, char *buf, size_t cap) {
    char sh[48];
    xellm_think_format_short(cfg, XELLM_CHAT_INKLING2, sh, sizeof sh);
    if (!cfg || !cfg->enabled) {
        snprintf(buf, cap,
                 "[thinking effort: off (0) — usage: /think <off|minimal|low|medium|high|xhigh|max|0%%..100%%>]");
    } else {
        snprintf(buf, cap,
                 "[thinking effort: %s — usage: /think <off|minimal|low|medium|high|xhigh|max|0%%..100%%>]", sh);
    }
}
