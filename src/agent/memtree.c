#define _GNU_SOURCE
#include "memtree.h"
#include "sbuf.h"
#include <ctype.h>
#include <regex.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

int memtree_mode_parse(const char *s, xellm_memtree_mode *out) {
    if (!s || !*s || !out) return -1;
    if (!strcasecmp(s, "normal"))  { *out = XELLM_MEMTREE_MODE_NORMAL;  return 0; }
    if (!strcasecmp(s, "task"))    { *out = XELLM_MEMTREE_MODE_TASK;    return 0; }
    if (!strcasecmp(s, "compact")) { *out = XELLM_MEMTREE_MODE_COMPACT; return 0; }
    if (!strcasecmp(s, "explore")) { *out = XELLM_MEMTREE_MODE_EXPLORE; return 0; }
    return -1;
}

const char *memtree_mode_name(xellm_memtree_mode mode) {
    switch (mode) {
    case XELLM_MEMTREE_MODE_TASK:    return "task";
    case XELLM_MEMTREE_MODE_COMPACT: return "compact";
    case XELLM_MEMTREE_MODE_EXPLORE: return "explore";
    case XELLM_MEMTREE_MODE_NORMAL:
    default:                       return "normal";
    }
}

static char *mt_strdup(const char *s) {
    if (!s) return NULL;
    size_t len = strlen(s);
    char *p = (char *)malloc(len + 1);
    if (!p) return NULL;
    memcpy(p, s, len + 1);
    return p;
}

static int mt_append_str(char **dst, size_t *len, size_t *cap, const char *src, size_t add_len) {
    if (!src || add_len == 0) return 0;
    size_t need = *len + add_len + 1;
    if (need > *cap) {
        size_t ncap = *cap ? *cap * 2 : 128;
        while (ncap < need) ncap *= 2;
        char *nd = (char *)realloc(*dst, ncap);
        if (!nd) return -1;
        *dst = nd;
        *cap = ncap;
    }
    memcpy(*dst + *len, src, add_len);
    *len += add_len;
    (*dst)[*len] = '\0';
    return 0;
}

static void mt_free_node_contents(xellm_memtree_node *n) {
    if (!n) return;
    free(n->children);
    free(n->ckpt_name);
    free(n->ckpt_note);
    free(n->user_text);
    free(n->think_text);
    free(n->answer_text);
    for (int i = 0; i < n->n_tool_calls; i++) {
        free(n->tool_calls[i].func_name);
        free(n->tool_calls[i].summary);
    }
    free(n->tool_calls);
    for (int i = 0; i < n->n_tool_results; i++) {
        free(n->tool_results[i].func_name);
        free(n->tool_results[i].text);
    }
    free(n->tool_results);
    if (n->ck) {
        xellm_ckpt_free(n->ck);
        n->ck = NULL;
    }
    memset(n, 0, sizeof(*n));
}

static int mt_init_root(xellm_memtree *mt) {
    if (mt->cap_nodes < 1) {
        xellm_memtree_node *nn = (xellm_memtree_node *)calloc(16, sizeof(xellm_memtree_node));
        if (!nn) return -1;
        mt->nodes = nn;
        mt->cap_nodes = 16;
    }
    xellm_memtree_node *root = &mt->nodes[0];
    memset(root, 0, sizeof(*root));
    root->id = 0;
    root->parent_idx = -1;
    snprintf(root->path_id, sizeof(root->path_id), "0");
    root->is_active = 1;
    root->pinned = 1;
    mt->n_nodes = 1;
    mt->cur_node = 0;
    mt->rewinds_this_turn = 0;
    mt->ckpt_bytes_total = 0;
    mt->ckpt_seq_counter = 0;
    mt->last_rewound_from[0] = '\0';
    mt->last_rewind_note = NULL;
    return 0;
}

xellm_memtree *memtree_new(void) {
    xellm_memtree *mt = (xellm_memtree *)calloc(1, sizeof(xellm_memtree));
    if (!mt) return NULL;
    mt->max_rewinds_per_turn = XELLM_MEMTREE_DEFAULT_MAX_REWINDS;
    mt->ckpt_budget_bytes = XELLM_MEMTREE_DEFAULT_CKPT_BUDGET;
    if (mt_init_root(mt) != 0) {
        free(mt);
        return NULL;
    }
    return mt;
}

void memtree_free(xellm_memtree *mt) {
    if (!mt) return;
    for (int i = 0; i < mt->n_nodes; i++) {
        mt_free_node_contents(&mt->nodes[i]);
    }
    free(mt->nodes);
    free(mt->last_rewind_note);
    free(mt);
}

void memtree_reset(xellm_memtree *mt) {
    if (!mt) return;
    for (int i = 0; i < mt->n_nodes; i++) {
        mt_free_node_contents(&mt->nodes[i]);
    }
    free(mt->last_rewind_note);
    mt->last_rewind_note = NULL;
    mt->n_nodes = 0;
    mt_init_root(mt);
}

void memtree_set_ckpt_budget(xellm_memtree *mt, size_t bytes) {
    if (mt) mt->ckpt_budget_bytes = bytes;
}

void memtree_set_max_rewinds(xellm_memtree *mt, int max_rewinds) {
    if (mt) mt->max_rewinds_per_turn = max_rewinds > 0 ? max_rewinds : 1;
}

void memtree_begin_user_turn(xellm_memtree *mt) {
    if (mt) mt->rewinds_this_turn = 0;
}

int memtree_cur_node(const xellm_memtree *mt) {
    return mt ? mt->cur_node : -1;
}

const xellm_memtree_node *memtree_get_node(const xellm_memtree *mt, int idx) {
    if (!mt || idx < 0 || idx >= mt->n_nodes) return NULL;
    return &mt->nodes[idx];
}

int memtree_push_child(xellm_memtree *mt) {
    if (!mt || mt->cur_node < 0 || mt->cur_node >= mt->n_nodes) return -1;
    if (mt->n_nodes >= mt->cap_nodes) {
        int ncap = mt->cap_nodes * 2;
        xellm_memtree_node *nn = (xellm_memtree_node *)realloc(mt->nodes, (size_t)ncap * sizeof(xellm_memtree_node));
        if (!nn) return -1;
        mt->nodes = nn;
        mt->cap_nodes = ncap;
    }
    int p_idx = mt->cur_node;
    int c_idx = mt->n_nodes;
    xellm_memtree_node *p = &mt->nodes[p_idx];
    if (p->n_children >= p->cap_children) {
        int ncap = p->cap_children ? p->cap_children * 2 : 4;
        int *nc = (int *)realloc(p->children, (size_t)ncap * sizeof(int));
        if (!nc) return -1;
        p->children = nc;
        p->cap_children = ncap;
    }

    xellm_memtree_node *c = &mt->nodes[c_idx];
    memset(c, 0, sizeof(*c));
    c->id = c_idx;
    c->parent_idx = p_idx;
    c->is_active = 1;

    if (p->n_children == 0 && !p->opens_branch) {
        /* Linear continuation */
        p->next_branch_idx = 1;
        c->is_branch_root = 0;
        c->branch_num = p->branch_num;
        c->step_num = p->step_num + 1;
        if (p_idx == 0 || p->branch_num == 0) {
            snprintf(c->path_id, sizeof(c->path_id), "%d", c->step_num);
        } else {
            const char *dot = strrchr(p->path_id, '.');
            if (dot) {
                size_t prefix_len = (size_t)(dot - p->path_id);
                if (prefix_len > 48) prefix_len = 48;
                snprintf(c->path_id, sizeof(c->path_id), "%.*s.%d",
                         (int)prefix_len, p->path_id, c->step_num);
            } else {
                snprintf(c->path_id, sizeof(c->path_id), "%.48s.%d", p->path_id, c->step_num);
            }
        }
    } else {
        /* Open a new branch attempt under p */
        p->next_branch_idx++;
        int k = p->next_branch_idx;
        c->is_branch_root = 1;
        c->branch_num = k;
        c->step_num = 1;
        snprintf(c->path_id, sizeof(c->path_id), "%.48s-%d.1", p->path_id, k);
    }

    p->children[p->n_children++] = c_idx;
    mt->n_nodes++;
    mt->cur_node = c_idx;
    return c_idx;
}

int memtree_find_node(const xellm_memtree *mt, const char *target) {
    if (!mt || !target || !*target) return -1;
    if (strcmp(target, "0") == 0 || strcmp(target, "root") == 0) return 0;

    /* 1. Exact path_id match */
    for (int i = 0; i < mt->n_nodes; i++) {
        if (strcmp(mt->nodes[i].path_id, target) == 0) return i;
    }

    /* 2. Checkpoint name match (prefer active, newest first) */
    for (int pass = 0; pass < 2; pass++) {
        for (int i = mt->n_nodes - 1; i >= 0; i--) {
            const xellm_memtree_node *n = &mt->nodes[i];
            if (pass == 0 && !n->is_active) continue;
            if (n->ckpt_name && strcmp(n->ckpt_name, target) == 0) return i;
        }
    }

    /* 3. Branch shorthand: e.g. "10-3" -> "10-3.1" */
    if (!strchr(target, '.') && strlen(target) + 3 < 64) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%s.1", target);
        for (int i = 0; i < mt->n_nodes; i++) {
            if (strcmp(mt->nodes[i].path_id, buf) == 0) return i;
        }
    }

    return -1;
}

int memtree_set_user(xellm_memtree *mt, int node_idx, const char *text) {
    if (!mt || node_idx < 0 || node_idx >= mt->n_nodes) return -1;
    xellm_memtree_node *n = &mt->nodes[node_idx];
    free(n->user_text);
    n->user_text = mt_strdup(text ? text : "");
    if (!n->user_text) {
        n->user_len = n->user_cap = 0;
        return -1;
    }
    n->user_len = strlen(n->user_text);
    n->user_cap = n->user_len + 1;
    return 0;
}

int memtree_append_think(xellm_memtree *mt, int node_idx, const char *text, size_t len) {
    if (!mt || node_idx < 0 || node_idx >= mt->n_nodes) return -1;
    xellm_memtree_node *n = &mt->nodes[node_idx];
    return mt_append_str(&n->think_text, &n->think_len, &n->think_cap, text, len);
}

int memtree_append_answer(xellm_memtree *mt, int node_idx, const char *text, size_t len) {
    if (!mt || node_idx < 0 || node_idx >= mt->n_nodes) return -1;
    xellm_memtree_node *n = &mt->nodes[node_idx];
    return mt_append_str(&n->answer_text, &n->answer_len, &n->answer_cap, text, len);
}

int memtree_add_tool_call(xellm_memtree *mt, int node_idx, const char *func_name, const char *summary) {
    if (!mt || node_idx < 0 || node_idx >= mt->n_nodes) return -1;
    xellm_memtree_node *n = &mt->nodes[node_idx];
    if (n->n_tool_calls >= n->cap_tool_calls) {
        int ncap = n->cap_tool_calls ? n->cap_tool_calls * 2 : 4;
        xellm_memtree_tool_call *nc = (xellm_memtree_tool_call *)realloc(
            n->tool_calls, (size_t)ncap * sizeof(xellm_memtree_tool_call));
        if (!nc) return -1;
        n->tool_calls = nc;
        n->cap_tool_calls = ncap;
    }
    xellm_memtree_tool_call *tc = &n->tool_calls[n->n_tool_calls++];
    tc->func_name = mt_strdup(func_name ? func_name : "");
    tc->summary = mt_strdup(summary ? summary : "");
    return 0;
}

int memtree_add_tool_result(xellm_memtree *mt, int node_idx, const char *func_name, const char *text) {
    if (!mt || node_idx < 0 || node_idx >= mt->n_nodes) return -1;
    xellm_memtree_node *n = &mt->nodes[node_idx];
    if (n->n_tool_results >= n->cap_tool_results) {
        int ncap = n->cap_tool_results ? n->cap_tool_results * 2 : 4;
        xellm_memtree_tool_result *nr = (xellm_memtree_tool_result *)realloc(
            n->tool_results, (size_t)ncap * sizeof(xellm_memtree_tool_result));
        if (!nr) return -1;
        n->tool_results = nr;
        n->cap_tool_results = ncap;
    }
    xellm_memtree_tool_result *tr = &n->tool_results[n->n_tool_results++];
    tr->func_name = mt_strdup(func_name ? func_name : "");
    tr->text = mt_strdup(text ? text : "");
    return 0;
}

void memtree_attach_ckpt(xellm_memtree *mt, int node_idx, xellm_ckpt *ck,
                         const xellm_sampler *sp, int tok_hist_len, int ctx_pos, int pinned) {
    if (!mt || node_idx < 0 || node_idx >= mt->n_nodes) return;
    xellm_memtree_node *n = &mt->nodes[node_idx];
    if (n->ck && n->ck != ck) {
        xellm_ckpt_free(n->ck);
        mt->ckpt_bytes_total -= n->ck_bytes;
        n->ck = NULL;
        n->ck_bytes = 0;
    }
    n->ck = ck;
    n->ck_bytes = ck ? xellm_ckpt_bytes(ck) : 0;
    mt->ckpt_bytes_total += n->ck_bytes;
    if (sp) {
        n->sp = *sp;
        n->has_sp = 1;
    }
    n->tok_hist_len = tok_hist_len;
    n->ctx_pos = ctx_pos;
    if (pinned || node_idx == 0) n->pinned = 1;
    n->ckpt_seq = ++mt->ckpt_seq_counter;

    while (mt->ckpt_bytes_total > mt->ckpt_budget_bytes) {
        int victim = -1;
        uint64_t oldest_seq = UINT64_MAX;
        int tip = mt->cur_node;
        int parent_of_tip = (tip >= 0 && tip < mt->n_nodes) ? mt->nodes[tip].parent_idx : -1;
        /* Protect the most recent user-turn ancestor on the active path so per-turn
         * compaction (rewind to current user_node) is never evicted by intermediate tool steps. */
        int active_user_node = -1;
        for (int p = tip; p >= 0 && p < mt->n_nodes; p = mt->nodes[p].parent_idx) {
            if (mt->nodes[p].user_text && mt->nodes[p].user_text[0]) {
                active_user_node = p;
                break;
            }
        }
        /* Pass 0: evict oldest unnamed non-user intermediate step first.
         * Pass 1: only if still over budget, evict oldest prior user-turn node (never active_user_node). */
        for (int pass = 0; pass < 2 && victim < 0; pass++) {
            for (int i = 0; i < mt->n_nodes; i++) {
                xellm_memtree_node *cand = &mt->nodes[i];
                if (!cand->ck) continue;
                if (cand->pinned) continue;
                if (i == tip || i == parent_of_tip || i == node_idx || i == active_user_node) continue;
                int is_user = (cand->user_text && cand->user_text[0]) ? 1 : 0;
                if (pass == 0 && is_user) continue;
                if (pass == 1 && !is_user) continue;
                if (cand->ckpt_seq < oldest_seq) {
                    oldest_seq = cand->ckpt_seq;
                    victim = i;
                }
            }
        }
        if (victim < 0) break;
        xellm_ckpt_free(mt->nodes[victim].ck);
        mt->nodes[victim].ck = NULL;
        mt->ckpt_bytes_total -= mt->nodes[victim].ck_bytes;
        mt->nodes[victim].ck_bytes = 0;
    }
}

static int mt_is_strict_ancestor(const xellm_memtree *mt, int cand_idx, int node_idx) {
    if (cand_idx < 0 || node_idx < 0 || cand_idx == node_idx) return 0;
    int cur = mt->nodes[node_idx].parent_idx;
    while (cur >= 0) {
        if (cur == cand_idx) return 1;
        cur = mt->nodes[cur].parent_idx;
    }
    return 0;
}

static void mt_format_valid_ancestors(const xellm_memtree *mt, xellm_sbuf *sb) {
    int count = 0;
    int cur = mt->nodes[mt->cur_node].parent_idx;
    while (cur >= 0 && count < 8) {
        const xellm_memtree_node *n = &mt->nodes[cur];
        if (n->ck) {
            if (count > 0) xellm_sbuf_puts(sb, ", ");
            xellm_sbuf_puts(sb, n->path_id);
            if (n->ckpt_name) xellm_sbuf_printf(sb, " ('%s')", n->ckpt_name);
            count++;
        }
        cur = n->parent_idx;
    }
    if (count == 0) xellm_sbuf_puts(sb, "(none)");
}

int memtree_validate_rewind(const xellm_memtree *mt, const char *target,
                            int *out_target_idx, char *err, size_t err_cap) {
    if (!mt) {
        if (err && err_cap) snprintf(err, err_cap, "error: memtree is not initialized");
        return -1;
    }
    if (mt->rewinds_this_turn >= mt->max_rewinds_per_turn) {
        if (err && err_cap) {
            snprintf(err, err_cap, "error: rewind limit reached (%d/%d this turn)",
                     mt->rewinds_this_turn, mt->max_rewinds_per_turn);
        }
        return -1;
    }

    int tidx = memtree_find_node(mt, target);
    if (tidx < 0) {
        xellm_sbuf sb;
        xellm_sbuf_init(&sb);
        xellm_sbuf_printf(&sb, "error: rewind target '%s' not found. Valid ancestors: ",
                        target ? target : "");
        mt_format_valid_ancestors(mt, &sb);
        xellm_sbuf_puts(&sb, ". Use mem_read/mem_grep to inspect non-ancestor branches.");
        if (err && err_cap) snprintf(err, err_cap, "%s", sb.data ? sb.data : "error: invalid target");
        xellm_sbuf_free(&sb);
        return -1;
    }

    const xellm_memtree_node *cur = &mt->nodes[mt->cur_node];
    int is_strict_anc = mt_is_strict_ancestor(mt, tidx, mt->cur_node);
    int is_ckpt_self = (tidx == mt->cur_node && cur->ckpt_name && cur->ck &&
                        (cur->think_len > 0 || cur->answer_len > 0 || cur->n_tool_calls > 0));
    if (!is_strict_anc && !is_ckpt_self) {
        xellm_sbuf sb;
        xellm_sbuf_init(&sb);
        xellm_sbuf_printf(&sb, "error: target '%s' (node %s) is not an ancestor of current node %s. "
                             "Rewind only supports ancestors on the active path. Valid ancestors: ",
                        target, mt->nodes[tidx].path_id, cur->path_id);
        mt_format_valid_ancestors(mt, &sb);
        xellm_sbuf_puts(&sb, ". Use mem_read/mem_grep for non-ancestor branches.");
        if (err && err_cap) snprintf(err, err_cap, "%s", sb.data ? sb.data : "error: not an ancestor");
        xellm_sbuf_free(&sb);
        return -1;
    }

    if (!mt->nodes[tidx].ck) {
        xellm_sbuf sb;
        xellm_sbuf_init(&sb);
        xellm_sbuf_printf(&sb, "error: checkpoint at node %s is unavailable (evicted or invalidated). "
                             "Nearest rewindable ancestors: ",
                        mt->nodes[tidx].path_id);
        mt_format_valid_ancestors(mt, &sb);
        if (err && err_cap) snprintf(err, err_cap, "%s", sb.data ? sb.data : "error: checkpoint unavailable");
        xellm_sbuf_free(&sb);
        return -1;
    }

    if (out_target_idx) *out_target_idx = tidx;
    return 0;
}

static void mt_sanitize_note(const char *note, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!note) return;
    size_t j = 0;
    int prev_space = 1;
    for (size_t i = 0; note[i] && j + 1 < cap; i++) {
        unsigned char c = (unsigned char)note[i];
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!prev_space && j + 1 < cap) {
                out[j++] = ' ';
                prev_space = 1;
            }
        } else if (c >= 0x20 && c != 0x7f) {
            out[j++] = (char)c;
            prev_space = 0;
        }
    }
    while (j > 0 && out[j - 1] == ' ') j--;
    out[j] = '\0';
}

int memtree_apply_rewind(xellm_memtree *mt, int target_idx, const char *note,
                         xellm_ckpt **out_ck, xellm_sampler *out_sp, int *out_tok_hist_len,
                         char *out_from_path, size_t out_from_cap) {
    if (!mt || target_idx < 0 || target_idx >= mt->n_nodes) return -1;
    xellm_memtree_node *target = &mt->nodes[target_idx];
    if (!target->ck) return -1;

    int old_cur = mt->cur_node;
    const char *old_path = mt->nodes[old_cur].path_id;
    snprintf(mt->last_rewound_from, sizeof(mt->last_rewound_from), "%s", old_path);
    if (out_from_path && out_from_cap > 0) {
        snprintf(out_from_path, out_from_cap, "%s", old_path);
    }
    free(mt->last_rewind_note);
    mt->last_rewind_note = NULL;
    if (note && *note) {
        size_t cap = strlen(note) + 1;
        char *buf = (char *)malloc(cap);
        if (buf) {
            mt_sanitize_note(note, buf, cap);
            if (buf[0]) {
                mt->last_rewind_note = buf;
            } else {
                free(buf);
            }
        }
    }

    /* Walk abandoned subtree from old_cur up to (not including) target_idx */
    int idx = old_cur;
    while (idx >= 0 && idx != target_idx) {
        xellm_memtree_node *n = &mt->nodes[idx];
        n->is_active = 0;
        if (n->ck) {
            xellm_ckpt_free(n->ck);
            n->ck = NULL;
            mt->ckpt_bytes_total -= n->ck_bytes;
            n->ck_bytes = 0;
        }
        idx = n->parent_idx;
    }

    mt->cur_node = target_idx;
    mt->rewinds_this_turn++;

    if (out_ck) *out_ck = target->ck;
    if (out_sp && target->has_sp) *out_sp = target->sp;
    if (out_tok_hist_len) *out_tok_hist_len = target->tok_hist_len;
    return 0;
}

void memtree_invalidate_all_ckpts(xellm_memtree *mt) {
    if (!mt) return;
    for (int i = 0; i < mt->n_nodes; i++) {
        if (mt->nodes[i].ck) {
            xellm_ckpt_free(mt->nodes[i].ck);
            mt->nodes[i].ck = NULL;
            mt->nodes[i].ck_bytes = 0;
        }
    }
    mt->ckpt_bytes_total = 0;
}

int memtree_undo_to_node(xellm_memtree *mt, int node_idx) {
    if (!mt || node_idx < 0 || node_idx >= mt->n_nodes) return -1;
    if (node_idx != mt->cur_node && !mt_is_strict_ancestor(mt, node_idx, mt->cur_node)) {
        return -1;
    }
    int idx = mt->cur_node;
    while (idx >= 0 && idx != node_idx) {
        xellm_memtree_node *n = &mt->nodes[idx];
        n->is_active = 0;
        if (n->ck) {
            xellm_ckpt_free(n->ck);
            n->ck = NULL;
            mt->ckpt_bytes_total -= n->ck_bytes;
            n->ck_bytes = 0;
        }
        idx = n->parent_idx;
    }
    mt->cur_node = node_idx;
    mt->last_rewound_from[0] = '\0';
    free(mt->last_rewind_note);
    mt->last_rewind_note = NULL;
    return 0;
}

int memtree_truncate_after(xellm_memtree *mt, int node_idx) {
    return memtree_undo_to_node(mt, node_idx);
}

static int mt_format_marker_impl(const xellm_memtree *mt, int node_idx,
                                 const char *rewound_from, const char *rewind_note,
                                 char *out, size_t cap) {
    if (!mt || node_idx < 0 || node_idx >= mt->n_nodes) return -1;
    const xellm_memtree_node *n = &mt->nodes[node_idx];
    const xellm_memtree_node *parent = (n->parent_idx >= 0) ? &mt->nodes[n->parent_idx] : NULL;
    const char *parent_ckpt = (parent && parent->ckpt_name && parent->ckpt_name[0]) ? parent->ckpt_name : NULL;

    if (rewound_from && *rewound_from) {
        int pos = 0;
        int w = 0;
        if (parent && parent->id == 0) {
            w = snprintf(out, cap,
                         "[memtree] FULL COMPACTION (root 0 -> node=%s, after %s). Continue cleanly from this summary.",
                         n->path_id, rewound_from);
            if (w < 0) return -1;
            pos += w;
            if (rewind_note && *rewind_note && (!out || (size_t)pos < cap)) {
                char *dst = out ? (out + pos) : NULL;
                size_t rem = out ? (cap - (size_t)pos) : 0;
                w = snprintf(dst, rem, " Summary: %s", rewind_note);
                if (w < 0) return -1;
                pos += w;
            }
            return pos;
        }
        if (parent_ckpt) {
            w = snprintf(out, cap, "[memtree] REWOUND to '%s' (node %s). Now on node=%s (",
                         parent_ckpt, parent->path_id, n->path_id);
        } else {
            w = snprintf(out, cap, "[memtree] REWOUND to node %s. Now on node=%s (",
                         parent ? parent->path_id : "?", n->path_id);
        }
        if (w < 0) return -1;
        pos += w;
        if (!out || (size_t)pos < cap) {
            char *dst = out ? (out + pos) : NULL;
            size_t rem = out ? (cap - (size_t)pos) : 0;
            if (n->branch_num > 0) {
                w = snprintf(dst, rem, "branch #%d, after %s). Do NOT repeat prior branches.",
                             n->branch_num, rewound_from);
            } else {
                w = snprintf(dst, rem, "after %s). Do NOT repeat prior branches.",
                             rewound_from);
            }
            if (w < 0) return -1;
            pos += w;
        }
        if (rewind_note && *rewind_note && (!out || (size_t)pos < cap)) {
            char *dst = out ? (out + pos) : NULL;
            size_t rem = out ? (cap - (size_t)pos) : 0;
            w = snprintf(dst, rem, " Note: %s", rewind_note);
            if (w < 0) return -1;
            pos += w;
        }
        return pos;
    }
    if (parent_ckpt && n->branch_num > 0) {
        return snprintf(out, cap, "[memtree] node=%s (branch #%d of '%s')",
                        n->path_id, n->branch_num, parent_ckpt);
    }
    if (parent && parent->user_text && parent->user_text[0]) {
        return snprintf(out, cap, "[memtree] node=%s (user_node=%s)",
                        n->path_id, parent->path_id);
    }
    return snprintf(out, cap, "[memtree] node=%s", n->path_id);
}

int memtree_format_marker(const xellm_memtree *mt, int node_idx,
                          const char *rewound_from, const char *rewind_note,
                          char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    return mt_format_marker_impl(mt, node_idx, rewound_from, rewind_note, out, cap);
}

char *memtree_format_marker_alloc(const xellm_memtree *mt, int node_idx,
                                  const char *rewound_from, const char *rewind_note) {
    int len = mt_format_marker_impl(mt, node_idx, rewound_from, rewind_note, NULL, 0);
    if (len < 0) return NULL;
    char *buf = (char *)malloc((size_t)len + 1);
    if (!buf) return NULL;
    if (mt_format_marker_impl(mt, node_idx, rewound_from, rewind_note, buf, (size_t)len + 1) < 0) {
        free(buf);
        return NULL;
    }
    return buf;
}

void memtree_consume_rewind_info(xellm_memtree *mt, char *from_out, size_t from_cap,
                                 char *note_out, size_t note_cap) {
    if (!mt) return;
    if (from_out && from_cap > 0) snprintf(from_out, from_cap, "%s", mt->last_rewound_from);
    if (note_out && note_cap > 0) {
        snprintf(note_out, note_cap, "%s", mt->last_rewind_note ? mt->last_rewind_note : "");
    }
    mt->last_rewound_from[0] = '\0';
    free(mt->last_rewind_note);
    mt->last_rewind_note = NULL;
}

char *memtree_consume_rewind_info_alloc(xellm_memtree *mt, char *from_out, size_t from_cap) {
    if (!mt) return NULL;
    if (from_out && from_cap > 0) snprintf(from_out, from_cap, "%s", mt->last_rewound_from);
    char *note = NULL;
    if (mt->last_rewind_note && mt->last_rewind_note[0]) {
        note = mt->last_rewind_note;
        mt->last_rewind_note = NULL;
    } else {
        free(mt->last_rewind_note);
        mt->last_rewind_note = NULL;
    }
    mt->last_rewound_from[0] = '\0';
    return note;
}

int memtree_format_forced_rewind_prompt(const xellm_memtree *mt, int cur_pos, int max_ctx,
                                      char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    xellm_sbuf anc;
    xellm_sbuf_init(&anc);
    if (mt && mt->cur_node >= 0 && mt->cur_node < mt->n_nodes) {
        mt_format_valid_ancestors(mt, &anc);
    }
    const char *anc_str = (anc.data && anc.data[0]) ? anc.data : "0";
    int n = snprintf(out, cap,
                     "[memtree] Context reached %d/%d tokens. Compact now by completing the rewind tool call "
                     "(target='0' for full compaction, or an ancestor node like %s) with a concise, complete summary note.",
                     cur_pos, max_ctx, anc_str);
    xellm_sbuf_free(&anc);
    return n;
}

static int mt_valid_ckpt_name(const char *name) {
    if (!name || !*name) return 0;
    size_t len = strlen(name);
    if (len > 96) return 0;
    if (name[0] == '/' || name[len - 1] == '/') return 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)name[i];
        if (isspace(c) || c < 0x20 || c == 0x7f) return 0;
        if (c == '/' && name[i + 1] == '/') return 0;
    }
    return 1;
}

int memtree_exec_checkpoint(xellm_memtree *mt, const char *name, const char *note,
                            char *out, size_t cap) {
    if (!mt || !out || cap == 0) return 1;
    if (!mt_valid_ckpt_name(name)) {
        snprintf(out, cap,
                 "error: invalid checkpoint name '%s' (must be non-empty, <=96 chars, no whitespace or '//')",
                 name ? name : "");
        return 1;
    }

    char reassigned[64] = "";
    for (int i = 0; i < mt->n_nodes; i++) {
        if (i == mt->cur_node) continue;
        if (mt->nodes[i].ckpt_name && strcmp(mt->nodes[i].ckpt_name, name) == 0) {
            snprintf(reassigned, sizeof(reassigned), "%s", mt->nodes[i].path_id);
            free(mt->nodes[i].ckpt_name);
            mt->nodes[i].ckpt_name = NULL;
        }
    }

    xellm_memtree_node *cur = &mt->nodes[mt->cur_node];
    free(cur->ckpt_name);
    cur->ckpt_name = mt_strdup(name);
    free(cur->ckpt_note);
    cur->ckpt_note = (note && *note) ? mt_strdup(note) : NULL;
    cur->pinned = 1;
    cur->opens_branch = 1;

    if (note && *note) {
        snprintf(out, cap,
                 "ok: checkpoint '%s' saved at node %s. note='%s'",
                 name, cur->path_id, note);
    } else {
        snprintf(out, cap,
                 "ok: checkpoint '%s' saved at node %s.",
                 name, cur->path_id);
    }
    return 0;
}

/* Part flags bitmask */
#define MT_PART_USER         1
#define MT_PART_THINK        2
#define MT_PART_ANSWER       4
#define MT_PART_TOOLS        8
#define MT_PART_TOOL_RESULTS 16

static int mt_parse_parts(const char *parts, int default_mask) {
    if (!parts || !*parts) return default_mask;
    int mask = 0;
    const char *p = parts;
    while (*p) {
        while (*p == ',' || isspace((unsigned char)*p)) p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != ',' && !isspace((unsigned char)*p)) p++;
        size_t len = (size_t)(p - start);
        if (len == 3 && strncmp(start, "all", 3) == 0) {
            return MT_PART_USER | MT_PART_THINK | MT_PART_ANSWER | MT_PART_TOOLS | MT_PART_TOOL_RESULTS;
        } else if (len == 4 && strncmp(start, "user", 4) == 0) {
            mask |= MT_PART_USER;
        } else if (len == 5 && strncmp(start, "think", 5) == 0) {
            mask |= MT_PART_THINK;
        } else if (len == 6 && strncmp(start, "answer", 6) == 0) {
            mask |= MT_PART_ANSWER;
        } else if (len == 5 && strncmp(start, "tools", 5) == 0) {
            mask |= MT_PART_TOOLS;
        } else if (len == 12 && strncmp(start, "tool_results", 12) == 0) {
            mask |= MT_PART_TOOL_RESULTS;
        }
    }
    return mask ? mask : default_mask;
}

static void mt_append_preview(xellm_sbuf *sb, const char *text, size_t max_len) {
    if (!text || !*text) {
        xellm_sbuf_puts(sb, "(empty)");
        return;
    }
    size_t n = 0;
    int prev_sp = 1;
    for (size_t i = 0; text[i] && n < max_len; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!prev_sp) {
                xellm_sbuf_putc(sb, ' ');
                n++;
                prev_sp = 1;
            }
        } else if (c >= 0x20 && c != 0x7f) {
            xellm_sbuf_putc(sb, (char)c);
            n++;
            prev_sp = 0;
        }
    }
    if (n >= max_len) xellm_sbuf_puts(sb, "...");
}

static void mt_apply_pagination(const char *full, size_t total_len,
                                int max_chars, int char_offset,
                                char *out, size_t cap) {
    if (!out || cap == 0) return;
    if (char_offset < 0) char_offset = 0;
    size_t off = (size_t)char_offset;
    if (off >= total_len) {
        snprintf(out, cap, "(empty: char_offset=%zu >= total=%zu chars)", off, total_len);
        return;
    }
    size_t avail = total_len - off;
    size_t limit = (size_t)max_chars;
    if (avail <= limit) {
        snprintf(out, cap, "%.*s", (int)avail, full + off);
        return;
    }
    char footer[160];
    size_t next_off = off + limit;
    snprintf(footer, sizeof(footer),
             "\n... [truncated at %zu/%zu chars; use char_offset=%zu or mem_grep]",
             next_off, total_len, next_off);
    size_t footer_len = strlen(footer);
    size_t body_cap = cap > footer_len + 1 ? cap - footer_len - 1 : 0;
    size_t take = limit < body_cap ? limit : body_cap;
    memcpy(out, full + off, take);
    memcpy(out + take, footer, footer_len);
    out[take + footer_len] = '\0';
}

int memtree_exec_read(const xellm_memtree *mt, const char *path, int start, int count,
                      const char *parts, int max_chars, int char_offset,
                      char *out, size_t cap) {
    if (!mt || !out || cap == 0) return 1;
    if (max_chars <= 0) max_chars = 1200;
    if (max_chars < 100) max_chars = 100;
    if (max_chars > 4000) max_chars = 4000;
    if (char_offset < 0) char_offset = 0;

    xellm_sbuf sb;
    xellm_sbuf_init(&sb);

    if (!path || !*path || strcmp(path, "tree") == 0 || strcmp(path, "overview") == 0) {
        xellm_sbuf_printf(&sb, "Tree (%d nodes, cur=%s):\n",
                        mt->n_nodes, mt->nodes[mt->cur_node].path_id);
        for (int i = 0; i < mt->n_nodes; i++) {
            const xellm_memtree_node *n = &mt->nodes[i];
            xellm_sbuf_printf(&sb, "- %s [%s]", n->path_id,
                            n->is_active ? "active" : "abandoned");
            if (i == mt->cur_node) xellm_sbuf_puts(&sb, " *cur");
            if (n->ckpt_name) xellm_sbuf_printf(&sb, " ckpt='%s'", n->ckpt_name);
            if (n->n_children > 1) xellm_sbuf_printf(&sb, " children=%d", n->n_children);
            size_t total_ch = n->user_len + n->think_len + n->answer_len;
            xellm_sbuf_printf(&sb, " (%zu ch): ", total_ch);
            const char *prev = (n->answer_text && *n->answer_text) ? n->answer_text : n->user_text;
            mt_append_preview(&sb, prev, 64);
            xellm_sbuf_putc(&sb, '\n');
        }
        mt_apply_pagination(sb.data ? sb.data : "", sb.len, max_chars, char_offset, out, cap);
        xellm_sbuf_free(&sb);
        return 0;
    }

    int start_node = memtree_find_node(mt, path);
    if (start_node < 0) {
        snprintf(out, cap, "error: path '%s' not found in memory tree", path);
        xellm_sbuf_free(&sb);
        return 1;
    }

    /* Collect linear chain starting at start_node */
    int *chain = (int *)malloc((size_t)mt->n_nodes * sizeof(int));
    if (!chain) {
        xellm_sbuf_free(&sb);
        return 1;
    }
    int chain_len = 0;
    int cur = start_node;
    while (cur >= 0 && chain_len < mt->n_nodes) {
        chain[chain_len++] = cur;
        const xellm_memtree_node *n = &mt->nodes[cur];
        int next = -1;
        for (int i = 0; i < n->n_children; i++) {
            int cid = n->children[i];
            if (!mt->nodes[cid].is_branch_root) {
                next = cid;
                break;
            }
        }
        cur = next;
    }

    if (count <= 0) count = 2;
    if (count > 10) count = 10;

    int s_idx = 0;
    if (start == 0) start = 1;
    if (start < 0) {
        s_idx = chain_len + start;
        if (s_idx < 0) s_idx = 0;
    } else {
        s_idx = start - 1;
    }
    if (s_idx >= chain_len) {
        free(chain);
        xellm_sbuf_free(&sb);
        snprintf(out, cap, "(no turns at start=%d; branch has %d turn(s))", start, chain_len);
        return 0;
    }
    int e_idx = s_idx + count;
    if (e_idx > chain_len) e_idx = chain_len;

    int part_mask = mt_parse_parts(parts, MT_PART_USER | MT_PART_ANSWER);

    for (int k = s_idx; k < e_idx; k++) {
        const xellm_memtree_node *n = &mt->nodes[chain[k]];
        xellm_sbuf_printf(&sb, "=== node %s [%s]%s",
                        n->path_id,
                        n->is_active ? "active" : "abandoned",
                        n->ckpt_name ? " ckpt='" : "");
        if (n->ckpt_name) xellm_sbuf_printf(&sb, "%s'", n->ckpt_name);
        xellm_sbuf_puts(&sb, " ===\n");

        if ((part_mask & MT_PART_USER) && n->user_text && *n->user_text) {
            xellm_sbuf_printf(&sb, "[user]\n%s\n", n->user_text);
        }
        if ((part_mask & MT_PART_THINK) && n->think_text && *n->think_text) {
            xellm_sbuf_printf(&sb, "[think]\n%s\n", n->think_text);
        }
        if ((part_mask & MT_PART_TOOLS) && n->n_tool_calls > 0) {
            xellm_sbuf_puts(&sb, "[tools]\n");
            for (int t = 0; t < n->n_tool_calls; t++) {
                xellm_sbuf_printf(&sb, "- %s(%s)\n", n->tool_calls[t].func_name, n->tool_calls[t].summary);
            }
        }
        if ((part_mask & MT_PART_TOOL_RESULTS) && n->n_tool_results > 0) {
            xellm_sbuf_puts(&sb, "[tool_results]\n");
            for (int t = 0; t < n->n_tool_results; t++) {
                xellm_sbuf_printf(&sb, "- %s -> %s\n", n->tool_results[t].func_name, n->tool_results[t].text);
            }
        }
        if ((part_mask & MT_PART_ANSWER) && n->answer_text && *n->answer_text) {
            xellm_sbuf_printf(&sb, "[answer]\n%s\n", n->answer_text);
        }
    }

    free(chain);
    mt_apply_pagination(sb.data ? sb.data : "", sb.len, max_chars, char_offset, out, cap);
    xellm_sbuf_free(&sb);
    return 0;
}

static int mt_in_subtree(const xellm_memtree *mt, int node_idx, int root_idx) {
    int cur = node_idx;
    while (cur >= 0) {
        if (cur == root_idx) return 1;
        cur = mt->nodes[cur].parent_idx;
    }
    return 0;
}

static void mt_grep_field(const char *path_id, const char *part_name, const char *text,
                          const regex_t *re, int context_chars,
                          int *matches, int limit, xellm_sbuf *sb) {
    if (!text || !*text || *matches >= limit) return;
    regmatch_t m;
    if (regexec(re, text, 1, &m, 0) != 0) return;

    size_t len = strlen(text);
    size_t match_pos = (size_t)m.rm_so;
    size_t half = (size_t)context_chars / 2;
    size_t snip_start = match_pos > half ? match_pos - half : 0;
    size_t snip_end = snip_start + (size_t)context_chars;
    if (snip_end > len) snip_end = len;

    xellm_sbuf_printf(sb, "[%s | %s | @%zu] ", path_id, part_name, match_pos);
    if (snip_start > 0) xellm_sbuf_puts(sb, "...");
    for (size_t i = snip_start; i < snip_end; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c == '\r' || c == '\n' || c == '\t') xellm_sbuf_putc(sb, ' ');
        else xellm_sbuf_putc(sb, (char)c);
    }
    if (snip_end < len) xellm_sbuf_puts(sb, "...");
    xellm_sbuf_putc(sb, '\n');
    (*matches)++;
}

int memtree_exec_grep(const xellm_memtree *mt, const char *pattern, const char *scope,
                      const char *parts, int limit, int context_chars, int ignore_case,
                      char *out, size_t cap) {
    if (!mt || !out || cap == 0) return 1;
    if (!pattern || !*pattern) {
        snprintf(out, cap, "error: pattern must be non-empty");
        return 1;
    }

    regex_t re;
    int cflags = REG_EXTENDED | (ignore_case ? REG_ICASE : 0);
    int rc = regcomp(&re, pattern, cflags);
    if (rc != 0) {
        char rerr[128];
        regerror(rc, &re, rerr, sizeof(rerr));
        snprintf(out, cap, "error: invalid regex '%s': %s", pattern, rerr);
        return 1;
    }

    int scope_mode = 0; /* 0=all, 1=active, 2=abandoned, 3=subtree */
    int scope_root = -1;
    if (scope && *scope && strcmp(scope, "all") != 0) {
        if (strcmp(scope, "active") == 0) {
            scope_mode = 1;
        } else if (strcmp(scope, "abandoned") == 0) {
            scope_mode = 2;
        } else {
            scope_root = memtree_find_node(mt, scope);
            if (scope_root < 0) {
                regfree(&re);
                snprintf(out, cap, "error: grep scope '%s' not found", scope);
                return 1;
            }
            scope_mode = 3;
        }
    }

    if (limit <= 0) limit = 10;
    if (limit > 25) limit = 25;
    if (context_chars <= 0) context_chars = 120;
    if (context_chars < 40) context_chars = 40;
    if (context_chars > 400) context_chars = 400;

    int part_mask = mt_parse_parts(parts, MT_PART_USER | MT_PART_ANSWER | MT_PART_THINK);

    xellm_sbuf sb;
    xellm_sbuf_init(&sb);
    int matches = 0;

    for (int i = 0; i < mt->n_nodes && matches < limit; i++) {
        const xellm_memtree_node *n = &mt->nodes[i];
        if (scope_mode == 1 && !n->is_active) continue;
        if (scope_mode == 2 && n->is_active) continue;
        if (scope_mode == 3 && !mt_in_subtree(mt, i, scope_root)) continue;

        if (part_mask & MT_PART_USER) {
            mt_grep_field(n->path_id, "user", n->user_text, &re, context_chars, &matches, limit, &sb);
        }
        if (part_mask & MT_PART_THINK) {
            mt_grep_field(n->path_id, "think", n->think_text, &re, context_chars, &matches, limit, &sb);
        }
        if (part_mask & MT_PART_ANSWER) {
            mt_grep_field(n->path_id, "answer", n->answer_text, &re, context_chars, &matches, limit, &sb);
        }
        if (part_mask & MT_PART_TOOLS) {
            for (int t = 0; t < n->n_tool_calls && matches < limit; t++) {
                mt_grep_field(n->path_id, "tools", n->tool_calls[t].summary, &re,
                              context_chars, &matches, limit, &sb);
            }
        }
        if (part_mask & MT_PART_TOOL_RESULTS) {
            for (int t = 0; t < n->n_tool_results && matches < limit; t++) {
                mt_grep_field(n->path_id, "tool_results", n->tool_results[t].text, &re,
                              context_chars, &matches, limit, &sb);
            }
        }
    }

    regfree(&re);
    if (matches == 0) {
        snprintf(out, cap, "no matches for '%s'", pattern);
    } else {
        if (matches >= limit) xellm_sbuf_printf(&sb, "(limit %d reached)\n", limit);
        snprintf(out, cap, "%s", sb.data ? sb.data : "");
    }
    xellm_sbuf_free(&sb);
    return 0;
}

static void mt_render_node_rec(const xellm_memtree *mt, int idx, int depth, int use_color, xellm_sbuf *sb) {
    const xellm_memtree_node *n = &mt->nodes[idx];
    for (int d = 0; d < depth; d++) xellm_sbuf_puts(sb, "  ");

    const char *c_reset = use_color ? "\033[0m" : "";
    const char *c_node  = use_color ? (n->is_active ? "\033[1;32m" : "\033[90m") : "";
    const char *c_ckpt  = use_color ? "\033[33m" : "";

    xellm_sbuf_printf(sb, "%s%s%s", c_node, n->path_id, c_reset);
    if (idx == mt->cur_node) xellm_sbuf_puts(sb, " *");
    if (n->ckpt_name) xellm_sbuf_printf(sb, " %s[%s]%s", c_ckpt, n->ckpt_name, c_reset);
    if (n->ck) xellm_sbuf_puts(sb, " (kv)");
    if (!n->is_active) xellm_sbuf_puts(sb, " [abandoned]");

    const char *prev = (n->answer_text && *n->answer_text) ? n->answer_text : n->user_text;
    if (prev && *prev) {
        xellm_sbuf_puts(sb, " - ");
        mt_append_preview(sb, prev, 48);
    }
    xellm_sbuf_putc(sb, '\n');

    for (int i = 0; i < n->n_children; i++) {
        mt_render_node_rec(mt, n->children[i], depth + 1, use_color, sb);
    }
}

int memtree_render_tree_pretty(const xellm_memtree *mt, int use_color, char *out, size_t cap) {
    if (!mt || !out || cap == 0) return -1;
    xellm_sbuf sb;
    xellm_sbuf_init(&sb);
    mt_render_node_rec(mt, 0, 0, use_color, &sb);
    int n = snprintf(out, cap, "%s", sb.data ? sb.data : "");
    xellm_sbuf_free(&sb);
    return n;
}
