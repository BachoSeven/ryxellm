#define _GNU_SOURCE
#include "tools_int.h"
#include <ctype.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void diff_buf_append(char *out, size_t cap, size_t *pos, const char *s, size_t len) {
    if (!out || cap == 0 || *pos >= cap - 1) return;
    size_t avail = (cap - 1) - *pos;
    size_t n = len < avail ? len : avail;
    if (n > 0) {
        memcpy(out + *pos, s, n);
        *pos += n;
    }
    out[*pos] = '\0';
}

void diff_buf_printf(char *out, size_t cap, size_t *pos, const char *fmt, ...) {
    if (!out || cap == 0 || *pos >= cap - 1) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(out + *pos, cap - *pos, fmt, ap);
    va_end(ap);
    if (n > 0) {
        size_t adv = (size_t)n;
        if (adv >= cap - *pos) *pos = cap - 1;
        else *pos += adv;
    }
}

int diff_split_lines_view(const char *data, size_t len, const char ***out_ptrs, size_t **out_lens) {
    int cap = 32, cnt = 0;
    const char **ptrs = malloc((size_t)cap * sizeof(char *));
    size_t *lens = malloc((size_t)cap * sizeof(size_t));
    if (!ptrs || !lens) { free(ptrs); free(lens); return -1; }
    size_t i = 0;
    while (i < len) {
        size_t s = i;
        while (i < len && data[i] != '\n') i++;
        size_t l = i - s;
        if (i < len && data[i] == '\n') i++;
        if (cnt >= cap) {
            cap *= 2;
            const char **np = realloc(ptrs, (size_t)cap * sizeof(char *));
            size_t *nl = realloc(lens, (size_t)cap * sizeof(size_t));
            if (!np || !nl) { free(np ? np : ptrs); free(nl ? nl : lens); return -1; }
            ptrs = np;
            lens = nl;
        }
        ptrs[cnt] = data + s;
        lens[cnt] = l;
        cnt++;
    }
    *out_ptrs = ptrs;
    *out_lens = lens;
    return cnt;
}

typedef struct {
    const char *ptr;
    size_t len;
} diff_tok;

static int is_word_ch(unsigned char c) {
    return isalnum(c) || c == '_';
}

static int tokenize_diff_line(const char *line, size_t len, diff_tok **out_toks) {
    int cap = 32, cnt = 0;
    diff_tok *toks = malloc((size_t)cap * sizeof(diff_tok));
    if (!toks) return -1;
    size_t i = 0;
    while (i < len) {
        size_t s = i;
        unsigned char c = (unsigned char)line[i];
        if (is_word_ch(c)) {
            while (i < len && is_word_ch((unsigned char)line[i])) i++;
        } else if (c == ' ' || c == '\t') {
            while (i < len && (line[i] == ' ' || line[i] == '\t')) i++;
        } else {
            i++;
            while (i < len && ((unsigned char)line[i] & 0xC0) == 0x80) i++;
        }
        if (cnt >= cap) {
            cap *= 2;
            diff_tok *nt = realloc(toks, (size_t)cap * sizeof(diff_tok));
            if (!nt) { free(toks); return -1; }
            toks = nt;
        }
        toks[cnt].ptr = line + s;
        toks[cnt].len = i - s;
        cnt++;
    }
    *out_toks = toks;
    return cnt;
}

static int diff_tok_eq(const diff_tok *a, const diff_tok *b) {
    return a->len == b->len && memcmp(a->ptr, b->ptr, a->len) == 0;
}

static void word_lcs_mask(const diff_tok *a, int na, const diff_tok *b, int nb,
                          unsigned char *mask_a, unsigned char *mask_b) {
    memset(mask_a, 0, (size_t)na);
    memset(mask_b, 0, (size_t)nb);
    int p = 0;
    while (p < na && p < nb && diff_tok_eq(&a[p], &b[p])) {
        mask_a[p] = 1;
        mask_b[p] = 1;
        p++;
    }
    int ea = na, eb = nb;
    while (ea > p && eb > p && diff_tok_eq(&a[ea - 1], &b[eb - 1])) {
        ea--;
        eb--;
        mask_a[ea] = 1;
        mask_b[eb] = 1;
    }
    int ma = ea - p, mb = eb - p;
    if (ma <= 0 || mb <= 0) return;
    if ((size_t)ma * (size_t)mb > 16384) return;

    int stride = mb + 1;
    int *dp = calloc((size_t)(ma + 1) * (size_t)stride, sizeof(int));
    if (!dp) return;
    for (int i = ma - 1; i >= 0; i--) {
        for (int j = mb - 1; j >= 0; j--) {
            if (diff_tok_eq(&a[p + i], &b[p + j])) {
                dp[i * stride + j] = 1 + dp[(i + 1) * stride + (j + 1)];
            } else {
                int v1 = dp[(i + 1) * stride + j];
                int v2 = dp[i * stride + (j + 1)];
                dp[i * stride + j] = v1 >= v2 ? v1 : v2;
            }
        }
    }
    int i = 0, j = 0;
    while (i < ma && j < mb) {
        if (diff_tok_eq(&a[p + i], &b[p + j])) {
            mask_a[p + i] = 1;
            mask_b[p + j] = 1;
            i++;
            j++;
        } else if (dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
            i++;
        } else {
            j++;
        }
    }
    free(dp);
}

static void emit_diff_change_line(char *out, size_t cap, size_t *pos,
                                  int line_no, int num_w, int is_del,
                                  const char *line, size_t len,
                                  const diff_tok *toks, int n_toks,
                                  const unsigned char *mask,
                                  int is_light, int use_color) {
    char sign = is_del ? '-' : '+';
    if (!use_color) {
        diff_buf_printf(out, cap, pos, "%*d %c", num_w, line_no, sign);
        diff_buf_append(out, cap, pos, line, len);
        diff_buf_append(out, cap, pos, "\n", 1);
        return;
    }

    const char *sign_col = is_del ? "\033[31m" : "\033[32m";
    const char *base_bg = is_del
        ? (is_light ? "\033[48;2;255;220;220;38;2;55;15;15m" : "\033[48;2;72;28;28;38;2;245;215;215m")
        : (is_light ? "\033[48;2;218;245;218;38;2;15;55;15m" : "\033[48;2;24;68;32;38;2;215;245;215m");
    const char *hl_seq = is_del
        ? (is_light ? "\033[48;2;255;140;140;38;2;30;0;0m\033[1m" : "\033[48;2;145;45;45;38;2;255;245;245m\033[1m")
        : (is_light ? "\033[48;2;130;220;130;38;2;0;30;0m\033[1m" : "\033[48;2;42;130;58;38;2;240;255;240m\033[1m");

    diff_buf_printf(out, cap, pos, "\033[2m%*d \033[0m%s%c\033[0m%s",
                    num_w, line_no, sign_col, sign, base_bg);

    if (toks && mask && n_toks > 0) {
        int in_hl = 0;
        for (int t = 0; t < n_toks; t++) {
            int want_hl = (mask[t] == 0);
            if (want_hl && !in_hl) {
                diff_buf_append(out, cap, pos, hl_seq, strlen(hl_seq));
                in_hl = 1;
            } else if (!want_hl && in_hl) {
                diff_buf_append(out, cap, pos, "\033[22m", 5);
                diff_buf_append(out, cap, pos, base_bg, strlen(base_bg));
                in_hl = 0;
            }
            diff_buf_append(out, cap, pos, toks[t].ptr, toks[t].len);
        }
    } else {
        diff_buf_append(out, cap, pos, line, len);
    }
    diff_buf_append(out, cap, pos, "\033[0m\n", 5);
}

static void emit_paired_diff_block(char *out, size_t cap, size_t *pos,
                                   const char **old_p, const size_t *old_l,
                                   const int *del_idxs, int n_del,
                                   const char **new_p, const size_t *new_l,
                                   const int *ins_idxs, int n_ins,
                                   int start_line_offset, int num_w,
                                   int is_light, int use_color,
                                   int max_lines, int *emitted_lines,
                                   int *truncated) {
    int n_pairs = n_del < n_ins ? n_del : n_ins;
    diff_tok **del_toks = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(diff_tok *)) : NULL;
    int *del_nt = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(int)) : NULL;
    unsigned char **del_masks = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(unsigned char *)) : NULL;
    diff_tok **ins_toks = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(diff_tok *)) : NULL;
    int *ins_nt = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(int)) : NULL;
    unsigned char **ins_masks = n_pairs > 0 ? calloc((size_t)n_pairs, sizeof(unsigned char *)) : NULL;

    if (use_color && n_pairs > 0 && del_toks && del_nt && del_masks && ins_toks && ins_nt && ins_masks) {
        for (int k = 0; k < n_pairs; k++) {
            int oi = del_idxs[k];
            int ni = ins_idxs[k];
            int na = tokenize_diff_line(old_p[oi], old_l[oi], &del_toks[k]);
            int nb = tokenize_diff_line(new_p[ni], new_l[ni], &ins_toks[k]);
            if (na > 0 && nb > 0) {
                del_nt[k] = na;
                ins_nt[k] = nb;
                del_masks[k] = malloc((size_t)na);
                ins_masks[k] = malloc((size_t)nb);
                if (del_masks[k] && ins_masks[k]) {
                    word_lcs_mask(del_toks[k], na, ins_toks[k], nb, del_masks[k], ins_masks[k]);
                } else {
                    free(del_masks[k]); del_masks[k] = NULL;
                    free(ins_masks[k]); ins_masks[k] = NULL;
                }
            }
        }
    }

    for (int k = 0; k < n_del; k++) {
        if (max_lines > 0 && *emitted_lines >= max_lines) { *truncated = 1; break; }
        int oi = del_idxs[k];
        if (k < n_pairs && del_masks && del_masks[k]) {
            emit_diff_change_line(out, cap, pos, start_line_offset + oi, num_w, 1,
                                  old_p[oi], old_l[oi], del_toks[k], del_nt[k], del_masks[k],
                                  is_light, use_color);
        } else {
            emit_diff_change_line(out, cap, pos, start_line_offset + oi, num_w, 1,
                                  old_p[oi], old_l[oi], NULL, 0, NULL, is_light, use_color);
        }
        (*emitted_lines)++;
    }

    if (!*truncated) {
        for (int k = 0; k < n_ins; k++) {
            if (max_lines > 0 && *emitted_lines >= max_lines) { *truncated = 1; break; }
            int ni = ins_idxs[k];
            if (k < n_pairs && ins_masks && ins_masks[k]) {
                emit_diff_change_line(out, cap, pos, start_line_offset + ni, num_w, 0,
                                      new_p[ni], new_l[ni], ins_toks[k], ins_nt[k], ins_masks[k],
                                      is_light, use_color);
            } else {
                emit_diff_change_line(out, cap, pos, start_line_offset + ni, num_w, 0,
                                      new_p[ni], new_l[ni], NULL, 0, NULL, is_light, use_color);
            }
            (*emitted_lines)++;
        }
    }

    for (int k = 0; k < n_pairs; k++) {
        if (del_toks) free(del_toks[k]);
        if (del_masks) free(del_masks[k]);
        if (ins_toks) free(ins_toks[k]);
        if (ins_masks) free(ins_masks[k]);
    }
    free(del_toks); free(del_nt); free(del_masks);
    free(ins_toks); free(ins_nt); free(ins_masks);
}

static uint64_t hash_diff_line(const char *s, size_t len) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int diff_compute_line_ops(const char **old_p, const size_t *old_l, int n_old,
                          const char **new_p, const size_t *new_l, int n_new,
                          diff_op **out_ops) {
    int p = 0;
    while (p < n_old && p < n_new && old_l[p] == new_l[p] &&
           memcmp(old_p[p], new_p[p], old_l[p]) == 0) {
        p++;
    }
    int eo = n_old, en = n_new;
    while (eo > p && en > p && old_l[eo - 1] == new_l[en - 1] &&
           memcmp(old_p[eo - 1], new_p[en - 1], old_l[eo - 1]) == 0) {
        eo--;
        en--;
    }

    int m = eo - p, n = en - p;
    int max_ops = n_old + n_new;
    diff_op *ops = malloc((size_t)(max_ops > 0 ? max_ops : 1) * sizeof(diff_op));
    if (!ops) return -1;
    int n_ops = 0;

    for (int i = 0; i < p; i++) ops[n_ops++] = (diff_op){ DIFF_OP_EQ, i, i };

    if (m > 0 && n > 0 && (size_t)m * (size_t)n <= 2000000) {
        uint64_t *ho = malloc((size_t)m * sizeof(uint64_t));
        uint64_t *hn = malloc((size_t)n * sizeof(uint64_t));
        int stride = n + 1;
        int *dp = calloc((size_t)(m + 1) * (size_t)stride, sizeof(int));
        if (ho && hn && dp) {
            for (int i = 0; i < m; i++) ho[i] = hash_diff_line(old_p[p + i], old_l[p + i]);
            for (int j = 0; j < n; j++) hn[j] = hash_diff_line(new_p[p + j], new_l[p + j]);
            for (int i = m - 1; i >= 0; i--) {
                for (int j = n - 1; j >= 0; j--) {
                    if (ho[i] == hn[j] && old_l[p + i] == new_l[p + j] &&
                        memcmp(old_p[p + i], new_p[p + j], old_l[p + i]) == 0) {
                        dp[i * stride + j] = 1 + dp[(i + 1) * stride + (j + 1)];
                    } else {
                        int v1 = dp[(i + 1) * stride + j];
                        int v2 = dp[i * stride + (j + 1)];
                        dp[i * stride + j] = v1 >= v2 ? v1 : v2;
                    }
                }
            }
            int i = 0, j = 0;
            while (i < m && j < n) {
                if (ho[i] == hn[j] && old_l[p + i] == new_l[p + j] &&
                    memcmp(old_p[p + i], new_p[p + j], old_l[p + i]) == 0) {
                    ops[n_ops++] = (diff_op){ DIFF_OP_EQ, p + i, p + j };
                    i++;
                    j++;
                } else if (dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
                    ops[n_ops++] = (diff_op){ DIFF_OP_DEL, p + i, -1 };
                    i++;
                } else {
                    ops[n_ops++] = (diff_op){ DIFF_OP_INS, -1, p + j };
                    j++;
                }
            }
            while (i < m) { ops[n_ops++] = (diff_op){ DIFF_OP_DEL, p + i, -1 }; i++; }
            while (j < n) { ops[n_ops++] = (diff_op){ DIFF_OP_INS, -1, p + j }; j++; }
        } else {
            for (int i = 0; i < m; i++) ops[n_ops++] = (diff_op){ DIFF_OP_DEL, p + i, -1 };
            for (int j = 0; j < n; j++) ops[n_ops++] = (diff_op){ DIFF_OP_INS, -1, p + j };
        }
        free(ho);
        free(hn);
        free(dp);
    } else {
        for (int i = 0; i < m; i++) ops[n_ops++] = (diff_op){ DIFF_OP_DEL, p + i, -1 };
        for (int j = 0; j < n; j++) ops[n_ops++] = (diff_op){ DIFF_OP_INS, -1, p + j };
    }

    int suf_n = n_old - eo;
    for (int i = 0; i < suf_n; i++) {
        ops[n_ops++] = (diff_op){ DIFF_OP_EQ, eo + i, en + i };
    }
    *out_ops = ops;
    return n_ops;
}

int tools_format_diff_pretty(const char *path, const char *old_text, const char *new_text,
                             int is_new, int start_line_offset, int context_lines,
                             int is_light, int use_color, int max_lines,
                             char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    out[0] = '\0';
    if (!old_text) old_text = "";
    if (!new_text) new_text = "";
    if (start_line_offset <= 0) start_line_offset = 1;
    if (context_lines < 0) context_lines = 0;

    const char **old_p = NULL, **new_p = NULL;
    size_t *old_l = NULL, *new_l = NULL;
    int n_old = diff_split_lines_view(old_text, strlen(old_text), &old_p, &old_l);
    int n_new = diff_split_lines_view(new_text, strlen(new_text), &new_p, &new_l);
    if (n_old < 0 || n_new < 0) {
        free(old_p); free(old_l); free(new_p); free(new_l);
        return 0;
    }

    diff_op *ops = NULL;
    int n_ops = diff_compute_line_ops(old_p, old_l, n_old, new_p, new_l, n_new, &ops);
    if (n_ops < 0) {
        free(old_p); free(old_l); free(new_p); free(new_l);
        return 0;
    }

    int added = 0, removed = 0;
    for (int i = 0; i < n_ops; i++) {
        if (ops[i].kind == DIFF_OP_INS) added++;
        else if (ops[i].kind == DIFF_OP_DEL) removed++;
    }

    size_t pos = 0;
    if (path != NULL) {
        if (use_color) {
            if (is_new) {
                diff_buf_printf(out, cap, &pos,
                                "\033[1m%s\033[0m  \033[32m+%d\033[0m \033[31m-%d\033[0m \033[2m(new)\033[0m\n",
                                path, added, removed);
            } else {
                diff_buf_printf(out, cap, &pos,
                                "\033[1m%s\033[0m  \033[32m+%d\033[0m \033[31m-%d\033[0m\n",
                                path, added, removed);
            }
        } else {
            diff_buf_printf(out, cap, &pos, "%s  +%d -%d%s\n",
                            path, added, removed, is_new ? " (new)" : "");
        }
    }

    if (added == 0 && removed == 0) {
        free(ops);
        free(old_p); free(old_l); free(new_p); free(new_l);
        return (int)pos;
    }

    unsigned char *keep = calloc((size_t)(n_ops > 0 ? n_ops : 1), 1);
    if (!keep) {
        free(ops);
        free(old_p); free(old_l); free(new_p); free(new_l);
        return (int)pos;
    }
    for (int i = 0; i < n_ops; i++) {
        if (ops[i].kind != DIFF_OP_EQ) {
            int lo = i - context_lines;
            int hi = i + context_lines;
            if (lo < 0) lo = 0;
            if (hi >= n_ops) hi = n_ops - 1;
            for (int j = lo; j <= hi; j++) keep[j] = 1;
        }
    }

    int max_lno = start_line_offset + (n_old > n_new ? n_old : n_new);
    int num_w = 1;
    for (int v = max_lno; v >= 10; v /= 10) num_w++;
    if (num_w < 3) num_w = 3;

    int total_kept_lines = 0;
    {
        int prev_kept = 0, any = 0;
        for (int i = 0; i < n_ops; i++) {
            if (!keep[i]) { prev_kept = 0; continue; }
            if (any && !prev_kept) total_kept_lines++;
            total_kept_lines++;
            any = 1;
            prev_kept = 1;
        }
    }

    int emitted_lines = 0;
    int truncated = 0;
    int emitted_hunk = 0;
    int skipped_since_last = 0;

    for (int i = 0; i < n_ops && !truncated; i++) {
        if (!keep[i]) {
            if (emitted_hunk) skipped_since_last = 1;
            continue;
        }
        if (emitted_hunk && skipped_since_last) {
            if (max_lines > 0 && emitted_lines >= max_lines) { truncated = 1; break; }
            if (use_color) diff_buf_append(out, cap, &pos, "\033[2m   \xc2\xb7\xc2\xb7\xc2\xb7\033[0m\n", 18);
            else diff_buf_append(out, cap, &pos, "   \xc2\xb7\xc2\xb7\xc2\xb7\n", 10);
            emitted_lines++;
            skipped_since_last = 0;
        }
        emitted_hunk = 1;

        if (ops[i].kind == DIFF_OP_EQ) {
            if (max_lines > 0 && emitted_lines >= max_lines) { truncated = 1; break; }
            int lno = start_line_offset + ops[i].new_idx;
            if (use_color) diff_buf_printf(out, cap, &pos, "\033[2m%*d \033[0m ", num_w, lno);
            else diff_buf_printf(out, cap, &pos, "%*d  ", num_w, lno);
            diff_buf_append(out, cap, &pos, new_p[ops[i].new_idx], new_l[ops[i].new_idx]);
            diff_buf_append(out, cap, &pos, "\n", 1);
            emitted_lines++;
        } else {
            int d0 = i;
            while (i < n_ops && ops[i].kind == DIFF_OP_DEL) i++;
            int d1 = i;
            int a0 = i;
            while (i < n_ops && ops[i].kind == DIFF_OP_INS) i++;
            int a1 = i;
            i--;

            int nd = d1 - d0, na = a1 - a0;
            int *d_idxs = nd > 0 ? malloc((size_t)nd * sizeof(int)) : NULL;
            int *a_idxs = na > 0 ? malloc((size_t)na * sizeof(int)) : NULL;
            for (int k = 0; k < nd; k++) if (d_idxs) d_idxs[k] = ops[d0 + k].old_idx;
            for (int k = 0; k < na; k++) if (a_idxs) a_idxs[k] = ops[a0 + k].new_idx;

            emit_paired_diff_block(out, cap, &pos,
                                   old_p, old_l, d_idxs, nd,
                                   new_p, new_l, a_idxs, na,
                                   start_line_offset, num_w, is_light, use_color,
                                   max_lines, &emitted_lines, &truncated);
            free(d_idxs);
            free(a_idxs);
        }
    }

    if (truncated && total_kept_lines > emitted_lines) {
        int rem = total_kept_lines - emitted_lines;
        if (use_color) {
            diff_buf_printf(out, cap, &pos, "\033[2m   \xe2\x80\xa6 (+%d more line%s)\033[0m\n",
                            rem, rem == 1 ? "" : "s");
        } else {
            diff_buf_printf(out, cap, &pos, "   \xe2\x80\xa6 (+%d more line%s)\n",
                            rem, rem == 1 ? "" : "s");
        }
    }

    free(keep);
    free(ops);
    free(old_p); free(old_l); free(new_p); free(new_l);
    return (int)pos;
}

int tools_vfs_diff(char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    int count = 0;
    vfs_entry *entries = vfs_entries(NULL, &count);
    if (count == 0) {
        snprintf(out, cap, "No pending writes.\n");
        return 0;
    }
    size_t pos = 0;
    for (int i = 0; i < count && pos + 64 < cap; i++) {
        vfs_entry *ve = &entries[i];
        int n = snprintf(out + pos, cap - pos, "--- %s%s\n+++ b/%s\n",
                         ve->existed_on_disk ? "a/" : "",
                         ve->existed_on_disk ? ve->path : "/dev/null",
                         ve->path);
        if (n > 0) pos += (size_t)n;
        if (pos + 32 >= cap) break;

        const char **new_p = NULL;
        size_t *new_l = NULL;
        int n_new = diff_split_lines_view(ve->data, ve->len, &new_p, &new_l);

        if (!ve->existed_on_disk) {
            for (int j = 0; j < n_new && pos + 32 < cap; j++) {
                n = snprintf(out + pos, cap - pos, "+%.*s\n", (int)new_l[j], new_p[j]);
                if (n > 0) pos += (size_t)n;
            }
        } else {
            char *old_data = NULL;
            size_t old_len = 0;
            if (vfs_read_disk_all(ve->path, &old_data, &old_len) == 0) {
                const char **old_p = NULL;
                size_t *old_l = NULL;
                int n_old = diff_split_lines_view(old_data, old_len, &old_p, &old_l);
                int max_n = n_old > n_new ? n_old : n_new;
                int p_old = 0, p_new = 0;
                while (p_old < n_old && p_new < n_new &&
                       old_l[p_old] == new_l[p_new] &&
                       memcmp(old_p[p_old], new_p[p_new], old_l[p_old]) == 0) {
                    p_old++;
                    p_new++;
                }
                int e_old = n_old, e_new = n_new;
                while (e_old > p_old && e_new > p_new &&
                       old_l[e_old - 1] == new_l[e_new - 1] &&
                       memcmp(old_p[e_old - 1], new_p[e_new - 1], old_l[e_old - 1]) == 0) {
                    e_old--;
                    e_new--;
                }
                if (p_old == e_old && p_new == e_new) {
                    n = snprintf(out + pos, cap - pos, "  (no changes, %d lines)\n", max_n);
                    if (n > 0) pos += (size_t)n;
                } else {
                    n = snprintf(out + pos, cap - pos, "@@ -%d,%d +%d,%d @@\n",
                                 p_old + 1, e_old - p_old, p_new + 1, e_new - p_new);
                    if (n > 0) pos += (size_t)n;
                    for (int j = p_old; j < e_old && pos + 32 < cap; j++) {
                        n = snprintf(out + pos, cap - pos, "-%.*s\n", (int)old_l[j], old_p[j]);
                        if (n > 0) pos += (size_t)n;
                    }
                    for (int j = p_new; j < e_new && pos + 32 < cap; j++) {
                        n = snprintf(out + pos, cap - pos, "+%.*s\n", (int)new_l[j], new_p[j]);
                        if (n > 0) pos += (size_t)n;
                    }
                }
                free(old_p);
                free(old_l);
                free(old_data);
            } else {
                for (int j = 0; j < n_new && pos + 32 < cap; j++) {
                    n = snprintf(out + pos, cap - pos, "+%.*s\n", (int)new_l[j], new_p[j]);
                    if (n > 0) pos += (size_t)n;
                }
            }
        }
        free(new_p);
        free(new_l);
    }
    if (pos + 64 >= cap && cap > 32) {
        snprintf(out + cap - 32, 32, "\n... [diff truncated]\n");
    }
    return count;
}

int tools_vfs_diff_pretty(int is_light, int use_color, char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    int count = 0;
    vfs_entry *entries = vfs_entries(NULL, &count);
    if (count == 0) {
        snprintf(out, cap, "%sNo pending writes.%s\n",
                 use_color ? "\033[2m" : "", use_color ? "\033[0m" : "");
        return 0;
    }
    size_t pos = 0;
    for (int i = 0; i < count && pos + 64 < cap; i++) {
        vfs_entry *ve = &entries[i];
        if (i > 0) diff_buf_append(out, cap, &pos, "\n", 1);

        char *old_data = NULL;
        size_t old_len = 0;
        if (ve->existed_on_disk) {
            (void)vfs_read_disk_all(ve->path, &old_data, &old_len);
        }
        int n = tools_format_diff_pretty(ve->path,
                                         old_data ? old_data : "",
                                         ve->data ? ve->data : "",
                                         !ve->existed_on_disk,
                                         1, 2, is_light, use_color, 0,
                                         out + pos, cap - pos);
        if (n > 0) pos += (size_t)n;
        free(old_data);
    }
    if (pos + 64 >= cap && cap > 32) {
        snprintf(out + cap - 32, 32, "\n... [diff truncated]\n");
    }
    return count;
}

int tools_vfs_apply_pretty(int use_color, char *out, size_t cap) {
    int count = 0;
    vfs_entry *entries = vfs_entries(NULL, &count);
    if (count == 0) {
        if (out && cap > 0) snprintf(out, cap, "No pending writes to apply.\n");
        return 0;
    }
    size_t pos = 0;
    int applied = 0;
    for (int i = 0; i < count; i++) {
        vfs_entry *ve = &entries[i];
        int added = 0, removed = 0;
        if (out && cap > pos + 1) {
            if (!ve->existed_on_disk) {
                added = vfs_count_buf_lines(ve->data, ve->len);
            } else {
                char *old_data = NULL;
                size_t old_len = 0;
                if (vfs_read_disk_all(ve->path, &old_data, &old_len) == 0) {
                    const char **old_p = NULL, **new_p = NULL;
                    size_t *old_l = NULL, *new_l = NULL;
                    int n_old = diff_split_lines_view(old_data, old_len, &old_p, &old_l);
                    int n_new = diff_split_lines_view(ve->data ? ve->data : "", ve->len, &new_p, &new_l);
                    if (n_old >= 0 && n_new >= 0) {
                        diff_op *ops = NULL;
                        int n_ops = diff_compute_line_ops(old_p, old_l, n_old, new_p, new_l, n_new, &ops);
                        for (int k = 0; k < n_ops; k++) {
                            if (ops[k].kind == DIFF_OP_INS) added++;
                            else if (ops[k].kind == DIFF_OP_DEL) removed++;
                        }
                        free(ops);
                    }
                    free(old_p); free(old_l); free(new_p); free(new_l);
                    free(old_data);
                } else {
                    added = vfs_count_buf_lines(ve->data, ve->len);
                }
            }
        }
        if (vfs_write_entry_to_disk(ve, out, cap) != 0) return -1;
        applied++;
        if (out && cap > pos + 1) {
            const char *tag = ve->existed_on_disk ? "modified" : "new";
            if (use_color) {
                diff_buf_printf(out, cap, &pos,
                                "\033[32m\xe2\x9c\x93\033[0m \033[1m%s\033[0m  \033[32m+%d\033[0m \033[31m-%d\033[0m \033[2m(%s)\033[0m\n",
                                ve->path, added, removed, tag);
            } else {
                diff_buf_printf(out, cap, &pos,
                                "\xe2\x9c\x93 %s  +%d -%d (%s)\n",
                                ve->path, added, removed, tag);
            }
        }
    }
    tools_vfs_discard();
    return applied;
}
