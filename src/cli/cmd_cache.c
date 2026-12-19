#define _GNU_SOURCE
#include "cli_commands.h"
#include "kv_cache.h"
#include "streamer.h"
#include "term.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    const char *reset;
    const char *bold;
    const char *dim;
    const char *accent;
    const char *badge_tq4;
    const char *badge_f16;
    const char *badge_f32;
    const char *bar_fill;
    const char *bar_empty;
    const char *preview;
    const char *tree;
} cache_palette;

static cache_palette make_palette(int tty, int is_light) {
    if (!tty) {
        cache_palette p = { "", "", "", "", "", "", "", "", "", "", "" };
        return p;
    }
    if (is_light) {
        cache_palette p = {
            .reset     = "\x1b[0m",
            .bold      = "\x1b[1m",
            .dim       = "\x1b[38;5;242m",
            .accent    = "\x1b[1;38;5;25m",
            .badge_tq4 = "\x1b[1;38;5;91m",
            .badge_f16 = "\x1b[1;38;5;30m",
            .badge_f32 = "\x1b[38;5;242m",
            .bar_fill  = "\x1b[38;5;25m",
            .bar_empty = "\x1b[38;5;250m",
            .preview   = "\x1b[2;38;5;244m",
            .tree      = "\x1b[38;5;246m",
        };
        return p;
    }
    cache_palette p = {
        .reset     = "\x1b[0m",
        .bold      = "\x1b[1m",
        .dim       = "\x1b[38;5;245m",
        .accent    = "\x1b[1;38;5;75m",
        .badge_tq4 = "\x1b[1;38;5;177m",
        .badge_f16 = "\x1b[1;38;5;80m",
        .badge_f32 = "\x1b[38;5;245m",
        .bar_fill  = "\x1b[38;5;75m",
        .bar_empty = "\x1b[38;5;238m",
        .preview   = "\x1b[2;38;5;244m",
        .tree      = "\x1b[38;5;240m",
    };
    return p;
}

static int get_term_cols(void) {
    struct winsize ws;
    if (isatty(STDOUT_FILENO) && ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 20)
        return (int)ws.ws_col;
    return 100;
}

static void fmt_bytes(uint64_t b, char *out, size_t cap) {
    if (b >= 1024ULL * 1024ULL * 1024ULL)
        snprintf(out, cap, "%.2f GiB", (double)b / (1024.0 * 1024.0 * 1024.0));
    else if (b >= 1024ULL * 1024ULL)
        snprintf(out, cap, "%.1f MiB", (double)b / (1024.0 * 1024.0));
    else if (b >= 1024ULL)
        snprintf(out, cap, "%.1f KiB", (double)b / 1024.0);
    else
        snprintf(out, cap, "%llu B", (unsigned long long)b);
}

static void fmt_age(uint64_t now_ns, uint64_t ts_ns, char *out, size_t cap) {
    if (ts_ns == 0 || ts_ns > now_ns) { snprintf(out, cap, "now"); return; }
    uint64_t sec = (now_ns - ts_ns) / 1000000000ULL;
    if (sec < 60) snprintf(out, cap, "%llus ago", (unsigned long long)sec);
    else if (sec < 3600) snprintf(out, cap, "%llum ago", (unsigned long long)(sec / 60));
    else if (sec < 86400) snprintf(out, cap, "%lluh ago", (unsigned long long)(sec / 3600));
    else snprintf(out, cap, "%llud ago", (unsigned long long)(sec / 86400));
}

static const char *fmt_kv_label(uint32_t fmt) {
    if (fmt == XELLM_KV_FMT_TQ4) return "TQ4";
    if (fmt == XELLM_KV_FMT_F16) return "F16";
    return "F32";
}

static const char *fmt_kv_color(const cache_palette *pal, uint32_t fmt) {
    if (fmt == XELLM_KV_FMT_TQ4) return pal->badge_tq4;
    if (fmt == XELLM_KV_FMT_F16) return pal->badge_f16;
    return pal->badge_f32;
}

static void print_truncated_utf8(const char *s, int max_cols) {
    if (!s || max_cols <= 0) return;
    int total_cols = 0;
    for (const unsigned char *q = (const unsigned char *)s; *q; ) {
        size_t clen = 1;
        if ((*q & 0xE0u) == 0xC0u) clen = 2;
        else if ((*q & 0xF0u) == 0xE0u) clen = 3;
        else if ((*q & 0xF8u) == 0xF0u) clen = 4;
        for (size_t k = 1; k < clen; k++) if (!q[k]) { clen = k; break; }
        q += clen;
        total_cols++;
    }
    if (total_cols <= max_cols) {
        fputs(s, stdout);
        return;
    }
    int cut = max_cols > 3 ? (max_cols - 3) : 0;
    int col = 0;
    const unsigned char *p = (const unsigned char *)s;
    while (*p && col < cut) {
        size_t clen = 1;
        if ((*p & 0xE0u) == 0xC0u) clen = 2;
        else if ((*p & 0xF0u) == 0xE0u) clen = 3;
        else if ((*p & 0xF8u) == 0xF0u) clen = 4;
        for (size_t k = 1; k < clen; k++) if (!p[k]) { clen = k; break; }
        fwrite(p, 1, clen, stdout);
        p += clen;
        col++;
    }
    fputs("...", stdout);
}

typedef struct {
    const xellm_kv_cache_entry_info *entries;
    uint32_t count;
    uint8_t *visited;
    uint64_t now_ns;
    int term_cols;
    cache_palette pal;
} cache_tree_printer;

static int cmp_child_idx(const xellm_kv_cache_entry_info *entries, uint32_t a, uint32_t b) {
    if (entries[a].pos_start != entries[b].pos_start)
        return entries[a].pos_start < entries[b].pos_start ? -1 : 1;
    if (entries[a].pos_end != entries[b].pos_end)
        return entries[a].pos_end < entries[b].pos_end ? -1 : 1;
    if (entries[a].last_used_ns != entries[b].last_used_ns)
        return entries[a].last_used_ns > entries[b].last_used_ns ? -1 : 1;
    return 0;
}

static void print_trie_children(cache_tree_printer *tp, uint64_t model_fp, uint32_t kv_fmt,
                                uint64_t parent_hash, const char *prefix, int prefix_cols) {
    uint32_t children[256];
    uint32_t n_child = 0;
    for (uint32_t i = 0; i < tp->count; i++) {
        const xellm_kv_cache_entry_info *e = &tp->entries[i];
        if (!tp->visited[i] && e->model_fingerprint == model_fp &&
            e->kv_format == kv_fmt && e->parent_hash == parent_hash) {
            if (n_child < 256) children[n_child++] = i;
        }
    }
    for (uint32_t i = 1; i < n_child; i++) {
        uint32_t key = children[i];
        uint32_t j = i;
        while (j > 0 && cmp_child_idx(tp->entries, key, children[j - 1]) < 0) {
            children[j] = children[j - 1];
            j--;
        }
        children[j] = key;
    }

    for (uint32_t ci = 0; ci < n_child; ci++) {
        uint32_t idx = children[ci];
        tp->visited[idx] = 1;
        const xellm_kv_cache_entry_info *e = &tp->entries[idx];
        int is_last = (ci + 1 == n_child);
        const char *branch = is_last ? "\xE2\x94\x94\xE2\x94\x80 " : "\xE2\x94\x9C\xE2\x94\x80 "; /* └─ / ├─ */

        char sz[32], age[32], meta[128];
        fmt_bytes(e->file_bytes, sz, sizeof(sz));
        fmt_age(tp->now_ns, e->last_used_ns, age, sizeof(age));
        uint32_t ntok = e->pos_end > e->pos_start ? (e->pos_end - e->pos_start) : 0;
        uint32_t disp_end = e->pos_end > e->pos_start ? (e->pos_end - 1u) : e->pos_start;
        int mlen = snprintf(meta, sizeof(meta), "[%u..%u] %ut · %s · %s",
                            e->pos_start, disp_end, ntok, sz, age);

        printf("  %s%s%s%s%s[%u..%u]%s %s%ut · %s · %s%s",
               tp->pal.tree, prefix, branch, tp->pal.reset,
               tp->pal.bold, e->pos_start, disp_end, tp->pal.reset,
               tp->pal.dim, ntok, sz, age, tp->pal.reset);

        if (e->preview[0]) {
            int used_cols = 2 + prefix_cols + 3 + mlen + 3;
            int avail = tp->term_cols - used_cols;
            if (avail >= 12) {
                printf("  %s\"", tp->pal.preview);
                print_truncated_utf8(e->preview, avail - 2);
                printf("\"%s", tp->pal.reset);
            }
        }
        putchar('\n');

        char next_prefix[512];
        size_t plen = strlen(prefix);
        const char *ext = is_last ? "   " : "\xE2\x94\x82  "; /* │   */
        size_t elen = strlen(ext);
        if (plen + elen < sizeof(next_prefix)) {
            memcpy(next_prefix, prefix, plen);
            memcpy(next_prefix + plen, ext, elen + 1);
            print_trie_children(tp, model_fp, kv_fmt, e->node_hash, next_prefix, prefix_cols + 3);
        }
    }
}

void usage_cache(FILE *f) {
    fprintf(f,
        "Usage: xellm cache [list|ls|clear] [options]\n\n"
        "Inspect or clear the global on-disk Prefix-Trie LRU KV cache.\n\n"
        "Subcommands:\n"
        "  list, ls              Show cached models, trie branches, sizes, and previews (default)\n"
        "  clear                 Delete all cached KV nodes and reset the manifest\n\n"
        "Options:\n"
        "      --kv-cache-dir PATH   Override KV cache directory (default ~/.cache/xellm/kv)\n"
        "      --kv-cache-max SIZE   Remember disk budget for this directory (initially 1G)\n"
        "      --theme MODE          Terminal theme: auto, light, dark (default auto)\n\n"
        "Example: xellm cache list --kv-cache-dir ~/.cache/xellm/kv\n");
}

int cmd_cache(int argc, char **argv) {
    const char *sub = "list";
    const char *dir_override = NULL;
    uint64_t max_bytes = 0;
    int theme_override = -1;

    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (is_help(a)) { usage_cache(stdout); return 0; }
        if (!strcmp(a, "list") || !strcmp(a, "ls")) {
            sub = "list";
        } else if (!strcmp(a, "clear")) {
            sub = a;
        } else if (!strcmp(a, "--kv-cache-dir") && i + 1 < argc) {
            dir_override = argv[++i];
        } else if (!strncmp(a, "--kv-cache-dir=", 15)) {
            dir_override = a + 15;
        } else if (!strcmp(a, "--kv-cache-max") && i + 1 < argc) {
            if (xellm_kv_cache_parse_size(argv[++i], &max_bytes) != 0) {
                fprintf(stderr, "error: invalid --kv-cache-max value\n");
                return 2;
            }
        } else if (!strncmp(a, "--kv-cache-max=", 15)) {
            if (xellm_kv_cache_parse_size(a + 15, &max_bytes) != 0) {
                fprintf(stderr, "error: invalid --kv-cache-max value\n");
                return 2;
            }
        } else if (!strcmp(a, "--theme") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "light")) theme_override = 1;
            else if (!strcmp(v, "dark")) theme_override = 0;
            else if (!strcmp(v, "auto")) theme_override = -1;
            else { fprintf(stderr, "error: invalid --theme '%s'\n", v); return 2; }
        } else if (!strncmp(a, "--theme=", 8)) {
            const char *v = a + 8;
            if (!strcmp(v, "light")) theme_override = 1;
            else if (!strcmp(v, "dark")) theme_override = 0;
            else if (!strcmp(v, "auto")) theme_override = -1;
            else { fprintf(stderr, "error: invalid --theme '%s'\n", v); return 2; }
        } else {
            fprintf(stderr, "error: unknown cache option '%s'\n", a);
            usage_cache(stderr);
            return 2;
        }
    }

    int tty = isatty(STDOUT_FILENO);
    int is_light = (theme_override >= 0) ? theme_override : (tty ? streamer_detect_light_theme() : 0);
    cache_palette pal = make_palette(tty, is_light);

    char dir_buf[4096];
    const char *dir = dir_override;
    if (!dir || !*dir) {
        if (xellm_kv_cache_default_dir(dir_buf, sizeof(dir_buf)) != 0) {
            fprintf(stderr, "error: failed to resolve default KV cache directory\n");
            return 1;
        }
        dir = dir_buf;
    }

    char disp_dir[4096];
    const char *pretty_dir = term_shorten_home(dir, disp_dir, sizeof(disp_dir));

    if (xellm_kv_cache_budget(dir, &max_bytes) != 0) {
        fprintf(stderr, "error: failed to access KV cache budget at %s\n", pretty_dir);
        return 1;
    }

    if (!strcmp(sub, "clear")) {
        uint32_t removed = 0;
        uint64_t freed = 0;
        if (xellm_kv_cache_clear(dir, &removed, &freed) != 0) {
            fprintf(stderr, "error: failed to clear KV cache at %s\n", pretty_dir);
            return 1;
        }
        char freed_str[32];
        fmt_bytes(freed, freed_str, sizeof(freed_str));
        printf("%sKV cache cleared%s %s(%u nodes, %s freed, %s)%s\n",
               pal.accent, pal.reset, pal.dim, removed, freed_str, pretty_dir, pal.reset);
        return 0;
    }

    xellm_kv_cache_entry_info *entries = NULL;
    uint32_t count = 0;
    uint64_t total_bytes = 0;
    if (xellm_kv_cache_list(dir, &entries, &count, &total_bytes) != 0) {
        fprintf(stderr, "error: failed to read KV cache at %s\n", pretty_dir);
        return 1;
    }

    /* Count distinct (model_fingerprint, kv_format) groups */
    typedef struct {
        uint64_t model_fp;
        uint32_t kv_fmt;
        uint32_t n_nodes;
        uint64_t bytes;
        uint64_t newest_ns;
        char     model_name[64];
    } cache_group;

    cache_group groups[128];
    uint32_t n_groups = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t g = n_groups;
        for (uint32_t k = 0; k < n_groups; k++) {
            if (groups[k].model_fp == entries[i].model_fingerprint &&
                groups[k].kv_fmt == entries[i].kv_format) { g = k; break; }
        }
        if (g == n_groups && n_groups < 128) {
            memset(&groups[g], 0, sizeof(groups[g]));
            groups[g].model_fp = entries[i].model_fingerprint;
            groups[g].kv_fmt = entries[i].kv_format;
            n_groups++;
        }
        if (g < 128) {
            groups[g].n_nodes++;
            groups[g].bytes += entries[i].file_bytes;
            if (entries[i].last_used_ns > groups[g].newest_ns)
                groups[g].newest_ns = entries[i].last_used_ns;
            if (!groups[g].model_name[0] && entries[i].model_name[0])
                snprintf(groups[g].model_name, sizeof(groups[g].model_name), "%s", entries[i].model_name);
        }
    }
    /* Sort groups by most recently used first */
    for (uint32_t i = 1; i < n_groups; i++) {
        cache_group key = groups[i];
        uint32_t j = i;
        while (j > 0 && key.newest_ns > groups[j - 1].newest_ns) {
            groups[j] = groups[j - 1];
            j--;
        }
        groups[j] = key;
    }

    char used_s[32], cap_s[32];
    fmt_bytes(total_bytes, used_s, sizeof(used_s));
    fmt_bytes(max_bytes, cap_s, sizeof(cap_s));
    double pct = (max_bytes > 0) ? (100.0 * (double)total_bytes / (double)max_bytes) : 0.0;
    if (pct > 100.0) pct = 100.0;

    const int bar_w = 18;
    int filled = (int)((pct / 100.0) * bar_w + 0.5);
    if (filled > bar_w) filled = bar_w;

    printf("%sKV Cache%s  %s%s  (code:%08llx)%s\n", pal.accent, pal.reset, pal.dim, pretty_dir,
           (unsigned long long)(xellm_kv_cache_code_hash() & 0xffffffffULL), pal.reset);
    printf("  %s", pal.bar_fill);
    for (int i = 0; i < filled; i++) fputs("\xE2\x96\x88", stdout); /* █ */
    printf("%s", pal.bar_empty);
    for (int i = filled; i < bar_w; i++) fputs("\xE2\x96\x91", stdout); /* ░ */
    printf("%s  %s%s%s / %s %s(%.1f%%) · %u %s · %u %s%s\n",
           pal.reset, pal.bold, used_s, pal.reset, cap_s, pal.dim, pct,
           count, count == 1 ? "node" : "nodes",
           n_groups, n_groups == 1 ? "bucket" : "buckets", pal.reset);

    if (count == 0) {
        printf("\n  %s(empty — run `xellm chat` or `xellm serve` to populate)%s\n",
               pal.dim, pal.reset);
        free(entries);
        return 0;
    }

    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    uint64_t now_ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;

    uint8_t *visited = calloc(count, 1);
    cache_tree_printer tp = {
        .entries = entries,
        .count = count,
        .visited = visited,
        .now_ns = now_ns,
        .term_cols = get_term_cols(),
        .pal = pal
    };

    for (uint32_t g = 0; g < n_groups; g++) {
        char gsz[32];
        fmt_bytes(groups[g].bytes, gsz, sizeof(gsz));
        const char *mname = groups[g].model_name[0] ? groups[g].model_name : "(unnamed model)";
        printf("\n%s%s%s %s[%s]%s %s(%s · %u %s · fp:%08llx)%s\n",
               pal.bold, mname, pal.reset,
               fmt_kv_color(&pal, groups[g].kv_fmt), fmt_kv_label(groups[g].kv_fmt), pal.reset,
               pal.dim, gsz, groups[g].n_nodes, groups[g].n_nodes == 1 ? "node" : "nodes",
               (unsigned long long)(groups[g].model_fp & 0xffffffffULL), pal.reset);
        print_trie_children(&tp, groups[g].model_fp, groups[g].kv_fmt, 0, "", 0);
        /* Print any orphan nodes whose parent was evicted/missing */
        for (uint32_t i = 0; i < count; i++) {
            if (!visited[i] && entries[i].model_fingerprint == groups[g].model_fp &&
                entries[i].kv_format == groups[g].kv_fmt) {
                print_trie_children(&tp, groups[g].model_fp, groups[g].kv_fmt,
                                    entries[i].parent_hash, "", 0);
            }
        }
    }

    free(visited);
    free(entries);
    return 0;
}
