#define _GNU_SOURCE
#include "tools_int.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

int tools_is_binary_buffer(const unsigned char *buf, size_t len) {
    static const struct { const char *sig; size_t len; } hdrs[] = {
        { "\x7f\x45\x4c\x46", 4 }, /* ELF */
        { "GGUF",             4 }, /* GGUF */
        { "\x89PNG",          4 }, /* PNG */
        { "\xff\xd8\xff",     3 }, /* JPEG */
        { "GIF8",             4 }, /* GIF */
        { "PK\x03\x04",       4 }, /* ZIP */
        { "\x00asm",          4 }, /* WASM */
    };
    for (size_t i = 0; i < sizeof(hdrs) / sizeof(hdrs[0]); i++) {
        if (len >= hdrs[i].len && memcmp(buf, hdrs[i].sig, hdrs[i].len) == 0) return 1;
    }
    for (size_t i = 0; i < len; i++) {
        if (buf[i] == 0) return 1;
    }
    return 0;
}

static void detect_builtin_magic(const unsigned char *buf, size_t len,
                                 char *mime, size_t mime_cap,
                                 char *desc, size_t desc_cap) {
    static const struct {
        const char *sig;
        size_t      len;
        const char *mime;
        const char *desc;
    } rules[] = {
        { "\x7f\x45\x4c\x46",       4, "application/x-executable",   "ELF binary executable/library" },
        { "GGUF",                   4, "application/x-gguf",         "GGUF model file" },
        { "\x89PNG\r\n\x1a\n",      8, "image/png",                  "PNG image" },
        { "\xff\xd8\xff",           3, "image/jpeg",                 "JPEG image" },
        { "GIF8",                   4, "image/gif",                  "GIF image" },
        { "%PDF",                   4, "application/pdf",            "PDF document" },
        { "PK\x03\x04",             4, "application/zip",            "Zip archive" },
        { "\x1f\x8b",               2, "application/gzip",           "gzip compressed data" },
        { "BZh",                    3, "application/x-bzip2",        "bzip2 compressed data" },
        { "\xfd" "7zXZ\x00",        6, "application/x-xz",           "xz compressed data" },
        { "7z\xbc\xaf\x27\x1c",     6, "application/x-7z-compressed","7-zip archive data" },
        { "\x00asm",                4, "application/wasm",           "WebAssembly binary" },
        { "SQLite format 3\0",     16, "application/vnd.sqlite3",    "SQLite 3 database" },
        { "MZ",                     2, "application/x-dosexec",      "DOS/Windows executable" },
        { "ID3",                    3, "audio/mpeg",                 "MP3 audio" },
    };
    for (size_t i = 0; i < sizeof(rules) / sizeof(rules[0]); i++) {
        if (len >= rules[i].len && memcmp(buf, rules[i].sig, rules[i].len) == 0) {
            snprintf(mime, mime_cap, "%s", rules[i].mime);
            snprintf(desc, desc_cap, "%s", rules[i].desc);
            return;
        }
    }
    if (len >= 12 && memcmp(buf, "RIFF", 4) == 0 && memcmp(buf + 8, "WAVE", 4) == 0) {
        snprintf(mime, mime_cap, "audio/wav");
        snprintf(desc, desc_cap, "WAV audio");
        return;
    }
    if (len >= 12 && memcmp(buf, "RIFF", 4) == 0 && memcmp(buf + 8, "WEBP", 4) == 0) {
        snprintf(mime, mime_cap, "image/webp");
        snprintf(desc, desc_cap, "WebP image");
        return;
    }
    snprintf(mime, mime_cap, "application/octet-stream");
    snprintf(desc, desc_cap, "binary data");
}

static int count_file_lines(FILE *f) {
    if (fseek(f, 0, SEEK_SET) != 0) return 0;
    unsigned char buf[16384];
    int lines = 0, has_bytes = 0;
    unsigned char last = '\n';
    size_t nr;
    while ((nr = fread(buf, 1, sizeof buf, f)) > 0) {
        has_bytes = 1;
        for (size_t i = 0; i < nr; i++) {
            if (buf[i] == '\n') lines++;
        }
        last = buf[nr - 1];
    }
    if (has_bytes && last != '\n') lines++;
    fseek(f, 0, SEEK_SET);
    return lines;
}

static int line_number(const char *text, int *value) {
    char *end;
    errno = 0;
    long number = strtol(text, &end, 10);
    if (errno || end == text || *end || number < INT_MIN || number > INT_MAX) return -1;
    *value = (int)number;
    return 0;
}

int exec_read_file(const lfm_tools_ctx *ctx, const tool_call *call, char *out, size_t cap) {
    (void)ctx;
    const char *path = tool_get_param(call, "path", "");
    if (!path || !*path) {
        snprintf(out, cap, "error: missing required parameter 'path'");
        return 1;
    }
    char normalized[1024];
    if (workspace_path(path, normalized, sizeof normalized) != 0) {
        snprintf(out, cap, "error: path must be relative to the current directory and must not escape it or use symlinks");
        return 1;
    }
    path = normalized;
    const char *offset = tool_get_param(call, "offset", NULL);
    const char *limit = tool_get_param(call, "limit", NULL);
    const char *legacy_start = tool_get_param(call, "start_line", NULL);
    const char *legacy_end = tool_get_param(call, "end_line", NULL);
    int raw_start = 1, raw_end = 0, page_limit = 2000;
    if ((offset && (line_number(offset, &raw_start) || raw_start < 1)) ||
        (limit && (line_number(limit, &page_limit) || page_limit < 1)) ||
        ((offset || limit) && (legacy_start || legacy_end)) ||
        (legacy_start && line_number(legacy_start, &raw_start)) ||
        (legacy_end && line_number(legacy_end, &raw_end))) {
        snprintf(out, cap, "error: use a positive offset and limit, or a legacy start_line/end_line range");
        return 1;
    }
    if (page_limit > 2000) page_limit = 2000;
    const int end_line_omitted = !legacy_end;
    if (legacy_start && !legacy_end) page_limit = 21;
    vfs_entry *ve = vfs_find(tools_ctx_vfs(ctx), path);
    FILE *f = NULL;
    if (ve) {
        if (ve->len == 0) {
            snprintf(out, cap, "[empty file or start_line %d beyond end of file (0 lines)]\n",
                     raw_start < 1 ? 1 : raw_start);
            return 0;
        }
        f = fmemopen(ve->data, ve->len, "rb");
    } else {
        f = workspace_fopen(path, O_RDONLY);
    }
    if (!f) {
        snprintf(out, cap, "error: cannot open file '%s'", path);
        return 1;
    }
    unsigned char head[1024];
    size_t nr = fread(head, 1, sizeof head, f);
    if (tools_is_binary_buffer(head, nr)) {
        char mime[128] = {0}, desc[256] = {0};
        detect_builtin_magic(head, nr, mime, sizeof mime, desc, sizeof desc);
        fclose(f);
        snprintf(out, cap, "error: '%s' appears to be a binary file (magic: %s, mime: %s)", path, desc, mime);
        return 1;
    }

    int known_total = -1;
    if (raw_start < 0 || (!end_line_omitted && raw_end < 0)) {
        known_total = count_file_lines(f);
    } else {
        fseek(f, 0, SEEK_SET);
    }

    int start = (raw_start < 0) ? (known_total + raw_start + 1) : raw_start;
    if (start < 1) start = 1;
    int end;
    if (end_line_omitted) {
        end = start > INT_MAX - (page_limit - 1) ? INT_MAX : start + page_limit - 1;
    } else if (raw_end < 0) {
        end = known_total + raw_end + 1;
    } else {
        end = raw_end;
    }

    if (!end_line_omitted && end < start) {
        int total_lines = (known_total >= 0) ? known_total : count_file_lines(f);
        fclose(f);
        if (total_lines == 0 || start > total_lines) {
            snprintf(out, cap, "[empty file or start_line %d beyond end of file (%d lines)]\n", start, total_lines);
        } else {
            snprintf(out, cap, "[empty range: start_line %d > end_line %d (%d total lines)]\n", start, end, total_lines);
        }
        return 0;
    }

    const size_t page_cap = cap > 50 * 1024 ? 50 * 1024 : cap;
    size_t pos = 0;
    int line_no = 0;
    char *line = NULL;
    size_t lcap = 0;
    ssize_t len;
    int lines_returned = 0, has_more = 0;
    while (!tools_aborted() && (len = getline(&line, &lcap, f)) >= 0) {
        line_no++;
        if (line_no < start) continue;
        if (line_no > end) { has_more = 1; break; }
        const size_t reserve = page_cap > 128 ? 96 : 0;
        const size_t avail = page_cap > pos + reserve ? page_cap - pos - reserve : 0;
        if (avail <= 1) { has_more = 1; break; }
        int prefix = snprintf(NULL, 0, "%d: ", line_no);
        if ((size_t)prefix + (size_t)len >= avail) { has_more = 1; break; }
        pos += (size_t)snprintf(out + pos, avail, "%d: ", line_no);
        memcpy(out + pos, line, (size_t)len);
        pos += (size_t)len;
        out[pos] = '\0';
        lines_returned++;
    }

    int total_lines = line_no;
    if (known_total >= 0) total_lines = known_total;
    else if (has_more) {
        while (!tools_aborted() && (len = getline(&line, &lcap, f)) >= 0) total_lines++;
    }
    free(line);
    fclose(f);

    if (tools_aborted()) {
        snprintf(out, cap, "[aborted]\n");
        return -1;
    }
    if (pos == 0) {
        if (has_more) {
            snprintf(out, cap, "error: line %d exceeds the output byte limit; use offset=%lld to skip it",
                     start, (long long)start + 1);
            return 1;
        }
        snprintf(out, cap, "[empty file or offset %d beyond end of file (%d lines)]\n", start, total_lines);
        return 0;
    }
    if (has_more) {
        long long next = (long long)start + lines_returned;
        snprintf(out + pos, cap - pos,
                 "\n[Showing lines %d-%lld of %d. Use offset=%lld to continue.]\n",
                 start, next - 1, total_lines, next);
    }
    return 0;
}
