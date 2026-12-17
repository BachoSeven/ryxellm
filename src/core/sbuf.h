#ifndef XELLM_SBUF_H
#define XELLM_SBUF_H

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} xellm_sbuf;

static inline void xellm_sbuf_init(xellm_sbuf *b) {
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static inline void xellm_sbuf_free(xellm_sbuf *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static inline int xellm_sbuf_reserve(xellm_sbuf *b, size_t add) {
    if (b->len + add + 1 <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap * 2 : 1024;
    while (ncap < b->len + add + 1) ncap *= 2;
    char *nd = (char *)realloc(b->data, ncap);
    if (!nd) return -1;
    b->data = nd;
    b->cap = ncap;
    return 0;
}

static inline int xellm_sbuf_append(xellm_sbuf *b, const void *src, size_t n) {
    if (xellm_sbuf_reserve(b, n) != 0) return -1;
    if (n > 0) memcpy(b->data + b->len, src, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

static inline int xellm_sbuf_puts(xellm_sbuf *b, const char *s) {
    return s ? xellm_sbuf_append(b, s, strlen(s)) : 0;
}

static inline int xellm_sbuf_putc(xellm_sbuf *b, char c) {
    return xellm_sbuf_append(b, &c, 1);
}

static inline int xellm_sbuf_printf(xellm_sbuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static inline int xellm_sbuf_printf(xellm_sbuf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { va_end(ap2); return -1; }
    if (xellm_sbuf_reserve(b, (size_t)need) != 0) { va_end(ap2); return -1; }
    vsnprintf(b->data + b->len, (size_t)need + 1, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)need;
    return 0;
}

static inline int xellm_sbuf_append_json_str(xellm_sbuf *b, const char *s, size_t len) {
    if (xellm_sbuf_append(b, "\"", 1) != 0) return -1;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  if (xellm_sbuf_append(b, "\\\"", 2) != 0) return -1; break;
            case '\\': if (xellm_sbuf_append(b, "\\\\", 2) != 0) return -1; break;
            case '\b': if (xellm_sbuf_append(b, "\\b", 2) != 0) return -1; break;
            case '\f': if (xellm_sbuf_append(b, "\\f", 2) != 0) return -1; break;
            case '\n': if (xellm_sbuf_append(b, "\\n", 2) != 0) return -1; break;
            case '\r': if (xellm_sbuf_append(b, "\\r", 2) != 0) return -1; break;
            case '\t': if (xellm_sbuf_append(b, "\\t", 2) != 0) return -1; break;
            default:
                if (c < 0x20) {
                    if (xellm_sbuf_printf(b, "\\u%04x", (unsigned)c) != 0) return -1;
                } else {
                    if (xellm_sbuf_append(b, &c, 1) != 0) return -1;
                }
                break;
        }
    }
    return xellm_sbuf_append(b, "\"", 1);
}

static inline int xellm_sbuf_puts_json_str(xellm_sbuf *b, const char *s) {
    if (!s) return xellm_sbuf_puts(b, "null");
    return xellm_sbuf_append_json_str(b, s, strlen(s));
}

static inline int xellm_utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

static inline size_t xellm_utf8_incomplete_tail(const char *buf, size_t len) {
    if (!buf || len == 0) return 0;
    size_t max_back = len < 3 ? len : 3;
    for (size_t back = 1; back <= max_back; back++) {
        unsigned char c = (unsigned char)buf[len - back];
        if ((c & 0x80) == 0) return 0;
        if ((c & 0xC0) == 0x80) continue;
        size_t need = (size_t)xellm_utf8_char_len(c);
        return (need > 1 && back < need) ? back : 0;
    }
    return 0;
}

static inline int xellm_utf8_complete(const char *s, int len) {
    if (!s || len <= 0) return 1;
    return xellm_utf8_incomplete_tail(s, (size_t)len) == 0;
}

#endif
