#define _GNU_SOURCE
#include "serve.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_serve_stop = 0;

static void on_serve_sig(int sig) {
    (void)sig;
    g_serve_stop = 1;
}

static double serve_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* ---------- growable byte buffer ---------- */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} sbuf;

static void sbuf_init(sbuf *b) {
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static void sbuf_free(sbuf *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static int sbuf_reserve(sbuf *b, size_t add) {
    if (b->len + add + 1 <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap * 2 : 1024;
    while (ncap < b->len + add + 1) ncap *= 2;
    char *nd = realloc(b->data, ncap);
    if (!nd) return -1;
    b->data = nd;
    b->cap = ncap;
    return 0;
}

static int sbuf_append(sbuf *b, const void *src, size_t n) {
    if (sbuf_reserve(b, n) != 0) return -1;
    if (n > 0) memcpy(b->data + b->len, src, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

static int sbuf_puts(sbuf *b, const char *s) {
    return s ? sbuf_append(b, s, strlen(s)) : 0;
}

static int sbuf_printf(sbuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static int sbuf_printf(sbuf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { va_end(ap2); return -1; }
    if (sbuf_reserve(b, (size_t)need) != 0) { va_end(ap2); return -1; }
    vsnprintf(b->data + b->len, (size_t)need + 1, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)need;
    return 0;
}

static int sbuf_append_json_str(sbuf *b, const char *s, size_t len) {
    if (sbuf_append(b, "\"", 1) != 0) return -1;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  if (sbuf_append(b, "\\\"", 2) != 0) return -1; break;
            case '\\': if (sbuf_append(b, "\\\\", 2) != 0) return -1; break;
            case '\b': if (sbuf_append(b, "\\b", 2) != 0) return -1; break;
            case '\f': if (sbuf_append(b, "\\f", 2) != 0) return -1; break;
            case '\n': if (sbuf_append(b, "\\n", 2) != 0) return -1; break;
            case '\r': if (sbuf_append(b, "\\r", 2) != 0) return -1; break;
            case '\t': if (sbuf_append(b, "\\t", 2) != 0) return -1; break;
            default:
                if (c < 0x20) {
                    if (sbuf_printf(b, "\\u%04x", (unsigned)c) != 0) return -1;
                } else {
                    if (sbuf_append(b, &c, 1) != 0) return -1;
                }
                break;
        }
    }
    return sbuf_append(b, "\"", 1);
}

static int sbuf_puts_json_str(sbuf *b, const char *s) {
    if (!s) return sbuf_puts(b, "null");
    return sbuf_append_json_str(b, s, strlen(s));
}

/* ---------- minimal JSON parser ---------- */

typedef enum {
    J_NULL = 0,
    J_BOOL,
    J_NUM,
    J_STR,
    J_ARR,
    J_OBJ
} jtype;

typedef struct jval jval;

struct jval {
    jtype  type;
    int    bval;
    double nval;
    char  *sval;
    size_t slen;
    /* array / object children */
    char **keys;
    jval **vals;
    int    count;
    int    cap;
};

static jval *jval_new(jtype t) {
    jval *v = calloc(1, sizeof(jval));
    if (v) v->type = t;
    return v;
}

static void jval_free(jval *v) {
    if (!v) return;
    free(v->sval);
    for (int i = 0; i < v->count; i++) {
        if (v->keys) free(v->keys[i]);
        jval_free(v->vals[i]);
    }
    free(v->keys);
    free(v->vals);
    free(v);
}

static void j_skip_ws(const char **p) {
    const char *s = *p;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    *p = s;
}

static int j_hex4(const char *s, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

static void sbuf_append_utf8(sbuf *b, unsigned cp) {
    unsigned char u[4];
    if (cp <= 0x7F) {
        u[0] = (unsigned char)cp;
        sbuf_append(b, u, 1);
    } else if (cp <= 0x7FF) {
        u[0] = (unsigned char)(0xC0 | (cp >> 6));
        u[1] = (unsigned char)(0x80 | (cp & 0x3F));
        sbuf_append(b, u, 2);
    } else if (cp <= 0xFFFF) {
        u[0] = (unsigned char)(0xE0 | (cp >> 12));
        u[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        u[2] = (unsigned char)(0x80 | (cp & 0x3F));
        sbuf_append(b, u, 3);
    } else if (cp <= 0x10FFFF) {
        u[0] = (unsigned char)(0xF0 | (cp >> 18));
        u[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
        u[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        u[3] = (unsigned char)(0x80 | (cp & 0x3F));
        sbuf_append(b, u, 4);
    }
}

static char *j_parse_raw_str(const char **p, size_t *out_len) {
    const char *s = *p;
    if (*s != '"') return NULL;
    s++;
    sbuf b;
    sbuf_init(&b);
    if (sbuf_reserve(&b, 32) != 0) return NULL;
    b.data[0] = '\0';

    while (*s && *s != '"') {
        if (*s == '\\') {
            s++;
            if (!*s) { sbuf_free(&b); return NULL; }
            switch (*s) {
                case '"':  sbuf_append(&b, "\"", 1); s++; break;
                case '\\': sbuf_append(&b, "\\", 1); s++; break;
                case '/':  sbuf_append(&b, "/", 1); s++; break;
                case 'b':  sbuf_append(&b, "\b", 1); s++; break;
                case 'f':  sbuf_append(&b, "\f", 1); s++; break;
                case 'n':  sbuf_append(&b, "\n", 1); s++; break;
                case 'r':  sbuf_append(&b, "\r", 1); s++; break;
                case 't':  sbuf_append(&b, "\t", 1); s++; break;
                case 'u': {
                    s++;
                    unsigned cp = 0;
                    if (j_hex4(s, &cp) != 0) { sbuf_free(&b); return NULL; }
                    s += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && s[0] == '\\' && s[1] == 'u') {
                        unsigned lo = 0;
                        if (j_hex4(s + 2, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            s += 6;
                        }
                    }
                    sbuf_append_utf8(&b, cp);
                    break;
                }
                default:
                    sbuf_append(&b, s, 1);
                    s++;
                    break;
            }
        } else {
            const char *start = s;
            while (*s && *s != '"' && *s != '\\') s++;
            sbuf_append(&b, start, (size_t)(s - start));
        }
    }
    if (*s != '"') { sbuf_free(&b); return NULL; }
    s++;
    *p = s;
    if (out_len) *out_len = b.len;
    return b.data;
}

static jval *j_parse_val(const char **p, int depth);

static jval *j_parse_arr(const char **p, int depth) {
    const char *s = *p;
    if (*s != '[') return NULL;
    s++;
    j_skip_ws(&s);
    jval *arr = jval_new(J_ARR);
    if (!arr) return NULL;
    if (*s == ']') { *p = s + 1; return arr; }

    for (;;) {
        j_skip_ws(&s);
        jval *el = j_parse_val(&s, depth + 1);
        if (!el) { jval_free(arr); return NULL; }
        if (arr->count == arr->cap) {
            int ncap = arr->cap ? arr->cap * 2 : 8;
            jval **nv = realloc(arr->vals, sizeof(jval *) * (size_t)ncap);
            if (!nv) { jval_free(el); jval_free(arr); return NULL; }
            arr->vals = nv;
            arr->cap = ncap;
        }
        arr->vals[arr->count++] = el;
        j_skip_ws(&s);
        if (*s == ',') { s++; continue; }
        if (*s == ']') { *p = s + 1; return arr; }
        jval_free(arr);
        return NULL;
    }
}

static jval *j_parse_obj(const char **p, int depth) {
    const char *s = *p;
    if (*s != '{') return NULL;
    s++;
    j_skip_ws(&s);
    jval *obj = jval_new(J_OBJ);
    if (!obj) return NULL;
    if (*s == '}') { *p = s + 1; return obj; }

    for (;;) {
        j_skip_ws(&s);
        char *key = j_parse_raw_str(&s, NULL);
        if (!key) { jval_free(obj); return NULL; }
        j_skip_ws(&s);
        if (*s != ':') { free(key); jval_free(obj); return NULL; }
        s++;
        j_skip_ws(&s);
        jval *val = j_parse_val(&s, depth + 1);
        if (!val) { free(key); jval_free(obj); return NULL; }
        if (obj->count == obj->cap) {
            int ncap = obj->cap ? obj->cap * 2 : 8;
            char **nk = realloc(obj->keys, sizeof(char *) * (size_t)ncap);
            jval **nv = realloc(obj->vals, sizeof(jval *) * (size_t)ncap);
            if (!nk || !nv) {
                free(nk); free(nv); free(key); jval_free(val); jval_free(obj);
                return NULL;
            }
            obj->keys = nk;
            obj->vals = nv;
            obj->cap = ncap;
        }
        obj->keys[obj->count] = key;
        obj->vals[obj->count] = val;
        obj->count++;
        j_skip_ws(&s);
        if (*s == ',') { s++; continue; }
        if (*s == '}') { *p = s + 1; return obj; }
        jval_free(obj);
        return NULL;
    }
}

static jval *j_parse_val(const char **p, int depth) {
    if (depth > 64) return NULL;
    j_skip_ws(p);
    const char *s = *p;
    if (!*s) return NULL;
    if (*s == '{') return j_parse_obj(p, depth);
    if (*s == '[') return j_parse_arr(p, depth);
    if (*s == '"') {
        size_t len = 0;
        char *str = j_parse_raw_str(p, &len);
        if (!str) return NULL;
        jval *v = jval_new(J_STR);
        if (!v) { free(str); return NULL; }
        v->sval = str;
        v->slen = len;
        return v;
    }
    if (!strncmp(s, "true", 4) && !isalnum((unsigned char)s[4])) {
        jval *v = jval_new(J_BOOL);
        if (v) v->bval = 1;
        *p = s + 4;
        return v;
    }
    if (!strncmp(s, "false", 5) && !isalnum((unsigned char)s[5])) {
        jval *v = jval_new(J_BOOL);
        if (v) v->bval = 0;
        *p = s + 5;
        return v;
    }
    if (!strncmp(s, "null", 4) && !isalnum((unsigned char)s[4])) {
        jval *v = jval_new(J_NULL);
        *p = s + 4;
        return v;
    }
    if (*s == '-' || (*s >= '0' && *s <= '9')) {
        char *end = NULL;
        double d = strtod(s, &end);
        if (end == s) return NULL;
        jval *v = jval_new(J_NUM);
        if (v) v->nval = d;
        *p = end;
        return v;
    }
    return NULL;
}

static jval *j_parse(const char *src) {
    if (!src) return NULL;
    const char *p = src;
    jval *v = j_parse_val(&p, 0);
    if (!v) return NULL;
    j_skip_ws(&p);
    if (*p != '\0') { jval_free(v); return NULL; }
    return v;
}

static const jval *j_get(const jval *obj, const char *key) {
    if (!obj || obj->type != J_OBJ || !key) return NULL;
    for (int i = 0; i < obj->count; i++) {
        if (!strcmp(obj->keys[i], key)) return obj->vals[i];
    }
    return NULL;
}

static const char *j_str(const jval *v, const char *def) {
    return (v && v->type == J_STR && v->sval) ? v->sval : def;
}

static double j_num(const jval *v, double def) {
    return (v && v->type == J_NUM) ? v->nval : def;
}

static int j_int(const jval *v, int def) {
    return (v && v->type == J_NUM) ? (int)v->nval : def;
}

static int j_bool(const jval *v, int def) {
    if (!v) return def;
    if (v->type == J_BOOL) return v->bval;
    if (v->type == J_NUM) return v->nval != 0.0;
    return def;
}

/* ---------- server state & prefix checkpoints ---------- */

#define MAX_CACHED_CKPTS 3
#define MAX_STOP_SEQS    8

typedef struct {
    lfm_ckpt   *ckpt;
    int32_t    *ids;
    int         n_ids;
    lfm_sampler sp;
} cached_prefix;

struct lfm_server {
    lfm_engine      *e;
    const lfm_model *m;
    lfm_tok         *tk;
    lfm_session     *s;
    float           *lg;
    int              ctx;
    lfm_serve_cfg    cfg;
    char             model_id[256];
    uint64_t         req_seq;
    int32_t          think_end_ids[8];
    int              n_think_end;
    cached_prefix    cache[MAX_CACHED_CKPTS];
};

static void cache_slot_clear(cached_prefix *cp) {
    if (!cp) return;
    lfm_ckpt_free(cp->ckpt);
    free(cp->ids);
    memset(cp, 0, sizeof *cp);
}

static void cache_slot_save(cached_prefix *cp, const lfm_session *s,
                            const int32_t *ids, int n_ids, const lfm_sampler *sp) {
    cache_slot_clear(cp);
    if (!s || n_ids <= 0 || n_ids != lfm_session_pos(s)) return;
    lfm_ckpt *ck = lfm_ckpt_save(s);
    if (!ck) return;
    int32_t *copy = malloc(sizeof(int32_t) * (size_t)n_ids);
    if (!copy) { lfm_ckpt_free(ck); return; }
    memcpy(copy, ids, sizeof(int32_t) * (size_t)n_ids);
    cp->ckpt = ck;
    cp->ids = copy;
    cp->n_ids = n_ids;
    if (sp) cp->sp = *sp;
}

static void derive_model_id(const char *cfg_name, const char *path, char *out, size_t cap) {
    if (cfg_name && *cfg_name) {
        snprintf(out, cap, "%s", cfg_name);
        return;
    }
    if (!path || !*path) {
        snprintf(out, cap, "lfm3");
        return;
    }
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    snprintf(out, cap, "%s", base);
    size_t len = strlen(out);
    if (len > 5 && !strcasecmp(out + len - 5, ".gguf")) {
        out[len - 5] = '\0';
    }
}

lfm_server *lfm_server_new(lfm_engine *e, const lfm_model *m, lfm_tok *tk, int ctx, const lfm_serve_cfg *cfg) {
    if (!e || !m || !tk || !cfg) return NULL;
    lfm_server *srv = calloc(1, sizeof(lfm_server));
    if (!srv) return NULL;
    srv->e = e;
    srv->m = m;
    srv->tk = tk;
    srv->ctx = ctx > 0 ? ctx : m->cfg.n_ctx;
    srv->cfg = *cfg;
    derive_model_id(cfg->model_name, NULL, srv->model_id, sizeof srv->model_id);
    srv->s = lfm_session_new(e, srv->ctx);
    srv->lg = malloc(sizeof(float) * (size_t)m->cfg.n_vocab);
    if (!srv->s || !srv->lg) {
        lfm_server_free(srv);
        return NULL;
    }
    srv->n_think_end = lfm_tok_encode(tk, "</think>", 8, 1, srv->think_end_ids, 8);
    return srv;
}

void lfm_server_free(lfm_server *srv) {
    if (!srv) return;
    for (int i = 0; i < MAX_CACHED_CKPTS; i++) {
        cache_slot_clear(&srv->cache[i]);
    }
    free(srv->lg);
    lfm_session_free(srv->s);
    free(srv);
}

/* ---------- socket write helpers ---------- */

static int send_all(int fd, const void *buf, size_t len) {
    const char *p = (const char *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = send(fd, p, rem, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        p += n;
        rem -= (size_t)n;
    }
    return 0;
}

static int send_http_json(int fd, int status, const char *status_text, const char *body, size_t body_len) {
    sbuf hdr;
    sbuf_init(&hdr);
    sbuf_printf(&hdr,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, body_len);
    int rc = send_all(fd, hdr.data, hdr.len);
    sbuf_free(&hdr);
    if (rc == 0 && body && body_len > 0) {
        rc = send_all(fd, body, body_len);
    }
    return rc;
}

static int send_http_error(int fd, int status, const char *status_text,
                           const char *err_type, const char *msg) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"error\":{\"message\":");
    sbuf_puts_json_str(&b, msg ? msg : status_text);
    sbuf_puts(&b, ",\"type\":");
    sbuf_puts_json_str(&b, err_type ? err_type : "invalid_request_error");
    sbuf_puts(&b, ",\"param\":null,\"code\":null}}\n");
    int rc = send_http_json(fd, status, status_text, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static int send_sse_headers(int fd) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, hdr, strlen(hdr));
}

/* ---------- UTF-8 & stop-sequence helpers ---------- */

/* Returns number of trailing bytes (0..3) that form an incomplete multi-byte UTF-8 sequence. */
static size_t utf8_incomplete_tail(const char *buf, size_t len) {
    if (len == 0) return 0;
    size_t max_back = len < 3 ? len : 3;
    for (size_t back = 1; back <= max_back; back++) {
        unsigned char c = (unsigned char)buf[len - back];
        if ((c & 0x80) == 0) return 0; /* ASCII */
        if ((c & 0xC0) == 0x80) continue; /* continuation byte */
        size_t need = 0;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else return 0;
        return (back < need) ? back : 0;
    }
    return 0;
}

typedef struct {
    const char *seqs[MAX_STOP_SEQS];
    size_t      lens[MAX_STOP_SEQS];
    int         n;
} stop_list;

static void parse_stop_list(const jval *root, stop_list *sl) {
    memset(sl, 0, sizeof *sl);
    const jval *st = j_get(root, "stop");
    if (!st) return;
    if (st->type == J_STR && st->sval && st->slen > 0) {
        sl->seqs[0] = st->sval;
        sl->lens[0] = st->slen;
        sl->n = 1;
    } else if (st->type == J_ARR) {
        for (int i = 0; i < st->count && sl->n < MAX_STOP_SEQS; i++) {
            const jval *el = st->vals[i];
            if (el && el->type == J_STR && el->sval && el->slen > 0) {
                sl->seqs[sl->n] = el->sval;
                sl->lens[sl->n] = el->slen;
                sl->n++;
            }
        }
    }
}

/* Checks if `buf[0..len)` contains a full stop sequence or ends with a prefix of one.
 * If matched, sets *matched_pos to the start offset of the stop sequence and returns 1.
 * Otherwise sets *safe_len to the prefix of `buf` guaranteed not to be part of a stop sequence. */
static int check_stop_seqs(const char *buf, size_t len, const stop_list *sl,
                           size_t *matched_pos, size_t *safe_len) {
    *matched_pos = len;
    *safe_len = len;
    if (!sl || sl->n == 0 || len == 0) return 0;

    int found = 0;
    size_t earliest = len;
    for (int i = 0; i < sl->n; i++) {
        const char *needle = sl->seqs[i];
        size_t nlen = sl->lens[i];
        if (nlen == 0 || nlen > len) continue;
        const char *hit = memmem(buf, len, needle, nlen);
        if (hit) {
            size_t pos = (size_t)(hit - buf);
            if (!found || pos < earliest) {
                earliest = pos;
                found = 1;
            }
        }
    }
    if (found) {
        *matched_pos = earliest;
        *safe_len = earliest;
        return 1;
    }

    size_t max_hold = 0;
    for (int i = 0; i < sl->n; i++) {
        const char *needle = sl->seqs[i];
        size_t nlen = sl->lens[i];
        size_t max_k = (nlen - 1 < len) ? (nlen - 1) : len;
        for (size_t k = max_k; k >= 1; k--) {
            if (memcmp(buf + len - k, needle, k) == 0) {
                if (k > max_hold) max_hold = k;
                break;
            }
        }
    }
    *safe_len = len - max_hold;
    return 0;
}

/* ---------- message extraction & ChatML formatting ---------- */

static int append_message_content(sbuf *out, const jval *content) {
    if (!content || content->type == J_NULL) return 0;
    if (content->type == J_STR) {
        return sbuf_append(out, content->sval, content->slen);
    }
    if (content->type == J_ARR) {
        for (int i = 0; i < content->count; i++) {
            const jval *part = content->vals[i];
            if (!part) continue;
            if (part->type == J_STR) {
                if (sbuf_append(out, part->sval, part->slen) != 0) return -1;
            } else if (part->type == J_OBJ) {
                const char *ptype = j_str(j_get(part, "type"), "text");
                if (!strcmp(ptype, "text") || !strcmp(ptype, "input_text")) {
                    const jval *txt = j_get(part, "text");
                    if (txt && txt->type == J_STR) {
                        if (sbuf_append(out, txt->sval, txt->slen) != 0) return -1;
                    }
                }
            }
        }
        return 0;
    }
    return 0;
}

static int build_chatml_prompt(const lfm_server *srv, const jval *messages, int think,
                               sbuf *prompt_out, size_t *prefix_chars_out) {
    if (!messages || messages->type != J_ARR || messages->count == 0) return -1;
    if (prefix_chars_out) *prefix_chars_out = 0;

    int first_is_sys = 0;
    const jval *m0 = messages->vals[0];
    if (m0 && m0->type == J_OBJ) {
        const char *r0 = j_str(j_get(m0, "role"), "");
        if (!strcmp(r0, "system") || !strcmp(r0, "developer")) first_is_sys = 1;
    }

    if (!first_is_sys && srv->cfg.system_prompt && *srv->cfg.system_prompt) {
        sbuf_puts(prompt_out, "<|im_start|>system\n");
        sbuf_puts(prompt_out, srv->cfg.system_prompt);
        sbuf_puts(prompt_out, "<|im_end|>\n");
        if (prefix_chars_out) *prefix_chars_out = prompt_out->len;
    }

    for (int i = 0; i < messages->count; i++) {
        if (i == messages->count - 1 && i > 0 && prefix_chars_out) {
            *prefix_chars_out = prompt_out->len;
        }
        const jval *msg = messages->vals[i];
        if (!msg || msg->type != J_OBJ) return -1;
        const char *role = j_str(j_get(msg, "role"), "user");
        if (!strcmp(role, "developer")) role = "system";

        sbuf_printf(prompt_out, "<|im_start|>%s\n", role);
        const jval *reasoning = j_get(msg, "reasoning_content");
        if (!strcmp(role, "assistant") && reasoning && reasoning->type == J_STR && reasoning->slen > 0) {
            sbuf_puts(prompt_out, "<think>");
            sbuf_append(prompt_out, reasoning->sval, reasoning->slen);
            sbuf_puts(prompt_out, "</think>");
        }
        if (append_message_content(prompt_out, j_get(msg, "content")) != 0) return -1;
        sbuf_puts(prompt_out, "<|im_end|>\n");
    }

    if (think) {
        sbuf_puts(prompt_out, "<|im_start|>assistant\n<think>");
    } else {
        sbuf_puts(prompt_out, "<|im_start|>assistant\n<think></think>");
    }
    return 0;
}

/* ---------- prefix cache lookup & prefill ---------- */

static int tokenize_prompt(const lfm_tok *tk, const char *text, size_t text_len,
                           int add_bos, int32_t **ids_out) {
    int cap = (int)text_len + 32;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (!ids) return -1;
    int off = 0;
    if (add_bos) {
        int32_t bos = lfm_tok_bos(tk);
        if (bos >= 0) ids[off++] = bos;
    }
    int n = lfm_tok_encode(tk, text, (int)text_len, 1, ids + off, cap - off);
    if (n < 0) { free(ids); return -1; }
    *ids_out = ids;
    return off + n;
}

static int prefill_with_cache(lfm_server *srv, const int32_t *ids, int n_ids,
                              int prefix_tok_len, lfm_sampler *sp, int *reused_out) {
    int best_slot = -1;
    int best_match = 0;

    for (int i = 0; i < MAX_CACHED_CKPTS; i++) {
        const cached_prefix *cp = &srv->cache[i];
        if (!cp->ckpt || !cp->ids || cp->n_ids <= 0 || cp->n_ids >= n_ids) continue;
        if (memcmp(cp->ids, ids, sizeof(int32_t) * (size_t)cp->n_ids) == 0) {
            if (cp->n_ids > best_match) {
                best_match = cp->n_ids;
                best_slot = i;
            }
        }
    }

    int start_off = 0;
    if (best_slot >= 0) {
        const cached_prefix *cp = &srv->cache[best_slot];
        if (lfm_ckpt_restore(srv->s, cp->ckpt) == 0) {
            start_off = cp->n_ids;
        }
    }
    if (start_off == 0) {
        lfm_session_reset(srv->s);
    }

    lfm_sampler_accept_many(sp, ids, n_ids);

    if (prefix_tok_len > start_off && prefix_tok_len < n_ids) {
        int rc0 = lfm_forward(srv->s, ids + start_off, prefix_tok_len - start_off, NULL);
        if (rc0 != 0) return rc0;
        int target_slot = (srv->cache[0].ckpt == NULL) ? 0 : 1;
        cache_slot_save(&srv->cache[target_slot], srv->s, ids, prefix_tok_len, sp);
        int rc1 = lfm_forward(srv->s, ids + prefix_tok_len, n_ids - prefix_tok_len, srv->lg);
        if (reused_out) *reused_out = start_off;
        return rc1;
    }

    int rem = n_ids - start_off;
    int rc = lfm_forward(srv->s, ids + start_off, rem, srv->lg);
    if (reused_out) *reused_out = start_off;
    return rc;
}

/* ---------- SSE chunk emitters ---------- */

static int send_chat_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                               const char *role, const char *reasoning, size_t reasoning_len,
                               const char *content, size_t content_len, const char *finish_reason) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "data: {\"id\":");
    sbuf_puts_json_str(&b, req_id);
    sbuf_printf(&b, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", created);
    sbuf_puts_json_str(&b, model_id);
    sbuf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{");
    int need_comma = 0;
    if (role) {
        sbuf_puts(&b, "\"role\":");
        sbuf_puts_json_str(&b, role);
        need_comma = 1;
    }
    if (reasoning && reasoning_len > 0) {
        if (need_comma) sbuf_puts(&b, ",");
        sbuf_puts(&b, "\"reasoning_content\":");
        sbuf_append_json_str(&b, reasoning, reasoning_len);
        need_comma = 1;
    }
    if (content && content_len > 0) {
        if (need_comma) sbuf_puts(&b, ",");
        sbuf_puts(&b, "\"content\":");
        sbuf_append_json_str(&b, content, content_len);
        need_comma = 1;
    }
    sbuf_puts(&b, "},\"finish_reason\":");
    if (finish_reason) sbuf_puts_json_str(&b, finish_reason);
    else sbuf_puts(&b, "null");
    sbuf_puts(&b, "}]}\n\n");
    int rc = send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static int send_text_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                               const char *text, size_t text_len, const char *finish_reason) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "data: {\"id\":");
    sbuf_puts_json_str(&b, req_id);
    sbuf_printf(&b, ",\"object\":\"text_completion\",\"created\":%ld,\"model\":", created);
    sbuf_puts_json_str(&b, model_id);
    sbuf_puts(&b, ",\"choices\":[{\"index\":0,\"text\":");
    sbuf_append_json_str(&b, text ? text : "", text_len);
    sbuf_puts(&b, ",\"finish_reason\":");
    if (finish_reason) sbuf_puts_json_str(&b, finish_reason);
    else sbuf_puts(&b, "null");
    sbuf_puts(&b, "}]}\n\n");
    int rc = send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

/* ---------- endpoint handlers ---------- */

static int handle_models(lfm_server *srv, int fd) {
    long now_ts = (long)time(NULL);
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    sbuf_puts_json_str(&b, srv->model_id);
    sbuf_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"lfmolith\"}]}\n", now_ts);
    int rc = send_http_json(fd, 200, "OK", b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static int handle_health(lfm_server *srv, int fd) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"status\":\"ok\",\"model\":");
    sbuf_puts_json_str(&b, srv->model_id);
    sbuf_puts(&b, "}\n");
    int rc = send_http_json(fd, 200, "OK", b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static void parse_sampling_params(const lfm_server *srv, const jval *root,
                                  lfm_sampler *sp, int *max_tokens_out, int *think_out, int *stream_out) {
    float temp = (float)j_num(j_get(root, "temperature"), srv->cfg.temp);
    if (temp < 0.0f) temp = 0.0f;
    float top_p = (float)j_num(j_get(root, "top_p"), srv->cfg.top_p);
    int top_k = j_int(j_get(root, "top_k"), srv->cfg.top_k);
    float min_p = (float)j_num(j_get(root, "min_p"), srv->cfg.min_p);
    float repeat_pen = (float)j_num(j_get(root, "repeat_penalty"), srv->cfg.repeat_penalty);
    int pen_last_n = j_int(j_get(root, "repeat_last_n"), srv->cfg.penalty_last_n);
    const jval *seed_v = j_get(root, "seed");
    uint64_t seed = (seed_v && seed_v->type == J_NUM) ? (uint64_t)seed_v->nval : srv->cfg.seed;

    lfm_sampler_init(sp, temp, top_k, top_p, min_p, repeat_pen, pen_last_n, seed);

    int max_toks = srv->cfg.max_tokens;
    const jval *mt = j_get(root, "max_completion_tokens");
    if (!mt) mt = j_get(root, "max_tokens");
    if (mt && mt->type == J_NUM) max_toks = (int)mt->nval;
    *max_tokens_out = max_toks;

    int think = srv->cfg.think;
    const jval *th_v = j_get(root, "think");
    if (!th_v) th_v = j_get(root, "enable_thinking");
    if (th_v) think = j_bool(th_v, think);
    *think_out = think;

    *stream_out = j_bool(j_get(root, "stream"), 0);
}

static int handle_completions_common(lfm_server *srv, int fd, const jval *root, int is_chat) {
    lfm_sampler sp;
    int max_tokens = 0, think = srv->cfg.think, stream = 0;
    parse_sampling_params(srv, root, &sp, &max_tokens, &think, &stream);

    stop_list stops;
    parse_stop_list(root, &stops);

    sbuf prompt;
    sbuf_init(&prompt);
    int add_bos = 1;
    size_t prefix_chars = 0;

    if (is_chat) {
        const jval *messages = j_get(root, "messages");
        if (build_chatml_prompt(srv, messages, think, &prompt, &prefix_chars) != 0) {
            sbuf_free(&prompt);
            return send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                   "Missing or invalid 'messages' array");
        }
    } else {
        const jval *p_val = j_get(root, "prompt");
        if (!p_val || p_val->type != J_STR) {
            sbuf_free(&prompt);
            return send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                   "Missing or invalid 'prompt' string");
        }
        sbuf_append(&prompt, p_val->sval, p_val->slen);
    }

    int prefix_tok_len = 0;
    if (prefix_chars > 0 && prefix_chars < prompt.len) {
        int32_t *pids = NULL;
        int np = tokenize_prompt(srv->tk, prompt.data, prefix_chars, add_bos, &pids);
        if (np > 0) prefix_tok_len = np;
        free(pids);
    }

    int32_t *prompt_ids = NULL;
    int n_prompt = tokenize_prompt(srv->tk, prompt.data, prompt.len, add_bos, &prompt_ids);
    sbuf_free(&prompt);
    if (n_prompt < 1) {
        free(prompt_ids);
        return send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                               "Prompt tokenization produced zero tokens");
    }

    if (n_prompt >= srv->ctx) {
        free(prompt_ids);
        return send_http_error(fd, 400, "Bad Request", "context_length_exceeded",
                               "Prompt length exceeds maximum context length");
    }

    int rem_ctx = srv->ctx - n_prompt;
    int limit = (max_tokens > 0 && max_tokens < rem_ctx) ? max_tokens : rem_ctx;

    double t0 = serve_now();
    int reused_toks = 0;
    int rc = prefill_with_cache(srv, prompt_ids, n_prompt, prefix_tok_len, &sp, &reused_toks);
    double t1 = serve_now();

    if (rc != 0) {
        free(prompt_ids);
        return send_http_error(fd, 500, "Internal Server Error", "server_error",
                               "Engine forward pass failed during prompt prefill");
    }

    int pp_toks = n_prompt - reused_toks;
    long created = (long)time(NULL);
    char req_id[64];
    snprintf(req_id, sizeof req_id, "%s-%llu",
             is_chat ? "chatcmpl" : "cmpl",
             (unsigned long long)(++srv->req_seq));

    if (stream) {
        if (send_sse_headers(fd) != 0) { free(prompt_ids); return -1; }
        if (is_chat) {
            if (send_chat_sse_chunk(fd, req_id, created, srv->model_id, "assistant", NULL, 0, NULL, 0, NULL) != 0) {
                free(prompt_ids);
                return -1;
            }
        }
    }

    const int V = srv->m->cfg.n_vocab;
    int in_think = (is_chat && think && !srv->cfg.raw) ? 1 : 0;
    int strip_post_think_ws = 0;
    int gen = 0;
    const char *finish_reason = "length";

    sbuf think_buf, content_buf, pending;
    sbuf_init(&think_buf);
    sbuf_init(&content_buf);
    sbuf_init(&pending);
    sbuf_puts(&think_buf, "");
    sbuf_puts(&content_buf, "");
    sbuf_puts(&pending, "");

    int32_t *all_ids = malloc(sizeof(int32_t) * (size_t)(n_prompt + limit + 8));
    int n_all = n_prompt;
    if (all_ids) memcpy(all_ids, prompt_ids, sizeof(int32_t) * (size_t)n_prompt);

    int client_closed = 0;

    for (; gen < limit && !g_serve_stop; gen++) {
        int32_t tok = lfm_sample(&sp, srv->lg, V);
        if (lfm_tok_is_eos(srv->tk, tok)) {
            gen++;
            finish_reason = "stop";
            break;
        }
        lfm_sampler_accept(&sp, tok);
        if (all_ids) all_ids[n_all++] = tok;

        char tok_str[256];
        int bl = lfm_tok_decode(srv->tk, tok, 0, tok_str, sizeof tok_str);
        if (bl > 0) {
            sbuf_append(&pending, tok_str, (size_t)bl);
        }

        if (in_think) {
            const char *end_tag = strstr(pending.data, "</think>");
            if (end_tag) {
                size_t th_part = (size_t)(end_tag - pending.data);
                if (th_part > 0) {
                    sbuf_append(&think_buf, pending.data, th_part);
                    if (stream) {
                        if (send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL,
                                                pending.data, th_part, NULL, 0, NULL) != 0) {
                            client_closed = 1;
                            break;
                        }
                    }
                }
                size_t rem_len = pending.len - (th_part + 8);
                memmove(pending.data, end_tag + 8, rem_len + 1);
                pending.len = rem_len;
                in_think = 0;
                strip_post_think_ws = 1;
            } else {
                /* Hold back up to 7 bytes in case "</think>" is split across tokens */
                size_t hold = pending.len < 7 ? pending.len : 7;
                size_t emit_len = pending.len - hold;
                if (emit_len > 0) {
                    size_t inc = utf8_incomplete_tail(pending.data, emit_len);
                    emit_len -= inc;
                }
                if (emit_len > 0) {
                    sbuf_append(&think_buf, pending.data, emit_len);
                    if (stream) {
                        if (send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL,
                                                pending.data, emit_len, NULL, 0, NULL) != 0) {
                            client_closed = 1;
                            break;
                        }
                    }
                    size_t rem_len = pending.len - emit_len;
                    memmove(pending.data, pending.data + emit_len, rem_len + 1);
                    pending.len = rem_len;
                }
            }
        }

        if (!in_think && pending.len > 0) {
            if (strip_post_think_ws) {
                size_t ws = 0;
                while (ws < pending.len && (pending.data[ws] == '\n' || pending.data[ws] == '\r')) ws++;
                if (ws > 0) {
                    memmove(pending.data, pending.data + ws, pending.len - ws + 1);
                    pending.len -= ws;
                }
                if (pending.len > 0) strip_post_think_ws = 0;
            }

            size_t matched_pos = pending.len, safe_len = pending.len;
            int hit_stop = check_stop_seqs(pending.data, pending.len, &stops, &matched_pos, &safe_len);
            if (safe_len > 0) {
                size_t inc = hit_stop ? 0 : utf8_incomplete_tail(pending.data, safe_len);
                size_t emit_len = safe_len - inc;
                if (emit_len > 0) {
                    sbuf_append(&content_buf, pending.data, emit_len);
                    if (stream) {
                        int s_rc = is_chat
                            ? send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL,
                                                  NULL, 0, pending.data, emit_len, NULL)
                            : send_text_sse_chunk(fd, req_id, created, srv->model_id,
                                                  pending.data, emit_len, NULL);
                        if (s_rc != 0) {
                            client_closed = 1;
                            break;
                        }
                    }
                    size_t rem_len = pending.len - emit_len;
                    memmove(pending.data, pending.data + emit_len, rem_len + 1);
                    pending.len = rem_len;
                }
            }
            if (hit_stop) {
                gen++;
                finish_reason = "stop";
                pending.len = 0;
                if (pending.data) pending.data[0] = '\0';
                break;
            }
        }

        if (gen + 1 >= limit) {
            gen++;
            finish_reason = "length";
            break;
        }
        if (lfm_forward(srv->s, &tok, 1, srv->lg) != 0) {
            gen++;
            break;
        }
    }

    /* Flush any remaining buffered bytes at end of generation */
    if (!client_closed && pending.len > 0) {
        if (in_think) {
            sbuf_append(&think_buf, pending.data, pending.len);
            if (stream) {
                send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL,
                                    pending.data, pending.len, NULL, 0, NULL);
            }
        } else {
            sbuf_append(&content_buf, pending.data, pending.len);
            if (stream) {
                if (is_chat) {
                    send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL,
                                        NULL, 0, pending.data, pending.len, NULL);
                } else {
                    send_text_sse_chunk(fd, req_id, created, srv->model_id,
                                        pending.data, pending.len, NULL);
                }
            }
        }
    }

    /* Save post-turn checkpoint in slot 2 so multi-turn follow-ups can reuse KV + Conv state */
    if (!client_closed && all_ids && !strcmp(finish_reason, "stop") && think_buf.len == 0) {
        int32_t end_ids[8];
        int n_end = lfm_tok_encode(srv->tk, "<|im_end|>\n", 11, 1, end_ids, 8);
        if (n_end > 0 && lfm_session_pos(srv->s) + n_end < srv->ctx) {
            if (lfm_forward(srv->s, end_ids, n_end, NULL) == 0) {
                for (int i = 0; i < n_end; i++) all_ids[n_all++] = end_ids[i];
                lfm_sampler_accept_many(&sp, end_ids, n_end);
                cache_slot_save(&srv->cache[2], srv->s, all_ids, n_all, &sp);
            }
        }
    }

    double t2 = serve_now();
    double pp_dt = t1 - t0;
    double tg_dt = t2 - t1;
    double pp_tps = pp_dt > 0.0 ? pp_toks / pp_dt : 0.0;
    double tg_tps = (gen > 1 && tg_dt > 0.0) ? (gen - 1) / tg_dt : (tg_dt > 0.0 ? gen / tg_dt : 0.0);

    fprintf(stderr,
            "[serve] POST %s 200 (%s, pp %d+%d cached @ %.1f tok/s, tg %d @ %.1f tok/s, ctx %d/%d)\n",
            is_chat ? "/v1/chat/completions" : "/v1/completions",
            stream ? "stream" : "json",
            pp_toks, reused_toks, pp_tps, gen, tg_tps,
            lfm_session_pos(srv->s), srv->ctx);

    int out_rc = 0;
    if (stream && !client_closed) {
        if (is_chat) {
            send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL, NULL, 0, NULL, 0, finish_reason);
        } else {
            send_text_sse_chunk(fd, req_id, created, srv->model_id, "", 0, finish_reason);
        }
        out_rc = send_all(fd, "data: [DONE]\n\n", 14);
    } else if (!stream) {
        sbuf resp;
        sbuf_init(&resp);
        sbuf_puts(&resp, "{\"id\":");
        sbuf_puts_json_str(&resp, req_id);
        sbuf_printf(&resp, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                    is_chat ? "chat.completion" : "text_completion", created);
        sbuf_puts_json_str(&resp, srv->model_id);
        sbuf_puts(&resp, ",\"choices\":[{\"index\":0,");
        if (is_chat) {
            sbuf_puts(&resp, "\"message\":{\"role\":\"assistant\",\"content\":");
            sbuf_append_json_str(&resp, content_buf.data ? content_buf.data : "", content_buf.len);
            if (think_buf.len > 0) {
                sbuf_puts(&resp, ",\"reasoning_content\":");
                sbuf_append_json_str(&resp, think_buf.data, think_buf.len);
            }
            sbuf_puts(&resp, "},");
        } else {
            sbuf_puts(&resp, "\"text\":");
            sbuf_append_json_str(&resp, content_buf.data ? content_buf.data : "", content_buf.len);
            sbuf_puts(&resp, ",");
        }
        sbuf_puts(&resp, "\"finish_reason\":");
        sbuf_puts_json_str(&resp, finish_reason);
        sbuf_printf(&resp,
                    "}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n",
                    n_prompt, gen, n_prompt + gen);
        out_rc = send_http_json(fd, 200, "OK", resp.data, resp.len);
        sbuf_free(&resp);
    }

    free(all_ids);
    free(prompt_ids);
    sbuf_free(&think_buf);
    sbuf_free(&content_buf);
    sbuf_free(&pending);
    return out_rc;
}

/* ---------- HTTP connection reader & router ---------- */

static long parse_content_length(const char *hdr, size_t hdr_len) {
    const char *p = hdr;
    const char *end = hdr + hdr_len;
    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t line_len = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (line_len >= 15 && !strncasecmp(p, "Content-Length:", 15)) {
            return strtol(p + 15, NULL, 10);
        }
        if (!nl) break;
        p = nl + 1;
    }
    return 0;
}

int lfm_server_handle_fd(lfm_server *srv, int client_fd) {
    if (!srv || client_fd < 0) return -1;

    sbuf req;
    sbuf_init(&req);
    size_t hdr_end = 0;
    char tmp[4096];

    while (hdr_end == 0) {
        ssize_t n = recv(client_fd, tmp, sizeof tmp, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            sbuf_free(&req);
            return -1;
        }
        if (n == 0) {
            sbuf_free(&req);
            return -1;
        }
        if (sbuf_append(&req, tmp, (size_t)n) != 0 || req.len > (16u << 20)) {
            sbuf_free(&req);
            return -1;
        }
        const char *sep = memmem(req.data, req.len, "\r\n\r\n", 4);
        if (sep) {
            hdr_end = (size_t)(sep - req.data) + 4;
        }
    }

    long content_len = parse_content_length(req.data, hdr_end);
    if (content_len < 0 || content_len > (16L << 20)) {
        sbuf_free(&req);
        return send_http_error(client_fd, 413, "Payload Too Large", "invalid_request_error",
                               "Request body exceeds maximum size");
    }

    size_t total_need = hdr_end + (size_t)content_len;
    while (req.len < total_need) {
        ssize_t n = recv(client_fd, tmp, sizeof tmp, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            sbuf_free(&req);
            return -1;
        }
        if (n == 0) break;
        if (sbuf_append(&req, tmp, (size_t)n) != 0) {
            sbuf_free(&req);
            return -1;
        }
    }

    char method[16] = { 0 };
    char path[256] = { 0 };
    if (sscanf(req.data, "%15s %255s", method, path) != 2) {
        sbuf_free(&req);
        return send_http_error(client_fd, 400, "Bad Request", "invalid_request_error",
                               "Malformed HTTP request line");
    }

    char *q = strchr(path, '?');
    if (q) *q = '\0';

    if (!strcmp(method, "OPTIONS")) {
        const char *resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n";
        int rc = send_all(client_fd, resp, strlen(resp));
        sbuf_free(&req);
        return rc;
    }

    if (!strcmp(method, "GET") && (!strcmp(path, "/health") || !strcmp(path, "/v1/health"))) {
        int rc = handle_health(srv, client_fd);
        sbuf_free(&req);
        return rc;
    }

    if (!strcmp(method, "GET") && (!strcmp(path, "/v1/models") || !strcmp(path, "/models"))) {
        int rc = handle_models(srv, client_fd);
        sbuf_free(&req);
        return rc;
    }

    int is_chat_ep = (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/chat/completions"));
    int is_cmpl_ep = (!strcmp(path, "/v1/completions") || !strcmp(path, "/completions"));

    if (!strcmp(method, "POST") && (is_chat_ep || is_cmpl_ep)) {
        const char *body = req.data + hdr_end;
        jval *root = j_parse(body);
        if (!root || root->type != J_OBJ) {
            jval_free(root);
            sbuf_free(&req);
            return send_http_error(client_fd, 400, "Bad Request", "invalid_request_error",
                                   "Invalid JSON request body");
        }
        int rc = handle_completions_common(srv, client_fd, root, is_chat_ep);
        jval_free(root);
        sbuf_free(&req);
        return rc;
    }

    sbuf_free(&req);
    return send_http_error(client_fd, 404, "Not Found", "invalid_request_error",
                           "Unknown endpoint (supported: GET /v1/models, POST /v1/chat/completions, POST /v1/completions, GET /health)");
}

/* ---------- main TCP accept loop ---------- */

int lfm_serve_run(lfm_engine *e, const lfm_model *m, lfm_tok *tk, int ctx, const lfm_serve_cfg *cfg) {
    lfm_server *srv = lfm_server_new(e, m, tk, ctx, cfg);
    if (!srv) {
        fprintf(stderr, "error: out of memory initializing server session\n");
        return 1;
    }

    const char *host = (cfg->host && *cfg->host) ? cfg->host : "127.0.0.1";
    int port = cfg->port > 0 ? cfg->port : 8080;

    char port_str[16];
    snprintf(port_str, sizeof port_str, "%d", port);

    struct addrinfo hints = { 0 }, *res = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    if (getaddrinfo(host, port_str, &hints, &res) != 0 || !res) {
        fprintf(stderr, "error: could not resolve bind address '%s:%d'\n", host, port);
        lfm_server_free(srv);
        return 1;
    }

    int listen_fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        listen_fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (listen_fd < 0) continue;
        int yes = 1;
        setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
        if (bind(listen_fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(listen_fd);
        listen_fd = -1;
    }
    freeaddrinfo(res);

    if (listen_fd < 0) {
        fprintf(stderr, "error: failed to bind to %s:%d (%s)\n", host, port, strerror(errno));
        lfm_server_free(srv);
        return 1;
    }

    if (listen(listen_fd, 16) != 0) {
        fprintf(stderr, "error: listen() failed on %s:%d (%s)\n", host, port, strerror(errno));
        close(listen_fd);
        lfm_server_free(srv);
        return 1;
    }

    struct sigaction sa = { 0 };
    sa.sa_handler = on_serve_sig;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);
    g_serve_stop = 0;

    fprintf(stderr,
            "lfmolith serve listening on http://%s:%d/v1 (model: %s, kernel: %s, %d threads, ctx: %d, think: %s)\n",
            host, port, srv->model_id, lfm_engine_kernel(e), lfm_engine_threads(e),
            srv->ctx, srv->cfg.think ? "on" : "off");

    while (!g_serve_stop) {
        struct sockaddr_storage ss;
        socklen_t slen = sizeof ss;
        int cfd = accept(listen_fd, (struct sockaddr *)&ss, &slen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("accept");
            break;
        }
        int one = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        lfm_server_handle_fd(srv, cfd);
        close(cfd);
    }

    fprintf(stderr, "\nlfmolith serve shutting down.\n");
    close(listen_fd);
    lfm_server_free(srv);
    return 0;
}
