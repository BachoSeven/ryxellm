#define _GNU_SOURCE
#include "serve.h"
#include "chat_fmt.h"
#include "vision.h"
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
    lfm_vision      *vis;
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

static lfm_chat_style srv_chat_style(const lfm_server *srv) {
    if (!srv || !srv->m) return LFM_CHAT_CHATML;
    if (srv->m->cfg.arch == ARCH_GEMMA4) return LFM_CHAT_GEMMA4;
    if (srv->m->cfg.arch == ARCH_QWEN35) return LFM_CHAT_QWEN35;
    return LFM_CHAT_CHATML;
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
    if (cfg->mmproj_path && *cfg->mmproj_path) {
        srv->vis = lfm_vision_open(cfg->mmproj_path, lfm_engine_threads(e));
        if (!srv->vis) {
            lfm_server_free(srv);
            return NULL;
        }
        if (cfg->image_max_size != 0) lfm_vision_set_max_size(srv->vis, cfg->image_max_size);
    }
    if (!srv->s || !srv->lg) {
        lfm_server_free(srv);
        return NULL;
    }
    lfm_chat_fmt fmt;
    tools_get_chat_fmt(srv_chat_style(srv), &fmt);
    srv->n_think_end = lfm_tok_encode(tk, fmt.think_close, (int)strlen(fmt.think_close), 1, srv->think_end_ids, 8);
    return srv;
}

void lfm_server_free(lfm_server *srv) {
    if (!srv) return;
    for (int i = 0; i < MAX_CACHED_CKPTS; i++) {
        cache_slot_clear(&srv->cache[i]);
    }
    free(srv->lg);
    lfm_vision_close(srv->vis);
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

/* ---------- message extraction, tool schemas & ChatML formatting ---------- */

static int sbuf_append_jval(sbuf *b, const jval *v) {
    if (!v || v->type == J_NULL) return sbuf_puts(b, "null");
    switch (v->type) {
        case J_BOOL:
            return sbuf_puts(b, v->bval ? "true" : "false");
        case J_NUM: {
            double d = v->nval;
            long long ll = (long long)d;
            if ((double)ll == d && d >= -9007199254740992.0 && d <= 9007199254740992.0) {
                return sbuf_printf(b, "%lld", ll);
            }
            return sbuf_printf(b, "%.15g", d);
        }
        case J_STR:
            return sbuf_append_json_str(b, v->sval ? v->sval : "", v->slen);
        case J_ARR:
            if (sbuf_puts(b, "[") != 0) return -1;
            for (int i = 0; i < v->count; i++) {
                if (i > 0 && sbuf_puts(b, ",") != 0) return -1;
                if (sbuf_append_jval(b, v->vals[i]) != 0) return -1;
            }
            return sbuf_puts(b, "]");
        case J_OBJ:
            if (sbuf_puts(b, "{") != 0) return -1;
            for (int i = 0; i < v->count; i++) {
                if (i > 0 && sbuf_puts(b, ",") != 0) return -1;
                if (sbuf_puts_json_str(b, v->keys[i]) != 0) return -1;
                if (sbuf_puts(b, ":") != 0) return -1;
                if (sbuf_append_jval(b, v->vals[i]) != 0) return -1;
            }
            return sbuf_puts(b, "}");
        default:
            return sbuf_puts(b, "null");
    }
}

static int sbuf_put_g4_str(sbuf *out, const char *s, size_t n) {
    if (sbuf_puts(out, "<|\"|>") != 0) return -1;
    if (s && n > 0 && sbuf_append(out, s, n) != 0) return -1;
    return sbuf_puts(out, "<|\"|>");
}

static int sbuf_put_upper(sbuf *out, const char *s) {
    for (const char *p = s; p && *p; p++) {
        char c = (char)toupper((unsigned char)*p);
        if (sbuf_append(out, &c, 1) != 0) return -1;
    }
    return 0;
}

static int append_gemma4_arg(sbuf *out, const jval *v, int escape_keys) {
    if (!v || v->type == J_NULL) return sbuf_puts(out, "null");
    if (v->type == J_STR) return sbuf_put_g4_str(out, v->sval, v->slen);
    if (v->type == J_BOOL) return sbuf_puts(out, v->bval ? "true" : "false");
    if (v->type == J_NUM) return sbuf_append_jval(out, v);
    if (v->type == J_ARR) {
        if (sbuf_puts(out, "[") != 0) return -1;
        for (int i = 0; i < v->count; i++) {
            if (i > 0 && sbuf_puts(out, ",") != 0) return -1;
            if (append_gemma4_arg(out, v->vals[i], escape_keys) != 0) return -1;
        }
        return sbuf_puts(out, "]");
    }
    if (v->type == J_OBJ) {
        if (sbuf_puts(out, "{") != 0) return -1;
        for (int i = 0; i < v->count; i++) {
            if (i > 0 && sbuf_puts(out, ",") != 0) return -1;
            const char *k = v->keys[i] ? v->keys[i] : "";
            if (escape_keys) { if (sbuf_put_g4_str(out, k, strlen(k)) != 0) return -1; }
            else { if (sbuf_puts(out, k) != 0) return -1; }
            if (sbuf_puts(out, ":") != 0) return -1;
            if (append_gemma4_arg(out, v->vals[i], escape_keys) != 0) return -1;
        }
        return sbuf_puts(out, "}");
    }
    return 0;
}

static int append_gemma4_schema_obj(sbuf *out, const jval *obj) {
    if (!obj || obj->type != J_OBJ) return 0;
    const jval *props = j_get(obj, "properties");
    const jval *req = j_get(obj, "required");
    const char *ptype = j_str(j_get(obj, "type"), NULL);
    const char *desc = j_str(j_get(obj, "description"), NULL);
    int comma = 0;
    if (sbuf_puts(out, "{") != 0) return -1;
    if (desc) {
        if (sbuf_puts(out, "description:") != 0 || sbuf_put_g4_str(out, desc, strlen(desc)) != 0) return -1;
        comma = 1;
    }
    if (props && props->type == J_OBJ) {
        if (comma && sbuf_puts(out, ",") != 0) return -1;
        if (sbuf_puts(out, "properties:{") != 0) return -1;
        for (int i = 0; i < props->count; i++) {
            if (i > 0 && sbuf_puts(out, ",") != 0) return -1;
            if (sbuf_puts(out, props->keys[i]) != 0 || sbuf_puts(out, ":") != 0) return -1;
            if (append_gemma4_schema_obj(out, props->vals[i]) != 0) return -1;
        }
        if (sbuf_puts(out, "}") != 0) return -1;
        comma = 1;
    }
    if (req && req->type == J_ARR && req->count > 0) {
        if (comma && sbuf_puts(out, ",") != 0) return -1;
        if (sbuf_puts(out, "required:[") != 0) return -1;
        for (int i = 0; i < req->count; i++) {
            const char *rs = j_str(req->vals[i], NULL);
            if (i > 0 && sbuf_puts(out, ",") != 0) return -1;
            if (rs && sbuf_put_g4_str(out, rs, strlen(rs)) != 0) return -1;
        }
        if (sbuf_puts(out, "]") != 0) return -1;
        comma = 1;
    }
    if (ptype) {
        if (comma && sbuf_puts(out, ",") != 0) return -1;
        if (sbuf_puts(out, "type:<|\"|>") != 0 || sbuf_put_upper(out, ptype) != 0 || sbuf_puts(out, "<|\"|>") != 0) return -1;
    }
    return sbuf_puts(out, "}");
}

static int append_tools_schema(sbuf *out, const jval *tools, lfm_chat_style style) {
    if (!tools || tools->type != J_ARR || tools->count == 0) return 0;
    if (style == LFM_CHAT_GEMMA4) {
        for (int i = 0; i < tools->count; i++) {
            const jval *el = tools->vals[i];
            if (!el || el->type != J_OBJ) continue;
            const jval *fn = j_get(el, "function");
            if (!fn || fn->type != J_OBJ) fn = el;
            const char *name = j_str(j_get(fn, "name"), NULL);
            const char *desc = j_str(j_get(fn, "description"), "");
            const jval *params = j_get(fn, "parameters");
            if (!name || !*name) continue;
            if (sbuf_printf(out, "<|tool>declaration:%s{description:", name) != 0) return -1;
            if (sbuf_put_g4_str(out, desc, strlen(desc)) != 0) return -1;
            if (params && params->type == J_OBJ) {
                if (sbuf_puts(out, ",parameters:") != 0 || append_gemma4_schema_obj(out, params) != 0) return -1;
            }
            if (sbuf_puts(out, "}<tool|>") != 0) return -1;
        }
        return 0;
    }
    if (style == LFM_CHAT_QWEN35) {
        if (sbuf_puts(out, "# Tools\n\nYou have access to the following functions:\n\n") != 0) return -1;
    }
    if (sbuf_puts(out, "<tools>\n") != 0) return -1;
    for (int i = 0; i < tools->count; i++) {
        const jval *el = tools->vals[i];
        if (!el || el->type != J_OBJ) continue;
        const jval *fn = j_get(el, "function");
        if (!fn || fn->type != J_OBJ) fn = el;
        if (sbuf_append_jval(out, fn) != 0) return -1;
        if (sbuf_puts(out, "\n") != 0) return -1;
    }
    if (style == LFM_CHAT_QWEN35) {
        return sbuf_puts(out,
            "</tools>\n\n"
            "If you choose to call a function only reply in the following format with NO suffix:\n\n"
            "<tool_call>\n<function=example_function>\n<parameter=example_parameter>\nvalue\n"
            "</parameter>\n</function>\n</tool_call>\n\n"
            "<IMPORTANT>\nReminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional extra parameters\n"
            "- You MUST NOT include any other text in the response if you call a function\n"
            "</IMPORTANT>\n");
    }
    return sbuf_puts(out, "</tools>\n");
}

static int append_assistant_tool_calls(sbuf *out, const jval *tool_calls, lfm_chat_style style) {
    if (!tool_calls || tool_calls->type != J_ARR) return 0;
    for (int i = 0; i < tool_calls->count; i++) {
        const jval *tc = tool_calls->vals[i];
        if (!tc || tc->type != J_OBJ) continue;
        const jval *fn = j_get(tc, "function");
        const char *name = fn ? j_str(j_get(fn, "name"), NULL) : j_str(j_get(tc, "name"), NULL);
        if (!name || !*name) continue;
        const jval *args_v = fn ? j_get(fn, "arguments") : j_get(tc, "arguments");
        jval *parsed_args = NULL;
        const jval *args_obj = NULL;
        if (args_v && args_v->type == J_STR && args_v->sval) {
            parsed_args = j_parse(args_v->sval);
            if (parsed_args && parsed_args->type == J_OBJ) args_obj = parsed_args;
        } else if (args_v && args_v->type == J_OBJ) {
            args_obj = args_v;
        }
        if (style == LFM_CHAT_GEMMA4) {
            sbuf_printf(out, "<|tool_call>call:%s{", name);
            if (args_obj) {
                for (int k = 0; k < args_obj->count; k++) {
                    const char *pkey = args_obj->keys[k];
                    const jval *pval = args_obj->vals[k];
                    if (!pkey || !pval) continue;
                    if (k > 0) sbuf_puts(out, ",");
                    sbuf_printf(out, "%s:", pkey);
                    append_gemma4_arg(out, pval, 1);
                }
            } else if (args_v && args_v->type == J_STR && args_v->sval) {
                const char *as = args_v->sval;
                size_t al = args_v->slen;
                while (al > 0 && isspace((unsigned char)*as)) { as++; al--; }
                while (al > 0 && isspace((unsigned char)as[al - 1])) al--;
                if (al >= 2 && as[0] == '{' && as[al - 1] == '}') { as++; al -= 2; }
                sbuf_append(out, as, al);
            }
            sbuf_puts(out, "}<tool_call|>");
        } else {
            sbuf_printf(out, "<tool_call>\n<function=%s>\n", name);
            if (args_obj) {
                for (int k = 0; k < args_obj->count; k++) {
                    const char *pkey = args_obj->keys[k];
                    const jval *pval = args_obj->vals[k];
                    if (!pkey || !pval) continue;
                    sbuf_printf(out, "<parameter=%s>\n", pkey);
                    if (pval->type == J_STR) {
                        if (pval->sval && pval->slen > 0) sbuf_append(out, pval->sval, pval->slen);
                    } else {
                        sbuf_append_jval(out, pval);
                    }
                    sbuf_puts(out, "\n</parameter>\n");
                }
            }
            sbuf_puts(out, "</function>\n</tool_call>\n");
        }
        jval_free(parsed_args);
    }
    return 0;
}

typedef struct {
    const char *urls[16];
    int n;
} serve_imgs;

static int append_message_content_ex(sbuf *out, const jval *content, serve_imgs *imgs) {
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
                } else if (!strcmp(ptype, "image_url") || !strcmp(ptype, "input_image")) {
                    const jval *iu = j_get(part, "image_url");
                    const char *url = NULL;
                    if (iu && iu->type == J_OBJ) url = j_str(j_get(iu, "url"), NULL);
                    else if (iu && iu->type == J_STR) url = iu->sval;
                    if (url && imgs && imgs->n < 16) {
                        imgs->urls[imgs->n++] = url;
                        if (sbuf_puts(out, "<|vision_start|><|image|><|vision_end|>") != 0) return -1;
                    }
                }
            }
        }
        return 0;
    }
    return 0;
}

static int append_message_content(sbuf *out, const jval *content) {
    return append_message_content_ex(out, content, NULL);
}

static const char *find_tool_name_for_msg(const jval *messages, int tool_idx) {
    const jval *tmsg = messages->vals[tool_idx];
    const char *explicit_name = j_str(j_get(tmsg, "name"), NULL);
    if (explicit_name && *explicit_name) return explicit_name;
    const char *tcid = j_str(j_get(tmsg, "tool_call_id"), NULL);
    for (int j = tool_idx - 1; j >= 0; j--) {
        const jval *pm = messages->vals[j];
        if (!pm || pm->type != J_OBJ) continue;
        const char *r = j_str(j_get(pm, "role"), "");
        if (!strcmp(r, "tool")) continue;
        if (!strcmp(r, "assistant")) {
            const jval *tcs = j_get(pm, "tool_calls");
            if (tcs && tcs->type == J_ARR) {
                for (int k = 0; k < tcs->count; k++) {
                    const jval *tc = tcs->vals[k];
                    const char *id = j_str(j_get(tc, "id"), NULL);
                    if (!tcid || (id && !strcmp(id, tcid))) {
                        const jval *fn = j_get(tc, "function");
                        const char *nm = fn ? j_str(j_get(fn, "name"), NULL) : j_str(j_get(tc, "name"), NULL);
                        if (nm && *nm) return nm;
                    }
                }
            }
        }
        break;
    }
    return "unknown";
}

static int build_gemma4_prompt(const lfm_server *srv, const jval *tools, const jval *messages, int think,
                               sbuf *prompt_out, size_t *prefix_chars_out, serve_imgs *imgs,
                               int *gen_in_think_out) {
    int has_req_tools = (tools && tools->type == J_ARR && tools->count > 0);
    int first_is_sys = 0;
    const jval *m0 = messages->vals[0];
    if (m0 && m0->type == J_OBJ) {
        const char *r0 = j_str(j_get(m0, "role"), "");
        if (!strcmp(r0, "system") || !strcmp(r0, "developer")) first_is_sys = 1;
    }
    int start_idx = first_is_sys ? 1 : 0;
    int has_sys_text = (srv->cfg.system_prompt && *srv->cfg.system_prompt) || first_is_sys;
    if (think || has_req_tools || has_sys_text) {
        sbuf_puts(prompt_out, "<|turn>system\n");
        if (think) sbuf_puts(prompt_out, "<|think|>\n");
        if (first_is_sys) {
            if (append_message_content_ex(prompt_out, j_get(m0, "content"), imgs) != 0) return -1;
        } else if (srv->cfg.system_prompt && *srv->cfg.system_prompt) {
            sbuf_puts(prompt_out, srv->cfg.system_prompt);
        }
        if (has_req_tools) append_tools_schema(prompt_out, tools, LFM_CHAT_GEMMA4);
        sbuf_puts(prompt_out, "<turn|>\n");
        if (prefix_chars_out && start_idx == 1) *prefix_chars_out = prompt_out->len;
    }

    int last_user_idx = -1;
    for (int i = start_idx; i < messages->count; i++) {
        const jval *m = messages->vals[i];
        if (m && m->type == J_OBJ && !strcmp(j_str(j_get(m, "role"), ""), "user")) last_user_idx = i;
    }

    const char *prev_role = "";
    const char *last_role = "";
    for (int i = start_idx; i < messages->count; i++) {
        if (i == messages->count - 1 && i > start_idx && prefix_chars_out) {
            *prefix_chars_out = prompt_out->len;
        }
        const jval *msg = messages->vals[i];
        if (!msg || msg->type != J_OBJ) return -1;
        const char *role = j_str(j_get(msg, "role"), "user");
        const char *next_role = (i + 1 < messages->count && messages->vals[i + 1] && messages->vals[i + 1]->type == J_OBJ)
            ? j_str(j_get(messages->vals[i + 1], "role"), "user") : NULL;

        if (!strcmp(role, "tool")) {
            if (strcmp(prev_role, "assistant") != 0 && strcmp(prev_role, "tool") != 0) {
                sbuf_puts(prompt_out, "<|turn>model\n");
            }
            const char *tname = find_tool_name_for_msg(messages, i);
            sbuf tc_c;
            sbuf_init(&tc_c);
            sbuf_puts(&tc_c, "");
            append_message_content(&tc_c, j_get(msg, "content"));
            sbuf_printf(prompt_out, "<|tool_response>response:%s{value:", tname);
            sbuf_put_g4_str(prompt_out, tc_c.data, tc_c.len);
            sbuf_puts(prompt_out, "}<tool_response|>");
            sbuf_free(&tc_c);
            if (next_role && strcmp(next_role, "tool") != 0 && strcmp(next_role, "assistant") != 0) {
                sbuf_puts(prompt_out, "<turn|>\n");
            }
        } else if (!strcmp(role, "assistant")) {
            if (strcmp(prev_role, "assistant") != 0 && strcmp(prev_role, "tool") != 0) {
                sbuf_puts(prompt_out, "<|turn>model\n");
            }
            const jval *reasoning = j_get(msg, "reasoning_content");
            if (!reasoning) reasoning = j_get(msg, "thinking");
            if (i > last_user_idx && reasoning && reasoning->type == J_STR && reasoning->slen > 0) {
                sbuf_puts(prompt_out, "<|channel>thought\n");
                sbuf_append(prompt_out, reasoning->sval, reasoning->slen);
                sbuf_puts(prompt_out, "\n<channel|>");
            }
            if (append_message_content_ex(prompt_out, j_get(msg, "content"), imgs) != 0) return -1;
            const jval *tcs = j_get(msg, "tool_calls");
            int has_tcs = (tcs && tcs->type == J_ARR && tcs->count > 0);
            if (has_tcs) append_assistant_tool_calls(prompt_out, tcs, LFM_CHAT_GEMMA4);
            if (!next_role || (strcmp(next_role, "tool") != 0 && strcmp(next_role, "assistant") != 0)) {
                sbuf_puts(prompt_out, "<turn|>\n");
            }
        } else {
            const char *g4_role = (!strcmp(role, "developer")) ? "system" : role;
            sbuf_printf(prompt_out, "<|turn>%s\n", g4_role);
            if (append_message_content_ex(prompt_out, j_get(msg, "content"), imgs) != 0) return -1;
            sbuf_puts(prompt_out, "<turn|>\n");
        }
        prev_role = role;
        last_role = role;
    }

    if (!strcmp(last_role, "tool")) {
        if (think) sbuf_puts(prompt_out, "<|channel>thought\n");
        if (gen_in_think_out) *gen_in_think_out = think ? 1 : 0;
    } else {
        sbuf_puts(prompt_out, "<|turn>model\n");
        if (!think) sbuf_puts(prompt_out, "<|channel>thought\n<channel|>");
        if (gen_in_think_out) *gen_in_think_out = 0;
    }
    return 0;
}

static int build_chatml_prompt_ex(const lfm_server *srv, const jval *root, const jval *messages, int think,
                                  sbuf *prompt_out, size_t *prefix_chars_out, serve_imgs *imgs,
                                  int *gen_in_think_out) {
    if (!messages || messages->type != J_ARR || messages->count == 0) return -1;
    if (prefix_chars_out) *prefix_chars_out = 0;

    const jval *tools = root ? j_get(root, "tools") : NULL;
    lfm_chat_style style = srv_chat_style(srv);
    if (style == LFM_CHAT_GEMMA4) {
        return build_gemma4_prompt(srv, tools, messages, think, prompt_out, prefix_chars_out, imgs, gen_in_think_out);
    }
    if (gen_in_think_out) *gen_in_think_out = think ? 1 : 0;

    int has_req_tools = (tools && tools->type == J_ARR && tools->count > 0);

    int first_is_sys = 0;
    const jval *m0 = messages->vals[0];
    if (m0 && m0->type == J_OBJ) {
        const char *r0 = j_str(j_get(m0, "role"), "");
        if (!strcmp(r0, "system") || !strcmp(r0, "developer")) first_is_sys = 1;
    }

    if (!first_is_sys && ((srv->cfg.system_prompt && *srv->cfg.system_prompt) || has_req_tools)) {
        sbuf_puts(prompt_out, "<|im_start|>system\n");
        if (has_req_tools) {
            append_tools_schema(prompt_out, tools, style);
        }
        if (srv->cfg.system_prompt && *srv->cfg.system_prompt) {
            if (style == LFM_CHAT_QWEN35 && has_req_tools) sbuf_puts(prompt_out, "\n");
            sbuf_puts(prompt_out, srv->cfg.system_prompt);
        }
        sbuf_puts(prompt_out, "<|im_end|>\n");
        if (prefix_chars_out) *prefix_chars_out = prompt_out->len;
    }

    int in_qwen_tool_group = 0;
    for (int i = 0; i < messages->count; i++) {
        if (i == messages->count - 1 && i > 0 && prefix_chars_out) {
            *prefix_chars_out = prompt_out->len;
        }
        const jval *msg = messages->vals[i];
        if (!msg || msg->type != J_OBJ) return -1;
        const char *role = j_str(j_get(msg, "role"), "user");
        if (!strcmp(role, "developer")) role = "system";

        if (style == LFM_CHAT_QWEN35 && !strcmp(role, "tool")) {
            if (!in_qwen_tool_group) {
                sbuf_puts(prompt_out, "<|im_start|>user\n");
                in_qwen_tool_group = 1;
            } else {
                sbuf_puts(prompt_out, "\n");
            }
            sbuf tc_c;
            sbuf_init(&tc_c);
            sbuf_puts(&tc_c, "");
            append_message_content(&tc_c, j_get(msg, "content"));
            int already_wrapped = (tc_c.len >= 15 && tc_c.data && !strncmp(tc_c.data, "<tool_response>", 15));
            if (!already_wrapped) sbuf_puts(prompt_out, "<tool_response>\n");
            if (tc_c.len > 0) {
                sbuf_append(prompt_out, tc_c.data, tc_c.len);
                if (!already_wrapped && tc_c.data[tc_c.len - 1] != '\n') sbuf_puts(prompt_out, "\n");
            }
            if (!already_wrapped) sbuf_puts(prompt_out, "</tool_response>");
            sbuf_free(&tc_c);
            const char *next_role = NULL;
            if (i + 1 < messages->count && messages->vals[i + 1] && messages->vals[i + 1]->type == J_OBJ) {
                next_role = j_str(j_get(messages->vals[i + 1], "role"), "user");
            }
            if (!next_role || strcmp(next_role, "tool") != 0) {
                sbuf_puts(prompt_out, "<|im_end|>\n");
                in_qwen_tool_group = 0;
            }
            continue;
        }

        sbuf_printf(prompt_out, "<|im_start|>%s\n", role);
        if (i == 0 && first_is_sys && has_req_tools) {
            sbuf sys_c;
            sbuf_init(&sys_c);
            sbuf_puts(&sys_c, "");
            append_message_content(&sys_c, j_get(msg, "content"));
            if (!strstr(sys_c.data, "<tools>")) {
                append_tools_schema(prompt_out, tools, style);
                if (style == LFM_CHAT_QWEN35 && sys_c.len > 0) sbuf_puts(prompt_out, "\n");
            }
            if (sys_c.len > 0) sbuf_append(prompt_out, sys_c.data, sys_c.len);
            sbuf_free(&sys_c);
            sbuf_puts(prompt_out, "<|im_end|>\n");
            continue;
        }
        const jval *reasoning = j_get(msg, "reasoning_content");
        if (!reasoning) reasoning = j_get(msg, "thinking");
        if (!strcmp(role, "assistant") && reasoning && reasoning->type == J_STR && reasoning->slen > 0) {
            if (style == LFM_CHAT_QWEN35) {
                sbuf_puts(prompt_out, "<think>\n");
                sbuf_append(prompt_out, reasoning->sval, reasoning->slen);
                sbuf_puts(prompt_out, "\n</think>\n\n");
            } else {
                sbuf_puts(prompt_out, "<think>");
                sbuf_append(prompt_out, reasoning->sval, reasoning->slen);
                sbuf_puts(prompt_out, "</think>");
            }
        }
        if (!strcmp(role, "tool")) {
            sbuf tc_c;
            sbuf_init(&tc_c);
            sbuf_puts(&tc_c, "");
            append_message_content(&tc_c, j_get(msg, "content"));
            int already_wrapped = (tc_c.len >= 15 && tc_c.data && !strncmp(tc_c.data, "<tool_response>", 15));
            if (!already_wrapped) sbuf_puts(prompt_out, "<tool_response>\n");
            if (tc_c.len > 0) {
                sbuf_append(prompt_out, tc_c.data, tc_c.len);
                if (!already_wrapped && tc_c.data[tc_c.len - 1] != '\n') sbuf_puts(prompt_out, "\n");
            }
            if (!already_wrapped) sbuf_puts(prompt_out, "</tool_response>");
            sbuf_free(&tc_c);
        } else {
            if (append_message_content_ex(prompt_out, j_get(msg, "content"), imgs) != 0) return -1;
            if (!strcmp(role, "assistant")) {
                append_assistant_tool_calls(prompt_out, j_get(msg, "tool_calls"), style);
            }
        }
        sbuf_puts(prompt_out, "<|im_end|>\n");
    }

    if (style == LFM_CHAT_QWEN35) {
        sbuf_puts(prompt_out, think ? "<|im_start|>assistant\n<think>\n"
                                    : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    } else if (think) {
        sbuf_puts(prompt_out, "<|im_start|>assistant\n<think>");
    } else {
        sbuf_puts(prompt_out, "<|im_start|>assistant\n<think></think>");
    }
    return 0;
}

static int build_chatml_prompt(const lfm_server *srv, const jval *root, const jval *messages, int think,
                               sbuf *prompt_out, size_t *prefix_chars_out) {
    return build_chatml_prompt_ex(srv, root, messages, think, prompt_out, prefix_chars_out, NULL, NULL);
}

/* ---------- <tool_call> output parser ---------- */

typedef struct {
    char id[64];
    sbuf name;
    sbuf arguments;
} parsed_tool_call;

static void parsed_tool_call_free(parsed_tool_call *tc) {
    if (!tc) return;
    sbuf_free(&tc->name);
    sbuf_free(&tc->arguments);
}

static size_t prefix_hold_len(const char *buf, size_t len, const char *tag, size_t tag_len) {
    if (!buf || len == 0 || !tag || tag_len <= 1) return 0;
    size_t max_k = (tag_len - 1 < len) ? (tag_len - 1) : len;
    for (size_t k = max_k; k >= 1; k--) {
        if (memcmp(buf + len - k, tag, k) == 0) return k;
    }
    return 0;
}

static const char *lookup_param_type_in_schema_obj(const jval *fn_obj, const char *param_name) {
    if (!fn_obj || fn_obj->type != J_OBJ || !param_name) return NULL;
    const jval *params = j_get(fn_obj, "parameters");
    if (!params || params->type != J_OBJ) return NULL;
    const jval *props = j_get(params, "properties");
    if (!props || props->type != J_OBJ) return NULL;
    const jval *prop = j_get(props, param_name);
    if (!prop || prop->type != J_OBJ) return NULL;
    return j_str(j_get(prop, "type"), NULL);
}

static void lookup_param_schema_type(const jval *root, const char *sys_prompt,
                                     const char *func_name, const char *param_name,
                                     char *type_out, size_t type_cap) {
    type_out[0] = '\0';
    if (!func_name || !param_name || type_cap == 0) return;

    const jval *tools = root ? j_get(root, "tools") : NULL;
    if (tools && tools->type == J_ARR) {
        for (int i = 0; i < tools->count; i++) {
            const jval *el = tools->vals[i];
            if (!el || el->type != J_OBJ) continue;
            const jval *fn = j_get(el, "function");
            if (!fn || fn->type != J_OBJ) fn = el;
            const char *nm = j_str(j_get(fn, "name"), "");
            if (!strcmp(nm, func_name)) {
                const char *tp = lookup_param_type_in_schema_obj(fn, param_name);
                if (tp) snprintf(type_out, type_cap, "%s", tp);
                return;
            }
        }
    }

    /* Also check <tools>...</tools> embedded in system message or srv->cfg.system_prompt */
    const char *sources[2] = { sys_prompt, NULL };
    const jval *msgs = root ? j_get(root, "messages") : NULL;
    if (msgs && msgs->type == J_ARR && msgs->count > 0) {
        const jval *m0 = msgs->vals[0];
        if (m0 && m0->type == J_OBJ) {
            const jval *c0 = j_get(m0, "content");
            if (c0 && c0->type == J_STR) sources[1] = c0->sval;
        }
    }
    for (int s = 0; s < 2; s++) {
        const char *src = sources[s];
        if (!src) continue;
        const char *ts = strstr(src, "<tools>");
        const char *te = ts ? strstr(ts, "</tools>") : NULL;
        if (!ts || !te) continue;
        const char *p = ts + 7;
        while (p < te) {
            while (p < te && (*p == '\n' || *p == '\r' || *p == ' ' || *p == '\t')) p++;
            if (p >= te) break;
            const char *nl = memchr(p, '\n', (size_t)(te - p));
            size_t llen = nl ? (size_t)(nl - p) : (size_t)(te - p);
            if (llen > 2 && *p == '{') {
                char *line = strndup(p, llen);
                if (line) {
                    jval *obj = j_parse(line);
                    free(line);
                    if (obj && obj->type == J_OBJ) {
                        const jval *fn = j_get(obj, "function");
                        if (!fn || fn->type != J_OBJ) fn = obj;
                        const char *nm = j_str(j_get(fn, "name"), "");
                        if (!strcmp(nm, func_name)) {
                            const char *tp = lookup_param_type_in_schema_obj(fn, param_name);
                            if (tp) snprintf(type_out, type_cap, "%s", tp);
                            jval_free(obj);
                            return;
                        }
                    }
                    jval_free(obj);
                }
            }
            p += llen + 1;
        }
    }
}

static void append_param_json_value(sbuf *args_out, const char *val, size_t val_len, const char *schema_type) {
    if (schema_type && !strcmp(schema_type, "string")) {
        sbuf_append_json_str(args_out, val, val_len);
        return;
    }

    const char *ts = val;
    const char *te = val + val_len;
    while (ts < te && (*ts == ' ' || *ts == '\t' || *ts == '\r' || *ts == '\n')) ts++;
    while (te > ts && (*(te - 1) == ' ' || *(te - 1) == '\t' || *(te - 1) == '\r' || *(te - 1) == '\n')) te--;
    size_t tlen = (size_t)(te - ts);

    if (tlen > 0) {
        int has_nl = (memchr(ts, '\n', tlen) != NULL);
        /* Avoid treating zero-padded strings like "0123" as numbers when schema_type is unknown */
        int leading_zero_num = (tlen > 1 && ts[0] == '0' && isdigit((unsigned char)ts[1]));
        if (!leading_zero_num && (!has_nl || *ts == '[' || *ts == '{')) {
            char *tmp = strndup(ts, tlen);
            if (tmp) {
                jval *jv = j_parse(tmp);
                free(tmp);
                if (jv) {
                    int match = 0;
                    if (schema_type && *schema_type) {
                        if ((!strcmp(schema_type, "integer") || !strcmp(schema_type, "number")) && jv->type == J_NUM) match = 1;
                        else if (!strcmp(schema_type, "boolean") && jv->type == J_BOOL) match = 1;
                        else if (!strcmp(schema_type, "array") && jv->type == J_ARR) match = 1;
                        else if (!strcmp(schema_type, "object") && jv->type == J_OBJ) match = 1;
                    } else {
                        if (jv->type == J_BOOL || jv->type == J_NUM || jv->type == J_ARR || jv->type == J_OBJ) match = 1;
                    }
                    if (match) {
                        sbuf_append_jval(args_out, jv);
                        jval_free(jv);
                        return;
                    }
                    jval_free(jv);
                }
            }
        }
    }
    sbuf_append_json_str(args_out, val, val_len);
}

static int parse_one_tool_call(const char *body, size_t body_len, const jval *root,
                               const char *sys_prompt, uint64_t req_seq, int call_idx,
                               parsed_tool_call *out) {
    memset(out, 0, sizeof *out);
    snprintf(out->id, sizeof out->id, "call_%llu_%d", (unsigned long long)req_seq, call_idx);
    sbuf_init(&out->name);
    sbuf_init(&out->arguments);

    const char *s = body;
    const char *end = body + body_len;
    while (s < end && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) s++;
    while (end > s && (*(end - 1) == ' ' || *(end - 1) == '\t' || *(end - 1) == '\r' || *(end - 1) == '\n')) end--;
    if (s >= end) return 0;

    /* Format 0: Gemma-4 DSL call:name{k:<|"|>v<|"|>} */
    if ((size_t)(end - s) >= 5 && (!memcmp(s, "call:", 5) || !memcmp(s, "<|tool_call>", 12))) {
        char gname[128] = { 0 };
        char gargs[8192] = { 0 };
        if (tools_gemma4_call_to_json(s, (size_t)(end - s), gname, sizeof gname, gargs, sizeof gargs)) {
            sbuf_puts(&out->name, gname);
            sbuf_puts(&out->arguments, gargs[0] ? gargs : "{}");
            return 1;
        }
    }

    /* Format 1: JSON object inside <tool_call>{"name": "...", "arguments": ...}</tool_call> */
    if (*s == '{') {
        char *jtxt = strndup(s, (size_t)(end - s));
        if (jtxt) {
            jval *jo = j_parse(jtxt);
            free(jtxt);
            if (jo && jo->type == J_OBJ) {
                const jval *fn = j_get(jo, "function");
                const char *nm = (fn && fn->type == J_OBJ)
                    ? j_str(j_get(fn, "name"), NULL)
                    : j_str(j_get(jo, "name"), j_str(fn, NULL));
                if (nm && *nm) {
                    sbuf_puts(&out->name, nm);
                    const jval *av = (fn && fn->type == J_OBJ) ? j_get(fn, "arguments") : j_get(jo, "arguments");
                    if (!av) av = j_get(jo, "parameters");
                    if (av && av->type == J_STR && av->sval) {
                        sbuf_append(&out->arguments, av->sval, av->slen);
                    } else if (av && av->type == J_OBJ) {
                        sbuf_append_jval(&out->arguments, av);
                    } else {
                        sbuf_puts(&out->arguments, "{}");
                    }
                    jval_free(jo);
                    return 1;
                }
            }
            jval_free(jo);
        }
    }

    /* Format 2: XML-style <function=name> <parameter=key>val</parameter> </function> */
    const char *fn_tag = memmem(s, (size_t)(end - s), "<function", 9);
    if (!fn_tag) return 0;
    const char *p = fn_tag + 9;
    while (p < end && (*p == ' ' || *p == '\t')) p++;
    if ((size_t)(end - p) >= 4 && !strncmp(p, "name", 4)) {
        p += 4;
        while (p < end && (*p == ' ' || *p == '\t')) p++;
    }
    if (p < end && *p == '=') p++;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '"' || *p == '\'')) p++;
    const char *fn_start = p;
    while (p < end && *p != '>' && *p != ' ' && *p != '\t' && *p != '"' && *p != '\'' && *p != '\r' && *p != '\n') p++;
    size_t fn_len = (size_t)(p - fn_start);
    if (fn_len == 0) return 0;
    sbuf_append(&out->name, fn_start, fn_len);

    const char *gt = memchr(p, '>', (size_t)(end - p));
    if (!gt) { parsed_tool_call_free(out); return 0; }
    p = gt + 1;

    const char *fn_close = memmem(p, (size_t)(end - p), "</function>", 11);
    const char *body_end = fn_close ? fn_close : end;

    sbuf_puts(&out->arguments, "{");
    int n_params = 0;

    while (p < body_end) {
        const char *ptag = memmem(p, (size_t)(body_end - p), "<parameter", 10);
        if (!ptag) break;
        const char *kp = ptag + 10;
        while (kp < body_end && (*kp == ' ' || *kp == '\t')) kp++;
        if ((size_t)(body_end - kp) >= 4 && !strncmp(kp, "name", 4)) {
            kp += 4;
            while (kp < body_end && (*kp == ' ' || *kp == '\t')) kp++;
        }
        if (kp < body_end && *kp == '=') kp++;
        while (kp < body_end && (*kp == ' ' || *kp == '\t' || *kp == '"' || *kp == '\'')) kp++;
        const char *kstart = kp;
        while (kp < body_end && *kp != '>' && *kp != ' ' && *kp != '\t' && *kp != '"' && *kp != '\'' && *kp != '\r' && *kp != '\n') kp++;
        size_t klen = (size_t)(kp - kstart);
        const char *kgt = memchr(kp, '>', (size_t)(body_end - kp));
        if (!kgt || klen == 0) break;

        const char *vstart = kgt + 1;
        const char *pclose = memmem(vstart, (size_t)(body_end - vstart), "</parameter>", 12);
        const char *vend = pclose;
        if (!vend) {
            const char *next_p = memmem(vstart, (size_t)(body_end - vstart), "<parameter", 10);
            vend = next_p ? next_p : body_end;
        }

        const char *vs = vstart;
        const char *ve = vend;
        if (vs < ve && *vs == '\r') vs++;
        if (vs < ve && *vs == '\n') vs++;
        if (ve > vs && *(ve - 1) == '\n') ve--;
        if (ve > vs && *(ve - 1) == '\r') ve--;

        if (n_params > 0) sbuf_puts(&out->arguments, ",");
        sbuf_append_json_str(&out->arguments, kstart, klen);
        sbuf_puts(&out->arguments, ":");

        char kname[128];
        size_t kl = klen < sizeof(kname) - 1 ? klen : sizeof(kname) - 1;
        memcpy(kname, kstart, kl);
        kname[kl] = '\0';

        char stype[64];
        lookup_param_schema_type(root, sys_prompt, out->name.data, kname, stype, sizeof stype);
        append_param_json_value(&out->arguments, vs, (size_t)(ve - vs), stype);
        n_params++;

        p = pclose ? (pclose + 12) : vend;
    }

    sbuf_puts(&out->arguments, "}");
    return 1;
}

/* ---------- prefix cache lookup & prefill ---------- */

static int tokenize_prompt(const lfm_tok *tk, const char *text, size_t text_len,
                           int add_bos, int32_t **ids_out) {
    int cap = (int)text_len + 32;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)cap);
    if (!ids) return -1;
    int off = 0;
    int32_t bos = add_bos ? lfm_tok_bos(tk) : -1;
    if (bos >= 0) ids[off++] = bos;
    int n = lfm_tok_encode(tk, text, (int)text_len, 1, ids + off, cap - off);
    if (n < 0) { free(ids); return -1; }
    if (bos >= 0 && n > 0 && ids[off] == bos) {
        memmove(ids, ids + 1, sizeof(int32_t) * (size_t)n);
        off = 0;
    }
    *ids_out = ids;
    return off + n;
}

static int forward_range_chunked(lfm_server *srv, const int32_t *ids, int from, int to,
                                 float *final_logits, const char *req_id, double t0,
                                 int total_prompt, int start_off) {
    if (from >= to) return 0;
    int chunk_size = lfm_session_batch(srv->s);
    if (chunk_size <= 0) chunk_size = 256;
    for (int off = from; off < to; off += chunk_size) {
        int cn = (to - off < chunk_size) ? (to - off) : chunk_size;
        float *cur_lg = (off + cn == to) ? final_logits : NULL;
        int rc = lfm_forward(srv->s, ids + off, cn, cur_lg);
        if (rc != 0) return rc;
        if (srv->cfg.verbose && (total_prompt - start_off) > chunk_size) {
            int done = off + cn - start_off;
            int total = total_prompt - start_off;
            double now_t = serve_now();
            double speed = (now_t > t0 && done > 0) ? done / (now_t - t0) : 0.0;
            fprintf(stderr, "[serve] %s prefill: %d/%d tokens (%.1f%%) @ %.1f tok/s [pos %d/%d]\n",
                    req_id, done, total, (100.0 * done) / total, speed,
                    lfm_session_pos(srv->s), srv->ctx);
        }
    }
    return 0;
}

static int prefill_with_cache(lfm_server *srv, const int32_t *ids, int n_ids,
                              int prefix_tok_len, lfm_sampler *sp, int *reused_out,
                              const char *req_id, double t0) {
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
        int rc0 = forward_range_chunked(srv, ids, start_off, prefix_tok_len, NULL,
                                        req_id, t0, n_ids, start_off);
        if (rc0 != 0) return rc0;
        int target_slot = (srv->cache[0].ckpt == NULL) ? 0 : 1;
        cache_slot_save(&srv->cache[target_slot], srv->s, ids, prefix_tok_len, sp);
        int rc1 = forward_range_chunked(srv, ids, prefix_tok_len, n_ids, srv->lg,
                                        req_id, t0, n_ids, start_off);
        if (reused_out) *reused_out = start_off;
        return rc1;
    }

    int rc = forward_range_chunked(srv, ids, start_off, n_ids, srv->lg,
                                   req_id, t0, n_ids, start_off);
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

static void append_escaped_json_slice(sbuf *out, const char *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)data[i];
        if (c == '"') sbuf_puts(out, "\\\"");
        else if (c == '\\') sbuf_puts(out, "\\\\");
        else if (c == '\n') sbuf_puts(out, "\\n");
        else if (c == '\r') sbuf_puts(out, "\\r");
        else if (c == '\t') sbuf_puts(out, "\\t");
        else if (c < 0x20) sbuf_printf(out, "\\u%04x", c);
        else sbuf_append(out, &c, 1);
    }
}

static int send_chat_tool_call_start_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                               int tc_index, const char *id, const char *name, size_t name_len) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "data: {\"id\":");
    sbuf_puts_json_str(&b, req_id);
    sbuf_printf(&b, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", created);
    sbuf_puts_json_str(&b, model_id);
    sbuf_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":", tc_index);
    sbuf_puts_json_str(&b, id);
    sbuf_puts(&b, ",\"type\":\"function\",\"function\":{\"name\":");
    sbuf_append_json_str(&b, name ? name : "", name_len);
    sbuf_puts(&b, ",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
    int rc = send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

static int send_chat_tool_call_arg_delta_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                                   int tc_index, const char *arg_delta, size_t delta_len) {
    if (!arg_delta || delta_len == 0) return 0;
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "data: {\"id\":");
    sbuf_puts_json_str(&b, req_id);
    sbuf_printf(&b, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", created);
    sbuf_puts_json_str(&b, model_id);
    sbuf_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":", tc_index);
    sbuf_append_json_str(&b, arg_delta, delta_len);
    sbuf_puts(&b, "}}]},\"finish_reason\":null}]}\n\n");
    int rc = send_all(fd, b.data, b.len);
    sbuf_free(&b);
    return rc;
}

typedef struct {
    int announced;
    int format;
    int args_opened;
    int args_closed;
    int in_param;
    int param_is_str;
    int param_type_decided;
    int param_count;
    size_t param_val_sent;
    size_t scan_off;
    char id[64];
    char name[128];
} tool_stream_state;

static void stream_tool_call_progress(lfm_server *srv, int fd, const char *req_id, long created,
                                      const jval *root, uint64_t cur_seq, int n_tool_calls,
                                      const char *body, size_t body_len,
                                      tool_stream_state *st, int *client_closed) {
    if (*client_closed || !body || body_len == 0) return;

    if (st->id[0] == '\0') {
        snprintf(st->id, sizeof st->id, "call_%llu_%d", (unsigned long long)cur_seq, n_tool_calls);
    }

    if (st->format == 0) {
        size_t sp = 0;
        while (sp < body_len && isspace((unsigned char)body[sp])) sp++;
        if (sp < body_len) {
            if (body[sp] == '{') st->format = 1;
            else if (body[sp] == '<') st->format = 2;
        }
    }

    if (st->format == 2) {
        /* XML format: <function=name><parameter=key>val</parameter></function> */
        if (!st->announced) {
            const char *fn_tag = memmem(body, body_len, "<function", 9);
            if (fn_tag) {
                const char *gt = memchr(fn_tag + 9, '>', body_len - (size_t)(fn_tag + 9 - body));
                if (gt) {
                    const char *p = fn_tag + 9;
                    while (p < gt && (*p == ' ' || *p == '\t')) p++;
                    if ((size_t)(gt - p) >= 4 && !strncmp(p, "name", 4)) {
                        p += 4;
                        while (p < gt && (*p == ' ' || *p == '\t')) p++;
                    }
                    if (p < gt && *p == '=') p++;
                    while (p < gt && (*p == ' ' || *p == '\t' || *p == '"' || *p == '\'')) p++;
                    const char *fn_start = p;
                    while (p < gt && *p != ' ' && *p != '\t' && *p != '"' && *p != '\'' && *p != '\r' && *p != '\n') p++;
                    size_t fn_len = (size_t)(p - fn_start);
                    if (fn_len > 0) {
                        if (fn_len >= sizeof st->name) fn_len = sizeof st->name - 1;
                        memcpy(st->name, fn_start, fn_len);
                        st->name[fn_len] = '\0';
                        if (send_chat_tool_call_start_sse_chunk(fd, req_id, created, srv->model_id,
                                                                n_tool_calls, st->id, st->name, fn_len) != 0) {
                            *client_closed = 1;
                            return;
                        }
                        st->announced = 1;
                        st->scan_off = (size_t)(gt + 1 - body);
                    }
                }
            }
        }

        if (st->announced) {
            while (!*client_closed) {
                if (!st->in_param) {
                    if (st->scan_off > body_len) break;
                    const char *cur_p = body + st->scan_off;
                    size_t rem = body_len - st->scan_off;
                    const char *ptag = memmem(cur_p, rem, "<parameter", 10);
                    const char *fn_close = memmem(cur_p, rem, "</function>", 11);
                    const char *tc_close = memmem(cur_p, rem, "</tool_call>", 12);

                    if (!ptag || (fn_close && fn_close < ptag) || (tc_close && tc_close < ptag)) {
                        if (fn_close || tc_close) {
                            if (!st->args_closed) {
                                if (!st->args_opened) {
                                    if (send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                                n_tool_calls, "{}", 2) != 0) {
                                        *client_closed = 1;
                                        return;
                                    }
                                    st->args_opened = 1;
                                } else {
                                    if (send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                                n_tool_calls, "}", 1) != 0) {
                                        *client_closed = 1;
                                        return;
                                    }
                                }
                                st->args_closed = 1;
                            }
                            const char *first_close = fn_close ? fn_close : tc_close;
                            if (tc_close && tc_close < first_close) first_close = tc_close;
                            st->scan_off = (size_t)(first_close - body) + (first_close == fn_close ? 11 : 12);
                            break;
                        }

                        size_t hold = prefix_hold_len(cur_p, rem, "<parameter", 10);
                        size_t hold2 = prefix_hold_len(cur_p, rem, "</", 2);
                        if (hold2 > hold) hold = hold2;
                        st->scan_off = body_len - hold;
                        break;
                    }

                    const char *kgt = memchr(ptag + 10, '>', body_len - (size_t)(ptag + 10 - body));
                    if (!kgt) {
                        st->scan_off = (size_t)(ptag - body);
                        break;
                    }

                    const char *kp = ptag + 10;
                    while (kp < kgt && (*kp == ' ' || *kp == '\t')) kp++;
                    if ((size_t)(kgt - kp) >= 4 && !strncmp(kp, "name", 4)) {
                        kp += 4;
                        while (kp < kgt && (*kp == ' ' || *kp == '\t')) kp++;
                    }
                    if (kp < kgt && *kp == '=') kp++;
                    while (kp < kgt && (*kp == ' ' || *kp == '\t' || *kp == '"' || *kp == '\'')) kp++;
                    const char *kstart = kp;
                    while (kp < kgt && *kp != ' ' && *kp != '\t' && *kp != '"' && *kp != '\'' && *kp != '\r' && *kp != '\n') kp++;
                    size_t klen = (size_t)(kp - kstart);

                    char pname[128];
                    if (klen >= sizeof pname) klen = sizeof pname - 1;
                    memcpy(pname, kstart, klen);
                    pname[klen] = '\0';

                    char schema_type[32] = { 0 };
                    lookup_param_schema_type(root, srv->cfg.system_prompt, st->name, pname, schema_type, sizeof schema_type);
                    if (schema_type[0] != '\0') {
                        st->param_type_decided = 1;
                        st->param_is_str = (!strcmp(schema_type, "integer") || !strcmp(schema_type, "number") ||
                                            !strcmp(schema_type, "boolean") || !strcmp(schema_type, "array") ||
                                            !strcmp(schema_type, "object")) ? 0 : 1;
                    } else {
                        st->param_type_decided = 0;
                        st->param_is_str = 1;
                    }

                    sbuf open_delta;
                    sbuf_init(&open_delta);
                    if (!st->args_opened) {
                        sbuf_puts(&open_delta, "{\"");
                        st->args_opened = 1;
                    } else {
                        sbuf_puts(&open_delta, ",\"");
                    }
                    sbuf_append(&open_delta, pname, klen);
                    if (st->param_type_decided) {
                        sbuf_puts(&open_delta, st->param_is_str ? "\":\"" : "\":");
                    } else {
                        sbuf_puts(&open_delta, "\":");
                    }
                    if (send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                n_tool_calls, open_delta.data, open_delta.len) != 0) {
                        *client_closed = 1;
                        sbuf_free(&open_delta);
                        return;
                    }
                    sbuf_free(&open_delta);

                    st->param_count++;
                    st->in_param = 1;
                    st->param_val_sent = 0;
                    st->scan_off = (size_t)(kgt + 1 - body);
                }

                if (st->in_param) {
                    if (st->scan_off > body_len) break;
                    const char *vstart = body + st->scan_off;
                    size_t rem = body_len - st->scan_off;
                    const char *pclose = memmem(vstart, rem, "</parameter>", 12);
                    const char *next_p = memmem(vstart, rem, "<parameter", 10);
                    const char *fn_c = memmem(vstart, rem, "</function>", 11);
                    const char *tc_c = memmem(vstart, rem, "</tool_call>", 12);

                    const char *term = pclose;
                    int hit_close_tag = 0;
                    if (pclose) {
                        hit_close_tag = 1;
                    } else if (next_p || fn_c || tc_c) {
                        term = next_p;
                        if (!term || (fn_c && fn_c < term)) term = fn_c;
                        if (!term || (tc_c && tc_c < term)) term = tc_c;
                    }

                    if (!st->param_type_decided) {
                        size_t ws = 0;
                        while (ws < rem && (vstart[ws] == ' ' || vstart[ws] == '\t' || vstart[ws] == '\r' || vstart[ws] == '\n')) ws++;
                        if (ws < rem && (!term || (vstart + ws) < term)) {
                            char c = vstart[ws];
                            if (isdigit((unsigned char)c) || c == '-' || c == '[' || c == '{' || c == 't' || c == 'f') {
                                st->param_is_str = 0;
                            } else {
                                st->param_is_str = 1;
                                if (send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                            n_tool_calls, "\"", 1) != 0) {
                                    *client_closed = 1;
                                    return;
                                }
                            }
                            st->param_type_decided = 1;
                        }
                    }

                    if (term) {
                        if (!st->param_type_decided) {
                            st->param_is_str = 1;
                            st->param_type_decided = 1;
                            if (send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                        n_tool_calls, "\"\"", 2) != 0) {
                                *client_closed = 1;
                                return;
                            }
                        } else {
                            size_t val_total = (size_t)(term - vstart);
                            if (val_total > st->param_val_sent) {
                                size_t emit_bytes = val_total - st->param_val_sent;
                                sbuf chunk_buf;
                                sbuf_init(&chunk_buf);
                                if (st->param_is_str) {
                                    append_escaped_json_slice(&chunk_buf, vstart + st->param_val_sent, emit_bytes);
                                } else {
                                    sbuf_append(&chunk_buf, vstart + st->param_val_sent, emit_bytes);
                                }
                                if (send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                            n_tool_calls, chunk_buf.data, chunk_buf.len) != 0) {
                                    *client_closed = 1;
                                    sbuf_free(&chunk_buf);
                                    return;
                                }
                                sbuf_free(&chunk_buf);
                                st->param_val_sent = val_total;
                            }
                            if (st->param_is_str) {
                                if (send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                            n_tool_calls, "\"", 1) != 0) {
                                    *client_closed = 1;
                                    return;
                                }
                            }
                        }
                        st->in_param = 0;
                        st->scan_off = (size_t)(term - body) + (hit_close_tag ? 12 : 0);
                    } else {
                        size_t hold = prefix_hold_len(vstart, rem, "</parameter>", 12);
                        size_t hold2 = prefix_hold_len(vstart, rem, "</", 2);
                        if (hold2 > hold) hold = hold2;
                        size_t safe_len = rem > hold ? rem - hold : 0;
                        if (safe_len > 0) {
                            size_t inc = utf8_incomplete_tail(vstart, safe_len);
                            safe_len -= inc;
                        }
                        if (st->param_type_decided && safe_len > st->param_val_sent) {
                            size_t emit_bytes = safe_len - st->param_val_sent;
                            sbuf chunk_buf;
                            sbuf_init(&chunk_buf);
                            if (st->param_is_str) {
                                append_escaped_json_slice(&chunk_buf, vstart + st->param_val_sent, emit_bytes);
                            } else {
                                sbuf_append(&chunk_buf, vstart + st->param_val_sent, emit_bytes);
                            }
                            if (send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                        n_tool_calls, chunk_buf.data, chunk_buf.len) != 0) {
                                *client_closed = 1;
                                sbuf_free(&chunk_buf);
                                return;
                            }
                            sbuf_free(&chunk_buf);
                            st->param_val_sent = safe_len;
                        }
                        break;
                    }
                }
            }
        }
    } else if (st->format == 1) {
        /* JSON format */
        if (!st->announced) {
            const char *nm_pos = strstr(body, "\"name\"");
            if (nm_pos) {
                const char *colon = strchr(nm_pos + 6, ':');
                if (colon) {
                    const char *q1 = strchr(colon, '"');
                    if (q1) {
                        const char *q2 = strchr(q1 + 1, '"');
                        if (q2) {
                            size_t flen = (size_t)(q2 - (q1 + 1));
                            if (flen >= sizeof st->name) flen = sizeof st->name - 1;
                            memcpy(st->name, q1 + 1, flen);
                            st->name[flen] = '\0';
                            if (send_chat_tool_call_start_sse_chunk(fd, req_id, created, srv->model_id,
                                                                    n_tool_calls, st->id, st->name, flen) != 0) {
                                *client_closed = 1;
                                return;
                            }
                            st->announced = 1;
                        }
                    }
                }
            }
        }

        if (st->announced) {
            const char *arg_pos = strstr(body, "\"arguments\"");
            if (!arg_pos) arg_pos = strstr(body, "\"parameters\"");
            if (arg_pos) {
                const char *colon = strchr(arg_pos + 11, ':');
                if (colon) {
                    const char *abeg = colon + 1;
                    while (*abeg == ' ' || *abeg == '\t' || *abeg == '\r' || *abeg == '\n') abeg++;
                    size_t a_start_off = (size_t)(abeg - body);
                    const char *tc_end = strstr(body, "</tool_call>");
                    if (tc_end) {
                        const char *aend = tc_end;
                        while (aend > abeg && (*(aend - 1) == ' ' || *(aend - 1) == '\t' || *(aend - 1) == '\r' || *(aend - 1) == '\n')) aend--;
                        if (aend > abeg && *(aend - 1) == '}') aend--;
                        while (aend > abeg && (*(aend - 1) == ' ' || *(aend - 1) == '\t' || *(aend - 1) == '\r' || *(aend - 1) == '\n')) aend--;
                        size_t total_avail = (size_t)(aend - abeg);
                        if (total_avail > st->param_val_sent) {
                            send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                    n_tool_calls, abeg + st->param_val_sent, total_avail - st->param_val_sent);
                            st->param_val_sent = total_avail;
                        }
                    } else {
                        size_t rem = body_len > a_start_off ? body_len - a_start_off : 0;
                        size_t hold = prefix_hold_len(abeg, rem, "</tool_call>", 12);
                        size_t safe = rem > hold ? rem - hold : 0;
                        if (safe > st->param_val_sent) {
                            send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                    n_tool_calls, abeg + st->param_val_sent, safe - st->param_val_sent);
                            st->param_val_sent = safe;
                        }
                    }
                }
            }
        }
    }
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

static int send_usage_sse_chunk(int fd, const char *req_id, long created, const char *model_id,
                                int is_chat, int prompt_tokens, int completion_tokens,
                                int cached_tokens, int reasoning_tokens,
                                double pp_tps, double tg_tps, double pp_dt, double tg_dt) {
    sbuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "data: {\"id\":");
    sbuf_puts_json_str(&b, req_id);
    sbuf_printf(&b, ",\"object\":\"%s\",\"created\":%ld,\"model\":",
                is_chat ? "chat.completion.chunk" : "text_completion", created);
    sbuf_puts_json_str(&b, model_id);
    sbuf_printf(&b,
                ",\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d"
                ",\"prompt_tokens_details\":{\"cached_tokens\":%d}"
                ",\"completion_tokens_details\":{\"reasoning_tokens\":%d}}"
                ",\"timings\":{\"prompt_per_second\":%.2f,\"predicted_per_second\":%.2f"
                ",\"prompt_ms\":%.2f,\"predicted_ms\":%.2f}}\n\n",
                prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                cached_tokens, reasoning_tokens,
                pp_tps, tg_tps, pp_dt * 1000.0, tg_dt * 1000.0);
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
                                  lfm_sampler *sp, int *max_tokens_out, int *think_out,
                                  int *stream_out, int *include_usage_out) {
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

    int inc_usage = 0;
    const jval *so = j_get(root, "stream_options");
    if (so && so->type == J_OBJ) {
        inc_usage = j_bool(j_get(so, "include_usage"), 0);
    }
    if (!inc_usage) {
        inc_usage = j_bool(j_get(root, "include_usage"), 0);
    }
    if (include_usage_out) *include_usage_out = inc_usage;
}

static int handle_completions_common(lfm_server *srv, int fd, const jval *root, int is_chat) {
    lfm_sampler sp;
    int max_tokens = 0, think = srv->cfg.think, stream = 0, include_usage = 0;
    parse_sampling_params(srv, root, &sp, &max_tokens, &think, &stream, &include_usage);

    stop_list stops;
    parse_stop_list(root, &stops);

    sbuf prompt;
    sbuf_init(&prompt);
    int add_bos = lfm_tok_add_bos(srv->tk);
    size_t prefix_chars = 0;

    lfm_chat_fmt fmt;
    tools_get_chat_fmt(srv_chat_style(srv), &fmt);
    int gen_in_think = think;

    serve_imgs imgs = { .n = 0 };
    if (is_chat) {
        const jval *messages = j_get(root, "messages");
        if (build_chatml_prompt_ex(srv, root, messages, think, &prompt, &prefix_chars, &imgs, &gen_in_think) != 0) {
            sbuf_free(&prompt);
            return send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                   "Missing or invalid 'messages' array");
        }
        if (imgs.n > 0 && !srv->vis) {
            sbuf_free(&prompt);
            return send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                   "Image input requires --mmproj vision encoder");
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

    long created = (long)time(NULL);
    uint64_t cur_seq = ++srv->req_seq;
    char req_id[64];
    snprintf(req_id, sizeof req_id, "%s-%llu",
             is_chat ? "chatcmpl" : "cmpl",
             (unsigned long long)cur_seq);

    if (srv->cfg.verbose) {
        if (is_chat) {
            int n_msg = 0, n_sys = 0, n_user = 0, n_asst = 0, n_tool = 0;
            const jval *messages = j_get(root, "messages");
            if (messages && messages->type == J_ARR) {
                n_msg = messages->count;
                for (int i = 0; i < n_msg; i++) {
                    const jval *m = messages->vals[i];
                    if (!m || m->type != J_OBJ) continue;
                    const char *r = j_str(j_get(m, "role"), "");
                    if (!strcmp(r, "system")) n_sys++;
                    else if (!strcmp(r, "user")) n_user++;
                    else if (!strcmp(r, "assistant")) n_asst++;
                    else if (!strcmp(r, "tool")) n_tool++;
                }
            }
            const jval *tools_val = j_get(root, "tools");
            int n_tools_def = (tools_val && tools_val->type == J_ARR) ? tools_val->count : 0;
            fprintf(stderr,
                    "[serve] %s recv chat: %d messages (sys: %d, user: %d, asst: %d, tool: %d; %d tools def) | %d prompt tokens\n",
                    req_id, n_msg, n_sys, n_user, n_asst, n_tool, n_tools_def, n_prompt);
        } else {
            fprintf(stderr, "[serve] %s recv completion: %d prompt tokens\n", req_id, n_prompt);
        }
    }

    double t0 = serve_now();
    int reused_toks = 0;
    int rc = 0;
    if (imgs.n > 0) {
        lfm_session_reset(srv->s);
        int32_t img_tok = -1;
        lfm_tok_encode(srv->tk, "<|image|>", 9, 1, &img_tok, 1);
        float *embds[16] = { 0 };
        int n_vis[16] = { 0 };
        for (int ii = 0; ii < imgs.n; ii++) {
            lfm_image im;
            if (lfm_image_load_data_url(imgs.urls[ii], &im) != 0 ||
                lfm_vision_encode(srv->vis, &im, &embds[ii], &n_vis[ii], NULL, NULL) != 0) {
                lfm_image_free(&im);
                rc = -1;
                break;
            }
            lfm_image_free(&im);
        }
        if (rc == 0) {
            int seg_start = 0, img_i = 0;
            for (int k = 0; k < n_prompt && rc == 0; k++) {
                if (prompt_ids[k] == img_tok && img_i < imgs.n) {
                    if (k > seg_start) {
                        lfm_sampler_accept_many(&sp, prompt_ids + seg_start, k - seg_start);
                        rc = lfm_forward(srv->s, prompt_ids + seg_start, k - seg_start, NULL);
                    }
                    if (rc == 0) rc = lfm_forward_embd(srv->s, embds[img_i], n_vis[img_i], NULL);
                    img_i++;
                    seg_start = k + 1;
                }
            }
            if (rc == 0 && seg_start < n_prompt) {
                lfm_sampler_accept_many(&sp, prompt_ids + seg_start, n_prompt - seg_start);
                rc = lfm_forward(srv->s, prompt_ids + seg_start, n_prompt - seg_start, srv->lg);
            }
        }
        for (int ii = 0; ii < imgs.n; ii++) free(embds[ii]);
    } else {
        rc = prefill_with_cache(srv, prompt_ids, n_prompt, prefix_tok_len, &sp, &reused_toks, req_id, t0);
    }
    double t1 = serve_now();

    if (rc != 0) {
        free(prompt_ids);
        return send_http_error(fd, 500, "Internal Server Error", "server_error",
                               "Engine forward pass failed during prompt prefill");
    }

    int pp_toks = n_prompt - reused_toks;

    if (srv->cfg.verbose && reused_toks > 0) {
        fprintf(stderr, "[serve] %s prompt cache hit: %d/%d tokens (%.1f%%) reused, %d prefilled\n",
                req_id, reused_toks, n_prompt, (100.0 * reused_toks) / n_prompt, pp_toks);
    }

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
    int parse_tags = (is_chat && !srv->cfg.raw) ? 1 : 0;
    int in_think = (parse_tags && gen_in_think) ? 1 : 0;
    const size_t think_open_len = strlen(fmt.think_open);
    const size_t think_close_len = strlen(fmt.think_close);
    const size_t tool_open_len = strlen(fmt.tool_open);
    const size_t tool_close_len = strlen(fmt.tool_close);
    const size_t tool_yield_len = fmt.tool_resp_yield ? strlen(fmt.tool_resp_yield) : 0;
    int in_tool_call = 0;
    tool_stream_state tc_st;
    memset(&tc_st, 0, sizeof tc_st);
    int strip_post_think_ws = 0;
    int gen = 0;
    const char *finish_reason = "length";

    parsed_tool_call tool_calls[16];
    int n_tool_calls = 0;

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
    int think_toks = 0, content_toks = 0, tool_call_toks = 0;
    double t_first_tok = 0.0;
    double last_prog_t = t1;
    int last_prog_gen = 0;

    for (; gen < limit && !g_serve_stop; gen++) {
        int32_t tok = lfm_sample(&sp, srv->lg, V);
        if (t_first_tok == 0.0) t_first_tok = serve_now();
        if (in_think) think_toks++;
        else if (in_tool_call) tool_call_toks++;
        else content_toks++;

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

        if (srv->cfg.verbose) {
            double now_t = serve_now();
            if ((gen + 1 - last_prog_gen >= 32) || (now_t - last_prog_t >= 2.0 && gen + 1 - last_prog_gen >= 16)) {
                double cur_tg_dt = now_t - t1;
                double cur_tps = (cur_tg_dt > 0.0) ? (gen + 1) / cur_tg_dt : 0.0;
                const char *phase = in_think ? "think" : (in_tool_call ? "tool" : "content");
                fprintf(stderr, "[serve] %s decode: %d tokens (%.1f tok/s, phase: %s, ctx %d/%d)\n",
                        req_id, gen + 1, cur_tps, phase,
                        lfm_session_pos(srv->s), srv->ctx);
                last_prog_t = now_t;
                last_prog_gen = gen + 1;
            }
        }

        if (in_think) {
            const char *end_tag = strstr(pending.data, fmt.think_close);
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
                size_t rem_len = pending.len - (th_part + think_close_len);
                memmove(pending.data, end_tag + think_close_len, rem_len + 1);
                pending.len = rem_len;
                in_think = 0;
                strip_post_think_ws = 1;
            } else {
                /* Hold back up to think_close_len-1 bytes in case close tag is split across tokens */
                size_t max_hold = think_close_len > 0 ? think_close_len - 1 : 0;
                size_t hold = pending.len < max_hold ? pending.len : max_hold;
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

        while (!in_think && !client_closed && pending.len > 0) {
            if (in_tool_call) {
                if (stream) {
                    stream_tool_call_progress(srv, fd, req_id, created, root, cur_seq, n_tool_calls,
                                              pending.data, pending.len,
                                              &tc_st, &client_closed);
                    if (client_closed) break;
                }

                const char *tc_end = strstr(pending.data, fmt.tool_close);
                if (!tc_end) break; /* Wait for more tokens until tool close tag */
                size_t body_len = (size_t)(tc_end - pending.data);
                if (n_tool_calls < 16) {
                    parsed_tool_call *ptc = &tool_calls[n_tool_calls];
                    if (parse_one_tool_call(pending.data, body_len, root, srv->cfg.system_prompt,
                                            cur_seq, n_tool_calls, ptc)) {
                        if (stream && !tc_st.announced) {
                            if (send_chat_tool_call_start_sse_chunk(fd, req_id, created, srv->model_id,
                                                                    n_tool_calls, ptc->id,
                                                                    ptc->name.data, ptc->name.len) != 0 ||
                                send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                        n_tool_calls, ptc->arguments.data,
                                                                        ptc->arguments.len) != 0) {
                                client_closed = 1;
                            }
                        }
                        n_tool_calls++;
                    }
                }
                size_t rem_len = pending.len - (body_len + tool_close_len);
                memmove(pending.data, tc_end + tool_close_len, rem_len + 1);
                pending.len = rem_len;
                in_tool_call = 0;
                strip_post_think_ws = 1;
                continue;
            }

            if (strip_post_think_ws) {
                size_t ws = 0;
                while (ws < pending.len && (pending.data[ws] == '\n' || pending.data[ws] == '\r')) ws++;
                if (ws > 0) {
                    memmove(pending.data, pending.data + ws, pending.len - ws + 1);
                    pending.len -= ws;
                }
                if (pending.len > 0) strip_post_think_ws = 0;
                if (pending.len == 0) break;
            }

            if (parse_tags) {
                const char *th_start = strstr(pending.data, fmt.think_open);
                const char *tc_start = strstr(pending.data, fmt.tool_open);
                const char *ty_start = (fmt.tool_resp_yield && n_tool_calls > 0)
                    ? strstr(pending.data, fmt.tool_resp_yield) : NULL;
                if (ty_start && (!th_start || ty_start < th_start) && (!tc_start || ty_start < tc_start)) {
                    gen++;
                    finish_reason = "stop";
                    pending.len = 0;
                    if (pending.data) pending.data[0] = '\0';
                    break;
                }
                if (th_start && (!tc_start || th_start < tc_start)) {
                    size_t pre_len = (size_t)(th_start - pending.data);
                    if (pre_len > 0) {
                        sbuf_append(&content_buf, pending.data, pre_len);
                        if (stream) {
                            if (send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL,
                                                    NULL, 0, pending.data, pre_len, NULL) != 0) {
                                client_closed = 1;
                                break;
                            }
                        }
                    }
                    size_t rem_len = pending.len - (pre_len + think_open_len);
                    memmove(pending.data, th_start + think_open_len, rem_len + 1);
                    pending.len = rem_len;
                    in_think = 1;
                    /* Process think contents immediately on the same token buffer if closed inside it */
                    const char *end_tag = strstr(pending.data, fmt.think_close);
                    if (end_tag) {
                        size_t th_part = (size_t)(end_tag - pending.data);
                        if (th_part > 0) {
                            sbuf_append(&think_buf, pending.data, th_part);
                            if (stream && send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL,
                                                              pending.data, th_part, NULL, 0, NULL) != 0) {
                                client_closed = 1;
                                break;
                            }
                        }
                        size_t rem2 = pending.len - (th_part + think_close_len);
                        memmove(pending.data, end_tag + think_close_len, rem2 + 1);
                        pending.len = rem2;
                        in_think = 0;
                        strip_post_think_ws = 1;
                        continue;
                    }
                    break;
                }
                if (tc_start) {
                    size_t pre_len = (size_t)(tc_start - pending.data);
                    /* Trim trailing whitespace before tool call tag */
                    size_t trim_pre = pre_len;
                    while (trim_pre > 0 && (pending.data[trim_pre - 1] == '\n' || pending.data[trim_pre - 1] == '\r' ||
                                            pending.data[trim_pre - 1] == ' ' || pending.data[trim_pre - 1] == '\t')) {
                        trim_pre--;
                    }
                    if (trim_pre > 0) {
                        sbuf_append(&content_buf, pending.data, trim_pre);
                        if (stream) {
                            if (send_chat_sse_chunk(fd, req_id, created, srv->model_id, NULL,
                                                    NULL, 0, pending.data, trim_pre, NULL) != 0) {
                                client_closed = 1;
                                break;
                            }
                        }
                    }
                    size_t rem_len = pending.len - (pre_len + tool_open_len);
                    memmove(pending.data, tc_start + tool_open_len, rem_len + 1);
                    pending.len = rem_len;
                    in_tool_call = 1;
                    memset(&tc_st, 0, sizeof tc_st);
                    snprintf(tc_st.id, sizeof tc_st.id, "call_%llu_%d", (unsigned long long)cur_seq, n_tool_calls);
                    continue;
                }
            }

            size_t matched_pos = pending.len, safe_len = pending.len;
            int hit_stop = check_stop_seqs(pending.data, pending.len, &stops, &matched_pos, &safe_len);
            if (!hit_stop && parse_tags && safe_len > 0) {
                size_t hold = prefix_hold_len(pending.data, safe_len, fmt.tool_open, tool_open_len);
                size_t th_hold = prefix_hold_len(pending.data, safe_len, fmt.think_open, think_open_len);
                if (th_hold > hold) hold = th_hold;
                if (fmt.tool_resp_yield && n_tool_calls > 0) {
                    size_t ty_hold = prefix_hold_len(pending.data, safe_len, fmt.tool_resp_yield, tool_yield_len);
                    if (ty_hold > hold) hold = ty_hold;
                }
                if (hold <= safe_len) safe_len -= hold;
            }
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
            }
            break;
        }
        if (client_closed || !strcmp(finish_reason, "stop")) break;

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
        } else if (in_tool_call) {
            if (n_tool_calls < 16) {
                parsed_tool_call *ptc = &tool_calls[n_tool_calls];
                if (parse_one_tool_call(pending.data, pending.len, root, srv->cfg.system_prompt,
                                        cur_seq, n_tool_calls, ptc)) {
                    if (stream) {
                        if (!tc_st.announced) {
                            send_chat_tool_call_start_sse_chunk(fd, req_id, created, srv->model_id,
                                                                n_tool_calls, ptc->id,
                                                                ptc->name.data, ptc->name.len);
                            send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                    n_tool_calls, ptc->arguments.data,
                                                                    ptc->arguments.len);
                        } else if (!tc_st.args_closed && tc_st.args_opened) {
                            send_chat_tool_call_arg_delta_sse_chunk(fd, req_id, created, srv->model_id,
                                                                    n_tool_calls, "}", 1);
                        }
                    }
                    n_tool_calls++;
                }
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

    if (n_tool_calls > 0) {
        finish_reason = "tool_calls";
        while (content_buf.len > 0 &&
               (content_buf.data[content_buf.len - 1] == '\n' || content_buf.data[content_buf.len - 1] == '\r' ||
                content_buf.data[content_buf.len - 1] == ' '  || content_buf.data[content_buf.len - 1] == '\t')) {
            content_buf.data[--content_buf.len] = '\0';
        }
    }

    /* Save post-turn checkpoint in slot 2 so multi-turn follow-ups can reuse KV + Conv state */
    if (!client_closed && all_ids && !strcmp(finish_reason, "stop") && think_buf.len == 0) {
        int32_t end_ids[8];
        int n_end = lfm_tok_encode(srv->tk, fmt.turn_close, (int)strlen(fmt.turn_close), 1, end_ids, 8);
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
    double total_dt = t2 - t0;
    double ttft = (t_first_tok > 0.0) ? (t_first_tok - t0) : pp_dt;
    double pp_tps = pp_dt > 0.0 ? pp_toks / pp_dt : 0.0;
    double tg_tps = (gen > 1 && tg_dt > 0.0) ? (gen - 1) / tg_dt : (tg_dt > 0.0 ? gen / tg_dt : 0.0);

    if (srv->cfg.verbose) {
        double ctx_pct = (srv->ctx > 0) ? (100.0 * (n_prompt + gen)) / srv->ctx : 0.0;
        if (is_chat) {
            fprintf(stderr,
                    "[serve] %s sizes: prompt=%d (cached=%d, prefill=%d), gen=%d (think=%d, content=%d, tool=%d), total=%d/%d (%.1f%% ctx)\n",
                    req_id, n_prompt, reused_toks, pp_toks, gen, think_toks, content_toks, tool_call_toks,
                    n_prompt + gen, srv->ctx, ctx_pct);
        } else {
            fprintf(stderr,
                    "[serve] %s sizes: prompt=%d (cached=%d, prefill=%d), gen=%d, total=%d/%d (%.1f%% ctx)\n",
                    req_id, n_prompt, reused_toks, pp_toks, gen,
                    n_prompt + gen, srv->ctx, ctx_pct);
        }
        fprintf(stderr,
                "[serve] %s speed: pp=%.1f tok/s (%.3fs), tg=%.1f tok/s (%.3fs, ttft=%.3fs), total=%.3fs, finish=%s\n",
                req_id, pp_tps, pp_dt, tg_tps, tg_dt, ttft, total_dt, finish_reason);
    }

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
        if (include_usage) {
            send_usage_sse_chunk(fd, req_id, created, srv->model_id, is_chat,
                                 n_prompt, gen, reused_toks, think_toks,
                                 pp_tps, tg_tps, pp_dt, tg_dt);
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
            if (n_tool_calls > 0 && content_buf.len == 0) {
                sbuf_puts(&resp, "null");
            } else {
                sbuf_append_json_str(&resp, content_buf.data ? content_buf.data : "", content_buf.len);
            }
            if (think_buf.len > 0) {
                sbuf_puts(&resp, ",\"reasoning_content\":");
                sbuf_append_json_str(&resp, think_buf.data, think_buf.len);
            }
            if (n_tool_calls > 0) {
                sbuf_puts(&resp, ",\"tool_calls\":[");
                for (int ti = 0; ti < n_tool_calls; ti++) {
                    if (ti > 0) sbuf_puts(&resp, ",");
                    sbuf_puts(&resp, "{\"id\":");
                    sbuf_puts_json_str(&resp, tool_calls[ti].id);
                    sbuf_puts(&resp, ",\"type\":\"function\",\"function\":{\"name\":");
                    sbuf_append_json_str(&resp, tool_calls[ti].name.data ? tool_calls[ti].name.data : "", tool_calls[ti].name.len);
                    sbuf_puts(&resp, ",\"arguments\":");
                    sbuf_append_json_str(&resp, tool_calls[ti].arguments.data ? tool_calls[ti].arguments.data : "{}", tool_calls[ti].arguments.len);
                    sbuf_puts(&resp, "}}");
                }
                sbuf_puts(&resp, "]");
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
                    "}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d"
                    ",\"prompt_tokens_details\":{\"cached_tokens\":%d}"
                    ",\"completion_tokens_details\":{\"reasoning_tokens\":%d}}}\n",
                    n_prompt, gen, n_prompt + gen,
                    reused_toks, think_toks);
        out_rc = send_http_json(fd, 200, "OK", resp.data, resp.len);
        sbuf_free(&resp);
    }

    for (int ti = 0; ti < n_tool_calls; ti++) {
        parsed_tool_call_free(&tool_calls[ti]);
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

static int handle_tokens_endpoint(lfm_server *srv, int fd, const char *path, const jval *root) {
    const jval *msgs = j_get(root, "messages");
    if (!msgs) {
        const jval *inp = j_get(root, "input");
        if (inp && inp->type == J_ARR && inp->count > 0 && inp->vals[0] && inp->vals[0]->type == J_OBJ) {
            msgs = inp;
        }
    }

    sbuf text_buf;
    sbuf_init(&text_buf);
    int add_bos = lfm_tok_add_bos(srv->tk);
    const jval *as = j_get(root, "add_special");
    if (!as) as = j_get(root, "add_bos");
    if (as) add_bos = j_bool(as, add_bos);

    int has_input = 0;
    if (msgs && msgs->type == J_ARR && msgs->count > 0) {
        if (build_chatml_prompt(srv, root, msgs, srv->cfg.think, &text_buf, NULL) != 0) {
            sbuf_free(&text_buf);
            return send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                                   "Failed to build chat prompt from 'messages'");
        }
        has_input = 1;
    } else {
        const jval *p = j_get(root, "prompt");
        if (!p) p = j_get(root, "content");
        if (!p) p = j_get(root, "input");
        if (!p) p = j_get(root, "text");

        if (p && p->type == J_STR) {
            sbuf_append(&text_buf, p->sval, p->slen);
            has_input = 1;
        } else if (p && p->type == J_ARR) {
            has_input = 1;
            for (int i = 0; i < p->count; i++) {
                const jval *elem = p->vals[i];
                if (elem && elem->type == J_STR) {
                    if (text_buf.len > 0) sbuf_puts(&text_buf, " ");
                    sbuf_append(&text_buf, elem->sval, elem->slen);
                }
            }
        }
    }

    if (!has_input) {
        sbuf_free(&text_buf);
        return send_http_error(fd, 400, "Bad Request", "invalid_request_error",
                               "Missing or invalid 'input', 'messages', 'prompt', or 'content' in request body");
    }

    int32_t *ids = NULL;
    int n_toks = tokenize_prompt(srv->tk, text_buf.data ? text_buf.data : "", text_buf.len, add_bos, &ids);
    sbuf_free(&text_buf);

    if (n_toks < 0) {
        return send_http_error(fd, 500, "Internal Server Error", "server_error",
                               "Tokenization failed");
    }

    sbuf resp;
    sbuf_init(&resp);

    int is_responses_api = (!strcmp(path, "/v1/responses/input_tokens") || !strcmp(path, "/responses/input_tokens"));
    int is_tokenize_ep = (!strcmp(path, "/tokenize") || !strcmp(path, "/v1/tokenize"));

    if (is_responses_api) {
        sbuf_printf(&resp, "{\"object\":\"response.input_tokens\",\"input_tokens\":%d}\n", n_toks);
    } else if (is_tokenize_ep) {
        int with_pieces = j_bool(j_get(root, "with_pieces"), 0);
        sbuf_printf(&resp, "{\"tokens\":[");
        for (int i = 0; i < n_toks; i++) {
            if (i > 0) sbuf_puts(&resp, ",");
            sbuf_printf(&resp, "%d", (int)ids[i]);
        }
        sbuf_printf(&resp, "],\"count\":%d,\"max_model_len\":%d", n_toks, srv->ctx);
        if (with_pieces) {
            sbuf_puts(&resp, ",\"pieces\":[");
            for (int i = 0; i < n_toks; i++) {
                if (i > 0) sbuf_puts(&resp, ",");
                char piece[256];
                int pl = lfm_tok_decode(srv->tk, ids[i], 0, piece, sizeof piece);
                sbuf_append_json_str(&resp, pl > 0 ? piece : "", pl > 0 ? (size_t)pl : 0);
            }
            sbuf_puts(&resp, "]");
        }
        sbuf_puts(&resp, "}\n");
    } else {
        /* /count_tokens, /v1/count_tokens, /token_count, /v1/token_count */
        sbuf_printf(&resp,
                    "{\"count\":%d,\"input_tokens\":%d,\"prompt_tokens\":%d,\"max_context_length\":%d}\n",
                    n_toks, n_toks, n_toks, srv->ctx);
    }

    free(ids);

    if (srv->cfg.verbose) {
        fprintf(stderr, "[serve] POST %s 200 (%d tokens, ctx %d)\n", path, n_toks, srv->ctx);
    }

    int rc = send_http_json(fd, 200, "OK", resp.data, resp.len);
    sbuf_free(&resp);
    return rc;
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
    int is_tokens_ep = (!strcmp(path, "/v1/responses/input_tokens") || !strcmp(path, "/responses/input_tokens") ||
                        !strcmp(path, "/v1/tokenize") || !strcmp(path, "/tokenize") ||
                        !strcmp(path, "/v1/count_tokens") || !strcmp(path, "/count_tokens") ||
                        !strcmp(path, "/v1/token_count") || !strcmp(path, "/token_count"));

    if (!strcmp(method, "POST") && (is_chat_ep || is_cmpl_ep || is_tokens_ep)) {
        const char *body = req.data + hdr_end;
        jval *root = j_parse(body);
        if (!root || root->type != J_OBJ) {
            jval_free(root);
            sbuf_free(&req);
            return send_http_error(client_fd, 400, "Bad Request", "invalid_request_error",
                                   "Invalid JSON request body");
        }
        int rc = 0;
        if (is_tokens_ep) {
            rc = handle_tokens_endpoint(srv, client_fd, path, root);
        } else {
            rc = handle_completions_common(srv, client_fd, root, is_chat_ep);
        }
        jval_free(root);
        sbuf_free(&req);
        return rc;
    }

    sbuf_free(&req);
    return send_http_error(client_fd, 404, "Not Found", "invalid_request_error",
                           "Unknown endpoint (supported: GET /v1/models, POST /v1/chat/completions, POST /v1/completions, POST /v1/responses/input_tokens, POST /tokenize, POST /count_tokens, GET /health)");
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
            "lfmolith serve listening on http://%s:%d/v1 (model: %s, kernel: %s, %d threads, ctx: %d, think: %s%s)\n",
            host, port, srv->model_id, lfm_engine_kernel(e), lfm_engine_threads(e),
            srv->ctx, srv->cfg.think ? "on" : "off",
            srv->cfg.verbose ? ", verbose: on" : "");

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
