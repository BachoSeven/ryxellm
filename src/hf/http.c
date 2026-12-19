#define _GNU_SOURCE
#include "http.h"

#include <errno.h>
#include <limits.h>
#include <locale.h>
#include <netdb.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <openssl/err.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>

#define HUB_HOST "huggingface.co"
#define IO_BUFFER_SIZE 65536
#define HEADER_LIMIT 32768
#define CONNECT_TIMEOUT_MS 15000
#define IDLE_TIMEOUT_MS 30000
#define CANCEL_INTERVAL_MS 100
#define REDIRECT_LIMIT 8

typedef struct {
    char host[254];
    char target[XELLM_HF_HTTP_URL_MAX];
} http_url;

typedef struct {
    const xellm_hf_http_request *request;
    char *err;
    size_t errsz;
    int fd;
    SSL *ssl;
    char buf[IO_BUFFER_SIZE];
    size_t first, end;
} http_stream;

typedef struct {
    xellm_hf_http_response response;
    char location[XELLM_HF_HTTP_URL_MAX];
    int chunked;
} http_headers;

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    struct addrinfo *addresses;
    char host[sizeof(((http_url *)0)->host)];
    int complete, abandoned;
} dns_query;

static int fail(http_stream *s, int code, const char *reason)
{
    if (s->err && s->errsz) snprintf(s->err, s->errsz, "%s", reason);
    return code;
}

static int cancelled(http_stream *s)
{
    return s->request->cancel && s->request->cancel(s->request->ctx);
}

static int cancel_error(http_stream *s)
{
    return fail(s, XELLM_HF_HTTP_CANCELLED, "Hugging Face request paused");
}

static int64_t now_ms(void)
{
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (int64_t)time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

static int wait_socket(http_stream *s, short events, int64_t until)
{
    struct pollfd pfd = {.fd = s->fd, .events = events};
    for (;;) {
        if (cancelled(s)) return cancel_error(s);
        int64_t remaining = until - now_ms();
        if (remaining <= 0) return fail(s, XELLM_HF_HTTP_IO, "Hugging Face socket timed out");
        int timeout = remaining < CANCEL_INTERVAL_MS ? (int)remaining : CANCEL_INTERVAL_MS;
        int ready = poll(&pfd, 1, timeout);
        if (ready > 0) return XELLM_HF_HTTP_OK;
        if (ready < 0 && errno != EINTR)
            return fail(s, XELLM_HF_HTTP_IO, "Cannot wait for Hugging Face socket");
    }
}

static void destroy_query(dns_query *q)
{
    if (q->addresses) freeaddrinfo(q->addresses);
    pthread_cond_destroy(&q->cond);
    pthread_mutex_destroy(&q->mutex);
    free(q);
}

static void *resolve_host(void *data)
{
    dns_query *q = data;
    struct addrinfo hints = {.ai_socktype = SOCK_STREAM, .ai_family = AF_UNSPEC};
    struct addrinfo *addresses = NULL;
    if (getaddrinfo(q->host, "443", &hints, &addresses) != 0) addresses = NULL;
    pthread_mutex_lock(&q->mutex);
    q->addresses = addresses;
    q->complete = 1;
    int abandoned = q->abandoned;
    if (!abandoned) pthread_cond_signal(&q->cond);
    pthread_mutex_unlock(&q->mutex);
    if (abandoned) destroy_query(q);
    return NULL;
}

static dns_query *start_query(const char *host)
{
    dns_query *q = calloc(1, sizeof(*q));
    if (!q) return NULL;
    if (pthread_mutex_init(&q->mutex, NULL) != 0) {
        free(q);
        return NULL;
    }
    pthread_condattr_t clock;
    int error = pthread_condattr_init(&clock);
    if (!error) {
        error = pthread_condattr_setclock(&clock, CLOCK_MONOTONIC);
        if (!error) error = pthread_cond_init(&q->cond, &clock);
        pthread_condattr_destroy(&clock);
    }
    if (error) {
        pthread_mutex_destroy(&q->mutex);
        free(q);
        return NULL;
    }
    strcpy(q->host, host);
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        destroy_query(q);
        return NULL;
    }
    pthread_t thread;
    error = pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    if (!error) error = pthread_create(&thread, &attr, resolve_host, q);
    pthread_attr_destroy(&attr);
    if (error) {
        destroy_query(q);
        return NULL;
    }
    return q;
}

static struct addrinfo *lookup_host(http_stream *s, const char *host, int64_t until)
{
    dns_query *q = start_query(host);
    if (!q) return NULL;
    for (;;) {
        int stop = cancelled(s) || now_ms() >= until;
        pthread_mutex_lock(&q->mutex);
        if (q->complete) {
            struct addrinfo *addresses = q->addresses;
            q->addresses = NULL;
            pthread_mutex_unlock(&q->mutex);
            destroy_query(q);
            return addresses;
        }
        if (stop) {
            q->abandoned = 1;
            pthread_mutex_unlock(&q->mutex);
            return NULL;
        }
        int64_t wake = now_ms() + CANCEL_INTERVAL_MS;
        if (wake > until) wake = until;
        struct timespec time = {.tv_sec = wake / 1000, .tv_nsec = wake % 1000 * 1000000};
        pthread_cond_timedwait(&q->cond, &q->mutex, &time);
        pthread_mutex_unlock(&q->mutex);
    }
}

static int connect_host(http_stream *s, const char *host, int64_t until)
{
    struct addrinfo *addresses = lookup_host(s, host, until);
    if (!addresses)
        return cancelled(s) ? cancel_error(s) :
               fail(s, XELLM_HF_HTTP_IO, "Cannot resolve Hugging Face download host");
    int result = XELLM_HF_HTTP_IO;
    for (const struct addrinfo *a = addresses; a && now_ms() < until; a = a->ai_next) {
        if (cancelled(s)) break;
        s->fd = socket(a->ai_family, a->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, a->ai_protocol);
        if (s->fd < 0) continue;
        int connected = connect(s->fd, a->ai_addr, a->ai_addrlen) == 0;
        if (!connected && errno == EINPROGRESS) {
            int64_t attempt = now_ms() + 4000;
            if (attempt > until) attempt = until;
            result = wait_socket(s, POLLOUT, attempt);
            int error = 0;
            socklen_t size = sizeof(error);
            connected = result == XELLM_HF_HTTP_OK &&
                        getsockopt(s->fd, SOL_SOCKET, SO_ERROR, &error, &size) == 0 && !error;
        }
        if (connected) {
            freeaddrinfo(addresses);
            return XELLM_HF_HTTP_OK;
        }
        close(s->fd);
        s->fd = -1;
    }
    freeaddrinfo(addresses);
    return cancelled(s) || result == XELLM_HF_HTTP_CANCELLED ? cancel_error(s) :
           fail(s, XELLM_HF_HTTP_IO, "Cannot connect to Hugging Face download host");
}

static int wait_tls(http_stream *s, int error, int64_t until, const char *reason)
{
    if (error == SSL_ERROR_WANT_READ) return wait_socket(s, POLLIN, until);
    if (error == SSL_ERROR_WANT_WRITE) return wait_socket(s, POLLOUT, until);
    if (SSL_get_verify_result(s->ssl) != X509_V_OK)
        return fail(s, XELLM_HF_HTTP_INVALID, "Hugging Face download host certificate verification failed");
    return fail(s, XELLM_HF_HTTP_IO, reason);
}

static int open_stream(http_stream *s, SSL_CTX *tls, const http_url *url)
{
    int64_t until = now_ms() + CONNECT_TIMEOUT_MS;
    int result = connect_host(s, url->host, until);
    if (result) return result;
    s->ssl = SSL_new(tls);
    if (!s->ssl || !SSL_set_fd(s->ssl, s->fd) ||
        !SSL_set_tlsext_host_name(s->ssl, url->host) || !X509_VERIFY_PARAM_set1_host(SSL_get0_param(s->ssl), url->host, 0))
        return fail(s, XELLM_HF_HTTP_INVALID, "Cannot configure verified HTTPS");
    X509_VERIFY_PARAM_set_hostflags(SSL_get0_param(s->ssl), X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS);
    while (!cancelled(s)) {
        ERR_clear_error();
        int rc = SSL_connect(s->ssl);
        if (rc == 1) return XELLM_HF_HTTP_OK;
        result = wait_tls(s, SSL_get_error(s->ssl, rc), until, "Hugging Face TLS handshake failed");
        if (result) return result;
    }
    return cancel_error(s);
}

static void close_stream(http_stream *s)
{
    SSL_free(s->ssl);
    if (s->fd >= 0) close(s->fd);
    s->ssl = NULL;
    s->fd = -1;
    s->first = s->end = 0;
}

static int send_request(http_stream *s, const http_url *url)
{
    const char *token = strcasecmp(url->host, HUB_HOST) == 0 ? s->request->token : NULL;
    const char *range = s->request->range;
    char wire[XELLM_HF_HTTP_URL_MAX + 8192];
    int n = snprintf(wire, sizeof(wire),
                     "GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: xellm\r\n"
                     "Accept-Encoding: identity\r\nConnection: close\r\n%s%s%s%s%s%s\r\n",
                     url->target, url->host,
                     token && *token ? "Authorization: Bearer " : "",
                     token && *token ? token : "", token && *token ? "\r\n" : "",
                     range ? "Range: " : "", range ? range : "", range ? "\r\n" : "");
    if (n < 0 || (size_t)n >= sizeof(wire)) {
        OPENSSL_cleanse(wire, sizeof(wire));
        return fail(s, XELLM_HF_HTTP_INVALID, "Hugging Face request exceeds size limit");
    }
    int64_t until = now_ms() + IDLE_TIMEOUT_MS;
    int result = XELLM_HF_HTTP_OK;
    size_t sent = 0;
    while (sent < (size_t)n) {
        if (cancelled(s)) {
            result = cancel_error(s);
            break;
        }
        ERR_clear_error();
        size_t written;
        int rc = SSL_write_ex(s->ssl, wire + sent, (size_t)n - sent, &written);
        if (rc) {
            sent += written;
            continue;
        }
        result = wait_tls(s, SSL_get_error(s->ssl, rc), until, "Hugging Face request write failed");
        if (result) break;
    }
    OPENSSL_cleanse(wire, sizeof(wire));
    return result;
}

/* A successful read with no bytes is a TLS close notification. */
static int fill(http_stream *s, int64_t until)
{
    if (s->first) {
        memmove(s->buf, s->buf + s->first, s->end - s->first);
        s->end -= s->first;
        s->first = 0;
    }
    while (!cancelled(s)) {
        ERR_clear_error();
        size_t n;
        int rc = SSL_read_ex(s->ssl, s->buf + s->end, sizeof(s->buf) - s->end, &n);
        if (rc) {
            s->end += n;
            return XELLM_HF_HTTP_OK;
        }
        int error = SSL_get_error(s->ssl, rc);
        if (error == SSL_ERROR_ZERO_RETURN) return XELLM_HF_HTTP_OK;
        int result = wait_tls(s, error, until, "Hugging Face response interrupted");
        if (result) return result;
    }
    return cancel_error(s);
}

static int valid_dns_name(const char *host)
{
    /* Require a DNS name, with no terminal dot, user info, or encoded authority. */
    size_t label = 0;
    for (const unsigned char *p = (const unsigned char *)host; *p; ++p) {
        if (*p == '.') {
            if (!label || label > 63 || p[-1] == '-') return 0;
            label = 0;
        } else {
            int alnum = (*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'z') ||
                        (*p >= 'A' && *p <= 'Z');
            if (!alnum && !(*p == '-' && label)) return 0;
            ++label;
        }
    }
    return label && label <= 63 && host[strlen(host) - 1] != '-';
}

static int valid_target(const char *target)
{
    for (const unsigned char *p = (const unsigned char *)target; *p; ++p)
        if (*p <= 32 || *p >= 127 || *p == '\\') return 0;
    return 1;
}

static int set_target(http_url *url, const char *target, size_t length, int add_slash)
{
    if (length + (size_t)add_slash >= sizeof(url->target)) return 0;
    if (add_slash) url->target[0] = '/';
    memcpy(url->target + add_slash, target, length);
    url->target[length + (size_t)add_slash] = 0;
    return url->target[0] == '/' && valid_target(url->target);
}

static int parse_absolute(const char *authority, http_url *url)
{
    size_t host_length = strcspn(authority, "/:?#");
    if (!host_length || host_length >= sizeof(url->host)) return 0;
    memcpy(url->host, authority, host_length);
    url->host[host_length] = 0;
    if (!valid_dns_name(url->host)) return 0;
    const char *target = authority + host_length;
    if (*target == ':') {
        if (strncmp(target, ":443", 4) != 0) return 0;
        target += 4;
        if (*target && *target != '/' && *target != '?' && *target != '#') return 0;
    }
    return set_target(url, target, strcspn(target, "#"), *target != '/');
}

/* Resolve path segments in place for a relative Location. */
static void normalize_target(char *target)
{
    char *in = target;
    char *out = target;
    while (*in && *in != '?') {
        size_t n = strcspn(in + 1, "/?");
        if ((n == 1 || n == 2) && in[1] == '.' && (n == 1 || in[2] == '.')) {
            if (n == 2)
                while (out > target && *--out != '/') {}
            if (in[n + 1] != '/') *out++ = '/';
        } else {
            memmove(out, in, n + 1);
            out += n + 1;
        }
        in += n + 1;
    }
    memmove(out, in, strlen(in) + 1);
}

static int parse_url(const char *text, const http_url *base, http_url *url)
{
    if (strncasecmp(text, "https://", 8) == 0) return parse_absolute(text + 8, url);
    if (strncmp(text, "//", 2) == 0) return base && parse_absolute(text + 2, url);
    if (!base) {
        strcpy(url->host, HUB_HOST);
        return *text == '/' && set_target(url, text, strcspn(text, "#"), 0);
    }
    strcpy(url->host, base->host);
    size_t length = strcspn(text, "#");
    if (*text == '/') {
        if (!set_target(url, text, length, 0)) return 0;
    } else {
        if (strcspn(text, ":/?#") < length && text[strcspn(text, ":/?#")] == ':') return 0;
        size_t prefix = strcspn(base->target, "?");
        if (!length) prefix = strlen(base->target);
        else if (*text != '?')
            while (base->target[prefix - 1] != '/') --prefix;
        if (prefix + length >= sizeof(url->target)) return 0;
        memcpy(url->target, base->target, prefix);
        memcpy(url->target + prefix, text, length);
        url->target[prefix + length] = 0;
        if (!valid_target(url->target)) return 0;
    }
    if (length && *text != '?') normalize_target(url->target);
    return 1;
}

static int digit(unsigned char c)
{
    return c >= '0' && c <= '9';
}

static int token_char(unsigned char c)
{
    return digit(c) || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c && strchr("!#$%&'*+-.^_`|~", c));
}

static int visible_value(const char *value)
{
    if (!value) return 1;
    for (const unsigned char *p = (const unsigned char *)value; *p; ++p)
        if (*p <= 32 || *p >= 127) return 0;
    return 1;
}

static int64_t decimal(const char **text)
{
    const char *p = *text;
    if (!digit((unsigned char)*p)) return -1;
    int64_t value = 0;
    do {
        int d = *p++ - '0';
        if (value > (INT64_MAX - d) / 10) return -1;
        value = value * 10 + d;
    } while (digit((unsigned char)*p));
    *text = p;
    return value;
}

static int valid_range_request(const char *range)
{
    if (!range) return 1;
    if (strncmp(range, "bytes=", 6) != 0) return 0;
    range += 6;
    int64_t first = decimal(&range);
    if (first < 0 || *range++ != '-') return 0;
    if (!*range) return 1;
    int64_t last = decimal(&range);
    return last >= first && !*range;
}

static int read_line(http_stream *s, size_t limit, int64_t until, char **line, size_t *size)
{
    size_t scanned = 0;
    for (;;) {
        size_t buffered = s->end - s->first;
        char *start = s->buf + s->first;
        char *end = memchr(start + scanned, '\n', buffered - scanned);
        if (end) {
            size_t length = (size_t)(end - start) + 1;
            if (length > limit || length < 2 || end[-1] != '\r')
                return fail(s, XELLM_HF_HTTP_INVALID, "Invalid HTTPS response line");
            *size = length;
            for (const unsigned char *p = (const unsigned char *)start; p < (unsigned char *)end - 1; ++p)
                if ((*p < 32 && *p != '\t') || *p == 127)
                    return fail(s, XELLM_HF_HTTP_INVALID, "Invalid HTTPS response character");
            *line = s->buf + s->first;
            end[-1] = 0;
            s->first += length;
            return XELLM_HF_HTTP_OK;
        }
        if (buffered >= limit || now_ms() >= until)
            return fail(s, XELLM_HF_HTTP_INVALID, "HTTPS response line exceeds limits");
        scanned = buffered;
        int result = fill(s, until);
        if (result) return result;
        if (s->end - s->first == buffered)
            return fail(s, XELLM_HF_HTTP_IO, "Hugging Face response ended before line was complete");
    }
}

static char *field_value(char *line)
{
    char *split = line;
    while (token_char((unsigned char)*split)) ++split;
    if (split == line || *split != ':') return NULL;
    *split++ = 0;
    while (*split == ' ' || *split == '\t') ++split;
    char *end = split + strlen(split);
    while (end != split && (end[-1] == ' ' || end[-1] == '\t')) *--end = 0;
    return split;
}

static void init_response(xellm_hf_http_response *r)
{
    memset(r, 0, sizeof(*r));
    r->content_length = r->linked_size = -1;
    r->range_first = r->range_last = r->range_total = -1;
    r->retry_after = -1;
}

static int content_range(xellm_hf_http_response *r, const char *value)
{
    if (r->range_total >= 0 || r->range_first >= 0 ||
        strncasecmp(value, "bytes ", 6) != 0) return 0;
    value += 6;
    if (strncmp(value, "*/", 2) == 0) {
        value += 2;
        r->range_total = decimal(&value);
        return r->range_total >= 0 && !*value;
    }
    r->range_first = decimal(&value);
    if (r->range_first < 0 || *value++ != '-') return 0;
    r->range_last = decimal(&value);
    if (r->range_last < r->range_first || *value++ != '/') return 0;
    if (strcmp(value, "*") == 0) return r->range_last < INT64_MAX;
    r->range_total = decimal(&value);
    return !*value && r->range_total > r->range_last;
}

static int store_number(int64_t *dest, const char *value)
{
    int64_t n = decimal(&value);
    if (n < 0 || *value || (*dest >= 0 && n != *dest)) return 0;
    *dest = n;
    return 1;
}

static int store_header(char *dest, size_t capacity, const char *value)
{
    if (!*value || strlen(value) >= capacity || (*dest && strcmp(dest, value) != 0)) return 0;
    strcpy(dest, value);
    return 1;
}

static int retry_delay(const char *value)
{
    const char *end = value;
    int64_t seconds = decimal(&end);
    if (seconds < 0 || *end) {
        struct tm date = {0};
        locale_t english = newlocale(LC_TIME_MASK, "C", (locale_t)0);
        if (!english) return -1;
        char *rest = strptime_l(value, "%a, %d %b %Y %H:%M:%S GMT", &date, english);
        freelocale(english);
        if (!rest || *rest) return -1;
        double delta = difftime(timegm(&date), time(NULL));
        seconds = delta > INT_MAX ? INT_MAX : delta > 0 ? (int)delta : 0;
    }
    return seconds > INT_MAX ? INT_MAX : (int)seconds;
}

static int rate_limit_delay(const char *value)
{
    const char *p = value;
    while ((p = strchr(p, ';'))) {
        do ++p; while (*p == ' ' || *p == '\t');
        if (strncmp(p, "t=", 2) != 0) continue;
        p += 2;
        int64_t seconds = decimal(&p);
        if (seconds >= 0 && (!*p || strchr(",; \t", *p)))
            return seconds > INT_MAX ? INT_MAX : (int)seconds;
    }
    return -1;
}

static int response_header(http_headers *h, const char *name, const char *value, int *reset)
{
    xellm_hf_http_response *r = &h->response;
    if (!strcasecmp(name, "Content-Length")) return store_number(&r->content_length, value);
    if (!strcasecmp(name, "Content-Range")) return content_range(r, value);
    if (!strcasecmp(name, "Content-Encoding")) return !strcasecmp(value, "identity");
    if (!strcasecmp(name, "Transfer-Encoding")) {
        if (h->chunked || strcasecmp(value, "chunked")) return 0;
        h->chunked = 1;
    }
    if (!strcasecmp(name, "Location")) return store_header(h->location, sizeof(h->location), value);
    if (!strcasecmp(name, "X-Linked-Size")) return store_number(&r->linked_size, value);
    if (!strcasecmp(name, "X-Linked-ETag")) return store_header(r->linked_etag, sizeof(r->linked_etag), value);
    if (!strcasecmp(name, "ETag")) return store_header(r->etag, sizeof(r->etag), value);
    if (!strcasecmp(name, "X-Repo-Commit")) return store_header(r->repo_commit, sizeof(r->repo_commit), value);
    if (!strcasecmp(name, "Link")) {
        size_t used = strlen(r->link), length = strlen(value);
        if (used + length + (used ? 2 : 0) >= sizeof(r->link)) return 0;
        if (used) {
            memcpy(r->link + used, ", ", 2);
            used += 2;
        }
        memcpy(r->link + used, value, length + 1);
    }
    if (!strcasecmp(name, "Retry-After")) r->retry_after = retry_delay(value);
    if (!strcasecmp(name, "RateLimit")) *reset = rate_limit_delay(value);
    return 1;
}

static int read_headers(http_stream *s, http_headers *h, size_t *limit, int64_t until)
{
    init_response(&h->response);
    h->location[0] = 0;
    h->chunked = 0;
    char *line;
    size_t size;
    int rc = read_line(s, *limit, until, &line, &size);
    if (rc) return rc;
    *limit -= size;
    if (size < 15 || (strncmp(line, "HTTP/1.1 ", 9) && strncmp(line, "HTTP/1.0 ", 9)) ||
        line[9] < '1' || line[9] > '5' || !digit(line[10]) || !digit(line[11]) || line[12] != ' ')
        return fail(s, XELLM_HF_HTTP_INVALID, "Invalid HTTPS status line");
    h->response.status = (line[9] - '0') * 100 + (line[10] - '0') * 10 + line[11] - '0';
    int reset = -1;
    for (;;) {
        rc = read_line(s, *limit, until, &line, &size);
        if (rc) return rc;
        *limit -= size;
        if (!*line) break;
        const char *value = field_value(line);
        if (!value || !response_header(h, line, value, &reset))
            return fail(s, XELLM_HF_HTTP_INVALID, "Invalid or unsupported HTTPS response header");
    }
    xellm_hf_http_response *r = &h->response;
    if (r->status == 429 && r->retry_after < 0) r->retry_after = reset;
    if ((h->chunked && r->content_length >= 0) ||
        (r->status == 206 && (r->range_first < 0 || (r->content_length >= 0 &&
                              r->content_length != r->range_last - r->range_first + 1))) ||
        ((r->status < 200 || r->status == 204) && (h->chunked || r->content_length >= 0)))
        return fail(s, XELLM_HF_HTTP_INVALID, "Conflicting HTTPS body framing");
    return XELLM_HF_HTTP_OK;
}

static int write_body(http_stream *s, size_t size)
{
    if (cancelled(s)) return cancel_error(s);
    if (s->request->body && s->request->body(s->request->ctx, s->buf + s->first, size))
        return fail(s, XELLM_HF_HTTP_CALLBACK, "Hugging Face response body was rejected");
    s->first += size;
    return XELLM_HF_HTTP_OK;
}

static int stream_bytes(http_stream *s, int64_t count)
{
    while (count != 0) {
        if (s->first == s->end) {
            int rc = fill(s, now_ms() + IDLE_TIMEOUT_MS);
            if (rc) return rc;
            if (!s->end)
                return count < 0 ? XELLM_HF_HTTP_OK :
                       fail(s, XELLM_HF_HTTP_IO, "Hugging Face response ended before all bytes arrived");
        }
        size_t size = s->end - s->first;
        if (count >= 0 && (uint64_t)count < size) size = (size_t)count;
        int rc = write_body(s, size);
        if (rc) return rc;
        if (count >= 0) count -= (int64_t)size;
    }
    return XELLM_HF_HTTP_OK;
}

static int64_t chunk_size(const char *line)
{
    int64_t size = 0;
    const char *p = line;
    while (*p) {
        int d;
        if (digit(*p)) d = *p - '0';
        else if (*p >= 'a' && *p <= 'f') d = *p - 'a' + 10;
        else if (*p >= 'A' && *p <= 'F') d = *p - 'A' + 10;
        else break;
        if (size > (INT64_MAX - d) / 16) return -1;
        size = size * 16 + d;
        ++p;
    }
    if (p == line) return -1;
    /* Skip extensions after checking their token or quoted-string syntax. */
    while (*p) {
        while (*p == ' ' || *p == '\t') ++p;
        if (*p++ != ';') return -1;
        while (*p == ' ' || *p == '\t') ++p;
        if (!token_char((unsigned char)*p++)) return -1;
        while (token_char((unsigned char)*p)) ++p;
        const char *after_name = p;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p != '=') {
            p = after_name;
            continue;
        }
        do ++p; while (*p == ' ' || *p == '\t');
        if (*p == '"') {
            ++p;
            while (*p && *p != '"') {
                if (*p == '\\' && !*++p) return -1;
                ++p;
            }
            if (*p++ != '"') return -1;
        } else {
            if (!token_char((unsigned char)*p++)) return -1;
            while (token_char((unsigned char)*p)) ++p;
        }
    }
    return size;
}

static int stream_chunks(http_stream *s, int64_t expected)
{
    char *line;
    size_t size;
    for (;;) {
        int rc = read_line(s, 4096, now_ms() + IDLE_TIMEOUT_MS, &line, &size);
        if (rc) return rc;
        int64_t count = chunk_size(line);
        if (count < 0 || (expected >= 0 && (count > expected || (!count && expected))))
            return fail(s, XELLM_HF_HTTP_INVALID, "Invalid HTTPS chunk size");
        if (!count) break;
        if (expected >= 0) expected -= count;
        rc = stream_bytes(s, count);
        if (rc) return rc;
        rc = read_line(s, 2, now_ms() + IDLE_TIMEOUT_MS, &line, &size);
        if (rc) return rc;
    }
    size_t limit = HEADER_LIMIT;
    int64_t until = now_ms() + IDLE_TIMEOUT_MS;
    for (;;) {
        int rc = read_line(s, limit, until, &line, &size);
        if (rc) return rc;
        limit -= size;
        if (!*line) return XELLM_HF_HTTP_OK;
        if (!field_value(line) || !strcasecmp(line, "Content-Length") ||
            !strcasecmp(line, "Transfer-Encoding") || !strcasecmp(line, "Content-Range") ||
            !strcasecmp(line, "Content-Encoding"))
            return fail(s, XELLM_HF_HTTP_INVALID, "Invalid HTTPS chunk trailer");
    }
}

static int complete_body(http_stream *s, const http_headers *h)
{
    const xellm_hf_http_response *r = &h->response;
    int64_t expected = r->content_length;
    if (r->status == 206) expected = r->range_last - r->range_first + 1;
    if (r->status == 204 || r->status == 304) expected = 0;
    int rc = XELLM_HF_HTTP_OK;
    if (r->status != 204 && r->status != 304)
        rc = h->chunked ? stream_chunks(s, expected) : stream_bytes(s, expected);
    if (rc) return rc;
    /* TLS may buffer another record even after the HTTP buffer is exhausted. */
    char byte;
    size_t extra;
    ERR_clear_error();
    if (s->first != s->end || SSL_peek_ex(s->ssl, &byte, 1, &extra))
        return fail(s, XELLM_HF_HTTP_INVALID, "Unexpected bytes after HTTPS response body");
    ERR_clear_error();
    return XELLM_HF_HTTP_OK;
}

static int redirect_status(int status)
{
    return status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
}

static void save_hub_metadata(xellm_hf_http_response *saved, const xellm_hf_http_response *r)
{
    if (r->linked_size >= 0) saved->linked_size = r->linked_size;
    if (*r->linked_etag) strcpy(saved->linked_etag, r->linked_etag);
    if (*r->repo_commit) strcpy(saved->repo_commit, r->repo_commit);
}

static int get(http_stream *s, SSL_CTX *tls, http_url url, xellm_hf_http_response *response)
{
    xellm_hf_http_response saved;
    init_response(&saved);
    for (int redirects = 0; redirects <= REDIRECT_LIMIT; ++redirects) {
        int rc = open_stream(s, tls, &url);
        if (!rc) rc = send_request(s, &url);
        if (rc) return rc;
        http_headers h;
        size_t limit = HEADER_LIMIT;
        int64_t until = now_ms() + IDLE_TIMEOUT_MS;
        do {
            rc = read_headers(s, &h, &limit, until);
            if (rc) return rc;
            if (h.response.status == 101)
                return fail(s, XELLM_HF_HTTP_INVALID, "Unexpected HTTPS protocol switch");
        } while (h.response.status < 200);
        if (!strcasecmp(url.host, HUB_HOST)) save_hub_metadata(&saved, &h.response);
        if (redirect_status(h.response.status)) {
            http_url next;
            if (!*h.location || !parse_url(h.location, &url, &next))
                return fail(s, XELLM_HF_HTTP_INVALID, "Invalid Hugging Face HTTPS redirect");
            close_stream(s);
            url = next;
            continue;
        }
        *response = h.response;
        response->linked_size = saved.linked_size;
        strcpy(response->linked_etag, saved.linked_etag);
        strcpy(response->repo_commit, saved.repo_commit);
        if (cancelled(s)) return cancel_error(s);
        if (s->request->headers) {
            int decision = s->request->headers(s->request->ctx, response);
            if (decision < 0) return fail(s, XELLM_HF_HTTP_CALLBACK, "Hugging Face response headers were rejected");
            if (decision > 0) return XELLM_HF_HTTP_OK;
        }
        return complete_body(s, &h);
    }
    return fail(s, XELLM_HF_HTTP_INVALID, "Too many Hugging Face HTTPS redirects");
}

int xellm_hf_http_get(const char *url, const xellm_hf_http_request *request,
                      xellm_hf_http_response *response, char *err, size_t errsz)
{
    http_stream s = {.request = request, .err = err, .errsz = errsz, .fd = -1};
    if (err && errsz) *err = 0;
    if (response) init_response(response);
    http_url origin;
    if (!response || !request || !url || !parse_url(url, NULL, &origin) ||
        strcasecmp(origin.host, HUB_HOST) || !visible_value(request->token) ||
        !valid_range_request(request->range))
        return fail(&s, XELLM_HF_HTTP_INVALID, "Invalid Hugging Face request parameters");
    if (cancelled(&s)) return cancel_error(&s);
    SSL_CTX *tls = SSL_CTX_new(TLS_client_method());
    if (!tls || !SSL_CTX_set_min_proto_version(tls, TLS1_2_VERSION) ||
        !SSL_CTX_set_default_verify_paths(tls)) {
        SSL_CTX_free(tls);
        return fail(&s, XELLM_HF_HTTP_INVALID, "Cannot load system HTTPS certificate authorities");
    }
    SSL_CTX_set_verify(tls, SSL_VERIFY_PEER, NULL);

    /* OpenSSL's socket BIO can raise SIGPIPE. Keep handling local to this thread. */
    sigset_t pipe_signals, previous, pending;
    sigemptyset(&pipe_signals);
    sigaddset(&pipe_signals, SIGPIPE);
    if (pthread_sigmask(SIG_BLOCK, &pipe_signals, &previous) != 0) {
        SSL_CTX_free(tls);
        return fail(&s, XELLM_HF_HTTP_IO, "Cannot configure HTTPS socket signal handling");
    }
    sigpending(&pending);
    int had_pending = sigismember(&pending, SIGPIPE);
    int rc = get(&s, tls, origin, response);
    close_stream(&s);
    SSL_CTX_free(tls);
    if (!had_pending) {
        struct timespec zero = {0};
        while (sigtimedwait(&pipe_signals, NULL, &zero) < 0 && errno == EINTR) {}
    }
    pthread_sigmask(SIG_SETMASK, &previous, NULL);
    if (!rc && err && errsz) *err = 0;
    return rc;
}
