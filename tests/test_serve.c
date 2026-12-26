/* Unit and integration tests for the OpenAI-compatible HTTP server (src/serve.c). */
#define _GNU_SOURCE
#include "serve.h"
#include "serve_openai.h"
#include "synth.h"
#include "check.h"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

static void w32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wstr(FILE *f, const char *s) { w64(f, strlen(s)); fwrite(s, 1, strlen(s), f); }

static void write_tok_gguf(const char *path) {
    uint16_t b2u[256];
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int ok = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        b2u[b] = ok ? (uint16_t)b : (uint16_t)(256 + n++);
    }
    const char *extra[] = {
        "He", "ll", "llo", "Hello", "\xc4\xa0w", "\xc4\xa0wo", "rld", "\xc4\xa0world",
        "'s", "123", "<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"
    };
    const int n_extra = (int)(sizeof extra / sizeof *extra);
    const int n_tok = 256 + n_extra;
    const char *merges[] = {
        "H e", "l l", "ll o", "He llo", "\xc4\xa0 w", "\xc4\xa0w o", "r l", "rl d", "\xc4\xa0wo rld",
        "' s", "1 2", "12 3"
    };
    const int n_merges = (int)(sizeof merges / sizeof *merges);

    FILE *f = fopen(path, "wb");
    fwrite("GGUF", 1, 4, f); w32(f, 3); w64(f, 0); w64(f, 6);
    wstr(f, "tokenizer.ggml.pre"); w32(f, GV_STR); wstr(f, "lfm2");
    wstr(f, "tokenizer.ggml.bos_token_id"); w32(f, GV_U32); w32(f, 256 + 10);
    wstr(f, "tokenizer.ggml.eos_token_id"); w32(f, GV_U32); w32(f, 256 + 12);
    wstr(f, "tokenizer.ggml.tokens"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, (uint64_t)n_tok);
    for (int b = 0; b < 256; b++) {
        char u[4] = { 0 };
        uint16_t cp = b2u[b];
        if (cp < 0x80) u[0] = (char)cp;
        else { u[0] = (char)(0xC0 | (cp >> 6)); u[1] = (char)(0x80 | (cp & 0x3F)); }
        wstr(f, u);
    }
    for (int i = 0; i < n_extra; i++) wstr(f, extra[i]);

    wstr(f, "tokenizer.ggml.token_type"); w32(f, GV_ARR); w32(f, GV_I32); w64(f, (uint64_t)n_tok);
    for (int i = 0; i < n_tok; i++) {
        int32_t tp = (i >= 256 + 10 && i <= 256 + 12) ? 3 : (i >= 256 + 13) ? 4 : 1;
        w32(f, (uint32_t)tp);
    }
    wstr(f, "tokenizer.ggml.merges"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, (uint64_t)n_merges);
    for (int i = 0; i < n_merges; i++) wstr(f, merges[i]);
    char pad[32] = { 0 };
    fwrite(pad, 1, sizeof pad, f);
    fclose(f);
}

static void write_tool_tok_gguf(const char *path) {
    const int n_tok = 271;
    FILE *f = fopen(path, "wb");
    fwrite("GGUF", 1, 4, f); w32(f, 3); w64(f, 0); w64(f, 6);
    wstr(f, "tokenizer.ggml.pre"); w32(f, GV_STR); wstr(f, "lfm2");
    wstr(f, "tokenizer.ggml.bos_token_id"); w32(f, GV_U32); w32(f, 266);
    wstr(f, "tokenizer.ggml.eos_token_id"); w32(f, GV_U32); w32(f, 268);
    wstr(f, "tokenizer.ggml.tokens"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, (uint64_t)n_tok);
    for (int i = 0; i < 256; i++) {
        /* Map normal tokens to a complete thinking + tool_call sequence */
        wstr(f, "plan</think>\n<tool_call>\n<function=list_files>\n<parameter=path>src</parameter>\n<parameter=max_results>5</parameter>\n</function>\n</tool_call>");
    }
    const char *extra[] = {
        "He", "ll", "llo", "Hello", "\xc4\xa0w", "\xc4\xa0wo", "rld", "\xc4\xa0world",
        "'s", "123", "<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"
    };
    for (int i = 0; i < 15; i++) wstr(f, extra[i]);
    wstr(f, "tokenizer.ggml.token_type"); w32(f, GV_ARR); w32(f, GV_I32); w64(f, (uint64_t)n_tok);
    for (int i = 0; i < n_tok; i++) {
        int32_t tp = (i >= 266 && i <= 268) ? 3 : (i >= 269) ? 4 : 1;
        w32(f, (uint32_t)tp);
    }
    wstr(f, "tokenizer.ggml.merges"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, 0);
    char pad[32] = { 0 };
    fwrite(pad, 1, sizeof pad, f);
    fclose(f);
}

static char *roundtrip_http(xellm_server *srv, const char *req_str) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return NULL;
    size_t req_len = strlen(req_str);
    ssize_t nw = write(sv[0], req_str, req_len);
    CHECK(nw == (ssize_t)req_len);
    shutdown(sv[0], SHUT_WR);

    xellm_server_handle_fd(srv, sv[1]);
    close(sv[1]);

    size_t cap = 8192, len = 0;
    char *resp = malloc(cap);
    for (;;) {
        if (len + 1024 >= cap) {
            cap *= 2;
            resp = realloc(resp, cap);
        }
        ssize_t nr = read(sv[0], resp + len, cap - len - 1);
        if (nr <= 0) break;
        len += (size_t)nr;
    }
    resp[len] = '\0';
    close(sv[0]);
    return resp;
}

static char *socket_http_req(int fd, const char *req_str) {
    size_t req_len = strlen(req_str);
    size_t off = 0;
    while (off < req_len) {
        ssize_t nw = write(fd, req_str + off, req_len - off);
        if (nw <= 0) break;
        off += (size_t)nw;
    }
    shutdown(fd, SHUT_WR);

    size_t cap = 8192, len = 0;
    char *resp = malloc(cap);
    for (;;) {
        if (len + 1024 >= cap) {
            cap *= 2;
            resp = realloc(resp, cap);
        }
        ssize_t nr = read(fd, resp + len, cap - len - 1);
        if (nr <= 0) break;
        len += (size_t)nr;
    }
    resp[len] = '\0';
    return resp;
}

static int connect_tcp(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
    if (connect(fd, (struct sockaddr *)&sa, sizeof sa) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int connect_unix(const char *path) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un un;
    memset(&un, 0, sizeof un);
    un.sun_family = AF_UNIX;
    snprintf(un.sun_path, sizeof un.sun_path, "%s", path);
    if (connect(fd, (struct sockaddr *)&un, sizeof un) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int             started;
    int             saw_events;
    char            saw_session[64];
    char            saw_steer[128];
    int             kv_pos;
    int             undo_depth;
    int             reset_calls;
} mock_backend_ctx;

static void mock_get_info(void *ctx, xellm_serve_backend_info *out) {
    mock_backend_ctx *mc = (mock_backend_ctx *)ctx;
    memset(out, 0, sizeof *out);
    pthread_mutex_lock(&mc->mu);
    out->kernel = "mock-vnni+xmx";
    out->threads = 4;
    out->gpu_active = 1;
    out->ctx_max = 1024;
    out->kv_pos = mc->kv_pos;
    out->has_vision = 1;
    out->has_mtp = 1;
    out->has_dspark = 0;
    out->undo_depth = mc->undo_depth;
    out->kv_state_bytes = 4096;
    out->mem.ram_trunk_bytes = 1024 * 1024;
    out->mem.ram_total_bytes = 1024 * 1024;
    out->mem.mmap_embd_bytes = 512 * 1024;
    out->mem.mmap_total_bytes = 512 * 1024;
    pthread_mutex_unlock(&mc->mu);
}

static int mock_reset(void *ctx) {
    mock_backend_ctx *mc = (mock_backend_ctx *)ctx;
    pthread_mutex_lock(&mc->mu);
    mc->kv_pos = 0;
    mc->undo_depth = 0;
    mc->reset_calls++;
    pthread_mutex_unlock(&mc->mu);
    return 0;
}

static int mock_undo(void *ctx, int *new_pos_out) {
    mock_backend_ctx *mc = (mock_backend_ctx *)ctx;
    pthread_mutex_lock(&mc->mu);
    if (mc->undo_depth <= 0) {
        pthread_mutex_unlock(&mc->mu);
        return -1;
    }
    mc->undo_depth--;
    mc->kv_pos = mc->undo_depth * 10;
    if (new_pos_out) *new_pos_out = mc->kv_pos;
    pthread_mutex_unlock(&mc->mu);
    return 0;
}

static int mock_complete(void *ctx, xellm_server *srv, int fd, const void *json_root,
                         const xellm_serve_req_meta *meta, int is_chat) {
    (void)json_root;
    (void)is_chat;
    mock_backend_ctx *mc = (mock_backend_ctx *)ctx;

    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Connection: close\r\n\r\n";
    ssize_t w = write(fd, hdr, strlen(hdr));
    (void)w;

    pthread_mutex_lock(&mc->mu);
    mc->saw_events = meta ? meta->xellm_events : 0;
    snprintf(mc->saw_session, sizeof mc->saw_session, "%s", meta ? meta->session_id : "");
    mc->started = 1;
    mc->undo_depth++;
    mc->kv_pos += 10;
    pthread_cond_broadcast(&mc->cv);
    pthread_mutex_unlock(&mc->mu);

    /* Wait until cancelled (or timeout ~2s), picking up any steering note along the way. */
    for (int i = 0; i < 200; i++) {
        char *st = xellm_server_pop_steer(srv);
        if (st) {
            pthread_mutex_lock(&mc->mu);
            snprintf(mc->saw_steer, sizeof mc->saw_steer, "%s", st);
            pthread_mutex_unlock(&mc->mu);
            free(st);
        }
        if (xellm_server_is_cancelled(srv)) break;
        usleep(10000);
    }

    const char *fin = xellm_server_is_cancelled(srv)
        ? "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"cancelled\"}]}\n\ndata: [DONE]\n\n"
        : "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
    w = write(fd, fin, strlen(fin));
    (void)w;
    return 0;
}

static void *run_server_thread(void *arg) {
    xellm_serve_run_server((xellm_server *)arg);
    return NULL;
}

static void *stream_client_thread(void *arg) {
    int port = *(int *)arg;
    int fd = connect_tcp(port);
    if (fd < 0) return NULL;
    const char *body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"stream\":true}";
    char req[512];
    snprintf(req, sizeof req,
             "POST /v1/chat/completions HTTP/1.1\r\n"
             "Host: localhost\r\n"
             "x-xellm-events: 1\r\n"
             "X-XELLM-SESSION: my-sess\r\n"
             "Content-Type: application/json\r\n"
             "Content-Length: %zu\r\n\r\n%s",
             strlen(body), body);
    char *resp = socket_http_req(fd, req);
    close(fd);
    return resp;
}

int main(void) {
    mkdir("build", 0777);
    const char *mpath = "build/test-serve-model.gguf";
    const char *tpath = "build/test-serve-tok.gguf";
    char err[256];
    synth_spec sp = synth_spec_tiny();
    CHECK_MSG(synth_write(mpath, &sp, err, sizeof err) == 0, "synth_write: %s", err);
    write_tok_gguf(tpath);

    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, mpath, err, sizeof err) == 0, "open model: %s", err);

    gguf_file tg;
    CHECK_MSG(gguf_open(&tg, tpath, err, sizeof err) == 0, "open tok gguf: %s", err);
    xellm_tok *tk = xellm_tok_new(&tg);
    CHECK(tk != NULL);

    xellm_engine *e = xellm_engine_new(&m, 2, 64, 0);
    CHECK(e != NULL);

    xellm_serve_cfg cfg = {
        .host = "127.0.0.1",
        .port = 8080,
        .model_name = "lfm3-test-model",
        .system_prompt = NULL,
        .think = 0,
        .raw = 0,
        .max_tokens = 4,
        .temp = 0.0f,
        .top_k = 50,
        .top_p = 1.0f,
        .min_p = 0.0f,
        .repeat_penalty = 1.0f,
        .penalty_last_n = 64,
        .seed = 1
    };

    xellm_server *srv = xellm_server_new(e, &m, tk, 256, &cfg);
    CHECK(srv != NULL);

    /* 1. GET /v1/models */
    {
        char *r = roundtrip_http(srv, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "\"id\":\"lfm3-test-model\"") != NULL);
        CHECK(strstr(r, "\"object\":\"list\"") != NULL);
        free(r);
    }

    /* 2. GET /health */
    {
        char *r = roundtrip_http(srv, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "\"status\":\"ok\"") != NULL);
        free(r);
    }

    /* 3. OPTIONS /v1/chat/completions (CORS preflight) */
    {
        char *r = roundtrip_http(srv, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 204 No Content") != NULL);
        CHECK(strstr(r, "Access-Control-Allow-Origin: *") != NULL);
        free(r);
    }

    /* 4. POST /v1/chat/completions (non-streaming JSON + multi-part content array) */
    {
        const char *body =
            "{\"model\":\"lfm3-test-model\","
            "\"messages\":["
              "{\"role\":\"system\",\"content\":\"Be concise.\"},"
              "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Hello world\"}]}"
            "],"
            "\"max_tokens\":3,\"temperature\":0}";
        char req[512];
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body), body);
        char *r = roundtrip_http(srv, req);
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "\"object\":\"chat.completion\"") != NULL);
        CHECK(strstr(r, "\"role\":\"assistant\"") != NULL);
        CHECK(strstr(r, "\"completion_tokens\":3") != NULL);
        free(r);
    }

    /* 5. POST /v1/chat/completions (streaming SSE + prefix cache hit from previous request) */
    {
        const char *body =
            "{\"model\":\"lfm3-test-model\","
            "\"messages\":["
              "{\"role\":\"system\",\"content\":\"Be concise.\"},"
              "{\"role\":\"user\",\"content\":\"Hello world 123\"}"
            "],"
            "\"max_tokens\":3,\"temperature\":0,\"stream\":true}";
        char req[512];
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body), body);
        char *r = roundtrip_http(srv, req);
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "Content-Type: text/event-stream") != NULL);
        CHECK(strstr(r, "\"object\":\"chat.completion.chunk\"") != NULL);
        CHECK(strstr(r, "data: [DONE]\n\n") != NULL);
        free(r);
    }

    /* 6. POST /v1/completions (raw completion endpoint) */
    {
        const char *body = "{\"prompt\":\"Hello world\",\"max_tokens\":2,\"temperature\":0}";
        char req[512];
        snprintf(req, sizeof req,
                 "POST /v1/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body), body);
        char *r = roundtrip_http(srv, req);
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "\"object\":\"text_completion\"") != NULL);
        CHECK(strstr(r, "\"completion_tokens\":2") != NULL);
        free(r);
    }

    /* 7. Error handling (400 invalid JSON & 404 unknown route) */
    {
        const char *body = "{bad json";
        char req[256];
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body), body);
        char *r = roundtrip_http(srv, req);
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 400 Bad Request") != NULL);
        free(r);

        char *r404 = roundtrip_http(srv, "GET /v1/unknown HTTP/1.1\r\n\r\n");
        CHECK(r404 != NULL);
        CHECK(strstr(r404, "HTTP/1.1 404 Not Found") != NULL);
        free(r404);
    }

    /* 8. Tool calling parsing (JSON + SSE streaming + tools schema & multi-turn tool messages) */
    {
        const char *ttpath = "build/test-serve-tool-tok.gguf";
        write_tool_tok_gguf(ttpath);
        gguf_file ttg;
        CHECK_MSG(gguf_open(&ttg, ttpath, err, sizeof err) == 0, "open tool tok gguf: %s", err);
        xellm_tok *ttk = xellm_tok_new(&ttg);
        CHECK(ttk != NULL);

        xellm_serve_cfg tcfg = cfg;
        tcfg.think = 1;
        tcfg.max_tokens = 1;
        xellm_server *tsrv = xellm_server_new(e, &m, ttk, 256, &tcfg);
        CHECK(tsrv != NULL);

        const char *body_json =
            "{\"model\":\"lfm3-test-model\","
            "\"tools\":[{\"type\":\"function\",\"function\":{"
              "\"name\":\"list_files\","
              "\"description\":\"List files\","
              "\"parameters\":{\"type\":\"object\",\"properties\":{"
                "\"path\":{\"type\":\"string\"},"
                "\"max_results\":{\"type\":\"integer\"}"
              "}}"
            "}}],"
            "\"messages\":["
              "{\"role\":\"user\",\"content\":\"Hello\"},"
              "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{"
                "\"id\":\"call_0\",\"type\":\"function\","
                "\"function\":{\"name\":\"list_files\",\"arguments\":\"{\\\"path\\\":\\\".\\\"}\"}"
              "}]},"
              "{\"role\":\"tool\",\"tool_call_id\":\"call_0\",\"content\":\"src\\n\"}"
            "],"
            "\"max_tokens\":1,\"temperature\":0}";
        char req[1024];
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body_json), body_json);
        char *r = roundtrip_http(tsrv, req);
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "\"content\":null") != NULL);
        CHECK(strstr(r, "\"reasoning_content\":\"plan\"") != NULL);
        CHECK(strstr(r, "\"tool_calls\":[{\"id\":\"call_1_0\",\"type\":\"function\",\"function\":{\"name\":\"list_files\",\"arguments\":\"{\\\"path\\\":\\\"src\\\",\\\"max_results\\\":5}\"}}]") != NULL);
        CHECK(strstr(r, "\"finish_reason\":\"tool_calls\"") != NULL);
        free(r);

        /* Streaming SSE tool call */
        const char *body_sse =
            "{\"model\":\"lfm3-test-model\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],"
            "\"max_tokens\":1,\"temperature\":0,\"stream\":true}";
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body_sse), body_sse);
        char *rs = roundtrip_http(tsrv, req);
        CHECK(rs != NULL);
        CHECK(strstr(rs, "\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_2_0\",\"type\":\"function\",\"function\":{\"name\":\"list_files\",\"arguments\":\"\"}}]}") != NULL);
        CHECK(strstr(rs, "\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":") != NULL);
        CHECK(strstr(rs, "\"finish_reason\":\"tool_calls\"") != NULL);
        CHECK(strstr(rs, "data: [DONE]\n\n") != NULL);

        /* Verify accumulated arguments from the stream */
        char accumulated_args[512] = { 0 };
        const char *p = rs;
        while ((p = strstr(p, "\"function\":{\"arguments\":")) != NULL) {
            p += 24;
            if (*p == '"') {
                p++;
                while (*p && *p != '"') {
                    if (*p == '\\' && *(p + 1)) {
                        char esc = *(p + 1);
                        if (esc == '"') strncat(accumulated_args, "\"", sizeof(accumulated_args) - strlen(accumulated_args) - 1);
                        else if (esc == '\\') strncat(accumulated_args, "\\", sizeof(accumulated_args) - strlen(accumulated_args) - 1);
                        else if (esc == 'n') strncat(accumulated_args, "\n", sizeof(accumulated_args) - strlen(accumulated_args) - 1);
                        else strncat(accumulated_args, p, 2);
                        p += 2;
                    } else {
                        size_t l = strlen(accumulated_args);
                        if (l + 1 < sizeof accumulated_args) {
                            accumulated_args[l] = *p;
                            accumulated_args[l + 1] = '\0';
                        }
                        p++;
                    }
                }
            }
        }
        CHECK(strstr(accumulated_args, "{\"path\":\"src\",\"max_results\":5}") != NULL);
        free(rs);

        xellm_server_free(tsrv);
        xellm_tok_free(ttk);
        gguf_close(&ttg);
    }

    /* 9. Verbose option (-v / verbose=1) prints conversation sizes & speeds for chat and completion */
    {
        xellm_serve_cfg vcfg = cfg;
        vcfg.verbose = 1;
        vcfg.think = 1;
        vcfg.max_tokens = 4;
        xellm_server *vsrv = xellm_server_new(e, &m, tk, 256, &vcfg);
        CHECK(vsrv != NULL);

        const char *chat_body =
            "{\"model\":\"lfm3-test-model\","
            "\"messages\":["
              "{\"role\":\"system\",\"content\":\"You are helpful.\"},"
              "{\"role\":\"user\",\"content\":\"Hello world\"}"
            "],"
            "\"max_tokens\":2,\"temperature\":0}";
        char req[512];
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(chat_body), chat_body);
        char *r_chat = roundtrip_http(vsrv, req);
        CHECK(r_chat != NULL);
        CHECK(strstr(r_chat, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r_chat, "\"choices\"") != NULL);
        free(r_chat);

        const char *compl_body =
            "{\"model\":\"lfm3-test-model\","
            "\"prompt\":\"Hello world\","
            "\"max_tokens\":2,\"temperature\":0}";
        snprintf(req, sizeof req,
                 "POST /v1/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(compl_body), compl_body);
        char *r_compl = roundtrip_http(vsrv, req);
        CHECK(r_compl != NULL);
        CHECK(strstr(r_compl, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r_compl, "\"choices\"") != NULL);
        free(r_compl);

        xellm_server_free(vsrv);
    }

    /* 10. Standard token count info: stream_options.include_usage, usage details, /responses/input_tokens, /tokenize, /count_tokens */
    {
        /* 10a. Streaming with stream_options: {"include_usage": true} */
        const char *body_stream_usage =
            "{\"model\":\"lfm3-test-model\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hello world\"}],"
            "\"max_tokens\":2,\"temperature\":0,\"stream\":true,"
            "\"stream_options\":{\"include_usage\":true}}";
        char req[512];
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body_stream_usage), body_stream_usage);
        char *r_stream = roundtrip_http(srv, req);
        CHECK(r_stream != NULL);
        CHECK(strstr(r_stream, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r_stream, "\"choices\":[]") != NULL);
        CHECK(strstr(r_stream, "\"usage\":{\"prompt_tokens\":") != NULL);
        CHECK(strstr(r_stream, "\"prompt_tokens_details\":{\"cached_tokens\":") != NULL);
        CHECK(strstr(r_stream, "\"completion_tokens_details\":{\"reasoning_tokens\":") != NULL);
        CHECK(strstr(r_stream, "\"timings\":{\"prompt_per_second\":") != NULL);
        CHECK(strstr(r_stream, "\"predicted_per_second\":") != NULL);
        CHECK(strstr(r_stream, "\"prompt_ms\":") != NULL);
        CHECK(strstr(r_stream, "\"predicted_ms\":") != NULL);
        CHECK(strstr(r_stream, "data: [DONE]\n\n") != NULL);
        free(r_stream);

        /* 10b. Non-streaming usage details (cached_tokens & reasoning_tokens) */
        const char *body_json =
            "{\"model\":\"lfm3-test-model\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hello world\"}],"
            "\"max_tokens\":2,\"temperature\":0}";
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body_json), body_json);
        char *r_json = roundtrip_http(srv, req);
        CHECK(r_json != NULL);
        CHECK(strstr(r_json, "\"prompt_tokens_details\":{\"cached_tokens\":") != NULL);
        CHECK(strstr(r_json, "\"completion_tokens_details\":{\"reasoning_tokens\":") != NULL);
        free(r_json);

        /* 10c. POST /v1/responses/input_tokens (OpenAI standard input token count endpoint) */
        const char *body_resp_tokens =
            "{\"model\":\"lfm3-test-model\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hello world\"}]}";
        snprintf(req, sizeof req,
                 "POST /v1/responses/input_tokens HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body_resp_tokens), body_resp_tokens);
        char *r_inptok = roundtrip_http(srv, req);
        CHECK(r_inptok != NULL);
        CHECK(strstr(r_inptok, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r_inptok, "\"object\":\"response.input_tokens\"") != NULL);
        CHECK(strstr(r_inptok, "\"input_tokens\":") != NULL);
        free(r_inptok);

        /* 10d. POST /tokenize with with_pieces (vLLM / llama.cpp standard) */
        const char *body_tok =
            "{\"content\":\"Hello world\",\"with_pieces\":true}";
        snprintf(req, sizeof req,
                 "POST /tokenize HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body_tok), body_tok);
        char *r_tok = roundtrip_http(srv, req);
        CHECK(r_tok != NULL);
        CHECK(strstr(r_tok, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r_tok, "\"tokens\":[") != NULL);
        CHECK(strstr(r_tok, "\"count\":") != NULL);
        CHECK(strstr(r_tok, "\"pieces\":[") != NULL);
        CHECK(strstr(r_tok, "\"max_model_len\":256") != NULL);
        free(r_tok);

        /* 10e. POST /count_tokens */
        const char *body_count =
            "{\"input\":\"Hello world\"}";
        snprintf(req, sizeof req,
                 "POST /count_tokens HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body_count), body_count);
        char *r_cnt = roundtrip_http(srv, req);
        CHECK(r_cnt != NULL);
        CHECK(strstr(r_cnt, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r_cnt, "\"count\":") != NULL);
        CHECK(strstr(r_cnt, "\"input_tokens\":") != NULL);
        free(r_cnt);
    }

    /* 11. cfg.mtp = 1 graceful fallback on synthetic model without MTP */
    {
        xellm_serve_cfg mtp_cfg = cfg;
        mtp_cfg.mtp = 1;
        mtp_cfg.mtp_explicit = 0;
        mtp_cfg.mtp_draft = 0;
        mtp_cfg.mtp_p_min = -1.0f;
        xellm_server *srv_mtp = xellm_server_new(e, &m, tk, 256, &mtp_cfg);
        CHECK(srv_mtp != NULL);

        const char *body =
            "{\"model\":\"test-serve\",\"max_tokens\":2,\"temperature\":0,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}";
        char req[1024];
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(body), body);
        char *r_mtp = roundtrip_http(srv_mtp, req);
        CHECK(r_mtp != NULL);
        CHECK(strstr(r_mtp, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r_mtp, "\"completion_tokens\":2") != NULL);
        free(r_mtp);

        const char *sbody =
            "{\"model\":\"test-serve\",\"max_tokens\":2,\"temperature\":0,\"stream\":true,"
            "\"stream_options\":{\"include_usage\":true},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}";
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(sbody), sbody);
        char *r_smtp = roundtrip_http(srv_mtp, req);
        CHECK(r_smtp != NULL);
        CHECK(strstr(r_smtp, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r_smtp, "\"completion_tokens\":2") != NULL);
        CHECK(strstr(r_smtp, "data: [DONE]") != NULL);
        free(r_smtp);

        xellm_server_free(srv_mtp);
    }

    /* 12. Qwen4 reasoning_effort prompt formatting (off | low | high | xhigh) */
    {
        static const struct {
            const char *effort;
            const char *sys_marker;
            const char *suffix;
            int         expect_in_think;
        } q4_cases[] = {
            { "off",   "Reasoning effort is set to off.",   "<|im_start|>assistant\n<think></think>", 0 },
            { "low",   "Reasoning effort is set to low.",   "<|im_start|>assistant\n<think>",         1 },
            { "high",  "Reasoning effort is set to high.",  "<|im_start|>assistant\n<think>",         1 },
            { "xhigh", "Reasoning effort is set to xhigh.", "<|im_start|>assistant\n<think>",         1 },
        };
        for (size_t i = 0; i < sizeof(q4_cases) / sizeof(q4_cases[0]); i++) {
            char jstr[256];
            snprintf(jstr, sizeof jstr,
                     "{\"reasoning_effort\":\"%s\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
                     q4_cases[i].effort);
            json_val *root = json_parse(jstr, strlen(jstr));
            CHECK(root != NULL && root->type == json_type_object);
            const json_val *msgs = NULL;
            for (struct json_object_element_s *el = ((struct json_object_s *)root->payload)->start; el; el = el->next) {
                if (el->name && !strcmp(el->name->string, "messages")) { msgs = el->value; break; }
            }
            CHECK(msgs != NULL);
            sbuf p;
            sbuf_init(&p);
            int gen_in_think = -1;
            CHECK(build_chatml_prompt_ex(NULL, XELLM_CHAT_QWEN4, root, msgs, 1, &p, NULL, NULL, &gen_in_think) == 0);
            CHECK(gen_in_think == q4_cases[i].expect_in_think);
            CHECK(strstr(p.data, q4_cases[i].sys_marker) != NULL);
            size_t sfx_len = strlen(q4_cases[i].suffix);
            CHECK(p.len >= sfx_len && strcmp(p.data + p.len - sfx_len, q4_cases[i].suffix) == 0);
            sbuf_free(&p);
            free(root);
        }
    }

    /* 13. CORS headers include PATCH, X-Xellm-Events, X-Xellm-Session */
    {
        char *r = roundtrip_http(srv, "OPTIONS /v1/xellm/session HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 204 No Content") != NULL);
        CHECK(strstr(r, "PATCH") != NULL);
        CHECK(strstr(r, "X-Xellm-Events") != NULL);
        CHECK(strstr(r, "X-Xellm-Session") != NULL);
        free(r);
    }

    /* 14. Session endpoints on real engine: GET, PATCH, POST, undo, reset */
    {
        char *r = roundtrip_http(srv, "GET /v1/xellm/session HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "\"session_id\":\"default\"") != NULL);
        CHECK(strstr(r, "\"memory\":{\"ram_total_bytes\":") != NULL);
        CHECK(strstr(r, "\"backend\":{\"kernel\":") != NULL);
        CHECK(strstr(r, "\"flags\":{\"spec\":") != NULL);
        free(r);

        /* PATCH runtime knobs */
        const char *pbody = "{\"spec\":true,\"think\":true,\"reasoning_budget\":256,\"raw\":true,\"display_spec\":true,\"temperature\":0.7}";
        char req[512];
        snprintf(req, sizeof req,
                 "PATCH /v1/xellm/session HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(pbody), pbody);
        r = roundtrip_http(srv, req);
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "\"spec\":true") != NULL);
        CHECK(strstr(r, "\"ngram\":true") != NULL);
        CHECK(strstr(r, "\"reasoning_budget\":256") != NULL);
        CHECK(strstr(r, "\"raw\":true") != NULL);
        CHECK(strstr(r, "\"display_spec\":true") != NULL);
        CHECK(strstr(r, "\"temperature\":0.7") != NULL);
        free(r);

        /* Reset & undo on real engine */
        r = roundtrip_http(srv, "POST /v1/xellm/session/reset HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "\"pos\":0") != NULL);
        free(r);

        /* Undo when empty -> 400 */
        r = roundtrip_http(srv, "POST /v1/xellm/session/undo HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 400 Bad Request") != NULL);
        free(r);

        /* Run one completion turn (pushes undo checkpoint at pos 0), then undo back to 0 */
        const char *cbody = "{\"prompt\":\"Hello world\",\"max_tokens\":2,\"temperature\":0}";
        snprintf(req, sizeof req,
                 "POST /v1/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(cbody), cbody);
        r = roundtrip_http(srv, req);
        CHECK(r != NULL && strstr(r, "HTTP/1.1 200 OK") != NULL);
        free(r);

        r = roundtrip_http(srv, "POST /v1/xellm/session/undo HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "\"pos\":0") != NULL);
        free(r);

        /* Create/select named session via POST /v1/xellm/session */
        const char *sbody = "{\"session_id\":\"agent-42\"}";
        snprintf(req, sizeof req,
                 "POST /v1/xellm/session HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(sbody), sbody);
        r = roundtrip_http(srv, req);
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "\"session_id\":\"agent-42\"") != NULL);
        free(r);
    }

    /* 15. 2-thread E2E socket test with mock backend over TCP + Unix socket:
     *     concurrent control endpoints, steer (202), busy conflict (409), and cancel */
    {
        const char *sock_path = "build/test-serve-e2e.sock";
        mock_backend_ctx mc;
        memset(&mc, 0, sizeof mc);
        pthread_mutex_init(&mc.mu, NULL);
        pthread_cond_init(&mc.cv, NULL);

        xellm_serve_backend mb = {
            .get_info = mock_get_info,
            .reset    = mock_reset,
            .undo     = mock_undo,
            .complete = mock_complete,
        };
        xellm_serve_cfg mcfg = cfg;
        mcfg.host = "127.0.0.1";
        mcfg.port = 0; /* ephemeral TCP port */
        mcfg.unix_socket = sock_path;
        mcfg.model_name = "mock-model";

        xellm_server *msrv = xellm_server_new_with_backend(&mb, &mc, 1024, &mcfg);
        CHECK(msrv != NULL);

        pthread_t srv_tid;
        CHECK(pthread_create(&srv_tid, NULL, run_server_thread, msrv) == 0);
        int port = xellm_server_wait_ready(msrv, 2000);
        CHECK(port > 0);

        /* Start active streaming completion on TCP */
        pthread_t cli_tid;
        CHECK(pthread_create(&cli_tid, NULL, stream_client_thread, &port) == 0);

        /* Wait for mock worker to enter completion */
        pthread_mutex_lock(&mc.mu);
        while (!mc.started) pthread_cond_wait(&mc.cv, &mc.mu);
        pthread_mutex_unlock(&mc.mu);

        /* While inference is busy: GET /health via Unix socket responds immediately with busy:true */
        int ufd = connect_unix(sock_path);
        CHECK(ufd >= 0);
        char *hr = socket_http_req(ufd, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        close(ufd);
        CHECK(hr != NULL);
        CHECK(strstr(hr, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(hr, "\"busy\":true") != NULL);
        free(hr);

        /* While busy: POST /v1/xellm/session/reset returns 409 Conflict immediately */
        int tfd = connect_tcp(port);
        CHECK(tfd >= 0);
        char *rr = socket_http_req(tfd, "POST /v1/xellm/session/reset HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
        close(tfd);
        CHECK(rr != NULL);
        CHECK(strstr(rr, "HTTP/1.1 409 Conflict") != NULL);
        free(rr);

        /* While busy: POST /v1/xellm/steer returns 202 Accepted immediately */
        const char *st_body = "{\"text\":\"focus on tests\"}";
        char st_req[256];
        snprintf(st_req, sizeof st_req,
                 "POST /v1/xellm/steer HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(st_body), st_body);
        tfd = connect_tcp(port);
        CHECK(tfd >= 0);
        char *sr = socket_http_req(tfd, st_req);
        close(tfd);
        CHECK(sr != NULL);
        CHECK(strstr(sr, "HTTP/1.1 202 Accepted") != NULL);
        CHECK(strstr(sr, "\"queued\":1") != NULL);
        free(sr);

        /* Give worker a brief tick to pop steer, then cancel */
        usleep(30000);
        tfd = connect_tcp(port);
        CHECK(tfd >= 0);
        char *cr = socket_http_req(tfd, "POST /v1/xellm/cancel HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
        close(tfd);
        CHECK(cr != NULL);
        CHECK(strstr(cr, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(cr, "\"cancelled\":true") != NULL);
        CHECK(strstr(cr, "\"was_busy\":true") != NULL);
        free(cr);

        void *stream_res = NULL;
        pthread_join(cli_tid, &stream_res);
        char *sresp = (char *)stream_res;
        CHECK(sresp != NULL);
        CHECK(strstr(sresp, "\"finish_reason\":\"cancelled\"") != NULL);
        CHECK(strstr(sresp, "data: [DONE]") != NULL);
        free(sresp);

        CHECK(mc.saw_events == 1);
        CHECK(strcmp(mc.saw_session, "my-sess") == 0);
        CHECK(strcmp(mc.saw_steer, "focus on tests") == 0);

        xellm_server_request_stop(msrv);
        pthread_join(srv_tid, NULL);
        xellm_server_free(msrv);
        pthread_cond_destroy(&mc.cv);
        pthread_mutex_destroy(&mc.mu);
    }

    /* 16. Opt-in SSE telemetry (X-Xellm-Events: 1 & JSON xellm_events: true),
     *     standard OpenAI SSE purity when off, mid-turn steering on real engine,
     *     raw mode, and wire-format helpers */
    {
        /* 16a. Standard OpenAI SSE (no X-Xellm-Events) MUST NOT contain xellm.* events */
        const char *std_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":3,\"temperature\":0,\"stream\":true}";
        char req[1024];
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(std_body), std_body);
        char *r = roundtrip_http(srv, req);
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "event: xellm.") == NULL);
        CHECK(strstr(r, "data: [DONE]") != NULL);
        free(r);

        /* 16b. Opt-in via X-Xellm-Events: 1 emits xellm.progress (phase:pp, reason:prompt) and xellm.stats */
        /* First reset session so prefill actually runs */
        r = roundtrip_http(srv, "POST /v1/xellm/session/reset HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
        free(r);
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "X-Xellm-Events: 1\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(std_body), std_body);
        r = roundtrip_http(srv, req);
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "event: xellm.progress\n") != NULL);
        CHECK(strstr(r, "\"phase\":\"pp\",\"reason\":\"prompt\"") != NULL);
        CHECK(strstr(r, "event: xellm.stats\n") != NULL);
        CHECK(strstr(r, "\"pp_tok\":") != NULL);
        CHECK(strstr(r, "\"tg_tok\":") != NULL);
        CHECK(strstr(r, "\"ctx_max\":256") != NULL);
        CHECK(strstr(r, "data: [DONE]") != NULL);
        free(r);

        /* 16c. Opt-in via JSON "xellm_events": true + mid-turn steering on real engine */
        r = roundtrip_http(srv, "POST /v1/xellm/session/reset HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
        free(r);
        /* Disable think so steering fires immediately on first token */
        const char *patch_no_think = "{\"think\":false,\"raw\":false}";
        snprintf(req, sizeof req,
                 "PATCH /v1/xellm/session HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(patch_no_think), patch_no_think);
        r = roundtrip_http(srv, req);
        free(r);

        /* Enqueue steering note before starting turn */
        const char *steer_body = "{\"text\":\"keep it short\"}";
        snprintf(req, sizeof req,
                 "POST /v1/xellm/steer HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(steer_body), steer_body);
        r = roundtrip_http(srv, req);
        CHECK(r != NULL && strstr(r, "HTTP/1.1 202 Accepted") != NULL);
        free(r);

        const char *ev_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":4,\"temperature\":0,\"stream\":true,\"xellm_events\":true}";
        snprintf(req, sizeof req,
                 "POST /v1/chat/completions HTTP/1.1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 strlen(ev_body), ev_body);
        r = roundtrip_http(srv, req);
        CHECK(r != NULL);
        CHECK(strstr(r, "HTTP/1.1 200 OK") != NULL);
        CHECK(strstr(r, "\"phase\":\"pp\",\"reason\":\"prompt\"") != NULL);
        CHECK(strstr(r, "\"phase\":\"pp\",\"reason\":\"steer\"") != NULL);
        CHECK(strstr(r, "event: xellm.steered\n") != NULL);
        CHECK(strstr(r, "\"text\":\"keep it short\"") != NULL);
        CHECK(strstr(r, "event: xellm.stats\n") != NULL);
        CHECK(strstr(r, "data: [DONE]") != NULL);
        free(r);

        /* 16d. Direct wire-format check of all 5 telemetry SSE helper functions */
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        CHECK(xellm_serve_send_progress_warmup(sv[0], 8192, 16384) == 0);
        CHECK(xellm_serve_send_progress_vis(sv[0], 0, 1450, 590, 512, 224, 16, 7, 112, 12, 24, 180) == 0);
        xellm_serve_pp_img_info ii = { .index = 0, .grid_w = 16, .grid_h = 7, .tiles_done = 96, .tiles_total = 112 };
        CHECK(xellm_serve_send_progress_pp(sv[0], "prompt", 128, 512, 410.2, &ii) == 0);
        CHECK(xellm_serve_send_progress_pp(sv[0], "steer", 8, 8, 250.0, NULL) == 0);
        CHECK(xellm_serve_send_steered(sv[0], "be concise", 5) == 0);
        xellm_serve_turn_stats st = {
            .pp_tok = 512, .pp_tps = 410.2, .tg_tok = 40, .tg_tps = 28.5,
            .ngram_acc = 4, .ngram_att = 8, .mtp_acc = 10, .mtp_att = 16,
            .dspark_acc = 2, .dspark_att = 4, .ctx_used = 552, .ctx_max = 4096
        };
        CHECK(xellm_serve_send_stats(sv[0], &st) == 0);
        shutdown(sv[0], SHUT_WR);
        char wbuf[4096];
        size_t wlen = 0;
        for (;;) {
            ssize_t nr = read(sv[1], wbuf + wlen, sizeof(wbuf) - 1 - wlen);
            if (nr <= 0) break;
            wlen += (size_t)nr;
        }
        wbuf[wlen] = '\0';
        close(sv[0]);
        close(sv[1]);

        CHECK(strstr(wbuf, "event: xellm.progress\ndata: {\"phase\":\"warmup\",\"done_mb\":8192,\"total_mb\":16384}\n\n") != NULL);
        CHECK(strstr(wbuf, "\"phase\":\"vis\",\"image_index\":0,\"orig_w\":1450,\"orig_h\":590,\"scaled_w\":512,\"scaled_h\":224,\"grid_w\":16,\"grid_h\":7,\"tokens\":112,\"layer\":12,\"layers\":24,\"elapsed_ms\":180") != NULL);
        CHECK(strstr(wbuf, "\"phase\":\"pp\",\"reason\":\"prompt\",\"done\":128,\"total\":512,\"tok_s\":410.2,\"image\":{\"index\":0,\"grid_w\":16,\"grid_h\":7,\"tiles_done\":96,\"tiles_total\":112}") != NULL);
        CHECK(strstr(wbuf, "\"phase\":\"pp\",\"reason\":\"steer\",\"done\":8,\"total\":8,\"tok_s\":250.0}\n\n") != NULL);
        CHECK(strstr(wbuf, "event: xellm.steered\ndata: {\"text\":\"be concise\",\"tokens\":5}\n\n") != NULL);
        CHECK(strstr(wbuf, "event: xellm.stats\ndata: {\"pp_tok\":512,\"pp_tps\":410.20,\"tg_tok\":40,\"tg_tps\":28.50,\"ngram_acc\":4,\"ngram_att\":8,\"mtp_acc\":10,\"mtp_att\":16,\"dspark_acc\":2,\"dspark_att\":4,\"ctx_used\":552,\"ctx_max\":4096}\n\n") != NULL);
    }

    xellm_server_free(srv);
    xellm_engine_free(e);
    xellm_tok_free(tk);
    gguf_close(&tg);
    xellm_model_close(&m);
    DONE("test_serve");
}
