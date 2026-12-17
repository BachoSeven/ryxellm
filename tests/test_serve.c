/* Unit and integration tests for the OpenAI-compatible HTTP server (src/serve.c). */
#define _GNU_SOURCE
#include "serve.h"
#include "serve_openai.h"
#include "synth.h"
#include "check.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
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

    xellm_server_free(srv);
    xellm_engine_free(e);
    xellm_tok_free(tk);
    gguf_close(&tg);
    xellm_model_close(&m);
    DONE("test_serve");
}
