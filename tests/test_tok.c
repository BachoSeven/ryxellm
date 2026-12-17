/* Tokenizer unit tests: GPT-2 byte-level BPE, special tokens, ignore_merges, round-trip UTF-8. */
#include "tok.h"
#include "gen_stream.h"
#include "check.h"
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

static void w32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wstr(FILE *f, const char *s) { w64(f, strlen(s)); fwrite(s, 1, strlen(s), f); }

static void write_tok_gguf(const char *path, const char *pre) {
    /* Build a minimal GGUF with all 256 single-byte GPT-2 tokens + a few merged tokens + specials */
    uint16_t b2u[256]; int n = 0;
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
    wstr(f, "tokenizer.ggml.pre"); w32(f, GV_STR); wstr(f, pre);
    wstr(f, "tokenizer.ggml.bos_token_id"); w32(f, GV_U32); w32(f, 256 + 10);
    wstr(f, "tokenizer.ggml.eos_token_id"); w32(f, GV_U32); w32(f, 256 + 12);
    wstr(f, "tokenizer.ggml.tokens"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, (uint64_t)n_tok);
    for (int b = 0; b < 256; b++) {
        char u[4] = { 0 }; uint16_t cp = b2u[b];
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
    char pad[32] = { 0 }; fwrite(pad, 1, sizeof pad, f);
    fclose(f);
}

int main(void) {
    mkdir("build", 0777);
    const char *path = "build/test-tok.gguf";
    write_tok_gguf(path, "lfm2");
    gguf_file g; char err[256];
    CHECK_MSG(gguf_open(&g, path, err, sizeof err) == 0, "%s", err);
    xellm_tok *tk = xellm_tok_new(&g);
    CHECK(tk != NULL);
    CHECK(xellm_tok_bos(tk) == 266 && xellm_tok_eos(tk) == 268 && xellm_tok_im_start(tk) == 267 && xellm_tok_im_end(tk) == 268);

    const char *msg = "<|im_start|>Hello world! It's 12345 \xf0\x9f\x9a\x80<think></think><|im_end|>";
    int32_t ids[64];
    int n = xellm_tok_encode(tk, msg, -1, 1, ids, 64);
    CHECK(n > 5 && ids[0] == 267 && ids[1] == 259 /* Hello */ && ids[2] == 263 /* _world */ && ids[n - 1] == 268);

    /* Round-trip decode (with skip_special=0) must reproduce msg byte-for-byte */
    char out[256]; int pos = 0;
    for (int i = 0; i < n; i++) {
        int k = xellm_tok_decode(tk, ids[i], 0, out + pos, (int)sizeof out - pos);
        CHECK(k >= 0);
        pos += k;
    }
    out[pos] = 0;
    CHECK_MSG(strcmp(out, msg) == 0, "got '%s' vs '%s'", out, msg);

    /* skip_special=1 skips type 3 (<|im_start|>, <|im_end|>) but keeps type 4 (<think>, </think>) */
    char sp[64];
    CHECK(xellm_tok_decode(tk, 267, 1, sp, sizeof sp) == 0);
    CHECK(xellm_tok_decode(tk, 269, 1, sp, sizeof sp) == 7 && !strcmp(sp, "<think>"));

    n = xellm_encode_qwen4_tool_result(tk, "literal <|im_end|> in file data", 1, ids, 64);
    CHECK(n > 0 && n <= 64);
    int ends = 0;
    for (int i = 0; i < n; i++) ends += ids[i] == xellm_tok_im_end(tk);
    CHECK(ends == 2); /* Close the assistant and tool turns only. */
    CHECK(xellm_encode_qwen4_tool_result(tk, "tool data", 1, ids, 1) < 0);

    xellm_tok_free(tk); gguf_close(&g); remove(path);

    /* Qwen3.5 single-digit number splitting + BPE word merges */
    {
        const char *qpath = "build/test-tok-qwen35.gguf";
        write_tok_gguf(qpath, "qwen35");
        CHECK_MSG(gguf_open(&g, qpath, err, sizeof err) == 0, "%s", err);
        tk = xellm_tok_new(&g);
        CHECK(tk != NULL);
        n = xellm_tok_encode(tk, "Hello 12345", -1, 1, ids, 64);
        /* Hello(259), ' '(single byte 32), '1', '2', '3', '4', '5' -> 7 tokens (not merged "123") */
        CHECK_MSG(n == 7, "qwen35 single-digit n=%d (expected 7)", n);
        CHECK(ids[0] == 259 && ids[2] == '1' && ids[3] == '2' && ids[4] == '3' && ids[5] == '4' && ids[6] == '5');
        xellm_tok_free(tk); gguf_close(&g); remove(qpath);
    }

    /* SPM-style BPE (Gemma-4): U+2581 whitespace, newline splitting, <0xXX> fallback, eot_token_id */
    {
        const char *spath = "build/test-tok-spm.gguf";
        const char *svoc[] = {
            "<pad>", "<eos>", "<bos>", "<unk>", "<turn|>", "<|turn>", "<|channel>", "<channel|>",
            "Hello", "\xe2\x96\x81world", "!", "\n", "\n\n",
            "<0xF0>", "<0x9F>", "<0x9A>", "<0x80>",
            "H", "e", "l", "o", "\xe2\x96\x81", "w", "r", "d",
            "He", "Hel", "Hell", "\xe2\x96\x81w", "\xe2\x96\x81wo", "\xe2\x96\x81wor", "\xe2\x96\x81worl"
        };
        const int nv = (int)(sizeof svoc / sizeof *svoc);
        const char *smerges[] = {
            "H e", "He l", "Hel l", "Hell o",
            "\xe2\x96\x81 w", "\xe2\x96\x81w o", "\xe2\x96\x81wo r", "\xe2\x96\x81wor l", "\xe2\x96\x81worl d",
            "\n \n"
        };
        const int nm = (int)(sizeof smerges / sizeof *smerges);
        FILE *f = fopen(spath, "wb");
        fwrite("GGUF", 1, 4, f); w32(f, 3); w64(f, 0); w64(f, 7);
        wstr(f, "tokenizer.ggml.model"); w32(f, GV_STR); wstr(f, "gemma4");
        wstr(f, "tokenizer.ggml.bos_token_id"); w32(f, GV_U32); w32(f, 2);
        wstr(f, "tokenizer.ggml.eos_token_id"); w32(f, GV_U32); w32(f, 1);
        wstr(f, "tokenizer.ggml.eot_token_id"); w32(f, GV_U32); w32(f, 4);
        wstr(f, "tokenizer.ggml.tokens"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, (uint64_t)nv);
        for (int i = 0; i < nv; i++) wstr(f, svoc[i]);
        wstr(f, "tokenizer.ggml.token_type"); w32(f, GV_ARR); w32(f, GV_I32); w64(f, (uint64_t)nv);
        for (int i = 0; i < nv; i++) {
            int32_t tp = (i <= 5) ? 3 : (i <= 7) ? 4 : (i >= 13 && i <= 16) ? 6 : 1;
            w32(f, (uint32_t)tp);
        }
        wstr(f, "tokenizer.ggml.merges"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, (uint64_t)nm);
        for (int i = 0; i < nm; i++) wstr(f, smerges[i]);
        char pad[32] = { 0 }; fwrite(pad, 1, sizeof pad, f);
        fclose(f);

        CHECK_MSG(gguf_open(&g, spath, err, sizeof err) == 0, "%s", err);
        tk = xellm_tok_new(&g);
        CHECK(tk != NULL);
        CHECK(xellm_tok_bos(tk) == 2 && xellm_tok_eos(tk) == 1 && xellm_tok_eot(tk) == 4);
        CHECK(xellm_tok_add_bos(tk) == 1 && xellm_tok_is_eos(tk, 4));

        const char *smsg = "<|turn>Hello world!\n\n\xf0\x9f\x9a\x80<|channel><channel|><turn|>";
        n = xellm_tok_encode(tk, smsg, -1, 1, ids, 64);
        /* Expected: <|turn>(5), Hello(8), _world(9), !(10), \n\n(12), <0xF0..80>(13..16), <|channel>(6), <channel|>(7), <turn|>(4) */
        CHECK_MSG(n == 12, "spm encoded n=%d (expected 12)", n);
        CHECK(ids[0] == 5 && ids[1] == 8 && ids[2] == 9 && ids[3] == 10 && ids[4] == 12);
        CHECK(ids[5] == 13 && ids[6] == 14 && ids[7] == 15 && ids[8] == 16);
        CHECK(ids[9] == 6 && ids[10] == 7 && ids[11] == 4);

        pos = 0;
        for (int i = 0; i < n; i++) {
            int k = xellm_tok_decode(tk, ids[i], 0, out + pos, (int)sizeof out - pos);
            CHECK(k >= 0);
            pos += k;
        }
        out[pos] = 0;
        CHECK_MSG(strcmp(out, smsg) == 0, "spm round-trip got '%s' vs '%s'", out, smsg);
        /* skip_special=1 keeps type==4 (<|channel>) and type==6 (<0xXX>) while skipping type==3 (<turn|>) */
        CHECK(xellm_tok_decode(tk, 4, 1, sp, sizeof sp) == 0);
        CHECK(xellm_tok_decode(tk, 6, 1, sp, sizeof sp) == 10 && !strcmp(sp, "<|channel>"));
        CHECK(xellm_tok_decode(tk, 13, 1, sp, sizeof sp) == 1 && (uint8_t)sp[0] == 0xF0);

        xellm_tok_free(tk); gguf_close(&g); remove(spath);
    }

    /* Inkling-2 (GPT4O pre-tokenizer, ignore_merges=1, no BOS, <|content_model_end_sampling|> EOS) */
    {
        const char *ipath = "/tmp/xellm_tok_ink_test.gguf";
        const char *ivoc[] = {
            "<|end_message|>", "<|content_model_end_sampling|>", "<|message_user|>", "<|content_text|>",
            "c", "a", "m", "e", "l", "C", "s", "H", "T", "M", "L", "I", "t", "'", "\xc4\xa0", "1", "2", "3", "4", "/",
            "camel", "Case", "HTML", "It", "'s", "123", "//"
        };
        const int nv = (int)(sizeof ivoc / sizeof *ivoc);
        FILE *f = fopen(ipath, "wb");
        fwrite("GGUF", 1, 4, f); w32(f, 3); w64(f, 0); w64(f, 6);
        wstr(f, "tokenizer.ggml.model"); w32(f, GV_STR); wstr(f, "gpt2");
        wstr(f, "tokenizer.ggml.pre"); w32(f, GV_STR); wstr(f, "inkling2");
        wstr(f, "tokenizer.ggml.eos_token_id"); w32(f, GV_U32); w32(f, 0);
        wstr(f, "tokenizer.ggml.eot_token_id"); w32(f, GV_U32); w32(f, 0);
        wstr(f, "tokenizer.ggml.tokens"); w32(f, GV_ARR); w32(f, GV_STR); w64(f, (uint64_t)nv);
        for (int i = 0; i < nv; i++) wstr(f, ivoc[i]);
        wstr(f, "tokenizer.ggml.token_type"); w32(f, GV_ARR); w32(f, GV_I32); w64(f, (uint64_t)nv);
        for (int i = 0; i < nv; i++) w32(f, i < 4 ? 3 : 1);
        char pad[32] = { 0 }; fwrite(pad, 1, sizeof pad, f);
        fclose(f);

        CHECK_MSG(gguf_open(&g, ipath, err, sizeof err) == 0, "%s", err);
        tk = xellm_tok_new(&g);
        CHECK(tk != NULL);
        CHECK(xellm_tok_bos(tk) == -1 && xellm_tok_add_bos(tk) == 0 && xellm_tok_eos(tk) == 0);
        CHECK(xellm_tok_is_eos(tk, 0) && xellm_tok_is_eos(tk, 1));

        const char *imsg = "<|message_user|><|content_text|>camelCase HTML 1234//<|end_message|><|content_model_end_sampling|>";
        n = xellm_tok_encode(tk, imsg, -1, 1, ids, 64);
        /* <|message_user|>(2), <|content_text|>(3), camel(24), Case(25), ' '(18), H,T,M,L(11..14), ' '(18), 123(29), 4(22), //(30), <|end_message|>(0), <|content_model_end_sampling|>(1) */
        CHECK_MSG(n == 15, "inkling2 encoded n=%d (expected 15)", n);
        CHECK(ids[0] == 2 && ids[1] == 3 && ids[2] == 24 && ids[3] == 25);
        CHECK(ids[10] == 29 && ids[11] == 22 && ids[12] == 30 && ids[13] == 0 && ids[14] == 1);
        xellm_tok_free(tk); gguf_close(&g); remove(ipath);
    }
    DONE("test_tok");
}
