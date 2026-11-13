/* GGUF reader: round trip with the synthetic writer, then hostile inputs (truncation, bit flips,
 * crafted headers). The reader must reject or tolerate them without crashing (run under ASan). */
#include "../src/gguf.h"
#include "../src/model.h"
#include "../src/synth.h"
#include "check.h"
#include <string.h>
#include <sys/stat.h>

static uint8_t *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(*n); if (fread(b, 1, *n, f) != *n) { free(b); b = NULL; }
    fclose(f); return b;
}
static void spit(const char *p, const uint8_t *b, size_t n) { FILE *f = fopen(p, "wb"); fwrite(b, 1, n, f); fclose(f); }

static int try_open(const char *path) {
    gguf_file g; char err[256];
    int rc = gguf_open(&g, path, err, sizeof err);
    if (!rc) gguf_close(&g);
    return rc;
}

static void test_gguf_kv_extras(const char *path) {
    uint8_t buf[512];
    memset(buf, 0, sizeof buf);
    size_t p = 0;
    memcpy(buf + p, "GGUF", 4); p += 4;
    uint32_t v = 3; uint64_t nt = 0, nkv = 2;
    memcpy(buf + p, &v, 4); p += 4;
    memcpy(buf + p, &nt, 8); p += 8;
    memcpy(buf + p, &nkv, 8); p += 8;
    /* KV 0: bool flag = 1 */
    const char *k0 = "test.flag"; uint64_t kl0 = 9; uint32_t t0 = GV_BOOL; uint8_t b0 = 1;
    memcpy(buf + p, &kl0, 8); p += 8; memcpy(buf + p, k0, kl0); p += kl0;
    memcpy(buf + p, &t0, 4); p += 4; buf[p++] = b0;
    /* KV 1: i32 array [1, 0, 1, 2] */
    const char *k1 = "test.arr"; uint64_t kl1 = 8; uint32_t t1 = GV_ARR, at1 = GV_I32; uint64_t an1 = 4;
    int32_t vals[4] = { 1, 0, 1, 2 };
    memcpy(buf + p, &kl1, 8); p += 8; memcpy(buf + p, k1, kl1); p += kl1;
    memcpy(buf + p, &t1, 4); p += 4; memcpy(buf + p, &at1, 4); p += 4; memcpy(buf + p, &an1, 8); p += 8;
    memcpy(buf + p, vals, sizeof vals); p += sizeof vals;
    p = (p + 31) & ~(size_t)31;
    spit(path, buf, p);

    gguf_file g; char err[256];
    CHECK_MSG(gguf_open(&g, path, err, sizeof err) == 0, "%s", err);
    int flag = 0;
    CHECK(gguf_get_bool(&g, "test.flag", &flag) && flag == 1);
    CHECK(!gguf_get_bool(&g, "test.arr", &flag));
    int32_t out[4] = { 0 };
    CHECK(gguf_get_i32_arr(&g, "test.arr", out, 4) == 4);
    CHECK(out[0] == 1 && out[1] == 0 && out[2] == 1 && out[3] == 2);
    CHECK(gguf_get_i32_arr(&g, "test.flag", out, 4) == -1);
    CHECK(gguf_row_bytes(GT_Q4_1, 64) == 40);
    CHECK(gguf_row_bytes(GT_Q5_K, 256) == 176);
    CHECK(gguf_row_bytes(GT_BF16, 32) == 64);
    gguf_close(&g);
}

int main(void) {
    mkdir("build", 0777);
    const char *good = "build/test-gguf-good.gguf", *bad = "build/test-gguf-bad.gguf";
    synth_spec sp = synth_spec_tiny(); char err[256];
    CHECK(synth_write(good, &sp, err, sizeof err) == 0);

    gguf_file g;
    CHECK_MSG(gguf_open(&g, good, err, sizeof err) == 0, "%s", err);
    CHECK(g.version == 3 && g.n_tensors > 40 && g.n_kv == 5);
    char arch[32]; float eps; uint32_t win;
    CHECK(gguf_get_str(&g, "general.architecture", arch, sizeof arch) && !strcmp(arch, "lfm3"));
    CHECK(gguf_get_f32(&g, "lfm3.attention.layer_norm_rms_epsilon", &eps) && eps == 1e-5f);
    CHECK(gguf_get_u32(&g, "lfm3.attention.sliding_window", &win) && win == 256);
    CHECK(!gguf_get_u32(&g, "no.such.key", &win));
    const gguf_kv *toks = gguf_find_kv(&g, "tokenizer.ggml.tokens");
    CHECK(toks && toks->type == GV_ARR && toks->arr_n == 100 && toks->arr_type == GV_STR);
    const gguf_tensor *te = gguf_find_tensor(&g, "token_embd.weight");
    CHECK(te && te->type == GT_Q6_K && te->ne[0] == 256 && te->ne[1] == 512 && te->nbytes == 512 * 210);
    CHECK(((uintptr_t)te->data - (uintptr_t)g.map - g.data_off) % 32 == 0);
    const gguf_tensor *cv = gguf_find_tensor(&g, "blk.0.shortconv.conv.weight");
    CHECK(cv && cv->type == GT_F32 && cv->ne[0] == 7 && cv->ne[1] == 256);
    gguf_close(&g);

    lfm_model m;
    CHECK_MSG(lfm_model_open(&m, good, err, sizeof err) == 0, "%s", err);
    CHECK(m.cfg.n_layer == 6 && m.cfg.n_embd == 256 && m.cfg.eps_from_meta && m.cfg.base_from_meta);
    CHECK(m.layer[0].in_proj.w && m.layer[2].q.w && m.layer[2].gate.out == 4 && m.embd && m.rope_freqs);
    lfm_model_close(&m);

    size_t n; uint8_t *buf = slurp(good, &n);
    CHECK(buf != NULL);
    if (!buf) DONE("test_gguf");

    /* every truncation must be rejected: sample the header densely and the data section sparsely */
    int accepted = 0, tried = 0;
    for (size_t cut = 0; cut < n; cut += (cut < 6000 ? 7 : n / 40 + 1)) {
        spit(bad, buf, cut); tried++;
        if (try_open(bad) == 0) accepted++;
    }
    CHECK_MSG(accepted == 0, "%d of %d truncations accepted", accepted, tried);
    spit(bad, buf, n - 1); CHECK(try_open(bad) != 0);
    spit(bad, buf, n); CHECK(try_open(bad) == 0);

    /* crafted headers */
    uint8_t *m2 = malloc(n);
    memcpy(m2, buf, n); memcpy(m2, "GGUX", 4); spit(bad, m2, n); CHECK(try_open(bad) != 0);          /* magic */
    memcpy(m2, buf, n); m2[4] = 2; spit(bad, m2, n); CHECK(try_open(bad) != 0);                       /* version */
    memcpy(m2, buf, n); memset(m2 + 8, 0xFF, 8); spit(bad, m2, n); CHECK(try_open(bad) != 0);         /* n_tensors huge */
    memcpy(m2, buf, n); memset(m2 + 16, 0xFF, 8); spit(bad, m2, n); CHECK(try_open(bad) != 0);        /* n_kv huge */
    memcpy(m2, buf, n); memset(m2 + 24, 0xFF, 8); spit(bad, m2, n); CHECK(try_open(bad) != 0);        /* key length huge */

    /* random single/multi-byte corruption of the header region: must never crash */
    uint64_t r = 0x9e3779b97f4a7c15ull; int ok = 0, rej = 0;
    for (int i = 0; i < 600; i++) {
        memcpy(m2, buf, n);
        int flips = 1 + i % 4;
        for (int k = 0; k < flips; k++) {
            r ^= r << 13; r ^= r >> 7; r ^= r << 17;
            m2[r % 4096] ^= (uint8_t)(1u << ((r >> 20) % 8));
        }
        spit(bad, m2, n);
        if (try_open(bad)) rej++; else ok++;
    }
    printf("corruption sweep: %d accepted, %d rejected (no crash)\n", ok, rej);
    CHECK(rej > 100);

    free(m2); free(buf);
    test_gguf_kv_extras(bad);
    remove(good); remove(bad);
    DONE("test_gguf");
}
