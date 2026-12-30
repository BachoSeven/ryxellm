/* GGUF reader: round trip with the synthetic writer, then hostile inputs (truncation, bit flips,
 * crafted headers). The reader must reject or tolerate them without crashing (run under ASan). */
#include "gguf.h"
#include "model.h"
#include "synth.h"
#include "check.h"
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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

static void put32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void put64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void putstr(FILE *f, const char *s) { put64(f, strlen(s)); fwrite(s, 1, strlen(s), f); }
static void had_key(FILE *f, const char *suffix, uint32_t type) {
    char key[96]; snprintf(key, sizeof key, "prism.hadamard.%s", suffix);
    putstr(f, key); put32(f, type);
}

/* Insert metadata in a multiple of GGUF's alignment, preserving tensor offsets. */
static void test_hadamard_metadata(const char *path, const uint8_t *base, size_t size) {
    const char *errors[] = { NULL, "version/block", "version/block", "Hadamard signs",
                            "Hadamard signs", "width array", "grouped GDN flag",
                            "missing PTQ1_0 transform", NULL };
    for (int mode = 0; mode < 9; mode++) {
        FILE *f = tmpfile(); CHECK(f != NULL); if (!f) return;
        had_key(f, "version", GV_U32); put32(f, mode == 1 ? 2 : 1);
        had_key(f, "block_size", GV_U32); put32(f, mode == 2 ? 96 : 128);
        had_key(f, "transform", GV_STR); putstr(f, "normalized-sylvester-walsh-hadamard");
        had_key(f, "axis", GV_STR); putstr(f, "input-last-dimension");
        had_key(f, "sign_mode", GV_STR); putstr(f, "explicit");
        had_key(f, "sign_widths", GV_ARR); put32(f, GV_I32); put64(f, mode == 5 ? 33 : 1);
        for (int i = 0; i < (mode == 5 ? 33 : 1); i++) put32(f, 256);
        had_key(f, "sign_values", GV_ARR); put32(f, GV_I32);
        int ns = mode == 3 ? 255 : mode == 4 ? 257 : 256;
        put64(f, mode == 8 ? UINT64_MAX : (uint64_t)ns);
        for (int i = 0; i < ns; i++) put32(f, i & 1 ? 1 : (uint32_t)-1);
        had_key(f, "gdn_v_grouped", mode == 6 ? GV_U32 : GV_BOOL);
        if (mode == 6) put32(f, 0); else fputc(0, f);
        had_key(f, "weight_names", GV_ARR); put32(f, GV_STR); put64(f, 1);
        putstr(f, "blk.0.shortconv.in_proj.weight");
        had_key(f, "inverse_weight_names", GV_ARR); put32(f, GV_STR); put64(f, 1);
        putstr(f, "token_embd.weight");
        putstr(f, "test.padding"); put32(f, GV_STR);
        size_t pad = (32 - ((size_t)ftell(f) + 8) % 32) % 32;
        put64(f, pad); for (size_t i = 0; i < pad; i++) fputc('x', f);
        size_t extra = (size_t)ftell(f);
        uint8_t *data = malloc(size + extra); CHECK(data != NULL);
        if (!data) { fclose(f); return; }
        memcpy(data, base, 24); rewind(f); CHECK(fread(data + 24, 1, extra, f) == extra); fclose(f);
        memcpy(data + 24 + extra, base + 24, size - 24);
        uint64_t count; memcpy(&count, data + 16, 8); count += 11; memcpy(data + 16, &count, 8);
        if (mode == 7) {
            const char *name = "blk.0.ffn_gate.weight"; size_t len = strlen(name); int found = 0;
            for (size_t i = 24 + extra; i + len + 24 < size + extra; i++) {
                if (!memcmp(data + i, name, len)) {
                    uint32_t dims; memcpy(&dims, data + i + len, 4);
                    CHECK(dims == 2);
                    uint32_t type = GT_PTQ1_0; memcpy(data + i + len + 4 + 8 * dims, &type, 4);
                    found = 1; break;
                }
            }
            CHECK(found);
        }
        spit(path, data, size + extra); free(data);
        char err[256] = ""; xellm_model m;
        int rc = xellm_model_open(&m, path, err, sizeof err);
        if (mode == 0) {
            CHECK_MSG(rc == 0, "valid Hadamard fixture: %s", err);
            if (!rc) { CHECK(m.had_block == 128 && m.embd_had_sign && m.layer[0].in_proj.had_sign); xellm_model_close(&m); }
        } else {
            CHECK_MSG(rc != 0, "malformed Hadamard mode %d accepted", mode);
            if (!rc) xellm_model_close(&m);
            if (errors[mode]) CHECK_MSG(strstr(err, errors[mode]) != NULL, "mode %d unexpected error: %s", mode, err);
        }
    }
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

static void write_grouped_gdn_bonsai_gguf(const char *path, uint32_t dt_rank) {
    enum { E = 256, FF = 256, V = 64, H = 4, KV = 2, D = 64, K = 4, S = 32, Hv = 8, Hk = 2, DI = Hv * S, CC = DI + 2 * Hk * S };
    struct { const char *name; int type; int64_t ne0, ne1; uint64_t off; size_t bytes; } T[27] = {
        { "token_embd.weight",             GT_Q4_0,   E, V,       0, 0 },
        { "output_norm.weight",            GT_F32,    E, 0,       0, 0 },
        { "blk.0.attn_norm.weight",        GT_F32,    E, 0,       0, 0 },
        { "blk.0.post_attention_norm.weight", GT_F32, E, 0,       0, 0 },
        { "blk.0.ffn_gate.weight",         GT_Q4_0,   E, FF,      0, 0 },
        { "blk.0.ffn_up.weight",           GT_Q4_0,   E, FF,      0, 0 },
        { "blk.0.ffn_down.weight",         GT_Q4_0,   FF, E,      0, 0 },
        { "blk.0.ssm_conv1d.weight",       GT_F32,    K, CC,      0, 0 },
        { "blk.0.ssm_alpha.weight",        GT_F32,    E, Hv,      0, 0 },
        { "blk.0.ssm_beta.weight",         GT_F32,    E, Hv,      0, 0 },
        { "blk.0.ssm_dt.bias",             GT_F32,    Hv, 0,      0, 0 },
        { "blk.0.ssm_a",                   GT_F32,    Hv, 0,      0, 0 },
        { "blk.0.ssm_norm.weight",         GT_F32,    S, 0,       0, 0 },
        { "blk.0.attn_qkv.weight",         GT_Q4_0,   E, CC,      0, 0 },
        { "blk.0.attn_gate.weight",        GT_Q4_0,   E, DI,      0, 0 },
        { "blk.0.ssm_out.weight",          GT_PTQ1_0, DI, E,      0, 0 },
        { "blk.1.attn_norm.weight",        GT_F32,    E, 0,       0, 0 },
        { "blk.1.post_attention_norm.weight", GT_F32, E, 0,       0, 0 },
        { "blk.1.ffn_gate.weight",         GT_Q4_0,   E, FF,      0, 0 },
        { "blk.1.ffn_up.weight",           GT_Q4_0,   E, FF,      0, 0 },
        { "blk.1.ffn_down.weight",         GT_Q4_0,   FF, E,      0, 0 },
        { "blk.1.attn_q.weight",           GT_Q4_0,   E, 2 * H * D, 0, 0 },
        { "blk.1.attn_k.weight",           GT_Q4_0,   E, KV * D,  0, 0 },
        { "blk.1.attn_v.weight",           GT_Q4_0,   E, KV * D,  0, 0 },
        { "blk.1.attn_output.weight",      GT_Q4_0,   H * D, E,   0, 0 },
        { "blk.1.attn_q_norm.weight",      GT_F32,    D, 0,       0, 0 },
        { "blk.1.attn_k_norm.weight",      GT_F32,    D, 0,       0, 0 },
    };
    const uint64_t nt = sizeof T / sizeof *T;
    uint64_t off = 0;
    for (uint64_t i = 0; i < nt; i++) {
        T[i].bytes = gguf_row_bytes(T[i].type, T[i].ne0) * (size_t)(T[i].ne1 ? T[i].ne1 : 1);
        T[i].off = off;
        off += (T[i].bytes + 31) & ~(uint64_t)31;
    }

    FILE *f = fopen(path, "wb");
    CHECK(f != NULL);
    if (!f) return;
    fwrite("GGUF", 1, 4, f); put32(f, 3); put64(f, nt); put64(f, 13);
    putstr(f, "general.architecture"); put32(f, GV_STR); putstr(f, "qwen35");
    putstr(f, "qwen35.ssm.group_count"); put32(f, GV_U32); put32(f, Hk);
    putstr(f, "qwen35.ssm.time_step_rank"); put32(f, GV_U32); put32(f, dt_rank);
    had_key(f, "version", GV_U32); put32(f, 1);
    had_key(f, "block_size", GV_U32); put32(f, 128);
    had_key(f, "transform", GV_STR); putstr(f, "normalized-sylvester-walsh-hadamard");
    had_key(f, "axis", GV_STR); putstr(f, "input-last-dimension");
    had_key(f, "sign_mode", GV_STR); putstr(f, "explicit");
    had_key(f, "sign_widths", GV_ARR); put32(f, GV_I32); put64(f, 1); put32(f, DI);
    had_key(f, "sign_values", GV_ARR); put32(f, GV_I32); put64(f, DI);
    for (int i = 0; i < DI; i++) put32(f, (i & 1) ? 1 : (uint32_t)-1);
    had_key(f, "gdn_v_grouped", GV_BOOL); fputc(1, f);
    had_key(f, "weight_names", GV_ARR); put32(f, GV_STR); put64(f, 1); putstr(f, "blk.0.ssm_out.weight");
    had_key(f, "inverse_weight_names", GV_ARR); put32(f, GV_STR); put64(f, 1); putstr(f, "token_embd.weight");

    for (uint64_t i = 0; i < nt; i++) {
        putstr(f, T[i].name);
        uint32_t nd = T[i].ne1 ? 2 : 1;
        put32(f, nd); put64(f, (uint64_t)T[i].ne0);
        if (nd == 2) put64(f, (uint64_t)T[i].ne1);
        put32(f, (uint32_t)T[i].type); put64(f, T[i].off);
    }
    long pos = ftell(f);
    while (pos % 32) { fputc(0, f); pos++; }
    uint8_t *zeros = calloc(1, off);
    CHECK(zeros != NULL);
    if (zeros) { CHECK(fwrite(zeros, 1, off, f) == off); free(zeros); }
    fclose(f);
}

static void test_grouped_gdn_out_proj_div(const char *path) {
    char err[256] = "";
    xellm_model m;
    /* Baseline valid grouped GDN Bonsai GGUF (out_proj.in=256, dt_rank=8 -> 256 % 8 == 0) */
    write_grouped_gdn_bonsai_gguf(path, 8);
    CHECK_MSG(xellm_model_open(&m, path, err, sizeof err) == 0, "valid grouped GDN Bonsai failed: %s", err);
    if (m.owns_gguf) {
        CHECK(m.cfg.gdn_v_grouped == 1 && m.cfg.ssm_dt_rank == 8 && m.layer[0].out_proj.in == 256);
        xellm_model_close(&m);
    }

    /* Negative case: out_proj.in (256) % ssm_dt_rank (6) != 0 must be rejected cleanly */
    err[0] = 0;
    write_grouped_gdn_bonsai_gguf(path, 6);
    int rc = xellm_model_open(&m, path, err, sizeof err);
    CHECK_MSG(rc != 0, "grouped GDN Bonsai with out_proj.in %% ssm_dt_rank != 0 was accepted");
    if (rc == 0) xellm_model_close(&m);
    CHECK_MSG(strstr(err, "invalid grouped GDN geometry") != NULL, "unexpected error: %s", err);
}

static void write_split_shard(const char *path, uint32_t split_no, uint32_t split_cnt,
                              const char *tname, const float *vals, int n_vals) {
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL);
    const char *k_cnt = "split.count", *k_no = "split.no";
    uint32_t ver = 3;
    uint64_t nt = 1, nkv = 2;
    fwrite("GGUF", 1, 4, f);
    fwrite(&ver, 4, 1, f);
    fwrite(&nt, 8, 1, f);
    fwrite(&nkv, 8, 1, f);

    uint64_t kl = strlen(k_cnt); uint32_t vt = GV_U32;
    fwrite(&kl, 8, 1, f); fwrite(k_cnt, 1, kl, f); fwrite(&vt, 4, 1, f); fwrite(&split_cnt, 4, 1, f);
    kl = strlen(k_no);
    fwrite(&kl, 8, 1, f); fwrite(k_no, 1, kl, f); fwrite(&vt, 4, 1, f); fwrite(&split_no, 4, 1, f);

    uint64_t nl = strlen(tname); uint32_t nd = 1; uint64_t ne0 = (uint64_t)n_vals;
    uint32_t tt = GT_F32; uint64_t off = 0;
    fwrite(&nl, 8, 1, f); fwrite(tname, 1, nl, f);
    fwrite(&nd, 4, 1, f); fwrite(&ne0, 8, 1, f);
    fwrite(&tt, 4, 1, f); fwrite(&off, 8, 1, f);

    long pos = ftell(f);
    long pad = (32 - (pos % 32)) % 32;
    for (long i = 0; i < pad; i++) fputc(0, f);
    fwrite(vals, sizeof(float), (size_t)n_vals, f);
    fclose(f);
}

static void test_split_gguf(void) {
    const char *p1 = "build/tmp-00001-of-00002.gguf";
    const char *p2 = "build/tmp-00002-of-00002.gguf";
    float va[8], vb[8];
    for (int i = 0; i < 8; i++) { va[i] = (float)(i + 1); vb[i] = (float)(i + 101); }
    write_split_shard(p1, 0, 2, "a.weight", va, 8);
    write_split_shard(p2, 1, 2, "b.weight", vb, 8);

    struct stat st1, st2;
    CHECK(stat(p1, &st1) == 0 && stat(p2, &st2) == 0);

    char err[256] = "";
    gguf_file g;
    CHECK_MSG(gguf_open(&g, p1, err, sizeof err) == 0, "split open failed: %s", err);
    CHECK(g.n_shards == 2 && g.n_tensors == 2);
    CHECK(g.size == (size_t)st1.st_size + (size_t)st2.st_size);
    const gguf_tensor *ta = gguf_find_tensor(&g, "a.weight");
    const gguf_tensor *tb = gguf_find_tensor(&g, "b.weight");
    CHECK(ta && tb && ta->shard == 0 && tb->shard == 1);
    CHECK(ta->nbytes == 8 * sizeof(float) && tb->nbytes == 8 * sizeof(float));
    CHECK(memcmp(ta->data, va, sizeof va) == 0);
    CHECK(memcmp(tb->data, vb, sizeof vb) == 0);
    gguf_close(&g);

    /* Opening via shard 2 path should also resolve shard 1 and load both shards */
    CHECK_MSG(gguf_open(&g, p2, err, sizeof err) == 0, "split open via shard 2 failed: %s", err);
    CHECK(g.n_shards == 2 && g.n_tensors == 2);
    ta = gguf_find_tensor(&g, "a.weight");
    tb = gguf_find_tensor(&g, "b.weight");
    CHECK(ta && tb && memcmp(ta->data, va, sizeof va) == 0 && memcmp(tb->data, vb, sizeof vb) == 0);
    gguf_close(&g);

    remove(p1); remove(p2);
}

/* T-Qwen4 weight types, and its n-gram table: NAME-engram-TYPE.gguf stands in for a missing last shard */
static void test_t_qwen4_files(void) {
    CHECK(gguf_row_bytes(GT_P5_1, 2048) == 640 && gguf_row_bytes(GT_U27_1, 2048) == 1280);
    CHECK(gguf_row_bytes(GT_T3_2, 2048) == 432 && gguf_row_bytes(GT_U81_1, 2048) == 1728);
    CHECK(gguf_row_bytes(GT_I32, 3) == 12 && gguf_type_block(GT_T3_2) == 512 && gguf_type_block(GT_P5_1) == 128);

    const char *dir = "build/engram", *main_file = "build/engram/T-Net-9B-2GB-00001-of-00002.gguf",
               *table = "build/engram/T-Net-9B-engram-IQ4_NL.gguf", *second = "build/engram/T-Net-9B-engram-Q8_0.gguf",
               *other = "build/engram/Other-9B-engram-IQ4_NL.gguf";
    float va[8], vb[8]; char err[256] = ""; gguf_file g;
    for (int i = 0; i < 8; i++) { va[i] = (float)i; vb[i] = (float)(i + 50); }
    mkdir(dir, 0777); remove(table); remove(second);
    write_split_shard(main_file, 0, 2, "a.weight", va, 8);
    write_split_shard(other, 1, 2, "b.weight", vb, 8);
    CHECK_MSG(gguf_open(&g, main_file, err, sizeof err) != 0, "the table of another model was accepted");
    write_split_shard(table, 1, 2, "b.weight", vb, 8);
    CHECK_MSG(gguf_open(&g, main_file, err, sizeof err) == 0, "n-gram table not found: %s", err);
    const gguf_tensor *t = gguf_find_tensor(&g, "b.weight");
    CHECK(g.n_shards == 2 && t && t->shard == 1 && memcmp(t->data, vb, sizeof vb) == 0);
    gguf_close(&g);
    write_split_shard(second, 1, 2, "b.weight", vb, 8);
    CHECK_MSG(gguf_open(&g, main_file, err, sizeof err) != 0, "one of two possible tables was picked silently");
    remove(main_file); remove(table); remove(second); remove(other); rmdir(dir);
}

static void add_t(gguf_tensor *arr, int *cnt, const char *name, int type, int nd, int64_t ne0, int64_t ne1, int64_t ne2) {
    gguf_tensor *t = &arr[(*cnt)++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->type = type;
    t->n_dims = nd;
    t->ne[0] = ne0;
    t->ne[1] = nd >= 2 ? ne1 : 1;
    t->ne[2] = nd >= 3 ? ne2 : 1;
    t->ne[3] = 1;
}

static void test_quant_plan_unlocks(void) {
    gguf_tensor ts[64];
    char err[256];
    xellm_config cfg;

    /* 1. token_embd/output: Q4_K, Q4_1, IQ4_NL, IQ4_XS accepted when aligned; Q4_K rejected when ne0=128 */
    const int embd_types[] = { GT_Q4_K, GT_Q4_1, GT_IQ4_NL, GT_IQ4_XS };
    for (unsigned i = 0; i < sizeof(embd_types) / sizeof(embd_types[0]); i++) {
        int n = 0, et = embd_types[i], E = 256, V = 64;
        add_t(ts, &n, "token_embd.weight", et, 2, E, V, 0);
        add_t(ts, &n, "output.weight", et, 2, E, V, 0);
        add_t(ts, &n, "output_norm.weight", GT_F32, 1, E, 0, 0);
        add_t(ts, &n, "rope_freqs.weight", GT_F32, 1, 32, 0, 0);
        add_t(ts, &n, "blk.0.attn_norm.weight", GT_F32, 1, E, 0, 0);
        add_t(ts, &n, "blk.0.post_attention_norm.weight", GT_F32, 1, E, 0, 0);
        add_t(ts, &n, "blk.0.ffn_norm.weight", GT_F32, 1, E, 0, 0);
        add_t(ts, &n, "blk.0.post_ffw_norm.weight", GT_F32, 1, E, 0, 0);
        add_t(ts, &n, "blk.0.ffn_gate.weight", GT_IQ4_NL, 2, E, 256, 0);
        add_t(ts, &n, "blk.0.ffn_up.weight", GT_IQ4_NL, 2, E, 256, 0);
        add_t(ts, &n, "blk.0.ffn_down.weight", GT_IQ4_NL, 2, 256, E, 0);
        add_t(ts, &n, "blk.0.attn_q.weight", GT_Q4_0, 2, E, 256, 0);
        add_t(ts, &n, "blk.0.attn_k.weight", GT_Q4_0, 2, E, 128, 0);
        add_t(ts, &n, "blk.0.attn_v.weight", GT_Q4_0, 2, E, 128, 0);
        add_t(ts, &n, "blk.0.attn_output.weight", GT_Q4_0, 2, 256, E, 0);
        add_t(ts, &n, "blk.0.attn_gate.weight", GT_Q4_0, 2, E, 4, 0);
        add_t(ts, &n, "blk.0.attn_q_norm.weight", GT_F32, 1, 64, 0, 0);
        add_t(ts, &n, "blk.0.attn_k_norm.weight", GT_F32, 1, 64, 0, 0);
        CHECK_MSG(xellm_plan_from_tensors(ts, n, &cfg, err, sizeof err) == 0,
                  "embd/head type %s failed: %s", gguf_type_name(et), err);
    }
    {
        int n = 0;
        add_t(ts, &n, "token_embd.weight", GT_Q4_K, 2, 128, 64, 0);
        CHECK(xellm_plan_from_tensors(ts, n, &cfg, err, sizeof err) != 0);
    }

    /* 2. qwen35 ssm_alpha/ssm_beta in Q4_K, Q5_K, Q6_K */
    const int gate_types[] = { GT_Q4_K, GT_Q5_K, GT_Q6_K };
    for (unsigned i = 0; i < sizeof(gate_types) / sizeof(gate_types[0]); i++) {
        int n = 0, gt = gate_types[i], E = 256, V = 64, Hv = 2, S = 32, DI = 64, CC = 192;
        add_t(ts, &n, "token_embd.weight", GT_Q4_K, 2, E, V, 0);
        add_t(ts, &n, "output_norm.weight", GT_F32, 1, E, 0, 0);
        add_t(ts, &n, "blk.0.attn_norm.weight", GT_F32, 1, E, 0, 0);
        add_t(ts, &n, "blk.0.post_attention_norm.weight", GT_F32, 1, E, 0, 0);
        add_t(ts, &n, "blk.0.ffn_gate.weight", GT_Q4_K, 2, E, 256, 0);
        add_t(ts, &n, "blk.0.ffn_up.weight", GT_Q4_K, 2, E, 256, 0);
        add_t(ts, &n, "blk.0.ffn_down.weight", GT_Q4_K, 2, 256, E, 0);
        add_t(ts, &n, "blk.0.ssm_alpha.weight", gt, 2, E, Hv, 0);
        add_t(ts, &n, "blk.0.ssm_beta.weight", gt, 2, E, Hv, 0);
        add_t(ts, &n, "blk.0.ssm_conv1d.weight", GT_F32, 2, 4, CC, 0);
        add_t(ts, &n, "blk.0.ssm_dt.bias", GT_F32, 1, Hv, 0, 0);
        add_t(ts, &n, "blk.0.ssm_a", GT_F32, 1, Hv, 0, 0);
        add_t(ts, &n, "blk.0.ssm_norm.weight", GT_F32, 1, S, 0, 0);
        add_t(ts, &n, "blk.0.attn_qkv.weight", GT_Q4_K, 2, E, CC, 0);
        add_t(ts, &n, "blk.0.attn_gate.weight", GT_Q4_K, 2, E, DI, 0);
        add_t(ts, &n, "blk.0.ssm_out.weight", GT_Q4_K, 2, DI, E, 0);
        add_t(ts, &n, "blk.1.attn_norm.weight", GT_F32, 1, E, 0, 0);
        add_t(ts, &n, "blk.1.post_attention_norm.weight", GT_F32, 1, E, 0, 0);
        add_t(ts, &n, "blk.1.ffn_gate.weight", GT_Q4_K, 2, E, 256, 0);
        add_t(ts, &n, "blk.1.ffn_up.weight", GT_Q4_K, 2, E, 256, 0);
        add_t(ts, &n, "blk.1.ffn_down.weight", GT_Q4_K, 2, 256, E, 0);
        add_t(ts, &n, "blk.1.attn_q.weight", GT_Q4_K, 2, E, 256, 0);
        add_t(ts, &n, "blk.1.attn_k.weight", GT_Q4_K, 2, E, 64, 0);
        add_t(ts, &n, "blk.1.attn_v.weight", GT_Q4_K, 2, E, 64, 0);
        add_t(ts, &n, "blk.1.attn_output.weight", GT_Q4_K, 2, 128, E, 0);
        add_t(ts, &n, "blk.1.attn_q_norm.weight", GT_F32, 1, 64, 0, 0);
        add_t(ts, &n, "blk.1.attn_k_norm.weight", GT_F32, 1, 64, 0, 0);
        CHECK_MSG(xellm_plan_from_tensors(ts, n, &cfg, err, sizeof err) == 0,
                  "qwen35 ssm_ab type %s failed: %s", gguf_type_name(gt), err);
    }

    /* 3. qwen4exp per_layer_token_embd in Q8_0 and Q5_1 */
    const int ple_types[] = { GT_Q8_0, GT_Q5_1, GT_IQ4_NL };
    for (unsigned i = 0; i < sizeof(ple_types) / sizeof(ple_types[0]); i++) {
        int n = 0, pt = ple_types[i], E = 256, V = 64, hc = 4, hc_dim = hc * E;
        int NE = 4, FF_exp = 64, FF_sh = 64, D = 64, H = 2, KV = 1, pdim = 32, ple_in = 128;
        add_t(ts, &n, "token_embd.weight", GT_IQ4_NL, 2, E, V, 0);
        add_t(ts, &n, "output.weight", GT_Q6_K, 2, E, V, 0);
        add_t(ts, &n, "output_hc_norm.weight", GT_F32, 1, hc_dim, 0, 0);
        add_t(ts, &n, "output_hc_down.weight", GT_Q8_0, 2, hc_dim, 64, 0);
        add_t(ts, &n, "output_hc_up.weight", GT_Q8_0, 2, 64, hc_dim, 0);
        add_t(ts, &n, "per_layer_token_embd.weight", pt, 2, pdim, 512, 0);
        add_t(ts, &n, "blk.0.hc_attn_norm.weight", GT_F32, 1, hc_dim, 0, 0);
        add_t(ts, &n, "blk.0.hc_ffn_norm.weight", GT_F32, 1, hc_dim, 0, 0);
        add_t(ts, &n, "blk.0.hc_attn_down_inject.weight", GT_Q8_0, 2, hc_dim, hc + 64, 0);
        add_t(ts, &n, "blk.0.hc_attn_up.weight", GT_Q8_0, 2, 64, hc_dim, 0);
        add_t(ts, &n, "blk.0.hc_ffn_down_inject.weight", GT_Q8_0, 2, hc_dim, hc + 64, 0);
        add_t(ts, &n, "blk.0.hc_ffn_up.weight", GT_Q8_0, 2, 64, hc_dim, 0);
        add_t(ts, &n, "blk.0.attn_q.weight", GT_Q8_0, 2, E, H * D, 0);
        add_t(ts, &n, "blk.0.attn_k.weight", GT_Q8_0, 2, E, KV * D, 0);
        add_t(ts, &n, "blk.0.attn_v.weight", GT_Q8_0, 2, E, KV * D, 0);
        add_t(ts, &n, "blk.0.attn_output.weight", GT_Q8_0, 2, H * D, E, 0);
        add_t(ts, &n, "blk.0.attn_q_norm.weight", GT_F32, 1, D, 0, 0);
        add_t(ts, &n, "blk.0.attn_k_norm.weight", GT_F32, 1, D, 0, 0);
        add_t(ts, &n, "blk.0.index_q_proj.weight", GT_Q8_0, 2, E, 64, 0);
        add_t(ts, &n, "blk.0.index_k_proj.weight", GT_Q8_0, 2, E, 32, 0);
        add_t(ts, &n, "blk.0.index_q_norm.weight", GT_F32, 1, 32, 0, 0);
        add_t(ts, &n, "blk.0.index_k_norm.weight", GT_F32, 1, 32, 0, 0);
        add_t(ts, &n, "blk.0.ple_key.weight", GT_Q8_0, 2, ple_in, hc_dim, 0);
        add_t(ts, &n, "blk.0.ple_value.weight", GT_Q8_0, 2, ple_in, E, 0);
        add_t(ts, &n, "blk.0.ple_norm_key.weight", GT_F32, 1, hc_dim, 0, 0);
        add_t(ts, &n, "blk.0.ple_norm_query.weight", GT_F32, 1, hc_dim, 0, 0);
        add_t(ts, &n, "blk.0.ple_norm_conv.weight", GT_F32, 1, hc_dim, 0, 0);
        add_t(ts, &n, "blk.0.ple_conv1d.weight", GT_F32, 2, 4, hc_dim, 0);
        add_t(ts, &n, "blk.0.ffn_gate_inp.weight", GT_F32, 2, E, NE, 0);
        add_t(ts, &n, "blk.0.ffn_gate_inp_shexp.weight", GT_F32, 1, E, 0, 0);
        add_t(ts, &n, "blk.0.ffn_gate_exps.weight", GT_IQ4_XS, 3, E, FF_exp, NE);
        add_t(ts, &n, "blk.0.ffn_up_exps.weight", GT_IQ4_XS, 3, E, FF_exp, NE);
        add_t(ts, &n, "blk.0.ffn_down_exps.weight", GT_IQ4_XS, 3, FF_exp, E, NE);
        add_t(ts, &n, "blk.0.ffn_gate_shexp.weight", GT_Q8_0, 2, E, FF_sh, 0);
        add_t(ts, &n, "blk.0.ffn_up_shexp.weight", GT_Q8_0, 2, E, FF_sh, 0);
        add_t(ts, &n, "blk.0.ffn_down_shexp.weight", GT_Q8_0, 2, FF_sh, E, 0);
        CHECK_MSG(xellm_plan_from_tensors(ts, n, &cfg, err, sizeof err) == 0,
                  "qwen4exp PLE type %s failed: %s", gguf_type_name(pt), err);
    }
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

    xellm_model m;
    CHECK_MSG(xellm_model_open(&m, good, err, sizeof err) == 0, "%s", err);
    CHECK(m.cfg.n_layer == 6 && m.cfg.n_embd == 256 && m.cfg.eps_from_meta && m.cfg.base_from_meta);
    CHECK(m.layer[0].in_proj.w && m.layer[2].q.w && m.layer[2].gate.out == 4 && m.embd && m.rope_freqs);
    xellm_model_close(&m);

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

    test_hadamard_metadata(bad, buf, n);
    free(m2); free(buf);
    test_gguf_kv_extras(bad);
    test_grouped_gdn_out_proj_div(bad);
    test_split_gguf();
    test_t_qwen4_files();
    test_quant_plan_unlocks();
    remove(good); remove(bad);
    DONE("test_gguf");
}
