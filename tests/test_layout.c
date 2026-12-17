/* Validates model.c against the real LFM3-1.7B-QAD-Q4_0 tensor list supplied by the user
 * (tests/fixtures/lfm3-1.7b-q4_0-tensors.txt). No weights needed. */
#include "model.h"
#include "check.h"
#include <string.h>

#define MAXT 512
static gguf_tensor T[MAXT];

static int load_fixture(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char line[512]; int n = 0;
    while (fgets(line, sizeof line, f) && n < MAXT) {
        char *tab1 = strchr(line, '\t'); if (!tab1) continue;
        *tab1 = 0;
        char *lb = tab1 + 1, *tab2 = strchr(lb, '\t'); if (!tab2) continue;
        *tab2 = 0;
        char *ty = tab2 + 1; ty[strcspn(ty, "\r\n")] = 0;
        /* strip spaces and U+202F (E2 80 AF) used as thousands separators */
        char clean[128]; int k = 0;
        for (char *p = lb; *p && k < 120; p++) {
            if ((unsigned char)p[0] == 0xE2 && (unsigned char)p[1] == 0x80 && (unsigned char)p[2] == 0xAF) { p += 2; continue; }
            if (*p == ' ') { if (k && clean[k - 1] == ',') clean[k++] = ' '; continue; }
            clean[k++] = *p;
        }
        clean[k] = 0;
        gguf_tensor *t = &T[n];
        memset(t, 0, sizeof *t);
        snprintf(t->name, sizeof t->name, "%.95s", line);
        t->type = !strcmp(ty, "F32") ? GT_F32 : !strcmp(ty, "Q4_0") ? GT_Q4_0 : !strcmp(ty, "Q6_K") ? GT_Q6_K : -1;
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        char *p = clean + 1; int nd = 0;
        while (*p && *p != ']' && nd < 4) { t->ne[nd++] = strtoll(p, &p, 10); while (*p == ',' || *p == ' ') p++; }
        t->n_dims = nd;
        int64_t ne1 = 1; for (int d = 1; d < 4; d++) ne1 *= t->ne[d];
        t->nbytes = gguf_row_bytes(t->type, t->ne[0]) * (size_t)ne1;
        n++;
    }
    fclose(f);
    return n;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "tests/fixtures/lfm3-1.7b-q4_0-tensors.txt";
    int n = load_fixture(path);
    CHECK_MSG(n >= 280, "fixture parsed %d tensors", n);
    char err[256] = "";
    xellm_config c;
    int rc = xellm_plan_from_tensors(T, n, &c, err, sizeof err);
    CHECK_MSG(rc == 0, "plan failed: %s", err);
    if (rc) DONE("test_layout");

    CHECK(c.n_layer == 24 && c.n_embd == 2048 && c.n_ff == 7680 && c.n_vocab == 128000);
    CHECK(c.n_head == 16 && c.n_kv_head == 4 && c.head_dim == 128 && c.conv_k == 7 && c.n_rope_freqs == 64);
    int nc = 0, na = 0, ns = 0, ng = 0;
    for (int l = 0; l < c.n_layer; l++) {
        if (c.kind[l] == L_CONV) nc++; else { na++; if (c.window[l]) ns++; else ng++; }
    }
    CHECK(nc == 13 && na == 11);
    CHECK_MSG(ns == 5 && ng == 6, "guessed swa=%d global=%d", ns, ng);   /* blog: 5 SWA + 6 global */
    /* attention layers are exactly 2,4,...,22 in the dump */
    for (int l = 0; l < 24; l++) CHECK((c.kind[l] == L_ATTN) == (l >= 2 && l % 2 == 0));

    size_t total = 0; double params = 0;
    for (int i = 0; i < n; i++) {
        total += T[i].nbytes;
        double e = 1; for (int d = 0; d < 4; d++) e *= (double)T[i].ne[d];
        params += e;
    }
    printf("tensors=%d params=%.3fB bytes=%.1f MiB\n", n, params / 1e9, total / 1048576.0);
    CHECK(params > 1.6e9 && params < 1.8e9);                 /* "1.7B" */
    CHECK(total > 950u * 1048576u && total < 1100u * 1048576u); /* "about 1 GB at 4-bit" */

    /* negative cases: validation must reject mutated layouts */
    gguf_tensor save;
    int idx = -1;
    for (int i = 0; i < n; i++) if (!strcmp(T[i].name, "blk.5.ffn_down.weight")) idx = i;
    save = T[idx]; T[idx].ne[1] = 2047;
    CHECK(xellm_plan_from_tensors(T, n, &c, err, sizeof err) != 0);
    CHECK(strstr(err, "blk.5.ffn_down.weight") != NULL);
    T[idx] = save;
    int j = -1;
    for (int i = 0; i < n; i++) if (!strcmp(T[i].name, "blk.4.attn_gate.weight")) j = i;
    save = T[j]; snprintf(T[j].name, sizeof T[j].name, "blk.4.attn_gate.weightX");
    CHECK(xellm_plan_from_tensors(T, n, &c, err, sizeof err) != 0);
    CHECK(strstr(err, "attn_gate") != NULL);
    T[j] = save;
    save = T[0]; T[0].type = GT_F32;                         /* wrong embedding type */
    CHECK(xellm_plan_from_tensors(T, n, &c, err, sizeof err) != 0);
    T[0] = save;
    CHECK(xellm_plan_from_tensors(T, n, &c, err, sizeof err) == 0);
    DONE("test_layout");
}
