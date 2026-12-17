#include "tok.h"
#include <stdlib.h>
#include <string.h>

typedef struct { const char *s; uint32_t len; int32_t type; } tok_entry;
typedef struct { uint64_t pair; int32_t rank, merged; } merge_slot;
typedef struct { const char *s; uint32_t len; int32_t id; } spec_tok;

struct xellm_tok {
    int n_vocab;
    tok_entry *vocab;          /* [n_vocab]: zero-copy pointers into GGUF mmap */
    int32_t *str_ht;           /* [ht_cap]: open-addressed string -> token id (-1 empty) */
    uint32_t ht_mask;
    merge_slot *merges;        /* [m_cap]: open-addressed (left<<32 | right) -> rank, merged */
    uint32_t m_mask;
    spec_tok *specs;           /* control/user-defined tokens (type 3 or 4), longest first */
    int n_specs;
    int32_t bos_id, eos_id, eot_id, im_start_id, im_end_id, model_end_id;
    int ignore_merges;
    int spm_bpe;               /* 1 = SPM-style raw UTF-8 BPE (gemma4: ' '->U+2581, <0xXX> byte fallback) */
    int single_digit;          /* 1 = qwen35/qwen2: split \p{N} one digit at a time */
    int gpt4o;                 /* 1 = gpt-4o / inkling2 case-aware regex pre-tokenizer */
    int add_bos;
    uint8_t spec_start[256];   /* first byte bitmap for quick special token match */
    uint16_t b2u[256];         /* GPT-2 byte -> unicode codepoint */
    int16_t  u2b[512];         /* unicode codepoint -> GPT-2 byte (-1 if not in table) */
};

static uint64_t fnv1a(const char *s, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 0x100000001b3ull;
    return h;
}
static uint64_t hash_pair(uint64_t p) {
    p ^= p >> 33; p *= 0xff51afd7ed558ccdull;
    p ^= p >> 33; p *= 0xc4ceb9fe1a85ec53ull;
    return p ^ (p >> 33);
}

static void init_gpt2_bytes(xellm_tok *t) {
    for (int i = 0; i < 512; i++) t->u2b[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int ok = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint16_t cp = ok ? (uint16_t)b : (uint16_t)(256 + n++);
        t->b2u[b] = cp;
        t->u2b[cp] = (int16_t)b;
    }
}

static int32_t lookup_str(const xellm_tok *t, const char *s, uint32_t len) {
    uint32_t idx = (uint32_t)fnv1a(s, len) & t->ht_mask;
    for (;;) {
        int32_t id = t->str_ht[idx];
        if (id < 0) return -1;
        if (t->vocab[id].len == len && !memcmp(t->vocab[id].s, s, len)) return id;
        idx = (idx + 1) & t->ht_mask;
    }
}

static int32_t lookup_merge(const xellm_tok *t, int32_t l, int32_t r, int32_t *merged) {
    if (!t->merges) return -1;
    uint64_t key = ((uint64_t)(uint32_t)l << 32) | (uint32_t)r;
    uint32_t idx = (uint32_t)hash_pair(key) & t->m_mask;
    for (;;) {
        if (t->merges[idx].rank < 0) return -1;
        if (t->merges[idx].pair == key) { *merged = t->merges[idx].merged; return t->merges[idx].rank; }
        idx = (idx + 1) & t->m_mask;
    }
}

static int cmp_spec(const void *a, const void *b) {
    const spec_tok *x = a, *y = b;
    if (x->len != y->len) return (y->len > x->len) - (y->len < x->len);
    return (x->id > y->id) - (x->id < y->id);
}

xellm_tok *xellm_tok_new(const gguf_file *g) {
    const gguf_kv *kt = gguf_find_kv(g, "tokenizer.ggml.tokens");
    if (!kt || kt->type != GV_ARR || kt->arr_type != GV_STR || kt->arr_n == 0 || kt->arr_n > (1u << 22))
        return NULL;
    xellm_tok *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    init_gpt2_bytes(t);
    t->n_vocab = (int)kt->arr_n;
    t->vocab = calloc((size_t)t->n_vocab, sizeof *t->vocab);

    uint32_t hc = 1; while (hc < (uint32_t)t->n_vocab * 2u) hc <<= 1;
    t->ht_mask = hc - 1;
    t->str_ht = malloc(sizeof(int32_t) * hc);
    if (!t->vocab || !t->str_ht) { xellm_tok_free(t); return NULL; }
    memset(t->str_ht, -1, sizeof(int32_t) * hc);

    const gguf_kv *kty = gguf_find_kv(g, "tokenizer.ggml.token_type");
    const uint8_t *tval = (kty && kty->type == GV_ARR && (kty->arr_type == GV_I32 || kty->arr_type == GV_U32) &&
                           kty->arr_n == kt->arr_n) ? kty->val : NULL;

    const uint8_t *p = kt->val;
    int n_sp = 0;
    for (int i = 0; i < t->n_vocab; i++) {
        uint64_t sl; memcpy(&sl, p, 8); p += 8;
        t->vocab[i].s = (const char *)p;
        t->vocab[i].len = (uint32_t)sl;
        int32_t tp = 1;
        if (tval) memcpy(&tp, tval + (size_t)i * 4, 4);
        t->vocab[i].type = tp;
        p += sl;
        uint32_t idx = (uint32_t)fnv1a(t->vocab[i].s, (size_t)sl) & t->ht_mask;
        while (t->str_ht[idx] >= 0) {
            if (t->vocab[t->str_ht[idx]].len == sl && !memcmp(t->vocab[t->str_ht[idx]].s, t->vocab[i].s, (size_t)sl))
                break;
            idx = (idx + 1) & t->ht_mask;
        }
        if (t->str_ht[idx] < 0) t->str_ht[idx] = i;
        if ((t->vocab[i].type == 3 || t->vocab[i].type == 4) && sl > 0) n_sp++;
    }

    if (n_sp > 0) {
        t->specs = malloc(sizeof(spec_tok) * (size_t)n_sp);
        if (!t->specs) { xellm_tok_free(t); return NULL; }
        for (int i = 0; i < t->n_vocab; i++) {
            if ((t->vocab[i].type == 3 || t->vocab[i].type == 4) && t->vocab[i].len > 0) {
                t->specs[t->n_specs++] = (spec_tok){ t->vocab[i].s, t->vocab[i].len, i };
                t->spec_start[(uint8_t)t->vocab[i].s[0]] = 1;
            }
        }
        qsort(t->specs, (size_t)t->n_specs, sizeof *t->specs, cmp_spec);
    }

    const gguf_kv *km = gguf_find_kv(g, "tokenizer.ggml.merges");
    if (km && km->type == GV_ARR && km->arr_type == GV_STR && km->arr_n > 0 && km->arr_n < (1u << 24)) {
        uint32_t mc = 1; while (mc < (uint32_t)km->arr_n * 2u) mc <<= 1;
        t->m_mask = mc - 1;
        t->merges = malloc(sizeof(merge_slot) * mc);
        if (!t->merges) { xellm_tok_free(t); return NULL; }
        for (uint32_t i = 0; i < mc; i++) t->merges[i].rank = -1;
        const uint8_t *mp = km->val;
        char cat[512];
        for (uint64_t r = 0; r < km->arr_n; r++) {
            uint64_t ml; memcpy(&ml, mp, 8); mp += 8;
            const char *ms = (const char *)mp; mp += ml;
            const char *sp = ml > 1 ? memchr(ms + 1, ' ', (size_t)ml - 1) : NULL;
            if (!sp || ml - 1 >= sizeof cat) continue;
            uint32_t l1 = (uint32_t)(sp - ms), l2 = (uint32_t)ml - l1 - 1;
            int32_t id1 = lookup_str(t, ms, l1), id2 = lookup_str(t, sp + 1, l2);
            memcpy(cat, ms, l1); memcpy(cat + l1, sp + 1, l2);
            int32_t idm = lookup_str(t, cat, l1 + l2);
            if (id1 < 0 || id2 < 0 || idm < 0) continue;
            uint64_t key = ((uint64_t)(uint32_t)id1 << 32) | (uint32_t)id2;
            uint32_t idx = (uint32_t)hash_pair(key) & t->m_mask;
            while (t->merges[idx].rank >= 0 && t->merges[idx].pair != key) idx = (idx + 1) & t->m_mask;
            if (t->merges[idx].rank < 0) {
                t->merges[idx].pair = key;
                t->merges[idx].rank = (int32_t)r;
                t->merges[idx].merged = idm;
            }
        }
    }

    char pre[32] = "", tmodel[32] = "";
    gguf_get_str(g, "tokenizer.ggml.pre", pre, sizeof pre);
    gguf_get_str(g, "tokenizer.ggml.model", tmodel, sizeof tmodel);
    int is_inkling2 = !strcmp(pre, "inkling2");
    t->spm_bpe = (!strcmp(tmodel, "gemma4") || !strcmp(pre, "gemma4"));
    t->gpt4o = (is_inkling2 || !strcmp(pre, "gpt-4o"));
    t->ignore_merges = (!strcmp(pre, "lfm2") || !strcmp(pre, "llama3") || !strcmp(pre, "llama-bpe") || is_inkling2);
    t->single_digit = (!strcmp(pre, "qwen35") || !strcmp(pre, "qwen2"));

    uint32_t u;
    int add_bos = 1;
    t->bos_id = gguf_get_u32(g, "tokenizer.ggml.bos_token_id", &u) ? (int32_t)u :
                (is_inkling2 ? -1 : lookup_str(t, "<|startoftext|>", 15));
    t->eos_id = gguf_get_u32(g, "tokenizer.ggml.eos_token_id", &u) ? (int32_t)u : lookup_str(t, "<|im_end|>", 10);
    t->eot_id = gguf_get_u32(g, "tokenizer.ggml.eot_token_id", &u) ? (int32_t)u : lookup_str(t, "<|endoftext|>", 13);
    t->im_start_id = lookup_str(t, "<|im_start|>", 12);
    t->im_end_id = lookup_str(t, "<|im_end|>", 10);
    t->model_end_id = lookup_str(t, "<|content_model_end_sampling|>", 30);
    if (gguf_get_bool(g, "tokenizer.ggml.add_bos_token", &add_bos))
        t->add_bos = add_bos;
    else
        t->add_bos = (t->bos_id >= 0);
    if (t->spm_bpe && t->bos_id >= 0) t->add_bos = 1;
    if (is_inkling2) { t->bos_id = -1; t->add_bos = 0; }
    return t;
}

void xellm_tok_free(xellm_tok *t) {
    if (!t) return;
    free(t->vocab); free(t->str_ht); free(t->merges); free(t->specs); free(t);
}

int32_t xellm_tok_bos(const xellm_tok *t) { return t->bos_id; }
int32_t xellm_tok_eos(const xellm_tok *t) { return t->eos_id; }
int32_t xellm_tok_im_start(const xellm_tok *t) { return t->im_start_id; }
int32_t xellm_tok_im_end(const xellm_tok *t) { return t->im_end_id; }
int32_t xellm_tok_eot(const xellm_tok *t) { return t->eot_id; }
int     xellm_tok_add_bos(const xellm_tok *t) { return t ? t->add_bos : 0; }
int xellm_tok_is_eos(const xellm_tok *t, int32_t id) {
    return id == t->eos_id || (t->eot_id >= 0 && id == t->eot_id) ||
           (t->im_end_id >= 0 && id == t->im_end_id) ||
           (t->model_end_id >= 0 && id == t->model_end_id);
}
int xellm_tok_is_special(const xellm_tok *t, int32_t id) {
    return id >= 0 && id < t->n_vocab && t->vocab[id].type >= 3;
}

/* ---------- UTF-8 & character classes for Llama3/LFM2 pre-tokenizer ---------- */
static int utf8_next(const char *s, int len, uint32_t *cp) {
    if (len <= 0) return 0;
    uint8_t b0 = (uint8_t)s[0];
    if (b0 < 0x80) { *cp = b0; return 1; }
    if ((b0 & 0xE0) == 0xC0 && len >= 2 && ((uint8_t)s[1] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(b0 & 0x1F) << 6) | ((uint8_t)s[1] & 0x3F);
        return 2;
    }
    if ((b0 & 0xF0) == 0xE0 && len >= 3 && ((uint8_t)s[1] & 0xC0) == 0x80 && ((uint8_t)s[2] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)((uint8_t)s[1] & 0x3F) << 6) | ((uint8_t)s[2] & 0x3F);
        return 3;
    }
    if ((b0 & 0xF8) == 0xF0 && len >= 4 && ((uint8_t)s[1] & 0xC0) == 0x80 && ((uint8_t)s[2] & 0xC0) == 0x80 && ((uint8_t)s[3] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)((uint8_t)s[1] & 0x3F) << 12) | ((uint32_t)((uint8_t)s[2] & 0x3F) << 6) | ((uint8_t)s[3] & 0x3F);
        return 4;
    }
    *cp = b0;
    return 1;
}

enum { CC_NL = 1, CC_WS = 2, CC_L = 3, CC_N = 4, CC_OTHER = 5, CC_M = 6 };

static int classify_cp(uint32_t cp) {
    if (cp == '\r' || cp == '\n') return CC_NL;
    if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f' || cp == 0x85 || cp == 0xA0 ||
        cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000) return CC_WS;
    if (cp >= '0' && cp <= '9') return CC_N;
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return CC_L;
    if (cp < 0x80) return CC_OTHER;
    if ((cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) ||
        (cp >= 0x1DC0 && cp <= 0x1DFF) || (cp >= 0x20D0 && cp <= 0x20FF) ||
        (cp >= 0xFE20 && cp <= 0xFE2F)) return CC_M;
    if (cp == 0xB2 || cp == 0xB3 || cp == 0xB9 || (cp >= 0xBC && cp <= 0xBE) ||
        (cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9) ||
        (cp >= 0x0966 && cp <= 0x096F) || (cp >= 0xFF10 && cp <= 0xFF19)) return CC_N;
    if (cp == 0xAA || cp == 0xB5 || cp == 0xBA || (cp >= 0xC0 && cp <= 0xD6) ||
        (cp >= 0xD8 && cp <= 0xF6) || (cp >= 0xF8 && cp <= 0x02C1) ||
        (cp >= 0x0370 && cp <= 0x1FFF) || (cp >= 0x2C00 && cp <= 0x2FEF) ||
        (cp >= 0x3040 && cp <= 0xD7FF) || (cp >= 0xF900 && cp <= 0xFDCF) ||
        (cp >= 0xFDF0 && cp <= 0xFFFD) || (cp >= 0x10000 && cp <= 0x1EFFF)) return CC_L;
    return CC_OTHER;
}

static int match_contraction(const char *s, int len) {
    if (len >= 2 && s[0] == '\'') {
        char c1 = s[1] | 32;
        if (len >= 3) {
            char c2 = s[2] | 32;
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
                return 3;
        }
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    }
    return 0;
}

/* Matches Llama-3 / LFM2 regex:
 * (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
 * | [^\r\n\p{L}\p{N}]?\p{L}+
 * | \p{N}{1,3}
 * |  ?[^\s\p{L}\p{N}]+[\r\n]*
 * | \s*[\r\n]+
 * | \s+(?!\S)
 * | \s+ */
static int next_chunk_len(const char *s, int len, int single_digit) {
    if (len <= 0) return 0;
    /* 1. English contractions */
    if (s[0] == '\'' && len >= 2) {
        char c1 = s[1] | 32;
        if (len >= 3) {
            char c2 = s[2] | 32;
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
                return 3;
        }
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    }
    uint32_t cp0; int n0 = utf8_next(s, len, &cp0), cc0 = classify_cp(cp0);

    /* 2. [^\r\n\p{L}\p{N}]?\p{L}+ */
    if (cc0 == CC_L) {
        int off = n0;
        while (off < len) {
            uint32_t cp; int n = utf8_next(s + off, len - off, &cp);
            if (classify_cp(cp) != CC_L) break;
            off += n;
        }
        return off;
    }
    if (cc0 != CC_NL && cc0 != CC_N && n0 < len) {
        uint32_t cp1; int n1 = utf8_next(s + n0, len - n0, &cp1);
        if (classify_cp(cp1) == CC_L) {
            int off = n0 + n1;
            while (off < len) {
                uint32_t cp; int n = utf8_next(s + off, len - off, &cp);
                if (classify_cp(cp) != CC_L) break;
                off += n;
            }
            return off;
        }
    }

    /* 3. \p{N}{1,3} (or \p{N} for qwen2/qwen35) */
    if (cc0 == CC_N) {
        int off = n0, cnt = 1;
        int max_d = single_digit ? 1 : 3;
        while (cnt < max_d && off < len) {
            uint32_t cp; int n = utf8_next(s + off, len - off, &cp);
            if (classify_cp(cp) != CC_N) break;
            off += n; cnt++;
        }
        return off;
    }

    /* 4.  ?[^\s\p{L}\p{N}]+[\r\n]* */
    if (cc0 == CC_OTHER || (s[0] == ' ' && n0 < len)) {
        int off = (s[0] == ' ') ? 1 : 0;
        uint32_t cp; int n = utf8_next(s + off, len - off, &cp);
        if (off < len && classify_cp(cp) == CC_OTHER) {
            off += n;
            while (off < len) {
                n = utf8_next(s + off, len - off, &cp);
                if (classify_cp(cp) != CC_OTHER) break;
                off += n;
            }
            while (off < len && (s[off] == '\r' || s[off] == '\n')) off++;
            return off;
        }
    }

    /* 5, 6, 7. Whitespace & newlines: \s*[\r\n]+ | \s+(?!\S) | \s+ */
    if (cc0 == CC_WS || cc0 == CC_NL) {
        int off = 0, last_nl = 0;
        while (off < len) {
            uint32_t cp; int n = utf8_next(s + off, len - off, &cp);
            int cc = classify_cp(cp);
            if (cc != CC_WS && cc != CC_NL) break;
            off += n;
            if (cc == CC_NL) last_nl = off;
        }
        if (last_nl > 0) return last_nl;
        if (off < len) {
            /* \s+(?!\S) vs \s+: if followed by non-whitespace and >1 whitespace char, leave the last space for the next word */
            int prev = 0, cur = 0;
            while (cur < off) {
                uint32_t cp; int n = utf8_next(s + cur, off - cur, &cp);
                if (cur + n == off) break;
                cur += n; prev = cur;
            }
            if (prev > 0) return prev;
        }
        return off;
    }
    return n0;
}

static int is_lm(uint32_t cp) {
    int cc = classify_cp(cp);
    return cc == CC_L || cc == CC_M;
}

static int next_chunk_len_gpt4o(const char *s, int len) {
    if (len <= 0) return 0;
    uint32_t cp0; int n0 = utf8_next(s, len, &cp0), cc0 = classify_cp(cp0);

    /* 1 & 2. [^\r\n\p{L}\p{N}]? U* L+ (?:'s|...)? | [^\r\n\p{L}\p{N}]? U+ L* (?:'s|...)? */
    int w_off = -1;
    if (is_lm(cp0)) {
        w_off = 0;
    } else if (cc0 != CC_NL && cc0 != CC_N && cc0 != CC_L && n0 < len) {
        uint32_t cp1; utf8_next(s + n0, len - n0, &cp1);
        if (is_lm(cp1)) w_off = n0;
    }
    if (w_off >= 0) {
        int off = w_off;
        while (off < len) {
            uint32_t cp; int n = utf8_next(s + off, len - off, &cp);
            if (!is_lm(cp) || (cp >= 'a' && cp <= 'z')) break;
            off += n;
        }
        int u_end = off;
        while (off < len) {
            uint32_t cp; int n = utf8_next(s + off, len - off, &cp);
            if (!is_lm(cp) || (cp >= 'A' && cp <= 'Z')) break;
            off += n;
        }
        if (off == u_end) {
            /* Alt 1 (U* L+) backtracks U* to the last contiguous non-(A-Z) run if any */
            int p = w_off, last_l_end = -1;
            while (p < u_end) {
                uint32_t cp; int n = utf8_next(s + p, u_end - p, &cp);
                if (!(cp >= 'A' && cp <= 'Z')) last_l_end = p + n;
                p += n;
            }
            if (last_l_end > w_off) off = last_l_end;
        }
        off += match_contraction(s + off, len - off);
        return off;
    }

    /* 3. \p{N}{1,3} */
    if (cc0 == CC_N) {
        int off = n0, cnt = 1;
        while (cnt < 3 && off < len) {
            uint32_t cp; int n = utf8_next(s + off, len - off, &cp);
            if (classify_cp(cp) != CC_N) break;
            off += n; cnt++;
        }
        return off;
    }

    /* 4.  ?[^\s\p{L}\p{N}]+[\r\n/]* */
    if (cc0 == CC_OTHER || cc0 == CC_M || (s[0] == ' ' && n0 < len)) {
        int off = (s[0] == ' ') ? 1 : 0;
        uint32_t cp; int n = utf8_next(s + off, len - off, &cp);
        int cc = classify_cp(cp);
        if (off < len && (cc == CC_OTHER || cc == CC_M)) {
            off += n;
            while (off < len) {
                n = utf8_next(s + off, len - off, &cp);
                cc = classify_cp(cp);
                if (cc != CC_OTHER && cc != CC_M) break;
                off += n;
            }
            while (off < len && (s[off] == '\r' || s[off] == '\n' || s[off] == '/')) off++;
            return off;
        }
    }

    /* 5, 6, 7. Whitespace & newlines: \s*[\r\n]+ | \s+(?!\S) | \s+ */
    if (cc0 == CC_WS || cc0 == CC_NL) {
        int off = 0, last_nl = 0;
        while (off < len) {
            uint32_t cp; int n = utf8_next(s + off, len - off, &cp);
            int cc = classify_cp(cp);
            if (cc != CC_WS && cc != CC_NL) break;
            off += n;
            if (cc == CC_NL) last_nl = off;
        }
        if (last_nl > 0) return last_nl;
        if (off < len) {
            int prev = 0, cur = 0;
            while (cur < off) {
                uint32_t cp; int n = utf8_next(s + cur, off - cur, &cp);
                if (cur + n == off) break;
                cur += n; prev = cur;
            }
            if (prev > 0) return prev;
        }
        return off;
    }
    return n0;
}

/* ---------- BPE encode on one pre-tokenized piece ---------- */
static int encode_chunk(const xellm_tok *t, const char *s, int len, int32_t *out, int cap, int *n_out) {
    /* Convert raw bytes [0..len) to GPT-2 UTF-8 string */
    char sbuf[1024];
    char *gstr = (size_t)len * 2 + 1 <= sizeof sbuf ? sbuf : malloc((size_t)len * 2 + 1);
    if (!gstr) return -1;
    uint32_t glen = 0;
    int char_off[512];
    int *coff = len + 1 <= 512 ? char_off : malloc(sizeof(int) * (size_t)(len + 1));
    if (!coff) { if (gstr != sbuf) free(gstr); return -1; }

    for (int i = 0; i < len; i++) {
        coff[i] = (int)glen;
        uint16_t cp = t->b2u[(uint8_t)s[i]];
        if (cp < 0x80) gstr[glen++] = (char)cp;
        else {
            gstr[glen++] = (char)(0xC0 | (cp >> 6));
            gstr[glen++] = (char)(0x80 | (cp & 0x3F));
        }
    }
    coff[len] = (int)glen;

    /* Fast path: ignore_merges when whole word is in vocab */
    if (t->ignore_merges || len == 1) {
        int32_t wid = lookup_str(t, gstr, glen);
        if (wid >= 0) {
            if (*n_out < cap) out[*n_out] = wid;
            (*n_out)++;
            if (coff != char_off) free(coff);
            if (gstr != sbuf) free(gstr);
            return 0;
        }
    }

    int32_t s_id[512], s_prev[512], s_next[512];
    int32_t *id = len <= 512 ? s_id : malloc(sizeof(int32_t) * (size_t)len * 3);
    if (!id) { if (coff != char_off) free(coff); if (gstr != sbuf) free(gstr); return -1; }
    int32_t *prev = len <= 512 ? s_prev : id + len;
    int32_t *next = len <= 512 ? s_next : id + 2 * len;

    for (int i = 0; i < len; i++) {
        id[i] = lookup_str(t, gstr + coff[i], (uint32_t)(coff[i + 1] - coff[i]));
        prev[i] = i - 1;
        next[i] = (i + 1 < len) ? i + 1 : -1;
    }

    while (len > 1) {
        int32_t best_rank = 0x7fffffff, best_l = -1, best_m = -1;
        for (int i = 0; i != -1; i = next[i]) {
            int j = next[i];
            if (j == -1 || id[i] < 0 || id[j] < 0) continue;
            int32_t m;
            int32_t r = lookup_merge(t, id[i], id[j], &m);
            if (r >= 0 && r < best_rank) { best_rank = r; best_l = i; best_m = m; }
        }
        if (best_l < 0) break;
        int j = next[best_l];
        id[best_l] = best_m;
        next[best_l] = next[j];
        if (next[j] >= 0) prev[next[j]] = best_l;
    }

    for (int i = 0; i != -1; i = next[i]) {
        if (id[i] >= 0) {
            if (*n_out < cap) out[*n_out] = id[i];
            (*n_out)++;
        }
    }
    if (id != s_id) free(id);
    if (coff != char_off) free(coff);
    if (gstr != sbuf) free(gstr);
    return 0;
}

static void emit_token(int32_t tok, int32_t *out, int cap, int *n_out) {
    if (*n_out < cap) out[*n_out] = tok;
    (*n_out)++;
}

static int encode_chunk_spm(const xellm_tok *t, const char *s, int len, int32_t *out, int cap, int *n_out) {
    if (len <= 0) return 0;
    if (s[0] == '\n') {
        int32_t wid = lookup_str(t, s, (uint32_t)len);
        if (wid >= 0) { emit_token(wid, out, cap, n_out); return 0; }
    }
    int s_id[512], s_prev[512], s_next[512], s_off[512], s_len[512];
    int32_t *id = NULL, *prev = NULL, *next = NULL;
    int *boff = NULL, *blen = NULL;
    if (len <= 512) {
        id = s_id; prev = s_prev; next = s_next; boff = s_off; blen = s_len;
    } else {
        id = malloc(sizeof(int32_t) * (size_t)len * 5);
        if (!id) return -1;
        prev = id + len; next = id + 2 * len; boff = id + 3 * len; blen = id + 4 * len;
    }
    int n_sym = 0, off = 0;
    while (off < len) {
        uint32_t cp; int adv = utf8_next(s + off, len - off, &cp);
        if (adv <= 0) adv = 1;
        boff[n_sym] = off;
        blen[n_sym] = adv;
        id[n_sym] = lookup_str(t, s + off, (uint32_t)adv);
        prev[n_sym] = n_sym - 1;
        next[n_sym] = -1;
        if (n_sym > 0) next[n_sym - 1] = n_sym;
        n_sym++;
        off += adv;
    }
    while (n_sym > 1) {
        int32_t best_rank = 0x7fffffff, best_l = -1, best_m = -1;
        for (int i = 0; i != -1; i = next[i]) {
            int j = next[i];
            if (j == -1 || id[i] < 0 || id[j] < 0) continue;
            int32_t m;
            int32_t r = lookup_merge(t, id[i], id[j], &m);
            if (r >= 0 && r < best_rank) { best_rank = r; best_l = i; best_m = m; }
        }
        if (best_l < 0) break;
        int j = next[best_l];
        id[best_l] = best_m;
        blen[best_l] += blen[j];
        next[best_l] = next[j];
        if (next[j] >= 0) prev[next[j]] = best_l;
    }
    static const char hex[] = "0123456789ABCDEF";
    for (int i = 0; i != -1; i = next[i]) {
        if (id[i] >= 0) {
            emit_token(id[i], out, cap, n_out);
        } else {
            for (int k = 0; k < blen[i]; k++) {
                uint8_t ch = (uint8_t)s[boff[i] + k];
                char bbuf[7] = { '<', '0', 'x', hex[ch >> 4], hex[ch & 15], '>', 0 };
                int32_t bt = lookup_str(t, bbuf, 6);
                if (bt >= 0) emit_token(bt, out, cap, n_out);
            }
        }
    }
    if (id != s_id) free(id);
    return 0;
}

static int encode_plain_spm(const xellm_tok *t, const char *s, int len, int32_t *out, int cap, int *n_out) {
    if (len <= 0) return 0;
    size_t max_esc = (size_t)len * 3 + 1;
    char sbuf[1536];
    char *esc = max_esc <= sizeof sbuf ? sbuf : malloc(max_esc);
    if (!esc) return -1;
    int elen = 0;
    for (int i = 0; i < len; i++) {
        if (s[i] == ' ') {
            esc[elen++] = '\xE2'; esc[elen++] = '\x96'; esc[elen++] = '\x81';
        } else {
            esc[elen++] = s[i];
        }
    }
    int off = 0;
    while (off < elen) {
        int is_nl = (esc[off] == '\n');
        int end = off + 1;
        while (end < elen && (esc[end] == '\n') == is_nl) end++;
        if (encode_chunk_spm(t, esc + off, end - off, out, cap, n_out) < 0) {
            if (esc != sbuf) free(esc);
            return -1;
        }
        off = end;
    }
    if (esc != sbuf) free(esc);
    return 0;
}

static int encode_plain(const xellm_tok *t, const char *s, int len, int32_t *out, int cap, int *n_out) {
    if (t->spm_bpe) return encode_plain_spm(t, s, len, out, cap, n_out);
    int off = 0;
    while (off < len) {
        int clen = t->gpt4o ? next_chunk_len_gpt4o(s + off, len - off)
                            : next_chunk_len(s + off, len - off, t->single_digit);
        if (clen <= 0) clen = 1;
        if (encode_chunk(t, s + off, clen, out, cap, n_out) < 0) return -1;
        off += clen;
    }
    return 0;
}

int xellm_tok_encode(const xellm_tok *t, const char *text, int len, int parse_special, int32_t *out, int cap) {
    if (!t || !text) return -1;
    if (len < 0) len = (int)strlen(text);
    int n_out = 0, off = 0, plain_start = 0;
    if (!parse_special || t->n_specs == 0) {
        if (encode_plain(t, text, len, out, cap, &n_out) < 0) return -1;
        return n_out;
    }
    while (off < len) {
        int matched = -1;
        if (t->spec_start[(uint8_t)text[off]]) {
            for (int i = 0; i < t->n_specs; i++) {
                uint32_t sl = t->specs[i].len;
                if ((int)sl <= len - off && !memcmp(text + off, t->specs[i].s, sl)) {
                    matched = i;
                    break;
                }
            }
        }
        if (matched >= 0) {
            if (off > plain_start) {
                if (encode_plain(t, text + plain_start, off - plain_start, out, cap, &n_out) < 0) return -1;
            }
            if (n_out < cap) out[n_out] = t->specs[matched].id;
            n_out++;
            off += (int)t->specs[matched].len;
            plain_start = off;
        } else {
            off++;
        }
    }
    if (off > plain_start) {
        if (encode_plain(t, text + plain_start, off - plain_start, out, cap, &n_out) < 0) return -1;
    }
    return n_out;
}

static int hex_nibble(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'A' && ch <= 'F') return 10 + ch - 'A';
    if (ch >= 'a' && ch <= 'f') return 10 + ch - 'a';
    return -1;
}

int xellm_tok_decode(const xellm_tok *t, int32_t id, int skip_special, char *out, int cap) {
    if (!t || id < 0 || id >= t->n_vocab) return -1;
    const tok_entry *e = &t->vocab[id];
    if (skip_special && e->type == 3) {
        if (cap > 0) out[0] = 0;
        return 0;
    }
    if (e->type == 6 && e->len == 6 && e->s[0] == '<' && e->s[1] == '0' && e->s[2] == 'x' && e->s[5] == '>') {
        int hi = hex_nibble(e->s[3]), lo = hex_nibble(e->s[4]);
        if (hi >= 0 && lo >= 0) {
            if (cap > 1) out[0] = (char)(uint8_t)((hi << 4) | lo);
            if (cap > 0) out[cap > 1 ? 1 : 0] = 0;
            return 1;
        }
    }
    if (e->type >= 3 && e->type != 6) {
        int n = (int)e->len;
        if (cap > 0) {
            int cpy = n < cap - 1 ? n : cap - 1;
            memcpy(out, e->s, (size_t)cpy);
            out[cpy] = 0;
        }
        return n;
    }
    int n_out = 0, off = 0, len = (int)e->len;
    if (t->spm_bpe) {
        while (off < len) {
            if (off + 3 <= len && (uint8_t)e->s[off] == 0xE2 && (uint8_t)e->s[off + 1] == 0x96 && (uint8_t)e->s[off + 2] == 0x81) {
                if (n_out + 1 < cap) out[n_out] = ' ';
                n_out++;
                off += 3;
            } else {
                if (n_out + 1 < cap) out[n_out] = e->s[off];
                n_out++;
                off++;
            }
        }
        if (cap > 0) out[n_out < cap ? n_out : cap - 1] = 0;
        return n_out;
    }
    while (off < len) {
        uint32_t cp; int adv = utf8_next(e->s + off, len - off, &cp);
        off += adv;
        if (cp < 512 && t->u2b[cp] >= 0) {
            if (n_out + 1 < cap) out[n_out] = (char)(uint8_t)t->u2b[cp];
            n_out++;
        } else {
            for (int k = 0; k < adv; k++) {
                if (n_out + 1 < cap) out[n_out] = e->s[off - adv + k];
                n_out++;
            }
        }
    }
    if (cap > 0) out[n_out < cap ? n_out : cap - 1] = 0;
    return n_out;
}
