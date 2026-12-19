#include "engine_int.h"

#include <string.h>

void xellm_engine_set_profile(xellm_engine *e, int enable) { if (e) e->prof_on = enable != 0; }
void xellm_engine_reset_profile(xellm_engine *e) {
    if (!e) return;
    memset(e->prof, 0, sizeof e->prof);
    memset(e->q4_prof, 0, sizeof e->q4_prof);
    memset(&e->mtp_prof, 0, sizeof e->mtp_prof);
    memset(e->ffn_prof, 0, sizeof e->ffn_prof);
    memset(&e->ink_moe_prof, 0, sizeof e->ink_moe_prof);
}
static void print_batch_hist(FILE *out, const char *label, const int *hist) {
    fprintf(out, "%s", label);
    for (int i = 1; i <= 16; i++) if (hist[i]) fprintf(out, " %d:%d", i, hist[i]);
    fprintf(out, "\n");
}

void xellm_engine_print_profile(const xellm_engine *e, FILE *out) {
    if (!e || !out) return;
    fprintf(out, "  mtp phases ms: draft=%.3f verify=%.3f rollback=%.3f accept=%.3f fallback=%.3f\n",
            e->mtp_prof.draft_wall*1000, e->mtp_prof.verify_wall*1000, e->mtp_prof.rollback_wall*1000,
            e->mtp_prof.accept_wall*1000, e->mtp_prof.forward_wall*1000);
    fprintf(out, "  mtp nested ms: nextn_trunk=%.3f nextn_head=%.3f selection=%.3f replay=%.3f commit=%.3f replay_calls=%d replay_tokens=%d\n",
            (e->mtp_prof.qwen_total-e->mtp_prof.qwen_head)*1000, e->mtp_prof.qwen_head*1000,
            e->mtp_prof.selection*1000, e->mtp_prof.replay*1000, e->mtp_prof.commit*1000, e->mtp_prof.replay_calls, e->mtp_prof.replay_tokens);
    print_batch_hist(out, "  nextn batch sizes:", e->mtp_prof.qwen_batch);
    for (int role = 0; role < 2; role++) for (int n = 1; n <= 16; n++) {
        if (!e->ffn_prof[role][n].calls) continue;
        fprintf(out, "  ffn detail: role=%s n=%d calls=%d matrices=%d in=%d out=%d prep_ms=%.3f gemm_ms=%.3f weight_bytes=%llu\n",
                role ? "down" : "gate_up", n, e->ffn_prof[role][n].calls,
                e->ffn_prof[role][n].matrices, e->ffn_prof[role][n].in, e->ffn_prof[role][n].out,
                e->ffn_prof[role][n].prep*1000, e->ffn_prof[role][n].gemm*1000,
                e->ffn_prof[role][n].weight_bytes);
    }
    if (e->mtp_prof.drafts) {
        fprintf(out, "  profile mtp: %d draft calls, %d drafted; %d accept calls, %d accepted (excluding input token)\n", e->mtp_prof.drafts, e->mtp_prof.draft_tokens, e->mtp_prof.accepts, e->mtp_prof.accepted_tokens);
        fprintf(out, "    assistant=%.2f ms  assistant_head=%.2f ms  verify_trunk=%.2f ms  verify_head=%.2f ms (totals)\n", 1000 * e->mtp_prof.assistant, 1000 * e->mtp_prof.assistant_head, 1000 * (e->mtp_prof.verify - e->mtp_prof.verify_head), 1000 * e->mtp_prof.verify_head);
        print_batch_hist(out, "    verify batch sizes:", e->mtp_prof.verify_batch);
        fprintf(out, "    timings are wall time; assistant includes pre-projection and layers; verify trunk includes bookkeeping.\n");
    }
    if (e->mtp_prof.dspark_rounds > 0) {
        double inv_r = 1000.0 / e->mtp_prof.dspark_rounds;
        fprintf(out, "  dspark rounds=%d  ingest=%.2f ms (%.2f/rnd)  backbone=%.2f ms (%.2f/rnd)  head=%.2f ms (%.2f/rnd)  markov=%.2f ms (%.2f/rnd)\n",
                e->mtp_prof.dspark_rounds,
                e->mtp_prof.dspark_ingest * 1000.0, e->mtp_prof.dspark_ingest * inv_r,
                e->mtp_prof.dspark_backbone * 1000.0, e->mtp_prof.dspark_backbone * inv_r,
                e->mtp_prof.dspark_head * 1000.0, e->mtp_prof.dspark_head * inv_r,
                e->mtp_prof.dspark_markov * 1000.0, e->mtp_prof.dspark_markov * inv_r);
        print_batch_hist(out, "    verify batch sizes:", e->mtp_prof.verify_batch);
    }
        for (int m = 1; m >= 0; m--) {
            if (!e->prof[m].calls) continue;
            const double inv = 1000.0 / e->prof[m].calls;
            const double tot = (e->prof[m].embed + e->prof[m].norm_q + e->prof[m].mm_conv + e->prof[m].conv +
                                e->prof[m].mm_attn + e->prof[m].qk_prep + e->prof[m].attn_swa + e->prof[m].attn_glob +
                                e->prof[m].mm_ffn + e->prof[m].silu_q + e->prof[m].postnorm + e->prof[m].head) * inv;
            fprintf(out, "  profile %s (%d calls, %d toks, %.2f ms/call):\n"
                         "    mm_ffn=%6.2f ms (%4.1f%%)  mm_conv=%5.2f ms (%4.1f%%)  mm_attn=%5.2f ms (%4.1f%%)  head=%5.2f ms (%4.1f%%)\n"
                         "    attn_g=%6.2f ms (%4.1f%%)  attn_sw=%5.2f ms (%4.1f%%)  conv=%5.2f ms  qk=%5.2f ms  down=%5.2f ms  norm=%5.2f ms\n",
                    m ? "pp" : "tg", e->prof[m].calls, e->prof[m].toks, tot,
                    e->prof[m].mm_ffn * inv, 100.0 * e->prof[m].mm_ffn * inv / tot,
                    e->prof[m].mm_conv * inv, 100.0 * e->prof[m].mm_conv * inv / tot,
                    e->prof[m].mm_attn * inv, 100.0 * e->prof[m].mm_attn * inv / tot,
                    e->prof[m].head * inv, 100.0 * e->prof[m].head * inv / tot,
                    e->prof[m].attn_glob * inv, 100.0 * e->prof[m].attn_glob * inv / tot,
                    e->prof[m].attn_swa * inv, 100.0 * e->prof[m].attn_swa * inv / tot,
                    e->prof[m].conv * inv, e->prof[m].qk_prep * inv,
                    e->prof[m].silu_q * inv, e->prof[m].postnorm * inv);
        }
        for (int m = 1; m >= 0; m--) {
            if (!e->q4_prof[m].calls) continue;
            const double inv = 1000.0 / e->q4_prof[m].calls;
            const double tot = (e->q4_prof[m].hc + e->q4_prof[m].ple + e->q4_prof[m].gdn +
                                e->q4_prof[m].qsa + e->q4_prof[m].moe_route + e->q4_prof[m].moe_exps +
                                e->q4_prof[m].shexp + e->q4_prof[m].head) * inv;
            fprintf(out, "  profile q4 %s (%d calls, %d toks, %.2f ms/call):\n"
                         "    hc=%6.2f ms (%4.1f%%)  ple=%5.2f ms (%4.1f%%)  gdn=%5.2f ms (%4.1f%%)  qsa=%5.2f ms (%4.1f%%)\n"
                         "    moe_route=%5.2f ms (%4.1f%%)  moe_exps=%6.2f ms (%4.1f%%)  shexp=%5.2f ms (%4.1f%%)  head=%5.2f ms (%4.1f%%)\n",
                    m ? "pp" : "tg", e->q4_prof[m].calls, e->q4_prof[m].toks, tot,
                    e->q4_prof[m].hc * inv, 100.0 * e->q4_prof[m].hc * inv / tot,
                    e->q4_prof[m].ple * inv, 100.0 * e->q4_prof[m].ple * inv / tot,
                    e->q4_prof[m].gdn * inv, 100.0 * e->q4_prof[m].gdn * inv / tot,
                    e->q4_prof[m].qsa * inv, 100.0 * e->q4_prof[m].qsa * inv / tot,
                    e->q4_prof[m].moe_route * inv, 100.0 * e->q4_prof[m].moe_route * inv / tot,
                    e->q4_prof[m].moe_exps * inv, 100.0 * e->q4_prof[m].moe_exps * inv / tot,
                    e->q4_prof[m].shexp * inv, 100.0 * e->q4_prof[m].shexp * inv / tot,
                    e->q4_prof[m].head * inv, 100.0 * e->q4_prof[m].head * inv / tot);
        }
    if (e->ink_moe_prof.n_exps > 0) {
        const double calls = e->ink_moe_prof.calls > 0 ? (double)e->ink_moe_prof.calls : 1.0;
        fprintf(out, "  ink_moe_gpu: calls=%d n_batches=%d (%.1f/call) n_exps=%d (%.1f/call)  repack_ms=%.2f  act_pack_ms=%.2f  gpu_moe_ms=%.2f\n",
                e->ink_moe_prof.calls,
                e->ink_moe_prof.n_batches, e->ink_moe_prof.n_batches / calls,
                e->ink_moe_prof.n_exps, e->ink_moe_prof.n_exps / calls,
                e->ink_moe_prof.repack * 1000.0,
                e->ink_moe_prof.act_pack * 1000.0,
                e->ink_moe_prof.gpu_moe * 1000.0);
    }
}
