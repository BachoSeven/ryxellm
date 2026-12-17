#define _GNU_SOURCE
#include "check.h"
#include "memtree.h"
#include "tools.h"
#include "chat_fmt.h"
#include "synth.h"
#include "engine.h"
#include "model.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void test_path_ids_and_branching(void) {
    xellm_memtree *mt = memtree_new();
    CHECK(mt != NULL);
    CHECK(memtree_cur_node(mt) == 0);
    CHECK(strcmp(memtree_get_node(mt, 0)->path_id, "0") == 0);

    /* Linear trunk 1..10 */
    for (int i = 1; i <= 10; i++) {
        int idx = memtree_push_child(mt);
        CHECK(idx == i);
        char expected[16];
        snprintf(expected, sizeof(expected), "%d", i);
        CHECK(strcmp(memtree_get_node(mt, idx)->path_id, expected) == 0);
        CHECK(memtree_get_node(mt, idx)->is_active == 1);
    }

    /* Checkpoint at 10 -> next child is 10-1.1, then 10-1.2 */
    char out[512];
    CHECK(memtree_exec_checkpoint(mt, "solve/tries", "try 3 methods", out, sizeof(out)) == 0);
    CHECK(strcmp(out, "ok: checkpoint 'solve/tries' saved at node 10. note='try 3 methods'") == 0);

    int b1_1 = memtree_push_child(mt);
    CHECK(strcmp(memtree_get_node(mt, b1_1)->path_id, "10-1.1") == 0);
    CHECK(memtree_get_node(mt, b1_1)->is_branch_root == 1);

    char marker[256];
    memtree_format_marker(mt, b1_1, NULL, NULL, marker, sizeof(marker));
    CHECK(strcmp(marker, "[memtree] node=10-1.1 (branch #1 of 'solve/tries')") == 0);

    int b1_2 = memtree_push_child(mt);
    CHECK(strcmp(memtree_get_node(mt, b1_2)->path_id, "10-1.2") == 0);
    CHECK(memtree_get_node(mt, b1_2)->is_branch_root == 0);
    memtree_format_marker(mt, b1_2, NULL, NULL, marker, sizeof(marker));
    CHECK(strcmp(marker, "[memtree] node=10-1.2") == 0);

    /* Simulate rewinding to 10 (without real ckpt here, just test path IDs via dummy or apply) */
    /* We'll test full ckpt rewind separately; here attach NULL? No, validate requires ck != NULL.
     * So let's test un-checkpointed trunk rewind & nested branching using a tiny real ckpt or
     * by testing memtree_find_node on the tree. */
    CHECK(memtree_find_node(mt, "0") == 0);
    CHECK(memtree_find_node(mt, "root") == 0);
    CHECK(memtree_find_node(mt, "solve/tries") == 10);
    CHECK(memtree_find_node(mt, "10-1") == b1_1);
    CHECK(memtree_find_node(mt, "10-1.1") == b1_1);
    CHECK(memtree_find_node(mt, "10-1.2") == b1_2);

    /* Invalid checkpoint names */
    CHECK(memtree_exec_checkpoint(mt, "", NULL, out, sizeof(out)) != 0);
    CHECK(memtree_exec_checkpoint(mt, "bad name", NULL, out, sizeof(out)) != 0);
    CHECK(memtree_exec_checkpoint(mt, "/leading", NULL, out, sizeof(out)) != 0);
    CHECK(memtree_exec_checkpoint(mt, "a//b", NULL, out, sizeof(out)) != 0);

    memtree_free(mt);
}

static void test_real_ckpt_branching_and_eviction(void) {
    char tmpl[] = "/tmp/xellm_memtree_XXXXXX.gguf";
    /* mkstemps for .gguf suffix */
    int fd = mkstemps(tmpl, 5);
    CHECK(fd >= 0);
    close(fd);

    char err[256];
    synth_spec sp = synth_spec_tiny();
    CHECK(synth_write(tmpl, &sp, err, sizeof(err)) == 0);

    xellm_model m;
    CHECK(xellm_model_open(&m, tmpl, err, sizeof(err)) == 0);
    xellm_engine *e = xellm_engine_new(&m, 2, 32, 0);
    CHECK(e != NULL);
    xellm_session *s = xellm_session_new(e, 256);
    CHECK(s != NULL);

    xellm_memtree *mt = memtree_new();
    CHECK(mt != NULL);

    xellm_sampler samp;
    xellm_sampler_init(&samp, 0.0f, 1, 1.0f, 0.0f, 1.0f, 64, 42);

    /* Feed 10 trunk turns (2 tokens each) and attach checkpoints */
    int32_t tok_seq[2] = {1, 2};
    float *logits_ref = (float *)malloc((size_t)sp.n_vocab * sizeof(float));
    float *logits_cur = (float *)malloc((size_t)sp.n_vocab * sizeof(float));
    CHECK(logits_ref && logits_cur);

    memtree_attach_ckpt(mt, 0, xellm_ckpt_save(s), &samp, 0, xellm_session_pos(s), 1);

    for (int i = 1; i <= 10; i++) {
        int nidx = memtree_push_child(mt);
        CHECK(nidx == i);
        tok_seq[0] = (i * 3) % sp.n_vocab;
        tok_seq[1] = (i * 5 + 1) % sp.n_vocab;
        CHECK(xellm_forward(s, tok_seq, 2, (i == 10) ? logits_ref : NULL) == 0);
        xellm_sampler_accept_many(&samp, tok_seq, 2);
        char user_buf[64];
        snprintf(user_buf, sizeof(user_buf), "trunk turn %d", i);
        memtree_set_user(mt, nidx, user_buf);
        memtree_append_answer(mt, nidx, "trunk answer", 12);
        memtree_attach_ckpt(mt, nidx, xellm_ckpt_save(s), &samp, i * 2, xellm_session_pos(s), 0);
    }

    /* Checkpoint node 10 */
    char out[1024];
    CHECK(memtree_exec_checkpoint(mt, "solve/tries", NULL, out, sizeof(out)) == 0);
    int node10 = 10;
    CHECK(memtree_get_node(mt, node10)->pinned == 1);

    /* Feed one more token at 10-1.1 and 10-1.2 */
    int n_10_1_1 = memtree_push_child(mt);
    CHECK(strcmp(memtree_get_node(mt, n_10_1_1)->path_id, "10-1.1") == 0);
    memtree_set_user(mt, n_10_1_1, "attempt 1 step 1");
    memtree_append_think(mt, n_10_1_1, "trying approach A with ALPHA_KEY", 32);
    memtree_append_answer(mt, n_10_1_1, "answer A failed", 15);
    int32_t t_a[2] = {10, 11};
    CHECK(xellm_forward(s, t_a, 2, NULL) == 0);
    memtree_attach_ckpt(mt, n_10_1_1, xellm_ckpt_save(s), &samp, 22, xellm_session_pos(s), 0);

    int n_10_1_2 = memtree_push_child(mt);
    CHECK(strcmp(memtree_get_node(mt, n_10_1_2)->path_id, "10-1.2") == 0);
    memtree_append_answer(mt, n_10_1_2, "answer A2", 9);
    int32_t t_a2[2] = {12, 13};
    CHECK(xellm_forward(s, t_a2, 2, NULL) == 0);
    memtree_attach_ckpt(mt, n_10_1_2, xellm_ckpt_save(s), &samp, 24, xellm_session_pos(s), 0);

    size_t bytes_before_rewind = mt->ckpt_bytes_total;
    CHECK(bytes_before_rewind > 0);

    /* Rewind to "solve/tries" (node 10) -> creates 10-2.1 */
    int tidx = -1;
    CHECK(memtree_validate_rewind(mt, "solve/tries", &tidx, err, sizeof(err)) == 0);
    CHECK(tidx == node10);

    xellm_ckpt *ck_rest = NULL;
    xellm_sampler sp_rest;
    int hist_len = 0;
    char from_path[64];
    CHECK(memtree_apply_rewind(mt, tidx, "approach A\nfailed", &ck_rest, &sp_rest, &hist_len, from_path, sizeof(from_path)) == 0);
    CHECK(strcmp(from_path, "10-1.2") == 0);
    CHECK(mt->ckpt_bytes_total < bytes_before_rewind);
    CHECK(memtree_get_node(mt, n_10_1_1)->is_active == 0);
    CHECK(memtree_get_node(mt, n_10_1_1)->ck == NULL);
    CHECK(memtree_get_node(mt, n_10_1_2)->is_active == 0);
    CHECK(memtree_get_node(mt, n_10_1_2)->ck == NULL);
    /* Text of abandoned branch must remain intact */
    CHECK(strstr(memtree_get_node(mt, n_10_1_1)->think_text, "ALPHA_KEY") != NULL);

    /* Restore session and verify bit-for-bit identical logits on next token */
    CHECK(xellm_ckpt_restore(s, ck_rest) == 0);
    CHECK(xellm_session_pos(s) == 20);
    int32_t probe_tok = 77;
    /* Wait: logits_ref was after tok_seq at node 10. Let's check probe_tok from restored state vs a second restore */
    CHECK(xellm_forward(s, &probe_tok, 1, logits_ref) == 0);

    int n_10_2_1 = memtree_push_child(mt);
    CHECK(strcmp(memtree_get_node(mt, n_10_2_1)->path_id, "10-2.1") == 0);
    char r_from[64], r_note[168], marker[256];
    memtree_consume_rewind_info(mt, r_from, sizeof(r_from), r_note, sizeof(r_note));
    memtree_format_marker(mt, n_10_2_1, r_from, r_note, marker, sizeof(marker));
    CHECK(strcmp(marker, "[memtree] REWOUND to 'solve/tries' (node 10). Now on node=10-2.1 (branch #2, after 10-1.2). Do NOT repeat prior branches. Note: approach A failed") == 0);

    memtree_attach_ckpt(mt, n_10_2_1, xellm_ckpt_save(s), &samp, 21, xellm_session_pos(s), 0);

    /* Rewind again to "10" -> creates 10-3.1, and verify bit-for-bit identical logits for probe_tok */
    CHECK(memtree_validate_rewind(mt, "10", &tidx, err, sizeof(err)) == 0);
    CHECK(memtree_apply_rewind(mt, tidx, NULL, &ck_rest, &sp_rest, &hist_len, NULL, 0) == 0);
    CHECK(xellm_ckpt_restore(s, ck_rest) == 0);
    CHECK(xellm_forward(s, &probe_tok, 1, logits_cur) == 0);
    CHECK(memcmp(logits_ref, logits_cur, (size_t)sp.n_vocab * sizeof(float)) == 0);

    int n_10_3_1 = memtree_push_child(mt);
    CHECK(strcmp(memtree_get_node(mt, n_10_3_1)->path_id, "10-3.1") == 0);
    memtree_attach_ckpt(mt, n_10_3_1, xellm_ckpt_save(s), &samp, 21, xellm_session_pos(s), 0);

    /* Linear continuation -> 10-3.2, then nested branch -> 10-3.2-1.1 */
    int n_10_3_2 = memtree_push_child(mt);
    CHECK(strcmp(memtree_get_node(mt, n_10_3_2)->path_id, "10-3.2") == 0);
    memtree_attach_ckpt(mt, n_10_3_2, xellm_ckpt_save(s), &samp, 21, xellm_session_pos(s), 0);
    CHECK(memtree_exec_checkpoint(mt, "nested/sub", NULL, out, sizeof(out)) == 0);
    int n_nested = memtree_push_child(mt);
    CHECK(strcmp(memtree_get_node(mt, n_nested)->path_id, "10-3.2-1.1") == 0);

    /* Reject rewinding to abandoned sibling 10-1.1 */
    CHECK(memtree_validate_rewind(mt, "10-1.1", &tidx, err, sizeof(err)) != 0);
    CHECK(strstr(err, "not an ancestor") != NULL);
    CHECK(strstr(err, "mem_read") != NULL);

    /* Un-checkpointed trunk rewind: rewind to "7" -> creates "7-2.1" */
    CHECK(memtree_validate_rewind(mt, "7", &tidx, err, sizeof(err)) == 0);
    CHECK(memtree_apply_rewind(mt, tidx, NULL, &ck_rest, &sp_rest, &hist_len, NULL, 0) == 0);
    int n_7_2_1 = memtree_push_child(mt);
    CHECK(strcmp(memtree_get_node(mt, n_7_2_1)->path_id, "7-2.1") == 0);

    /* Test RAM budget eviction: set tight budget = 2 * single ckpt size */
    size_t one_ck = memtree_get_node(mt, 0)->ck_bytes;
    CHECK(one_ck > 0);
    memtree_set_ckpt_budget(mt, one_ck * 2);
    /* Attach a new ckpt to trigger eviction of oldest non-pinned, non-tip, non-parent-of-tip */
    CHECK(xellm_ckpt_restore(s, memtree_get_node(mt, 7)->ck) == 0);
    memtree_attach_ckpt(mt, n_7_2_1, xellm_ckpt_save(s), &samp, 14, xellm_session_pos(s), 0);
    /* Root (0) is pinned so it MUST still have ck */
    CHECK(memtree_get_node(mt, 0)->ck != NULL);
    /* Node 1 (oldest prior user turn) should have been evicted, while its text remains */
    CHECK(memtree_get_node(mt, 1)->ck == NULL);
    CHECK(strcmp(memtree_get_node(mt, 1)->user_text, "trunk turn 1") == 0);

    /* Active turn's user_node MUST survive eviction while intermediate non-user steps are evicted first */
    memtree_set_ckpt_budget(mt, one_ck * 4);
    int u_cur = memtree_push_child(mt);
    memtree_set_user(mt, u_cur, "compact me");
    memtree_attach_ckpt(mt, u_cur, xellm_ckpt_save(s), &samp, 14, xellm_session_pos(s), 0);
    int t1 = memtree_push_child(mt);
    memtree_attach_ckpt(mt, t1, xellm_ckpt_save(s), &samp, 14, xellm_session_pos(s), 0);
    int t2 = memtree_push_child(mt);
    memtree_attach_ckpt(mt, t2, xellm_ckpt_save(s), &samp, 14, xellm_session_pos(s), 0);
    int t3 = memtree_push_child(mt);
    memtree_attach_ckpt(mt, t3, xellm_ckpt_save(s), &samp, 14, xellm_session_pos(s), 0);
    int t4 = memtree_push_child(mt);
    memtree_attach_ckpt(mt, t4, xellm_ckpt_save(s), &samp, 14, xellm_session_pos(s), 0);
    CHECK(memtree_get_node(mt, u_cur)->ck != NULL);
    CHECK(memtree_get_node(mt, t1)->ck == NULL);
    CHECK(memtree_validate_rewind(mt, memtree_get_node(mt, u_cur)->path_id, &tidx, err, sizeof(err)) == 0);
    CHECK(tidx == u_cur);

    /* Test max_rewinds_per_turn enforcement */
    memtree_set_max_rewinds(mt, 3);
    CHECK(memtree_validate_rewind(mt, "0", &tidx, err, sizeof(err)) != 0);
    CHECK(strstr(err, "rewind limit") != NULL);
    memtree_begin_user_turn(mt);
    CHECK(memtree_validate_rewind(mt, "0", &tidx, err, sizeof(err)) == 0);

    /* Test invalidate_all_ckpts */
    memtree_invalidate_all_ckpts(mt);
    CHECK(mt->ckpt_bytes_total == 0);
    CHECK(memtree_get_node(mt, 0)->ck == NULL);
    CHECK(memtree_validate_rewind(mt, "0", &tidx, err, sizeof(err)) != 0);

    free(logits_ref);
    free(logits_cur);
    memtree_free(mt);
    xellm_session_free(s);
    xellm_engine_free(e);
    xellm_model_close(&m);
    unlink(tmpl);
}

static void test_read_and_grep(void) {
    xellm_memtree *mt = memtree_new();
    CHECK(mt != NULL);

    int n1 = memtree_push_child(mt);
    memtree_set_user(mt, n1, "How do we factor 91?");
    memtree_append_think(mt, n1, "91 = 7 * 13", 11);
    memtree_append_answer(mt, n1, "The factors are 7 and 13.", 25);

    int n2 = memtree_push_child(mt);
    memtree_set_user(mt, n2, "Now check 143.");
    memtree_append_think(mt, n2, "143 = 11 * 13", 13);
    memtree_append_answer(mt, n2, "The factors are 11 and 13.", 26);

    char out[2048];
    /* Tree outline */
    CHECK(memtree_exec_read(mt, "tree", 1, 2, NULL, 1200, 0, out, sizeof(out)) == 0);
    CHECK(strstr(out, "Tree (3 nodes") != NULL);
    CHECK(strstr(out, "- 1 [active]") != NULL);
    CHECK(strstr(out, "- 2 [active] *cur") != NULL);

    /* Negative start */
    CHECK(memtree_exec_read(mt, "1", -1, 1, "user,answer", 1200, 0, out, sizeof(out)) == 0);
    CHECK(strstr(out, "=== node 2") != NULL);
    CHECK(strstr(out, "143") != NULL);
    CHECK(strstr(out, "=== node 1") == NULL);

    /* Parts filtering */
    CHECK(memtree_exec_read(mt, "1", 1, 1, "think", 1200, 0, out, sizeof(out)) == 0);
    CHECK(strstr(out, "91 = 7 * 13") != NULL);
    CHECK(strstr(out, "How do we factor") == NULL);

    /* Pagination */
    CHECK(memtree_exec_read(mt, "1", 1, 2, "all", 100, 0, out, sizeof(out)) == 0);
    CHECK(strstr(out, "truncated at 100/") != NULL);
    CHECK(strstr(out, "char_offset=100") != NULL);

    /* Grep */
    CHECK(memtree_exec_grep(mt, "11 \\* 13", "active", "think", 10, 120, 0, out, sizeof(out)) == 0);
    CHECK(strstr(out, "[2 | think |") != NULL);

    /* Case-insensitive grep */
    CHECK(memtree_exec_grep(mt, "FACTORS", "all", "answer", 10, 120, 1, out, sizeof(out)) == 0);
    CHECK(strstr(out, "[1 | answer |") != NULL);
    CHECK(strstr(out, "[2 | answer |") != NULL);

    /* Bad regex */
    CHECK(memtree_exec_grep(mt, "[unclosed", "all", NULL, 10, 120, 0, out, sizeof(out)) != 0);
    CHECK(strstr(out, "invalid regex") != NULL);

    /* Pretty tree */
    CHECK(memtree_render_tree_pretty(mt, 0, out, sizeof(out)) > 0);
    CHECK(strstr(out, "2 *") != NULL);

    memtree_free(mt);
}

static void test_schemas_and_tools_dispatch(void) {
    xellm_chat_style styles[] = {
        XELLM_CHAT_CHATML, XELLM_CHAT_GEMMA4, XELLM_CHAT_QWEN35, XELLM_CHAT_INKLING2, XELLM_CHAT_QWEN4
    };
    const char *names[] = {"mem_checkpoint", "rewind", "mem_read", "mem_grep"};

    for (int i = 0; i < 5; i++) {
        const char *sm = tools_schema_for_style(styles[i], XELLM_TOOLS_MEMTREE);
        CHECK(sm != NULL && *sm != '\0');
        for (int j = 0; j < 4; j++) {
            CHECK(strstr(sm, names[j]) != NULL);
        }

        const char *sall = tools_schema_for_style(styles[i], XELLM_TOOLS_READ | XELLM_TOOLS_WRITE | XELLM_TOOLS_MEMTREE);
        CHECK(sall != NULL && *sall != '\0');
        CHECK(strstr(sall, "read") != NULL);
        CHECK(strstr(sall, "write_file") != NULL);
        for (int j = 0; j < 4; j++) {
            CHECK(strstr(sall, names[j]) != NULL);
        }

        if (styles[i] == XELLM_CHAT_CHATML || styles[i] == XELLM_CHAT_QWEN35 || styles[i] == XELLM_CHAT_QWEN4) {
            CHECK(strstr(sall, "<tools>") != NULL);
            CHECK(strstr(sall, "</tools>") != NULL);
        } else if (styles[i] == XELLM_CHAT_INKLING2) {
            size_t len = strlen(sall);
            CHECK(sall[0] == '[' && sall[len - 1] == ']');
        } else if (styles[i] == XELLM_CHAT_GEMMA4) {
            CHECK(strstr(sall, "<|tool>declaration:mem_grep") != NULL);
            size_t len = strlen(sall);
            CHECK(len >= 7 && strcmp(sall + len - 7, "<tool|>") == 0);
        }
    }

    CHECK(tools_memtree_sys_guide() != NULL && strstr(tools_memtree_sys_guide(), "mem_checkpoint") != NULL);

    /* Dispatch via tools_execute */
    xellm_memtree *mt = memtree_new();
    int n1 = memtree_push_child(mt);
    memtree_set_user(mt, n1, "hello memtree");
    tools_set_memtree(mt);
    tools_set_flags(XELLM_TOOLS_MEMTREE);

    char out[2048];
    tool_call tc = {0};
    tool_call_set_func(&tc, "mem_checkpoint", 14);
    tool_call_add_param(&tc, "name", 4, "plan/root", 9);
    CHECK(tools_execute(&tc, out, sizeof(out)) == 0);
    CHECK(strstr(out, "plan/root") != NULL);
    tool_call_free(&tc);

    memset(&tc, 0, sizeof(tc));
    tool_call_set_func(&tc, "mem_read", 8);
    tool_call_add_param(&tc, "path", 4, "tree", 4);
    CHECK(tools_execute(&tc, out, sizeof(out)) == 0);
    CHECK(strstr(out, "plan/root") != NULL);
    tool_call_free(&tc);

    memset(&tc, 0, sizeof(tc));
    tool_call_set_func(&tc, "mem_grep", 8);
    tool_call_add_param(&tc, "pattern", 7, "hello", 5);
    CHECK(tools_execute(&tc, out, sizeof(out)) == 0);
    CHECK(strstr(out, "hello memtree") != NULL);
    tool_call_free(&tc);

    memset(&tc, 0, sizeof(tc));
    tool_call_set_func(&tc, "rewind", 6);
    tool_call_add_param(&tc, "target", 6, "0", 1);
    CHECK(tools_execute(&tc, out, sizeof(out)) != 0);
    CHECK(strstr(out, "chat loop") != NULL);
    tool_call_free(&tc);

    tools_set_memtree(NULL);
    tools_set_flags(XELLM_TOOLS_READ);
    memtree_free(mt);
}

static void test_modes_and_long_rewind_note(void) {
    /* 1. memtree_mode_parse and memtree_mode_name */
    xellm_memtree_mode mm = XELLM_MEMTREE_MODE_EXPLORE;
    CHECK(memtree_mode_parse("normal", &mm) == 0 && mm == XELLM_MEMTREE_MODE_NORMAL);
    CHECK(memtree_mode_parse("NORMAL", &mm) == 0 && mm == XELLM_MEMTREE_MODE_NORMAL);
    CHECK(memtree_mode_parse("task", &mm) == 0 && mm == XELLM_MEMTREE_MODE_TASK);
    CHECK(memtree_mode_parse("TaSk", &mm) == 0 && mm == XELLM_MEMTREE_MODE_TASK);
    CHECK(memtree_mode_parse("compact", &mm) == 0 && mm == XELLM_MEMTREE_MODE_COMPACT);
    CHECK(memtree_mode_parse("COMPACT", &mm) == 0 && mm == XELLM_MEMTREE_MODE_COMPACT);
    CHECK(memtree_mode_parse("explore", &mm) == 0 && mm == XELLM_MEMTREE_MODE_EXPLORE);
    CHECK(memtree_mode_parse("Explore", &mm) == 0 && mm == XELLM_MEMTREE_MODE_EXPLORE);

    CHECK(memtree_mode_parse(NULL, &mm) == -1);
    CHECK(memtree_mode_parse("", &mm) == -1);
    CHECK(memtree_mode_parse("bogus", &mm) == -1);
    CHECK(memtree_mode_parse("normal", NULL) == -1);

    CHECK(strcmp(memtree_mode_name(XELLM_MEMTREE_MODE_NORMAL), "normal") == 0);
    CHECK(strcmp(memtree_mode_name(XELLM_MEMTREE_MODE_TASK), "task") == 0);
    CHECK(strcmp(memtree_mode_name(XELLM_MEMTREE_MODE_COMPACT), "compact") == 0);
    CHECK(strcmp(memtree_mode_name(XELLM_MEMTREE_MODE_EXPLORE), "explore") == 0);
    CHECK(strcmp(memtree_mode_name((xellm_memtree_mode)99), "normal") == 0);

    /* 2. Mode-aware system prompt guides */
    const char *g_norm = tools_memtree_sys_guide_for(XELLM_MEMTREE_MODE_NORMAL);
    const char *g_task = tools_memtree_sys_guide_for(XELLM_MEMTREE_MODE_TASK);
    const char *g_comp = tools_memtree_sys_guide_for(XELLM_MEMTREE_MODE_COMPACT);
    const char *g_expl = tools_memtree_sys_guide_for(XELLM_MEMTREE_MODE_EXPLORE);

    CHECK(g_norm && strcmp(g_norm, tools_memtree_sys_guide()) == 0);
    CHECK(strstr(g_norm, "[memtree] node=<id>") != NULL);
    CHECK(strstr(g_norm, "Self-compaction") != NULL);
    CHECK(strstr(g_norm, "mem_checkpoint") != NULL);
    CHECK(strstr(g_norm, "mem_read") != NULL);
    CHECK(strstr(g_norm, "mem_grep") != NULL);

    CHECK(g_task && strstr(g_task, "TASK AUTO-COMPACTION") != NULL);
    CHECK(strstr(g_task, "branch #1") != NULL && strstr(g_task, "branch #2") != NULL);
    CHECK(strstr(g_task, "rewind") != NULL);

    CHECK(g_comp && strstr(g_comp, "STRICT PER-TURN COMPACTION") != NULL);
    CHECK(strstr(g_comp, "branch #1") != NULL && strstr(g_comp, "branch #2") != NULL);
    CHECK(strstr(g_comp, "NO extra tool calls") != NULL);
    CHECK(strstr(g_comp, "rewind") != NULL);

    CHECK(g_expl && strstr(g_expl, "MULTI-ATTEMPT EXPLORATION") != NULL);
    CHECK(strstr(g_expl, "...-1") != NULL && strstr(g_expl, "...-4") != NULL);
    CHECK(strstr(g_expl, "mem_read") != NULL && strstr(g_expl, "mem_grep") != NULL);

    CHECK(strcmp(tools_memtree_sys_guide_for(-1), g_norm) == 0);
    CHECK(strcmp(tools_memtree_sys_guide_for(99), g_norm) == 0);

    /* 3. 350+ char compaction rewind note survives memtree_apply_rewind -> memtree_format_marker */
    char tmpl[] = "/tmp/xellm_memtree_note_XXXXXX.gguf";
    int fd = mkstemps(tmpl, 5);
    CHECK(fd >= 0);
    close(fd);

    char err[256];
    synth_spec sp = synth_spec_tiny();
    CHECK(synth_write(tmpl, &sp, err, sizeof(err)) == 0);

    xellm_model m;
    CHECK(xellm_model_open(&m, tmpl, err, sizeof(err)) == 0);
    xellm_engine *e = xellm_engine_new(&m, 2, 32, 0);
    CHECK(e != NULL);
    xellm_session *s = xellm_session_new(e, 128);
    CHECK(s != NULL);

    xellm_memtree *mt = memtree_new();
    CHECK(mt != NULL);
    xellm_sampler samp;
    xellm_sampler_init(&samp, 0.0f, 1, 1.0f, 0.0f, 1.0f, 64, 1);

    int32_t tok = 1;
    CHECK(xellm_forward(s, &tok, 1, NULL) == 0);
    int n1 = memtree_push_child(mt);
    CHECK(n1 == 1);
    memtree_attach_ckpt(mt, n1, xellm_ckpt_save(s), &samp, 1, xellm_session_pos(s), 1);

    int n2 = memtree_push_child(mt);
    CHECK(n2 == 2);
    CHECK(xellm_forward(s, &tok, 1, NULL) == 0);
    memtree_attach_ckpt(mt, n2, xellm_ckpt_save(s), &samp, 2, xellm_session_pos(s), 0);

    const char *long_note =
        "Inspected src/memtree.h:88 (last_rewind_note=512), src/memtree.c:454 (cap=500), "
        "src/tools.c:148 (tools_memtree_sys_guide_for), src/main.c:756 (--memtree-mode), "
        "src/chat_ui.c:2461 (rw_note_buf=512, marker=768), and src/cmd_bench.c:1091. "
        "Conclusion: all 4 modes (normal, task, compact, explore) are wired and verified; "
        "next step is emitting the concise final response on branch #2.";
    size_t long_len = strlen(long_note);
    CHECK(long_len > 350 && long_len < 500);

    xellm_ckpt *ck_rest = NULL;
    xellm_sampler sp_rest;
    int hist_len = 0;
    char from_path[64] = {0};
    CHECK(memtree_apply_rewind(mt, n1, long_note, &ck_rest, &sp_rest, &hist_len, from_path, sizeof(from_path)) == 0);

    int n_branch = memtree_push_child(mt);
    CHECK(n_branch > 0);
    char rw_from[64] = {0}, rw_note_buf[2048] = {0}, marker[2560] = {0};
    memtree_consume_rewind_info(mt, rw_from, sizeof(rw_from), rw_note_buf, sizeof(rw_note_buf));
    CHECK(strlen(rw_note_buf) == long_len);
    CHECK(strcmp(rw_note_buf, long_note) == 0);

    memtree_format_marker(mt, n_branch, rw_from, rw_note_buf, marker, sizeof(marker));
    CHECK(strstr(marker, long_note) != NULL);
    CHECK(strstr(marker, "Note: ") != NULL);

    /* 4. >600-char (~800-char) note survives memtree_apply_rewind -> memtree_format_marker intact */
    int n3 = memtree_push_child(mt);
    CHECK(n3 > 0);
    CHECK(xellm_forward(s, &tok, 1, NULL) == 0);
    memtree_attach_ckpt(mt, n3, xellm_ckpt_save(s), &samp, 3, xellm_session_pos(s), 0);

    const char *very_long_note =
        "Detailed findings across multiple files before rewinding: "
        "1) src/memtree.h defines xellm_memtree with last_rewind_note[2048] so compaction notes "
        "are no longer truncated mid-sentence at 500 bytes; "
        "2) src/memtree.c sanitizes and caps at 2000 characters in memtree_apply_rewind; "
        "3) src/chat_ui.c and src/cmd_bench.c allocate rw_note_buf[2048] and marker[2560] so "
        "memtree_consume_rewind_info and memtree_format_marker preserve the full context; "
        "4) src/streamer.c renders the rewind note in purple below the tool header line both "
        "during streaming and after completion, suppressing the redundant [rewound] response; "
        "5) src/chat_ui.c emits a non-indented purple rewind banner showing exact tokens saved "
        "by restoring the KV checkpoint. Next step: implement the final summary cleanly.";
    size_t very_long_len = strlen(very_long_note);
    CHECK(very_long_len > 600 && very_long_len < 2000);

    memset(from_path, 0, sizeof(from_path));
    CHECK(memtree_apply_rewind(mt, n1, very_long_note, &ck_rest, &sp_rest, &hist_len, from_path, sizeof(from_path)) == 0);

    int n_branch2 = memtree_push_child(mt);
    CHECK(n_branch2 > 0);
    memset(rw_from, 0, sizeof(rw_from));
    memset(rw_note_buf, 0, sizeof(rw_note_buf));
    memset(marker, 0, sizeof(marker));
    memtree_consume_rewind_info(mt, rw_from, sizeof(rw_from), rw_note_buf, sizeof(rw_note_buf));
    CHECK(strlen(rw_note_buf) == very_long_len);
    CHECK(strcmp(rw_note_buf, very_long_note) == 0);

    memtree_format_marker(mt, n_branch2, rw_from, rw_note_buf, marker, sizeof(marker));
    CHECK(strstr(marker, very_long_note) != NULL);
    CHECK(strstr(marker, "Note: ") != NULL);

    /* 5. ~5000-char rewind note survives memtree_apply_rewind -> memtree_consume_rewind_info_alloc -> memtree_format_marker_alloc with zero truncation */
    int n4 = memtree_push_child(mt);
    CHECK(n4 > 0);
    CHECK(xellm_forward(s, &tok, 1, NULL) == 0);
    memtree_attach_ckpt(mt, n4, xellm_ckpt_save(s), &samp, 4, xellm_session_pos(s), 0);

    size_t huge_len = 5000;
    char *huge_note = (char *)malloc(huge_len + 1);
    CHECK(huge_note != NULL);
    const char *pattern = "0123456789abcdef_findings_segment_";
    size_t pat_len = strlen(pattern);
    for (size_t i = 0; i < huge_len; i++) {
        huge_note[i] = pattern[i % pat_len];
    }
    huge_note[huge_len] = '\0';

    memset(from_path, 0, sizeof(from_path));
    CHECK(memtree_apply_rewind(mt, n1, huge_note, &ck_rest, &sp_rest, &hist_len, from_path, sizeof(from_path)) == 0);

    int n_branch3 = memtree_push_child(mt);
    CHECK(n_branch3 > 0);
    memset(rw_from, 0, sizeof(rw_from));
    char *consumed_huge = memtree_consume_rewind_info_alloc(mt, rw_from, sizeof(rw_from));
    CHECK(consumed_huge != NULL);
    CHECK(strlen(consumed_huge) == huge_len);
    CHECK(strcmp(consumed_huge, huge_note) == 0);

    char *marker_huge = memtree_format_marker_alloc(mt, n_branch3, rw_from, consumed_huge);
    CHECK(marker_huge != NULL);
    CHECK(strstr(marker_huge, huge_note) != NULL);
    CHECK(strstr(marker_huge, "Note: ") != NULL);

    free(marker_huge);
    free(consumed_huge);
    free(huge_note);

    memtree_free(mt);
    xellm_session_free(s);
    xellm_engine_free(e);
    xellm_model_close(&m);
    unlink(tmpl);
}

static void test_full_compaction_and_max_ctx(void) {
    /* 1. Root full compaction marker format */
    xellm_memtree *mt = memtree_new();
    CHECK(mt != NULL);
    int n1 = memtree_push_child(mt);
    CHECK(n1 == 1);

    char buf[512];
    int len = memtree_format_marker(mt, n1, "4-1.2", "kept key facts", buf, sizeof(buf));
    CHECK(len > 0);
    CHECK(strstr(buf, "[memtree] FULL COMPACTION (root 0 -> node=1, after 4-1.2). Continue cleanly from this summary.") != NULL);
    CHECK(strstr(buf, "Summary: kept key facts") != NULL);

    char *alloc_mk = memtree_format_marker_alloc(mt, n1, "4-1.2", "kept key facts");
    CHECK(alloc_mk != NULL);
    CHECK(strcmp(alloc_mk, buf) == 0);
    free(alloc_mk);

    char *alloc_no_note = memtree_format_marker_alloc(mt, n1, "4-1.2", NULL);
    CHECK(alloc_no_note != NULL);
    CHECK(strstr(alloc_no_note, "FULL COMPACTION (root 0 -> node=1, after 4-1.2)") != NULL);
    CHECK(strstr(alloc_no_note, "Summary:") == NULL);
    free(alloc_no_note);

    /* 2. xellm_parse_tok_budget */
    int tb = -1;
    CHECK(xellm_parse_tok_budget("32k", &tb) == 0 && tb == 32768);
    CHECK(xellm_parse_tok_budget("1.5k", &tb) == 0 && tb == 1536);
    CHECK(xellm_parse_tok_budget("4096", &tb) == 0 && tb == 4096);
    CHECK(xellm_parse_tok_budget("0", &tb) == 0 && tb == 0);
    CHECK(xellm_parse_tok_budget("-1", &tb) == -1);
    CHECK(xellm_parse_tok_budget("abc", &tb) == -1);
    CHECK(xellm_parse_tok_budget("", &tb) == -1);
    CHECK(xellm_parse_tok_budget(NULL, &tb) == -1);

    /* 3. memtree_forced_rewind_call_prefix across all 5 chat styles */
    const xellm_chat_style styles[5] = {
        XELLM_CHAT_CHATML, XELLM_CHAT_QWEN35, XELLM_CHAT_QWEN4, XELLM_CHAT_GEMMA4, XELLM_CHAT_INKLING2
    };
    for (int i = 0; i < 5; i++) {
        const char *pfx = memtree_forced_rewind_call_prefix(styles[i]);
        CHECK(pfx != NULL);
        const char *tail = NULL;
        if (styles[i] == XELLM_CHAT_GEMMA4) {
            tail = "target:<|\"|>0<|\"|>,note:<|\"|>summary<|\"|>}<tool_call|>";
        } else if (styles[i] == XELLM_CHAT_INKLING2) {
            tail = "\"target\":\"0\",\"note\":\"summary\"}}<|end_message|>";
        } else {
            tail = "<parameter=target>\n0\n</parameter>\n<parameter=note>\nsummary\n</parameter>\n</function>\n</tool_call>";
        }
        char full_call[512];
        snprintf(full_call, sizeof(full_call), "%s%s", pfx, tail);
        tool_call tc = {0};
        CHECK(tools_parse_call(full_call, &tc) == 1);
        CHECK(tc.func_name != NULL && strcmp(tc.func_name, "rewind") == 0);
        CHECK(strcmp(tool_get_param(&tc, "target", ""), "0") == 0);
        CHECK(strcmp(tool_get_param(&tc, "note", ""), "summary") == 0);
        tool_call_free(&tc);
    }

    /* 4. memtree_format_forced_rewind_prompt */
    char prompt_buf[512];
    int plen = memtree_format_forced_rewind_prompt(mt, 17000, 16384, prompt_buf, sizeof(prompt_buf));
    CHECK(plen > 0);
    CHECK(strstr(prompt_buf, "17000/16384") != NULL);
    CHECK(strstr(prompt_buf, "target='0'") != NULL);

    memtree_free(mt);
}

int main(void) {
    test_path_ids_and_branching();
    test_real_ckpt_branching_and_eviction();
    test_read_and_grep();
    test_schemas_and_tools_dispatch();
    test_modes_and_long_rewind_note();
    test_full_compaction_and_max_ctx();
    DONE("test_memtree");
}
