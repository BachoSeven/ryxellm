/* Conversation memory tree with ancestor-only KV checkpointing and rewind. */
#ifndef XELLM_MEMTREE_H
#define XELLM_MEMTREE_H

#include "engine.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XELLM_MEMTREE_DEFAULT_CKPT_BUDGET (512ULL * 1024ULL * 1024ULL)
#define XELLM_MEMTREE_DEFAULT_MAX_REWINDS 16

typedef enum {
    XELLM_MEMTREE_MODE_NORMAL  = 0,
    XELLM_MEMTREE_MODE_TASK    = 1,
    XELLM_MEMTREE_MODE_COMPACT = 2,
    XELLM_MEMTREE_MODE_EXPLORE = 3
} xellm_memtree_mode;

int memtree_mode_parse(const char *s, xellm_memtree_mode *out);
const char *memtree_mode_name(xellm_memtree_mode mode);

typedef struct {
    char *func_name;
    char *summary;
} xellm_memtree_tool_call;

typedef struct {
    char *func_name;
    char *text;
} xellm_memtree_tool_result;

typedef struct {
    int id;
    int parent_idx;
    int *children;
    int n_children;
    int cap_children;

    char path_id[64];
    char *ckpt_name;
    char *ckpt_note;

    int is_branch_root;
    int branch_num;
    int step_num;
    int is_active;
    int opens_branch;
    int next_branch_idx;

    char *user_text;
    size_t user_len;
    size_t user_cap;

    char *think_text;
    size_t think_len;
    size_t think_cap;

    char *answer_text;
    size_t answer_len;
    size_t answer_cap;

    xellm_memtree_tool_call *tool_calls;
    int n_tool_calls;
    int cap_tool_calls;

    xellm_memtree_tool_result *tool_results;
    int n_tool_results;
    int cap_tool_results;

    xellm_ckpt *ck;
    size_t ck_bytes;
    xellm_sampler sp;
    int has_sp;
    int tok_hist_len;
    int ctx_pos;
    int pinned;
    uint64_t ckpt_seq;
} xellm_memtree_node;

typedef struct xellm_memtree {
    xellm_memtree_node *nodes;
    int n_nodes;
    int cap_nodes;
    int cur_node;

    int rewinds_this_turn;
    int max_rewinds_per_turn;

    size_t ckpt_bytes_total;
    size_t ckpt_budget_bytes;
    uint64_t ckpt_seq_counter;

    char last_rewound_from[64];
    char *last_rewind_note;
} xellm_memtree;

/* Lifecycle */
xellm_memtree *memtree_new(void);
void memtree_free(xellm_memtree *mt);
void memtree_reset(xellm_memtree *mt);
void memtree_set_ckpt_budget(xellm_memtree *mt, size_t bytes);
void memtree_set_max_rewinds(xellm_memtree *mt, int max_rewinds);
void memtree_begin_user_turn(xellm_memtree *mt);

/* Node creation & lookup */
int memtree_push_child(xellm_memtree *mt);
int memtree_cur_node(const xellm_memtree *mt);
const xellm_memtree_node *memtree_get_node(const xellm_memtree *mt, int idx);
int memtree_find_node(const xellm_memtree *mt, const char *target);

/* Per-node structured content */
int memtree_set_user(xellm_memtree *mt, int node_idx, const char *text);
int memtree_append_think(xellm_memtree *mt, int node_idx, const char *text, size_t len);
int memtree_append_answer(xellm_memtree *mt, int node_idx, const char *text, size_t len);
int memtree_add_tool_call(xellm_memtree *mt, int node_idx, const char *func_name, const char *summary);
int memtree_add_tool_result(xellm_memtree *mt, int node_idx, const char *func_name, const char *text);

/* Ancestor-only xellm_ckpt lifecycle & rewind */
void memtree_attach_ckpt(xellm_memtree *mt, int node_idx, xellm_ckpt *ck,
                         const xellm_sampler *sp, int tok_hist_len, int ctx_pos, int pinned);
int memtree_validate_rewind(const xellm_memtree *mt, const char *target,
                            int *out_target_idx, char *err, size_t err_cap);
int memtree_apply_rewind(xellm_memtree *mt, int target_idx, const char *note,
                         xellm_ckpt **out_ck, xellm_sampler *out_sp, int *out_tok_hist_len,
                         char *out_from_path, size_t out_from_cap);
void memtree_invalidate_all_ckpts(xellm_memtree *mt);
int memtree_undo_to_node(xellm_memtree *mt, int node_idx);
int memtree_truncate_after(xellm_memtree *mt, int node_idx);

/* Injected system marker formatting */
int memtree_format_marker(const xellm_memtree *mt, int node_idx,
                          const char *rewound_from, const char *rewind_note,
                          char *out, size_t cap);
char *memtree_format_marker_alloc(const xellm_memtree *mt, int node_idx,
                                  const char *rewound_from, const char *rewind_note);
void memtree_consume_rewind_info(xellm_memtree *mt, char *from_out, size_t from_cap,
                                 char *note_out, size_t note_cap);
char *memtree_consume_rewind_info_alloc(xellm_memtree *mt, char *from_out, size_t from_cap);
int memtree_format_forced_rewind_prompt(const xellm_memtree *mt, int cur_pos, int max_ctx,
                                      char *out, size_t cap);

/* Tool execution */
int memtree_exec_checkpoint(xellm_memtree *mt, const char *name, const char *note,
                            char *out, size_t cap);
int memtree_exec_read(const xellm_memtree *mt, const char *path, int start, int count,
                      const char *parts, int max_chars, int char_offset,
                      char *out, size_t cap);
int memtree_exec_grep(const xellm_memtree *mt, const char *pattern, const char *scope,
                      const char *parts, int limit, int context_chars, int ignore_case,
                      char *out, size_t cap);

/* Human-readable tree rendering for /tree */
int memtree_render_tree_pretty(const xellm_memtree *mt, int use_color, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* XELLM_MEMTREE_H */
