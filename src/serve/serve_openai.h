#ifndef XELLM_SERVE_OPENAI_H
#define XELLM_SERVE_OPENAI_H

#include "chat_fmt.h"
#include "sbuf.h"
#include "serve.h"
#include "vendor/json.h"

typedef xellm_sbuf sbuf;
#define sbuf_init            xellm_sbuf_init
#define sbuf_free            xellm_sbuf_free
#define sbuf_reserve         xellm_sbuf_reserve
#define sbuf_append          xellm_sbuf_append
#define sbuf_puts            xellm_sbuf_puts
#define sbuf_printf          xellm_sbuf_printf
#define sbuf_append_json_str xellm_sbuf_append_json_str
#define sbuf_puts_json_str   xellm_sbuf_puts_json_str

typedef struct json_value_s json_val;

typedef struct {
    const char *urls[16];
    int n;
} serve_images;

typedef struct {
    char id[64];
    sbuf name;
    sbuf arguments;
} parsed_tool_call;

void parsed_tool_call_free(parsed_tool_call *tc);
int sbuf_append_jval(sbuf *b, const json_val *v);
int build_chatml_prompt_ex(const char *sys_prompt, xellm_chat_style style, const json_val *root, const json_val *messages, int think,
                           sbuf *prompt_out, size_t *prefix_chars_out, serve_images *imgs,
                           int *gen_in_think_out);
int build_chatml_prompt(const char *sys_prompt, xellm_chat_style style, const json_val *root, const json_val *messages, int think,
                        sbuf *prompt_out, size_t *prefix_chars_out);
int parse_one_tool_call(const char *body, size_t body_len, const json_val *root, const char *sys_prompt,
                        uint64_t req_seq, int call_idx, parsed_tool_call *out);
size_t prefix_hold_len(const char *s, size_t len, const char *tag, size_t tag_len);
void lookup_param_schema_type(const json_val *root, const char *sys_prompt,
                              const char *func_name, const char *param_name,
                              char *type_out, size_t type_cap);

#endif
