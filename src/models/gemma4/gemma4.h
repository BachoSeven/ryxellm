/* Gemma4 internal MTP hooks. */
#ifndef XELLM_MODELS_GEMMA4_H
#define XELLM_MODELS_GEMMA4_H

#include "engine_int.h"

void xellm_mtp_post_proj_gemma4(xellm_session *s, float *h_next_out);
int  xellm_mtp_step_gemma4(xellm_session *s, int32_t tok, const float *h_prev, int pos_q,
                           int kv_limit, float *logits, float *h_next_out);

#endif
