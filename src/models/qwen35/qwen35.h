/* Qwen3.5 internal MTP hooks. */
#ifndef XELLM_MODELS_QWEN35_H
#define XELLM_MODELS_QWEN35_H

#include "engine_int.h"

int mtp_run_qwen35(xellm_session *s, const int32_t *tok, const float *h_prev, int n,
                   int pos0, float *logits, float *h_next_out);

#endif
