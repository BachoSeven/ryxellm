# xellm notes: architecture & verification

## Verified Architecture (`LFM3-1.7B` / `LFM3-VL-2B` Text Backbone)

All structural and numerical assumptions from initial bring-up have been verified against official LiquidAI GGUF releases (`LFM3-1.7B-QAD-Q4_0.gguf` and `LFM3-VL-2B-QAD-Q4_0.gguf`) and `llama.cpp`:

| Component | Verified Specification | Verification / Test Suite |
|---|---|---|
| **Backbone Layout** | 24 layers (`13` ShortConv + `5` SWA + `6` Global GQA), `n_embd = 2048`, `n_ff = 7680`, `n_vocab = 128000`, `n_head = 16`, `n_kv_head = 4`, `head_dim = 128`, `conv_k = 7` | `tests/test_layout.c` (287 tensors, 1.729B params, 993.1 MiB) + GGUF metadata |
| **Layer Schedule** | Layers `0,1,3,5,7,9,11,13,15,17,19,21,23` are ShortConv; Layers `2,6,10,14,18,22` are Global GQA (`rope_base = 1e6`); Layers `4,8,12,16,20` are SWA (`window = 256`, `rope_base_swa = 1e4`) | Read directly from GGUF metadata (`lfm2-vl.*` / `lfm3.*`) in `src/model.c` |
| **Block Structure** | Pre-norm + post-norm ("sandwich" RMSNorm, `eps = 1e-5`): `x += post_attn_norm(op(attn_norm(x)))`, `x += post_ffn_norm(ffn(ffn_norm(x)))` | `tests/test_reference.c` (cosine `0.99994` in Q8, `1.0000000` in `--fp16`) |
| **ShortConv Block** | `in_proj` (`2048 -> 6144 = [B \| C \| X]`), `Bx = B * X`, causal depthwise 1D conv (`k = 7`), gated `C * conv(Bx)`, `out_proj` (`2048 -> 2048`) | `tests/test_engine.c`, `tests/test_reference.c` |
| **Gated GQA Block** | Per-head Q/K RMSNorm (`dim = 128`), split-half NEOX RoPE, scaled dot-product attention (`1/sqrt(128)`), per-head sigmoid gate `sigmoid(attn_gate(x))` before `attn_output` | `tests/test_engine.c`, `tests/test_reference.c` |
| **Quantization & Kernels** | Bit-identical scalar, AVX2, and AVX-VNNI integer dot kernels (`Q4_0`, `Q6_K`, `Q8_0`, `Q8_K`); FP16 systolic XMX GPU kernels match CPU reference | `tests/test_quant.c` (124,604 checks), `tests/test_engine.c` (450 checks) |
| **GGUF Parser** | Rejects truncated files, header corruptions, and overflowed counts cleanly without crashing | `tests/test_gguf.c` (600 corruption sweeps) |
| **Tokenizer & Chat** | GPT-2 byte-level BPE with `lfm2` regex pre-tokenizer, `<\|startoftext\|>` / `<\|im_start\|>` / `<\|im_end\|>` special tokens, `<think>` blocks, and `<tool_call>` parsing | `tests/test_tok.c`, `tests/test_tools.c`, `tests/test_streamer.c` |
| **OpenAI HTTP Server** | `/v1/models`, `/v1/chat/completions`, `/v1/completions` (JSON + SSE streaming, tool calling, Longest-Common-Prefix KV + ShortConv checkpoint cache) | `tests/test_serve.c` (42 checks) |

---

## State, Memory & Checkpointing

* **Session State (`src/engine.c`)**:
  - **ShortConv State**: `13 layers × 6 history taps × 2048 floats = 624 KiB` per session.
  - **KV Cache**: `11 attention layers × 2 (K+V) × 512 floats`. In default FP16 mode (`--kv-f16`), all 11 layers consume `22 KiB/token` (`~180 MiB` at `8K` context, `~360 MiB` at `16K` context).
  - **Buffer Alignment**: KV cache buffers use `4096`-byte page alignment (`src/engine.c`) so adjacent layers do not alias in CPU L1D/L2 cache sets during single-token decode.
* **Exact Rewind (`lfm_ckpt_save` / `lfm_ckpt_restore`)**:
  - Truncating KV position is exact for attention layers, while ShortConv layers are recurrent over the last 6 tokens.
  - A checkpoint stores the `624 KiB` conv state plus an FNV-1a hash of the token prefix, allowing instant zero-recompute prefix rollback in `lfmolith chat` and `lfmolith serve`.
