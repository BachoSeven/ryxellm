# lfmx notes: what is verified, what is assumed

## Verified (by tests in this repo)

| Claim | How |
|---|---|
| Tensor names, shapes, types of LFM3-1.7B-QAD-Q4_0 are accepted: 24 layers, 13 conv + 11 attention (layers 2,4,..,22), hidden 2048, FFN 7680, vocab 128000, 16 heads / 4 KV heads / head_dim 128, conv kernel 7, rope_freqs 64 | `tests/test_layout.c` parses the tensor list you supplied (`tests/fixtures/lfm3-1.7b-q4_0-tensors.txt`): 287 tensors, 1.729 B parameters, 993.1 MiB. Mutated layouts are rejected with the offending tensor named. |
| GGUF reader survives hostile files | `tests/test_gguf.c`: every sampled truncation rejected, 600 header corruptions, crafted counts/lengths; clean under ASan+UBSan |
| Q4_0 / Q6_K dequantization, Q8 quantization | `tests/test_quant.c`; Q6_K checked against an independent packer |
| Scalar, AVX2 and AVX-VNNI kernels are **bit-identical** (Q4_0 1-row, 4-row; Q6_K x Q8_K) | `tests/test_quant.c` (memcmp; ~69k checks in the suite incl. saturating inputs and extreme scales) |
| Output does not depend on thread count, kernel, prefill chunk size, or one-shot vs token-by-token | `tests/test_engine.c` (bitwise) |
| Rewind is exact, stale checkpoints are refused | `tests/test_engine.c`; a mutation that skips restoring conv state makes it fail |
| The forward pass matches an independent naive double-precision implementation of the same spec | `tests/test_reference.c`: relative RMS error 0.011 (int8 activation noise), cosine 0.99994. Negative controls (no SWA mask; interleaved RoPE pairing) give 2x and 6x larger error, so the test can see those mistakes |

## NOT verified: assumptions about the real model

The tensor list fixes shapes, not semantics. Everything below was chosen from the launch post
and from the LFM2 family conventions, and has **not** been checked against real LFM3 weights.
Run the first real-model comparison (below) before trusting any output text.

1. **Block structure.** `x += post_attention_norm(op(attn_norm(x)))`, then
   `x += post_ffw_norm(ffn(ffn_norm(x)))` ("sandwich" norms), for conv and attention layers alike.
   RMSNorm eps = 1e-5 unless metadata says otherwise.
2. **Short conv.** `in_proj` output is `[B | C | X]` (three chunks of 2048); `Bx = B*X`; causal depthwise
   conv, kernel 7, tap `k` multiplies `Bx[t-6+k]`; output `C * conv(Bx)`; then `out_proj`.
   GGUF `conv.weight [7, 2048]` is read as 2048 rows of 7 taps.
3. **Attention.** Per-head RMSNorm on Q and K (`attn_q_norm`, `attn_k_norm`, size 128), then RoPE with
   split-half ("NEOX") pairing; angle = `pos * base^(-2j/128) / rope_freqs[j]`, base 1e6 by default.
   Head-wise gate: `sigmoid(attn_gate · h)` per head multiplies that head's output before `attn_output`.
   Scale `1/sqrt(128)`. GQA: head `h` uses KV head `h / 4`.
4. **Which attention layers are sliding-window.** The tensors do not say. The launch post says 5 SWA
   (window 256) + 6 global. The code assumes they alternate global, SWA, global, ... over the 11 attention
   layers (layers 2, 6, 10, ... global). **This is a guess.** `lfmx info` prints the assignment and marks it
   ASSUMED. Window = 256 keys including the current one.
5. **"Partial RoPE in global layers".** Handled only if it is encoded in `rope_freqs` (large factors give
   ~zero rotation). If the real model uses a different mechanism, this is wrong.
6. **No** embedding scaling, **no** logit soft-capping, output head tied to `token_embd` (there is no
   `output.weight` in the list).
7. **Metadata keys.** eps / rope base / window are read from `<arch>.attention.layer_norm_rms_epsilon`,
   `<arch>.rope.freq_base`, `<arch>.attention.sliding_window` if present. The real key names are unknown.
8. **Output head numerics.** The Q6_K head multiplies against an int8 (Q8_K) copy of the final hidden state,
   as llama.cpp does for Q6_K. This is a deliberate approximation (cost: about 0.1 pt of the 1.1% RMS noise
   in the reference test).
9. **No tokenizer / chat template.** Prompts are token ids.

## First real-model check (when you have the GGUF)

1. `./lfmx info LFM3-1.7B-QAD-Q4_0.gguf` must pass layout validation, print 13 conv / 5 swa / 6 global, and
   show which metadata values were found. Compare the printed swa/global map with the model card or
   `config.json`; fix `lfm_plan_from_tensors` if it differs.
2. Get reference logits for 2-3 short token-id prompts from any trusted implementation (HF transformers in
   Python is fine; it is a test-time tool only) in **fp32**, then compare with `lfmx run ... --ids ...`:
   expect cosine > 0.99 and the same argmax on most positions. If not, bisect per layer: the layout of
   `tests/test_reference.c` is easy to turn into a layer-by-layer dump.
3. Only then consider text generation and benchmarks on real weights meaningful.

## Design notes

* **State.** Per session: conv state (13 layers x 6 x 2048 f32 = 624 KiB) and KV for the 11 attention layers.
  K+V for one layer and one token is 2 x 512 x 4 B = 4 KiB (f32), so 44 KiB per token for all 11 layers:
  4096 ctx = 176 MiB, 32K = 1.4 GiB, 256K = 11 GiB (does not fit an 8 GB machine). SWA layers keep a
  full-length buffer (masked to the window) rather than a ring, because a ring would make exact rewind
  impossible without extra copies. Next memory steps: f16 KV (halves it) and a ring for the 5 SWA layers
  (only the 6 global layers then grow with context: 12 KiB/token in f16, 256K = 3 GiB).
* **Rewind.** Truncating KV is exact for attention layers, but conv state is recurrent. `lfm_ckpt_save` copies it
  (24 KiB in the tiny test model, 624 KiB for the real one) together with a hash of the token prefix;
  `lfm_ckpt_restore` refuses a checkpoint whose prefix no longer matches the session.
* **Determinism.** `-ffp-contract=off`, fixed accumulation orders, integer dot products. Results are the same
  for any thread count and any of the kernels. Changing the compiler or flags may change bits.
