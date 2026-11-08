# LFM3-VL-2B Vision & Multimodal Implementation Plan

Implementation plan for adding vision/multimodal support (`LFM3-VL-2B`) to `lfmolith` using the `mmproj-LFM3-VL-2B-Q8_0.gguf` vision encoder and multimodal projector (`clip.vision.projector_type = lfm3vl`).

---

## 1. Already Implemented Prerequisites

- [x] **GGUF v3 Loader & Metadata** (`src/gguf.c`, `src/gguf.h`)
  - Zero-copy `mmap` GGUF v3 reader supporting all tensor types present in `mmproj-LFM3-VL-2B-Q8_0.gguf` (`139` tensors across `Q8_0`, `F16`, and `F32`) and `clip.vision.*` metadata keys.
- [x] **Quantization & Compute Primitives** (`src/quant.c`, `src/quant.h`, `src/pool.c`)
  - `Q8_0 × Q8_0` AVX-VNNI / AVX2 / scalar dot-product kernels, `F16` conversion helpers, RMSNorm, SiLU, RoPE, and the hybrid futex/spin fork-join worker thread pool.
- [x] **Vision Special Tokens** (`src/tok.c`, `src/tok.h`)
  - Longest-match special-token scanner already tokenizes `<|vision_start|>` (`125009`), `<|vision_end|>` (`125010`), `<image>` (`124907`), `<|image|>` (`125030`), `<|img_thumbnail|>` (`125008`), `<|image_split|>` (`125011`), and grid markers `<|img_row_1_col_1|>` .. `<|img_row_10_col_10|>` (`124908..125007`).
- [x] **Interactive Chat & Server Harnesses** (`src/main.c`, `src/serve.c`)
  - Interactive `lfmolith chat` loop with slash commands (`/clear`, `/undo`, `/think`, `/tools`, `/system`, `/stats`, `/help`), exact ShortConv + KV checkpointing (`lfm_ckpt`), and the OpenAI-compatible HTTP server (`lfmolith serve`).

---

## 2. Remaining Implementation Tasks

### Phase 1: Image Loader & Preprocessing (`src/vision.c`, `src/vision.h`)
- [ ] **Image Decoding**:
  - Load PNG, JPEG, and PPM/PGM images (plus base64-encoded `data:image/...;base64,...` buffers for `lfmolith serve`).
- [ ] **Dynamic Resolution & Bicubic Resize**:
  - Respect GGUF metadata parameters: `patch_size = 16`, `spatial_merge_size = 2` (effective grid alignment of `32` px), `image_min_pixels = 65536`, `image_max_pixels = 16777216`, `image_resize_algo = bicubic`.
  - Normalize RGB channels with `image_mean = [0.5, 0.5, 0.5]` and `image_std = [0.5, 0.5, 0.5]`.

### Phase 2: Hybrid Vision Encoder (`src/vision.c`)
- [ ] **Model Binding (`lfm_vision_open` / `lfm_vision_close`)**:
  - Bind the `139` tensors of `mmproj-LFM3-VL-2B-Q8_0.gguf` (`14` blocks, `embedding_length = 1024`, `feed_forward_length = 2560`, `eps = 1e-5`).
- [ ] **Patch Embedding**:
  - Dual `16×16×3 -> 1024` FP16 patch convolution (`v.patch_embd.weight` + `v.patch_embd.weight.1`) followed by `v.embedding_norm.weight` (`1024`).
- [ ] **8 Spatial Conv2D Blocks (`v.blk.{0,1,3,5,7,9,11,13}`)**:
  - `ln1` (`1024`) $\rightarrow$ `conv2d_in_proj` (`1024 -> 3072 = [B | C | X]`, `Q8_0`) $\rightarrow$ pre-gate `Bx = B * X` $\rightarrow$ `3×3` depthwise 2D convolution (`conv2d_spatial`, `[3, 3, 1, 1024]`, `F32`) over the `(H_p, W_p)` patch grid $\rightarrow$ post-gate `C * conv2d(Bx)` $\rightarrow$ `conv2d_out_proj` (`1024 -> 1024`, `Q8_0`) + residual.
  - `ln2` (`1024`) $\rightarrow$ SwiGLU FFN (`ffn_gate`, `ffn_up` `[1024 -> 2560]`, `ffn_down` `[2560 -> 1024]`, `Q8_0`) + residual.
- [ ] **6 Bidirectional GQA Blocks (`v.blk.{2,4,6,8,10,12}`)**:
  - `ln1` (`1024`) $\rightarrow$ `attn_q` (`1024 -> 1024`, `16` heads, `head_dim = 64`), `attn_k` / `attn_v` (`1024 -> 512`, `8` KV heads), per-head `attn_q_norm` & `attn_k_norm` (`64`), 2D spatial RoPE, full bidirectional GQA attention, `attn_out` (`1024 -> 1024`) + residual.
  - `ln2` (`1024`) $\rightarrow$ SwiGLU FFN + residual.

### Phase 3: `lfm3vl` 2×2 Spatial Merge & Multimodal Projector (`src/vision.c`)
- [ ] **Input Normalization & 2×2 Spatial Merge**:
  - Apply LayerNorm `mm.input_norm` (`weight` + `bias`, `1024`) to each patch token, then group `2×2` adjacent spatial patches into a single `4096`-d vector (`(H_p/2) × (W_p/2)` visual tokens).
- [ ] **2-Layer MLP Projector**:
  - `mm.0` Linear (`4096 -> 4096`, `Q8_0` weight + `F32` bias) $\rightarrow$ SiLU (`clip.use_silu = True`) $\rightarrow$ `mm.2` Linear (`4096 -> 2048`, `Q8_0` weight + `F32` bias), outputting `N_vis` 2048-d embeddings matching the `LFM3` text backbone hidden dimension.

### Phase 4: Engine Embedding Injection (`src/engine.h`, `src/engine.c`, `src/ops.c`)
- [ ] **Direct Embedding Forward API**:
  - Add `int lfm_forward_embd(lfm_session *s, const float *embd, int n, float *logits)` to bypass `token_embd` lookup and feed `n × n_embd` float vectors directly into layer 0 across both the CPU and Intel Arc GPU (`lfm_gpu_upload_x`) prefill paths.
  - Update prefix-hash computation in `lfm_session` / `lfm_ckpt` so checkpoints across multimodal turns remain exact and safe for `/undo` and server prefix caching.

### Phase 5: CLI, Interactive `/image` Command & OpenAI Server (`src/main.c`, `src/serve.c`)
- [ ] **CLI Flags**:
  - Add `--mmproj <file>` to `lfmolith run`, `lfmolith chat`, and `lfmolith serve`.
  - Add repeatable `--image <path>` to `lfmolith run` and `lfmolith chat`.
- [ ] **Interactive `/image` Slash Command in `lfmolith chat`**:
  - Add `/image <path>` (with readline file path tab-completion) to stage one or more images for the next user message, plus `/image clear` / `/image list` to inspect or clear staged images.
  - Display a concise badge (e.g., `[image: photo.png (512x512 -> 256 tokens)]`) in the prompt before submission and support full `/undo` rollback across image turns.
- [ ] **OpenAI Multimodal `/v1/chat/completions` (`src/serve.c`)**:
  - Parse array-form `content` blocks containing `{"type": "text", ...}` and `{"type": "image_url", "image_url": {"url": "..."}}` (supporting `data:image/...;base64,...` and local file paths).
- [ ] **Unit & Integration Tests (`tests/test_vision.c`)**:
  - Verify `mmproj` layout validation, synthetic/real patch shapes, 2×2 merge dimensions, `lfm_forward_embd` CPU/GPU parity, and `/image` + `/v1/chat/completions` multimodal parsing.
