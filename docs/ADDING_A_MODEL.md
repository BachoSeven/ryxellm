# Add a model family

First compare the GGUF metadata, layer schedule, tokenizer, chat template and weight formats with an existing entry in [the registry](../src/models/registry.c). A new checkpoint can often reuse an existing architecture. A new layer schedule or recurrent state layout may need its own dispatch entry.

1. **Describe the model.** Define the architecture identifier in [model.h](../src/core/model.h) when needed. Map the GGUF architecture and check dimensions in [model_plan.c](../src/core/model_plan.c). Reject unsupported combinations before allocating the large weight buffers. Bind tensors in [model.c](../src/core/model.c).
2. **Register the execution path.** Add a designated entry to `g_model_specs`. Select the chat style, activation defaults and batch limits. Reuse `run_chunk_default` when the layer schedule permits. See [model_spec.h](../src/core/model_spec.h) for optional scratch sizing and multi-token prediction hooks.
3. **Keep specialized operators local.** Place family-specific code in `src/models/<family>/`. The Makefile picks up C sources there. Use shared operators for matrix products, attention and normalization. Keep model headers out of `src/core/`. Size scratch memory and slice it with the same `xellm_arena` layout.
4. **Account for state.** Trace reset, forward, speculative rollback, checkpoints and persistent cache restore. A new recurrent buffer needs a defined lifetime in every path that supports it. Check whether the cache format and code hash inputs need updating.
5. **Connect the user interface.** Verify the beginning and end tokens, reasoning delimiters and tool response format. Keep model syntax in the chat format layer so terminal and HTTP clients see the same events.
6. **Establish the baseline.** Follow the repository's [engineering directives](../AGENTS.md) and [research log](../RESEARCH.md). Estimate the hardware ceiling from active weight bytes and operations per token. Verify numerical parity before measuring performance. Update the architecture matrix and user-facing support table with the capabilities that work.

For a first example, follow [Qwen3.5](../src/models/qwen35/qwen35.c) through the registry. [Qwen4](../src/models/qwen4/) illustrates a custom forward pass with sparse attention and routed experts.
