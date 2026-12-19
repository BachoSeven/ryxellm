# Follow one inference request

Use a short text completion to trace the ordinary generation path.

```sh
bin/xellm run "$MODEL" -p "The capital of Italy is" -n 8 --temp 0
```

## Load the weights

[The command table](../src/cli/main.c) selects `cmd_run`. The parser checks each option against that command before opening the model. [The model loader](../src/core/model.c) maps the GGUF file, reads the architecture metadata, checks tensor dimensions and binds the weights. [The repacker](../src/core/model_repack.c) arranges selected tensors in the layouts the matrix kernels expect. Other weights can continue to point into the mapped file.

## Prepare the prompt

[cmd_run](../src/cli/cmd_run.c) uses the model vocabulary to encode the text, including the beginning-of-sequence token when requested by the tokenizer. Input supplied through `--ids` bypasses text tokenization. The command creates an engine and a session, then allocates a vector of logits, one score per vocabulary entry.

[Engine configuration](../src/core/engine_config.c) resolves explicit settings and defaults for the model and machine. The engine creates the worker pool and reusable scratch buffers. The session tracks the current position, attention keys and values (KV), and any recurrent state.

## Process the prompt

Prompt processing is also called prefill. With `--kv-cache`, the command can restore a matching prefix and process only the remaining tokens. It keeps the final prompt token available to produce fresh logits.

[The forward pass](../src/core/engine.c) divides tokens into batches and calls the architecture's `run_chunk` hook from [the registry](../src/models/registry.c). A batch can use the GPU when the device, weights, operators and batch size allow it. The ordinary forward API returns logits for the last position. The speculative verification API can return them for every position.

For an image, [the vision encoder](../src/vision/vision_cpu.c) prepares a patch grid and tries the GPU path when eligible. The projector converts the encoded patches to vectors of the text model's embedding width. These vectors enter the forward pass alongside the text.

## Generate and stream

[The generation runner](../src/core/gen_stream.c) samples the next token and advances the session. With speculative decoding enabled, it verifies proposed tokens against the main model and rolls back rejected positions. Its callback receives token, acceptance and stop events.

The `run` command writes completion pieces directly. Interactive chat also handles tool calls and sends events to the terminal UI. Chat and the HTTP server use the stream parser for reasoning delimiters that span multiple tokens. The server enables tool parsing there too, while interactive chat tracks tool calls in the worker. The server can return a single JSON response or stream server-sent events.

## Ownership and teardown

| Object | Lifetime |
|---|---|
| Model | The caller owns the mapped GGUF and repacked weights through the model. Close it with `xellm_model_close` after all engines and tokenizers using it are gone. |
| Engine | Borrows the model. Owns the worker pool, scratch storage and its GPU execution resources. Free it with `xellm_engine_free` after its sessions. |
| Session | Borrows the engine. Reset it to start a new sequence or call `xellm_session_free` to release its state. Serialize work that shares engine scratch buffers. |
| Checkpoint | `xellm_ckpt_save` returns an owned snapshot of recurrent state, sliding-window rows and pending prediction data. Restore requires a matching prefix because full-context KV rows remain in the session. Call `xellm_ckpt_free` unless ownership passes to the conversation tree. |
| Persistent prefix cache | Open and close the handle separately. The manifest indexes reusable prefixes by model and precision. A changed cache code hash invalidates older entries. |
| GPU host allocation | Retain the allocation's `is_gpu` flag and pass it to `xellm_gpu_free_host`. Wait for queued work to finish before reusing or releasing its buffers. |

A generation runner borrows its session, tokenizer, sampler and output buffers. Free the runner before releasing those objects. See [session.c](../src/core/session.c) for rewind semantics and [gpu_core.c](../src/gpu/gpu_core.c) for device initialization and allocation.
