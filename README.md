# lfmx

A self-contained C inference engine for **LFM3-1.7B** (text), written against the exact tensor layout of
`LFM3-1.7B-QAD-Q4_0.gguf`. It borrows ideas from [Xenolith](https://github.com/simoneiacomino/xenolith) (single
model, hand-written kernels, bit-reproducible results, exact rewind, an in-tree oracle test) but is CPU-only for now.

* No dependencies beyond libc/pthreads. No llama.cpp at build or run time.
* Reads GGUF v3 itself (bounds-checked mmap), validates every tensor name/shape/type against the expected layout.
* Q4_0 matvec/matmul kernels in scalar, AVX2 and AVX-VNNI (bit-identical), Q6_K x Q8_K output head.
* Conv + sliding-window + global attention, sessions, exact checkpoint/rewind, sampler.
* **Status: unverified against real weights.** The code is checked against your tensor list and against an
  independent naive implementation of the same spec, but nothing here has run the real model.
  Read [docs/NOTES.md](docs/NOTES.md) before using any output.

## Build, test, run

```sh
# Download the GGUF model (~1 GB)
hf download LiquidAI/LFM3-VL-2B-GGUF LFM3-VL-2B-QAD-Q4_0.gguf --local-dir ./model

make                       # ./bin/lfmolith, ./tools/mkgguf
make check                 # 6 test suites (needs no model)
make check-asan            # same under ASan + UBSan
make bench                 # kernel micro-benchmarks + synthetic full-size model benchmark

./bin/lfmolith info  model/LFM3-VL-2B-QAD-Q4_0.gguf                 # layout validation + config + metadata
./bin/lfmolith chat  model/LFM3-VL-2B-QAD-Q4_0.gguf [--think]       # interactive ChatML REPL (/undo, /reset, /think, /quit)
./bin/lfmolith run   model/LFM3-VL-2B-QAD-Q4_0.gguf -p "Hello" -n 32
./bin/lfmolith bench model/LFM3-VL-2B-QAD-Q4_0.gguf --pp 128 --tg 32 --depth 0,4096 -t 2
./tools/mkgguf out.gguf [full|tiny]                                 # random weights, real layout, for tests/benchmarks
LFMX_KERNEL=ref|avx2|vnni ./bin/lfmolith ...                        # force a kernel
```

Needs a CPU with AVX2 + FMA + F16C (build uses `-march=native`).

## Layout

| file | role |
|---|---|
| `src/gguf.c` | GGUF v3 reader |
| `src/model.c` | config from tensor shapes, validation, weight binding |
| `src/quant.c` | f16, Q4_0/Q6_K/Q8 formats, dot kernels |
| `src/pool.c` | fork-join thread pool |
| `src/ops.c`, `src/engine.c` | forward pass, sessions, checkpoints, sampler (`src/engine.h` is the API) |
| `src/tok.c` | GPT-2 byte-level BPE tokenizer (`lfm2` pre-tokenizer + special tokens) |
| `src/synth.c` | synthetic GGUF writer (tests/bench) |
| `tests/` | layout (your tensor dump), quant/pool, GGUF robustness, tokenizer, engine invariants, naive reference |
| `bench/bench_kernels.c`, `docs/BENCH.md` | micro-benchmarks and results |

## Not done

A server/protocol (Xenolith-style wire protocol was the plan's Phase 5),
vision/audio, GPU, f16 KV / SWA ring, weight repacking. See [docs/BENCH.md](docs/BENCH.md) for the measured
bottlenecks and [docs/NOTES.md](docs/NOTES.md) for the open assumptions.

Xenolith is MIT licensed (c) 2026 Simone Iacomino; no Xenolith source is copied here.
The LFM3 weights have their own license (reported as LFM Open License v1.0); check the model card.
