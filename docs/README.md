# Developer guides and measurements

Start with the [architecture overview](../ARCHITECTURE.md) for module boundaries, the [CLI reference](CLI.md) for runtime flags, and the [roadmap](../TODO.md) for current priorities.

- [Follow one inference request](INFERENCE.md) from model loading to streamed output, including ownership and teardown.
- [Resumable Hugging Face downloads and GGUF compatibility survey](plan/HF_DOWNLOAD_PLAN.md)
- [Add a model family](ADDING_A_MODEL.md) using the architecture registry and existing operators.
- [Research log](../RESEARCH.md) records hardware limits, measured trade-offs and decisions.

## Measurements

| Material | What it covers |
|---|---|
| [Benchmark notes](BENCH.md) and [raw runs](bench/) | Historical throughput measurements and comparisons |
| [Generation traces](tps/) | Token generation rate over time |
| [Reference comparisons](verify/) | Numerical agreement across implementations |
| [LFM3 notes](NOTES.md) | Original tensor layout and model assumptions |

Read the model, hardware, revision and workload attached to each run before comparing numbers. Older results use the former project name, `lfmolith`.

## Proposals and past work

The plans below include open ideas and past experiments. Check the research log for subsequent decisions.

- [Runtime performance](plan/PERF_PLAN.md) and [multiple GPU generations](plan/MULTI_DEVICE_PLAN.md)
- [Qwen4 generation and thermals](plan/QWEN4_TG_THERMAL_PERF_PLAN.md)
- [Bonsai performance](plan/BONSAI_PERF_PLAN.md), [exact speculative decoding](plan/BONSAI_MTP_EXACT_PLAN.md) and [follow-up experiments](plan/BONSAI_MTP_NEXT_PLAN.md)
- [Terminal UI and recording proposal](plan/TUI_TEST_AND_MP4_PLAN.md)
- [Swap/eviction detection and re-warmup](plan/MEM_WATCH_PLAN.md)
- [HTTP server sessions, telemetry, tiled progress and steering](plan/SERVE_PROTOCOL_PLAN.md)
- [Userspace low-level OS and microkernel tuning](plan/LOW_LEVEL_OS_TUNING_PLAN.md)

The [original LFM3-VL implementation plan](archive/VISION_PLAN.md) preserves the directory names and milestones from the first vision implementation.
