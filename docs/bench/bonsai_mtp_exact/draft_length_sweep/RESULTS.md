# Section 4B: Fixed Draft Length Tuning (`K = 1..4` at `p_min = 0.5`)

Date: 2026-11-28. Binary commit: `59ce5c1` on branch `perf/bonsai-mtp-projection`.
Model: `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`--no-gpu -t 10 --ctx 2048 --think --mtp --mtp-p-min 0.5 --temp 0 --top-k 1 --repeat-penalty 1.0`).
Host: Intel Core Ultra 7 255H, `ACAD` online (`1`), `platform_profile=performance`, `RAPL0 PL1 = 100 W`, loadavg before `0.13`, serial execution under `/tmp/lfmolith-perf.lock`.

## 1. Prompts & Methodology

Three bounded `max_tokens=256`, `ignore_eos=true` prompts (768 emitted tokens total per `K`):
1. **Reasoning**: `DEFAULT_TG_PROMPT` from `tools/bench_compare.py` (105 prompt tokens).
2. **Code**: C11 lock-free SPSC ring buffer implementation + test harness (78 prompt tokens).
3. **Prose**: Tidal locking & Earth-Moon orbital evolution for a general reader (56 prompt tokens).

Each `(prompt, K)` pair was run **unprofiled** (`--no-profile`) for wall-clock timing (`client_decode_s / 256` and server `tg tok/s`), followed by a separate **profiled** (`--profile`) pass to record verify cycles (`accept_calls`), `emitted / verify_cycle`, and `verify_batch_sizes`. Raw data is stored in [`summary.json`](summary.json).

## 2. Aggregate Ranking (`K = 1..4`)

Ranked by `total elapsed decode time / emitted tokens` across all 3 prompts (`768` tokens):

| Rank | `K` | Total Decode (s) | ms / emitted tok | Effective Decode (tok/s) | Mean Server `tg` (tok/s) | Notes |
|---:|---:|---:|---:|---:|---:|---|
| 1 | **`3`** | **34.5302** | **44.96** | **22.24** | **21.80** | Fastest on Reasoning & Code; best overall |
| 2 | `2` | 35.0279 | 45.61 | 21.93 | 21.47 | Fastest on Prose (lower acceptance hurts `K=3` there) |
| 3 | `4` | 35.8504 | 46.68 | 21.42 | 20.90 | Highest `emit/cycle`, but `n=5` verify + 4th draft step + rejections lose |
| 4 | `1` | 39.1589 | 50.99 | 19.61 | 19.23 | Highest accept %, but `~2.0 emit/cycle` under-utilizes verify batch |

## 3. Per-Prompt Results

| Prompt | `K` | Server `tg` (tok/s) | Effective `tok/s` | ms/tok | `pp` (tok/s) | `mtp accept/draft` | Verify Cycles | Emitted / Cycle | Verify Batch Histogram | Output SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `reasoning` | 1 | 21.10 | 21.72 | 46.04 | 46.40 | 123/126 (97.6%) | 126 | 2.03 | `2:126` | `28fcbfff3ff4` |
| `reasoning` | 2 | 24.50 | 25.37 | 39.42 | 41.20 | 161/174 (92.5%) | 92 | 2.78 | `2:10 3:82` | `28fcbfff3ff4` |
| `reasoning` | **3** | **24.90** | **25.79** | **38.78** | 41.20 | 176/198 (88.9%) | 77 | 3.32 | `2:13 3:7 4:57` | `28fcbfff3ff4` |
| `reasoning` | 4 | 23.90 | 24.81 | 40.31 | 40.90 | 185/217 (85.3%) | 69 | 3.71 | `2:13 3:7 4:6 5:43` | `28fcbfff3ff4` |
| `code` | 1 | 18.90 | 19.33 | 51.73 | 40.30 | 110/130 (84.6%) | 130 | 1.97 | `2:130` | `f990d9a76076` |
| `code` | 2 | 20.00 | 20.67 | 48.38 | 40.70 | 142/180 (78.9%) | 100 | 2.56 | `2:20 3:80` | `f990d9a76076` |
| `code` | **3** | **21.40** | **22.14** | **45.16** | 39.90 | 159/201 (79.1%) | 84 | 3.05 | `2:20 3:11 4:53` | `b5531abd18d6` |
| `code` | 4 | 20.50 | 21.18 | 47.21 | 40.50 | 166/221 (75.1%) | 75 | 3.41 | `2:14 3:13 4:11 5:37` | `b5531abd18d6` |
| `prose` | 1 | 17.70 | 18.12 | 55.19 | 39.70 | 100/123 (81.3%) | 123 | 2.08 | `2:123` | `93d885584532` |
| `prose` | **2** | **19.90** | **20.40** | **49.02** | 40.20 | 137/179 (76.5%) | 100 | 2.56 | `2:21 3:79` | `325ce2de5095` |
| `prose` | 3 | 19.10 | 19.63 | 50.94 | 39.60 | 146/207 (70.5%) | 87 | 2.94 | `2:19 3:16 4:52` | `325ce2de5095` |
| `prose` | 4 | 18.30 | 19.04 | 52.52 | 40.00 | 148/221 (67.0%) | 85 | 3.01 | `2:25 3:12 4:20 5:28` | `bdeb77c7e11c` |

## 4. Greedy Equivalence & Recommendation

- **Greedy Equivalence**:
  - `reasoning`: **100% bitwise identical** across all `K = 1..4` (`28fcbfff3ff4...`).
  - `code`: `K = 1, 2` (`f990d9a76076...`) and `K = 3, 4` (`b5531abd18d6...`) diverge at character 709 (`- For SPSC, we need...` vs `- For SPSC lock-free:...`) due to floating-point non-associativity across verify batch sizes (`n=2,3` vs `n=4,5`) on a near-tie greedy logit.
  - `prose`: `K = 1` (`93d885584532...`) diverges at char 232, `K = 2, 3` are identical (`325ce2de5095...`), and `K = 4` (`bdeb77c7e11c...`) diverges at char 1127 for the same near-tie batch-associativity reason.
- **Recommendation**:
  - Keep **`K = 3`** (`--mtp-draft 3`, `--mtp-p-min 0.5`) as the recommended fixed draft length for Bonsai 2.5 27B CPU MTP: it ranks #1 overall (`44.96 ms/tok`, `22.24 eff tok/s`, `+1.4%` over `K=2`, `+3.7%` over `K=4`, `+13.4%` over `K=1`), wins on both reasoning and code, and aligns with the `n=4` (`gemm16_ptq1_0_4`) sweet spot.
  - No model/GGUF metadata defaults were modified.
