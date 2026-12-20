# Benchmark Plots & Data

Gallery of all current benchmark plots (`xellm` commit `33f4b57` with tuned `gpu_batch_cap` / `gpu_min_n` crossovers and `ACT_F16` 2D L2 swizzling vs `llama.cpp` `15dd330d` Vulkan and SYCL).

## Overview

### Full prompt-processing sweep (`pp=2..1024`, log-Y)

![Combined 5-model prompt processing comparison (log scale)](20261220_1502_pp_compare_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

### Prompt processing across KV depths

![Prompt processing comparison across KV depths](20261220_1502_pp_compare_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d_depths.png)

## Per-model plots (TG & PP)

### LFM3-1.7B (`QAD-Q4_0`)

![LFM3 generation rates over 1,024 tokens for xellm, Vulkan and SYCL](20261220_1502_tg1024_compare_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

![LFM3 prompt processing throughput across prompt sizes (log scale)](20261220_1502_pp_compare_LFM3-1.7B_Q4_0_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

### Qwen3.5-9B (`Q4_0`)

![Qwen3.5 generation with and without MTP over 1,024 tokens](20261220_1502_tg1024_compare_xellm-mtp-33f4b57_xellm-33f4b57_llama-vulkan-mtp-15dd330d_llama-vulkan-15dd330d_llama-sycl-mtp-15dd330d_llama-sycl-15dd330d.png)

![Qwen3.5 prompt processing throughput across prompt sizes (log scale)](20261220_1502_pp_compare_Qwen3.5-9B-Q4_0_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

### Gemma-4-12B (`QAT UD-Q4_K_XL`)

![Gemma-4 generation with and without MTP over 1,024 tokens](20261220_1502_tg1024_compare_gemma-4-12B_QAT_UD-Q4_K_XL_xellm-mtp-33f4b57_xellm-33f4b57_llama-vulkan-mtp-15dd330d_llama-vulkan-15dd330d_llama-sycl-mtp-15dd330d_llama-sycl-15dd330d.png)

![Gemma-4 prompt processing throughput across prompt sizes (log scale)](20261220_1502_pp_compare_gemma-4-12B_QAT_UD-Q4_K_XL_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

### Bonsai-2.5-27B (`PTQ1_0`)

![Bonsai generation with and without NextN over 1,024 tokens](20261220_1502_tg1024_compare_Bonsai-2.5-27B_xellm-mtp-33f4b57_xellm-33f4b57.png)

![Bonsai prompt processing throughput across prompt sizes (log scale)](20261220_1502_pp_compare_Bonsai-2.5-27B_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

### Inkling-2 Mini (`UD-Q4_K_XL`)

![Inkling-2 Mini with and without DSpark over 256 tokens](20261220_1502_tg256_compare_Inkling-2-Mini-UD-Q4_K_XL_xellm-dspark-33f4b57_xellm-33f4b57_llama-vulkan-dspark-15dd330d_llama-vulkan-15dd330d_llama-sycl-dspark-15dd330d_llama-sycl-15dd330d.png)

![Inkling-2 Mini prompt processing throughput across prompt sizes (log scale)](20261220_1502_pp_compare_Inkling-2-Mini-UD-Q4_K_XL_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

### Qwen4-35B-A3B (`UD-IQ4_XS`)

![Qwen4 with and without MTP over 256 tokens](20261220_1502_tg256_compare_xellm-mtp-33f4b57_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

![Qwen4 prompt processing throughput across prompt sizes (log scale)](20261220_1502_pp_compare_Qwen4-35B-A3B-UD-IQ4_XS_xellm-33f4b57_llama-vulkan-15dd330d_llama-sycl-15dd330d.png)

## Raw CSV data

| Metric | Engine | File |
|---|---|---|
| Prompt processing (`pp=2..1024`) | `xellm` (`33f4b57`) | [20261220_1720_pp_xellm_33f4b57.csv](20261220_1720_pp_xellm_33f4b57.csv) |
| Prompt processing (`pp=2..1024`) | `llama-vulkan` (`15dd330d`) | [20261205_0226_pp_llama-vulkan_15dd330d.csv](20261205_0226_pp_llama-vulkan_15dd330d.csv) |
| Prompt processing (`pp=2..1024`) | `llama-sycl` (`15dd330d`) | [20261205_0226_pp_llama-sycl_15dd330d.csv](20261205_0226_pp_llama-sycl_15dd330d.csv) |
| TG 1,024 summary / trace | `xellm` (`33f4b57`) | [summary](20261220_1502_tg1024_summary_xellm_33f4b57.csv) · [trace](20261220_1502_tg1024_xellm_33f4b57.csv) |
| TG 1,024 MTP summary / trace | `xellm-mtp` (`33f4b57`) | [summary](20261220_1502_tg1024_summary_xellm-mtp_33f4b57.csv) · [trace](20261220_1502_tg1024_xellm-mtp_33f4b57.csv) |
| TG 1,024 summary / trace | `llama-vulkan` (`15dd330d`) | [summary](20261220_1509_tg1024_summary_llama-vulkan_15dd330d.csv) · [trace](20261220_1509_tg1024_llama-vulkan_15dd330d.csv) |
| TG 1,024 MTP summary / trace | `llama-vulkan-mtp` (`15dd330d`) | [summary](20261220_1539_tg1024_summary_llama-vulkan-mtp_15dd330d.csv) · [trace](20261220_1539_tg1024_llama-vulkan-mtp_15dd330d.csv) |
| TG 1,024 summary / trace | `llama-sycl` (`15dd330d`) | [summary](20261220_1509_tg1024_summary_llama-sycl_15dd330d.csv) · [trace](20261220_1509_tg1024_llama-sycl_15dd330d.csv) |
| TG 1,024 MTP summary / trace | `llama-sycl-mtp` (`15dd330d`) | [summary](20261220_1539_tg1024_summary_llama-sycl-mtp_15dd330d.csv) · [trace](20261220_1539_tg1024_llama-sycl-mtp_15dd330d.csv) |
| TG 256 summary / trace | `xellm` (`33f4b57`) | [summary](20261220_1502_tg256_summary_xellm_33f4b57.csv) · [trace](20261220_1502_tg256_xellm_33f4b57.csv) |
| TG 256 MTP summary / trace | `xellm-mtp` (`33f4b57`) | [summary](20261220_1502_tg256_summary_xellm-mtp_33f4b57.csv) · [trace](20261220_1502_tg256_xellm-mtp_33f4b57.csv) |
| TG 256 DSpark summary / trace | `xellm-dspark` (`33f4b57`) | [summary](20261220_1502_tg256_summary_xellm-dspark_33f4b57.csv) · [trace](20261220_1502_tg256_xellm-dspark_33f4b57.csv) |
| TG 256 summary / trace | `llama-vulkan` (`15dd330d`) | [summary](20261205_0237_tg256_summary_llama-vulkan_15dd330d.csv) · [trace](20261205_0237_tg256_llama-vulkan_15dd330d.csv) |
| TG 256 DSpark summary / trace | `llama-vulkan-dspark` (`15dd330d`) | [summary](20261220_1605_tg256_summary_llama-vulkan-dspark_15dd330d.csv) · [trace](20261220_1605_tg256_llama-vulkan-dspark_15dd330d.csv) |
| TG 256 summary / trace | `llama-sycl` (`15dd330d`) | [summary](20261205_0245_tg256_summary_llama-sycl_15dd330d.csv) · [trace](20261205_0245_tg256_llama-sycl_15dd330d.csv) |
| TG 256 DSpark summary / trace | `llama-sycl-dspark` (`15dd330d`) | [summary](20261220_1605_tg256_summary_llama-sycl-dspark_15dd330d.csv) · [trace](20261220_1605_tg256_llama-sycl-dspark_15dd330d.csv) |
