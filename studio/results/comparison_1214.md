# Headless HTTP Decode Throughput on `DeepSeek-V4.1-Flash-1214`

Measured on `deepseek-ai/DeepSeek-V4.1-Flash-1214` (4 × latest-generation GPUs, TP = 4) using [`studio/scripts/compare_http.py`](../scripts/compare_http.py) against a resident Option A hot-swap server (`--stop-at-eos 1`, 2 ms file-queue poll, 1 warmup + median of 3 timed repeats per workload).

**Primary metric**: **pure streaming decode throughput** (`stream_tps = (N_last - N_first) / (t_last - t_first)`), strictly excluding prefill, queue wait, TTFT, first-batch tokens, and post-decode finalization. End-to-end throughput (`e2e_tps`) and TTFT are recorded separately as secondary diagnostics in [`comparison_1214.json`](comparison_1214.json).

| Runtime | Pelican SVG (`stream_tps`) | Geology 22 in (`stream_tps`) | Geology 1242 in (`stream_tps`) | Decode `ms/round` | `@3.5` Normalized (`tok/s`) | Median TTFT (`ms`) | Median HTTP Gap (`ms`) | Hot-Swap (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt-6.3-astra-24h` | **1717** | **894** | **836** | **2.829** | **1202–1215** | 31.6 | 8.7 | 50.49 |
| `neon-24h-v38-wob-ke12` | **1678** | **821** | **794** | 3.031 | 1135–1142 | 111.6 | 8.7 | 61.69 |
| `fable-5.2-high` | **1385** | **698** | **683** | 3.595 | 955–966 | 113.8 | 8.9 | 110.61 |
| `deepseek-v4.1-flash-max` | **1051** | **488** | **536** | 4.707 | 719–785 | 120.0 | 10.3 | 2.62 |
| `starter` | **714** | **386** | **323** | 6.872 | 496–507 | 114.6 | 10.3 | 2.53 |

### Secondary Diagnostics (End-to-End TPS & Speculative Acceptance Length)

| Runtime | Pelican `e2e_tps` / `accept_len` | Geology 22 `e2e_tps` / `accept_len` | Geology 1242 `e2e_tps` / `accept_len` |
|---|---:|---:|---:|
| `gpt-6.3-astra-24h` | 1632 / 5.00 | 880 / 2.57 | 824 / 2.42 |
| `neon-24h-v38-wob-ke12` | 1465 / 5.13 | 784 / 2.51 | 754 / 2.45 |
| `fable-5.2-high` | 1266 / 5.02 | 672 / 2.56 | 653 / 2.50 |
| `deepseek-v4.1-flash-max` | 989 / 4.99 | 474 / 2.38 | 517 / 2.39 |
| `starter` | 686 / 4.94 | 377 / 2.67 | 316 / 2.30 |

> **Note (Option A Hot-Swap)**: All 5 runtimes ran sequentially inside one resident server process sharing GPU weights and CUDA context. For official isolated container timing, re-run `compare_http.py` without `--hotswap-url`.
