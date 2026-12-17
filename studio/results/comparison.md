# Ultrafast-Bench Studio Streaming Decode Benchmark Results

Pure streaming decode throughput (`browser_stream_tps`, tok/s) measured in headless Chromium via Studio (`POST /v1/messages`, streaming SSE, thinking disabled) on 4 × latest-generation GPUs (TP = 4). Timing strictly excludes prefill, queue wait, TTFT, and post-decode finalization: `(N_last - N_first) / (t_last - t_first)` from the first received content batch to the final content batch. Each artifact runs 1 warmup + 3 measured requests per workload; values are medians.
Published artifacts measured: **17 / 17** (+ same-GPU SGLang serving control `sglang-front-24736433`).

| Artifact | Pelican SVG (stream tok/s) | Lunar Geology 22 in (stream tok/s) | Lunar Geology 1242 in (stream tok/s) |
|---|---:|---:|---:|
| Gemini 4 Neon (24h) xhigh (`410710a4`) | 1521 | 735 | 703 |
| SGLang + sgl-nvidia-mega ae42f19 (`sglang-front-24736433`) | 1621 | 707 | 689 |
| GPT-6.2 Sol high (`b9da235e`) | 1253 | 595 | 613 |
| Fable 5.2 high (`a49c0694`) | 1349 | 637 | 604 |
| Gemini 4 Neon (8h) xhigh (`33790d58`) | 1404 | 637 | 595 |
| Gemini 4 Carbon high (`15b05f39`) | 1253 | 566 | 587 |
| GPT-6.2 Astra high (`6fbc5bff`) | 1192 | 617 | 587 |
| Hy4 max (`60fffdff`) | 1125 | 523 | 563 |
| Kimi K3.1 Pro default (`ecbeeccd`) | 1149 | 562 | 530 |
| Amazon Ergo max (`683bfa9f`) | 1032 | 533 | 516 |
| Opus 5.5 high (`d3e7a3f0`) | 1213 | 551 | 516 |
| DeepSeek V4.1 Flash max (`c43eed90`) | 1047 | 510 | 477 |
| MiMo V2.6 Pro default (`fdd0e2e7`) | 1061 | 469 | 456 |
| DeepSeek V4.1 Flash without Skill max (`67ee6b34`) | 876 | 466 | 451 |
| GLM 5.4 default (`fb31b1d6`) | 852 | 412 | 423 |
| MiniMax M4 default (`7b5864ff`) | 778 | 421 | 400 |
| Qwen 4 Max default (`0e710a50`) | 797 | 418 | 387 |
| Starter (`6b80b1e8`) | 698 | 361 | 349 |

## Comparison vs Same-GPU SGLang (`sgl-nvidia-mega ae42f19`, Pure Streaming Decode)

- **Pelican SVG**: fastest unmodified artifact is `neon-24h-v38-wob-ke12` (1521 tok/s) vs SGLang 1621 tok/s (-6.2%).
- **Lunar geology (22 input)**: fastest unmodified artifact is `neon-24h-v38-wob-ke12` (735 tok/s) vs SGLang 707 tok/s (+3.9%).
- **Lunar geology (1242 input)**: fastest unmodified artifact is `neon-24h-v38-wob-ke12` (703 tok/s) vs SGLang 689 tok/s (+2.0%).

## Measurement Protocol

- **Hardware**: 4 × latest-generation GPUs (TP = 4, `batch_size = 1`, single serial request), all loading the same DeepSeek-V4.1-Flash checkpoint.
- **Client**: Headless Chromium drives the Studio UI (`POST /v1/messages`, SSE streaming, `thinking: disabled`). Pelican SVG uses 26 input tokens / 8,192 max output tokens; lunar geology workloads use 22 and 1,242 input tokens / 2,048 max output tokens. Early EOS stopping is allowed. Under greedy decoding (`temperature = 0`), TP4 floating-point reduction order causes minor repeat-to-repeat token/SHA variation across all runtimes (including SGLang); tables report medians over 3 timed repeats.
- **Canonical throughput metric**: 1 warmup + 3 timed requests per workload per artifact; table reports median **pure streaming decode throughput** (`browser_stream_tps = (N_last - N_first) / (t_last - t_first)`), measured strictly from the first received content batch to the final content batch so prefill, queue wait, TTFT, and post-decode finalization are excluded.
- **EOS stopping (archived runs vs current serving defaults)**: All 17 archived raw logs in `studio/results/raw/` used the original host-batched 64-round EOS adapter (`studio/adapter/serving_raw.py`), which incurs 0–63 rounds of EOS overshoot on early-stopping workloads such as Pelican SVG (e.g., `410710a4` achieves ~1,521 tok/s host-batched vs ~1,678–1,715 tok/s with device-side EOS). Current `serve_demo.sh`, `compare_http.py`, and `serve_hotswap.sh` enable `--device-eos` (`artifacts/patches/device-eos.patch`) by default; pass `--no-device-eos` to reproduce the archived unmodified host-batched-64 behavior.
- **SGLang control**: SGLang `2473643354` + `sgl-nvidia-mega ae42f199b2`, with prefix cache flushed before every request. SGLang is a general-purpose serving engine supporting dynamic batching and per-round streaming, whereas Ultrafast-Bench runtimes are specialized `batch_size = 1` static CUDA Graph decode engines; this comparison isolates single-stream low-latency decode throughput.
- **Artifacts & logs**: `comparison.csv` includes pure streaming decode TPS (`browser_stream_tps`), end-to-end TPS (`browser_e2e_tps`), normalized TPS at 3.5 tokens/round (`stream_tps_at_3_5`), actual accept length, draft acceptance %, and TTFT. Raw per-request records live in `studio/results/raw/*.jsonl`.
