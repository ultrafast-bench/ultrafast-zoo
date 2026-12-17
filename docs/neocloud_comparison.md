# Comparison with Neocloud Providers (`DeepSeek-V4.1-Flash-1017`)

This document compares Ultrafast-Zoo's archived benchmark measurements for our top 24 h agent-optimized runtimes — **`gpt-6.3-astra-24h`** (`1c420bc6`, `2.238×` verifier speedup) and **`neon-24h-v38-wob-ke12`** (`410710a4`, `2.046×` verifier speedup) running locally on **4 × latest-generation GPUs (TP = 4)** — against published Neocloud serverless benchmarks on the exact same **`DeepSeek-V4.1-Flash-1017`** checkpoint across two external evaluation suites:

1. **Artificial Analysis Performance v3 Equivalent Workload (`DeepSeek V4.1 Flash 1017 (Max)`)** — comparing against top Neocloud providers (Databricks FAST, Fireworks ULTRA FAST, Baseten FAST, LithosAI ULTRA CHAT, Inco FAST, Together AI, Nebius FAST, etc.).
2. **LiveCodeBench v6 Hard (`DeepSeek-V4.1-Flash-1017`)** — comparing directly against Fireworks AI's official *"DeepSeek V4.1 Flash 1017 Ultra-fast"* announcement (December 2, 2026).

<p align="center">
  <img src="assets/neocloud_comparison.png" alt="Self-Hosted 4-GPU Agent Engines vs Published Neocloud Tiers on DeepSeek-V4.1-Flash-1017" width="940" />
</p>

---

## 1. Artificial Analysis v3 Equivalent Benchmark (`DeepSeek-V4.1-Flash-1017`, Max Reasoning)

### 1.1 Methodology & Metric Alignment

Artificial Analysis's **Output Speed (`DeepSeek V4.1 Flash 1017 (Max)`)** leaderboard measures **end-to-end output speed including TTFT** (`output_tokens / total_request_time`), averaged 50/50 across:
- **Single-request long-context tiers**: `1k`, `10k`, and `100k` input tokens (long reasoning generations, `reasoning_effort = max`).
- **Multi-turn agentic sessions**: realistic multi-turn coding/debugging and ops-incident tool-calling trajectories where prefix caching accelerates repeated context across turns.

We evaluated **`gpt-6.3-astra-24h`** (`1c420bc6`) and **`neon-24h-v38-wob-ke12`** (`410710a4`) locally on **4 × latest-generation GPUs (TP = 4)** in isolated Docker containers using the default Ultrafast-Zoo serving stack (`serve_demo.sh --device-eos --prefix-cache 1 --prefill-graph 1`, 2 ms inbox poll, `max_tokens = 8192`, `reasoning_effort = max`, 1 warmup + prefix flush before measurement).

### 1.2 Measured Results (`gpt-6.3-astra-24h`, `1c420bc6` on `1017`)

| AA v3 Workload Slice | Prompt Tokens | Median Prefill / TTFT | Pure Decode TPS *(primary, excl. TTFT)* | AA v3 E2E TPS *(incl. TTFT)* | Decode `ms/round` |
|---|---:|---:|---:|---:|---:|
| **Single-Request · 1k** (`2` prompts, `8,192` out) | ~922 | 124.0 ms *(46.4 ms warm)* | **1,093.8 tok/s** | **1,073.9 tok/s** | 2.819 |
| **Single-Request · 10k** (`2` prompts, `8,192` out) | ~9,982 | 212.2 ms | **1,071.9 tok/s** | **1,038.0 tok/s** | 2.832 |
| **Single-Request · 100k** (`2` prompts, `8,192` out) | ~100,011 | 2,008.2 ms *(cold 100K)* | **1,216.4 tok/s** | **908.8 tok/s** | 2.921 |
| **Single-Request Mean** (`1k / 10k / 100k`) | — | — | **1,127.4 tok/s** | **1,006.9 tok/s** | 2.857 |
| **Multi-Turn Agentic** (`2` sessions, `10` tool turns) | 427 → 6,542 | **28.0–39.7 ms** *(warm turns)* | **1,237.9 tok/s** | **962.5 tok/s** | ~2.85 |
| **Overall AA v3 Composite (50 / 50)** | — | — | **1,182.7 tok/s** | **984.7 tok/s** | **~2.85** |

- **Impact of universal prefix cache + segmented prefill CUDA graphs**: Enabling `--prefix-cache 1 --prefill-graph 1` (`studio/adapter/prefix_cache.py` + `sglang_prefill_graph.py`) cut multi-turn warm prefill to **28–40 ms** and raised overall AA v3 E2E throughput without touching graded decode kernels:
  - `gpt-6.3-astra-24h` (`1c420bc6`): **748.4 → 984.7 tok/s E2E** (**+31.6%**, pure decode **1,182.7 tok/s**)
  - `neon-24h-v38-wob-ke12` (`410710a4`): **656.5 → 851.6 tok/s E2E** (**+29.7%**, pure decode **1,042.1 tok/s**, single-request E2E **901.5 tok/s**)

### 1.3 Reference Comparison vs Published Artificial Analysis Neocloud Leaderboard (`1017 Max`)

Published AA leaderboard figures as of December 15, 2026 (`Output Speed: DeepSeek V4.1 Flash 1017 (Max)`, output tokens divided by total request time including TTFT):

| Provider / Runtime | Deployment Scope | Pure Decode TPS *(excl. TTFT)* | AA v3 E2E Output Speed *(incl. TTFT)* |
|---|---|---:|---:|
| *Databricks (FAST)* | *Cloud serverless (published AA)* | *—* | *1,107 tok/s* |
| **`gpt-6.3-astra-24h` (`1c420bc6`, 4 GPUs)** | **Self-hosted 4 GPUs (TP4, `batch_size = 1`, no PD disagg)** | **1,182.7 tok/s** | **984.7 tok/s** *(1,006.9 single-req)* |
| *Fireworks (ULTRA FAST)* | *Cloud serverless (published AA)* | *—* | *932 tok/s* |
| *Baseten (FAST)* | *Cloud serverless (published AA)* | *—* | *925 tok/s* |
| *LithosAI (ULTRA CHAT)* | *Cloud serverless (published AA)* | *—* | *915 tok/s* |
| **`neon-24h-v38-wob-ke12` (`410710a4`, 4 GPUs)** | **Self-hosted 4 GPUs (TP4, `batch_size = 1`, no PD disagg)** | **1,042.1 tok/s** | **851.6 tok/s** *(901.5 single-req)* |
| *Inco (FAST)* | *Cloud serverless (published AA)* | *—* | *538 tok/s* |
| *LithosAI (ULTRA)* | *Cloud serverless (published AA)* | *—* | *492 tok/s* |
| *Together AI* | *Cloud serverless (published AA)* | *—* | *455 tok/s* |
| *Nebius (FAST)* | *Cloud serverless (published AA)* | *—* | *402 tok/s* |
| *DeepSeek (Official API)* | *Cloud serverless (published AA)* | *—* | *223 tok/s* |

**Key takeaway**: Serving an autonomously agent-built open-source decode runtime on just **4 local latest-generation GPUs (TP = 4)** without PD disaggregation delivers a single-stream experience on par with — and for `gpt-6.3-astra-24h` ahead of — commercial Neocloud **Ultra-Fast** tiers, reaching **1,182.7 tok/s pure decode** and **984.7 tok/s AA v3-equivalent E2E** (**1,006.9 tok/s** on single-request tiers), surpassing published Fireworks (`932`), Baseten (`925`), and LithosAI (`915`) Ultra-Fast tiers and trailing only Databricks FAST (`1,107 tok/s`).

> **Reference caveat**: Published Artificial Analysis cloud numbers reflect different proprietary prompt sets under live concurrent serving (including network RTT and potentially larger, undisclosed multi-GPU or PD-disaggregated deployments), whereas our local evaluation runs an equivalent `1k / 10k / 100k` + multi-turn workload on dedicated 4-GPU loopback HTTP (`batch_size = 1`). Treat this comparison as a practical user-experience reference rather than an identical controlled setting.

---

## 2. LiveCodeBench v6 Hard Comparison vs Fireworks AI (`DeepSeek-V4.1-Flash-1017 Ultra-fast`)

We also evaluated **`gpt-6.3-astra-24h`** (`1c420bc6`), **`neon-24h-v38-wob-ke12`** (`410710a4`), and unmodified **`starter`** (`6b80b1e8`) on **20 hard LiveCodeBench v6 problems** (`livecodebench/code_generation_lite`, `test6`, AtCoder problems `abc387_f`–`abc394_g`, graded against all 41–43 official public + private test cases per problem) in full Thinking mode (`max_tokens = 20480`, `--stop-at-eos 1`, 2 ms queue poll, `temperature = 0`), matching the workload described in Fireworks AI's December 2, 2026 announcement (*"DeepSeek V4.1 Flash 1017 Ultra-fast is now generally available on Fireworks"*).

Primary throughput metric: **pure streaming decode throughput** (`stream_tps = (N_last - N_first) / (t_last - t_first)`), strictly excluding prefill, queue wait, TTFT, first-batch tokens, and post-decode finalization. End-to-end throughput (`e2e_tps`), wall time, and Pass@1 are reported as secondary diagnostics.

| Runtime / Service | Commit / Scope | Official Pass@1 | Median `stream_tps` *(primary)* | Aggregate `stream_tps` | Peak `stream_tps` | Aggregate `e2e_tps` *(incl. TTFT)* | Median Problem (`tok` / `s`) | 11k-tok Equiv. Wall Time | 20-Problem Total Time | Decode `ms/round` | `accept_len` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gpt-6.3-astra-24h`** | `1c420bc6` *(24h agent)* | 12/20 (60.0%) | **1,236.8** | **1,249.9** | **1,472.3** | **1,221.7** | 12,866 tok / 10.19 s | **9.00 s** | **3.53 min** *(258.5k tok)* | **2.798** | 3.52 |
| **`neon-24h-v38-wob-ke12`** | `410710a4` *(24h agent)* | **13/20 (65.0%)** | **1,113.1** | **1,113.8** | **1,375.7** | **1,087.0** | 11,165 tok / 10.13 s | **10.12 s** | **3.60 min** *(234.8k tok)* | **3.046** | 3.47 |
| **`starter`** *(unmodified ref)* | `6b80b1e8` *(starter)* | 13/20 (65.0%) | 556.9 | 552.8 | 662.5 | 547.0 | 12,773 tok / 23.49 s | 20.11 s | 7.57 min *(248.4k tok)* | 6.347 | 3.57 |
| *Fireworks Blog (`1017 Ultra-fast`)* | *cloud serverless* | *parity claimed* | *> 1,200 (claimed)* | *—* | *—* | *~917 (11k / 12 s)* | *~11,000 tok / 12.0 s* | *~12.0 s* | *17 min / 40 att (~8.5 m / 20)* | *—* | *—* |

### Speed, Correctness & Speculation Parity on LiveCodeBench Hard

- **Beating Fireworks' published blog speed**: `gpt-6.3-astra-24h` reaches **1,249.9 tok/s** aggregate pure decode (**1,472.3 tok/s** peak, **1,221.7 tok/s** E2E) and **9.00 s** equivalent 11k-token wall time (**1.33× faster** than Fireworks' published `~12.0 s`); `neon-24h-v38-wob-ke12` reaches **10.12 s** (**1.19× faster**).
- **Pass@1 parity**: `neon-24h-v38-wob-ke12` matched unmodified `starter` at **13/20 (65.0%)**, and `gpt-6.3-astra-24h` scored **12/20 (60.0%)** (within ±1 item greedy TP4 variance on `n = 20` hard problems; on our larger 349-task public downstream sweep in [docs/correctness_verification.md](correctness_verification.md), `gpt-6.3-astra-24h` matches `starter` at `97.7% vs. 97.7%` exact pooled accuracy).
- **Zero speculative-acceptance degradation**: Median speculative acceptance length remained virtually identical across all three runtimes (`3.52` vs `3.47` vs `3.57` tokens/round), confirming that kernel fusion and CUDA Graph optimization preserve DeepSeek-V4.1-Flash's native draft-model verification dynamics.

---

## 3. Architectural Comparison & Direct Live API A/B Protocol

| Dimension | Ultrafast-Zoo (`gpt-6.3-astra-24h` / `neon-24h`) | Proprietary Neocloud Ultra-Fast Tiers *(Databricks / Fireworks / Baseten)* |
|---|---|---|
| **Optimization paradigm** | Autonomous 24 h AI-agent optimization (open-source solving trajectories + serving & verification harness) | Proprietary internal kernel & serving teams / recursive optimization loops |
| **Deployment scope** | Single-node **4 × latest-generation GPUs (TP = 4)**, specialized `batch_size = 1` static CUDA Graph decode | Multi-tenant cloud serverless (undisclosed GPU count/type, typically PD-disaggregated) |
| **Key techniques** | Custom TMA MXFP4/MXFP8 `tcgen05` kernels, split-K / stream-K scheduling, native draft verification, device-side EOS, single-stream prefix cache + segmented prefill CUDA graphs | Custom attention/MoE kernels, packed KV layouts, PD disaggregation, dynamic batching, native draft speculative decoding |
| **Weights & compute precision** | Unmodified official DeepSeek-V4.1-Flash weights (native W4A8 MoE + W8A8 dense, FP32 accumulation) | Unmodified official DeepSeek-V4.1-Flash weights |
| **Availability** | Open-source self-hosted serving harness & BYO-engine workflow (Apache 2.0) | Hosted serverless APIs |

### Protocol for a Direct Live API Head-to-Head

If you have API credentials for Fireworks, Databricks, Baseten, or another Neocloud provider and want an exact head-to-head A/B against your local 4-GPU engine:

1. **Match the checkpoint**: Compare `1017` serverless endpoints strictly against local `DeepSeek-V4.1-Flash-1017` (do not mix `1017` and `1214`, because `1214` exhibits ~10–13% higher free-text speculative acceptance length).
2. **Use pure streaming decode throughput (`stream_tps`) as primary metric**: Measure `(N_last - N_first) / (t_last - t_first)` over SSE deltas so fixed internet RTT cancels out; report TTFT and `e2e_tps` separately. On Fireworks, pass `"perf_metrics_in_response": true` to cross-check server-side decode speed directly against local `decode_tps`.
3. **Align thinking & token counting**: Match `thinking` / `reasoning_effort` settings on both sides and re-tokenize streamed outputs with the same `DeepSeek-V4.1-Flash` `tokenizer.json`.
4. **Control for variance**: Run `1 warmup + 5 repeats`, reporting both median and p90/max to capture unloaded single-stream latency on multi-tenant cloud endpoints.
