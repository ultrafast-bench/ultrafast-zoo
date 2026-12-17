# Ultrafast-Bench Studio & End-to-End Benchmark Suite (`studio/`)

This directory provides everything needed to:

1. **Package & serve your own Ultrafast-Bench engine(s) interactively (multimodal-enabled)** — launch any local Ultrafast-Bench runtime directory directly (`serve_demo.sh --runtime-dir ...`), or pack multiple local engines (`pack_engine.py`) for resident-weight **hot-swap** (`serve_hotswap.sh --bundles-dir ...`) behind an editorial Light/Dark web UI, OpenAI `POST /v1/responses`, `POST /v1/chat/completions`, and `POST /v1/messages` endpoints.
2. **Benchmark and compare engines headlessly over HTTP** (`compare_http.py`, `bench_http.py`, `test_responses_api.py`, `demo_multimodal_multiturn.py`, pure Python stdlib) or via **headless Chromium** (`smoke_hotswap_web.py`).
3. **Verify public functional correctness** (`verify_correctness.py`: GSM8K, HumanEval, MATH-500 Thinking, 8K–120K NIAH, Thinking, and Tool Calling) and regenerate comparison tables from archived raw logs (`build_report.py`).

> **Built on Open-Source [NaiveRT Studio](https://github.com/NaiveAI-Labs/NaiveRT/tree/main/apps/studio)**: Ultrafast-Bench Studio's SSE streaming protocol, rolling throughput curve, sandboxed SVG/HTML previews, and canonical Pelican SVG benchmark prompt are adapted directly from the open-source **[NaiveAI-Labs/NaiveRT](https://github.com/NaiveAI-Labs/NaiveRT)** Studio frontend (`apps/studio`). Many thanks to the NaiveRT team — visit **[github.com/NaiveAI-Labs/NaiveRT](https://github.com/NaiveAI-Labs/NaiveRT)** for the upstream runtime and standalone Studio app!
>
> **Release note**: Prebuilt agent runtime bundles are not distributed in this repository. Point the launchers directly at your **[Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench)** `starter/runtime/`, Harbor trial output (`--ufb-trial runs/<job>/<trial>`), or local packed bundles (`--bundles-dir`, created via `studio/scripts/pack_engine.py`).

<p align="center">
  <img src="../docs/assets/studio_pelican_thinking.webp" alt="Ultrafast-Bench Studio live 1x real-time Pelican SVG with Thinking mode" width="840" />
</p>
<p align="center">
  <img src="../docs/assets/studio_home_light.png" alt="Ultrafast-Bench Studio Light mode" width="49%" />
  <img src="../docs/assets/studio_home_dark.png" alt="Ultrafast-Bench Studio Dark mode" width="49%" />
</p>

---

## Directory Structure

```text
studio/
├── adapter/
│   ├── server.py               # HTTP server: Studio UI (/), /v1/responses (JSON+SSE), /v1/chat/completions (JSON+SSE), /v1/messages (SSE), /v1/models, /v1/runtimes, /v1/runtime/switch, /v1/cache/flush, /health
│   ├── responses_api.py        # OpenAI Responses API (/v1/responses) & Chat Completions SSE streaming adapters (multimodal, tools, JSON schema, reasoning)
│   ├── serving_hotswap.py      # Resident TP4 engine (Option A): loads weights once, hot-swaps artifacts in-process + reports stage progress
│   ├── hotswap_manager.py      # Bundle checkout, non-frozen module unloading, engine.__path__ switch, C++ extension name guard
│   ├── serving_engine.py       # Single-artifact device-side --stop-at-eos serving adapter
│   ├── serving_raw.py          # Single-artifact host-batched (64 rounds/batch) EOS adapter (reproduces unmodified archived runs)
│   ├── prefix_cache.py         # Universal single-stream prefix KV cache with dirty-page reset & image SHA-256 keys
│   ├── sglang_prefill_graph.py # Segmented Breakable CUDA Graph prefill (10 buckets, 16..8192)
│   ├── vision_runtime.py       # DeepSeek-V4.1-Flash native 32-layer ViT + 3x3 Aligner & multimodal preprocessing (lazy-loaded)
│   ├── studio_messages.py      # /v1/messages SSE stream formatter (text + image blocks) and telemetry
│   ├── limits.py               # Shared bounds: CONTEXT=131072, MAX_OUTPUT=32768
│   ├── studio/                 # Ultrafast-Bench Studio frontend (index.html, studio.css, studio.js, curve.js, core.js, ...)
│   └── naivert/                # Upstream NaiveRT Studio attribution (LICENSE, NOTICE, SOURCE.md) and canonical examples.json
├── prompts/
│   ├── context1242.txt         # 1,242-token lunar geology prompt
│   └── workloads.json          # Canonical 3-workload specification
├── scripts/
│   ├── pack_engine.py          # Package Ultrafast-Bench runtime dirs or batch-import `ufb run` Harbor jobs into a local --bundles-dir
│   ├── ufb_paths.py            # Resolves Ultrafast-Bench `ufb setup` site TOML ([mounts.dsv41f]) and `--ufb-data-dir` paths
│   ├── serve_demo.sh           # Launch a single Harbor trial (--ufb-trial), runtime dir (--runtime-dir), or packed bundle (--bundles-dir --artifact)
│   ├── serve_hotswap.sh        # Launch resident hot-swap server across your own packed engines (--bundles-dir)
│   ├── container_entry.sh      # Container entrypoint for single-engine mode
│   ├── hotswap_entry.sh        # Container entrypoint for hot-swap mode
│   ├── test_responses_api.py   # Live 12-check E2E test suite for /v1/responses, OpenAI SDK, tools, JSON schema, multimodal, SSE
│   ├── demo_multimodal_multiturn.py # Canonical multimodal-enabled multi-turn demo (same-image & 2-turn 2-different-image KV cache)
│   ├── bench_http.py           # Pure-Python headless HTTP/SSE benchmark (exact /v1/messages protocol)
│   ├── compare_http.py         # One-command multi-engine (--bundles-dir, --hotswap-url, or --endpoints) HTTP comparison
│   ├── verify_correctness.py   # Public functional correctness & per-item parity verifier
│   ├── verify_results.py       # Strict validator for archived 12-request Studio JSONL logs
│   ├── build_report.py         # Rebuilds studio/results/comparison.{md,csv,json}
│   └── smoke_hotswap_web.py    # Playwright Studio UI hot-swap multi-backend smoke & benchmark
└── results/
    ├── comparison.md           # Full 17-artifact + SGLang control Studio comparison table
    ├── comparison.csv          # Detailed per-workload CSV (stream TPS, E2E TPS, @3.5 TPS, accept length, TTFT)
    ├── comparison.json         # Structured JSON summary
    ├── comparison_1214.md      # Headless HTTP streaming decode throughput on DeepSeek-V4.1-Flash-1214
    ├── comparison_1214.json    # Structured 1214 HTTP throughput diagnostics
    ├── correctness_1214.md     # Public correctness & parity report on DeepSeek-V4.1-Flash-1214
    ├── correctness_1214.json   # Per-item correctness JSON on DeepSeek-V4.1-Flash-1214
    └── raw/*.jsonl             # 18 archived Chromium measurement logs (17 artifacts + SGLang control)
```

---

## Part 1: Running Ultrafast-Bench Studio Interactively

### Prerequisites

- **Hardware**: 4 × latest-generation GPUs (TP = 4, `batch_size = 1`).
- **Docker**: Docker with NVIDIA Container Toolkit and the public Ultrafast-Bench base image (`ghcr.io/a-suozhang/ultraspeed-bench-modal@sha256:e07716c8dfc04bcb29fec2d6688c61fd1d94030d9f238a9eba799cd479af8982`, used by default; override with `--image`).
- **Local data** (prepared once via `ufb setup --data-dir /data/ufb --site my-host` in [Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench)):
  - Pass **`--ufb-site /path/to/ultrafast-bench/configs/sites/my-host.toml`** (auto-reads `[mounts.dsv41f]` `USB_HOST_*`), **OR**
  - Pass **`--ufb-data-dir /data/ufb`** (auto-resolves `ckpt`, `weights_cache`, `reference_data`, `flashinfer_cubins`), **OR**
  - Pass individual flags (`--ckpt-dir`, `--weights-cache`, `--ref-dir`, `--cubin-dir`, optional `--source-weights`).

### Option A: Single Engine Direct from Ultrafast-Bench (`serve_demo.sh --ufb-trial` / `--runtime-dir`)

Fastest way to serve a Harbor trial output (`runs/<job>/<trial>/artifacts/task/`) or `starter/runtime/` from [Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench) with zero bundling:

```bash
# Directly from a `ufb run` Harbor trial + `ufb setup` site profile
bash studio/scripts/serve_demo.sh \
  --ufb-trial /path/to/ultrafast-bench/runs/run1/dpsk-v41f-single-stream-decode__xxxx \
  --ufb-site /path/to/ultrafast-bench/configs/sites/my-host.toml \
  --gpus 0,1,2,3 --port 18843

# Or directly from <ultrafast-bench>/starter/runtime + --ufb-data-dir
bash studio/scripts/serve_demo.sh \
  --runtime-dir /path/to/ultrafast-bench/starter/runtime \
  --ufb-data-dir /data/ufb \
  --gpus 0,1,2,3 --port 18843
```

### Option B: Batch-Import / Pack Multiple Engines & Launch Resident Hot-Swap (`pack_engine.py` + `serve_hotswap.sh`)

```bash
# 1. Batch-import starter + all qualified trials from a `ufb run` job directory
python3 studio/scripts/pack_engine.py import-job \
  --ufb-job /path/to/ultrafast-bench/runs/run1 \
  --ufb-repo /path/to/ultrafast-bench \
  --out-dir ./my_engines

# (Or pack single runtimes / trials individually:)
# python3 studio/scripts/pack_engine.py pack --ufb-trial /path/to/runs/run1/<trial> --slug my-opt --out-dir ./my_engines

# 2. Load GPU weights once and hot-swap across all engines in ./my_engines
bash studio/scripts/serve_hotswap.sh \
  --bundles-dir ./my_engines \
  --ufb-site /path/to/ultrafast-bench/configs/sites/my-host.toml \
  --gpus 0,1,2,3 --port 18843
```

*(Pass `--lock-runtime` to lock the Studio UI and `/v1/runtime/switch` to the active engine for shared demos.)*

> **Serving defaults**: `serve_hotswap.sh`, `serve_demo.sh`, and `compare_http.py` enable `--stop-at-eos 1` (`--device-eos`), `--prefix-cache 1`, `--prefill-graph 1`, and 2 ms inbox polling by default. Pass `--no-device-eos` / `--no-prefix-cache` / `--no-prefill-graph` (or `--stop-at-eos 0`) to disable individual features. Add `--dry-run` to inspect the resolved Docker command without GPUs.

### Using the Web UI

1. Wait for `Demo ready: http://127.0.0.1:18843/`.
2. If running on a remote GPU host, forward the port:
   ```bash
   ssh -N -L 18843:127.0.0.1:18843 <gpu-host>
   ```
3. Open <http://127.0.0.1:18843/> in Chrome/Chromium:
   - Use the top **ARTIFACT** dropdown + **Switch** button (in hot-swap mode) to switch across your packed engines without reloading GPU weights. A live progress banner tracks checkout, extension compilation, and CUDA graph capture (first-time C++/CUDA builds take ~30–60 s; cached switches take ~2–4 s).
   - Click **Try the pelican SVG benchmark ↗**, **✦ 2-turn 2-image demo (multimodal-enabled) ↗**, or any example card (**Tetris**, **Poster**, **Pomodoro Timer**, **Interactive Pendulum**, **Vision multi-turn**) to stream live responses with sandboxed SVG/HTML previews or multi-turn image KV-cache telemetry.
   - Watch both the live **Streamed tok/s** curve and the right-hand **Ultrafast-Bench Metric (`Equiv. TPS at 3.5 tok/round`)** card, which normalizes decode speed to the fixed 3.5 tokens/round (50% draft acceptance) shown on the Ultrafast-Bench leaderboard.
   - Toggle **Light / Dark** mode in the top navigation bar or enable **Thinking** mode in the composer.

### HTTP API Endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Ultrafast-Bench Studio web UI |
| `GET /health` | Server health, queue count, slot state (`IDLE` / `BUSY`), `multimodal_enabled` / `vision_enabled`, and active artifact slug |
| `GET /v1/models` | Active model ID (`deepseek-v4.1-flash-<sha8>`), `runtime_commit`, `artifact_slug`, `multimodal_enabled` / `vision_enabled`, `max_output_tokens` (`32768`), `context_length` (`131072`) |
| `GET /v1/runtimes` | Active runtime info, switch history, and all available engines in `--bundles-dir` (hot-swap mode) |
| `POST /v1/runtime/switch` | Hot-swap active artifact (`{"artifact": "<slug|sha>"}`) without reloading weights |
| `GET /v1/runtime/switch/progress` | Non-blocking live hot-swap stage, percent, detail, and elapsed time |
| `POST /v1/cache/flush` | Invalidate the single-stream prefix KV cache |
| `POST /v1/responses` | **Multimodal-enabled** OpenAI Responses API (`stream: false` JSON or `stream: true` SSE; supports `input_text`, `input_image`, multi-turn `function_call`/`function_call_output`, `tools`, `text.format` `json_schema`/`json_object`, and `reasoning.effort`) |
| `POST /v1/chat/completions` | **Multimodal-enabled** OpenAI-compatible greedy chat endpoint (`temperature: 0`, `n: 1`, supports both `stream: false` and `stream: true` SSE; supports `image_url` across multiple turns, `tools`, `thinking_mode`, `reasoning_effort`, and `usage.prompt_tokens_details.cached_tokens`) |
| `POST /v1/messages` | **Multimodal-enabled** native SSE streaming endpoint (`stream: true`, supports text + base64 `image` / `image_url` blocks across multiple turns, emits token progress & speculation telemetry) |

Example `curl`:

```bash
curl -sS http://127.0.0.1:18843/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "active",
    "messages": [{"role": "user", "content": "What is 17 + 25? Reply with the number only."}],
    "temperature": 0,
    "max_tokens": 32
  }'
```

---

## Part 2: Headless HTTP Comparison & Verification

### Compare Artifacts Without a Browser (`compare_http.py`)

Pure Python stdlib — uses the exact `/v1/messages` SSE protocol and 3 canonical workloads (`pelican`, `geology`, `geology1242`, 1 warmup + 3 measured repeats):

```bash
# Fast iteration against a resident hot-swap server running your packed engines
python3 studio/scripts/compare_http.py \
  --hotswap-url http://127.0.0.1:18843 \
  --bundles-dir ./my_engines \
  --artifacts starter my-opt \
  --out-dir studio/results/http_compare

# Official isolated container per engine (reuses `ufb setup` site config)
python3 studio/scripts/compare_http.py \
  --bundles-dir ./my_engines \
  --artifacts starter my-opt \
  --gpus 0,1,2,3 \
  --ufb-site /path/to/ultrafast-bench/configs/sites/my-host.toml \
  --out-dir studio/results/http_compare

# Compare any two already-running endpoints
python3 studio/scripts/compare_http.py \
  --endpoints opt=http://127.0.0.1:18843 baseline=http://127.0.0.1:18844 \
  --out-dir studio/results/http_compare
```

> **Hot-Swap Caveat**: In-process hot-swap shares one CUDA context across switched artifacts. Any artifact launching eager kernels on extra CUDA streams can shift subsequent artifacts into a slightly slower graph launch mode (~0.4 µs/node). Use `serve_hotswap.sh` for interactive demos and rapid iteration; use isolated containers (`compare_http.py --artifacts` without `--hotswap-url`) for official latency measurements.

### Canonical Multimodal-Enabled Multi-Turn Demo (`demo_multimodal_multiturn.py`)

Pure Python stdlib — exercises both **same-image multi-turn follow-up** (`0.0 ms` ViT on Turn 2) and **2-turn 2-different-image comparison** (Turn 1 Image 1 stays 100% KV-cached while only Turn 2 Image 2 runs ViT, ~2 s total wall time):

```bash
python3 studio/scripts/demo_multimodal_multiturn.py \
  --base-url http://127.0.0.1:18843
```

### Benchmark a Single Live Endpoint

```bash
python3 studio/scripts/bench_http.py \
  --base-url http://127.0.0.1:18843 \
  --label 410710a4 \
  --out /tmp/410710a4-http.jsonl
```

### Public Functional Correctness Suite (`verify_correctness.py`)

See [docs/correctness_verification.md](../docs/correctness_verification.md) for the full five-layer engine correctness and verification architecture.

```bash
python3 studio/scripts/verify_correctness.py \
  --hotswap-url http://127.0.0.1:18843 \
  --artifacts starter my-opt \
  --reference starter \
  --tokenizer /path/to/DeepSeek-V4.1-Flash/tokenizer.json \
  --out-dir ./correctness_out
```

---

## Part 3: Browser (Playwright Chromium) UI Verification & Archived Report Rebuild

With Playwright + Chromium installed (`pip install playwright && playwright install chromium`):

```bash
# Automated Studio UI hot-swap multi-backend smoke & benchmark
python3 studio/scripts/smoke_hotswap_web.py \
  --url http://127.0.0.1:18843 \
  --artifacts starter my-opt \
  --workloads pelican geology geology1242
```

### Benchmark Workloads (`studio/prompts/workloads.json`)

| Workload | Input Tokens | Max Output | Thinking | Early EOS | Prompt Source |
|---|---:|---:|---|---|---|
| `pelican` | 26 | 8,192 | Disabled | Allowed | `adapter/naivert/examples.json#pelican` |
| `geology` | 22 | 2,048 | Disabled | Allowed | 3,000-word lunar geology prompt |
| `geology1242` | 1,242 | 2,048 | Disabled | Allowed | `prompts/context1242.txt` |

### Regenerating Comparison Reports Offline

All 18 Chromium measurement logs (17 artifacts + SGLang control) are archived under `studio/results/raw/`. Regenerate `comparison.{md,csv,json}` on CPU at any time:

```bash
python3 studio/scripts/verify_results.py studio/results/raw/*.jsonl
python3 studio/scripts/build_report.py
```

---

## Throughput Metrics & Timing Convention

DeepSeek-V4.1-Flash uses **DSpark** speculative decoding verifying 5 draft tokens per round (`draft_width = 5`).

- **Pure Streaming Decode tok/s (`stream_tps` / `browser_stream_tps`, canonical primary metric)**:
  $$\text{stream\_tps} = \frac{N_{\text{last}} - N_{\text{first}}}{t_{\text{last}} - t_{\text{first}}}$$
  measured strictly from the first received non-empty content delta batch to the final content delta batch. Strictly excludes prefill, queue wait, TTFT, first-batch tokens, and post-decode finalization.
- **Equiv. TPS @ 3.5 tok/round (`stream_tps_at_3_5` / `reference_graph_tps`, Ultrafast-Bench leaderboard metric)**: normalizes engine speed to a fixed **3.5 tokens/round** (50% draft acceptance rate) so prompt-dependent acceptance fluctuations do not skew runtime comparisons. Displayed prominently in the Studio UI's `Ultrafast-Bench Metric` card.
- **TTFT (`ttft_ms` / `first_content_ms`)** & **End-to-End TPS (`e2e_tps` / `browser_e2e_tps`)**: reported separately as secondary latency and full-request diagnostics.

---

## Serving Architecture & Built-In Adapter Optimizations

All Ultrafast-Bench agents optimized block-internal decode kernels (`engine/blocks.py`, `engine/kern.py`, `csrc/`) while the frozen host harness handled prefill and I/O. The `studio/adapter/` layer adds five universal serving capabilities that work across any Ultrafast-Bench runtime (validated across all 17 archived benchmark submissions) without modifying graded decode kernels:

| Capability | Module | Effect |
|---|---|---|
| **Device-side EOS stopping** | `artifacts/patches/device-eos.patch`, `serving_engine.py`, `serving_hotswap.py` | Eliminates 0–63 rounds of host-batched EOS overshoot on early-stopping prompts (+10–13% Pelican `stream_tps`) |
| **Low-latency IPC polling** | `server.py`, `hotswap_entry.sh`, `container_entry.sh` | 2 ms inbox/outbox polling reduces `http_gap` from ~100–200 ms to **6–15 ms** |
| **Single-stream prefix KV cache** | `adapter/prefix_cache.py` | Reuses KV/MLA/Mamba-state prefix across multi-turn chats with exact dirty-page reset; cold/warm output parity preserved |
| **Segmented prefill CUDA graphs** | `adapter/sglang_prefill_graph.py` | Captures 10 power-of-two buckets (`16..8192`) at startup, cutting warm multi-turn prefill to **28–42 ms** |
| **Lazy multimodal vision** | `adapter/vision_runtime.py` | Loads the native 32-layer ViT + 3×3 Aligner on first image request with SHA-256 image-aware KV prefix caching (`0 ms` ViT on cached turns) |

**Scope limits (single-stream demo server)**: `server.py` intentionally uses a lightweight stdlib `ThreadingHTTPServer` with single-slot serialization (`batch_size = 1`, `temperature = 0`, 64-round SSE streaming batches) to isolate single-stream decode throughput cleanly. Production multi-tenant deployments would replace the file queue with an async IPC ring buffer, per-round streaming, and dynamic batching.
