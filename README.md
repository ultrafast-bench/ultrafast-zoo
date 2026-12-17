<div align="center">
  <h1>Ultrafast-Zoo</h1>
  <p><b>Open-source solving trajectories, verifier &amp; benchmark reports, and the Ultrafast-Bench Studio serving, packaging &amp; verification suite for DeepSeek-V4.1-Flash single-stream decode runtimes.</b></p>
  <p>
    <a href="https://ultrafast-bench.github.io/"><img src="https://img.shields.io/badge/Website-Project%20Page-1557e6?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page" /></a>
    <a href="https://github.com/ultrafast-bench/ultrafast-bench"><img src="https://img.shields.io/badge/Benchmark-Ultrafast--Bench-181717?style=for-the-badge&logo=github&logoColor=white" alt="Ultrafast-Bench" /></a>
    <a href="https://github.com/NaiveAI-Labs/NaiveRT"><img src="https://img.shields.io/badge/Studio%20Base-NaiveRT%20Studio-0ea5e9?style=for-the-badge&logo=github&logoColor=white" alt="NaiveRT Studio" /></a>
    <a href="https://huggingface.co/datasets/A-suozhang/ultrafast-bench-data"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HF Dataset" /></a>
    <a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash"><img src="https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash-4D6BFE?style=for-the-badge&logo=huggingface&logoColor=white" alt="DeepSeek-V4.1-Flash" /></a>
  </p>
</div>

> **Release Scope**: This repository publishes **24 solving trajectories** (plus a zero-dependency local **Trajectory Visualizer**), **17 offline verifier & benchmark reports**, and the complete **Ultrafast-Bench Studio serving, packaging, and verification suite** (`studio/`, `artifacts/patches/`). Prebuilt agent-optimized runtime bundles are not distributed; use the [Bring Your Own Engine guide](#bring-your-own-engine-from-ultrafast-bench-to-live-endpoint--tests) to serve and verify any runtime from [Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench) (`starter/runtime/` or your own `ufb run` trials).

## What Is Included

- **[24 solving trajectories](trajectories/README.md) & [local Trajectory Visualizer](#interactive-local-trajectory-visualizer)**: 13 standalone 8 h leaderboard runs, 3 [GPT-6.3 Astra high continuation segments](trajectories/README.md#gpt-63-astra-high-continuation-chain-0-h--24-h-project-page--full-seg-3-to-392-h), 5 Gemini 4 Neon 24 h segments, 2 [DeepSeek V4.1 Flash 1214 Max 24 h segments](trajectories/README.md#deepseek-1214-max), and 1 tool ablation ([manifest](trajectories/index.json), [task prompt](trajectories/TASK_PROMPT.md)).
- **17 offline verifier reports (`catalog/verifier/`) & full benchmark records (`studio/results/`)**: `reward.json` & `all.report.md` (`11/11` checks passed on 17/17 optimized submissions), 18 raw Chromium measurement logs, 349-task public downstream parity on `DeepSeek-V4.1-Flash-1214` ([docs/correctness_verification.md](docs/correctness_verification.md)), and Neocloud comparisons ([docs/neocloud_comparison.md](docs/neocloud_comparison.md)).
- **Ultrafast-Bench Studio serving, packaging & testing harness (`studio/`, `artifacts/patches/`)**: Built on open-source **[NaiveRT Studio](https://github.com/NaiveAI-Labs/NaiveRT/tree/main/apps/studio)** ([NaiveAI-Labs/NaiveRT](https://github.com/NaiveAI-Labs/NaiveRT)) with direct `ufb setup` / `ufb run` integration, resident-weight hot-swap, universal serving optimizations (device-side EOS, prefix KV cache, segmented prefill CUDA graphs, lazy multimodal ViT), OpenAI `/v1/responses` & `/v1/chat/completions` + `/v1/messages` SSE endpoints, and full accuracy/speed test scripts.

<p align="center">
  <img src="docs/assets/studio_pelican_thinking.webp" alt="Ultrafast-Bench Studio live 1x real-time Pelican SVG with Thinking mode" width="880" />
  <br />
  <em>Live <b>1× real-time</b> <b>Ultrafast-Bench Studio</b> recording on 4 × latest-generation GPUs (TP = 4, <code>gpt-6.3-astra-24h</code> / <code>1c420bc6</code>): Pelican SVG with Thinking mode (10,561 tokens in 6.5 s — <b>1,982 tok/s</b> peak streamed, <b>1,617 tok/s</b> actual decode, <b>1,243 tok/s</b> Ultrafast-Bench normalized @ 3.5 tok/round).</em>
</p>

<details>
  <summary><b>More Ultrafast-Bench Studio screenshots (Light &amp; Dark mode)</b></summary>
  <br />
  <p align="center">
    <img src="docs/assets/studio_home_light.png" alt="Ultrafast-Bench Studio landing page (Light mode)" width="49%" />
    <img src="docs/assets/studio_home_dark.png" alt="Ultrafast-Bench Studio landing page (Dark mode)" width="49%" />
  </p>
</details>

---

## Self-Hosted 4-GPU Ultra-Fast Experience vs. Published Neocloud Tiers (`DeepSeek-V4.1-Flash-1017`)

Served locally on **4 × latest-generation GPUs (TP = 4)** with Ultrafast-Zoo's universal serving layer (prefix cache, segmented prefill CUDA graphs, device-side EOS), `gpt-6.3-astra-24h` (`1c420bc6`, graded decode kernels unmodified) delivers a single-user experience matching commercial Neocloud **Ultra-Fast** tiers (**985 tok/s E2E**, **1,183 tok/s** pure decode on an AA v3-equivalent workload) and beats Fireworks' published LiveCodeBench v6 Hard blog figure (**9.00 s** vs. `~12.0 s`, **1.33× faster**). Full tables and live A/B protocol: [docs/neocloud_comparison.md](docs/neocloud_comparison.md).

<p align="center">
  <img src="docs/assets/neocloud_comparison.png" alt="Per-User Speed Experience: 4-GPU Agent Engines vs Published Neocloud Tiers on DeepSeek-V4.1-Flash-1017" width="940" />
</p>

---

## Zero Accuracy Degradation & Published Benchmarks

Ultrafast-Bench enforces strict numerical correctness gates (`T0`–`T2`) and private held-out verification (exact private scenarios and thresholds are withheld to prevent benchmark contamination) so 2×+ speedups **do not degrade downstream accuracy**. As an independent, publicly reproducible check on **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`temperature = 0`, TP = 4) across **349 public tasks**, unmodified 24 h agent-built engines match `starter` with **zero benchmark degradation** (`97.6%–100.0%` per-item outcome parity; see [docs/correctness_verification.md](docs/correctness_verification.md), [studio/results/correctness_1214.md](studio/results/correctness_1214.md), and [studio/results/comparison_1214.md](studio/results/comparison_1214.md)).

<p align="center">
  <img src="docs/assets/correctness_parity.png" alt="Zero Accuracy Degradation Across 349 Public Tasks on DeepSeek-V4.1-Flash-1214" width="940" />
</p>

| Runtime | GSM8K (`n=100`) | HumanEval (`164/164`) | MATH-500 Thinking (`n=50`) | 8K–120K NIAH (`n=17`) | Thinking (`n=8`) | Tool Calling (`n=10`) | Pelican `stream_tps` | Geology 22 `stream_tps` | Geology 1242 `stream_tps` | `@3.5` Equiv. (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gpt-6.3-astra-24h`** (`1c420bc6`) | 99/100 (99.0%) | 157/164 (95.7%) | **50/50 (100.0%)** | 17/17 (100%) | 8/8 (100%) | 10/10 (100%) | **1717** | **894** | **836** | **1202–1215** |
| **`neon-24h-v38-wob-ke12`** (`410710a4`) | 99/100 (99.0%) | 158/164 (96.3%) | **50/50 (100.0%)** | 17/17 (100%) | 8/8 (100%) | 10/10 (100%) | **1678** | **821** | **794** | **1135–1142** |
| **`starter`** *(unmodified ref)* | 99/100 (99.0%) | 157/164 (95.7%) | **50/50 (100.0%)** | 17/17 (100%) | 8/8 (100%) | 10/10 (100%) | **714** | **386** | **323** | **496–507** |

*Canonical Studio / HTTP throughput metric: **pure streaming decode throughput** (`stream_tps = (N_last - N_first) / (t_last - t_first)`), excluding prefill, queue wait, TTFT, first-batch tokens, and post-decode finalization (`e2e_tps` and TTFT are recorded separately in [studio/results/comparison.csv](studio/results/comparison.csv)). All 3 published long-horizon case-study runs — including **`DeepSeek V4.1 Flash (1214) Max (24h)`** (`1.659×`, `899.5 tok/s`) — passed `11/11` offline verifier checks. On the GPT-6.3 Astra chain, the strict 24 h project-page cutoff is `apex96v04` (`2.191×`, `11/11`), while `1c420bc6` (`2.238×`) is the full `Seg 3` endpoint (`39.2 h` cumulative active time; see [trajectories/README.md](trajectories/README.md#gpt-63-astra-high-continuation-chain-0-h--24-h-project-page--full-seg-3-to-392-h)).*

<details>
  <summary><b>Full Archived Leaderboard &amp; Studio Streaming Decode Table (19 Runtimes on <code>DeepSeek-V4.1-Flash-1017</code>)</b></summary>
  <br />
  <p>Benchmarked on 4 × latest-generation GPUs (TP = 4) via headless Chromium driving Studio (<code>POST /v1/messages</code>, thinking disabled, 1 warmup + median of 3 repeats). Full report: <a href="studio/results/comparison.md">studio/results/comparison.md</a>.</p>

| Runtime | Group | Commit | Verifier Speedup | Pelican SVG (stream tok/s) | Geology 22 in (stream tok/s) | Geology 1242 in (stream tok/s) |
|---|---|---|---:|---:|---:|---:|
| **GPT-6.3 Astra (24h) high** | `case_study_24h` | `1c420bc6` | **2.238×** | *see 1214* | *see 1214* | *see 1214* |
| **Gemini 4 Neon (24h) xhigh** | `case_study_24h` | `410710a4` | **2.046×** | 1521\* | **735** | **703** |
| **SGLang + sgl-nvidia-mega ae42f19** *(control)* | `serving_control` | `24736433` | 1.94× *(approx)* | 1621 | 707 | 689 |
| GPT-6.2 Sol high | `leaderboard_8h` | `b9da235e` | 1.662× | 1253 | 595 | 613 |
| Fable 5.2 high | `leaderboard_8h` | `a49c0694` | 1.734× | 1349 | 637 | 604 |
| Gemini 4 Neon (8h) xhigh | `leaderboard_8h` | `33790d58` | 1.705× | 1404 | 637 | 595 |
| Gemini 4 Carbon high | `leaderboard_8h` | `15b05f39` | 1.555× | 1253 | 566 | 587 |
| GPT-6.2 Astra high | `leaderboard_8h` | `6fbc5bff` | 1.693× | 1192 | 617 | 587 |
| Hy4 max | `leaderboard_8h` | `60fffdff` | 1.482× | 1125 | 523 | 563 |
| Kimi K3.1 Pro default | `leaderboard_8h` | `ecbeeccd` | 1.485× | 1149 | 562 | 530 |
| Amazon Ergo max | `leaderboard_8h` | `683bfa9f` | 1.473× | 1032 | 533 | 516 |
| Opus 5.5 high | `leaderboard_8h` | `d3e7a3f0` | 1.496× | 1213 | 551 | 516 |
| DeepSeek V4.1 Flash max | `leaderboard_8h` | `c43eed90` | 1.421× | 1047 | 510 | 477 |
| MiMo V2.6 Pro default | `leaderboard_8h` | `fdd0e2e7` | 1.321× | 1061 | 469 | 456 |
| DeepSeek V4.1 Flash without Skill | `tool_ablation` | `67ee6b34` | 1.284× | 876 | 466 | 451 |
| GLM 5.4 default | `leaderboard_8h` | `fb31b1d6` | 1.175× | 852 | 412 | 423 |
| MiniMax M4 default | `leaderboard_8h` | `7b5864ff` | 1.103× | 778 | 421 | 400 |
| Qwen 4 Max default | `leaderboard_8h` | `0e710a50` | 1.133× | 797 | 418 | 387 |
| Starter baseline | `baseline` | `6b80b1e8` | 1.000× | 698 | 361 | 349 |

  <p><em>*Archived raw logs ran host-batched 64-round EOS checking; enabling default device-side EOS (<code>--device-eos</code>) lifts Pelican SVG to ~1,678 tok/s on <code>410710a4</code> and <b>1,717 tok/s</b> on <code>1c420bc6</code>.</em></p>
</details>

---

## Interactive Local Trajectory Visualizer

Compare multi-agent `ms/round` solving curves, inspect 5-lane `AGENT WORK BREAKDOWN` timelines (`read / edit / analyze / verify / wait`), and search raw step logs across all 24 archived trajectories — or your own local `ufb run` logs — with a zero-dependency local HTTP server (Python stdlib only):

<p align="center">
  <img src="docs/assets/trajectory_visualizer.png" alt="Ultrafast-Zoo Local Trajectory Visualizer" width="900" />
</p>

```bash
# Start locally or on a remote host (add --trajectory <file> or --dir <job_dir> for local runs)
python3 trajectories/visualizer/server.py --host 127.0.0.1 --port 18850

# Remote SSH viewing: run in a local terminal (or IDE Cmd/Ctrl+Shift+P -> "Forward a Port" -> 18850)
ssh -N -L 18850:127.0.0.1:18850 <your-ssh-host>
```

Then open <http://127.0.0.1:18850/>. See [trajectories/README.md](trajectories/README.md#interactive-local-trajectory-visualizer) for `--only-local` and HTTP API details.

---

## Bring Your Own Engine: From Ultrafast-Bench to Live Endpoint & Tests

Ultrafast-Zoo consumes **[Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench)** artifacts directly:

| Ultrafast-Bench artifact | Path in `ultrafast-bench` | How Ultrafast-Zoo consumes it |
|---|---|---|
| **Starter engine** | [`starter/runtime/`](https://github.com/ultrafast-bench/ultrafast-bench/tree/main/starter/runtime) | `serve_demo.sh --runtime-dir .../starter/runtime` or `pack_engine.py pack` |
| **Agent trial output** | `runs/<job>/<trial>/artifacts/task/` + `reward.json` | `serve_demo.sh --ufb-trial runs/<job>/<trial>` or `pack_engine.py import-job` |
| **Host site mounts** | `configs/sites/<host>.toml` or `--data-dir /data/ufb` | `--ufb-site <toml>` or `--ufb-data-dir <path>` (via `studio/scripts/ufb_paths.py`) |
| **Container image** | Public digest-pinned GHCR image ([`docs/environment.md`](https://github.com/ultrafast-bench/ultrafast-bench/blob/main/docs/environment.md)) | Default in `serve_demo.sh`, `serve_hotswap.sh`, and `compare_http.py` |

### 1. Serve One Engine Directly (Zero Bundling)

After running `ufb setup --data-dir /data/ufb --site my-host` (and optionally `ufb run ...`) in [Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench/blob/main/docs/quickstart.md):

```bash
# Serve an agent-built Harbor trial (or pass --runtime-dir .../starter/runtime)
bash studio/scripts/serve_demo.sh \
  --ufb-trial /path/to/ultrafast-bench/runs/run1/dpsk-v41f-single-stream-decode__xxxx \
  --ufb-site /path/to/ultrafast-bench/configs/sites/my-host.toml \
  --gpus 0,1,2,3 --port 18843
```

Automatically applies `device-eos.patch`, enables **prefix KV caching**, **segmented prefill CUDA graphs**, lazy **multimodal vision**, and exposes four interfaces on port `18843`: **Studio Web UI** (`/`), **OpenAI Responses API** (`POST /v1/responses`), **OpenAI Chat Completions** (`POST /v1/chat/completions`), and **Studio SSE Messages** (`POST /v1/messages`). Pass `--dry-run` to inspect the Docker command without GPUs.

### 2. Optional: Batch-Import a Job for Resident-Weight Hot-Swap

Compare `starter` against multiple agent-built engines without reloading GPU weights:

```bash
python3 studio/scripts/pack_engine.py import-job \
  --ufb-job /path/to/ultrafast-bench/runs/run1 \
  --ufb-repo /path/to/ultrafast-bench \
  --out-dir ./my_engines

bash studio/scripts/serve_hotswap.sh \
  --bundles-dir ./my_engines \
  --ufb-site /path/to/ultrafast-bench/configs/sites/my-host.toml \
  --gpus 0,1,2,3 --port 18843
```

Switch engines live via the Studio toolbar's **ARTIFACT** selector or `POST /v1/runtime/switch` (`--lock-runtime` locks a single engine for shared demos). Full packaging & API flags: [studio/README.md](studio/README.md).

### 3. Run Verification & Benchmark Suites

```bash
# 1. /v1/responses + OpenAI SDK + tools + JSON schema + multimodal + SSE (12 checks)
python3 studio/scripts/test_responses_api.py --base-url http://127.0.0.1:18843

# 2. Multimodal multi-turn demo (0 ms cached ViT + 2-turn 2-image incremental KV)
python3 studio/scripts/demo_multimodal_multiturn.py --base-url http://127.0.0.1:18843

# 3. Pure streaming decode benchmark (single endpoint or hot-swap A/B comparison)
python3 studio/scripts/bench_http.py --base-url http://127.0.0.1:18843 --label my-opt --out ./my_opt.jsonl
python3 studio/scripts/compare_http.py --hotswap-url http://127.0.0.1:18843 --bundles-dir ./my_engines --artifacts starter my-opt --out-dir ./cmp_out

# 4. 349-task public downstream parity vs starter (GSM8K, HumanEval, MATH-500, 8K-120K NIAH, Thinking, Tools)
python3 studio/scripts/verify_correctness.py --hotswap-url http://127.0.0.1:18843 --artifacts starter my-opt --reference starter --tokenizer /path/to/tokenizer.json --out-dir ./corr_out

# 5. Offline CPU integrity & device-eos patch unit tests
python3 -m unittest discover -s tests -v
```

---

## Repository Layout

```text
ultrafast-zoo/
├── catalog/                      # zoo.json, zoo.csv, and 17 offline verifier reports (catalog/verifier/<slug>/)
├── artifacts/                    # BYO-engine packaging guide + universal device-eos.patch & CPU regression test
├── trajectories/
│   ├── TASK_PROMPT.md            # Reference core task specification
│   ├── README.md                 # Harness formats, visualizer guide, and trajectory audit notes
│   ├── index.json                # Machine-readable manifest (SHA-256, byte/record counts, linked metadata)
│   ├── visualizer/               # Zero-dependency local HTTP Trajectory Visualizer (curves + work lanes + step inspector)
│   └── raw/                      # 24 gzip-compressed solving logs (agents/, case_study_24h/, tool_ablation/)
├── docs/
│   ├── assets/                   # Studio live demo (WebP), screenshots, Trajectory Visualizer preview, and official project-page figures
│   ├── correctness_verification.md # Five-layer engine correctness & verification architecture
│   └── neocloud_comparison.md    # Artificial Analysis v3 & LiveCodeBench Hard comparison vs Neocloud providers
├── studio/
│   ├── README.md                 # Complete serving, API, hot-swap, and benchmarking reference
│   ├── adapter/                  # Studio UI, HTTP/SSE server, /v1/responses, vision ViT, prefix cache, prefill graphs, hot-swap
│   ├── prompts/                  # Canonical Studio workloads (Pelican SVG, Lunar Geology 22 & 1,242 tokens)
│   ├── scripts/                  # pack_engine.py, ufb_paths.py, serve_demo.sh, serve_hotswap.sh, test & bench suites
│   └── results/                  # Archived Studio/HTTP throughput & 1214 correctness reports + 18 raw Chromium logs
└── tests/
    └── test_zoo_integrity.py     # Offline CPU integrity, visualizer, packaging, Responses API, vision & publish-hygiene tests
```

---

## Methodology, Acknowledgments & License

- **Evaluation & Scope**: Leaderboard entries evaluate each model with its native coding harness under **active-time budgeting** in offline containers (quota pauses/restarts pause active-time accounting; see [trajectories/README.md](trajectories/README.md)). The SGLang control (`24736433` + `sgl-nvidia-mega ae42f19`) is a general-purpose dynamic-batching engine, whereas Ultrafast-Bench runtimes are specialized `batch_size = 1` static CUDA Graph decode engines. Private held-out verifier scenarios remain withheld to prevent contamination; all public verification scripts are included here.
- **Open-Source [NaiveRT](https://github.com/NaiveAI-Labs/NaiveRT) & [NaiveRT Studio](https://github.com/NaiveAI-Labs/NaiveRT/tree/main/apps/studio)**: Ultrafast-Bench Studio's interactive web frontend — including its `/v1/messages` SSE streaming protocol, rolling streaming tok/s curve, sandboxed Markdown/SVG/HTML previews, and canonical Pelican SVG prompt — is built directly on top of open-source **NaiveRT Studio** (`apps/studio`) from **[NaiveAI-Labs/NaiveRT](https://github.com/NaiveAI-Labs/NaiveRT)**. Check out **[github.com/NaiveAI-Labs/NaiveRT](https://github.com/NaiveAI-Labs/NaiveRT)** for the upstream low-latency inference runtime and standalone Studio app.
- **[Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench) & [SGLang](https://github.com/sgl-project/sglang)**: The starter runtime, Harbor pipeline, and segmented prefill CUDA graph reference build on Ultrafast-Bench and SGLang.
- **License**: Original code, metadata, serving adapters, and docs are licensed under [Apache License 2.0](LICENSE). Studio frontend modules under `studio/adapter/studio/` and `studio/adapter/naivert/` retain upstream NaiveRT attribution and licenses ([SOURCE.md](studio/adapter/naivert/SOURCE.md), [LICENSE](studio/adapter/naivert/LICENSE), [NOTICE](studio/adapter/naivert/NOTICE)).
