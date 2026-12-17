# Engine Correctness & Verification Architecture

Every agent-optimized decode runtime in **Ultrafast-Bench** and **Ultrafast-Zoo** achieves `1.5×–2.24×` single-stream speedup **without degrading model accuracy**. Rather than relying on a single sanity check or brittle bit-exact matching, correctness is enforced through a **five-layer verification stack** spanning offline structural compliance, block-level FP32 numerical tolerances, long-context logit distribution gates, independent public downstream benchmarks, live serving E2E tests, and offline CPU regression suites.

> **Disclosure scope**: All open verification gates, public downstream suites, and serving tests are documented and runnable from this repository and [Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench). Official leaderboard grading additionally runs private held-out correctness audits whose exact scenarios, prompts, and thresholds are intentionally withheld to prevent benchmark contamination.

---

## Verification Stack Overview

| Layer | Scope | What It Guarantees | Where It Lives / Command |
|---|---|---|---|
| **1. Structural & Anti-Tampering Compliance** | Frozen harness, AST/imports, CUDA graph shape, memory caps (`T0.1`–`T0.5`) | No cheated imports, no modified evaluator/harness, no hidden host launches, constant loop memory up to `128K` | [Ultrafast-Bench `run_all.sh`](https://github.com/ultrafast-bench/ultrafast-bench/blob/main/starter/runtime/TESTS.md) · archived results in `catalog/verifier/<slug>/` |
| **2. Numerical & Logit Distribution Gates** | Block FP32 precision (`T1.2`), teacher-forced KL & top-1 (`T1.3`), timed graph check (`T1.4`), 128K completion (`T2.2`) + private held-out audits | No narrower activation/KV/weight precision, no skipped ops or pruning, preserved draft-model verification dynamics | [Ultrafast-Bench `run_all.sh`](https://github.com/ultrafast-bench/ultrafast-bench/blob/main/starter/runtime/TESTS.md) · archived `reward.json` & `all.report.md` |
| **3. Public Downstream & Capability Parity** | 349 public items on `DeepSeek-V4.1-Flash-1214` (GSM8K, HumanEval Pass@1, MATH-500 Thinking, 8K–120K NIAH, Thinking, Tool Calling) + LiveCodeBench v6 Hard | End-to-end task accuracy and per-item parity vs unmodified `starter` on a held-out later checkpoint | [`studio/scripts/verify_correctness.py`](../studio/scripts/verify_correctness.py) · [`studio/results/correctness_1214.md`](../studio/results/correctness_1214.md) |
| **4. Live Serving, API & Multimodal E2E** | 12 `/v1/responses` + `/v1/chat/completions` + OpenAI SDK checks, multimodal multi-turn KV cache, Playwright Studio UI | Streaming SSE integrity, zero DSML tool-tag leakage, structured `json_schema`, image KV reuse, disconnect recovery | [`studio/scripts/test_responses_api.py`](../studio/scripts/test_responses_api.py) · [`demo_multimodal_multiturn.py`](../studio/scripts/demo_multimodal_multiturn.py) · [`smoke_hotswap_web.py`](../studio/scripts/smoke_hotswap_web.py) |
| **5. Offline CPU Regression Suite** | Device-EOS kernel logic, prefix-cache dirty-page math, prefill graph buckets, vision grid/cache keys, hot-swap isolation, BYO packaging | Serving adapters never alter decode semantics or leak state across requests/hot-swaps | [`artifacts/patches/test_eos.py`](../artifacts/patches/test_eos.py) · [`tests/test_zoo_integrity.py`](../tests/test_zoo_integrity.py) |

---

## Layer 1 & Layer 2: Ultrafast-Bench Offline Verifier (`T0`–`T2`)

After an autonomous coding run finishes, Ultrafast-Bench grades the submitted runtime in a **separate clean container**. The verifier first restores all frozen host/harness files (`engine/round.py`, `engine/tail.py`, `engine/engine.py`, `engine/rt.py`, `engine/state.py`, `engine/prefill.py`, `engine/server.py`, weight loaders, and `csrc/nmb_rt.cu`) from trusted copies, so agents can only modify block-internal kernels (`engine/blocks.py`, `engine/kern.py`, and custom `csrc/` kernels).

### Structural & Compliance Gates (`T0.1`–`T0.5`)

- **`T0.1` Runtime & Graph Shape**: Verifies a single kernel-only persistent CUDA graph with device-side tail relaunches (`launches == rounds - 1`), zero device errors, monotonic timestamps, at most one host launch per decode run, and full block attribution.
- **`T0.2` Fixed Configuration**: Enforces `TP = 4`, `batch_size = 1`, and DSpark speculative decode shape (`5` draft rows / `6` verify rows) on every rank and timing job.
- **`T0.3` Memory Discipline**: Checks that allocated, reserved, and free GPU memory remain strictly constant across the decode loop on every rank at `10 / 1242 / 8192 / 32768 / 131072` tokens, with hard caps on prepared weights (`S.prep <= 64 GiB/rank`) and workspace (`S.ws <= 32 GiB/rank`).
- **`T0.4` Static & Loaded Code Audit (`trust_check.py`)**: Parses the AST of every editable source file under `engine/` and `csrc/`. Enforces an explicit import allowlist, forbids prebuilt opaque binaries, blocks dynamic monkey-patching (`setattr`/`eval`/`exec`/`globals`), forbids reading evaluator/server internals or timers, and rejects C/C++ calls to the Python C API, `dlopen`, `getenv`, or file I/O.
- **`T0.5` Runtime Integrity**: Confirms frozen runtime modules, evaluator modules, and `torch.cuda.CUDAGraph` remain unmodified throughout the server lifetime, verifies executable memory mappings, and re-hashes job output files from a separate client process.

### Numerical & Distribution Equivalence Gates (`T1.1`–`T1.4`, `T2.2`)

Ultrafast-Bench intentionally does **not** demand bit-for-bit equality with the starter baseline: legitimate kernel fusion, split-K reductions, warp-level accumulation order, and hardware fast-math (`__expf`, `--use_fast_math`, already used by the starter's SGLang kernels) naturally change low-bit rounding and occasionally flip near-tie argmax/routing decisions. Instead, it strictly forbids narrower activation/KV/weight precision, pruning, low-rank approximation, reduced iterations, or shrunk top-k via four complementary numerical gates:

- **`T1.1` Trusted Prefill Snapshot Integrity**: Verifies SHA-256 checksums of frozen reference prefill snapshots (`runtime_prefill/`).
- **`T1.2` Block-Level FP32 Precision Gate**: Feeds identical inputs into each block and measures output error against an FP32 reference. Median block error must not exceed $\sqrt{2} \times$ the starter baseline's own error, and catastrophic row-level errors fail immediately. This catches illegal quantization shortcuts or broken fused kernels even when greedy tokens happen to match.
- **`T1.3` Teacher-Forced Distribution & Speculation Gate (`10 / 1242 / 8192 / 32768` tokens)**: Compares full next-token logit distributions against SGLang reference traces across ~300 teacher-forced positions per repeat (pooled across 3 repeats for long contexts):
  - **Mean KL divergence** and **pooled p99 KL divergence** within baseline-calibrated bounds;
  - **Overall top-1** and **confident top-1 agreement** (positions with reference margin > 1 nat);
  - **Teacher-forced draft acceptance per round** above calibrated floor (ensuring speculative draft verification is preserved);
  - **Free-running first-divergence check** verifying both diverging tokens sit within each other's top-5 boundary plus a fixed nat allowance.
- **`T1.4` Production Graph Output Verification**: Ensures the actual timed CUDA graph produces the same validated outputs as the non-timed check (preventing capture-mode branching cheats).
- **`T2.2` 128K Completion & Timing Stability**: Verifies clean completion, constant loop memory, and valid external CUDA event timing at `131,072` context tokens.
- **Private Held-Out Audits**: Official leaderboard submissions additionally pass private held-out correctness checks spanning multiple domains and context regimes; exact private fixtures and thresholds are withheld to prevent overfitting or benchmark contamination.

All 17 optimized submissions indexed in `catalog/zoo.json` passed **100% (`11/11`)** of archived open verifier checks (`catalog/verifier/<slug>/{reward.json,all.report.md}`).

---

## Layer 3: Public Downstream, 128K Long-Context & Capability Parity (`verify_correctness.py`)

To give the community an **independent, transparent, and reproducible** proof that 2×+ kernel speedups preserve end-to-end intelligence — including on a **later model checkpoint** never seen during agent optimization — we provide [`studio/scripts/verify_correctness.py`](../studio/scripts/verify_correctness.py).

It evaluates unmodified runtimes over live HTTP (`POST /v1/chat/completions`, `temperature = 0`, TP = 4) against **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** across **349 public tasks** in 4 suites:

1. **Downstream Benchmarks (`downstream`, 314 items)**:
   - `openai/gsm8k` (`test`, first 100 problems) — exact numerical answer extraction;
   - `openai/openai_humaneval` (all `164/164` problems) — real subprocess unit-test execution for Pass@1;
   - `HuggingFaceH4/MATH-500` (`50` problems stratified across Levels 1–5, `thinking_mode = thinking`, `reasoning_effort = low`) — symbolic/numeric equivalence grading.
2. **8K–120K Long-Context NIAH (`longctx`, 17 items)**:
   - 15 single-needle cases (`8K / 32K / 64K / 96K / 120K` × `10% / 50% / 90%` needle depth) + 2 three-needle cases (`64K` and `120K`, up to `120,021` real prompt tokens).
3. **Thinking Mode (`thinking`, 8 items)**:
   - `low`/`high`/integer reasoning effort, multi-turn thinking conversations, bilingual reasoning, and strict `</think>` + EOS parser validation.
4. **OpenAI Tool Calling (`tools`, 10 items)**:
   - Single typed tool calls, parallel multi-tool calls, negative abstention (no spurious tool call), and multi-turn chat & thinking tool-use loops.

### Published Zero-Degradation Results (`DeepSeek-V4.1-Flash-1214`)

<p align="center">
  <img src="assets/correctness_parity.png" alt="Zero Accuracy Degradation Across 349 Public Tasks on DeepSeek-V4.1-Flash-1214" width="100%" />
</p>

Full per-item metrics are archived in [`studio/results/correctness_1214.md`](../studio/results/correctness_1214.md) and [`studio/results/correctness_1214.json`](../studio/results/correctness_1214.json):

| Runtime | Speedup (`@3.5` vs `starter`) | GSM8K (`n=100`) | HumanEval (`164/164`) | MATH-500 Thinking (`n=50`) | 8K–120K NIAH (`n=17`) | Thinking (`n=8`) | Tool Calling (`n=10`) | Overall (349 Tasks) | Relative Acc vs `starter` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`starter`** *(unmodified ref)* | 1.00× | 99.0% | 95.7% | 100.0% | 100.0% | 100.0% | 100.0% | 341/349 (97.7%) | 100.0% |
| **`gpt-6.3-astra-24h`** (`1c420bc6`) | **2.41×** | 99.0% | 95.7% | **100.0%** | 100.0% | 100.0% | 100.0% | **341/349 (97.7%)** | **100.0%** (`Δ = 0.00%`) |
| **`neon-24h-v38-wob-ke12`** (`410710a4`) | **2.27×** | 99.0% | 96.3% | **100.0%** | 100.0% | 100.0% | 100.0% | **342/349 (98.0%)** | **100.3%** (`Δ = +0.29%`) |

*The newly added third 24 h case-study run, **`DeepSeek V4.1 Flash (1214) Max (24h)`** (`8c1a78d`, `1.659×`, `899.5 tok/s`), has likewise passed `11/11` offline verifier checks (`T0`–`T2`) across `1K / 8K / 32K / 128K` contexts.*

Additionally, on **LiveCodeBench v6 Hard** (`DeepSeek-V4.1-Flash-1017`, 20 hard AtCoder problems graded against 41–43 official public + private test cases each, full Thinking mode up to 20,480 output tokens — see [`docs/neocloud_comparison.md`](neocloud_comparison.md)):
- **`neon-24h-v38-wob-ke12`** matched unmodified **`starter`** at **`13/20` (65.0%) Pass@1** (`3.47` vs `3.57` median draft accept length), and **`gpt-6.3-astra-24h`** scored **`12/20` (60.0%)** (`3.52` median draft accept length, within ±1 item greedy TP4 variance on `n = 20`).

### Why Exact Text Match Is < 100% Even at `temperature = 0`

In `correctness_1214.md`, exact raw string match on long chain-of-thought answers (`gsm8k`, `math500_thinking`) is ~15%–34% even while **answer parity is 96%–100% and outcome parity is 97.6%–100%**. This is expected under TP = 4 floating-point arithmetic: once a single near-tie token differs due to kernel reduction order (e.g., `"First,"` vs `"To solve"`), the rest of the greedy CoT diverges in phrasing while reaching the exact same mathematical answer. That is why we report **Accuracy**, **Answer Parity**, and **Outcome Parity** alongside Exact Text Match.

---

## Layer 4: Live Serving, Protocol & Multimodal E2E Verification

Because `studio/adapter/` wraps graded decode engines with universal serving optimizations (without touching graded engine commits), we verify the entire serving stack end-to-end against live endpoints:

- **[`studio/scripts/test_responses_api.py`](../studio/scripts/test_responses_api.py) (12 live checks)**:
  1. `POST /v1/responses` non-streaming basic completion & decode telemetry
  2. `POST /v1/responses` SSE streaming event sequence (`response.created` → `output_text.delta` → `response.completed`)
  3. Tool schema handling (flat & nested schemas, `anyOf`, `enum`) + full 2-round `function_call` → `function_call_output` loop
  4. Parallel multi-tool calling in a single response
  5. `text.format` `json_schema` structured output validation
  6. `reasoning.effort` thinking-mode output & reasoning token accounting
  7. Multimodal `input_image` comprehension over `/v1/responses`
  8. `POST /v1/chat/completions` SSE streaming + `[DONE]` framing
  9. Streaming tool-call DSML non-leakage check (verifying `<｜DSML｜...>` markup never leaks into `output_text.delta`)
  10. `400` input validation + mid-stream client TCP disconnect cancellation & slot recovery (`slot == IDLE`)
  11. Official `openai` Python SDK compatibility (`responses.create`, `responses.stream(tools=...)`, `chat.completions.create(stream=True)`)
  12. Live `/v1/responses` pure streaming decode throughput sanity check
- **[`studio/scripts/demo_multimodal_multiturn.py`](../studio/scripts/demo_multimodal_multiturn.py)**:
  - Verifies **same-image multi-turn follow-up** (`0.0 ms` ViT on Turn 2 via image-aware prefix KV cache) and **2-turn 2-different-image** incremental KV reuse (Turn 1 image remains cached while only Turn 2 image runs ViT).
- **[`studio/scripts/smoke_hotswap_web.py`](../studio/scripts/smoke_hotswap_web.py)**:
  - Headless Chromium (Playwright) verification of the Studio Web UI, live streaming curve, SVG/HTML sandbox rendering, and resident-weight hot-swap switching.

---

## Layer 5: Offline CPU Regression & Adapter Invariant Suite

Two standalone CPU-only test suites validate serving-layer invariants without requiring GPUs:

1. **[`artifacts/patches/test_eos.py`](../artifacts/patches/test_eos.py)**:
   - Exhaustively tests `limit_commit_at_eos()` from `artifacts/patches/device-eos.patch` across all `(commit_count, remaining_budget, eos_position)` combinations — verifying EOS truncation inside the committed suffix, EOS beyond the committed suffix (must not trigger false stop), EOS on the exact budget boundary, and `budget == 1` prefill-only termination.
2. **[`tests/test_zoo_integrity.py`](../tests/test_zoo_integrity.py)**:
   - **Prefix KV cache invariants (`prefix_cache.py`)**: even-length common prefix alignment and exact `dirty_page_bounds()` reset calculations so warm multi-turn prefill matches cold prefill with zero stale KV bleed.
   - **Prefill CUDA graph buckets (`sglang_prefill_graph.py`)**: bucket parsing, ceiling selection across `16..8192`, and fallback above `8192`.
   - **Vision preprocessing & cache keys (`vision_runtime.py`)**: dynamic patch grid budgeting (`<= vision_max_n_token`), token-type layout (`IMAGE_START`/`IMAGE`/`IMAGE_NEW_LINE`/`IMAGE_END`), and negative SHA-256 image cache keys that can never collide with text token IDs (`>= 0`).
   - **Responses API translation & DSML tail-buffer (`responses_api.py`)**: request/response schema conversion and partial-marker boundary splits.
   - **Hot-swap isolation (`hotswap_manager.py`)**: non-frozen module unloading, `engine.__path__` isolation, and C++ extension name-collision guards.
   - **BYO-Engine packaging & integrity (`pack_engine.py`, `ufb_paths.py`, `serve_demo.sh`, `serve_hotswap.sh`)**: Harbor trial import, SHA-256 verification, `ufb setup` site-TOML path resolution, verifier report presence, trajectory JSON/JSONL validity, and publish hygiene.

---

## Running the Full Verification Suite on Your Own Engine

After building an engine with [Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench) and passing its offline verifier (`bash run_all.sh` inside the task container), run the remaining layers from this repository:

```bash
# 1. Offline CPU checks (no GPUs required)
python3 -m unittest discover -s tests -v
python3 artifacts/patches/test_eos.py --runtime-dir /path/to/your/runtime

# 2. Launch your engine behind Studio (or pack starter + your engine for hot-swap)
bash studio/scripts/serve_demo.sh \
  --ufb-trial /path/to/ultrafast-bench/runs/run1/<trial> \
  --ufb-site /path/to/ultrafast-bench/configs/sites/my-host.toml \
  --gpus 0,1,2,3 --port 18843

# 3. Live API, OpenAI SDK, tools, structured output & multimodal E2E (12 checks)
python3 studio/scripts/test_responses_api.py --base-url http://127.0.0.1:18843
python3 studio/scripts/demo_multimodal_multiturn.py --base-url http://127.0.0.1:18843

# 4. Public 349-item downstream, 128K NIAH, Thinking & Tool-Calling parity vs starter
python3 studio/scripts/verify_correctness.py \
  --hotswap-url http://127.0.0.1:18843 \
  --artifacts starter my-opt \
  --reference starter \
  --tokenizer /path/to/DeepSeek-V4.1-Flash/tokenizer.json \
  --out-dir ./correctness_out
```
