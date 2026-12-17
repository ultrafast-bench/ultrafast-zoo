# Artifacts & Serving Patches (`artifacts/`)

> **Note**: Prebuilt agent-optimized runtime bundles (`.bundle` files) are **not distributed** in this public repository. Use [studio/scripts/serve_demo.sh](../studio/scripts/serve_demo.sh) (`--ufb-trial` / `--runtime-dir`) or [studio/scripts/pack_engine.py](../studio/scripts/pack_engine.py) (`pack` / `import-job`) to package, serve, and benchmark any runtime produced by **[Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench)**.

## Contents

```text
artifacts/
├── README.md                     # This guide
└── patches/
    ├── device-eos.patch          # Universal device-side EOS stopping patch (applied automatically at serving time)
    └── test_eos.py               # Exhaustive CPU regression test for limit_commit_at_eos()
```

## Ultrafast-Bench Runtime Contract & Packaging

Any runtime conforming to Ultrafast-Bench's [`starter/runtime/`](https://github.com/ultrafast-bench/ultrafast-bench/tree/main/starter/runtime) layout (frozen host harness `engine/server.py`, `engine/engine.py`, `engine/tail.py`, `env.sh` plus agent-optimized `engine/blocks.py`, `engine/kern.py`, `csrc/`) — including `ufb run` Harbor trial outputs under `runs/<job>/<trial>/artifacts/task/` — can be imported directly with SHA-256 verification, automatic `verifier/logs/verifier/reward.json` ingestion, and `device-eos.patch` compatibility checks:

```bash
# Option 1 — Batch-import starter + all qualified trials from a `ufb run` job directory
python3 studio/scripts/pack_engine.py import-job \
  --ufb-job /path/to/ultrafast-bench/runs/run1 \
  --ufb-repo /path/to/ultrafast-bench \
  --out-dir ./my_engines

# Option 2 — Pack individual runtimes or Harbor trials
python3 studio/scripts/pack_engine.py pack \
  --runtime-dir /path/to/ultrafast-bench/starter/runtime \
  --slug starter --name "Starter Baseline" --out-dir ./my_engines

python3 studio/scripts/pack_engine.py pack \
  --ufb-trial /path/to/ultrafast-bench/runs/run1/dpsk-v41f-single-stream-decode__xxxx \
  --slug my-opt --name "My Optimized Engine" --out-dir ./my_engines

# Inspect verifier speedups & verify SHA-256 checksums
python3 studio/scripts/pack_engine.py list --bundles-dir ./my_engines
python3 studio/scripts/pack_engine.py verify --bundles-dir ./my_engines
```

For serving a single engine without bundling, pass `--ufb-trial <runs/job/trial>` or `--runtime-dir <path>` together with `--ufb-site <configs/sites/my-host.toml>` directly to `studio/scripts/serve_demo.sh`.

## Device-Side EOS Patch (`patches/device-eos.patch`)

Offline benchmark grading runs fixed-length decode loops without early EOS termination. When serving unmodified benchmark runtimes interactively, host-batched 64-round checking (`studio/adapter/serving_raw.py`) incurs 0–63 rounds of EOS overshoot on early-stopping prompts such as Pelican SVG.

`patches/device-eos.patch` adds an optional `--stop-at-eos` mode directly inside the CUDA graph tail (`engine/engine.py`, `engine/server.py`, `engine/tail.py`):

- Each decode round executes `limit_commit_at_eos()` on device tensors to truncate committed tokens at the first EOS within the remaining budget and set the graph stop flag (`S.ctrl[2]`) immediately.
- If the prefill token itself is EOS (or `budget == 1`), the decode graph launch is skipped cleanly.
- All Studio serving scripts (`serve_demo.sh`, `serve_hotswap.sh`, `compare_http.py`) apply this patch cleanly at launch time by default (`--device-eos`).

Run the CPU regression test against any Ultrafast-Bench runtime directory (or local packed `.bundle`) without GPUs:

```bash
python3 artifacts/patches/test_eos.py --runtime-dir /path/to/ultrafast-bench/starter/runtime
```
