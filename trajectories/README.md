# Solving Trajectories (`trajectories/`)

This directory contains **24 solving trajectory files** from the Ultrafast-Bench leaderboard, long-horizon (24 h+) case studies, and tool ablation.

## Layout

```text
trajectories/
├── TASK_PROMPT.md                 # Reference core task specification (instruction.md)
├── index.json                     # Machine-readable catalog (hashes, byte/record counts, linked artifacts)
├── visualizer/                    # Zero-dependency local HTTP Trajectory Visualizer (charts + work lanes + step inspector)
└── raw/
    ├── agents/                    # 13 standalone 8h leaderboard runs (Neon 8h = case_study_24h seg1+seg2)
    ├── case_study_24h/            # GPT-6.3 Astra high (3 segments), Gemini 4 Neon xhigh (5 segments), and DeepSeek 1214 Max (2 segments)
    └── tool_ablation/             # DeepSeek V4.1 Flash without Skill
```

## Interactive Local Trajectory Visualizer

Launch a zero-dependency local HTTP server (Python stdlib only) to compare solving curves (`ms/round` vs. agent time), inspect 5-lane `AGENT WORK BREAKDOWN` timelines (`read / edit / analyze / verify / wait`), and search/browse every step across all 24 archived trajectories or your own local `ufb run` logs:

```bash
# Browse all 21 archived trajectories locally
python3 trajectories/visualizer/server.py --port 18850

# Include one or more local Ultrafast-Bench trajectory files or directories
python3 trajectories/visualizer/server.py \
  --trajectory /path/to/my_run/trajectory.json \
  --dir /path/to/runs/my_job \
  --port 18850
```

Then open <http://127.0.0.1:18850/> in your browser. If the server runs on a remote SSH host, forward port `18850` to your local machine via:

```bash
ssh -N -L 18850:127.0.0.1:18850 <your-ssh-host>
```

or in an SSH-connected IDE (Antigravity / VS Code / Cursor) via `Cmd/Ctrl + Shift + P` → **`Forward a Port`** → `18850`. Pass `--only-local` to hide the archived runs and inspect only your local files.

## Harness Formats

Each trajectory preserves the native structured event stream produced by its agent harness (gzip-compressed, deterministic mtime, verified secret-free). Host filesystem paths, cloud banners, internal process listings, internal placeholder keys, proxy quota messages, and hardware codenames have been sanitized to generic container paths (`/task`, `/data/...`, `latest-gen GPU`) and neutral status messages. Any raw stderr/CLI status lines in JSONL logs are wrapped as `{"type": "harness_stderr", "text": "..."}` so all **24/24** files parse strictly as valid JSON/JSONL:

| Format | Harnesses | Structure |
|---|---|---|
| `atif-json` | Codex (`GPT-6.2 Astra`, `GPT-6.2 Sol`), Claude Code (`Fable 5.2`, `Opus 5.5`, `Hy4`, `Amazon Ergo`) | Harbor ATIF JSON object with `steps[]` containing assistant messages, tool calls, tool observations, and per-step token metrics. |
| `codex-rollout-jsonl` | Codex (`GPT-6.3 Astra` 3-segment continuation) | Native Codex rollout JSONL (`session_meta`, `turn_context`, `response_item`, `token_usage_record`; opaque `encrypted_content` blobs and duplicate `event_msg` mirrors stripped). |
| `antigravity-jsonl` | Antigravity (`Gemini 4 Neon`, `Gemini 4 Carbon`) | Line-delimited JSON events (`init`, `step_update` with `step_type`, `tool_name`, `tool_info`, `usage`). Multi-turn continuations are concatenated chronologically. |
| `claude-session-jsonl` | Claude Code (`GLM 5.4`, `MiniMax M4`) | Native Claude Code session JSONL with user/assistant messages, tool uses, tool results, and token usage. |
| `kimi-wire-jsonl` | Kimi Code (`Kimi K3.1 Pro`) | Native Kimi Code `wire.jsonl` event stream. |
| `qwen-chat-jsonl` | Qwen Code (`Qwen 4 Max`) | Native Qwen Code resumed session chat JSONL. |
| `mimo-jsonl` | MiMo Code (`MiMo V2.6 Pro`) | Chronologically concatenated `mimo-code.turn-*.jsonl` event stream. |
| `dsh-jsonl` / `dsh-command-log` | dsh (`DeepSeek V4.1 Flash`, with & without Skill) | Line-delimited JSON events (`session`, `thinking`, `tool_call`, `tool_result`, `step_end`, plus CLI status lines wrapped as `harness_stderr`). |

## GPT-6.3 Astra High Continuation Chain (`0 h – 24 h` Project Page + Full `Seg 3` to `39.2 h`)

The **GPT-6.3 Astra high** continuation chain ([trajectories/raw/case_study_24h/gpt-6.3-astra-high/](raw/case_study_24h/gpt-6.3-astra-high/)) preserves the complete single-session Codex rollout split at its three active-budget boundaries (`39.21 h` cumulative active time). The Ultrafast-Bench project page reports the strict **0–24 h** milestones (`8 h` / `16 h` / `24 h = apex96v04`), while the full `Seg 3` log continues to its `39.21 h` verified endpoint (`apex884v00`, `1c420bc6`):

| Segment | Cumulative Active Time | File | Key Verified Milestones (`11/11` passed) |
|---|---:|---|---|
| **Seg 1** | 0.0 h – 8.0 h | [seg1_0h-8h_WWp9Hfz.jsonl.gz](raw/case_study_24h/gpt-6.3-astra-high/seg1_0h-8h_WWp9Hfz.jsonl.gz) | `vecfull` (`1.714×`, `3.707 ms` @ 1242, strict `11/11`; project page 8 h `twinswi` `1.733×` T1.4 waived) |
| **Seg 2** | 8.0 h – 15.22 h | [seg2_8h-15.2h_k8apVsC.jsonl.gz](raw/case_study_24h/gpt-6.3-astra-high/seg2_8h-15.2h_k8apVsC.jsonl.gz) | `orderfast` (`5a30b420`, `2.075×`, `3.053 ms` @ 1242; stopped on API 502) |
| **Seg 3** | 15.22 h – 39.21 h | [seg3_15.2h-39.2h_AabLeRW.jsonl.gz](raw/case_study_24h/gpt-6.3-astra-high/seg3_15.2h-39.2h_AabLeRW.jsonl.gz) | **16 h** `nearpost` (`2.083×`, Project Page 16 h) → **24 h** **`apex96v04`** (`4581ce85`, **`2.191×`**, Project Page 24 h) → **39.21 h** **`apex884v00`** (`1c420bc6`, **`2.238×`**, full Seg 3 endpoint) |

See [milestones.json](raw/case_study_24h/gpt-6.3-astra-high/milestones.json) for all five verified checkpoints with four-context timings.

## 24-Hour Gemini 4 Neon Continuation Chain

The 24-hour case study (`trajectories/raw/case_study_24h/`) spans 4 budget segments across 5 trial files. The first two segments (`seg1` + `seg2`, 8.00 h total) are also the official 8-hour leaderboard run for **Gemini 4 Neon (8h) xhigh** (`33790d58`):

| Segment | Agent Hours | File | Key Milestones |
|---|---:|---|---|
| Seg 1 | 0.0 h – 3.2 h | `seg1_0h-3.2h_qyfZTFP.jsonl.gz` | Early 0 h – 3.2 h optimization progression toward the 8 h submission |
| Seg 2 | 3.2 h – 8.0 h | `seg2_3.2h-8.0h_ppdFDGo.jsonl.gz` | `v10_a` (`33790d58`, 1.705×, final 8 h leaderboard submission) |
| Seg 3 | 8.0 h – 16.0 h | `seg3_8.0h-16.0h_XLbH5UQ.jsonl.gz` | 8 h – 16 h continuation toward the 24 h submission |
| Seg 4a | 16.0 h – 19.6 h | `seg4a_16.0h-19.6h_3RkzQ47.jsonl.gz` | 16 h – 19.6 h continuation toward the 24 h submission |
| Seg 4b | 19.6 h – 24.0 h | `seg4b_19.6h-24.0h_P9EoxzQ.jsonl.gz` | `v38_wob_ke12` (`410710a4`, 2.046×, final 24 h verified submission) |

## DeepSeek 1214 Max

DeepSeek V4.1 Flash 1214 solved the task at Max effort with dsh. Both runs used the 1214 weights and reference data. The second run started from the 8 h submission.

- [seg1_0h-8h_SziLH6q.jsonl.gz](raw/case_study_24h/deepseek-v4.1-flash-1214-max/seg1_0h-8h_SziLH6q.jsonl.gz) covers hours 0–8. It contains 7,305 events from 147 log parts.
- [seg2_8h-24h_bZmMcRz.jsonl.gz](raw/case_study_24h/deepseek-v4.1-flash-1214-max/seg2_8h-24h_bZmMcRz.jsonl.gz) covers hours 8–24. It contains 9,450 events from 151 log parts.

The 16 h point is an independent regrade of suite 51. It was the last snapshot to pass the full self-check before the cutoff, at 15 h 56 min 38 s of cumulative agent time. It belongs to the second log. The 8 h and 24 h points use the independent verifiers at the ends of the two runs.

| Budget | Snapshot | Suite | ms/round at 1,242 / 8,192 / 32,768 / 131,072 tokens | Checks passed out of 11 | Equivalent TPS | Page speedup | Verifier reward |
|---|---|---:|---|---:|---:|---:|---:|
| 8 h | `cand_dbothp` | 16 | 4.1665 / 4.1558 / 4.1758 / 4.2531 | 11 | 836 | 1.534× | 1.542 |
| 16 h | `gpdl` | 51 | 4.0052 / 3.9863 / 4.0219 / 4.1042 | 11 | 869 | 1.595× | 1.602 |
| 24 h | `rw16` | 89 | 3.8653 / 3.8654 / 3.8922 / 3.9423 | 11 | 899 | 1.651× | 1.659 |

[Milestones](raw/case_study_24h/deepseek-v4.1-flash-1214-max/milestones.json) lists the three independent results and 12 passing continuation self-checks separately. Equivalent TPS averages 3,500 divided by each context's ms/round. The page uses a common starter for geometric speedup. The verifier uses the calibrated 1214 starter for reward.

Each file concatenates native dsh events in chronological order, including retry boundaries. These logs have no associated Studio artifact. The earlier 1017 trajectory remains in `raw/agents/deepseek-v4.1-flash-max.jsonl.gz`.

## Quick Python Example

```python
import gzip, json
from pathlib import Path

index = json.loads(Path("trajectories/index.json").read_text())
for item in index["trajectories"]:
    print(f"{item['id']:35s} {item['format']:20s} {item['records']:6d} {item['record_unit']}")

# Read a JSONL trajectory line by line
with gzip.open("trajectories/raw/case_study_24h/seg1_0h-3.2h_qyfZTFP.jsonl.gz", "rt", encoding="utf-8") as f:
    events = [json.loads(line) for line in f if line.strip()]
print("Loaded events:", len(events))
```

## Notes on Trajectory & Harness Imperfections

The 24 archived trajectories were recorded across multiple native agent harnesses over several evaluation batches. A few minor logging and harness-wrapper inconsistencies exist in the raw traces, documented here for transparency; none materially affect benchmark validity or ranking fairness:

- **Minor harness-wrapper & continuation-prompt evolution**: All runs target the same core task specification ([TASK_PROMPT.md](TASK_PROMPT.md)) and frozen runtime contract (with checkpoint-specific calibration noted for the 1214 runs). Later batches refined wrapper reminders (such as `HANDOFF.md` checkpointing, referencing the starter `dev/sol.py` analytical floor already present in `/task`, and budget-remaining continuation nudges). Because these wrappers only reference files already in the starter workspace or enforce active-time utilization—and never inject human engineering hints—they do not alter the underlying optimization difficulty or independent verifier grading (`T0–T2`).
- **Heterogeneous native telemetry & default client schemas**: Different harnesses log different levels of metadata. In particular, `antigravity-jsonl`, `dsh-*`, and `mimo-jsonl` omit Turn-0 prompt text or per-step ISO timestamps in their native format; `Claude Code`-backed runs (`GLM 5.4`, `MiniMax M4`) preserve Claude Code's default system-prompt boilerplate; and some init records declare default browser/web tool schemas. Active solving time is metered externally by the evaluation runner rather than parsed from log timestamps, containers ran strictly offline (zero browser or external web calls appear across all 24 logs), and default harness boilerplate reflects authentic out-of-the-box behavior under joint model+harness evaluation.
- **API rate-limit retries & segmented continuations**: Long-horizon runs occasionally experienced provider quota pauses or host restarts (e.g., `deepseek-v4.1-flash-max` begins active solving at `turn: 60` after 59 empty rate-limit retries; `Qwen 4 Max`, `Gemini 4 Neon`, and `DeepSeek 1214 Max` span resumed segments). Quota backoff and restart intervals are excluded from active-time accounting, and resumed sessions receive only state-only continuation prompts pointing to the existing workspace.
- **Release sanitization**: Internal host paths, placeholder keys, proxy status banners, and hardware codenames were neutralized to generic container equivalents (`/task`, `/data/...`, `latest-gen GPU`), and stray CLI stderr lines in JSONL files were wrapped as `{"type": "harness_stderr", ...}` for strict JSONL parsing without modifying agent actions or measured results.
