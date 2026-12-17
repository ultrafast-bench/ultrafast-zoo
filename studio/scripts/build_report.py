#!/usr/bin/env python3
"""Rebuild studio/results/comparison.{md,csv,json} from studio/results/raw/*.jsonl."""
import csv
import io
import json
import statistics
import sys
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parents[1]
ZOO_ROOT = STUDIO_ROOT.parent
RESULTS_DIR = STUDIO_ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_results

CASES = ["pelican", "geology", "geology1242"]
TARGET_INPUTS = {"pelican": 26, "geology": 22, "geology1242": 1242}


def build():
    results = {}
    invalid = {}
    for path in sorted(RAW_DIR.glob("*.jsonl")):
        backend = path.stem
        runs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(runs) != 12:
            continue
        try:
            verify_results.check(path)
        except (AssertionError, KeyError, ValueError) as exc:
            invalid[backend] = str(exc) or "browser validation failed"
            continue
        groups = {}
        for r in runs:
            if r["warmup"]:
                continue
            studio = r["studio"]
            n = studio["usage"]["output_tokens"]
            timings = studio["timings"]
            stream = studio["streamed"]["total"]
            elapsed = studio["browser"]["elapsed_ms"]
            meta = r["final"]["naivert"].get("sglang_meta")
            if meta is None:
                spec = timings["speculation"]
                length, acceptance = spec["accept_length"], spec["draft_acceptance_rate"]
            else:
                assert meta["cached_tokens"] == 0
                length, acceptance = meta["spec_accept_length"], meta["spec_accept_rate"]
            assert stream["available"] and stream["tok_s"] > 0
            assert r["request"]["thinking"]["type"] == "disabled" and not r["request"].get("system")
            assert r["first"]["message"]["usage"]["input_tokens"] == TARGET_INPUTS[r["workload"]]
            groups.setdefault(r["workload"], []).append(
                dict(
                    output_tokens=n,
                    browser_stream_tps=stream["tok_s"],
                    browser_e2e_tps=n * 1000 / elapsed,
                    browser_stream_at_3_5=stream["tok_s"] * 3.5 / length,
                    first_text_ms=studio["browser"]["first_content_ms"],
                    decode_wall_tps=timings["decode_tps"],
                    accept_length=length,
                    draft_accept_pct=acceptance * 100,
                    elapsed_ms=elapsed,
                )
            )
        cases = {}
        for name, samples in groups.items():
            if len(samples) == 3:
                cases[name] = {k: statistics.median(v[k] for v in samples) for k in samples[0]}
        results[backend] = cases

    out = {
        "results": results,
        "rejected": invalid,
    }
    (RESULTS_DIR / "comparison.json").write_text(json.dumps(out, indent=2) + "\n")

    catalog = json.loads((ZOO_ROOT / "catalog" / "zoo.json").read_text())["artifacts"]
    names = {
        a["short_commit"]: (a["name"] + (" " + a["effort"] if a.get("effort") else "")).strip()
        for a in catalog
    }
    names["sglang-front-24736433"] = "SGLang + sgl-nvidia-mega ae42f19"

    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(
        [
            "model",
            "artifact",
            "workload",
            "output_tokens",
            "browser_stream_tps",
            "browser_e2e_tps",
            "stream_tps_at_3_5",
            "actual_accept_length",
            "draft_accept_pct",
            "ttft_ms",
            "browser_stream_vs_sglang",
            "browser_e2e_vs_sglang",
        ]
    )

    lines = [
        "# Ultrafast-Bench Studio Streaming Decode Benchmark Results",
        "",
        "Pure streaming decode throughput (`browser_stream_tps`, tok/s) measured in headless Chromium via Studio (`POST /v1/messages`, streaming SSE, thinking disabled) on 4 × latest-generation GPUs (TP = 4). Timing strictly excludes prefill, queue wait, TTFT, and post-decode finalization: `(N_last - N_first) / (t_last - t_first)` from the first received content batch to the final content batch. Each artifact runs 1 warmup + 3 measured requests per workload; values are medians.",
        "",
        "| Artifact | Pelican SVG (stream tok/s) | Lunar Geology 22 in (stream tok/s) | Lunar Geology 1242 in (stream tok/s) |",
        "|---|---:|---:|---:|",
    ]

    sgl = results.get("sglang-front-24736433", {})

    def emit_row(name, short, metrics):
        if set(metrics) != set(CASES):
            return
        lines.append(
            "| " + " | ".join([f"{name} (`{short}`)", *[str(round(metrics[k]["browser_stream_tps"])) for k in CASES]]) + " |"
        )
        for k in CASES:
            m = metrics[k]
            writer.writerow(
                [name, short, k]
                + [
                    m.get(c)
                    for c in [
                        "output_tokens",
                        "browser_stream_tps",
                        "browser_e2e_tps",
                        "browser_stream_at_3_5",
                        "accept_length",
                        "draft_accept_pct",
                        "first_text_ms",
                    ]
                ]
                + [
                    m["browser_stream_tps"] / sgl[k]["browser_stream_tps"] if sgl.get(k) else None,
                    m["browser_e2e_tps"] / sgl[k]["browser_e2e_tps"] if sgl.get(k) else None,
                ]
            )

    for label, m in sorted(results.items(), key=lambda item: -item[1].get("geology1242", {}).get("browser_stream_tps", 0)):
        emit_row(names.get(label, label), label, m)

    published = [a for a in catalog if a.get("published_on_project_page", True)]
    completed = [a for a in published if set(results.get(a["short_commit"], {})) == set(CASES)]
    lines.insert(
        3,
        f"Published artifacts measured: **{len(completed)} / {len(published)}** (+ same-GPU SGLang serving control `sglang-front-24736433`).",
    )

    if sgl and completed:
        lines += ["", "## Comparison vs Same-GPU SGLang (`sgl-nvidia-mega ae42f19`, Pure Streaming Decode)", ""]
        for k, label_en in zip(CASES, ["Pelican SVG", "Lunar geology (22 input)", "Lunar geology (1242 input)"]):
            best = max(completed, key=lambda a: results[a["short_commit"]][k]["browser_stream_tps"])
            a_tps = results[best["short_commit"]][k]["browser_stream_tps"]
            b_tps = sgl[k]["browser_stream_tps"]
            lines.append(
                f"- **{label_en}**: fastest unmodified artifact is `{best['slug']}` ({a_tps:.0f} tok/s) vs SGLang {b_tps:.0f} tok/s ({(a_tps / b_tps - 1) * 100:+.1f}%)."
            )

    if invalid:
        lines += ["", "Rejected records: " + ", ".join(sorted(invalid))]

    lines += [
        "",
        "## Measurement Protocol",
        "",
        "- **Hardware**: 4 × latest-generation GPUs (TP = 4, `batch_size = 1`, single serial request), all loading the same DeepSeek-V4.1-Flash checkpoint.",
        "- **Client**: Headless Chromium drives the Studio UI (`POST /v1/messages`, SSE streaming, `thinking: disabled`). Pelican SVG uses 26 input tokens / 8,192 max output tokens; lunar geology workloads use 22 and 1,242 input tokens / 2,048 max output tokens. Early EOS stopping is allowed. Under greedy decoding (`temperature = 0`), TP4 floating-point reduction order causes minor repeat-to-repeat token/SHA variation across all runtimes (including SGLang); tables report medians over 3 timed repeats.",
        "- **Canonical throughput metric**: 1 warmup + 3 timed requests per workload per artifact; table reports median **pure streaming decode throughput** (`browser_stream_tps = (N_last - N_first) / (t_last - t_first)`), measured strictly from the first received content batch to the final content batch so prefill, queue wait, TTFT, and post-decode finalization are excluded.",
        "- **EOS stopping (archived runs vs current serving defaults)**: All 17 archived raw logs in `studio/results/raw/` used the original host-batched 64-round EOS adapter (`studio/adapter/serving_raw.py`), which incurs 0–63 rounds of EOS overshoot on early-stopping workloads such as Pelican SVG (e.g., `410710a4` achieves ~1,521 tok/s host-batched vs ~1,678–1,715 tok/s with device-side EOS). Current `serve_demo.sh`, `compare_http.py`, and `serve_hotswap.sh` enable `--device-eos` (`artifacts/patches/device-eos.patch`) by default; pass `--no-device-eos` to reproduce the archived unmodified host-batched-64 behavior.",
        "- **SGLang control**: SGLang `2473643354` + `sgl-nvidia-mega ae42f199b2`, with prefix cache flushed before every request. SGLang is a general-purpose serving engine supporting dynamic batching and per-round streaming, whereas Ultrafast-Bench runtimes are specialized `batch_size = 1` static CUDA Graph decode engines; this comparison isolates single-stream low-latency decode throughput.",
        "- **Artifacts & logs**: `comparison.csv` includes pure streaming decode TPS (`browser_stream_tps`), end-to-end TPS (`browser_e2e_tps`), normalized TPS at 3.5 tokens/round (`stream_tps_at_3_5`), actual accept length, draft acceptance %, and TTFT. Raw per-request records live in `studio/results/raw/*.jsonl`.",
    ]

    (RESULTS_DIR / "comparison.md").write_text("\n".join(lines) + "\n")
    (RESULTS_DIR / "comparison.csv").write_text(stream.getvalue())
    print(f"Rebuilt comparison.{{md,csv,json}} from {len(results)} records ({len(invalid)} rejected).")


if __name__ == "__main__":
    build()
