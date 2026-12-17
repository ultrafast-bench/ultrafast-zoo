#!/usr/bin/env python3
"""One-command headless HTTP comparison across multiple Ultrafast-Zoo artifacts or live /v1/messages endpoints.

Uses the exact NaiveRT Studio HTTP streaming protocol (`POST /v1/messages`) without launching
a browser or the NaiveRT frontend. Supports two modes (which can also be combined):

1. Managed Docker artifacts (`--artifacts starter fable-5.2-high neon-24h-v38-wob-ke12`):
   Sequentially starts each artifact's TP4 HTTP server via `serve_demo.sh`, waits for
   `/v1/models`, runs `bench_http.py`, stops the container, and writes side-by-side
   Markdown / CSV / JSON comparison tables.

2. Already-running HTTP servers (`--endpoints neon=http://127.0.0.1:18843 sglang=http://127.0.0.1:18844`):
   Directly benchmarks live `/v1/messages` endpoints (no Docker needed).
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

SCRIPTS_DIR = Path(__file__).resolve().parent
STUDIO_ROOT = SCRIPTS_DIR.parent
ZOO_ROOT = STUDIO_ROOT.parent

sys.path.insert(0, str(SCRIPTS_DIR))
import bench_http
import ufb_paths


def load_catalog(bundles_dir: str = "") -> list[dict]:
    if bundles_dir:
        return json.loads((Path(bundles_dir) / "catalog.json").read_text())["artifacts"]
    return json.loads((ZOO_ROOT / "catalog" / "zoo.json").read_text())["artifacts"]


def resolve_artifacts(queries: list[str], bundles_dir: str = "", hotswap_url: str = "") -> list[dict]:
    if bundles_dir:
        catalog = load_catalog(bundles_dir)
    elif hotswap_url:
        try:
            with urlopen(f"{hotswap_url.rstrip('/')}/v1/runtimes", timeout=5) as resp:
                catalog = json.loads(resp.read().decode("utf-8")).get("available_artifacts") or load_catalog()
        except Exception:
            catalog = load_catalog()
    else:
        catalog = load_catalog()
    resolved = []
    for q in queries:
        ql = q.strip().lower()
        matches = [
            a for a in catalog
            if a["slug"].lower() == ql or a["short_commit"].lower() == ql or a["commit"].lower().startswith(ql)
        ]
        if len(matches) != 1:
            raise SystemExit(f"Could not uniquely resolve artifact '{q}' ({len(matches)} matches)")
        resolved.append(matches[0])
    return resolved


def wait_for_models(base_url: str, expected_commit: str | None, proc: subprocess.Popen, timeout_s: int = 1800) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urlopen(f"{base_url}/v1/models", timeout=3) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if expected_commit is None or expected_commit in body:
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"Timed out waiting for {base_url}/v1/models")


def request_hotswap(base_url: str, artifact: str, timeout_s: float = 900.0) -> dict:
    payload = json.dumps({"artifact": artifact}).encode("utf-8")
    req = Request(
        f"{base_url.rstrip('/')}/v1/runtime/switch",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def write_comparison(out_dir: Path, results: dict[str, dict], workloads: tuple[str, ...]) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Sort by last workload (geology1242 if present) pure streaming decode TPS descending
    sort_wl = "geology1242" if "geology1242" in workloads else workloads[-1]
    ordered = sorted(
        results.items(),
        key=lambda item: -item[1]["summary"].get(sort_wl, {}).get("stream_tps", 0.0),
    )

    with (out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "name", "model_id", "workload", "output_tokens", "stream_tps", "e2e_tps",
            "stream_tps_at_3_5", "ttft_ms", "stream_interval_ms", "elapsed_ms", "prefill_ms", "decode_ms",
            "graph_ms", "decode_minus_graph_ms", "http_gap_ms", "accept_length", "draft_accept_pct",
        ])
        for name, entry in ordered:
            for wl in workloads:
                m = entry["summary"].get(wl)
                if not m:
                    continue
                w.writerow([
                    name, entry["model_id"], wl, m.get("output_tokens"), m.get("stream_tps"),
                    m.get("e2e_tps"), m.get("stream_tps_at_3_5"), m.get("ttft_ms"),
                    m.get("stream_interval_ms"), m.get("elapsed_ms"), m.get("prefill_ms"), m.get("decode_ms"),
                    m.get("graph_ms"), m.get("decode_minus_graph_ms"), m.get("http_gap_ms"),
                    m.get("accept_length"), m.get("draft_accept_pct"),
                ])

    wl_titles = {
        "pelican": "Pelican SVG (stream tok/s)",
        "geology": "Geology 22 in (stream tok/s)",
        "geology1242": "Geology 1242 in (stream tok/s)",
    }
    has_switch = any(isinstance(e.get("switch_s"), (int, float)) for _, e in ordered)
    cols = ["Candidate"] + [wl_titles.get(w, f"{w} (stream tok/s)") for w in workloads] + ["Median TTFT (ms)", "Median HTTP Gap (ms)"]
    if has_switch:
        cols.append("Switch (s)")
    lines = [
        "# Headless HTTP Comparison (NaiveRT `/v1/messages` Protocol)",
        "",
        "Primary metric: **pure streaming decode throughput** (`stream_tps = (N_last - N_first) / (t_last - t_first)`), strictly excluding prefill, queue wait, TTFT, and post-decode finalization. End-to-end throughput (`e2e_tps`) and TTFT are recorded separately in `comparison.csv` and `comparison.json`.",
        "",
        "| " + " | ".join(cols) + " |",
        "|---|" + "---:|" * (len(cols) - 1),
    ]
    for name, entry in ordered:
        s = entry["summary"]
        cells = [f"`{name}`"]
        for wl in workloads:
            m = s.get(wl)
            cells.append(f"{m['stream_tps']:.0f}" if m else "-")
        ttfts = [s[w]["ttft_ms"] for w in workloads if w in s and isinstance(s[w].get("ttft_ms"), (int, float))]
        gaps = [s[w]["http_gap_ms"] for w in workloads if w in s and isinstance(s[w].get("http_gap_ms"), (int, float))]
        cells.append(f"{sum(ttfts)/len(ttfts):.1f}" if ttfts else "-")
        cells.append(f"{sum(gaps)/len(gaps):.1f}" if gaps else "-")
        if has_switch:
            sw = entry.get("switch_s")
            cells.append(f"{sw:.2f}" if isinstance(sw, (int, float)) else "-")
        lines.append("| " + " | ".join(cells) + " |")
    if has_switch:
        lines += [
            "",
            "> **Note (Option A Hot-Swap)**: Candidates marked with `Switch (s)` ran in a single resident process sharing GPU weights and CUDA context. For official uncontaminated timing, re-run without `--hotswap-url`.",
        ]

    md = "\n".join(lines) + "\n"
    (out_dir / "comparison.md").write_text(md, encoding="utf-8")
    return md


def main():
    parser = argparse.ArgumentParser(
        description="One-command headless HTTP comparison across Ultrafast-Zoo artifacts or live /v1/messages servers."
    )
    parser.add_argument("--bundles-dir", default="", help="Local engines directory created by studio/scripts/pack_engine.py (required for Docker --artifacts mode)")
    parser.add_argument("--artifacts", nargs="*", default=[], help="Artifact slugs or commit prefixes to launch & compare")
    parser.add_argument(
        "--hotswap-url",
        default="",
        help="Running Option-A resident hot-swap server URL (e.g. http://127.0.0.1:18843). Switches --artifacts via POST /v1/runtime/switch without reloading weights.",
    )
    parser.add_argument(
        "--endpoints",
        nargs="*",
        default=[],
        help="Already-running endpoints as NAME=URL (e.g. neon=http://127.0.0.1:18843 sglang=http://127.0.0.1:18844)",
    )
    parser.add_argument(
        "--flush-urls",
        nargs="*",
        default=[],
        help="Optional per-endpoint SGLang flush URLs as NAME=URL (e.g. sglang=http://127.0.0.1:30386/flush_cache?timeout=45)",
    )
    parser.add_argument("--workloads", nargs="+", choices=bench_http.ALL_WORKLOADS, default=list(bench_http.ALL_WORKLOADS))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--port", type=int, default=18843)
    parser.add_argument("--image", default=ufb_paths.DEFAULT_UFB_IMAGE)
    parser.add_argument("--ufb-site", default="", help="Ultrafast-Bench site TOML (from `ufb setup --site`)")
    parser.add_argument("--ufb-data-dir", default="", help="Ultrafast-Bench data dir (from `ufb setup --data-dir`)")
    parser.add_argument("--ckpt-dir", default="")
    parser.add_argument("--weights-cache", default="")
    parser.add_argument("--source-weights", default="")
    parser.add_argument("--ref-dir", default="")
    parser.add_argument("--cubin-dir", default="")
    parser.add_argument("--cache-dir", default="/tmp/ultrafast-zoo-studio-cache")
    parser.add_argument(
        "--device-eos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable device-side --stop-at-eos when launching Docker artifacts (default: enabled; use --no-device-eos for unmodified host-batched 64-round EOS)",
    )
    parser.add_argument("--out-dir", type=Path, default=STUDIO_ROOT / "results" / "http_compare")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved comparison plan without launching servers")
    args = parser.parse_args()

    if not args.artifacts and not args.endpoints:
        parser.error("Provide at least one --artifacts entry or --endpoints NAME=URL entry.")

    flush_map = {}
    for item in args.flush_urls:
        if "=" not in item:
            parser.error(f"Invalid --flush-urls entry '{item}', expected NAME=URL")
        k, v = item.split("=", 1)
        flush_map[k] = v

    artifacts = resolve_artifacts(args.artifacts, bundles_dir=args.bundles_dir, hotswap_url="" if args.dry_run else args.hotswap_url) if args.artifacts else []
    endpoints = []
    for item in args.endpoints:
        if "=" not in item:
            parser.error(f"Invalid --endpoints entry '{item}', expected NAME=URL")
        endpoints.append(tuple(item.split("=", 1)))

    if args.dry_run:
        print("Comparison plan (dry-run):")
        print(f"  Workloads : {', '.join(args.workloads)} (warmup={args.warmup}, repeats={args.repeats})")
        print(f"  Output dir: {args.out_dir}")
        for art in artifacts:
            if args.hotswap_url:
                print(f"  [hotswap]  {art['slug']} ({art['short_commit']}) -> POST {args.hotswap_url}/v1/runtime/switch")
            else:
                eos_tag = "device-eos" if args.device_eos else "host-64"
                print(f"  [docker]   {art['slug']} ({art['short_commit']}, {eos_tag}) -> http://127.0.0.1:{args.port}")
        for name, url in endpoints:
            fl = f" (flush={flush_map[name]})" if name in flush_map else ""
            print(f"  [endpoint] {name} -> {url}{fl}")
        return

    if artifacts and not args.hotswap_url:
        mounts = ufb_paths.resolve_ufb_mounts(
            ufb_site=args.ufb_site,
            ufb_data_dir=args.ufb_data_dir,
            ckpt_dir=args.ckpt_dir,
            weights_cache=args.weights_cache,
            ref_dir=args.ref_dir,
            cubin_dir=args.cubin_dir,
            source_weights=args.source_weights,
        )
        args.ckpt_dir = mounts["ckpt_dir"]
        args.weights_cache = mounts["weights_cache"]
        args.ref_dir = mounts["ref_dir"]
        args.cubin_dir = mounts["cubin_dir"]
        args.source_weights = mounts["source_weights"]
        for flag, val in [
            ("--bundles-dir", args.bundles_dir),
            ("--ckpt-dir", args.ckpt_dir),
            ("--weights-cache", args.weights_cache),
            ("--ref-dir", args.ref_dir),
            ("--cubin-dir", args.cubin_dir),
        ]:
            if not val:
                parser.error(f"{flag} (or --ufb-site / --ufb-data-dir) is required when --artifacts is specified without --hotswap-url.")

    workloads = tuple(args.workloads)
    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    for name, url in endpoints:
        print(f"\n=== Benchmarking live endpoint: {name} ({url}) ===", flush=True)
        model_id, _recs, summary = bench_http.benchmark_endpoint(
            base_url=url,
            label=name,
            workloads=workloads,
            warmup=args.warmup,
            repeats=args.repeats,
            out_path=raw_dir / f"{name}.jsonl",
            sglang_flush_url=flush_map.get(name),
            overwrite=True,
        )
        results[name] = {"source": "endpoint", "url": url, "model_id": model_id, "summary": summary}

    if args.hotswap_url:
        hs_url = args.hotswap_url.rstrip("/")
        for art in artifacts:
            slug = art["slug"]
            short = art["short_commit"]
            print(f"\n=== Hot-swapping resident server to: {slug} ({short}) ===", flush=True)
            sw_resp = request_hotswap(hs_url, slug)
            sw_s = sw_resp.get("active", {}).get("timings", {}).get("total_s")
            print(f"  Switched to {slug} in {sw_s}s", flush=True)
            model_id, _recs, summary = bench_http.benchmark_endpoint(
                base_url=hs_url,
                label=slug,
                workloads=workloads,
                warmup=args.warmup,
                repeats=args.repeats,
                out_path=raw_dir / f"{slug}.jsonl",
                overwrite=True,
            )
            results[slug] = {
                "source": "hotswap",
                "commit": art["commit"],
                "model_id": model_id,
                "switch_s": sw_s,
                "summary": summary,
            }
    else:
        base_url = f"http://127.0.0.1:{args.port}"
        for art in artifacts:
            slug = art["slug"]
            short = art["short_commit"]
            cname = f"ufz-cmp-{short}"
            log_path = raw_dir / f"{slug}.server.log"
            cmd = [
                "bash",
                str(SCRIPTS_DIR / "serve_demo.sh"),
                "--bundles-dir", args.bundles_dir,
                "--artifact", slug,
                "--gpus", args.gpus,
                "--port", str(args.port),
                "--image", args.image,
                "--ckpt-dir", args.ckpt_dir,
                "--weights-cache", args.weights_cache,
                "--ref-dir", args.ref_dir,
                "--cubin-dir", args.cubin_dir,
                "--cache-dir", args.cache_dir,
                "--name", cname,
                "--stop-at-eos", "1" if args.device_eos else "0",
                "--idle-timeout", "600",
            ]
            if args.source_weights:
                cmd += ["--source-weights", args.source_weights]
            print(f"\n=== Launching & benchmarking artifact: {slug} ({short}) ===", flush=True)
            with log_path.open("w", encoding="utf-8") as logf:
                proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
                try:
                    wait_for_models(base_url, art["commit"], proc)
                    model_id, _recs, summary = bench_http.benchmark_endpoint(
                        base_url=base_url,
                        label=slug,
                        workloads=workloads,
                        warmup=args.warmup,
                        repeats=args.repeats,
                        out_path=raw_dir / f"{slug}.jsonl",
                        overwrite=True,
                    )
                    results[slug] = {
                        "source": "artifact",
                        "commit": art["commit"],
                        "model_id": model_id,
                        "summary": summary,
                    }
                finally:
                    subprocess.run(["docker", "stop", "-t", "10", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    proc.wait(timeout=30)

    md = write_comparison(args.out_dir, results, workloads)
    print("\n" + md)
    print(f"Saved comparison report to {args.out_dir / 'comparison.md'}")


if __name__ == "__main__":
    main()
