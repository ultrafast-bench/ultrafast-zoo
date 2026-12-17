#!/usr/bin/env python3
"""Headless HTTP/SSE benchmark client implementing the exact NaiveRT Studio protocol.

No browser, no Playwright, and no NaiveRT frontend assets are required.
Sends `POST /v1/messages` (SSE streaming, thinking disabled) for the canonical
workloads (`pelican`, `geology`, `geology1242`), 1 warmup + 3 measured repeats,
and records pure streaming decode TPS (`stream_tps`, strictly excluding prefill,
queue wait, TTFT, and post-decode finalization) as the primary throughput metric,
alongside TTFT, E2E TPS, speculation stats, and HTTP/adapter overhead breakdowns.
"""
import argparse
import hashlib
import http.client
import json
import statistics
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

STUDIO_ROOT = Path(__file__).resolve().parents[1]
ALL_WORKLOADS = ("pelican", "geology", "geology1242")
EXPECTED_INPUTS = {"pelican": 26, "geology": 22, "geology1242": 1242}


def load_workloads() -> dict[str, tuple[str, int]]:
    examples = json.loads((STUDIO_ROOT / "adapter" / "naivert" / "examples.json").read_text())
    context1242 = (STUDIO_ROOT / "prompts" / "context1242.txt").read_text()
    return {
        "pelican": (examples["pelican"], 8192),
        "geology": ("Write a detailed 3,000 word article on lunar geology. Start with the article.", 2048),
        "geology1242": (context1242, 2048),
    }


def fetch_model_info(base_url: str, timeout: float = 15.0) -> dict:
    with urlopen(f"{base_url.rstrip('/')}/v1/models", timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data.get("data"):
        raise RuntimeError(f"No models returned by {base_url}/v1/models")
    return data["data"][0]


def run_sse_request(base_url: str, model: str, prompt: str, max_tokens: int, timeout: float = 300.0) -> dict:
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection

    req_body = {
        "model": model,
        "max_tokens": max_tokens,
        "stream": True,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": prompt}],
    }
    payload = json.dumps(req_body).encode("utf-8")

    conn = conn_cls(host, port, timeout=timeout)
    t_start = time.perf_counter()
    first_content_t = None
    first_content_tokens = 0
    last_content_t = None
    last_content_tokens = 0
    final_event_t = None
    first_event = None
    final_delta = None
    saw_stop = False
    batches = 0
    text_parts: list[str] = []

    try:
        conn.request(
            "POST",
            f"{prefix}/v1/messages",
            body=payload,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP {resp.status} from {base_url}/v1/messages: {err_body}")

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            now = time.perf_counter()
            ev = json.loads(line[6:])
            etype = ev.get("type")
            if etype == "message_start":
                first_event = ev
            elif etype == "content_block_delta":
                batches += 1
                delta = ev.get("delta") or {}
                delta_text = delta.get("text") or delta.get("thinking") or ""
                if delta_text:
                    if delta.get("text"):
                        text_parts.append(delta["text"])
                    gen_tok = int((ev.get("naivert") or {}).get("generated_tokens") or 0)
                    if first_content_t is None:
                        first_content_t = now
                        first_content_tokens = gen_tok
                    last_content_t = now
                    last_content_tokens = gen_tok
            elif etype == "message_delta":
                final_delta = ev
            elif etype == "message_stop":
                final_event_t = now
                saw_stop = True
                break
            elif etype == "error":
                raise RuntimeError(f"SSE error event: {ev}")
    finally:
        conn.close()

    t_end = time.perf_counter()
    if not saw_stop or first_event is None or final_delta is None:
        raise RuntimeError(f"Incomplete SSE stream (start={first_event is not None}, delta={final_delta is not None}, stop={saw_stop})")

    full_text = "".join(text_parts)
    elapsed_ms = (t_end - t_start) * 1000.0
    first_content_ms = (first_content_t - t_start) * 1000.0 if first_content_t is not None else elapsed_ms
    last_content_ms = (last_content_t - t_start) * 1000.0 if last_content_t is not None else elapsed_ms
    final_event_ms = (final_event_t - t_start) * 1000.0 if final_event_t is not None else elapsed_ms
    out_tokens = int(final_delta["usage"]["output_tokens"])

    # Canonical pure streaming decode metric (matches NaiveRT Studio core.js StreamRate):
    # strictly excludes prefill, queue wait, TTFT, first content chunk tokens, and post-decode finalization.
    if first_content_t is not None and last_content_t is not None and last_content_t > first_content_t and last_content_tokens > first_content_tokens:
        stream_s = last_content_t - first_content_t
        stream_tokens = last_content_tokens - first_content_tokens
    elif first_content_t is not None and t_end > first_content_t and out_tokens > first_content_tokens:
        stream_s = t_end - first_content_t
        stream_tokens = out_tokens - first_content_tokens
    else:
        stream_s = 0.0
        stream_tokens = 0
    stream_tps = (stream_tokens / stream_s) if stream_s > 0 and stream_tokens > 0 else (out_tokens * 1000.0 / elapsed_ms)

    naivert_meta = final_delta.get("naivert") or {}
    timings = naivert_meta.get("timings") or {}
    sglang_meta = naivert_meta.get("sglang_meta")

    if sglang_meta is not None:
        accept_len = sglang_meta.get("spec_accept_length")
        draft_accept_rate = sglang_meta.get("spec_accept_rate")
    else:
        spec = timings.get("speculation") or {}
        accept_len = spec.get("accept_length")
        draft_accept_rate = spec.get("draft_acceptance_rate")

    studio_summary = {
        "usage": {
            "input_tokens": int(first_event["message"]["usage"]["input_tokens"]),
            "output_tokens": out_tokens,
        },
        "timings": timings,
        "streamed": {
            "total": {
                "available": stream_s > 0 and stream_tokens > 0,
                "tokens": stream_tokens,
                "interval_ms": stream_s * 1000.0,
                "seconds": stream_s,
                "tok_s": stream_tps,
                "first": {"count": first_content_tokens, "ms": first_content_ms},
                "last": {"count": last_content_tokens, "ms": last_content_ms},
            }
        },
        "browser": {
            "client": "headless-http",
            "elapsed_ms": elapsed_ms,
            "first_content_ms": first_content_ms,
            "last_content_ms": last_content_ms,
            "final_event_ms": final_event_ms,
            "response_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        },
    }

    prefill_ms = float(timings.get("prompt_ms") or (timings.get("prefill_seconds", 0.0) * 1000.0))
    decode_ms = float(timings.get("decode_seconds", 0.0) * 1000.0)
    graph_ms = float(timings.get("graph_seconds", 0.0) * 1000.0)

    return {
        "request": req_body,
        "first": first_event,
        "final": final_delta,
        "batches": batches,
        "studio": studio_summary,
        "derived": {
            "stream_tps": stream_tps,
            "stream_interval_ms": stream_s * 1000.0,
            "stream_tokens": stream_tokens,
            "e2e_tps": out_tokens * 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0,
            "stream_tps_at_3_5": (stream_tps * 3.5 / accept_len) if accept_len else None,
            "ttft_ms": first_content_ms,
            "elapsed_ms": elapsed_ms,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "graph_ms": graph_ms,
            "decode_minus_graph_ms": (decode_ms - graph_ms) if graph_ms > 0 else None,
            "http_gap_ms": elapsed_ms - (prefill_ms + decode_ms) if (prefill_ms + decode_ms) > 0 else None,
            "accept_length": accept_len,
            "draft_accept_pct": (draft_accept_rate * 100.0) if draft_accept_rate is not None else None,
            "output_tokens": out_tokens,
            "stop_reason": final_delta["delta"]["stop_reason"],
        },
    }


def summarize_records(records: list[dict]) -> dict[str, dict]:
    by_wl: dict[str, list[dict]] = {}
    for r in records:
        if r.get("warmup"):
            continue
        by_wl.setdefault(r["workload"], []).append(r["derived"])
    summary = {}
    for wl, items in by_wl.items():
        agg = {}
        for key in items[0]:
            vals = [x[key] for x in items if isinstance(x[key], (int, float))]
            agg[key] = statistics.median(vals) if vals else items[0][key]
        summary[wl] = agg
    return summary


def benchmark_endpoint(
    base_url: str,
    label: str | None = None,
    workloads: tuple[str, ...] = ALL_WORKLOADS,
    warmup: int = 1,
    repeats: int = 3,
    out_path: Path | None = None,
    sglang_flush_url: str | None = None,
    strict_model_label: bool = False,
    overwrite: bool = False,
    timeout: float = 300.0,
) -> tuple[str, list[dict], dict[str, dict]]:
    model_info = fetch_model_info(base_url)
    model_id = model_info["id"]
    if label is None:
        label = model_id
    elif strict_model_label and not model_id.endswith(label):
        raise RuntimeError(f"Endpoint model '{model_id}' does not match expected label '*{label}'")

    all_prompts = load_workloads()
    records: list[dict] = []
    out_file = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_file = out_path.open("w" if overwrite else "x", buffering=1, encoding="utf-8")

    try:
        for wl in workloads:
            prompt, budget = all_prompts[wl]
            for rep in range(warmup + repeats):
                if sglang_flush_url:
                    req = Request(sglang_flush_url, data=b"{}", headers={"Content-Type": "application/json"})
                    with urlopen(req, timeout=60) as resp:
                        if resp.status != 200:
                            raise RuntimeError(f"flush_cache failed: HTTP {resp.status}")
                res = run_sse_request(base_url, model_id, prompt, budget, timeout=timeout)
                rec = {
                    "workload": wl,
                    "repeat": rep,
                    "warmup": rep < warmup,
                    "prompt": prompt,
                    **res,
                }
                records.append(rec)
                if out_file is not None:
                    out_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                d = res["derived"]
                tag = "warmup" if rec["warmup"] else f"run {rep - warmup + 1}/{repeats}"
                print(
                    f"[{label}] {wl:11s} {tag:8s} | out={d['output_tokens']:4d} "
                    f"stream={d['stream_tps']:6.1f} tok/s (decode={d['stream_interval_ms']:6.1f} ms) "
                    f"ttft={d['ttft_ms']:5.1f} ms e2e={d['e2e_tps']:6.1f} batches={res['batches']:3d} stop={d['stop_reason']}",
                    flush=True,
                )
    finally:
        if out_file is not None:
            out_file.close()

    return model_id, records, summarize_records(records)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark a NaiveRT Studio /v1/messages HTTP server without a browser."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:18843", help="HTTP server base URL")
    parser.add_argument("--label", default=None, help="Label for output logs (default: model ID from /v1/models)")
    parser.add_argument(
        "--workloads",
        nargs="+",
        choices=ALL_WORKLOADS,
        default=list(ALL_WORKLOADS),
        help="Workloads to execute (default: pelican geology geology1242)",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup requests per workload (default: 1)")
    parser.add_argument("--repeats", type=int, default=3, help="Measured requests per workload (default: 3)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSONL output file")
    parser.add_argument("--sglang-flush-url", default=None, help="Optional SGLang /flush_cache URL called before each request")
    parser.add_argument("--strict-label", action="store_true", help="Assert /v1/models id ends with --label")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite --out if it already exists")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds")
    args = parser.parse_args()

    model_id, _records, summary = benchmark_endpoint(
        base_url=args.base_url,
        label=args.label,
        workloads=tuple(args.workloads),
        warmup=args.warmup,
        repeats=args.repeats,
        out_path=args.out,
        sglang_flush_url=args.sglang_flush_url,
        strict_model_label=args.strict_label,
        overwrite=args.overwrite,
        timeout=args.timeout,
    )

    print(f"\nMedian summary for {args.label or model_id} ({model_id}) [primary: pure streaming decode tok/s]:")
    for wl, m in summary.items():
        gap = f" http_gap={m['http_gap_ms']:.1f}ms" if isinstance(m.get("http_gap_ms"), (int, float)) else ""
        acc = f" acc={m['accept_length']:.2f}" if isinstance(m.get("accept_length"), (int, float)) else ""
        print(
            f"  {wl:11s}: stream={m['stream_tps']:6.1f} tok/s | ttft={m['ttft_ms']:5.1f} ms | "
            f"e2e={m['e2e_tps']:6.1f} tok/s | out={m['output_tokens']:.0f}{acc}{gap}"
        )


if __name__ == "__main__":
    main()
