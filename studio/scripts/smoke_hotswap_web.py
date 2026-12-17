#!/usr/bin/env python3
"""Drive the real NaiveRT Studio web UI in Chromium to hot-swap and benchmark multiple backends.

Requires Playwright + Chromium and a running Option A resident hot-swap server (`serve_hotswap.sh`).
For each artifact in `--artifacts`, this script:
  1. Selects the artifact in NaiveRT Studio's `#runtime-select` dropdown and clicks `#runtime-switch`.
  2. Waits for the UI status indicator and `#model-name` to switch without reloading weights.
  3. Sends each requested workload through the Studio UI (`#prompt`, `#max-tokens`, `#send`),
     verifies SVG preview rendering on `pelican`, and collects `#measurement-json` metrics.
  4. Prints and optionally saves a side-by-side Markdown/JSON comparison table.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

STUDIO_ROOT = Path(__file__).resolve().parents[1]
ALL_WORKLOADS = ("pelican", "geology", "geology1242")


def load_workloads() -> dict[str, tuple[str, int]]:
    examples = json.loads((STUDIO_ROOT / "adapter" / "naivert" / "examples.json").read_text())
    context1242 = (STUDIO_ROOT / "prompts" / "context1242.txt").read_text()
    return {
        "pelican": (examples["pelican"], 8192),
        "geology": ("Write a detailed 3,000 word article on lunar geology. Start with the article.", 2048),
        "geology1242": (context1242, 2048),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Test and benchmark multiple backends inside the NaiveRT Studio frontend via hot-swap."
    )
    parser.add_argument("--url", default="http://127.0.0.1:18843", help="NaiveRT Studio hot-swap server URL")
    parser.add_argument(
        "--artifacts",
        nargs="+",
        default=["starter", "deepseek-v4.1-flash-max", "neon-24h-v38-wob-ke12"],
        help="Artifact slugs to switch between in the UI",
    )
    parser.add_argument("--workloads", nargs="+", choices=ALL_WORKLOADS, default=["pelican", "geology1242"])
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per workload (default: 1)")
    parser.add_argument("--repeats", type=int, default=2, help="Measured runs per workload (default: 2)")
    parser.add_argument("--switch-timeout-ms", type=int, default=600_000, help="Max wait for UI runtime switch (ms)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional directory to save results + screenshots")
    args = parser.parse_args()

    url = args.url.rstrip("/")
    prompts = load_workloads()
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.set_default_timeout(180_000)

        page.goto(url)
        assert page.title() in ("Ultrafast-Bench · Studio", "NaiveRT · Studio"), f"Unexpected page title: {page.title()}"
        page.wait_for_selector("#runtime-switcher:not([hidden])", timeout=15_000)
        option_count = page.locator("#runtime-select option").count()
        assert option_count >= 17, f"Expected full artifact catalog in #runtime-select, got {option_count}"
        print(f"[ui] NaiveRT Studio loaded with {option_count} selectable backends.", flush=True)

        for slug in args.artifacts:
            print(f"\n=== UI Hot-Swap -> {slug} ===", flush=True)
            t0 = time.monotonic()
            page.locator("#runtime-select").select_option(slug)
            with page.expect_response("**/v1/runtime/switch", timeout=args.switch_timeout_ms) as sw_ev:
                page.locator("#runtime-switch").click()
            sw_resp = sw_ev.value
            assert sw_resp.ok, f"UI switch to {slug} failed: {sw_resp.status} {sw_resp.text()[:400]}"
            sw_data = sw_resp.json()
            expected_model = sw_data["active"]["model_id"]
            page.wait_for_function(
                "(expected) => document.querySelector('#runtime-switch-status')?.dataset?.state === 'ready' && "
                "document.querySelector('#model-name')?.textContent.includes(expected)",
                arg=expected_model,
                timeout=30_000,
            )
            ui_switch_s = round(time.monotonic() - t0, 2)
            engine_switch_s = sw_data["active"]["timings"]["total_s"]
            print(f"[ui] Switched to {slug} ({expected_model}) in {ui_switch_s}s (engine={engine_switch_s}s)", flush=True)

            wl_summary = {}
            for wl in args.workloads:
                prompt, budget = prompts[wl]
                samples = []
                for rep in range(args.warmup + args.repeats):
                    if rep > 0 or wl != args.workloads[0]:
                        page.locator("#new-chat").click()
                    # Disable thinking; keep artifact guidance enabled on pelican so SVG preview renders cleanly
                    want_guidance = wl == "pelican"
                    page.locator("#thinking").evaluate(
                        '(e) => { e.checked = false; e.dispatchEvent(new Event("change", {bubbles:true})); }'
                    )
                    page.locator("#artifact-guidance").evaluate(
                        '(e, v) => { e.checked = v; e.dispatchEvent(new Event("change", {bubbles:true})); }',
                        want_guidance,
                    )
                    page.locator("#prompt").fill(prompt)
                    page.locator("#max-tokens").fill(str(budget))
                    with page.expect_response("**/v1/messages", timeout=180_000) as msg_ev:
                        page.locator("#send").click()
                    resp = msg_ev.value
                    assert resp.ok, f"POST /v1/messages failed: {resp.status} {resp.text()[:400]}"
                    req_model = resp.request.post_data_json["model"]
                    assert req_model == expected_model, f"UI sent model {req_model} != {expected_model}"
                    page.wait_for_function(
                        "document.querySelector('[data-status=complete]') && "
                        "document.querySelector('#measurement-json').textContent.includes('response_sha256')"
                    )
                    svg_rendered = False
                    if wl == "pelican":
                        page.wait_for_function(
                            "document.querySelector('[data-status=complete] img[src^=blob]')?.naturalWidth > 0",
                            timeout=15_000,
                        )
                        svg_rendered = True
                    metrics = json.loads(page.locator("#measurement-json").text_content())
                    out_tok = metrics["usage"]["output_tokens"]
                    elapsed_ms = metrics["browser"]["elapsed_ms"]
                    ttft_ms = metrics["browser"]["first_content_ms"]
                    e2e_tps = out_tok * 1000.0 / elapsed_ms
                    stream_tps = metrics["streamed"]["total"]["tok_s"]
                    tag = "warmup" if rep < args.warmup else f"run {rep - args.warmup + 1}/{args.repeats}"
                    svg_note = " svg=OK" if svg_rendered else ""
                    print(
                        f"  [{slug}] {wl:11s} {tag:8s} | out={out_tok:4d} "
                        f"stream={stream_tps:6.1f} tok/s ttft={ttft_ms:5.1f} ms "
                        f"e2e={e2e_tps:6.1f} ({elapsed_ms:6.1f} ms){svg_note}",
                        flush=True,
                    )
                    if rep >= args.warmup:
                        samples.append(
                            {
                                "output_tokens": out_tok,
                                "stream_tps": stream_tps,
                                "e2e_tps": e2e_tps,
                                "ttft_ms": ttft_ms,
                                "elapsed_ms": elapsed_ms,
                                "svg_rendered": svg_rendered,
                            }
                        )
                wl_summary[wl] = {
                    k: statistics.median(s[k] for s in samples) if isinstance(samples[0][k], (int, float)) else samples[0][k]
                    for k in samples[0]
                }
                if args.out_dir and wl == "pelican":
                    page.screenshot(path=str(args.out_dir / f"studio_{slug}_pelican.png"), full_page=False)

            results[slug] = {
                "model_id": expected_model,
                "ui_switch_s": ui_switch_s,
                "engine_switch_s": engine_switch_s,
                "workloads": wl_summary,
            }
        browser.close()

    # Build Markdown summary (primary metric: pure streaming decode tok/s, excluding prefill & TTFT)
    cols = ["Backend"] + [f"{w} Stream (tok/s)" for w in args.workloads] + ["TTFT (ms)", "UI Switch (s)"]
    lines = [
        "# NaiveRT Studio Frontend Hot-Swap Benchmark",
        "",
        "Primary metric: **pure streaming decode throughput** (`stream_tps`, strictly excluding prefill, queue wait, TTFT, and finalization).",
        "",
        "| " + " | ".join(cols) + " |",
        "|---|" + "---:|" * (len(cols) - 1),
    ]
    for slug, entry in results.items():
        wls = entry["workloads"]
        ttfts = [wls[w]["ttft_ms"] for w in args.workloads if w in wls]
        cells = [f"`{slug}`"] + [f"{wls[w]['stream_tps']:.0f}" for w in args.workloads] + [
            f"{statistics.median(ttfts):.1f}",
            f"{entry['ui_switch_s']:.2f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines) + "\n"
    print("\n" + md, flush=True)
    if args.out_dir:
        (args.out_dir / "studio_hotswap_comparison.md").write_text(md, encoding="utf-8")
        (args.out_dir / "studio_hotswap_comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
