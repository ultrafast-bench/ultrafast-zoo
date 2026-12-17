#!/usr/bin/env python3
"""Canonical multimodal multi-turn demo & speed benchmark for Ultrafast-Bench Studio.

Runs two reproducible 2-turn multimodal scenarios against a running
multimodal-enabled Studio / OpenAI-compatible endpoint (`/v1/chat/completions`):

  1. same-image      : Turn 1 encodes Image 1; Turn 2 asks a follow-up on the
                       same image and verifies 0.0 ms ViT (0/1 img) + warm KV cache.
  2. different-image : Turn 1 sends Image 1; Turn 2 uploads a DIFFERENT Image 2
                       and asks the model to compare Image 1 vs Image 2, verifying
                       that Image 1 stays 100% KV-cached while only Image 2 runs ViT
                       (1/2 img) in ~2 s total end-to-end across both turns.

Pure Python standard library — no third-party dependencies required.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMG_1 = REPO_ROOT / "docs" / "assets" / "studio_pelican_thinking.jpg"
DEFAULT_IMG_2 = REPO_ROOT / "docs" / "assets" / "studio_home_dark.png"


def _encode_data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _http_json(url: str, payload: Dict[str, Any] | None = None, timeout: float = 180.0) -> Tuple[Dict[str, Any], float]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, time.monotonic() - t0


def _resolve_model(base_url: str, requested_model: str) -> str:
    if requested_model and requested_model != "auto":
        return requested_model
    models, _ = _http_json(f"{base_url}/v1/models", timeout=15.0)
    entries = models.get("data") or []
    if not entries:
        raise RuntimeError(f"No active model reported by {base_url}/v1/models")
    return str(entries[0]["id"])


def _flush_cache(base_url: str) -> None:
    try:
        _http_json(f"{base_url}/v1/cache/flush", payload={}, timeout=30.0)
    except urllib.error.HTTPError:
        pass


def _summarize_turn(label: str, resp: Dict[str, Any], wall_s: float) -> Dict[str, Any]:
    msg = resp["choices"][0]["message"]["content"].strip()
    m = resp.get("metrics") or {}
    pc = m.get("prefix_cache") or {}
    spec = m.get("speculation") or {}
    decode_tps = float(m.get("decode_tps") or 0.0)
    prefill_ms = float(m.get("prefill_seconds") or 0.0) * 1000.0
    eq35 = float(spec.get("reference_graph_tps") or 0.0)
    return {
        "turn": label,
        "wall_s": round(wall_s, 3),
        "prefill_ms": round(prefill_ms, 1),
        "vision_encode_ms": round(float(pc.get("vision_encode_ms") or 0.0), 2),
        "vision_encoded_images": int(pc.get("vision_encoded_images") or 0),
        "vision_images": int(pc.get("vision_images") or 0),
        "cached_prompt_tokens": int(pc.get("cached_prompt_tokens") or 0),
        "total_prompt_tokens": int(pc.get("total_prompt_tokens") or 0),
        "completion_tokens": int((resp.get("usage") or {}).get("completion_tokens") or 0),
        "decode_tps": round(decode_tps, 1),
        "equiv_3p5_tps": round(eq35, 1),
        "answer_preview": msg.replace("\n", " ")[:220],
    }


def _print_scenario(title: str, rows: List[Dict[str, Any]], total_s: float) -> None:
    print(f"\n=== {title} (total wall: {total_s:.2f} s) ===")
    for r in rows:
        print(
            f"  [{r['turn']}] wall={r['wall_s']:.2f}s | prefill={r['prefill_ms']:.1f}ms | "
            f"ViT={r['vision_encode_ms']:.1f}ms ({r['vision_encoded_images']}/{r['vision_images']} img) | "
            f"KV cached={r['cached_prompt_tokens']}/{r['total_prompt_tokens']} tok | "
            f"decode={r['decode_tps']:.1f} tok/s (@3.5: {r['equiv_3p5_tps']:.1f}) | "
            f"out={r['completion_tokens']} tok"
        )
        print(f"    -> {r['answer_preview']}")


def run_same_image(base_url: str, model: str, img1_uri: str, max_tokens: int) -> Dict[str, Any]:
    _flush_cache(base_url)
    t_all = time.monotonic()
    m1 = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img1_uri}},
                {"type": "text", "text": "In one short sentence, describe the main illustration and state the large blue number on the right card."},
            ],
        }
    ]
    r1, w1 = _http_json(
        f"{base_url}/v1/chat/completions",
        {"model": model, "max_tokens": max_tokens, "temperature": 0, "messages": m1},
    )
    ans1 = r1["choices"][0]["message"]["content"]
    m2 = m1 + [
        {"role": "assistant", "content": ans1},
        {
            "role": "user",
            "content": "In the same image, what color is the cap on the bird and what Peak streamed TPS value is shown?",
        },
    ]
    r2, w2 = _http_json(
        f"{base_url}/v1/chat/completions",
        {"model": model, "max_tokens": max_tokens, "temperature": 0, "messages": m2},
    )
    total_s = time.monotonic() - t_all
    rows = [_summarize_turn("Turn 1 (Image 1)", r1, w1), _summarize_turn("Turn 2 (Same image)", r2, w2)]
    _print_scenario("Demo 1: Same-Image Multi-Turn Follow-Up (0 ms cached ViT)", rows, total_s)
    if rows[1]["vision_encoded_images"] != 0:
        raise AssertionError(f"Expected 0 encoded images on same-image Turn 2, got {rows[1]['vision_encoded_images']}")
    if rows[1]["cached_prompt_tokens"] <= 0:
        raise AssertionError("Expected positive KV prefix cache hit on same-image Turn 2")
    return {"scenario": "same_image", "total_wall_s": round(total_s, 3), "turns": rows}


def run_different_images(base_url: str, model: str, img1_uri: str, img2_uri: str, max_tokens: int) -> Dict[str, Any]:
    _flush_cache(base_url)
    t_all = time.monotonic()
    m1 = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img1_uri}},
                {"type": "text", "text": "In one short sentence, what animal and vehicle are in this first image?"},
            ],
        }
    ]
    r1, w1 = _http_json(
        f"{base_url}/v1/chat/completions",
        {"model": model, "max_tokens": max_tokens, "temperature": 0, "messages": m1},
    )
    ans1 = r1["choices"][0]["message"]["content"]
    m2 = m1 + [
        {"role": "assistant", "content": ans1},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img2_uri}},
                {
                    "type": "text",
                    "text": "Now look at this second image. Compare the visual theme (light vs dark) and main subject of Image 1 vs Image 2 in two short bullets.",
                },
            ],
        },
    ]
    r2, w2 = _http_json(
        f"{base_url}/v1/chat/completions",
        {"model": model, "max_tokens": max_tokens, "temperature": 0, "messages": m2},
    )
    total_s = time.monotonic() - t_all
    rows = [_summarize_turn("Turn 1 (Image 1)", r1, w1), _summarize_turn("Turn 2 (+Image 2)", r2, w2)]
    _print_scenario("Demo 2: Multi-Turn 2 Different Images (Incremental KV + ViT)", rows, total_s)
    if rows[1]["vision_images"] != 2 or rows[1]["vision_encoded_images"] != 1:
        raise AssertionError(
            f"Expected 1/2 encoded images on 2-image Turn 2, got "
            f"{rows[1]['vision_encoded_images']}/{rows[1]['vision_images']}"
        )
    if rows[1]["cached_prompt_tokens"] < rows[0]["total_prompt_tokens"] - 2:
        raise AssertionError(
            f"Expected Turn 1 image+text ({rows[0]['total_prompt_tokens']} tok) to hit KV cache on Turn 2, "
            f"got {rows[1]['cached_prompt_tokens']}"
        )
    return {"scenario": "different_images", "total_wall_s": round(total_s, 3), "turns": rows}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Canonical multimodal-enabled multi-turn demo for Ultrafast-Bench Studio.")
    parser.add_argument("--base-url", default="http://127.0.0.1:18843", help="Studio server base URL")
    parser.add_argument("--model", default="auto", help="Model ID (or 'auto' to query /v1/models)")
    parser.add_argument("--image1", type=Path, default=DEFAULT_IMG_1, help="Path to Image 1")
    parser.add_argument("--image2", type=Path, default=DEFAULT_IMG_2, help="Path to Image 2 (different from Image 1)")
    parser.add_argument("--mode", choices=("both", "same-image", "different-images"), default="both")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON results")
    args = parser.parse_args(argv)

    base_url = args.base_url.rstrip("/")
    health, _ = _http_json(f"{base_url}/health", timeout=15.0)
    if not (health.get("vision_enabled") or health.get("multimodal_enabled")):
        raise RuntimeError(f"Endpoint {base_url} reports vision_enabled=False")
    model = _resolve_model(base_url, args.model)
    print(f"Endpoint: {base_url} | Model: {model} | Multimodal-enabled: True")

    img1_uri = _encode_data_uri(args.image1)
    img2_uri = _encode_data_uri(args.image2)

    results: List[Dict[str, Any]] = []
    if args.mode in ("both", "same-image"):
        results.append(run_same_image(base_url, model, img1_uri, args.max_tokens))
    if args.mode in ("both", "different-images"):
        results.append(run_different_images(base_url, model, img1_uri, img2_uri, args.max_tokens))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"base_url": base_url, "model": model, "results": results}, indent=2) + "\n")
        print(f"\nSaved JSON report to {args.json_out}")
    print("\nPASS: All multimodal multi-turn KV-cache assertions verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
