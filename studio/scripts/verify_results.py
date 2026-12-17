#!/usr/bin/env python3
"""Validate NaiveRT Studio browser benchmark JSONL files (12 requests: 3 workloads x 4 repeats)."""
import argparse
import json
import sys
from pathlib import Path

EXPECTED_INPUTS = {"pelican": 26, "geology": 22, "geology1242": 1242}
EXPECTED_BUDGETS = {"pelican": 8192, "geology": 2048, "geology1242": 2048}


def check(path: Path) -> None:
    data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(data) == 12, f"{path.name}: expected 12 records, got {len(data)}"
    pairs = {(r["workload"], r["repeat"]) for r in data}
    assert len(pairs) == 12, f"{path.name}: duplicate (workload, repeat) pairs"
    for r in data:
        name = r["workload"]
        assert name in EXPECTED_INPUTS, f"{path.name}: unexpected workload {name}"
        in_tok = r["first"]["message"]["usage"]["input_tokens"]
        assert in_tok == EXPECTED_INPUTS[name], f"{path.name}/{name}: input_tokens {in_tok} != {EXPECTED_INPUTS[name]}"
        assert r["request"]["thinking"]["type"] == "disabled" and not r["request"].get("system")
        stop = r["final"]["delta"]["stop_reason"]
        budget = r["request"]["max_tokens"]
        out_tok = r["studio"]["usage"]["output_tokens"]
        assert budget == EXPECTED_BUDGETS[name], f"{path.name}/{name}: budget {budget} != {EXPECTED_BUDGETS[name]}"
        assert stop in ("end_turn", "max_tokens") and 0 < out_tok <= budget, (name, stop, out_tok, budget)
        if stop == "max_tokens":
            assert out_tok == budget, (name, out_tok, budget)
        assert r["studio"]["streamed"]["total"]["available"] and r["studio"]["browser"]["response_sha256"]


def main():
    parser = argparse.ArgumentParser(description="Verify one or more NaiveRT Studio benchmark JSONL files.")
    parser.add_argument("paths", nargs="+", type=Path, help="JSONL files to validate")
    args = parser.parse_args()
    for p in args.paths:
        check(p)
    print(f"Validated {len(args.paths)} Studio benchmark JSONL file(s).")


if __name__ == "__main__":
    main()
