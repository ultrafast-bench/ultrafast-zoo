#!/usr/bin/env python3
"""CPU regression test for device-side EOS commit truncation (`engine.tail.limit_commit_at_eos`)."""
import argparse
import itertools
import subprocess
import sys
import tempfile
from pathlib import Path

import torch


def load_limit_commit(runtime_dir: Path):
    sys.path.insert(0, str(runtime_dir))
    from engine.tail import limit_commit_at_eos
    return limit_commit_at_eos


def run_test(runtime_dir: Path) -> int:
    limit_commit_at_eos = load_limit_commit(runtime_dir)
    width = 6
    positions = torch.arange(1, width + 1, dtype=torch.int32)
    cases = 0
    for accepted_count, budget, eos_positions in itertools.product(
        range(1, width + 1),
        range(1, width + 2),
        itertools.chain.from_iterable(
            itertools.combinations(range(width), n) for n in (0, 1, 2)
        ),
    ):
        row = [0 if i in eos_positions else 91 + i for i in range(width)]
        visible = row[: min(accepted_count, budget)]
        stop = 0 in visible
        count = visible.index(0) + 1 if stop else len(visible)
        actual, hit = limit_commit_at_eos(
            torch.tensor(row),
            torch.tensor([accepted_count], dtype=torch.int32),
            torch.tensor([budget]),
            positions,
            eos=0,
        )
        assert (actual.item(), hit.item()) == (count, stop), (row, accepted_count, budget)
        cases += 1
    return cases


def main():
    parser = argparse.ArgumentParser(description="Verify device-side EOS truncation on CPU.")
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=None,
        help="Path to an Ultrafast-Bench runtime directory containing engine/tail.py (patch applied in a temp copy if needed).",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Optional local .bundle created by studio/scripts/pack_engine.py.",
    )
    args = parser.parse_args()
    patch = Path(__file__).resolve().with_name("device-eos.patch")
    if args.runtime_dir is not None:
        tail_file = args.runtime_dir / "engine" / "tail.py"
        if "limit_commit_at_eos" in tail_file.read_text(encoding="utf-8", errors="ignore"):
            cases = run_test(args.runtime_dir)
        else:
            import shutil
            with tempfile.TemporaryDirectory(prefix="ufz-eos-test-") as tmp:
                rt = Path(tmp) / "runtime"
                shutil.copytree(args.runtime_dir, rt, ignore=shutil.ignore_patterns(".git", "__pycache__", "build"))
                subprocess.run(["git", "-C", str(rt), "init", "-q"], check=True)
                subprocess.run(["git", "-C", str(rt), "apply", str(patch)], check=True)
                cases = run_test(rt)
    elif args.bundle is not None:
        with tempfile.TemporaryDirectory(prefix="ufz-eos-test-") as tmp:
            rt = Path(tmp) / "runtime"
            subprocess.run(["git", "clone", "-q", str(args.bundle), str(rt)], check=True)
            if "limit_commit_at_eos" not in (rt / "engine" / "tail.py").read_text(encoding="utf-8", errors="ignore"):
                subprocess.run(["git", "-C", str(rt), "apply", str(patch)], check=True)
            cases = run_test(rt)
    else:
        parser.error("Provide --runtime-dir /path/to/your/runtime or --bundle /path/to/engine.bundle")
    print(f"{cases} commit-prefix, budget and EOS combinations passed")


if __name__ == "__main__":
    main()
