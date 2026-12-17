#!/usr/bin/env python3
"""Package any Ultrafast-Bench runtime or Harbor trial output into a Studio bundle.

Because this public repository does not distribute prebuilt agent runtime bundles,
use this CLI to ingest engines directly from Ultrafast-Bench
(https://github.com/ultrafast-bench/ultrafast-bench):
  - Starter baseline: `<ultrafast-bench>/starter/runtime` (or pass `<ultrafast-bench>` directly)
  - Single Harbor trial: `runs/<job>/<trial>` (auto-resolves `artifacts/task/` + `verifier/logs/verifier/reward.json`)
  - Entire Harbor job: `import-job --ufb-job runs/<job> --ufb-repo /path/to/ultrafast-bench`

The generated `--out-dir` (`bundles/*.bundle`, `catalog.json`, `SHA256SUMS`) plugs
directly into:
  - Single-engine serving (`serve_demo.sh --bundles-dir ./my_engines --artifact <slug>`)
  - Resident-weight hot-swap (`serve_hotswap.sh --bundles-dir ./my_engines`)
  - Automated multi-engine HTTP & correctness sweeps (`compare_http.py`, `verify_correctness.py`)

Note: For a single engine you can also skip bundling completely and pass
`--runtime-dir` or `--ufb-trial` directly to `studio/scripts/serve_demo.sh`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
DEVICE_EOS_PATCH = REPO_ROOT / "artifacts" / "patches" / "device-eos.patch"
REQUIRED_REL_PATHS = (
    "engine/blocks.py",
    "engine/tail.py",
    "engine/server.py",
    "env.sh",
)
SKIP_DIRS = {".git", "__pycache__", "build", ".pytest_cache", ".mypy_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".so", ".o"}


def _validate_slug(slug: str) -> str:
    s = slug.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", s):
        raise SystemExit(f"Invalid --slug '{slug}': use 1-64 characters of [A-Za-z0-9._-]")
    return s


def _sanitize_slug(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", raw.strip()).strip("._-")
    if not s:
        s = "engine"
    if not s[0].isalnum():
        s = "e-" + s
    return s[:64]


def _has_runtime_files(d: Path) -> bool:
    return d.is_dir() and all((d / rel).is_file() for rel in REQUIRED_REL_PATHS)


def resolve_runtime_source(path: Path) -> Tuple[Path, Optional[Path], str]:
    """Resolve an Ultrafast-Bench runtime directory from a direct path, repo root, or Harbor trial dir.

    Returns (runtime_dir, trial_dir_or_none, source_kind).
    """
    p = path.resolve()
    if not p.is_dir():
        raise SystemExit(f"Path does not exist or is not a directory: {p}")

    # 1. Direct runtime directory (e.g., starter/runtime or runs/<job>/<trial>/artifacts/task)
    if _has_runtime_files(p):
        trial_dir = None
        if p.name == "task" and p.parent.name == "artifacts":
            cand_trial = p.parent.parent
            if (cand_trial / "verifier").is_dir() or (cand_trial / "result.json").is_file():
                trial_dir = cand_trial
        return p, trial_dir, "runtime-dir"

    # 2. Harbor trial directory (`runs/<job>/<trial>/artifacts/task`)
    trial_task = p / "artifacts" / "task"
    if _has_runtime_files(trial_task):
        return trial_task, p, "ufb-trial"

    # 3. Ultrafast-Bench repository root (`<repo>/starter/runtime`)
    repo_starter = p / "starter" / "runtime"
    if _has_runtime_files(repo_starter):
        return repo_starter, None, "ufb-starter"

    missing = [rel for rel in REQUIRED_REL_PATHS if not (p / rel).is_file()]
    raise SystemExit(
        f"Directory {p} is not a recognized Ultrafast-Bench runtime, repo root (starter/runtime), "
        f"or Harbor trial directory (artifacts/task). Missing: {', '.join(missing)}"
    )


def _read_trial_verifier(trial_dir: Optional[Path]) -> Dict[str, Any]:
    """Extract public verifier metrics from a Harbor trial's reward.json when present."""
    if trial_dir is None:
        return {}
    reward_candidates = [
        trial_dir / "verifier" / "logs" / "verifier" / "reward.json",
        trial_dir / "verifier" / "reward.json",
    ]
    for rp in reward_candidates:
        if rp.is_file():
            try:
                data = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                return {}
            out: Dict[str, Any] = {}
            if "qualified" in data:
                out["qualified"] = bool(data["qualified"])
            sp = data.get("speedup_geomean", data.get("reward"))
            if isinstance(sp, (int, float)):
                out["speedup_geomean"] = round(float(sp), 4)
            rounds = {
                k: round(float(v), 4)
                for k, v in data.items()
                if k.startswith("round_ms_") and isinstance(v, (int, float))
            }
            if rounds:
                out["round_ms"] = rounds
            return out
    return {}


def _copy_clean_tree(src: Path, dst: Path) -> None:
    def _ignore(_dir: str, entries: List[str]) -> List[str]:
        ignored = []
        for name in entries:
            if name in SKIP_DIRS or any(name.endswith(sfx) for sfx in SKIP_SUFFIXES):
                ignored.append(name)
        return ignored

    shutil.copytree(src, dst, ignore=_ignore, symlinks=True)


def _is_clean_git_repo(runtime_dir: Path) -> bool:
    if not (runtime_dir / ".git").exists():
        return False
    res = subprocess.run(
        ["git", "-C", str(runtime_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0 and not res.stdout.strip()


def _create_bundle(runtime_dir: Path, slug: str, bundle_tmp: Path) -> str:
    """Create a git bundle containing a clean HEAD commit and return the 40-char SHA."""
    if _is_clean_git_repo(runtime_dir):
        commit = subprocess.check_output(
            ["git", "-C", str(runtime_dir), "rev-parse", "HEAD"], text=True
        ).strip()
        subprocess.run(
            ["git", "-C", str(runtime_dir), "bundle", "create", str(bundle_tmp), "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return commit

    with tempfile.TemporaryDirectory(prefix="ufz-pack-") as tmp:
        stage = Path(tmp) / "runtime"
        _copy_clean_tree(runtime_dir, stage)
        subprocess.run(["git", "-C", str(stage), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(stage), "add", "-A"], check=True)
        env = dict(
            os.environ,
            GIT_AUTHOR_NAME="Ultrafast-Bench User",
            GIT_AUTHOR_EMAIL="user@localhost",
            GIT_COMMITTER_NAME="Ultrafast-Bench User",
            GIT_COMMITTER_EMAIL="user@localhost",
        )
        subprocess.run(
            ["git", "-C", str(stage), "commit", "-q", "-m", f"Pack Ultrafast-Bench runtime: {slug}"],
            check=True,
            env=env,
        )
        commit = subprocess.check_output(
            ["git", "-C", str(stage), "rev-parse", "HEAD"], text=True
        ).strip()
        subprocess.run(
            ["git", "-C", str(stage), "bundle", "create", str(bundle_tmp), "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return commit


def _check_device_eos_compat(bundle_path: Path, commit: str) -> str:
    with tempfile.TemporaryDirectory(prefix="ufz-eos-chk-") as tmp:
        rt = Path(tmp) / "rt"
        subprocess.run(["git", "clone", "-q", str(bundle_path), str(rt)], check=True)
        subprocess.run(["git", "-C", str(rt), "checkout", "-q", "--detach", commit], check=True)
        tail_txt = (rt / "engine" / "tail.py").read_text(encoding="utf-8", errors="ignore")
        if "limit_commit_at_eos" in tail_txt:
            return "already-applied"
        if not DEVICE_EOS_PATCH.is_file():
            return "patch-missing"
        res = subprocess.run(
            ["git", "-C", str(rt), "apply", "--check", str(DEVICE_EOS_PATCH)],
            capture_output=True,
            text=True,
        )
        return (
            "patch-compatible"
            if res.returncode == 0
            else f"patch-conflict ({res.stderr.strip().splitlines()[0] if res.stderr.strip() else 'unknown'})"
        )


def _write_sha256sums(out_dir: Path) -> None:
    lines = []
    for b in sorted((out_dir / "bundles").glob("*.bundle")):
        digest = hashlib.sha256(b.read_bytes()).hexdigest()
        lines.append(f"{digest}  bundles/{b.name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _default_slug_for_source(source_path: Path, trial_dir: Optional[Path], source_kind: str) -> str:
    if source_kind == "ufb-starter":
        return "starter"
    if trial_dir is not None:
        job_name = trial_dir.parent.name
        trial_name = trial_dir.name
        if "__" in trial_name:
            suffix = trial_name.rsplit("__", 1)[-1]
            return _sanitize_slug(f"{job_name}-{suffix}" if job_name not in ("runs", "jobs", "") else trial_name)
        return _sanitize_slug(trial_name)
    return _sanitize_slug(source_path.name)


def pack_single(
    source_path: Path,
    out_dir: Path,
    slug: str = "",
    name: str = "",
    effort: str = "",
    group: str = "local",
) -> Dict[str, Any]:
    runtime_dir, trial_dir, source_kind = resolve_runtime_source(source_path)
    resolved_slug = _validate_slug(slug) if slug else _default_slug_for_source(source_path, trial_dir, source_kind)
    resolved_name = name.strip() if name else resolved_slug
    verifier_info = _read_trial_verifier(trial_dir)

    out_dir = out_dir.resolve()
    bundles_dir = out_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ufz-b-") as tmp:
        tmp_bundle = Path(tmp) / "out.bundle"
        commit = _create_bundle(runtime_dir, resolved_slug, tmp_bundle)
        short = commit[:8]
        dst_bundle = bundles_dir / f"{short}.bundle"
        shutil.copy2(tmp_bundle, dst_bundle)

    sha = hashlib.sha256(dst_bundle.read_bytes()).hexdigest()
    size = dst_bundle.stat().st_size
    eos_status = _check_device_eos_compat(dst_bundle, commit)

    cat_path = out_dir / "catalog.json"
    if cat_path.is_file():
        catalog = json.loads(cat_path.read_text(encoding="utf-8"))
        arts: List[Dict[str, Any]] = catalog.get("artifacts", [])
    else:
        catalog = {"schema_version": 1, "source": "local_user_bundles", "artifacts": []}
        arts = catalog["artifacts"]

    entry: Dict[str, Any] = {
        "slug": resolved_slug,
        "name": resolved_name,
        "effort": effort or "",
        "group": group,
        "source_kind": source_kind,
        "commit": commit,
        "short_commit": short,
        "bundle": f"bundles/{short}.bundle",
        "bundle_bytes": size,
        "bundle_sha256": sha,
        "device_eos_check": eos_status,
    }
    if verifier_info:
        entry["verifier"] = verifier_info

    arts = [a for a in arts if a.get("slug") != resolved_slug]
    arts.append(entry)
    catalog["artifacts"] = arts
    catalog["artifact_count"] = len(arts)
    cat_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    _write_sha256sums(out_dir)

    print(f"Packed engine   : {resolved_slug} ({resolved_name}) [{source_kind}]")
    print(f"Commit          : {commit} ({short})")
    print(f"Bundle          : {dst_bundle} ({size:,} bytes, sha256={sha[:12]}...)")
    if verifier_info:
        sp = verifier_info.get("speedup_geomean")
        q = verifier_info.get("qualified")
        print(f"Verifier        : speedup={sp}x, qualified={q}")
    print(f"Device-EOS check: {eos_status}")
    print(f"Catalog updated : {cat_path} ({len(arts)} engine(s))")
    return entry


def cmd_pack(args: argparse.Namespace) -> int:
    source = args.ufb_trial if args.ufb_trial is not None else args.runtime_dir
    if source is None:
        raise SystemExit("Provide either --runtime-dir <path> or --ufb-trial <runs/job/trial>.")
    pack_single(
        source_path=source,
        out_dir=args.out_dir,
        slug=args.slug or "",
        name=args.name or "",
        effort=args.effort or "",
        group=args.group,
    )
    return 0


def cmd_import_job(args: argparse.Namespace) -> int:
    job_dir = args.ufb_job.resolve()
    if not job_dir.is_dir():
        raise SystemExit(f"Ultrafast-Bench job directory does not exist: {job_dir}")

    packed = 0
    if args.ufb_repo is not None:
        pack_single(
            source_path=args.ufb_repo,
            out_dir=args.out_dir,
            slug="starter",
            name="Starter Baseline",
            group="baseline",
        )
        packed += 1

    # Support passing either a single trial directory or a parent job directory containing trial subdirs
    if _has_runtime_files(job_dir / "artifacts" / "task"):
        trial_dirs = [job_dir]
    else:
        trial_dirs = sorted(
            p for p in job_dir.iterdir()
            if p.is_dir() and _has_runtime_files(p / "artifacts" / "task")
        )

    if not trial_dirs:
        raise SystemExit(
            f"No Ultrafast-Bench trials containing artifacts/task/engine/blocks.py found under {job_dir}"
        )

    skipped = 0
    for td in trial_dirs:
        vinfo = _read_trial_verifier(td)
        if vinfo.get("qualified") is False and not args.include_unqualified:
            print(f"Skipping unqualified trial: {td.name} (pass --include-unqualified to pack anyway)")
            skipped += 1
            continue
        pack_single(
            source_path=td,
            out_dir=args.out_dir,
            slug="",
            name=f"{job_dir.name} ({td.name.rsplit('__', 1)[-1]})" if "__" in td.name else td.name,
            group=args.group,
        )
        packed += 1

    print(f"Imported {packed} engine(s) into {args.out_dir.resolve()} (skipped {skipped}).")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    cat_path = args.bundles_dir.resolve() / "catalog.json"
    if not cat_path.is_file():
        raise SystemExit(f"No catalog.json found in {args.bundles_dir}")
    arts = json.loads(cat_path.read_text(encoding="utf-8")).get("artifacts", [])
    print(f"{'SLUG':28s} {'COMMIT':10s} {'VERIFIER':10s} {'GROUP':12s} {'DEVICE-EOS':18s} NAME")
    for a in arts:
        v = a.get("verifier") or {}
        sp = v.get("speedup_geomean")
        v_str = f"{sp:.3f}x" if isinstance(sp, (int, float)) else "-"
        print(
            f"{a['slug']:28s} {a['short_commit']:10s} {v_str:10s} {a.get('group', ''):12s} "
            f"{a.get('device_eos_check', '-'):18s} {a.get('name', '')}"
        )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    bdir = args.bundles_dir.resolve()
    cat_path = bdir / "catalog.json"
    if not cat_path.is_file():
        raise SystemExit(f"No catalog.json found in {bdir}")
    arts = json.loads(cat_path.read_text(encoding="utf-8")).get("artifacts", [])
    for a in arts:
        bp = bdir / a["bundle"]
        if not bp.is_file():
            raise SystemExit(f"Missing bundle for {a['slug']}: {bp}")
        digest = hashlib.sha256(bp.read_bytes()).hexdigest()
        if digest != a["bundle_sha256"]:
            raise SystemExit(f"SHA-256 mismatch for {a['slug']}: expected {a['bundle_sha256']}, got {digest}")
        heads = subprocess.check_output(["git", "bundle", "list-heads", str(bp)], text=True)
        if a["commit"] not in heads:
            raise SystemExit(f"Commit {a['commit']} not found in bundle {bp}")
    print(f"Verified {len(arts)} local engine bundle(s) in {bdir}.")
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package Ultrafast-Bench runtime directories or Harbor trial outputs for Ultrafast-Bench Studio & benchmarking."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack a runtime directory or Harbor trial into a local bundle & catalog.json")
    src_group = p_pack.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--runtime-dir",
        type=Path,
        help="Path to an Ultrafast-Bench runtime dir (starter/runtime or artifacts/task), repo root, or Harbor trial dir",
    )
    src_group.add_argument(
        "--ufb-trial",
        type=Path,
        help="Path to an Ultrafast-Bench Harbor trial dir (runs/<job>/<trial>; reads artifacts/task/ and verifier reward.json)",
    )
    p_pack.add_argument("--slug", default="", help="Short engine identifier (default: derived from trial or directory name)")
    p_pack.add_argument("--name", default="", help="Human-readable display name for Studio UI")
    p_pack.add_argument("--effort", default="", help="Optional label suffix (e.g., high, 8h)")
    p_pack.add_argument("--group", default="local", help="Group label (default: local)")
    p_pack.add_argument("--out-dir", type=Path, required=True, help="Output --bundles-dir directory (e.g., ./my_engines)")
    p_pack.set_defaults(func=cmd_pack)

    p_imp = sub.add_parser(
        "import-job",
        help="Batch-import all qualified trials from an Ultrafast-Bench `ufb run` job directory into --out-dir",
    )
    p_imp.add_argument("--ufb-job", type=Path, required=True, help="Path to Ultrafast-Bench job directory (e.g., runs/run1)")
    p_imp.add_argument(
        "--ufb-repo",
        type=Path,
        default=None,
        help="Optional path to Ultrafast-Bench repo root to also include starter/runtime as 'starter'",
    )
    p_imp.add_argument("--out-dir", type=Path, required=True, help="Output --bundles-dir directory (e.g., ./my_engines)")
    p_imp.add_argument("--group", default="ufb-run", help="Group label for imported trials (default: ufb-run)")
    p_imp.add_argument("--include-unqualified", action="store_true", help="Also pack trials where verifier qualified == 0")
    p_imp.set_defaults(func=cmd_import_job)

    p_list = sub.add_parser("list", help="List engines packaged in a local --bundles-dir")
    p_list.add_argument("--bundles-dir", type=Path, required=True)
    p_list.set_defaults(func=cmd_list)

    p_verify = sub.add_parser("verify", help="Verify SHA-256 checksums and git bundles in a local --bundles-dir")
    p_verify.add_argument("--bundles-dir", type=Path, required=True)
    p_verify.set_defaults(func=cmd_verify)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
