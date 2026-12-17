#!/usr/bin/env python3
"""Resolve Ultrafast-Bench host data paths from `ufb setup` outputs.

Bridges Ultrafast-Bench (https://github.com/ultrafast-bench/ultrafast-bench)
interfaces directly into Ultrafast-Bench Studio launchers:
  1. Site TOML written by `ufb setup --data-dir /data/ufb --site my-host`
     (`configs/sites/<host>.toml`, `[mounts.dsv41f]` table:
      `USB_HOST_CKPT`, `USB_HOST_WCACHE`, `USB_HOST_REF`,
      `USB_HOST_CUBINS`, `USB_HOST_WCACHE_TARGETS`)
  2. `--ufb-data-dir /data/ufb` layout (`ckpt/`, `weights_cache/`,
     `reference_data/`, `flashinfer_cubins/`)
  3. Existing `USB_HOST_*` environment variables
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Dict

DEFAULT_UFB_IMAGE = (
    "ghcr.io/a-suozhang/ultraspeed-bench-modal"
    "@sha256:e07716c8dfc04bcb29fec2d6688c61fd1d94030d9f238a9eba799cd479af8982"
)

MOUNT_KEYS = (
    "USB_HOST_CKPT",
    "USB_HOST_WCACHE",
    "USB_HOST_REF",
    "USB_HOST_CUBINS",
    "USB_HOST_WCACHE_TARGETS",
)


def parse_ufb_site_toml(site_path: Path, target: str = "dsv41f") -> Dict[str, str]:
    """Read `[mounts.<target>]` keys from an Ultrafast-Bench site TOML file."""
    p = site_path.expanduser().resolve()
    if not p.is_file():
        raise SystemExit(f"Ultrafast-Bench site config not found: {p}")
    raw = p.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+

        data = tomllib.loads(raw)
        mounts = (data.get("mounts") or {}).get(target) or {}
        return {k: str(v) for k, v in mounts.items() if k in MOUNT_KEYS and v}
    except Exception:
        # Lightweight fallback for Python <3.11 without tomllib
        in_section = False
        out: Dict[str, str] = {}
        sec_hdr = f"[mounts.{target}]"
        for line in raw.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("["):
                in_section = s == sec_hdr
                continue
            if in_section:
                m = re.match(r'^([A-Z0-9_]+)\s*=\s*"([^"]*)"', s)
                if m and m.group(1) in MOUNT_KEYS and m.group(2):
                    out[m.group(1)] = m.group(2)
        return out


def resolve_ufb_mounts(
    *,
    ufb_site: str = "",
    ufb_data_dir: str = "",
    ckpt_dir: str = "",
    weights_cache: str = "",
    ref_dir: str = "",
    cubin_dir: str = "",
    source_weights: str = "",
    target: str = "dsv41f",
) -> Dict[str, str]:
    """Resolve host mount paths with precedence: explicit flags > site TOML > data-dir > USB_HOST_* env."""
    resolved = {
        "ckpt_dir": os.environ.get("USB_HOST_CKPT", ""),
        "weights_cache": os.environ.get("USB_HOST_WCACHE", ""),
        "ref_dir": os.environ.get("USB_HOST_REF", ""),
        "cubin_dir": os.environ.get("USB_HOST_CUBINS", ""),
        "source_weights": os.environ.get("USB_HOST_WCACHE_TARGETS", ""),
    }

    if ufb_data_dir:
        dd = Path(ufb_data_dir).expanduser().resolve()
        resolved["ckpt_dir"] = str(dd / "ckpt")
        resolved["weights_cache"] = str(dd / "weights_cache")
        resolved["ref_dir"] = str(dd / "reference_data")
        resolved["cubin_dir"] = str(dd / "flashinfer_cubins")

    if ufb_site:
        mounts = parse_ufb_site_toml(Path(ufb_site), target=target)
        key_map = {
            "USB_HOST_CKPT": "ckpt_dir",
            "USB_HOST_WCACHE": "weights_cache",
            "USB_HOST_REF": "ref_dir",
            "USB_HOST_CUBINS": "cubin_dir",
            "USB_HOST_WCACHE_TARGETS": "source_weights",
        }
        for k, dst in key_map.items():
            if mounts.get(k):
                resolved[dst] = mounts[k]

    overrides = {
        "ckpt_dir": ckpt_dir,
        "weights_cache": weights_cache,
        "ref_dir": ref_dir,
        "cubin_dir": cubin_dir,
        "source_weights": source_weights,
    }
    for k, v in overrides.items():
        if v:
            resolved[k] = v

    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit shell assignments for resolved Ultrafast-Bench mount paths.")
    parser.add_argument("--ufb-site", default="")
    parser.add_argument("--ufb-data-dir", default="")
    parser.add_argument("--ckpt-dir", default="")
    parser.add_argument("--weights-cache", default="")
    parser.add_argument("--ref-dir", default="")
    parser.add_argument("--cubin-dir", default="")
    parser.add_argument("--source-weights", default="")
    args = parser.parse_args(argv)
    res = resolve_ufb_mounts(
        ufb_site=args.ufb_site,
        ufb_data_dir=args.ufb_data_dir,
        ckpt_dir=args.ckpt_dir,
        weights_cache=args.weights_cache,
        ref_dir=args.ref_dir,
        cubin_dir=args.cubin_dir,
        source_weights=args.source_weights,
    )
    print(f"CKPT_DIR={shlex.quote(res['ckpt_dir'])}")
    print(f"WEIGHTS_CACHE={shlex.quote(res['weights_cache'])}")
    print(f"REF_DIR={shlex.quote(res['ref_dir'])}")
    print(f"CUBIN_DIR={shlex.quote(res['cubin_dir'])}")
    print(f"SOURCE_WEIGHTS={shlex.quote(res['source_weights'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
