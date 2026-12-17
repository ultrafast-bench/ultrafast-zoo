#!/usr/bin/env python3
"""Local HTTP Trajectory Visualizer for Ultrafast-Zoo & Ultrafast-Bench.

Launches a zero-dependency local web server to compare solving curves, inspect
agent work breakdowns (`read / edit / analyze / verify / wait`), and search/browse
every step of all archived Ultrafast-Zoo trajectories — or your own local
Ultrafast-Bench (`ufb run`) trajectory files.

Usage:
  python3 trajectories/visualizer/server.py --port 18850
  python3 trajectories/visualizer/server.py --trajectory /path/to/my_run.jsonl.gz --port 18850
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

VIS_DIR = Path(__file__).resolve().parent
STATIC_DIR = VIS_DIR / "static"
REPO_ROOT = VIS_DIR.parents[1]

sys.path.insert(0, str(VIS_DIR))
import parser as traj_parser


DEFAULT_LIT = [
    "fable-5.2-high",
    "gpt-6.2-astra-high",
    "gpt-6.2-sol-high",
    "deepseek-v4.1-flash-max",
    "kimi-k3.1-pro-default",
]


def _pick_color(traj_id: str, idx: int) -> str:
    if traj_id in traj_parser.MODEL_COLORS:
        return traj_parser.MODEL_COLORS[traj_id]
    for key, col in traj_parser.MODEL_COLORS.items():
        if traj_id.startswith(key.split("-")[0] + "-"):
            return col
    if "neon" in traj_id:
        return "#4285F4"
    if "deepseek" in traj_id:
        return "#4D6BFE"
    return traj_parser.FALLBACK_COLORS[idx % len(traj_parser.FALLBACK_COLORS)]


def _human_size(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


class TrajectoryStore:
    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        extra_files: Optional[List[Path]] = None,
        extra_dirs: Optional[List[Path]] = None,
        include_zoo: bool = True,
    ) -> None:
        self.repo_root = repo_root
        self.runs: Dict[str, Dict[str, Any]] = {}
        self.order: List[str] = []
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

        if include_zoo:
            self._load_zoo_catalog()
        for d in (extra_dirs or []):
            self._load_dir(Path(d))
        for f in (extra_files or []):
            self._add_local_file(Path(f))

    def _load_zoo_catalog(self) -> None:
        idx_path = self.repo_root / "trajectories" / "index.json"
        if not idx_path.is_file():
            return
        traj_idx = json.loads(idx_path.read_text(encoding="utf-8"))
        art_map: Dict[str, Dict[str, Any]] = {}
        zoo_path = self.repo_root / "catalog" / "zoo.json"
        if zoo_path.is_file():
            for a in json.loads(zoo_path.read_text(encoding="utf-8")).get("artifacts", []):
                art_map[a["slug"]] = a

        for i, t in enumerate(traj_idx.get("trajectories", [])):
            tid = t["id"]
            fpath = self.repo_root / t["path"]
            if not fpath.is_file():
                continue

            # Resolve verifier reward metrics if linked
            graded_ms: Optional[float] = None
            graded_speedup: Optional[float] = None
            linked = t.get("linked_artifacts") or []
            for slug in linked:
                art = art_map.get(slug)
                if not art:
                    continue
                v = art.get("verifier") or {}
                rdir = v.get("report_dir")
                if rdir:
                    rpath = self.repo_root / rdir / "reward.json"
                    if rpath.is_file():
                        rdata = json.loads(rpath.read_text(encoding="utf-8"))
                        if isinstance(rdata.get("round_ms_1242"), (int, float)):
                            graded_ms = float(rdata["round_ms_1242"])
                        if isinstance(rdata.get("speedup_geomean"), (int, float)):
                            graded_speedup = float(rdata["speedup_geomean"])
                if graded_speedup is None and isinstance(v.get("speedup_geomean"), (int, float)):
                    graded_speedup = float(v["speedup_geomean"])
                if graded_ms is not None:
                    break

            milestones_data = None
            if t.get("milestones"):
                mp = self.repo_root / t["milestones"]
                if mp.is_file():
                    milestones_data = json.loads(mp.read_text(encoding="utf-8"))
                    cps = milestones_data.get("checkpoints") or []
                    seg_cps = [c for c in cps if c.get("trajectory_id") == tid]
                    chosen_cp = seg_cps[-1] if seg_cps else (cps[-1] if cps else None)
                    if chosen_cp:
                        if chosen_cp.get("verifier_reward"):
                            graded_speedup = float(chosen_cp["verifier_reward"])
                        if chosen_cp.get("ms"):
                            graded_ms = float(chosen_cp["ms"][0])

            budget_h = 24.0 if ("24h" in tid or t.get("group") == "case_study_24h") else 8.0
            # Individual continuation segments span part of the run
            if "seg" in tid:
                budget_h = 24.0 if tid == "gpt-6.3-astra-high-seg3" else (16.0 if tid == "deepseek-v4.1-flash-1214-max-24h-seg2" else 8.0)

            label = t.get("model") or tid
            if t.get("segment"):
                label = f"{label} ({t['segment']})"
            elif "no-skill" in tid:
                label = f"{label} (no skill)"

            meta = {
                "id": tid,
                "label": label,
                "model": t.get("model") or tid,
                "effort": t.get("effort") or "",
                "harness": t.get("harness") or "",
                "group": t.get("group") or "agents",
                "segment": t.get("segment") or "",
                "format": t.get("format") or "",
                "path": str(fpath),
                "rel_path": t["path"],
                "records": int(t.get("records") or 0),
                "gzip_bytes": int(t.get("gzip_bytes") or fpath.stat().st_size),
                "size_human": _human_size(int(t.get("gzip_bytes") or fpath.stat().st_size)),
                "color": _pick_color(tid, i),
                "budget_hours": budget_h,
                "graded_ms": round(graded_ms, 3) if graded_ms else None,
                "graded_speedup": round(graded_speedup, 3) if graded_speedup else None,
                "linked_artifacts": linked,
                "milestones_data": milestones_data,
                "source": "zoo",
            }
            self.runs[tid] = meta
            self.order.append(tid)

    def _load_dir(self, directory: Path) -> None:
        d = directory.expanduser().resolve()
        if not d.is_dir():
            return
        for p in sorted(d.rglob("*")):
            if p.is_file() and (
                p.name.endswith(".jsonl.gz")
                or p.name.endswith(".json.gz")
                or p.name.endswith(".jsonl")
                or p.name.endswith(".atif.json")
            ):
                self._add_local_file(p)

    def _add_local_file(self, path: Path) -> None:
        p = path.expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"Trajectory file not found: {p}")
        base = re.sub(r"\.(?:atif\.json|wire\.jsonl|jsonl|json)(?:\.gz)?$", "", p.name)
        tid = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-") or "local-run"
        if tid in self.runs:
            tid = f"local-{tid}"
        fmt = traj_parser.detect_format(p)
        meta = {
            "id": tid,
            "label": f"{base} (local)",
            "model": base,
            "effort": "",
            "harness": fmt,
            "group": "local",
            "segment": "",
            "format": fmt,
            "path": str(p),
            "rel_path": str(p),
            "records": 0,
            "gzip_bytes": p.stat().st_size,
            "size_human": _human_size(p.stat().st_size),
            "color": _pick_color(tid, len(self.order)),
            "budget_hours": 8.0,
            "graded_ms": None,
            "graded_speedup": None,
            "linked_artifacts": [],
            "milestones_data": None,
            "source": "local",
        }
        self.runs[tid] = meta
        self.order.insert(0, tid)

    def list_runs(self) -> Dict[str, Any]:
        items = []
        for tid in self.order:
            m = self.runs[tid]
            items.append({k: v for k, v in m.items() if k not in ("path", "milestones_data")})
        default_lit = [x for x in DEFAULT_LIT if x in self.runs]
        if not default_lit and self.order:
            default_lit = self.order[: min(5, len(self.order))]
        return {
            "starter_ms": traj_parser.STARTER_MS,
            "human_ms": traj_parser.HUMAN_HYBRID_MS,
            "default_lit": default_lit,
            "runs": items,
        }

    def get_parsed(self, tid: str) -> Dict[str, Any]:
        if tid not in self.runs:
            raise KeyError(tid)
        with self._lock:
            cached = self._cache.get(tid)
        if cached is not None:
            return cached
        m = self.runs[tid]
        parsed = traj_parser.parse_trajectory(
            Path(m["path"]),
            m["format"],
            budget_hours=m["budget_hours"],
            graded_ms=m["graded_ms"],
            graded_speedup=m["graded_speedup"],
            milestones_data=m["milestones_data"],
        )
        with self._lock:
            self._cache[tid] = parsed
        return parsed

    def get_summary(self, tid: str) -> Dict[str, Any]:
        m = self.runs[tid]
        p = self.get_parsed(tid)
        return {
            "id": tid,
            "label": m["label"],
            "model": m["model"],
            "effort": m["effort"],
            "harness": m["harness"],
            "group": m["group"],
            "color": m["color"],
            "size_human": m["size_human"],
            "rel_path": m["rel_path"],
            "format": p["format"],
            "event_count": p["event_count"],
            "kind_counts": p["kind_counts"],
            "work_counts": p["work_counts"],
            "work_pct": p["work_pct"],
            "lanes": p["lanes"],
            "budget_hours": p["budget_hours"],
            "starter_ms": p["starter_ms"],
            "final_ms": p["final_ms"],
            "graded_ms": p["graded_ms"],
            "graded_speedup": p["graded_speedup"],
            "best_curve": p["best_curve"],
            "candidates": p["candidates"],
            "milestones": p["milestones"],
        }

    def query_events(
        self,
        tid: str,
        *,
        offset: int = 0,
        limit: int = 50,
        kind: str = "all",
        category: str = "all",
        q: str = "",
        has_ms: bool = False,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
        around_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        p = self.get_parsed(tid)
        events = p["events"]
        ql = q.strip().lower()

        filtered = []
        for e in events:
            if kind != "all" and e["kind"] != kind:
                continue
            if category != "all" and e["category"] != category:
                continue
            if has_ms and not e["ms_found"]:
                continue
            if t_min is not None and e["hours"] < t_min:
                continue
            if t_max is not None and e["hours"] > t_max:
                continue
            if ql:
                hay = f"{e['title']}\n{e['input']}\n{e['output']}\n{e['text']}".lower()
                if ql not in hay:
                    continue
            filtered.append(e)

        total = len(filtered)
        if around_step is not None and total > 0:
            # Find position of step closest to around_step inside filtered
            pos = 0
            for idx, e in enumerate(filtered):
                if e["index"] >= around_step:
                    pos = idx
                    break
            offset = max(0, pos - 2)

        offset = max(0, min(offset, max(0, total - 1))) if total else 0
        limit = max(1, min(limit, 200))
        page = filtered[offset : offset + limit]
        return {
            "id": tid,
            "total": total,
            "all_events_count": len(events),
            "offset": offset,
            "limit": limit,
            "events": page,
        }


def make_handler(store: TrajectoryStore):
    class VisualizerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if os.environ.get("UFZ_VIS_QUIET") != "1":
                super().log_message(fmt, *args)

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                return self._send_bytes(200, "text/html; charset=utf-8", (STATIC_DIR / "index.html").read_bytes())
            if path == "/app.css":
                return self._send_bytes(200, "text/css; charset=utf-8", (STATIC_DIR / "app.css").read_bytes())
            if path == "/app.js":
                return self._send_bytes(200, "application/javascript; charset=utf-8", (STATIC_DIR / "app.js").read_bytes())
            if path == "/health":
                return self._send_json(200, {"status": "ok", "runs": len(store.order)})
            if path == "/api/runs":
                return self._send_json(200, store.list_runs())
            if path == "/api/curves":
                raw_ids = (qs.get("ids") or [""])[0]
                ids = [x.strip() for x in raw_ids.split(",") if x.strip() and x.strip() in store.runs]
                out = {tid: store.get_summary(tid) for tid in ids}
                return self._send_json(200, {"curves": out})

            m_sum = re.fullmatch(r"/api/run/([^/]+)/summary", path)
            if m_sum:
                tid = unquote(m_sum.group(1))
                if tid not in store.runs:
                    return self._send_json(404, {"error": f"Unknown trajectory: {tid}"})
                return self._send_json(200, store.get_summary(tid))

            m_ev = re.fullmatch(r"/api/run/([^/]+)/events", path)
            if m_ev:
                tid = unquote(m_ev.group(1))
                if tid not in store.runs:
                    return self._send_json(404, {"error": f"Unknown trajectory: {tid}"})

                def _int(name: str, default: int) -> int:
                    try:
                        return int((qs.get(name) or [str(default)])[0])
                    except ValueError:
                        return default

                def _opt_float(name: str) -> Optional[float]:
                    vals = qs.get(name)
                    if not vals or not vals[0].strip():
                        return None
                    try:
                        return float(vals[0])
                    except ValueError:
                        return None

                def _opt_int(name: str) -> Optional[int]:
                    vals = qs.get(name)
                    if not vals or not vals[0].strip():
                        return None
                    try:
                        return int(vals[0])
                    except ValueError:
                        return None

                res = store.query_events(
                    tid,
                    offset=_int("offset", 0),
                    limit=_int("limit", 40),
                    kind=(qs.get("kind") or ["all"])[0],
                    category=(qs.get("category") or ["all"])[0],
                    q=(qs.get("q") or [""])[0],
                    has_ms=(qs.get("has_ms") or ["0"])[0] in ("1", "true", "yes"),
                    t_min=_opt_float("t_min"),
                    t_max=_opt_float("t_max"),
                    around_step=_opt_int("around_step"),
                )
                return self._send_json(200, res)

            return self._send_json(404, {"error": f"Not found: {path}"})

    return VisualizerHandler


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Local HTTP Trajectory Visualizer for Ultrafast-Zoo.")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=18850, help="HTTP port (default: 18850)")
    ap.add_argument(
        "--trajectory",
        action="append",
        default=[],
        help="Optional local trajectory file (.json/.jsonl/.gz) to include (repeatable)",
    )
    ap.add_argument(
        "--dir",
        action="append",
        default=[],
        help="Optional local directory of trajectory files to scan (repeatable)",
    )
    ap.add_argument(
        "--only-local",
        action="store_true",
        help="Load only --trajectory / --dir files without the archived Ultrafast-Zoo index",
    )
    ap.add_argument("--open", action="store_true", help="Open the visualizer URL in the default browser")
    args = ap.parse_args(argv)

    store = TrajectoryStore(
        repo_root=REPO_ROOT,
        extra_files=[Path(x) for x in args.trajectory],
        extra_dirs=[Path(x) for x in args.dir],
        include_zoo=not args.only_local,
    )
    if not store.order:
        raise SystemExit("No trajectories found to visualize.")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    url = f"http://{args.host}:{args.port}/"
    print(f"Ultrafast-Zoo Trajectory Visualizer ready: {url} ({len(store.order)} trajectories)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Trajectory Visualizer.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
