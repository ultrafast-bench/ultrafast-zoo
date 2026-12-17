"""Single-process runtime hot-swap manager (Option A) for Ultrafast-Zoo.

Keeps the frozen TP4 host engine, loaded GPU weights (`eng.W`), and static KV/state
(`eng.S`) resident in memory while swapping the optimizable block-body runtime
(`engine/blocks.py`, `engine/kern.py`, custom helper modules, and `csrc/` kernels)
between different Ultrafast-Zoo artifacts on demand.

Important caveat:
  In-process hot-swap shares one CUDA context across artifacts. As documented in
  Ultrafast-Bench `dev/ab.py`, if an earlier artifact launches eager kernels on
  extra CUDA streams it can permanently shift the process into a slower CUDA graph
  mode (~0.4 us/node). Use Option A for interactive demos and fast iteration; use
  isolated containers (`serve_demo.sh` / `compare_http.py --artifacts`) for
  official timing comparisons.
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Frozen host runtime modules that stay resident across artifact switches.
FROZEN_ENGINE_MODULES: frozenset[str] = frozenset(
    {
        "engine",
        "engine.ckpt",
        "engine.engine",
        "engine.engram_tables",
        "engine.isolate",
        "engine.kern_rt",
        "engine.paths",
        "engine.prefill",
        "engine.round",
        "engine.rt",
        "engine.run",
        "engine.server",
        "engine.state",
        "engine.tail",
        "engine.weights",
    }
)


class ArtifactCatalog:
    """Resolve and lazily check out Ultrafast-Zoo artifact bundles."""

    def __init__(self, zoo_root: Path, checkout_root: Path):
        self.zoo_root = Path(zoo_root).resolve()
        self.checkout_root = Path(checkout_root).resolve()
        self.catalog_path = (
            self.zoo_root / "catalog.json"
            if (self.zoo_root / "catalog.json").is_file()
            else self.zoo_root / "catalog" / "zoo.json"
        )
        data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        self.artifacts: list[dict[str, Any]] = data["artifacts"]

    def resolve(self, query: str) -> dict[str, Any]:
        q = query.strip().lower()
        matches = [
            a
            for a in self.artifacts
            if a["slug"].lower() == q
            or a["short_commit"].lower() == q
            or a["commit"].lower().startswith(q)
        ]
        if not matches:
            raise ValueError(f"Unknown artifact '{query}'")
        if len(matches) > 1:
            names = ", ".join(f"{m['slug']} ({m['short_commit']})" for m in matches)
            raise ValueError(f"Ambiguous artifact '{query}': {names}")
        return matches[0]

    def ensure_checked_out(self, art: dict[str, Any]) -> Path:
        dest = self.checkout_root / art["short_commit"]
        marker = dest / ".ufz_checked_out"
        if marker.is_file() and marker.read_text(encoding="utf-8").strip() == art["commit"]:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.checkout_root / f".tmp-{art['short_commit']}-{os.getpid()}"
        if tmp.exists():
            subprocess.run(["rm", "-rf", str(tmp)], check=True)
        bundle = self.zoo_root / art["bundle"]
        subprocess.run(["git", "clone", "-q", str(bundle), str(tmp)], check=True)
        subprocess.run(["git", "-C", str(tmp), "checkout", "-q", "--detach", art["commit"]], check=True)
        (tmp / ".ufz_checked_out").write_text(art["commit"] + "\n", encoding="utf-8")
        if dest.exists():
            subprocess.run(["rm", "-rf", str(dest)], check=True)
        tmp.rename(dest)
        return dest

    def summary_list(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            self.artifacts = data["artifacts"]
        except Exception:
            pass
        return [
            {
                "slug": a["slug"],
                "name": a["name"],
                "effort": a.get("effort", ""),
                "group": a["group"],
                "short_commit": a["short_commit"],
                "commit": a["commit"],
            }
            for a in self.artifacts
        ]


class ExtensionNameGuard:
    """Prevent C++/CUDA extension name collisions across different artifacts in one process.

    Python cannot dlclose() a loaded C++ extension `.so`. If artifact B calls
    `torch.utils.cpp_extension.load(name=X, ...)` with a name `X` previously loaded
    by artifact A, this guard disambiguates `name` to `{X}_{short_commit}` and
    routes `build_directory` under `{ext_cache_root}/{short_commit}/`.
    Extensions whose names already include a content hash or commit tag stay untouched.
    """

    def __init__(self, ext_cache_root: Path):
        self.ext_cache_root = Path(ext_cache_root).resolve()
        self.active_tag: str = ""
        self._owner_by_name: dict[str, str] = {}
        self._installed = False
        self._orig_load = None
        self._orig_load_inline = None

    def set_active_tag(self, short_commit: str) -> Path:
        self.active_tag = short_commit
        ext_dir = self.ext_cache_root / short_commit
        ext_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_EXTENSIONS_DIR"] = str(ext_dir)
        return ext_dir

    def rewrite_name(self, name: str) -> str:
        tag = self.active_tag
        if not tag:
            return name
        owner = self._owner_by_name.get(name)
        if owner is None or owner == tag:
            self._owner_by_name[name] = tag
            return name
        if tag in name:
            return name
        disambiguated = f"{name}_{tag}"
        self._owner_by_name[disambiguated] = tag
        return disambiguated

    def install(self, cpp_ext_mod=None) -> None:
        if self._installed:
            return
        if cpp_ext_mod is None:
            import torch.utils.cpp_extension as cpp_ext_mod
        self._orig_load = cpp_ext_mod.load
        self._orig_load_inline = cpp_ext_mod.load_inline
        guard = self

        def wrapped_load(name, *args, **kwargs):
            new_name = guard.rewrite_name(name)
            if new_name != name and kwargs.get("build_directory"):
                bd = Path(kwargs["build_directory"])
                kwargs["build_directory"] = str(bd.parent / new_name)
                os.makedirs(kwargs["build_directory"], exist_ok=True)
            return guard._orig_load(new_name, *args, **kwargs)

        def wrapped_load_inline(name, *args, **kwargs):
            new_name = guard.rewrite_name(name)
            if new_name != name and kwargs.get("build_directory"):
                bd = Path(kwargs["build_directory"])
                kwargs["build_directory"] = str(bd.parent / new_name)
                os.makedirs(kwargs["build_directory"], exist_ok=True)
            return guard._orig_load_inline(new_name, *args, **kwargs)

        cpp_ext_mod.load = wrapped_load
        cpp_ext_mod.load_inline = wrapped_load_inline
        self._installed = True


def unload_artifact_modules(
    artifact_dir: Path,
    base_runtime_dir: Path,
    engine_pkg=None,
) -> list[str]:
    """Unload all non-frozen `engine.*` modules and repoint `engine.__path__` to `artifact_dir/engine`.

    Frozen modules in `FROZEN_ENGINE_MODULES` remain untouched in `sys.modules`.
    """
    if engine_pkg is None:
        engine_pkg = sys.modules.get("engine") or importlib.import_module("engine")

    removed: list[str] = []
    for mod_name in list(sys.modules):
        if mod_name.startswith("engine.") and mod_name not in FROZEN_ENGINE_MODULES:
            sys.modules.pop(mod_name, None)
            removed.append(mod_name)
            parts = mod_name.split(".")
            if len(parts) == 2 and hasattr(engine_pkg, parts[1]):
                try:
                    delattr(engine_pkg, parts[1])
                except AttributeError:
                    pass

    art_eng = str((Path(artifact_dir) / "engine").resolve())
    base_eng = str((Path(base_runtime_dir) / "engine").resolve())
    new_path = [art_eng] if art_eng == base_eng else [art_eng, base_eng]
    engine_pkg.__path__ = new_path
    importlib.invalidate_caches()
    return sorted(removed)


class HotSwapController:
    """Coordinate unloading, activation, warmup, and CUDA graph re-capture on a resident Engine."""

    def __init__(
        self,
        catalog: ArtifactCatalog,
        base_runtime_dir: Path,
        ext_cache_root: Path,
        verify_weights_immutable: bool = True,
    ):
        self.catalog = catalog
        self.base_runtime_dir = Path(base_runtime_dir).resolve()
        self.ext_guard = ExtensionNameGuard(ext_cache_root)
        self.verify_weights_immutable = verify_weights_immutable
        self.active: dict[str, Any] | None = None
        self.switch_history: list[dict[str, Any]] = []

    def activate(
        self,
        query: str,
        eng,
        graphs: dict,
        tracers: dict,
        warm_lengths: list[int],
        dist=None,
        rank: int = 0,
        torch_mod=None,
        progress_cb=None,
    ) -> dict[str, Any]:
        """Switch the resident Engine to the requested artifact without reloading `eng.W`."""
        if torch_mod is None:
            import torch as torch_mod

        def _report(stage: str, pct: int, detail: str) -> None:
            if rank == 0 and progress_cb is not None:
                try:
                    progress_cb(stage, pct, detail)
                except Exception:
                    pass

        t0 = time.monotonic()
        art = self.catalog.resolve(query)
        short = art["short_commit"]
        _report("checkout", 10, f"Checking out {art['name']} ({short})…")

        # Rank 0 checks out the bundle once; all ranks wait before importing.
        if rank == 0:
            art_dir = self.catalog.ensure_checked_out(art)
        else:
            art_dir = self.catalog.checkout_root / short
        if dist is not None:
            dist.barrier()
        t_checkout = time.monotonic()

        # 1. Release previous CUDA graph, activations, prepared weights, and workspaces.
        _report("unload", 25, "Releasing previous CUDA graph & verifying resident weights…")
        graphs.clear()
        eng.graph = None
        eng.stream = None
        eng.release_activations()
        if hasattr(eng.S, "prep") and isinstance(eng.S.prep, dict):
            eng.S.prep.clear()
        if hasattr(eng.S, "ws") and isinstance(eng.S.ws, dict):
            eng.S.ws.clear()
        gc.collect()
        if torch_mod.cuda.is_available():
            torch_mod.cuda.synchronize()
            torch_mod.cuda.empty_cache()

        # 2. Verify T1.1 weight immutability before activating the new artifact.
        if self.verify_weights_immutable and hasattr(eng, "w_digest_loaded"):
            from engine.engine import weights_digest

            now = weights_digest(eng.W)
            changed = [k for k in eng.w_digest_loaded if now.get(k) != eng.w_digest_loaded[k]]
            if changed:
                raise RuntimeError(f"Base weights W were mutated before switching to {art['slug']}: {changed[:5]}")

        # 3. Unload non-frozen engine.* modules and repoint engine.__path__.
        self.ext_guard.install()
        self.ext_guard.set_active_tag(short)
        removed_mods = unload_artifact_modules(art_dir, self.base_runtime_dir)
        t_unload = time.monotonic()

        # 4. Import new engine.blocks and execute prepare_weights / declare_workspace hooks.
        _report("prepare", 45, "Loading modules & compiling CUDA extensions (first switch may take ~30–60s)…")
        blocks_mod = importlib.import_module("engine.blocks")
        eng.prepare_block_code(blocks_mod)
        t_prepare = time.monotonic()

        # 5. Warm up and re-capture the round CUDA graph.
        _report("capture", 78, "Warming up & capturing decode CUDA graph…")
        from engine import round as rnd

        eng.c.trace = rnd.Tracer(eng.S, 0)
        eng.args.budget = 32
        eng.args.max_rounds = 40
        warm_ids = list(range(1000, 1016))
        eng.reset(prompt_ids=warm_ids)
        eng.run_eager(1)
        eng.reset(prompt_ids=warm_ids)
        eng.capture()
        graphs[None] = eng.graph
        tracers[None] = eng.c.trace
        for n_ in sorted(set(warm_lengths)):
            if 0 < n_ <= eng.S.max_ctx - 64:
                eng.reset(prompt_ids=list(range(1000, 1000 + n_)))
                eng.run_eager(1)
                eng.release_activations()
        if torch_mod.cuda.is_available():
            torch_mod.cuda.synchronize()
        if dist is not None:
            dist.barrier()
        t_capture = time.monotonic()
        _report("ready", 100, f"Switched to {art['name']} ({short})")

        free_gib = None
        if torch_mod.cuda.is_available():
            free_b, _total_b = torch_mod.cuda.mem_get_info()
            free_gib = round(free_b / (2**30), 2)

        info = {
            "slug": art["slug"],
            "name": art["name"],
            "effort": art.get("effort", ""),
            "group": art["group"],
            "short_commit": short,
            "commit": art["commit"],
            "model_id": f"deepseek-v4.1-flash-{short}",
            "artifact_dir": str(art_dir),
            "blocks_file": str(getattr(blocks_mod, "__file__", "")),
            "unloaded_modules": len(removed_mods),
            "eos_mode": "device" if getattr(eng.S, "eos_token_id", None) is not None else "host-batched-64",
            "timings": {
                "checkout_s": round(t_checkout - t0, 3),
                "unload_s": round(t_unload - t_checkout, 3),
                "prepare_s": round(t_prepare - t_unload, 3),
                "capture_s": round(t_capture - t_prepare, 3),
                "total_s": round(t_capture - t0, 3),
            },
            "free_gpu_gib": free_gib,
        }
        self.active = info
        self.switch_history.append({"slug": art["slug"], "short_commit": short, "total_s": info["timings"]["total_s"]})
        return info
