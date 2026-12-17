"""Resident TP4 serving engine with Option A in-process artifact hot-swap.

Loads DeepSeek-V4.1-Flash weights (`eng.W`) and static state (`eng.S`) ONCE,
then serves both:
  - `kind: "decode"` jobs using the currently active artifact's CUDA graph
  - `kind: "switch"` jobs that swap `engine.blocks` / `engine.kern` / `csrc/`
    to another Ultrafast-Zoo artifact without reloading GPU weights.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import time
from pathlib import Path

from hotswap_manager import ArtifactCatalog, HotSwapController
from limits import CONTEXT, MAX_OUTPUT
from prefix_cache import install_prefix_cache
from vision_runtime import load_vision_tower

sys.path.insert(0, os.getcwd())
from engine import server

ROUNDS_PER_SAMPLE = 64
REFERENCE_ACCEPT_LENGTH = 3.5

# Register the "switch" and "flush_cache" job kinds on the frozen server validator.
for _extra_kind in ("switch", "flush_cache"):
    if _extra_kind not in server.KINDS:
        server.KINDS = tuple(server.KINDS) + (_extra_kind,)
server.JOB_KEYS = set(server.JOB_KEYS) | {"artifact", "vl_path"}


def _parse_warm_lengths(raw: str, max_ctx: int) -> list[int]:
    out = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        n_ = (max_ctx - 64) if tok == "max" else int(tok)
        if 0 < n_ <= max_ctx - 64:
            out.append(n_)
    return out


class HotSwapDemoServer(server.Server):
    def __init__(self, rank, world, args):
        super().__init__(rank, world, args)
        self.device_eos = getattr(self.eng.S, "eos_token_id", None) is not None
        self.eos = getattr(self.eng.S, "eos_token_id", None)
        if self.eos is None:
            from tokenizers import Tokenizer

            ckpt_dir = os.environ.get("NMB_CKPT", "/data/ckpt")
            sys.path.insert(0, os.path.join(ckpt_dir, "encoding"))
            from encoding import eos_token

            self.eos = Tokenizer.from_file(os.path.join(ckpt_dir, "tokenizer.json")).token_to_id(eos_token)
        if self.eos is None:
            raise ValueError("Could not resolve checkpoint EOS token ID")

        zoo_root = Path(os.environ.get("STUDIO_ZOO_ROOT", "/zoo"))
        artifacts_dir = Path(os.environ.get("STUDIO_ARTIFACTS_DIR", "/task/artifacts"))
        ext_cache_dir = Path(os.environ.get("STUDIO_EXT_CACHE_DIR", "/task/cache/extensions"))
        base_runtime_dir = Path(os.getcwd()).resolve()

        self.catalog = ArtifactCatalog(zoo_root, artifacts_dir)
        self.hotswap = HotSwapController(
            catalog=self.catalog,
            base_runtime_dir=base_runtime_dir,
            ext_cache_root=ext_cache_dir,
            verify_weights_immutable=True,
        )
        self._warm_lengths = _parse_warm_lengths(args.warm_lengths, self.eng.S.max_ctx)

        initial = os.environ.get("STUDIO_INITIAL_ARTIFACT", "starter")
        info = self.hotswap.activate(
            initial,
            eng=self.eng,
            graphs=self.graphs,
            tracers=self.tracers,
            warm_lengths=self._warm_lengths,
            dist=self.dist,
            rank=self.rank,
            torch_mod=self.torch,
        )
        self._write_active_state(info)
        self.prefix_cache_enabled = os.environ.get("STUDIO_PREFIX_CACHE", "1") == "1"
        self.prefix_cache = install_prefix_cache(self.eng, enabled=self.prefix_cache_enabled)
        self._vision_tower = None
        self.log(
            self.rank,
            f"hotswap ready: initial={info['slug']} ({info['short_commit']}) "
            f"eos={info['eos_mode']} switch={info['timings']['total_s']}s",
        )

    def _write_active_state(self, info: dict) -> None:
        if self.rank != 0:
            return
        state_path = Path(self.args.run_dir) / "ACTIVE.json"
        tmp = state_path.with_suffix(".tmp")
        payload = {
            "active": info,
            "hotswap_enabled": True,
            "switch_count": len(self.hotswap.switch_history),
            "switch_history": self.hotswap.switch_history,
            "available_artifacts": self.catalog.summary_list(),
        }
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(state_path)

    def _write_switch_progress(
        self,
        *,
        active: bool,
        artifact: str,
        stage: str,
        percent: int,
        detail: str,
        started_mono: float,
    ) -> None:
        if self.rank != 0:
            return
        prog_path = Path(self.args.run_dir) / "SWITCH_PROGRESS.json"
        tmp = prog_path.with_suffix(".tmp")
        payload = {
            "active": active,
            "artifact": artifact,
            "stage": stage,
            "percent": percent,
            "detail": detail,
            "elapsed_s": round(max(0.0, time.monotonic() - started_mono), 2),
        }
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(prog_path)

    def run(self, job):
        if job.get("kind") == "flush_cache":
            self.prefix_cache.invalidate()
            return dict(status="ok", flushed=True) if self.rank == 0 else {}
        if job.get("kind") == "switch":
            target = job.get("artifact")
            if not target:
                raise ValueError("switch job requires 'artifact'")
            started = time.monotonic()
            self._write_switch_progress(
                active=True,
                artifact=target,
                stage="queued",
                percent=5,
                detail=f"Starting switch to {target}…",
                started_mono=started,
            )
            try:
                info = self.hotswap.activate(
                    target,
                    eng=self.eng,
                    graphs=self.graphs,
                    tracers=self.tracers,
                    warm_lengths=self._warm_lengths,
                    dist=self.dist,
                    rank=self.rank,
                    torch_mod=self.torch,
                    progress_cb=lambda stage, pct, detail: self._write_switch_progress(
                        active=True,
                        artifact=target,
                        stage=stage,
                        percent=pct,
                        detail=detail,
                        started_mono=started,
                    ),
                )
                self.prefix_cache = install_prefix_cache(self.eng, enabled=self.prefix_cache_enabled)
                self.prefix_cache.invalidate()
                self._write_active_state(info)
                self._write_switch_progress(
                    active=False,
                    artifact=info["slug"],
                    stage="ready",
                    percent=100,
                    detail=f"Switched to {info['name']} ({info['short_commit']}) in {info['timings']['total_s']}s",
                    started_mono=started,
                )
            except Exception as exc:
                self._write_switch_progress(
                    active=False,
                    artifact=target,
                    stage="error",
                    percent=0,
                    detail=f"Switch failed: {exc}",
                    started_mono=started,
                )
                raise
            return dict(active=info, switch_history=self.hotswap.switch_history) if self.rank == 0 else {}

        return self._run_decode(job)

    def _get_vision_tower(self):
        if self._vision_tower is None:
            t0 = time.monotonic()
            ckpt_dir = Path(os.environ.get("NMB_CKPT", "/data/ckpt"))
            self._vision_tower = load_vision_tower(ckpt_dir, self.eng.S.dev)
            if self.rank == 0:
                self.log(self.rank, f"vision tower loaded in {time.monotonic() - t0:.2f}s")
        return self._vision_tower

    def _run_decode(self, job):
        eng, state = self.eng, self.eng.S
        self.prefix_cache = install_prefix_cache(eng, enabled=self.prefix_cache_enabled)
        vl_path = job.get("vl_path")
        if vl_path:
            vl_payload = self.torch.load(vl_path, map_location="cpu", weights_only=False)
            self.prefix_cache.set_next_vl(
                cache_keys=vl_payload.get("cache_keys"),
                vl_items=vl_payload.get("vl_items"),
                vision_tower_loader=self._get_vision_tower,
            )
        else:
            self.prefix_cache.set_next_vl(None, None, None)
        budget = eng.args.budget = job["budget"]
        eng.args.max_rounds = budget + 8
        started = time.monotonic()
        first = eng.reset(prompt_ids=job["start"]["prompt_ids"])
        decode_start = time.monotonic()
        cache_stats = dict(self.prefix_cache.last_stats)
        out = Path(self.args.run_dir) / "outbox" / job["id"]
        streaming = out.with_suffix(".stream").exists()
        tokens = [first]
        rounds = 0
        verified_rounds = accepted_drafts = 0
        draft_width = int(state.draft_ids.numel())
        graph_seconds = 0.0
        previous_count, previous_time = 1, decode_start
        done = first == self.eos or budget == 1

        def publish():
            nonlocal previous_count, previous_time
            now = time.monotonic()
            elapsed = now - decode_start
            proposed = verified_rounds * draft_width
            acceptance = dict(
                rounds=verified_rounds,
                draft_width=draft_width,
                proposed_drafts=proposed,
                accepted_drafts=accepted_drafts,
                draft_acceptance_rate=accepted_drafts / proposed if proposed else None,
                accept_length=(len(tokens) - 1) / verified_rounds if verified_rounds else None,
                graph_rounds=rounds,
                reference_accept_length=REFERENCE_ACCEPT_LENGTH,
                reference_draft_acceptance_rate=(REFERENCE_ACCEPT_LENGTH - 1) / draft_width,
                reference_graph_tps=REFERENCE_ACCEPT_LENGTH * rounds / graph_seconds if graph_seconds else None,
            )
            metrics = dict(
                tokens=len(tokens),
                decode_seconds=elapsed,
                graph_seconds=graph_seconds,
                decode_tps=(len(tokens) - 1) / elapsed if elapsed else 0,
                recent_tps=(len(tokens) - previous_count) / (now - previous_time) if now > previous_time else 0,
                prefill_seconds=decode_start - started,
                speculation=acceptance,
                prefix_cache=cache_stats,
            )
            previous_count, previous_time = len(tokens), now
            temp = out.with_suffix(".tmp")
            temp.write_text(json.dumps(metrics))
            temp.replace(out.with_suffix(".progress"))
            if streaming:
                with out.with_suffix(".chunks").open("a") as file:
                    file.write(json.dumps({"ids": tokens[published:], "metrics": metrics}) + "\n")
            return metrics

        published = 0
        if self.rank == 0:
            metrics = publish()
            published = len(tokens)
        while not done:
            end_round = min(rounds + ROUNDS_PER_SAMPLE, eng.args.max_rounds)
            state.ctrl[1] = end_round
            graph_seconds += eng.run_graph()["wall_s"]
            completed = int(state.ctrl[0].item())
            if not rounds < completed <= end_round or int(state.ctrl[4].item()):
                raise RuntimeError("Invalid CUDA graph progress")
            stop = [False]
            if self.rank == 0:
                commits = state.out_commit[rounds:completed].tolist()
                correct = state.out_correct[rounds:completed].tolist()
                rows = state.out_tokens[rounds:completed].tolist()
                if self.device_eos:
                    accepted_drafts += int(state.out_correct[rounds:completed].sum().item())
                    for count, row in zip(commits, rows):
                        tokens.extend(row[:count])
                    verified_rounds += len(commits)
                    if len(tokens) > budget or self.eos in tokens[published:-1]:
                        raise RuntimeError("GPU committed tokens past the output boundary")
                else:
                    for count, row, accepted in zip(commits, rows, correct):
                        emitted = row[: min(count, budget - len(tokens))]
                        if self.eos in emitted:
                            emitted = emitted[: emitted.index(self.eos) + 1]
                        verified_rounds += 1
                        accepted_drafts += min(accepted, len(emitted))
                        tokens.extend(emitted)
                        if len(tokens) >= budget or tokens[-1] == self.eos:
                            break
                rounds = completed
                metrics = publish()
                published = len(tokens)
                stop[0] = len(tokens) == budget or tokens[-1] == self.eos or out.with_suffix(".cancel").exists()
            self.dist.broadcast_object_list(stop, src=0)
            done, rounds = stop[0], completed
        self.prefix_cache.mark_decoded(int(state.L.item()))
        eng.release_activations()
        return dict(graph=dict(output_ids=tokens), metrics=metrics) if self.rank == 0 else {}


stock_worker = server.worker


def worker(rank, world, args, port):
    server.Server = HotSwapDemoServer
    stock_worker(rank, world, args, port)


if __name__ == "__main__":
    sys.argv += ["--max-ctx", str(CONTEXT + 256), "--max-rounds", str(MAX_OUTPUT + 8)]
    if "worker_entry" in inspect.signature(server.main).parameters:
        server.main(worker_entry=worker)
    else:
        server.worker = worker
        server.main()
