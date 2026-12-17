"""Run the submitted graph in bounded groups of rounds to observe committed tokens."""
import json
import inspect
import os
import sys
import time
from pathlib import Path

from limits import CONTEXT, MAX_OUTPUT
from prefix_cache import install_prefix_cache

sys.path.insert(0, os.getcwd())
from engine import server

if "flush_cache" not in server.KINDS:
    server.KINDS = tuple(server.KINDS) + ("flush_cache",)

ROUNDS_PER_SAMPLE = 64
REFERENCE_ACCEPT_LENGTH = 3.5


class DemoServer(server.Server):
    def __init__(self, *args):
        super().__init__(*args)
        self.eos = getattr(self.eng.S, "eos_token_id", None)
        if self.eos is None:
            from tokenizers import Tokenizer
            sys.path.insert(0, "/data/ckpt/encoding")
            from encoding import eos_token
            self.eos = Tokenizer.from_file("/data/ckpt/tokenizer.json").token_to_id(eos_token)
        if self.eos is None:
            raise ValueError("Studio requires --stop-at-eos")
        self.prefix_cache_enabled = os.environ.get("STUDIO_PREFIX_CACHE", "1") == "1"
        self.prefix_cache = install_prefix_cache(self.eng, enabled=self.prefix_cache_enabled)

    def run(self, job):
        if job.get("kind") == "flush_cache":
            self.prefix_cache.invalidate()
            return dict(status="ok", flushed=True) if self.rank == 0 else {}
        eng, state = self.eng, self.eng.S
        self.prefix_cache = install_prefix_cache(eng, enabled=self.prefix_cache_enabled)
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
                rounds=verified_rounds, draft_width=draft_width, proposed_drafts=proposed,
                accepted_drafts=accepted_drafts,
                draft_acceptance_rate=accepted_drafts / proposed if proposed else None,
                accept_length=(len(tokens) - 1) / verified_rounds if verified_rounds else None,
                graph_rounds=rounds, reference_accept_length=REFERENCE_ACCEPT_LENGTH,
                reference_draft_acceptance_rate=(REFERENCE_ACCEPT_LENGTH - 1) / draft_width,
                reference_graph_tps=REFERENCE_ACCEPT_LENGTH * rounds / graph_seconds if graph_seconds else None,
            )
            metrics = dict(tokens=len(tokens), decode_seconds=elapsed, graph_seconds=graph_seconds,
                           decode_tps=(len(tokens) - 1) / elapsed if elapsed else 0,
                           recent_tps=(len(tokens) - previous_count) / (now - previous_time)
                           if now > previous_time else 0,
                           prefill_seconds=decode_start - started, speculation=acceptance,
                           prefix_cache=cache_stats)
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
                for count, row, accepted in zip(commits, rows, correct):
                    emitted = row[:min(count, budget-len(tokens))]
                    if self.eos in emitted:
                        emitted = emitted[:emitted.index(self.eos) + 1]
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
    server.Server = DemoServer
    stock_worker(rank, world, args, port)


if __name__ == "__main__":
    sys.argv += ["--max-ctx", str(CONTEXT + 256), "--max-rounds", str(MAX_OUTPUT + 8)]
    if "worker_entry" in inspect.signature(server.main).parameters:
        server.main(worker_entry=worker)
    else:
        server.worker = worker
        server.main()
