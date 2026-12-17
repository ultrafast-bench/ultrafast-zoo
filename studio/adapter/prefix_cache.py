"""NaiveRT-style single-stream Prefix KV Cache for DeepSeek-V4.1-Flash runtimes.

Works across all Ultrafast-Zoo artifacts without modifying any archived git bundle:
  - Every artifact shares the canonical linear slot layout in `engine/prefill.py`
    and `engine/state.py` (position p -> linear slot SLOT0 + p; c2/idx pair -> (SLOT0 + p) // 2).
  - After prefilling `prompt_ids` (length L_p), positions [0, L_p) hold exact
    target SWA KV, draft SWA KV, c1/c2 compressed KV, and FP4 index-K entries.
  - Subsequent decode only writes positions >= L_p (and for odd L_p = 2k+1, the
    c2 pair (2k, 2k+1)). Therefore any EVEN prefix P < min(L_p, len(new_ids))
    whose token IDs match is strictly read-only during decode and remains 100%
    intact in GPU memory.
  - On a cache hit at even P > 0, `_chunk` extends only the delta tokens [P, N)
    while resetting only the 16-row c2 compressor ring (`REQ * RING`) and dummy
    page 0, plus any dirty pages beyond the new boundary.
  - Even on a cache miss (P == 0), only the previously dirtied page range is
    zeroed instead of memset-zeroing the entire 131,072-token pool, cutting
    short-prompt prefill startup latency dramatically.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sglang_prefill_graph import (
    DEFAULT_BUCKETS,
    SGLangBreakablePrefill,
    parse_prefill_buckets,
)


def common_prefix_even(prev_ids: List[int], new_ids: List[int]) -> int:
    """Return the largest EVEN prefix length P strictly less than min(len(prev), len(new)).

    Always leaves at least 1 token (N - P >= 1) for `_chunk` to compute the exact
    next-token logits, Engram 3-token history, and boundary c2 compressor state.
    """
    limit = min(len(prev_ids), len(new_ids))
    if limit < 2:
        return 0
    matched = 0
    while matched < limit and prev_ids[matched] == new_ids[matched]:
        matched += 1
    # Must be strictly less than len(new_ids) (at least 1 token recomputed) and
    # strictly less than len(prev_ids) if prev_ids was odd so decode never touched pair P-2..P-1.
    max_usable = min(matched, len(new_ids) - 1, len(prev_ids) - (len(prev_ids) & 1))
    if max_usable < 2:
        return 0
    return max_usable & ~1


def dirty_page_bounds(
    start_pos: int,
    dirty_tokens: int,
    slot0: int,
    page_size: int,
    n_pages: int,
    ratio: int = 1,
) -> Tuple[int, int]:
    """Compute [lo_page, hi_page) page slice strictly after `start_pos` up to `dirty_tokens`.

    When `start_pos == 0`, returns [0, hi_page).
    When `start_pos > 0`, preserves every page containing positions < start_pos,
    returning [last_prefix_page + 1, hi_page).
    """
    if dirty_tokens <= 0 or n_pages <= 0:
        return 0, 0
    hi_slot = (slot0 + dirty_tokens) // ratio
    hi_page = min(n_pages, hi_slot // page_size + 2)
    if start_pos <= 0:
        return 0, hi_page
    last_prefix_slot = (slot0 + start_pos - 1) // ratio
    lo_page = last_prefix_slot // page_size + 1
    if lo_page >= hi_page:
        return hi_page, hi_page
    return lo_page, hi_page


class PrefixCachedPrefill:
    """Drop-in replacement/wrapper around `engine.prefill.Prefill` with prefix reuse
    and optional SGLang `BreakableCUDAGraph` prefill acceleration."""

    def __init__(
        self,
        base_prefill: Any,
        enabled: bool = True,
        prefill_graph_enabled: Optional[bool] = None,
        prefill_graph_buckets: Optional[Sequence[int]] = None,
    ):
        self.base = base_prefill
        self.enabled = enabled
        if prefill_graph_enabled is None:
            prefill_graph_enabled = os.environ.get("STUDIO_PREFILL_GRAPH", "1") == "1"
        if prefill_graph_buckets is None:
            prefill_graph_buckets = parse_prefill_buckets(os.environ.get("STUDIO_PREFILL_GRAPH_BUCKETS"))
        self.prefill_graph_enabled = bool(prefill_graph_enabled)
        self.graph_runner = SGLangBreakablePrefill(
            base_prefill,
            buckets=prefill_graph_buckets,
            enabled=self.prefill_graph_enabled,
        )
        self.cached_prompt_ids: List[int] = []
        self.dirty_tokens: int = 0
        self.initialized: bool = False
        self._pending_vl: Optional[Dict[str, Any]] = None
        self.last_stats: Dict[str, Any] = {
            "enabled": enabled,
            "prefix_cache_hit": False,
            "cached_prompt_tokens": 0,
            "prefilled_prompt_tokens": 0,
            "total_prompt_tokens": 0,
            "prefill_graph_enabled": self.prefill_graph_enabled,
            "prefill_graph_active": False,
            "vision_images": 0,
            "vision_encode_ms": 0.0,
        }

    def set_next_vl(
        self,
        cache_keys: Optional[List[int]] = None,
        vl_items: Optional[List[Dict[str, Any]]] = None,
        vision_tower_loader: Optional[Any] = None,
    ) -> None:
        """Attach per-request multimodal payload & collision-free cache keys for the next `run()`."""
        if cache_keys is None and not vl_items:
            self._pending_vl = None
            return
        self._pending_vl = {
            "cache_keys": cache_keys,
            "vl_items": vl_items or [],
            "vision_tower_loader": vision_tower_loader,
        }

    def prepare_graphs(self) -> None:
        """Warm up and capture SGLang BreakableCUDAGraph buckets once at startup."""
        if self.prefill_graph_enabled:
            self.graph_runner.ensure_captured()
            # Graph capture leaves pools clean; force clean first-request state.
            self.cached_prompt_ids = []
            self.dirty_tokens = 0
            self.initialized = True

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def invalidate(self) -> None:
        """Drop cached prefix (e.g., on explicit /v1/cache/flush or runtime switch)."""
        self.cached_prompt_ids = []

    def mark_decoded(self, total_committed_len: int) -> None:
        """Record upper bound of positions touched by decode so future resets clear them."""
        from engine.state import R_V

        if total_committed_len + 2 * R_V > self.dirty_tokens:
            self.dirty_tokens = total_committed_len + 2 * R_V

    def _reset_c2_ring_and_dummy(self, prefix_len: int) -> None:
        import torch
        from engine.state import IDX_PAGE, PAGE, REQ, RING, SLOT0

        S = self.base.S
        # 1. Reset only the 16-row c2 compressor ring for REQ (plus sentinel row -1).
        ring_lo = REQ * RING
        ring_hi = ring_lo + RING
        for t in S.c2_state.values():
            t[ring_lo:ring_hi, :512].zero_()
            t[ring_lo:ring_hi, 512:].fill_(float("-inf"))
            t[-1, :512].zero_()
            t[-1, 512:].fill_(float("-inf"))

        # 2. First call on a brand-new State does a one-time full reset to guarantee clean pools.
        if not self.initialized:
            self.base._reset_pools()
            self.initialized = True
            return

        # 3. Always zero dummy page 0 (dummy slot 0 can be written when c2_out == -1).
        for t in S.swa + S.dswa + [S.c1] + list(S.c2.values()) + list(S.idx.values()):
            t[0].zero_()

        # 4. Zero only pages strictly beyond `prefix_len` up to `self.dirty_tokens`.
        if self.dirty_tokens > prefix_len:
            lo, hi = dirty_page_bounds(prefix_len, self.dirty_tokens, SLOT0, PAGE, S.swa[0].shape[0], ratio=1)
            if hi > lo:
                for t in S.swa + S.dswa + [S.c1]:
                    t[lo:hi].zero_()

            c2_any = next(iter(S.c2.values()))
            lo2, hi2 = dirty_page_bounds(prefix_len, self.dirty_tokens, SLOT0, 128, c2_any.shape[0], ratio=2)
            if hi2 > lo2:
                for t in S.c2.values():
                    t[lo2:hi2].zero_()

            i1 = S.idx[20]
            loi1, hii1 = dirty_page_bounds(prefix_len, self.dirty_tokens, SLOT0, IDX_PAGE, i1.shape[0], ratio=1)
            if hii1 > loi1:
                i1[loi1:hii1].zero_()

            for l in (2, 8, 14):
                il = S.idx[l]
                loi2, hii2 = dirty_page_bounds(prefix_len, self.dirty_tokens, SLOT0, IDX_PAGE, il.shape[0], ratio=2)
                if hii2 > loi2:
                    il[loi2:hii2].zero_()

        if prefix_len == 0:
            S.engram_hist.zero_()

    def _run_vl_chunk(self, ids_t: Any, P: int, E: int, spans: List[Tuple[int, int, Any]]) -> int:
        """Run `base._chunk(ids_t, P, E)` while injecting vision embeddings right after `embed` all-reduce."""
        orig_ar = self.base.ar
        injected = False

        def _ar_with_vl(t: Any) -> Any:
            nonlocal injected
            out = orig_ar(t)
            if not injected:
                injected = True
                out = out.clone()
                c_lo, c_hi = P, P + E
                for s_lo, s_hi, emb in spans:
                    ov_lo = max(c_lo, s_lo)
                    ov_hi = min(c_hi, s_hi)
                    if ov_hi > ov_lo:
                        out[ov_lo - c_lo : ov_hi - c_lo] = emb[ov_lo - s_lo : ov_hi - s_lo].to(out.dtype)
            return out

        self.base.ar = _ar_with_vl
        try:
            return self.base._chunk(ids_t, P, E)
        finally:
            self.base.ar = orig_ar

    def run(self, ids: List[int]) -> int:
        import time
        import torch
        from engine.prefill import CHUNK
        from engine.state import R_V, kcopy

        pending_vl = self._pending_vl
        self._pending_vl = None

        S = self.base.S
        N = len(ids)
        assert N + R_V <= S.max_ctx, f"prompt of {N} tokens + one verify block exceeds max_ctx {S.max_ctx}"

        if self.prefill_graph_enabled and not self.graph_runner._initialized:
            self.prepare_graphs()

        eff_keys = (pending_vl["cache_keys"] if pending_vl and pending_vl.get("cache_keys") is not None else ids)
        vl_items = pending_vl["vl_items"] if pending_vl else []

        prefix_len = common_prefix_even(self.cached_prompt_ids, eff_keys) if (self.enabled and self.initialized) else 0
        # Never split an image span across the prefix-cache boundary.
        for item in vl_items:
            s_lo = int(item["start"])
            s_hi = s_lo + int(item["length"])
            if s_lo < prefix_len < s_hi:
                prefix_len = s_lo & ~1

        self._reset_c2_ring_and_dummy(prefix_len)

        # Encode only images whose span extends past `prefix_len` (0 ms on warm prefix hits!).
        active_spans: List[Tuple[int, int, Any]] = []
        vision_encode_ms = 0.0
        uncached_items = [it for it in vl_items if int(it["start"]) + int(it["length"]) > prefix_len]
        if uncached_items:
            loader = pending_vl.get("vision_tower_loader") if pending_vl else None
            if loader is None:
                raise RuntimeError("Multimodal prompt received but vision tower loader is not configured")
            vt = loader()
            t_v0 = time.monotonic()
            for item in uncached_items:
                emb = vt.encode_span(item, S.dev)
                s_lo = int(item["start"])
                active_spans.append((s_lo, s_lo + int(item["length"]), emb))
            torch.cuda.synchronize()
            vision_encode_ms = round((time.monotonic() - t_v0) * 1000.0, 2)

        ids_t = torch.tensor(ids, dtype=torch.int64, device=S.dev)
        graph_chunk = self.graph_runner.max_chunk_size if self.graph_runner.active else CHUNK
        first = None
        P = prefix_len
        while P < N:
            rem = N - P
            if rem >= CHUNK:
                E = CHUNK
                has_vl = any(max(P, lo) < min(P + E, hi) for lo, hi, _ in active_spans)
                first = self._run_vl_chunk(ids_t, P, E, active_spans) if has_vl else self.base._chunk(ids_t, P, E)
            elif self.graph_runner.active:
                E = min(graph_chunk, rem)
                has_vl = any(max(P, lo) < min(P + E, hi) for lo, hi, _ in active_spans)
                if has_vl:
                    # Use eager chunk only for chunks carrying fresh image embeddings;
                    # all pure-text and warm follow-up chunks continue using prefill CUDA graphs.
                    first = self._run_vl_chunk(ids_t, P, E, active_spans)
                else:
                    first = self.graph_runner.run_chunk(ids_t, P, E)
            else:
                E = min(CHUNK, rem)
                has_vl = any(max(P, lo) < min(P + E, hi) for lo, hi, _ in active_spans)
                first = self._run_vl_chunk(ids_t, P, E, active_spans) if has_vl else self.base._chunk(ids_t, P, E)
            P += E

        kcopy(S.L, torch.full((1,), N, dtype=torch.int64, device=S.dev))
        torch.cuda.synchronize()

        self.cached_prompt_ids = list(eff_keys) if self.enabled else []
        self.dirty_tokens = max(self.dirty_tokens, N + 2 * R_V) if prefix_len > 0 else (N + 2 * R_V)
        self.last_stats = {
            "enabled": self.enabled,
            "prefix_cache_hit": prefix_len > 0,
            "cached_prompt_tokens": prefix_len,
            "prefilled_prompt_tokens": N - prefix_len,
            "total_prompt_tokens": N,
            "prefill_graph_enabled": self.prefill_graph_enabled,
            "prefill_graph_active": self.graph_runner.active,
            "vision_images": len(vl_items),
            "vision_encoded_images": len(uncached_items),
            "vision_encode_ms": vision_encode_ms,
        }
        return int(first)


def install_prefix_cache(
    eng: Any,
    enabled: bool = True,
    prefill_graph_enabled: Optional[bool] = None,
    prepare_graphs: bool = True,
) -> PrefixCachedPrefill:
    """Attach `PrefixCachedPrefill` (+ optional SGLang BreakableCUDAGraph) to an `Engine` (idempotent)."""
    if prefill_graph_enabled is None:
        prefill_graph_enabled = os.environ.get("STUDIO_PREFILL_GRAPH", "1") == "1"
    if isinstance(getattr(eng, "prefiller", None), PrefixCachedPrefill):
        eng.prefiller.enabled = enabled
        if not enabled:
            eng.prefiller.invalidate()
        eng.prefiller.prefill_graph_enabled = bool(prefill_graph_enabled)
        eng.prefiller.graph_runner.enabled = bool(prefill_graph_enabled)
        if prepare_graphs and prefill_graph_enabled and not eng.prefiller.graph_runner._initialized:
            eng.prefiller.prepare_graphs()
        return eng.prefiller
    if getattr(eng, "prefiller", None) is None:
        from engine.prefill import Prefill

        eng.prefiller = Prefill(eng.c)
    wrapper = PrefixCachedPrefill(
        eng.prefiller,
        enabled=enabled,
        prefill_graph_enabled=prefill_graph_enabled,
    )
    if prepare_graphs and prefill_graph_enabled:
        wrapper.prepare_graphs()
    eng.prefiller = wrapper
    return wrapper
