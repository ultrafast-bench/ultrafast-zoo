"""Segmented Breakable CUDA Graph prefill accelerator for DeepSeek-V4.1-Flash runtimes.

Implements SGLang v0.5.21's Breakable Prefill CUDA Graph architecture (segmented
`torch.cuda.CUDAGraph` capture separated by per-layer dynamic-prefix attention
breaks) directly on top of the frozen `engine/prefill.py` kernels, without
modifying any archived Ultrafast-Zoo artifact, duplicating TP4 weights, or
importing `sglang.srt.*` (stays fully compatible with `engine/isolate.py`):

- Captures fixed power-of-two token buckets aligned with the FlashInfer MoE
  autotune table (default: 16..8192) on a single shared CUDA graph memory pool
  (largest bucket captured first so smaller buckets reuse the same pool).
- All 40 layers of token-independent compute (Embedding, Engram gather/gate,
  HC mix/combine/post, Q/KV/O projections, TP4 all-reduces, MoE routing +
  TRT-LLM FP4 MoE + shared expert, final RMSNorm) execute inside captured
  CUDA graph segments, eliminating eager Python kernel-launch overhead.
- Only the prefix-length-dependent KV/attention/indexer operations run at one
  eager break point per layer on the exact non-padded slice `[:real_E]`,
  guaranteeing padded rows never touch `S.swa`, `S.dswa`, `S.c1`, `S.c2`,
  `S.idx`, `S.c2_state`, or `S.engram_hist`.
- Every tensor crossing a segment boundary lives in a dedicated static bridge
  buffer (`h`, `x`, `qkv_a`, `q_lora`, `q_pad`, `o_bridge`, `aux_out`, `y_out`),
  preventing any cross-segment memory-pool aliasing.
- Pairs seamlessly with `PrefixCachedPrefill` for incremental multi-turn reuse.
"""
from __future__ import annotations

import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

DEFAULT_BUCKETS: Tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


def parse_prefill_buckets(spec: Optional[str]) -> Tuple[int, ...]:
    """Parse a comma-separated bucket specification into sorted positive ints."""
    if not spec:
        return DEFAULT_BUCKETS
    out = sorted({int(tok.strip()) for tok in spec.split(",") if tok.strip() and int(tok.strip()) > 0})
    return tuple(out) if out else DEFAULT_BUCKETS


def select_bucket(real_tokens: int, buckets: Sequence[int]) -> Optional[int]:
    """Return the smallest captured bucket B >= real_tokens, or None if none fits."""
    if real_tokens <= 0:
        return None
    for b in buckets:
        if b >= real_tokens:
            return int(b)
    return None


class _SegmentedCUDAGraph:
    """Sequence of `torch.cuda.CUDAGraph` segments separated by eager break callbacks."""

    def __init__(self) -> None:
        self._segments: List[Any] = []
        self._break_fns: List[Callable[[], None]] = []

    def replay(self) -> None:
        for i, seg in enumerate(self._segments):
            seg.replay()
            if i < len(self._break_fns):
                self._break_fns[i]()


class _SegmentedCapture:
    """Context manager driving segmented capture on a dedicated stream and shared pool."""

    def __init__(
        self,
        graph: _SegmentedCUDAGraph,
        *,
        pool: Any,
        stream: Any,
        barrier_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self.graph = graph
        self.pool = pool
        self.stream = stream
        self.barrier_fn = barrier_fn
        self._current: Any = None
        self._stream_ctx: Any = None

    def _begin(self) -> None:
        import torch

        g = torch.cuda.CUDAGraph()
        g.capture_begin(pool=self.pool)
        self._current = g

    def _end(self) -> None:
        g = self._current
        assert g is not None
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The CUDA Graph is empty")
            g.capture_end()
        self.graph._segments.append(g)
        self._current = None

    def __enter__(self) -> "_SegmentedCapture":
        import torch

        self._stream_ctx = torch.cuda.stream(self.stream)
        self._stream_ctx.__enter__()
        self._begin()
        return self

    def __exit__(self, *exc_info: object) -> bool:
        try:
            if self._current is not None:
                self._end()
        finally:
            if self._stream_ctx is not None:
                self._stream_ctx.__exit__(*exc_info)
                self._stream_ctx = None
        return False

    def run_eager_break(self, fn: Callable[[], None]) -> None:
        self._end()
        if self.barrier_fn is not None:
            self.barrier_fn()
        fn()
        self.graph._break_fns.append(fn)
        self._begin()


class SGLangBreakablePrefill:
    """Bucketed segmented-CUDA-graph runner wrapping `engine.prefill.Prefill`."""

    def __init__(
        self,
        base_prefill: Any,
        *,
        buckets: Sequence[int] = DEFAULT_BUCKETS,
        enabled: bool = True,
    ):
        self.base = base_prefill
        self.enabled = enabled
        self.requested_buckets: Tuple[int, ...] = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
        self.captured_buckets: Tuple[int, ...] = ()
        self._graphs: Dict[int, _SegmentedCUDAGraph] = {}
        self._stream: Any = None
        self._pool: Any = None
        self._rt: Optional[Dict[str, Any]] = None
        self._initialized: bool = False
        self._capture_error: Optional[str] = None
        self._capture_seconds: float = 0.0

        # Shared static buffers allocated once at max bucket size (zero cross-segment pool aliasing)
        self._max_B: int = 0
        self._x_ids_max: Any = None
        self._pos_max: Any = None
        self._hash_ids_max: Any = None
        self._img_mask_max: Any = None
        self._h_buf_max: Any = None
        self._x_bridge_max: Any = None
        self._qkv_a_bridge_max: Any = None
        self._q_lora_bridge_max: Any = None
        self._q_pad_max: Any = None
        self._o_bridge_max: Any = None
        self._y_out_max: Any = None
        self._aux_out_max: Any = None

    @property
    def active(self) -> bool:
        return self.enabled and bool(self._graphs)

    @property
    def max_chunk_size(self) -> int:
        if self.captured_buckets:
            # Keep chunk size even so c2 ratio-2 pairs never split mid-chunk.
            hi = self.captured_buckets[-1]
            return hi if (hi % 2 == 0) else max(2, hi - 1)
        from engine.prefill import CHUNK

        return CHUNK

    def stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "active": self.active,
            "backend": "sglang_breakable_cuda_graph" if self.active else "eager",
            "captured_buckets": list(self.captured_buckets),
            "capture_seconds": round(self._capture_seconds, 3),
            "capture_error": self._capture_error,
        }

    def _eager_attn_core(
        self,
        layer_idx: int,
        x_bridge: Any,
        qkv_a_bridge: Any,
        q_lora_bridge: Any,
        q_pad: Any,
        o_bridge: Any,
        bucket_B: int,
    ) -> None:
        """Dynamic-prefix attention break: executes ONLY on `[:real_E]`."""
        from engine import kern_rt as K
        from engine.prefill import EPS

        base = self.base
        S, W = base.S, base.W
        Wl = W.layers[layer_idx]
        A = Wl["attn"]
        ratio = Wl["ratio"]
        fr = S.freqs[1 if ratio else 0]

        rt = self._rt
        assert rt is not None, "SGLangBreakablePrefill runtime context missing"
        E = rt["E"]
        pos = rt["pos"]
        loc_i32 = rt["loc_i32"]
        m = rt["m"]

        K.fused_k_norm_rope_flashmla(
            qkv_a_bridge[:E, 1280:],
            A["kv_norm"],
            EPS,
            fr,
            pos,
            loc_i32,
            S.swa[layer_idx],
            256,
            K.V4,
        )
        if ratio in (1, 2) and ("c_norm" in A or "i_wq_b" in A):
            if "c_norm" in A:
                base._compress(layer_idx, x_bridge[:E], pos, m)
            if "i_wq_b" in A:
                base._index_topk(layer_idx, x_bridge[:E], q_lora_bridge[:E], pos, m)
        o_real = base._sparse_attn(layer_idx, q_pad[:E], m)[:, :16]
        o_bridge[:E].copy_(o_real)
        if E < bucket_B:
            o_bridge[E:].zero_()

    def _forward_body(
        self,
        bucket_B: int,
        capture: Optional[_SegmentedCapture],
    ) -> None:
        """Transformer body captured into segmented CUDA graphs (or warmed up eagerly)."""
        import torch
        from engine import kern_rt as K
        from engine.prefill import AUX_LAYERS, ENGRAM
        from engine.state import VLOC

        base = self.base
        S, W = base.S, base.W
        n_layers = len(W.layers)
        big = 4096 <= bucket_B <= 65536

        x_ids = self._x_ids_max[:bucket_B]
        pos = self._pos_max[:bucket_B]
        hash_ids = self._hash_ids_max[:bucket_B]
        img_mask = self._img_mask_max[:bucket_B]
        h_buf = self._h_buf_max[:bucket_B]
        x_bridge = self._x_bridge_max[:bucket_B]
        qkv_a_bridge = self._qkv_a_bridge_max[:bucket_B]
        q_lora_bridge = self._q_lora_bridge_max[:bucket_B]
        q_pad = self._q_pad_max[:bucket_B]
        o_bridge = self._o_bridge_max[:bucket_B]
        y_out = self._y_out_max[:bucket_B]
        aux_out = self._aux_out_max[:bucket_B]

        e = K.vocab_parallel_embedding(x_ids, W.embed, base.c.v0, base.c.v0 + VLOC, 0, 0, 0)
        e = base.ar(e)
        h = e.unsqueeze(1).repeat(1, 4, 1)
        img_mask.copy_((x_ids == K.IMAGE_TOKEN)[:, None, None])
        prev_pre, handed = None, None
        aux_idx = {l: idx for idx, l in enumerate(AUX_LAYERS)}

        for i in range(n_layers):
            Wl = W.layers[i]
            if i in ENGRAM:
                h_new = base._engram(i, h, hash_ids[:, ENGRAM[i]])
                h = torch.where(img_mask, h, h_new)
                handed = None
            if i in aux_idx:
                slot = aux_idx[i]
                aux_out[:, slot * 5120 : (slot + 1) * 5120].copy_(h.mean(dim=1))

            nxt = i + 1
            hand_next = big and nxt < n_layers and nxt not in ENGRAM

            # 1. Pre-attention norm & QKV projections (IN GRAPH)
            x = handed if handed is not None else base.hc_combine_norm(h, prev_pre, Wl["attn_norm"])
            A = Wl["attn"]
            ratio = Wl["ratio"]
            fr = S.freqs[1 if ratio else 0]
            frr = S.freqs_real[1 if ratio else 0]
            q_out = q_pad[:, :16]
            qkv_a = base.mxfp8(x, A["wqkv_a"])
            q_lora = K.rmsnorm(qkv_a[:, :1280], A["q_norm"])
            q = base.mxfp8(q_lora, A["wq_b"]).view(bucket_B, 16, 512)
            if big:
                K.q_rope_store(q, q_out, fr, pos)
            else:
                K.fused_rope_inplace(q[..., -64:], None, fr, positions=pos)
                q_out.copy_(q)

            # Stage cross-segment tensors into static bridge buffers
            h_buf.copy_(h)
            x_bridge.copy_(x)
            qkv_a_bridge.copy_(qkv_a)
            q_lora_bridge.copy_(q_lora)

            # 2. Dynamic-prefix KV write + compressor + indexer + sparse MLA (EAGER BREAK)
            def _make_break(li: int) -> Callable[[], None]:
                def _run() -> None:
                    self._eager_attn_core(li, x_bridge, qkv_a_bridge, q_lora_bridge, q_pad, o_bridge, bucket_B)

                return _run

            brk = _make_break(i)
            if capture is not None:
                capture.run_eager_break(brk)
            else:
                brk()

            # 3. Output projection + residual + MoE (IN GRAPH)
            if bucket_B <= 32:
                out = K.fused_rope_wo_a_bf16(
                    o_bridge.view(bucket_B, 2, 4096),
                    A["wo_a"].view(2, 1024, 4096),
                    frr,
                    pos,
                    out_mxfp8=True,
                )
                o = K.mxfp8_linear(None, A["wo_b"], (out[0], out[1]))
            else:
                K.fused_rope_inplace(o_bridge[..., -64:], None, fr, positions=pos, inverse=True)
                ov = o_bridge.view(bucket_B, 2, -1)
                wo_a = A["wo_a"].view(2, 1024, 4096)
                if big:
                    res = torch.empty((bucket_B, 2, 1024), dtype=ov.dtype, device=ov.device)
                    torch.bmm(ov.transpose(0, 1), wo_a.transpose(1, 2), out=res.transpose(0, 1))
                    ov = res
                else:
                    ov = torch.einsum("tgd,grd->tgr", ov, wo_a)
                o = base.mxfp8(ov.flatten(1), A["wo_b"])

            a_pre, a_post, a_comb = base.hc_stats(i, "attn", h_buf)
            o = base.ar(o)
            h_mid, x_ffn = base.hc_post(o, h_buf, a_post, a_comb, a_pre, Wl["ffn_norm"])

            residual = h_mid
            if x_ffn is None:
                x_ffn = base.hc_combine_norm(h_mid, a_pre, Wl["ffn_norm"])
            y = base._moe(i, x_ffn, x_ids)
            f_pre, f_post, f_comb = base.hc_stats(i, "ffn", h_mid)
            y = base.ar(y)
            if hand_next:
                h, handed = base.hc_post(y, residual, f_post, f_comb, f_pre, W.layers[nxt]["attn_norm"])
            else:
                h, handed = base.hc_post(y, residual, f_post, f_comb)
            prev_pre = f_pre

        y = K.hc_combine(h.flatten(1).float(), prev_pre, 4, torch.bfloat16)
        y = K.rmsnorm(y, W.norm)
        y_out.copy_(y)

    def _allocate_static_buffers(self, max_B: int) -> None:
        import torch

        base = self.base
        dev = base.S.dev
        probe_ids = torch.zeros((2,), dtype=torch.int64, device=dev)
        probe_pos = torch.arange(2, dtype=torch.int64, device=dev)
        probe_hash = base._engram_hash(probe_ids, probe_ids, probe_pos, 0, 2)
        hash_tail = tuple(probe_hash.shape[1:])
        hash_dtype = probe_hash.dtype

        self._max_B = max_B
        self._x_ids_max = torch.zeros((max_B,), dtype=torch.int64, device=dev)
        self._pos_max = torch.zeros((max_B,), dtype=torch.int64, device=dev)
        self._hash_ids_max = torch.zeros((max_B, *hash_tail), dtype=hash_dtype, device=dev)
        self._img_mask_max = torch.zeros((max_B, 1, 1), dtype=torch.bool, device=dev)
        self._h_buf_max = torch.empty((max_B, 4, 5120), dtype=torch.bfloat16, device=dev)
        self._x_bridge_max = torch.empty((max_B, 5120), dtype=torch.bfloat16, device=dev)
        self._qkv_a_bridge_max = torch.empty((max_B, 1792), dtype=torch.bfloat16, device=dev)
        self._q_lora_bridge_max = torch.empty((max_B, 1280), dtype=torch.bfloat16, device=dev)
        # q_pad columns [16:64] are permanently zeroed once and never modified.
        self._q_pad_max = torch.zeros((max_B, 64, 512), dtype=torch.bfloat16, device=dev)
        self._o_bridge_max = torch.zeros((max_B, 16, 512), dtype=torch.bfloat16, device=dev)
        self._y_out_max = torch.empty((max_B, 5120), dtype=torch.bfloat16, device=dev)
        self._aux_out_max = torch.empty((max_B, 3 * 5120), dtype=torch.bfloat16, device=dev)

    def ensure_captured(self) -> None:
        """Warm up and capture all requested buckets once (idempotent)."""
        if self._initialized or not self.enabled:
            return
        self._initialized = True

        import torch
        import torch.distributed as dist
        from engine.state import SLOT0

        base = self.base
        S = base.S
        dev = S.dev
        rank = getattr(base.c, "rank", 0)

        valid_buckets = [b for b in self.requested_buckets if b + 16 < S.max_ctx]
        if not valid_buckets:
            return

        t0 = time.monotonic()
        self._stream = torch.cuda.Stream(device=dev)
        self._pool = torch.cuda.graph_pool_handle()
        barrier_fn = dist.barrier if (dist.is_available() and dist.is_initialized()) else None

        max_B = max(valid_buckets)
        self._allocate_static_buffers(max_B)
        base._reset_pools()

        # Pre-initialize NCCL communicator outside graph capture if any bucket > 16 MiB
        if max_B * 5120 * 2 > getattr(base.C, "PULL_MAX", 16 * 1024 * 1024):
            dummy_nccl = torch.zeros((max_B, 5120), dtype=torch.bfloat16, device=dev)
            with torch.cuda.stream(self._stream):
                base.ar(dummy_nccl)
            self._stream.synchronize()
            del dummy_nccl
            if barrier_fn is not None:
                barrier_fn()

        captured: List[int] = []
        # Capture LARGEST bucket first so the shared CUDA graph memory pool
        # allocates its peak working set once and smaller buckets reuse it.
        for B in reversed(valid_buckets):
            try:
                dummy_ids = torch.zeros((B,), dtype=torch.int64, device=dev)
                dummy_pos = torch.arange(B, dtype=torch.int64, device=dev)
                dummy_loc = dummy_pos + SLOT0
                dummy_hash = base._engram_hash(dummy_ids, dummy_ids, dummy_pos, 0, B)
                self._x_ids_max[:B].copy_(dummy_ids)
                self._pos_max[:B].copy_(dummy_pos)
                self._hash_ids_max[:B].copy_(dummy_hash)

                m = base._metadata(0, B, dummy_pos, dummy_loc)
                self._rt = dict(E=B, pos=dummy_pos, loc_i32=dummy_loc.to(torch.int32), m=m)
                base.published = None

                # 1. Eager warmup on dedicated stream (triggers Triton/DeepGEMM/FlashInfer JIT + autotune)
                with torch.cuda.stream(self._stream):
                    self._forward_body(B, capture=None)
                self._stream.synchronize()
                if barrier_fn is not None:
                    barrier_fn()

                # 2. Capture segmented CUDA graph on dedicated stream with shared pool
                m = base._metadata(0, B, dummy_pos, dummy_loc)
                self._rt = dict(E=B, pos=dummy_pos, loc_i32=dummy_loc.to(torch.int32), m=m)
                base.published = None
                seg_graph = _SegmentedCUDAGraph()
                with _SegmentedCapture(
                    seg_graph,
                    pool=self._pool,
                    stream=self._stream,
                    barrier_fn=barrier_fn,
                ) as cap:
                    self._forward_body(B, capture=cap)
                self._stream.synchronize()
                if barrier_fn is not None:
                    barrier_fn()

                self._graphs[B] = seg_graph
                captured.append(B)
            except Exception as exc:
                self._capture_error = f"bucket_{B}: {exc}"
                if rank == 0:
                    print(f"[sglang-prefill-graph] bucket B={B} capture skipped ({exc})", flush=True)
                torch.cuda.synchronize()
                if barrier_fn is not None:
                    barrier_fn()

        self._rt = None
        base.published = None
        base._reset_pools()
        torch.cuda.synchronize()
        if barrier_fn is not None:
            barrier_fn()

        self.captured_buckets = tuple(sorted(captured))
        self._capture_seconds = time.monotonic() - t0
        if rank == 0:
            print(
                f"[sglang-prefill-graph] captured {len(self.captured_buckets)} segmented CUDA graph buckets "
                f"{list(self.captured_buckets)} in {self._capture_seconds:.2f}s",
                flush=True,
            )

    def run_chunk(self, ids_t: Any, P: int, E: int) -> int:
        """Execute one prefill chunk `[P, P+E)` using segmented CUDA graphs (or eager fallback)."""
        import torch
        from engine.state import SLOT0, VLOC, VOCAB, kcopy

        if not self.enabled:
            return self.base._chunk(ids_t, P, E)

        if not self._initialized:
            self.ensure_captured()

        bucket_B = select_bucket(E, self.captured_buckets)
        if bucket_B is None:
            return self.base._chunk(ids_t, P, E)

        base = self.base
        S, W = base.S, base.W
        dev = S.dev

        cur = torch.cuda.current_stream(dev)
        self._stream.wait_stream(cur)
        with torch.cuda.stream(self._stream):
            pos_real = torch.arange(P, P + E, dtype=torch.int64, device=dev)
            loc_real = pos_real + SLOT0
            x_ids_real = ids_t[P : P + E]

            m = base._metadata(P, E, pos_real, loc_real)
            hash_ids_real = base._engram_hash(ids_t, x_ids_real, pos_real, P, E)

            x_ids_buf = self._x_ids_max[:bucket_B]
            pos_buf = self._pos_max[:bucket_B]
            hash_buf = self._hash_ids_max[:bucket_B]
            y_out = self._y_out_max[:bucket_B]
            aux_out = self._aux_out_max[:bucket_B]

            x_ids_buf[:E].copy_(x_ids_real)
            pos_buf[:E].copy_(pos_real)
            hash_buf[:E].copy_(hash_ids_real)
            if E < bucket_B:
                x_ids_buf[E:].zero_()
                pos_buf[E:].fill_(P + E - 1)
                hash_buf[E:].zero_()

            self._rt = dict(E=E, pos=pos_real, loc_i32=loc_real.to(torch.int32), m=m)
            base.published = None

            self._graphs[bucket_B].replay()

            self._rt = None
            base.published = None

            # Final logits + greedy first token + DSpark draft KV injection on `[:E]`
            last = y_out[E - 1 : E]
            logits = torch.matmul(last.to(W.head.dtype), W.head.T)
            g = base.C.gather_stacked(logits.contiguous())
            full = g.view(base.c.world, 1, VLOC).permute(1, 0, 2).reshape(1, VOCAB).float()
            first = torch.argmax(full, -1)
            base.last_logits = full
            base._draft_inject(aux_out[:E], pos_real, loc_real)
            if P + E == ids_t.shape[0]:
                kcopy(S.bonus, first)

        cur.wait_stream(self._stream)
        return first.item()
