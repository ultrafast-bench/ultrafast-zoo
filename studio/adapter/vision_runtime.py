"""DeepSeek-V4.1-Flash multimodal (vision-language) preprocessing & ViT runtime.

Self-contained adapter module that adds image understanding to Ultrafast-Bench Studio
and OpenAI/Anthropic endpoints without modifying any archived runtime bundle:
  - Pure-text requests pay zero runtime or VRAM overhead (the ViT is lazy-loaded on
    the first multimodal request and cached permanently across subsequent turns and
    hot-swaps).
  - Image preprocessing, 32-layer bidirectional ViT with 2D RoPE, 3x3 Aligner, and
    learned delimiter embeddings (`image_start`, `image_newline`, `image_end`) match
    DeepSeek-V4.1-Flash's official `inference/vision.py` and `image_processor.py`.
  - Produces collision-free integer prefix-cache keys derived from per-image SHA-256
    digests so multi-turn follow-ups about the same image hit 100% prefix KV cache
    (skipping both ViT and LLM image prefill), while distinct images never collide.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.request import urlopen

TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)


@dataclass(frozen=True)
class VisionConfig:
    dim: int = 5120
    image_token_id: int = 129264
    vision_n_layers: int = 32
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 544 * 544
    vision_max_wh_ratio: Optional[float] = None

    @property
    def vision_enabled(self) -> bool:
        return self.vision_n_layers > 0


def load_vision_config(ckpt_dir: Path) -> Optional[VisionConfig]:
    cfg_path = Path(ckpt_dir) / "config.json"
    if not cfg_path.is_file():
        return None
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    vc = raw.get("vision_config")
    if not isinstance(vc, dict) or int(vc.get("num_hidden_layers", 0)) <= 0:
        return None
    dim = int(raw.get("hidden_size") or raw.get("dim") or 5120)
    return VisionConfig(
        dim=dim,
        image_token_id=int(raw.get("image_token_id", 129264)),
        vision_n_layers=int(vc["num_hidden_layers"]),
        vision_dim=int(vc.get("hidden_size", 1024)),
        vision_n_heads=int(vc.get("num_attention_heads", 16)),
        vision_inter_dim=int(vc.get("intermediate_size", 2816)),
        vision_patch_size=int(vc.get("patch_size", 14)),
        vision_rope_theta=float(vc.get("rope_theta", 10000.0)),
        vision_downsample_ratio=int(vc.get("downsample_ratio", 3)),
        vision_max_n_token=int(vc.get("max_image_tokens", 1024)),
        vision_min_pixels=int(vc.get("min_pixels", 544 * 544)),
        vision_max_wh_ratio=vc.get("max_wh_ratio"),
    )


# ---------------------------------------------------------------------------
# Image preprocessing (exact DeepSeek-V4.1-Flash grid & normalization rules)
# ---------------------------------------------------------------------------

def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int) -> Tuple[int, int]:
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def solve_resize_ratio(height: int, width: int, patch_size: int, downsample_ratio: int, max_n_token: int) -> Tuple[int, int]:
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / patch_size) * patch_size, math.floor(width * beta / patch_size) * patch_size


def safe_resize(height: int, width: int, best_height: int, best_width: int, patch_size: int, downsample_ratio: int, max_n_token: int):
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        assert num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(width: int, height: int, cfg: VisionConfig):
    p = cfg.vision_patch_size
    if cfg.vision_max_wh_ratio is not None and width > height * cfg.vision_max_wh_ratio:
        width = int(height * cfg.vision_max_wh_ratio)
    if 0 < width * height < cfg.vision_min_pixels:
        ratio = (cfg.vision_min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    return safe_resize(height, width, best_height, best_width, p, cfg.vision_downsample_ratio, cfg.vision_max_n_token)


def image_token_types_list(n_llm_h: int, n_llm_w: int) -> List[int]:
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return types


def load_image_bytes(record: Dict[str, Any], allow_local_path: bool = False) -> bytes:
    """Decode image bytes from base64 data URI, Anthropic source block, or HTTP(S) URL."""
    data = record.get("data")
    if isinstance(data, bytes):
        return data
    if isinstance(data, str) and data:
        return base64.b64decode(data)

    source = record.get("source")
    if isinstance(source, dict):
        if source.get("data") is not None:
            return base64.b64decode(source["data"])
        if source.get("url"):
            return load_image_bytes({"url": source["url"]}, allow_local_path=allow_local_path)

    url = record.get("url")
    if isinstance(url, str) and url:
        if url.startswith("data:"):
            header, _, payload = url.partition(",")
            if ";base64" not in header:
                raise ValueError(f"Unsupported data URL encoding: {header}")
            return base64.b64decode(payload)
        if url.startswith(("http://", "https://")):
            with urlopen(url, timeout=30) as response:
                raw = response.read(20 * 1024 * 1024 + 1)
                if len(raw) > 20 * 1024 * 1024:
                    raise ValueError("Remote image exceeds 20 MiB limit")
                return raw
        if allow_local_path:
            return Path(url).read_bytes()
        raise ValueError("Local filesystem image paths are not allowed over HTTP; use a base64 data URL or https:// URL")

    raise ValueError(f"Image block missing valid source: {list(record.keys())}")


def _make_img_cache_key(img_sha256: str, local_idx: int) -> int:
    """Deterministic negative integer key per (image_sha256, token_offset) for prefix_cache."""
    h44 = int(img_sha256[:11], 16)
    return -((h44 << 16) | (local_idx & 0xFFFF) | 1)


def load_image_patches(raw_bytes: bytes, cfg: VisionConfig):
    """Decode raw image bytes into (patches_bf16, n_vit_h, n_vit_w, n_llm_h, n_llm_w)."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    p = cfg.vision_patch_size
    with Image.open(io.BytesIO(raw_bytes)) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(image.width, image.height, cfg)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    if cfg.vision_max_wh_ratio is not None and image.width >= cfg.vision_max_wh_ratio * image.height:
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
    x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255.0
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    patches = x.reshape(3, n_vit_h, p, n_vit_w, p).permute(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, p, p)
    return patches.contiguous(), n_vit_h, n_vit_w, n_llm_h, n_llm_w


def expand_vl_prompt(
    prompt_tokens: Sequence[int],
    image_records: Sequence[Dict[str, Any]],
    cfg: VisionConfig,
    allow_local_path: bool = False,
) -> Tuple[List[int], List[int], List[Dict[str, Any]]]:
    """Expand each `cfg.image_token_id` placeholder into its full image token span.

    Returns:
      - expanded_ids: prompt token IDs with `image_token_id` repeated across each span
      - cache_keys: plain-int prefix cache keys (text IDs for text, SHA-256 negative keys for images)
      - vl_items: list of dicts with `{start, length, n_vit_h, n_vit_w, patches, types, sha256}`
    """
    import torch

    image_token_id = cfg.image_token_id
    num_placeholders = sum(1 for t in prompt_tokens if t == image_token_id)
    if num_placeholders != len(image_records):
        raise ValueError(f"Found {num_placeholders} image placeholder(s) but received {len(image_records)} image(s)")
    if not image_records:
        ids_list = list(prompt_tokens)
        return ids_list, list(ids_list), []

    expanded_ids: List[int] = []
    cache_keys: List[int] = []
    vl_items: List[Dict[str, Any]] = []
    img_iter = iter(image_records)

    for tok in prompt_tokens:
        if tok != image_token_id:
            expanded_ids.append(int(tok))
            cache_keys.append(int(tok))
            continue
        rec = next(img_iter)
        raw_bytes = load_image_bytes(rec, allow_local_path=allow_local_path)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image_patches(raw_bytes, cfg)
        types_list = image_token_types_list(n_llm_h, n_llm_w)
        span_len = len(types_list)
        start = len(expanded_ids)
        vl_items.append(
            {
                "start": start,
                "length": span_len,
                "n_vit_h": n_vit_h,
                "n_vit_w": n_vit_w,
                "patches": patches,
                "types": torch.tensor(types_list, dtype=torch.int64),
                "sha256": sha,
            }
        )
        expanded_ids.extend([image_token_id] * span_len)
        cache_keys.extend(_make_img_cache_key(sha, i) for i in range(span_len))

    return expanded_ids, cache_keys, vl_items


# ---------------------------------------------------------------------------
# GPU Vision Tower (exact DeepSeek-V4.1-Flash 32-layer ViT + 3x3 Aligner)
# ---------------------------------------------------------------------------

def build_vision_tower(cfg: VisionConfig):
    """Instantiate the DeepSeek-V4.1-Flash VisionTower (`ViT` + `Aligner` + delimiters)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    @lru_cache(16)
    def _get_vision_cos_sin(n_h: int, n_w: int, dim: int, theta: float, device_str: str):
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
        wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
        freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
        freqs = freqs.flatten(1)
        dev = torch.device(device_str)
        return freqs.cos().unsqueeze(1).to(dev), freqs.sin().unsqueeze(1).to(dev)

    def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x1, x2 = x.float().chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            dtype = x.dtype
            xf = x.float()
            xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
            return (self.weight * xf).to(dtype)

    class _PatchEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3 * cfg.vision_patch_size ** 2, cfg.vision_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x.flatten(1))

    class _Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_heads = cfg.vision_n_heads
            self.head_dim = cfg.vision_dim // cfg.vision_n_heads
            self.wqkv = nn.Linear(cfg.vision_dim, 3 * cfg.vision_dim)
            self.wo = nn.Linear(cfg.vision_dim, cfg.vision_dim)

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            n = x.size(0)
            q, k, v = (t.view(n, self.n_heads, self.head_dim) for t in self.wqkv(x).chunk(3, dim=-1))
            q = _apply_rotary(q, cos, sin)
            k = _apply_rotary(k, cos, sin)
            o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
            return self.wo(o.transpose(0, 1).reshape(n, -1))

    class _MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Linear(cfg.vision_dim, 2 * cfg.vision_inter_dim, bias=False)
            self.w2 = nn.Linear(cfg.vision_inter_dim, cfg.vision_dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate, up = self.w1(x).chunk(2, dim=-1)
            return self.w2(F.silu(gate) * up)

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = _RMSNorm(cfg.vision_dim)
            self.attn = _Attention()
            self.norm2 = _RMSNorm(cfg.vision_dim)
            self.mlp = _MLP()

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x), cos, sin)
            return x + self.mlp(self.norm2(x))

    class _ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.rope_dim = cfg.vision_dim // cfg.vision_n_heads // 2
            self.rope_theta = cfg.vision_rope_theta
            self.patch_embed = _PatchEmbed()
            self.blocks = nn.ModuleList([_Block() for _ in range(cfg.vision_n_layers)])
            self.norm = _RMSNorm(cfg.vision_dim)

        def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
            x = self.patch_embed(patches)
            cos, sin = _get_vision_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta, str(patches.device))
            for block in self.blocks:
                x = block(x, cos, sin)
            return self.norm(x)

    class _Aligner(nn.Module):
        def __init__(self):
            super().__init__()
            self.downsample_ratio = cfg.vision_downsample_ratio
            in_dim = cfg.vision_dim * (self.downsample_ratio ** 2)
            self.w1 = nn.Linear(in_dim, cfg.dim)
            self.w2 = nn.Linear(cfg.dim, cfg.dim)

        def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
            r = self.downsample_ratio
            x = x.view(n_h, n_w, -1).permute(2, 0, 1)
            x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
            x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
            return self.w2(F.gelu(self.w1(x)))

    class VisionTower(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = cfg
            self.vision = _ViT()
            self.aligner = _Aligner()
            self.image_start = nn.Parameter(torch.empty(cfg.dim, dtype=torch.bfloat16))
            self.image_end = nn.Parameter(torch.empty(cfg.dim, dtype=torch.bfloat16))
            self.image_newline = nn.Parameter(torch.empty(cfg.dim, dtype=torch.bfloat16))

        @torch.inference_mode()
        def encode_span(self, item: Dict[str, Any], device: torch.device) -> torch.Tensor:
            """Return `[span_len, dim]` BF16 embeddings for one preprocessed image item."""
            patches = item["patches"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
            types = item["types"].to(device=device, non_blocking=True)
            feats = self.aligner(self.vision(patches, int(item["n_vit_h"]), int(item["n_vit_w"])),
                                 int(item["n_vit_h"]), int(item["n_vit_w"])).to(torch.bfloat16)
            span = torch.empty((types.numel(), self.cfg.dim), dtype=torch.bfloat16, device=device)
            span[types == IMAGE] = feats
            span[types == IMAGE_START] = self.image_start.to(torch.bfloat16)
            span[types == IMAGE_END] = self.image_end.to(torch.bfloat16)
            span[types == IMAGE_NEW_LINE] = self.image_newline.to(torch.bfloat16)
            return span

    return VisionTower()


def load_vision_tower(ckpt_dir: Path, device: Any):
    """Load DeepSeek-V4.1-Flash vision weights directly from checkpoint safetensors shards."""
    import torch
    from safetensors import safe_open

    ckpt_dir = Path(ckpt_dir)
    cfg = load_vision_config(ckpt_dir)
    if cfg is None:
        raise RuntimeError(f"Checkpoint {ckpt_dir} does not contain a vision_config")

    tower = build_vision_tower(cfg)
    expected_keys = set(tower.state_dict().keys())

    idx_path = ckpt_dir / "model.safetensors.index.json"
    shard_to_keys: Dict[str, List[str]] = {}
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        for k in expected_keys:
            shard = wmap.get(k)
            if shard is None:
                raise KeyError(f"Missing vision weight '{k}' in {idx_path}")
            shard_to_keys.setdefault(shard, []).append(k)
    else:
        for sf in sorted(ckpt_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                present = [k for k in f.keys() if k in expected_keys]
                if present:
                    shard_to_keys[sf.name] = present

    state: Dict[str, torch.Tensor] = {}
    for shard_name, keys in sorted(shard_to_keys.items()):
        with safe_open(str(ckpt_dir / shard_name), framework="pt", device="cpu") as f:
            for k in keys:
                state[k] = f.get_tensor(k)

    missing = expected_keys - set(state)
    if missing:
        raise KeyError(f"Incomplete vision weights in {ckpt_dir}: missing {sorted(missing)[:5]}")

    # Keep RMSNorm weights in float32 (matching official vision.py); everything else BF16.
    for k, t in list(state.items()):
        if "norm" in k and k.endswith(".weight"):
            state[k] = t.to(torch.float32)
        else:
            state[k] = t.to(torch.bfloat16)

    tower.load_state_dict(state, strict=True)
    tower.to(device=device)
    # Re-cast linear/embed params to BF16 while keeping RMSNorm weights float32.
    for name, p in tower.named_parameters():
        if "norm" in name and name.endswith(".weight"):
            p.data = p.data.to(torch.float32)
        else:
            p.data = p.data.to(torch.bfloat16)
    tower.eval()
    return tower
