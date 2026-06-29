"""
SlimServe KV Offload Controller (v009)
=======================================
Two-tier KV-cache management that enables far-above-hardware-capacity workloads:

  Tier 0 (GPU VRAM)   — hot recent window + high-attention tokens (fp16/int8)
  Tier 1 (CPU RAM)    — dormant older tokens (int8/int4 quantised)

When VRAM pressure rises above a configurable watermark, the controller
evicts the lowest-importance token blocks to CPU RAM.  When those tokens
are needed again (for a new decode step) they are de-quantised and brought
back to GPU.

Design goals
------------
* Zero-copy on the hot path — only move blocks when pressure exceeds threshold
* Quantise on the way out, de-quantise on the way in (INT8 by default)
* RoPE-position-safe: block metadata preserves absolute position IDs
* Works on top of the existing compaction layer (v001) — offload is a third
  option: compact first, then offload, then drop

Key parameters (all tunable via EngineConfig)
----------------------------------------------
kv_offload_enabled       bool    activate the controller
kv_offload_vram_headroom float   fraction of VRAM to keep free (default 0.15)
kv_offload_block_size    int     tokens per eviction block (default 64)
kv_offload_quant         str     "int8" | "int4" | "fp16" (default "int8")
kv_offload_max_cpu_ratio float   max fraction of context that may live on CPU
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("slimserve.kv_offload")


# ---------------------------------------------------------------------------
# Quantisation helpers (pure Python / numpy — no torch required for policy)
# ---------------------------------------------------------------------------

def _quantise_int8(tensor) -> Tuple:
    """
    Quantise a float tensor to int8.

    Returns (quantised_tensor, scale, zero_point).
    Works with both torch tensors and numpy arrays.
    """
    try:
        import torch
        if isinstance(tensor, torch.Tensor):
            t_min = tensor.min().item()
            t_max = tensor.max().item()
            scale = (t_max - t_min) / 255.0 if t_max != t_min else 1.0
            zero_point = round(-t_min / scale)
            q = ((tensor / scale) + zero_point).clamp(0, 255).to(torch.uint8)
            return q, scale, zero_point
    except ImportError:
        pass
    # Fallback: numpy
    import numpy as np
    arr = tensor if hasattr(tensor, "min") else tensor
    t_min, t_max = float(arr.min()), float(arr.max())
    scale = (t_max - t_min) / 255.0 if t_max != t_min else 1.0
    zero_point = round(-t_min / scale)
    q = ((arr / scale) + zero_point).clip(0, 255).astype(np.uint8)
    return q, scale, zero_point


def _dequantise_int8(q_tensor, scale: float, zero_point: int, dtype=None):
    """Restore an int8-quantised tensor to float."""
    try:
        import torch
        if isinstance(q_tensor, torch.Tensor):
            out = (q_tensor.float() - zero_point) * scale
            return out.to(dtype or torch.float16)
    except ImportError:
        pass
    import numpy as np
    return ((q_tensor.astype(float) - zero_point) * scale).astype(float)


# ---------------------------------------------------------------------------
# Block metadata
# ---------------------------------------------------------------------------

@dataclass
class KVBlock:
    """Metadata for one eviction block (covers `block_size` consecutive tokens)."""
    block_id: int
    session_id: str
    layer_count: int
    block_size: int                          # actual tokens in this block
    token_start: int                         # absolute position of first token
    token_end: int                           # exclusive
    importance: float = 1.0                  # mean attention mass score (higher = hotter)
    last_accessed: float = field(default_factory=time.monotonic)
    on_gpu: bool = True

    # CPU-side storage (populated after eviction)
    cpu_keys: Optional[List] = field(default=None, repr=False)   # per-layer quantised K
    cpu_vals: Optional[List] = field(default=None, repr=False)   # per-layer quantised V
    cpu_k_scales: Optional[List[float]] = field(default=None, repr=False)
    cpu_k_zp: Optional[List[int]] = field(default=None, repr=False)
    cpu_v_scales: Optional[List[float]] = field(default=None, repr=False)
    cpu_v_zp: Optional[List[int]] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class KVOffloadController:
    """
    Session-local KV offload controller.

    Usage
    -----
    controller = KVOffloadController(session_id="abc", config=cfg)

    # Call after each compaction or decode step to maybe evict:
    controller.maybe_evict(past_key_values, attention_scores)

    # Call before a decode step to ensure needed tokens are on GPU:
    past_key_values = controller.maybe_prefetch(past_key_values, needed_positions)
    """

    def __init__(
        self,
        session_id: str,
        block_size: int = 64,
        quant: str = "int8",
        vram_headroom: float = 0.15,
        max_cpu_ratio: float = 0.60,
    ):
        self.session_id = session_id
        self.block_size = block_size
        self.quant = quant
        self.vram_headroom = vram_headroom
        self.max_cpu_ratio = max_cpu_ratio

        self._blocks: Dict[int, KVBlock] = {}   # block_id → KVBlock
        self._next_block_id: int = 0

        self.eviction_count: int = 0
        self.prefetch_count: int = 0
        self.total_tokens_on_cpu: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register_tokens(
        self,
        token_positions: List[int],
        attention_scores: Optional[List[float]] = None,
    ) -> None:
        """
        Register a sequence of token positions as blocks.
        Call this once after the prompt is loaded or after compaction.
        """
        scores = attention_scores or [1.0] * len(token_positions)
        for block_start in range(0, len(token_positions), self.block_size):
            chunk_pos = token_positions[block_start : block_start + self.block_size]
            chunk_scores = scores[block_start : block_start + self.block_size]
            if not chunk_pos:
                break
            block = KVBlock(
                block_id=self._next_block_id,
                session_id=self.session_id,
                layer_count=0,           # filled in on eviction
                block_size=len(chunk_pos),
                token_start=chunk_pos[0],
                token_end=chunk_pos[-1] + 1,
                importance=sum(chunk_scores) / len(chunk_scores),
            )
            self._blocks[self._next_block_id] = block
            self._next_block_id += 1

    def maybe_evict(
        self,
        past_key_values,
        attention_scores: Optional[List[float]] = None,
        vram_used_mib: Optional[float] = None,
        vram_total_mib: Optional[float] = None,
    ) -> bool:
        """
        Decide whether to evict blocks to CPU and execute if needed.

        Returns True if eviction happened.
        """
        if not self._vram_pressure(vram_used_mib, vram_total_mib):
            return False

        # Update importance scores if provided
        if attention_scores and self._blocks:
            self._refresh_importance(attention_scores)

        # Evict coldest blocks up to max_cpu_ratio
        evicted = self._evict_cold_blocks(past_key_values)
        if evicted:
            self.eviction_count += 1
            logger.debug(
                "[%s] Evicted %d blocks to CPU (total_cpu_tokens=%d)",
                self.session_id, evicted, self.total_tokens_on_cpu
            )
        return bool(evicted)

    def maybe_prefetch(
        self,
        past_key_values,
        needed_positions: Optional[List[int]] = None,
    ):
        """
        Bring back any CPU-resident blocks whose tokens are needed.
        Returns (possibly updated) past_key_values.
        """
        if needed_positions is None:
            # Bring back all CPU blocks if no specific positions requested
            cpu_blocks = [b for b in self._blocks.values() if not b.on_gpu]
        else:
            needed_set = set(needed_positions)
            cpu_blocks = [
                b for b in self._blocks.values()
                if not b.on_gpu and any(
                    t in needed_set
                    for t in range(b.token_start, b.token_end)
                )
            ]

        for block in cpu_blocks:
            past_key_values = self._restore_block(past_key_values, block)
            self.prefetch_count += 1

        return past_key_values

    def stats(self) -> dict:
        """Return controller statistics."""
        total_blocks = len(self._blocks)
        gpu_blocks = sum(1 for b in self._blocks.values() if b.on_gpu)
        cpu_blocks = total_blocks - gpu_blocks
        return {
            "session_id": self.session_id,
            "total_blocks": total_blocks,
            "gpu_blocks": gpu_blocks,
            "cpu_blocks": cpu_blocks,
            "total_tokens_on_cpu": self.total_tokens_on_cpu,
            "eviction_count": self.eviction_count,
            "prefetch_count": self.prefetch_count,
            "cpu_ratio": cpu_blocks / max(1, total_blocks),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _vram_pressure(
        self,
        vram_used_mib: Optional[float],
        vram_total_mib: Optional[float],
    ) -> bool:
        """Check if GPU memory pressure exceeds the headroom threshold."""
        try:
            import torch
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / (1024 ** 2)
                reserved = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
                free_ratio = 1.0 - (allocated / reserved)
                return free_ratio < self.vram_headroom
        except ImportError:
            pass

        if vram_used_mib is not None and vram_total_mib is not None:
            free_ratio = 1.0 - (vram_used_mib / vram_total_mib)
            return free_ratio < self.vram_headroom

        return False

    def _refresh_importance(self, attention_scores: List[float]) -> None:
        """Update block importance from fresh attention scores (EMA)."""
        score_len = len(attention_scores)
        for block in self._blocks.values():
            # Map block token range into the score list
            start_idx = max(0, block.token_start)
            end_idx = min(block.token_end, score_len)
            if start_idx >= end_idx:
                continue
            chunk_mean = sum(attention_scores[start_idx:end_idx]) / (end_idx - start_idx)
            # EMA with β = 0.9
            block.importance = 0.9 * block.importance + 0.1 * chunk_mean

    def _evict_cold_blocks(self, past_key_values) -> int:
        """Evict blocks with lowest importance to CPU. Returns count evicted."""
        gpu_blocks = [b for b in self._blocks.values() if b.on_gpu]
        if not gpu_blocks:
            return 0

        total_tokens = sum(b.block_size for b in self._blocks.values())
        max_cpu_tokens = int(total_tokens * self.max_cpu_ratio)
        already_cpu = self.total_tokens_on_cpu

        # Sort by importance ASC (coldest first)
        candidates = sorted(gpu_blocks, key=lambda b: b.importance)
        evicted = 0
        for block in candidates:
            if already_cpu + block.block_size > max_cpu_tokens:
                break
            success = self._evict_block(past_key_values, block)
            if success:
                already_cpu += block.block_size
                self.total_tokens_on_cpu += block.block_size
                evicted += 1

        return evicted

    def _evict_block(self, past_key_values, block: KVBlock) -> bool:
        """Move one block's KV tensors from GPU to CPU (quantised)."""
        try:
            import torch
            if past_key_values is None:
                return False

            n_layers = len(past_key_values)
            block.layer_count = n_layers
            block.cpu_keys = []
            block.cpu_vals = []
            block.cpu_k_scales = []
            block.cpu_k_zp = []
            block.cpu_v_scales = []
            block.cpu_v_zp = []

            start = block.token_start
            end = block.token_end

            for layer_kv in past_key_values:
                k, v = layer_kv[0], layer_kv[1]
                # k shape: (batch, heads, seq_len, head_dim)
                k_block = k[:, :, start:end, :].cpu().contiguous()
                v_block = v[:, :, start:end, :].cpu().contiguous()

                if self.quant == "int8":
                    qk, sk, zk = _quantise_int8(k_block)
                    qv, sv, zv = _quantise_int8(v_block)
                else:
                    qk, sk, zk = k_block, 1.0, 0
                    qv, sv, zv = v_block, 1.0, 0

                block.cpu_keys.append(qk)
                block.cpu_vals.append(qv)
                block.cpu_k_scales.append(sk)
                block.cpu_k_zp.append(zk)
                block.cpu_v_scales.append(sv)
                block.cpu_v_zp.append(zv)

            block.on_gpu = False
            block.last_accessed = time.monotonic()
            logger.debug(
                "[%s] Evicted block %d (tokens %d-%d) to CPU",
                self.session_id, block.block_id, start, end
            )
            return True

        except Exception as e:
            logger.warning("Eviction of block %d failed: %s", block.block_id, e)
            return False

    def _restore_block(self, past_key_values, block: KVBlock):
        """Bring a CPU block back to GPU (de-quantise), returning updated pkv."""
        try:
            import torch
            if past_key_values is None or not block.cpu_keys:
                return past_key_values

            device = past_key_values[0][0].device
            dtype = past_key_values[0][0].dtype

            new_pkv = []
            for layer_idx, layer_kv in enumerate(past_key_values):
                k, v = layer_kv[0], layer_kv[1]
                qk = block.cpu_keys[layer_idx]
                qv = block.cpu_vals[layer_idx]

                if self.quant == "int8":
                    k_block = _dequantise_int8(
                        qk, block.cpu_k_scales[layer_idx],
                        block.cpu_k_zp[layer_idx], dtype
                    ).to(device)
                    v_block = _dequantise_int8(
                        qv, block.cpu_v_scales[layer_idx],
                        block.cpu_v_zp[layer_idx], dtype
                    ).to(device)
                else:
                    k_block = qk.to(device=device, dtype=dtype)
                    v_block = qv.to(device=device, dtype=dtype)

                # Splice restored block back at its original position
                start, end = block.token_start, block.token_end
                k_new = torch.cat([k[:, :, :start, :], k_block, k[:, :, end:, :]], dim=2)
                v_new = torch.cat([v[:, :, :start, :], v_block, v[:, :, end:, :]], dim=2)
                new_pkv.append((k_new, v_new) + layer_kv[2:])

            block.on_gpu = True
            block.last_accessed = time.monotonic()
            self.total_tokens_on_cpu -= block.block_size

            # Free CPU memory
            block.cpu_keys = None
            block.cpu_vals = None
            block.cpu_k_scales = None
            block.cpu_k_zp = None
            block.cpu_v_scales = None
            block.cpu_v_zp = None

            logger.debug(
                "[%s] Restored block %d (tokens %d-%d) to GPU",
                self.session_id, block.block_id, block.token_start, block.token_end
            )
            return tuple(new_pkv)

        except Exception as e:
            logger.warning("Prefetch of block %d failed: %s", block.block_id, e)
            return past_key_values


# ---------------------------------------------------------------------------
# Capacity estimator
# ---------------------------------------------------------------------------

def estimate_max_context(
    model_hidden_dim: int,
    n_layers: int,
    n_heads: int,
    head_dim: int,
    vram_total_mib: float,
    kv_quant: str = "int8",
    cpu_offload_ratio: float = 0.0,
    vram_model_mib: float = 0.0,
) -> dict:
    """
    Estimate maximum achievable context length given hardware constraints.

    Parameters
    ----------
    model_hidden_dim : int
        Hidden size of the model.
    n_layers : int
        Number of transformer layers.
    n_heads : int
        Number of attention heads.
    head_dim : int
        Dimension per head (hidden_dim // n_heads typically).
    vram_total_mib : float
        Total GPU VRAM in MiB.
    kv_quant : str
        "fp16" (2 bytes/element) | "int8" (1 byte) | "int4" (0.5 bytes).
    cpu_offload_ratio : float
        Fraction of KV cache allowed on CPU (0.0 = GPU-only).
    vram_model_mib : float
        Estimated VRAM consumed by model weights.

    Returns
    -------
    dict with keys: max_context_tokens, kv_bytes_per_token, vram_available_mib,
    effective_capacity_x (multiple of baseline 4096 context).
    """
    bytes_per_elem = {"fp16": 2.0, "int8": 1.0, "int4": 0.5}.get(kv_quant, 2.0)
    # K + V, all layers
    kv_bytes_per_token = 2 * n_layers * n_heads * head_dim * bytes_per_elem

    vram_available_mib = max(0.0, vram_total_mib - vram_model_mib) * (1 - 0.05)  # 5% OS overhead
    vram_available_bytes = vram_available_mib * 1024 * 1024

    # GPU capacity
    gpu_tokens = vram_available_bytes / kv_bytes_per_token

    # With CPU offload
    total_tokens = gpu_tokens / max(0.01, 1.0 - cpu_offload_ratio)
    max_context = int(total_tokens)

    baseline = 4096
    capacity_x = max_context / baseline

    return {
        "max_context_tokens": max_context,
        "kv_bytes_per_token": kv_bytes_per_token,
        "vram_available_mib": round(vram_available_mib, 1),
        "effective_capacity_x": round(capacity_x, 1),
        "kv_quant": kv_quant,
        "cpu_offload_ratio": cpu_offload_ratio,
    }
