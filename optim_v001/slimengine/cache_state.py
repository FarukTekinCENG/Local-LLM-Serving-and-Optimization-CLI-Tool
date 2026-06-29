from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "SlimServe runtime requires torch. Run ./optim_v001/scripts/auto_install.sh "
            "or install dependencies from optim_v001/requirements.txt."
        ) from exc
    return torch


def _kv_seq_dim(tensor: Any) -> int:
    # HuggingFace decoder-only tuple caches are normally [batch, heads, seq, dim].
    if len(tensor.shape) < 3:
        raise ValueError(f"KV tensor shape is too small: {tuple(tensor.shape)}")
    return -2


def _index_select_kv_tensor(tensor: Any, active_indices: Any) -> Any:
    torch = _require_torch()
    if not torch.is_tensor(tensor):
        return tensor
    return torch.index_select(tensor, dim=_kv_seq_dim(tensor), index=active_indices)


def index_select_past_key_values(past_key_values: Any, active_indices: Any) -> Any:
    """Physically compact common HuggingFace tuple/list KV-cache layouts."""

    if hasattr(past_key_values, "to_legacy_cache"):
        # DynamicCache can be converted by callers before using v001. Keeping this
        # explicit avoids silently corrupting model-specific cache implementations.
        raise TypeError("DynamicCache objects are not compacted directly in v001; use tuple caches.")

    if isinstance(past_key_values, tuple):
        compacted_layers = []
        for layer in past_key_values:
            if isinstance(layer, tuple):
                compacted_layers.append(tuple(_index_select_kv_tensor(x, active_indices) for x in layer))
            else:
                compacted_layers.append(_index_select_kv_tensor(layer, active_indices))
        return tuple(compacted_layers)

    if isinstance(past_key_values, list):
        return [index_select_past_key_values(x, active_indices) for x in past_key_values]

    raise TypeError(f"Unsupported past_key_values type for v001: {type(past_key_values)!r}")


@dataclass
class CacheState:
    """Session-local KV metadata.

    Invariant: active_position_ids stores original absolute positions for cached
    tokens. The next decode position comes from absolute_position_cursor, not from
    the compacted cache length.
    """

    device: Any
    past_key_values: Any = None
    prompt_len: int = 0
    seq_len: int = 0
    absolute_position_cursor: int = 0
    active_position_ids: Any = None
    dead_mask: Any = None
    protected_mask: Any = None
    compactions: list[Dict[str, float]] = field(default_factory=list)

    def init_from_prefill(self, past_key_values: Any, prompt_len: int, protected_mask: Optional[Any] = None) -> None:
        torch = _require_torch()
        self.past_key_values = past_key_values
        self.prompt_len = int(prompt_len)
        self.seq_len = int(prompt_len)
        self.absolute_position_cursor = int(prompt_len)
        self.active_position_ids = torch.arange(prompt_len, dtype=torch.long, device=self.device)
        self.dead_mask = torch.zeros(prompt_len, dtype=torch.bool, device=self.device)
        if protected_mask is None:
            protected_mask = torch.zeros(prompt_len, dtype=torch.bool, device=self.device)
        self.protected_mask = protected_mask.to(device=self.device, dtype=torch.bool)

    def append_generated_token(self, new_past_key_values: Any, token_position: int) -> None:
        torch = _require_torch()
        self.past_key_values = new_past_key_values
        pos = torch.tensor([int(token_position)], dtype=torch.long, device=self.device)
        self.active_position_ids = torch.cat([self.active_position_ids, pos], dim=0)
        self.dead_mask = torch.cat(
            [self.dead_mask, torch.zeros(1, dtype=torch.bool, device=self.device)], dim=0
        )
        self.protected_mask = torch.cat(
            [self.protected_mask, torch.zeros(1, dtype=torch.bool, device=self.device)], dim=0
        )
        self.seq_len += 1
        self.absolute_position_cursor = int(token_position) + 1

    def compact(self, active_indices: Any) -> Dict[str, float]:
        torch = _require_torch()
        old_len = int(self.seq_len)
        if old_len == 0:
            return {"old_len": 0, "new_len": 0, "active_kv_ratio": 1.0, "dropped": 0}

        active_indices = active_indices.to(device=self.device, dtype=torch.long)
        self.past_key_values = index_select_past_key_values(self.past_key_values, active_indices)
        self.active_position_ids = torch.index_select(self.active_position_ids, 0, active_indices)
        self.protected_mask = torch.index_select(self.protected_mask, 0, active_indices)
        self.dead_mask = torch.zeros(active_indices.numel(), dtype=torch.bool, device=self.device)
        self.seq_len = int(active_indices.numel())

        event = {
            "old_len": old_len,
            "new_len": self.seq_len,
            "active_kv_ratio": float(self.seq_len / old_len),
            "dropped": int(old_len - self.seq_len),
        }
        self.compactions.append(event)
        return event

    def active_indices(self) -> Any:
        torch = _require_torch()
        return torch.where(~self.dead_mask)[0]

    def mark_dead(self, indices: Iterable[int]) -> int:
        torch = _require_torch()
        idx_list = [int(i) for i in indices]
        if not idx_list:
            return 0
        idx = torch.tensor(idx_list, dtype=torch.long, device=self.device)
        before = int(self.dead_mask.sum().item())
        self.dead_mask[idx] = True
        self.dead_mask[self.protected_mask] = False
        return int(self.dead_mask.sum().item()) - before
