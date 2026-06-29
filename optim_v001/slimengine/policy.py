from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .config import SlimServeConfig


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("SlimServe policy requires torch at model runtime.") from exc
    return torch


@dataclass
class StructuralKVPolicy:
    """O(n) conservative token retirement policy.

    The policy protects prompt prefix, recent tokens, already selected anchors,
    and any caller-provided protected positions. It retires old middle-context
    tokens first, which is deliberately simple and cheap enough to run inside
    decode loops. Future versions can replace scoring with attention-mass data.
    """

    config: SlimServeConfig

    def build_prompt_protection_mask(self, input_ids, device):
        torch = _require_torch()
        seq_len = int(input_ids.shape[-1])
        mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
        prefix = min(self.config.prefix_protect, seq_len)
        if prefix:
            mask[:prefix] = True
        if self.config.anchor_stride > 0:
            mask[:: self.config.anchor_stride] = True
        return mask

    def select_dead_candidates(self, state) -> List[int]:
        torch = _require_torch()
        cfg = self.config
        n = int(state.seq_len)
        if n < cfg.min_context_len:
            return []

        max_total_dead = int(n * cfg.max_total_dead)
        existing_dead = int(state.dead_mask.sum().item())
        remaining_dead_budget = max(0, max_total_dead - existing_dead)
        round_budget = max(1, int(n * cfg.max_dead_per_round))
        budget = min(round_budget, remaining_dead_budget)
        if budget <= 0:
            return []

        positions = state.active_position_ids
        cursor = int(state.absolute_position_cursor)
        recent_floor = cursor - cfg.recent_window

        protected = state.protected_mask.clone()
        protected |= state.dead_mask
        protected |= positions < cfg.prefix_protect
        protected |= positions >= recent_floor
        if cfg.anchor_stride > 0:
            protected |= (positions % cfg.anchor_stride) == 0

        eligible = torch.where(~protected)[0]
        if eligible.numel() == 0:
            return []

        # Oldest eligible middle tokens are retired first. This keeps the policy
        # deterministic, O(n), and biased toward preserving recent conversational state.
        eligible_positions = positions[eligible]
        order = torch.argsort(eligible_positions, descending=False)
        chosen = eligible[order[:budget]]
        return [int(x) for x in chosen.detach().cpu().tolist()]

    def should_compact(self, state) -> bool:
        if state.seq_len < self.config.min_context_len:
            return False
        dead_ratio = float(state.dead_mask.float().mean().item())
        return dead_ratio >= self.config.compaction_threshold
