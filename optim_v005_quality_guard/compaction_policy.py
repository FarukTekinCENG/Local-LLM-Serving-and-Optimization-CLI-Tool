"""
Pure Python KV Compaction Policy for Quality Guard evaluation.
Does not require C++ binary/compilation.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

logger = logging.getLogger("quality_guard.compaction")

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class CompactionPolicy:
    """
    Simulates the Attention-Mass KV compaction logic inside the quality evaluator.
    """

    def __init__(self, beta: float = 0.9):
        self.beta = beta
        self.ema_scores = None

    def select_active_indices(
        self,
        session_len: int,
        attention_scores: "torch.Tensor",
        recent_window: int = 128,
        prefix_protect: int = 64,
        max_dead_ratio: float = 0.30,
        lambda_coef: float = 0.5
    ) -> Tuple[List[int], List[int]]:
        """
        Identify active (to keep) and dropped index lists.

        Parameters
        ----------
        session_len : int
            Current context sequence length.
        attention_scores : torch.Tensor, shape (seq_len,)
            Latest attention weights averaged over heads and layers.
        recent_window : int
            Number of recent tokens to protect.
        prefix_protect : int
            Number of initial prompt/system tokens to protect.
        max_dead_ratio : float
            Maximum fraction of the sequence allowed to be dropped.
        lambda_coef : float
            Threshold coefficient (tau = mean - lambda * std).

        Returns
        -------
        active_indices : list of int
        dropped_indices : list of int
        """
        if not HAS_TORCH:
            return list(range(session_len)), []

        n = session_len
        if n <= (recent_window + prefix_protect):
            return list(range(n)), []

        # Convert attention scores to cpu float
        scores = attention_scores.float().cpu()

        # Update EMA
        if self.ema_scores is None or self.ema_scores.shape[0] != n:
            self.ema_scores = scores
        else:
            self.ema_scores = self.beta * self.ema_scores + (1.0 - self.beta) * scores

        # Protected positions
        protected = set()
        protected.update(range(min(prefix_protect, n)))
        protected.update(range(max(0, n - recent_window), n))

        # Filter candidates
        candidates = [i for i in range(n) if i not in protected]
        if not candidates:
            return list(range(n)), []

        candidate_scores = self.ema_scores[candidates]
        mu = candidate_scores.mean().item()
        sigma = candidate_scores.std().item()
        tau = mu - lambda_coef * sigma

        # Find dropouts
        drop_mask = candidate_scores < tau
        drop_candidates = [candidates[i] for i in range(len(candidates)) if drop_mask[i]]

        # Limit drop count
        max_drops = int(n * max_dead_ratio)
        if len(drop_candidates) > max_drops:
            sorted_by_score = sorted(drop_candidates, key=lambda idx: self.ema_scores[idx].item())
            drop_candidates = sorted_by_score[:max_drops]

        drop_set = set(drop_candidates)
        active_indices = sorted([i for i in range(n) if i not in drop_set])

        # Resize EMA to match active ones
        active_idx_tensor = torch.tensor(active_indices, dtype=torch.long)
        self.ema_scores = self.ema_scores[active_idx_tensor]

        return active_indices, sorted(drop_candidates)
