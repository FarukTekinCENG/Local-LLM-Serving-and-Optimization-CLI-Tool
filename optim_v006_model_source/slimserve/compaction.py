"""
Attention-Mass Aware KV Compaction
====================================
Implements the algorithm described in context.txt §1:

    "Attention-Mass Aware KV Compaction"

Algorithm summary:
1. Track exponential moving average (EMA) of attention weights per token:
       m_i(t) = beta * m_i(t-1) + (1-beta) * s_i(t)
2. Compute dynamic threshold:
       tau = mean(m_i) - lambda * std(m_i)
3. Protected zones: recent window, prefix tokens, special token classes
4. Drop/merge low-mass tokens — keeping representative KV slots

This module is backend-agnostic (works with HF past_key_values or GGUF).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, NamedTuple, Optional, Tuple

logger = logging.getLogger("slimserve.compaction")

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Compaction plan (returned by policy)
# ---------------------------------------------------------------------------

class CompactionPlan(NamedTuple):
    """
    Result of a compaction policy decision.

    Attributes
    ----------
    should_compact : bool
        Whether compaction should be applied this step.
    active_indices : List[int]
        Sorted list of KV slot indices to retain.
    dropped_indices : List[int]
        KV slot indices to evict.
    active_ratio : float
        Fraction of tokens remaining after compaction.
    """
    should_compact: bool
    active_indices: List[int]
    dropped_indices: List[int]
    active_ratio: float


# ---------------------------------------------------------------------------
# Attention-mass EMA tracker
# ---------------------------------------------------------------------------

class AttentionMassTracker:
    """
    Maintains per-token exponential moving average (EMA) of attention mass.

    Each token's EMA score represents how much cumulative attention it has
    received across all layers and heads over the last several decode steps.
    Low-EMA tokens are candidates for compaction.

    Parameters
    ----------
    beta : float
        EMA decay factor. Higher = slower update (more history).
        Typical: 0.9.
    """

    def __init__(self, beta: float = 0.9):
        self.beta = beta
        self._ema: Optional["torch.Tensor"] = None  # shape (seq_len,)

    def update(self, attention_scores: "torch.Tensor") -> "torch.Tensor":
        """
        Update EMA with new per-token attention scores.

        Parameters
        ----------
        attention_scores : torch.Tensor, shape (seq_len,)
            Sum of attention weights received by each past token,
            averaged across all layers and heads.

        Returns
        -------
        torch.Tensor
            Current EMA scores, shape (seq_len,).
        """
        scores = attention_scores.float().cpu()
        current_len = scores.shape[0]

        if self._ema is None or self._ema.shape[0] != current_len:
            self._ema = scores
        else:
            self._ema = self.beta * self._ema + (1.0 - self.beta) * scores

        return self._ema

    def get_scores(self) -> Optional["torch.Tensor"]:
        """Return current EMA scores, or None if not yet initialised."""
        return self._ema

    def reset(self) -> None:
        """Clear state for a new session."""
        self._ema = None

    def resize(self, active_indices: List[int]) -> None:
        """
        Update internal state after compaction (remove dropped tokens).
        """
        if self._ema is not None and len(active_indices) < self._ema.shape[0]:
            idx = torch.tensor(active_indices, dtype=torch.long)
            self._ema = self._ema[idx]


# ---------------------------------------------------------------------------
# Compaction policy
# ---------------------------------------------------------------------------

class CompactionPolicy:
    """
    Decides which KV slots to retain at each compaction step.

    Implements the dynamic threshold algorithm from context.txt §1.2:
        tau = mean(m_i) - lambda_coef * std(m_i)

    Protected zones (never compacted):
    - First `prefix_protect` tokens (system prompt)
    - Last `recent_window` tokens (active context)
    - Special tokens (if token_ids provided)

    Parameters
    ----------
    config : EngineConfig
        Engine configuration (reads kv_* parameters).
    """

    def __init__(self, config):
        self.config = config

    def get_compaction_plan(
        self,
        seq_len: int,
        attention_ema: "torch.Tensor",
        recent_window: int = 256,
        prefix_protect: int = 128,
        lambda_coef: float = 0.5,
        max_dead_ratio: float = 0.30,
        protected_indices: Optional[List[int]] = None,
    ) -> CompactionPlan:
        """
        Compute which tokens to retain and which to evict.

        Parameters
        ----------
        seq_len : int
            Current number of tokens in the KV cache.
        attention_ema : torch.Tensor, shape (seq_len,)
            EMA attention mass per token.
        recent_window : int
            Always keep the last N tokens.
        prefix_protect : int
            Always keep the first N tokens.
        lambda_coef : float
            Threshold aggressiveness: tau = mean - lambda_coef * std.
        max_dead_ratio : float
            Cap on fraction of tokens that can be evicted at once.
        protected_indices : List[int] | None
            Additional token positions to always protect.

        Returns
        -------
        CompactionPlan
        """
        if not HAS_TORCH:
            return CompactionPlan(False, list(range(seq_len)), [], 1.0)

        n = seq_len
        if n < (recent_window + prefix_protect + 64):
            # Not enough tokens to compact safely
            return CompactionPlan(False, list(range(n)), [], 1.0)

        scores = attention_ema.float()
        if scores.shape[0] != n:
            # Mismatch — skip this round
            return CompactionPlan(False, list(range(n)), [], 1.0)

        # ── Build protected set ──────────────────────────────────────
        protected = set()
        # Prefix tokens
        protected.update(range(min(prefix_protect, n)))
        # Recent window
        protected.update(range(max(0, n - recent_window), n))
        # Extra protected indices
        if protected_indices:
            protected.update(protected_indices)

        # ── Candidates (not in protected zone) ──────────────────────
        candidates = [i for i in range(n) if i not in protected]
        if not candidates:
            return CompactionPlan(False, list(range(n)), [], 1.0)

        candidate_scores = scores[candidates]

        # ── Dynamic threshold ────────────────────────────────────────
        mu = candidate_scores.mean().item()
        sigma = candidate_scores.std().item()
        tau = mu - lambda_coef * sigma

        # ── Find low-mass candidates ─────────────────────────────────
        drop_mask = candidate_scores < tau
        drop_candidates = [candidates[i] for i in range(len(candidates)) if drop_mask[i]]

        # ── Apply max_dead_ratio cap ─────────────────────────────────
        max_drop = int(n * max_dead_ratio)
        if len(drop_candidates) > max_drop:
            # Keep the ones with lowest scores (most evictable)
            # Sort by score ascending, take first max_drop
            sorted_by_score = sorted(drop_candidates, key=lambda idx: scores[idx].item())
            drop_candidates = sorted_by_score[:max_drop]

        if len(drop_candidates) == 0:
            return CompactionPlan(False, list(range(n)), [], 1.0)

        drop_set = set(drop_candidates)
        active_indices = sorted([i for i in range(n) if i not in drop_set])
        active_ratio = len(active_indices) / n

        logger.debug(
            "Compaction plan: keep=%d drop=%d ratio=%.3f (tau=%.4f mu=%.4f)",
            len(active_indices), len(drop_candidates), active_ratio, tau, mu
        )

        return CompactionPlan(
            should_compact=True,
            active_indices=active_indices,
            dropped_indices=sorted(drop_candidates),
            active_ratio=active_ratio,
        )


# ---------------------------------------------------------------------------
# KV Merger (weighted average merge)
# ---------------------------------------------------------------------------

class KVMerger:
    """
    Merges low-mass KV slots into representative tokens.

    Instead of hard-deleting dropped tokens, we merge their K/V vectors
    into the nearest surviving (representative) token using a weighted
    average by attention mass. This preserves the first-order representation.

    Mathematical justification (context.txt §1.6):
        K_r' = (alpha_r * K_r + sum_i alpha_i * K_i) / (alpha_r + sum_i alpha_i)
        V_r' = (alpha_r * V_r + sum_i alpha_i * V_i) / (alpha_r + sum_i alpha_i)

    RoPE safety (context.txt §1.5 — Option A):
        Representative token's position is preserved.
        Dropped tokens contribute only in K/V space, not positionally.
    """

    @staticmethod
    def find_representative(
        dropped_idx: int,
        active_indices: List[int],
        key_vectors: Optional["torch.Tensor"] = None,
    ) -> int:
        """
        Find the best representative token for a dropped token.

        Uses positional proximity (nearest surviving token) as the primary
        criterion. Cosine similarity in K-space can be added if key_vectors
        are provided, but positional proximity is sufficient and cheaper.

        Parameters
        ----------
        dropped_idx : int
            Index of the token to merge.
        active_indices : List[int]
            Sorted list of active (surviving) token indices.
        key_vectors : torch.Tensor | None
            K vectors for cosine similarity scoring (optional).

        Returns
        -------
        int
            Index (in the ORIGINAL seq) of the representative token.
        """
        if not active_indices:
            return 0

        # Nearest active token by position
        nearest = min(active_indices, key=lambda a: abs(a - dropped_idx))

        if key_vectors is None:
            return nearest

        # Optionally refine with cosine similarity (top-5 candidates)
        dists = [(abs(a - dropped_idx), a) for a in active_indices]
        dists.sort()
        top_candidates = [a for _, a in dists[:5]]

        try:
            k_drop = key_vectors[dropped_idx].float()
            k_drop_norm = k_drop / (k_drop.norm() + 1e-8)
            best, best_score = nearest, -1.0
            for cand in top_candidates:
                k_c = key_vectors[cand].float()
                k_c_norm = k_c / (k_c.norm() + 1e-8)
                score = (k_drop_norm * k_c_norm).sum().item()
                if score > best_score:
                    best_score = score
                    best = cand
            return best
        except Exception:
            return nearest

    @staticmethod
    def merge_into_representative(
        past_key_values: any,
        dropped_indices: List[int],
        active_indices: List[int],
        attention_weights: "torch.Tensor",
    ) -> any:
        """
        Merge dropped token KV vectors into representative tokens.

        This is the 'soft' compaction variant: information is transferred
        before tokens are physically removed, preserving more context.

        Parameters
        ----------
        past_key_values : HF past_key_values (DynamicCache or tuple)
        dropped_indices : list of token positions to merge away
        active_indices : list of token positions to keep
        attention_weights : (seq_len,) tensor of attention mass scores

        Returns
        -------
        Modified past_key_values with merged KV slots.
        """
        if not HAS_TORCH or not dropped_indices:
            return past_key_values

        try:
            weights = attention_weights.float().cpu()

            def _merge_layer(k_layer, v_layer):
                """Merge dropped tokens into representatives for one layer."""
                # k_layer shape: (batch, heads, seq, head_dim)
                # Work on a clone to avoid in-place issues
                k = k_layer.clone()
                v = v_layer.clone()

                for drop_idx in dropped_indices:
                    if drop_idx >= k.shape[2]:
                        continue
                    rep_idx = KVMerger.find_representative(drop_idx, active_indices)
                    if rep_idx >= k.shape[2]:
                        continue

                    alpha_drop = weights[drop_idx].item()
                    alpha_rep = weights[rep_idx].item() if rep_idx < len(weights) else 1.0
                    total = alpha_rep + alpha_drop + 1e-8

                    # Weighted average merge
                    k[:, :, rep_idx, :] = (
                        alpha_rep * k[:, :, rep_idx, :] + alpha_drop * k[:, :, drop_idx, :]
                    ) / total
                    v[:, :, rep_idx, :] = (
                        alpha_rep * v[:, :, rep_idx, :] + alpha_drop * v[:, :, drop_idx, :]
                    ) / total

                return k, v

            if hasattr(past_key_values, "key_cache"):
                # DynamicCache
                for layer_idx in range(len(past_key_values.key_cache)):
                    k_l = past_key_values.key_cache[layer_idx]
                    v_l = past_key_values.value_cache[layer_idx]
                    if k_l is not None:
                        k_m, v_m = _merge_layer(k_l, v_l)
                        past_key_values.key_cache[layer_idx] = k_m
                        past_key_values.value_cache[layer_idx] = v_m
            else:
                # Tuple format
                new_pkv = []
                for k_l, v_l in past_key_values:
                    if k_l is not None:
                        k_m, v_m = _merge_layer(k_l, v_l)
                        new_pkv.append((k_m, v_m))
                    else:
                        new_pkv.append((k_l, v_l))
                past_key_values = tuple(new_pkv)

        except Exception as e:
            logger.debug("KV merge failed (non-fatal): %s", e)

        return past_key_values
