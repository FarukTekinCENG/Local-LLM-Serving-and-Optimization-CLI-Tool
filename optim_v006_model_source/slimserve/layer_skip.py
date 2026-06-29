"""
Residual-Stability Based Predictive Layer Skipping
Based on: context.txt Section 2

Key insight: Decision is made BEFORE running the layer using historical stats.
If residual ratio r_l = ||F(H_in)|| / ||H_in|| has been low and stable
for M consecutive steps, skip the layer next step.
"""

from __future__ import annotations

import logging
from typing import Dict, Any, Optional

logger = logging.getLogger("slimserve.layer_skip")

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class LayerSkipController:
    """
    Tracks residual statistics per layer during generation and determines
    if specific middle layers can be skipped in subsequent steps.
    """

    def __init__(self, num_layers: int, config: Any):
        self.num_layers = num_layers
        self.config = config
        self.enabled = config.layer_skip_enabled
        self.epsilon = config.layer_skip_epsilon
        self.variance_nu = config.layer_skip_variance_nu
        self.min_stable = config.layer_skip_min_stable
        self.refresh_interval = config.layer_skip_refresh_interval
        self.max_ratio = config.layer_skip_max_ratio
        self.gamma = config.layer_skip_ema_gamma

        self.residual_mean: Dict[int, float] = {}
        self.residual_var: Dict[int, float] = {}
        self.stable_count: Dict[int, int] = {}

        self.reset()

    def reset(self) -> None:
        """Reset tracking state for all layers."""
        for l in range(self.num_layers):
            self.residual_mean[l] = 1.0  # start high to avoid premature skips
            self.residual_var[l] = 1.0
            self.stable_count[l] = 0

    def should_skip(self, layer_idx: int, step: int, skipped_this_step: int) -> bool:
        """
        Predict if a layer can be skipped at the current decoding step.
        """
        if not self.enabled:
            return False

        # Protect first 2 and last 2 layers
        if layer_idx < 2 or layer_idx >= self.num_layers - 2:
            return False

        # Check maximum allowed skipped layers per step
        max_skips = int(self.num_layers * self.max_ratio)
        if skipped_this_step >= max_skips:
            return False

        # Force refresh at intervals
        if step > 0 and step % self.refresh_interval == 0:
            return False

        # Check stability conditions
        mean_low = self.residual_mean[layer_idx] < self.epsilon
        var_low = self.residual_var[layer_idx] < self.variance_nu
        stable = self.stable_count[layer_idx] >= self.min_stable

        if mean_low and var_low and stable:
            logger.debug("Skipping layer %d at step %d", layer_idx, step)
            return True

        return False

    def record_residual(self, layer_idx: int, h_in: "torch.Tensor", h_out: "torch.Tensor") -> None:
        """
        Calculate and record the residual contribution ratio for a layer.
        r_l = ||H_out - H_in||_2 / (||H_in||_2 + 1e-8)
        """
        if not self.enabled or not HAS_TORCH:
            return

        try:
            # We calculate L2 norms across the hidden dimension
            # Shape is assumed to be (batch, seq_len, hidden_dim) or (seq_len, batch, hidden_dim)
            h_in_flat = h_in.detach().float()
            h_out_flat = h_out.detach().float()
            residual = h_out_flat - h_in_flat

            norm_in = torch.norm(h_in_flat, p=2).item()
            norm_res = torch.norm(residual, p=2).item()

            ratio = norm_res / (norm_in + 1e-8)

            # Update EMA statistics
            old_mean = self.residual_mean[layer_idx]
            new_mean = self.gamma * old_mean + (1.0 - self.gamma) * ratio
            self.residual_mean[layer_idx] = new_mean

            # Variance update
            old_var = self.residual_var[layer_idx]
            diff = ratio - new_mean
            new_var = self.gamma * old_var + (1.0 - self.gamma) * (diff ** 2)
            self.residual_var[layer_idx] = new_var

            # Stable count tracking
            if ratio < self.epsilon and new_var < self.variance_nu:
                self.stable_count[layer_idx] += 1
            else:
                self.stable_count[layer_idx] = 0

        except Exception as e:
            logger.debug("Layer skip tracking failed: %s", e)
