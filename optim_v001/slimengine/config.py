from dataclasses import dataclass


@dataclass
class SlimServeConfig:
    """Conservative defaults for long-context resident-capacity tests."""

    min_context_len: int = 4096
    prefix_protect: int = 256
    recent_window: int = 512
    anchor_stride: int = 128
    compaction_interval: int = 8
    compaction_threshold: float = 0.30
    max_dead_per_round: float = 0.05
    max_total_dead: float = 0.35
    max_new_tokens: int = 128
    use_cache_position: bool = True
    dtype: str = "auto"
    trust_remote_code: bool = False
    verbose: bool = False

    def validate(self) -> None:
        if self.min_context_len < 1:
            raise ValueError("min_context_len must be positive")
        if self.prefix_protect < 0 or self.recent_window < 0:
            raise ValueError("prefix_protect/recent_window must be non-negative")
        if self.anchor_stride < 1:
            raise ValueError("anchor_stride must be positive")
        for name in ("compaction_threshold", "max_dead_per_round", "max_total_dead"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
