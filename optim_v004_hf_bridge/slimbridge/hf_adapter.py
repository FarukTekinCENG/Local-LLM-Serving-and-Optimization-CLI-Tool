from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .core import BridgeConfig, BridgeSession


@dataclass
class HFBridgeConfig(BridgeConfig):
    use_cache_position: bool = True


class HFSessionBridge:
    """Native metadata bridge for HuggingFace decode loops.

    This does not replace model execution. It centralizes session metadata and
    compaction decisions in the native core, and returns active indices so the
    caller can physically compact `past_key_values` with `torch.index_select`.
    """

    def __init__(self, config: HFBridgeConfig, session_id: int, prompt_len: int, library_path: str | None = None):
        self.config = config
        self.session = BridgeSession(config, session_id, prompt_len, library_path)

    def next_position_id(self) -> int:
        return self.session.summary()["absolute_position_cursor"]

    def append_decode_token(self) -> dict:
        self.session.append_token()
        return self.session.maybe_compact()

    def update_token_importance(self, scores: list[float], beta: float = 0.9) -> None:
        self.session.update_token_importance(scores, beta)

    def maybe_collect_active_indices(self, compaction_event: dict) -> Optional[list[int]]:
        if compaction_event["new_len"] == 0 or compaction_event["old_len"] == 0:
            return None
        if compaction_event["new_len"] == compaction_event["old_len"]:
            return None
        return self.session.active_indices()

    def summary(self) -> dict[str, Any]:
        return self.session.summary()

    def close(self) -> None:
        self.session.close()
