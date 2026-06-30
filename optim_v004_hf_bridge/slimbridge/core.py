from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path


class BridgeError(RuntimeError):
    pass


class _CConfig(ctypes.Structure):
    _fields_ = [
        ("min_context_len", ctypes.c_size_t),
        ("prefix_protect", ctypes.c_size_t),
        ("recent_window", ctypes.c_size_t),
        ("anchor_stride", ctypes.c_size_t),
        ("compaction_interval", ctypes.c_size_t),
        ("compaction_threshold", ctypes.c_double),
        ("max_dead_per_round", ctypes.c_double),
        ("max_total_dead", ctypes.c_double),
        ("num_layers", ctypes.c_size_t),
        ("num_kv_heads", ctypes.c_size_t),
        ("head_dim", ctypes.c_size_t),
        ("kv_bytes_per_scalar", ctypes.c_double),
    ]


class _CEvent(ctypes.Structure):
    _fields_ = [
        ("old_len", ctypes.c_size_t),
        ("new_len", ctypes.c_size_t),
        ("dropped", ctypes.c_size_t),
        ("active_kv_ratio", ctypes.c_double),
        ("decode_step", ctypes.c_size_t),
    ]


class _CSummary(ctypes.Structure):
    _fields_ = [
        ("session_id", ctypes.c_size_t),
        ("seq_len", ctypes.c_size_t),
        ("active_tokens", ctypes.c_size_t),
        ("dead_tokens", ctypes.c_size_t),
        ("decode_steps", ctypes.c_size_t),
        ("absolute_position_cursor", ctypes.c_longlong),
        ("compaction_count", ctypes.c_size_t),
        ("kv_megabytes", ctypes.c_double),
    ]


@dataclass
class BridgeConfig:
    min_context_len: int = 4096
    prefix_protect: int = 256
    recent_window: int = 512
    anchor_stride: int = 128
    compaction_interval: int = 8
    compaction_threshold: float = 0.30
    max_dead_per_round: float = 0.05
    max_total_dead: float = 0.35
    num_layers: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    kv_bytes_per_scalar: float = 2.0

    def to_c(self) -> _CConfig:
        return _CConfig(
            self.min_context_len,
            self.prefix_protect,
            self.recent_window,
            self.anchor_stride,
            self.compaction_interval,
            self.compaction_threshold,
            self.max_dead_per_round,
            self.max_total_dead,
            self.num_layers,
            self.num_kv_heads,
            self.head_dim,
            self.kv_bytes_per_scalar,
        )


def _default_library_path() -> Path:
    build_dir = Path(__file__).resolve().parents[1] / "build"
    for name in ("libslimserve_bridge.so", "slimserve_bridge.dll", "libslimserve_bridge.dylib"):
        candidate = build_dir / name
        if candidate.exists():
            return candidate
    raise BridgeError("native bridge library not found; build optim_v004_hf_bridge first")


def load_bridge(path: str | None = None):
    lib = ctypes.CDLL(str(Path(path) if path else _default_library_path()))
    lib.slimserve_default_config.restype = _CConfig
    lib.slimserve_session_create.argtypes = [ctypes.POINTER(_CConfig), ctypes.c_size_t, ctypes.c_size_t]
    lib.slimserve_session_create.restype = ctypes.c_void_p
    lib.slimserve_session_destroy.argtypes = [ctypes.c_void_p]
    lib.slimserve_session_append_token.argtypes = [ctypes.c_void_p]
    lib.slimserve_session_update_token_importance.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.c_double,
    ]
    lib.slimserve_session_maybe_compact.argtypes = [ctypes.c_void_p]
    lib.slimserve_session_maybe_compact.restype = _CEvent
    lib.slimserve_session_collect_active_indices.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
    ]
    lib.slimserve_session_collect_active_indices.restype = ctypes.c_size_t
    lib.slimserve_session_summary.argtypes = [ctypes.c_void_p]
    lib.slimserve_session_summary.restype = _CSummary
    return lib


class BridgeSession:
    def __init__(self, config: BridgeConfig, session_id: int, prompt_len: int, library_path: str | None = None):
        self._lib = load_bridge(library_path)
        self._handle = self._lib.slimserve_session_create(ctypes.byref(config.to_c()), session_id, prompt_len)
        if not self._handle:
            raise BridgeError("failed to create native session")

    def close(self) -> None:
        if self._handle:
            self._lib.slimserve_session_destroy(self._handle)
            self._handle = None

    def append_token(self) -> None:
        self._lib.slimserve_session_append_token(self._handle)

    def update_token_importance(self, scores: list[float], beta: float = 0.9) -> None:
        if not scores:
            return
        buf = (ctypes.c_double * len(scores))(*[float(score) for score in scores])
        self._lib.slimserve_session_update_token_importance(self._handle, buf, len(scores), float(beta))

    def maybe_compact(self) -> dict:
        event = self._lib.slimserve_session_maybe_compact(self._handle)
        return {
            "old_len": int(event.old_len),
            "new_len": int(event.new_len),
            "dropped": int(event.dropped),
            "active_kv_ratio": float(event.active_kv_ratio),
            "decode_step": int(event.decode_step),
        }

    def active_indices(self) -> list[int]:
        summary = self.summary()
        buf = (ctypes.c_size_t * max(1, summary["seq_len"]))()
        count = self._lib.slimserve_session_collect_active_indices(self._handle, buf, len(buf))
        return [int(buf[i]) for i in range(count)]

    def summary(self) -> dict:
        summary = self._lib.slimserve_session_summary(self._handle)
        return {
            "session_id": int(summary.session_id),
            "seq_len": int(summary.seq_len),
            "active_tokens": int(summary.active_tokens),
            "dead_tokens": int(summary.dead_tokens),
            "decode_steps": int(summary.decode_steps),
            "absolute_position_cursor": int(summary.absolute_position_cursor),
            "compaction_count": int(summary.compaction_count),
            "kv_megabytes": float(summary.kv_megabytes),
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
