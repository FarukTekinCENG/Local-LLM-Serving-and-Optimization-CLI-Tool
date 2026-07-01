"""
SlimServe Engine Configuration
================================
All tunable parameters in one place, with GPU-optimised defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Optional

from .gguf_modes import OPTIM_GGUF_CORE_PYTHON, validate_gguf_engine_mode


@dataclass
class EngineConfig:
    """
    Unified configuration for the SlimServe inference engine.

    Optimised defaults target GPU inference with maximum throughput
    and minimum VRAM consumption.

    Parameters
    ----------
    model_path : str
        HF model id, local directory path, or GGUF file path.
    backend : str
        "hf" | "gguf" | "llama_server" | "auto". Auto-detected from model_path if "auto".
    gguf_engine_mode : str
        GGUF execution mode. `optim_gguf_core_python` preserves the current
        Python-orchestrated `llama-server` integration. `optim_gguf_core_cpp`
        is reserved for the native GGUF backend feature track.
    device : str
        "cuda" | "cpu" | "mps". Default: "cuda".
    n_gpu_layers : int
        GGUF only: number of transformer layers to offload to GPU.
        -1 = all layers (recommended for full GPU inference).
    require_gpu : bool
        If True, adapters must fail instead of silently falling back to CPU.
    context_window : int
        Maximum context length in tokens.
    max_sessions : int
        Maximum concurrent sessions to keep resident.

    KV Compaction (Attention-Mass algorithm, context.txt §1)
    ---------------------------------------------------------
    kv_compaction_enabled : bool
        Enable attention-mass based KV cache compaction.
    kv_compaction_threshold : float
        Fraction of KV slots that must be dead before compaction fires.
        Lower = more aggressive. Default: 0.30 (30% dead).
    kv_compaction_interval : int
        Run compaction every N decode steps. Default: 8.
    kv_recent_window : int
        Always keep last N tokens (never compact). Default: 256.
    kv_prefix_protect : int
        Always keep first N tokens (system prompt). Default: 128.
    kv_max_dead_ratio : float
        Maximum fraction of tokens to drop in one compaction round.

    Layer Skipping (Residual-Stability algorithm, context.txt §2)
    -------------------------------------------------------------
    layer_skip_enabled : bool
        Enable residual-stability based predictive layer skipping.
    layer_skip_epsilon : float
        Residual ratio threshold below which a layer may be skipped.
        r_l = ||F(H_in)|| / ||H_in|| < epsilon → skip candidate.
    layer_skip_variance_nu : float
        Maximum allowed residual variance for a skip-eligible layer.
    layer_skip_min_stable : int
        Minimum consecutive stable steps before skipping is allowed.
    layer_skip_refresh_interval : int
        Force-run a layer every N steps to refresh statistics.
    layer_skip_max_ratio : float
        Maximum fraction of layers that can be skipped per step.

    Accelerators
    ------------
    flash_attention : bool
        Use Flash Attention 2 (HF) or flash_attn (llama.cpp).
    kv_quantization : str
        KV cache precision: "f16" | "q8_0" | "q4_0".
        GGUF only (llama.cpp applies this to KV cache, not weights).
    num_threads : int
        CPU thread count for GGUF. -1 = auto (half of CPU cores).
    """

    # ── Core ──────────────────────────────────────────────────────────
    model_path: str = ""
    backend: str = "auto"           # "hf" | "gguf" | "llama_server" | "auto"
    gguf_engine_mode: str = OPTIM_GGUF_CORE_PYTHON
    device: str = "cuda"
    n_gpu_layers: int = -1          # GGUF: -1 = all layers on GPU
    require_gpu: bool = True

    # ── Context ───────────────────────────────────────────────────────
    context_window: int = 8192
    max_sessions: int = 16

    # ── KV Compaction ─────────────────────────────────────────────────
    kv_compaction_enabled: bool = True
    kv_compaction_threshold: float = 0.30
    kv_compaction_interval: int = 8
    kv_recent_window: int = 256
    kv_prefix_protect: int = 128
    kv_max_dead_ratio: float = 0.30
    kv_lambda_coef: float = 0.5     # dynamic threshold: mean - lambda*std
    kv_ema_beta: float = 0.9        # EMA decay for attention scores
    kv_min_context_len: int = 1024  # minimum seq len before compaction may run

    # ── Layer Skipping ────────────────────────────────────────────────
    layer_skip_enabled: bool = True
    layer_skip_epsilon: float = 0.008       # residual ratio threshold
    layer_skip_variance_nu: float = 0.0001  # variance threshold
    layer_skip_min_stable: int = 3          # consecutive steps required
    layer_skip_refresh_interval: int = 16   # force refresh every N steps
    layer_skip_max_ratio: float = 0.20      # max fraction skipped per step
    layer_skip_ema_gamma: float = 0.9       # EMA decay for residual stats

    # ── Hardware accelerators ─────────────────────────────────────────
    flash_attention: bool = True
    kv_quantization: str = "q8_0"   # "f16" | "q8_0" | "q4_0"
    hf_quantization: str = "none"    # "none" | "bnb-4bit" | "bnb-8bit" | "prequantized"
    hf_device_map: str = "auto"      # "auto" = CPU offload allowed, "gpu" = force all CUDA
    hf_gpu_memory_mib: int = 0        # 0 = derive from currently free CUDA memory
    hf_cpu_memory_mib: int = 0        # 0 = let Transformers/Accelerate decide
    hf_gpu_memory_margin_mib: int = 768
    hf_offload_folder: str = ""
    num_threads: int = -1            # -1 = auto

    # llama-server CUDA backend path. This is used when Python bindings are
    # CPU-only but a GPU llama.cpp server binary is available locally.
    llama_server_path: str = ""
    cuda_vendor_path: str = ""
    server_host: str = "127.0.0.1"
    server_port: int = 18161
    server_model_alias: str = ""
    server_api_key: str = ""
    server_batch_size: int = 2048
    server_ubatch_size: int = 512
    server_fit: bool = True
    server_fit_target_mib: int = 384
    server_fit_min_context: int = 4096
    server_context_shift: bool = True
    server_cache_prompt: bool = True
    server_cache_reuse: int = 256
    server_cache_ram_mib: int = 8192
    server_kv_unified: bool = True
    server_cache_idle_slots: bool = True
    server_threads_http: int = -1
    server_slot_prompt_similarity: float = 0.10

    # Native C++ metadata/compaction core. This is active for HuggingFace
    # sessions when the v004 bridge library is built; GGUF/llama-server cannot
    # expose real KV tensors without a deeper llama.cpp backend patch.
    native_core_enabled: bool = True
    native_core_required: bool = False
    native_core_library_path: str = ""
    native_anchor_stride: int = 128
    native_importance_from_attention: bool = False

    # ── Misc ──────────────────────────────────────────────────────────
    verbose: bool = False
    seed: int = -1                   # -1 = random

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, d: dict) -> "EngineConfig":
        """Create config from a dictionary (unknown keys are ignored)."""
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(**filtered)

    def __post_init__(self) -> None:
        self.gguf_engine_mode = validate_gguf_engine_mode(self.gguf_engine_mode)

    def to_dict(self) -> dict:
        """Serialise config to a plain dictionary."""
        return asdict(self)

    # ------------------------------------------------------------------
    # Preset factory methods
    # ------------------------------------------------------------------

    @classmethod
    def conservative(cls, model_path: str = "") -> "EngineConfig":
        """
        Conservative preset — minimal quality risk.
        Lower compaction rate, shorter skip window.
        Suitable for code generation, math, exact-match tasks.
        """
        return cls(
            model_path=model_path,
            kv_compaction_enabled=True,
            kv_compaction_interval=16,
            kv_recent_window=512,
            kv_prefix_protect=256,
            kv_max_dead_ratio=0.20,
            kv_lambda_coef=0.7,
            layer_skip_enabled=False,   # disabled for safety
        )

    @classmethod
    def aggressive(cls, model_path: str = "") -> "EngineConfig":
        """
        Aggressive preset — maximum throughput / capacity.
        Higher compaction rate, more layer skipping.
        Suitable for chat, RAG, summarization.
        """
        return cls(
            model_path=model_path,
            context_window=32768,
            max_sessions=32,
            kv_compaction_enabled=True,
            kv_compaction_interval=4,
            kv_recent_window=128,
            kv_prefix_protect=64,
            kv_max_dead_ratio=0.40,
            kv_lambda_coef=0.3,
            layer_skip_enabled=True,
            layer_skip_epsilon=0.012,
            layer_skip_max_ratio=0.25,
        )

    @classmethod
    def long_context(cls, model_path: str = "", context_window: int = 131072) -> "EngineConfig":
        """
        Long-context preset — optimised for 32k–400k token workloads.
        KV compaction is critical here.
        """
        return cls(
            model_path=model_path,
            context_window=context_window,
            max_sessions=8,
            kv_compaction_enabled=True,
            kv_compaction_interval=8,
            kv_recent_window=512,
            kv_prefix_protect=256,
            kv_max_dead_ratio=0.35,
            kv_lambda_coef=0.4,
            layer_skip_enabled=True,
            flash_attention=True,
            kv_quantization="q8_0",
        )
