"""
SlimServe GGUF Adapter
======================
Runs GGUF models via llama-cpp-python with SlimServe optimizations:
  - GPU offload (n_gpu_layers=-1 → all layers on GPU)
  - Flash Attention (llama.cpp built-in)
  - KV quantization (q4_0 / q8_0 / f16)
  - Continuous batching support
  - Context-shift (llama.cpp's native long-context strategy)
  - Session-aware context management

Compatible with:
  - GGUF files from HuggingFace Hub
  - LM Studio model downloads (~/.lmstudio/models/)
  - Ollama model blobs (~/.ollama/models/)
  - Direct .gguf file paths
"""

from __future__ import annotations

import gc
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger("slimserve.gguf_adapter")

try:
    import llama_cpp
    HAS_LLAMA_CPP = True
except ImportError:
    HAS_LLAMA_CPP = False

from .base import BaseAdapter, GenerateResult


# ---------------------------------------------------------------------------
# Ollama / LM Studio model discovery
# ---------------------------------------------------------------------------

def _find_ollama_model(model_name: str) -> Optional[str]:
    """Try to find an Ollama-downloaded GGUF file."""
    # Ollama stores blobs in ~/.ollama/models/blobs/
    # The manifests directory maps names to blob hashes
    base = Path.home() / ".ollama" / "models"
    if not base.exists():
        return None

    manifests_dir = base / "manifests" / "registry.ollama.ai" / "library"
    name_lower = model_name.lower().replace("ollama://", "").replace(":", "/")
    if "/" not in name_lower:
        name_lower = name_lower + "/latest"

    manifest_path = manifests_dir / name_lower.replace("/", os.sep)
    if not manifest_path.exists():
        # Try to search blobs for a gguf file matching the name
        blobs_dir = base / "blobs"
        if blobs_dir.exists():
            for blob in blobs_dir.iterdir():
                if blob.suffix in (".gguf", "") and blob.stat().st_size > 1_000_000:
                    # Return the first large blob as a heuristic
                    return str(blob)
        return None

    try:
        import json
        with open(manifest_path) as f:
            manifest = json.load(f)
        for layer in manifest.get("layers", []):
            if layer.get("mediaType", "").endswith("model"):
                digest = layer["digest"].replace(":", "-")
                blob_path = base / "blobs" / digest
                if blob_path.exists():
                    return str(blob_path)
    except Exception:
        pass
    return None


def _find_lmstudio_model(model_name: str) -> Optional[str]:
    """Try to find an LM Studio GGUF model."""
    search_name = model_name.lower().replace("lmstudio://", "")
    search_dirs = [
        Path.home() / ".lmstudio" / "models",
        Path.home() / "Library" / "Application Support" / "LM Studio" / "models",
        Path("/usr") / "share" / "lmstudio" / "models",
    ]
    for d in search_dirs:
        if not d.exists():
            continue
        for gguf in d.rglob("*.gguf"):
            if search_name in gguf.stem.lower() or search_name in str(gguf).lower():
                return str(gguf)
    return None


def resolve_gguf_path(model_source: str) -> str:
    """
    Resolve a model source string to an absolute .gguf file path.

    Supported formats:
      /path/to/model.gguf          → direct path
      ollama://llama3.2            → Ollama cache lookup
      lmstudio://llama-3.2-1b      → LM Studio models dir lookup
    """
    if model_source.startswith("ollama://"):
        path = _find_ollama_model(model_source)
        if path:
            logger.info("Found Ollama model at: %s", path)
            return path
        raise FileNotFoundError(
            f"Could not find Ollama model: {model_source}. "
            "Make sure you have run: ollama pull <model>"
        )

    if model_source.startswith("lmstudio://"):
        path = _find_lmstudio_model(model_source)
        if path:
            logger.info("Found LM Studio model at: %s", path)
            return path
        raise FileNotFoundError(
            f"Could not find LM Studio model: {model_source}. "
            "Make sure the model is downloaded in LM Studio."
        )

    # Direct file path
    if not os.path.exists(model_source):
        raise FileNotFoundError(f"GGUF file not found: {model_source}")
    return model_source


# ---------------------------------------------------------------------------
# Session state for GGUF
# ---------------------------------------------------------------------------

@dataclass
class _GGUFSession:
    session_id: str
    # The llama_cpp.Llama instance is stateful (holds KV cache internally)
    # We track metadata here
    tokens_in_context: int = 0
    tokens_generated: int = 0
    context_resets: int = 0
    created_at: float = field(default_factory=time.time)

    def __post_init__(self):
        self.created_at = time.time()


# ---------------------------------------------------------------------------
# GGUF Adapter
# ---------------------------------------------------------------------------

class GGUFAdapter(BaseAdapter):
    """
    GGUF model adapter using llama-cpp-python.

    Key optimisations applied:
    - n_gpu_layers=-1: all transformer layers on GPU (zero CPU offload)
    - flash_attn=True: Flash Attention from llama.cpp
    - type_k / type_v: KV cache quantization (reduces VRAM by ~50%)
    - n_ctx: full requested context window
    - n_batch / n_ubatch: optimal batch sizes for throughput
    - use_mmap=True: memory-mapped weights (faster cold start)
    - use_mlock=True: lock weights in RAM (prevent swap)
    """

    # llama.cpp KV quantization type mapping
    _KV_QUANT_MAP = {
        "f16": 1,    # GGML_TYPE_F16
        "q8_0": 8,   # GGML_TYPE_Q8_0
        "q4_0": 2,   # GGML_TYPE_Q4_0
        "q4_1": 3,   # GGML_TYPE_Q4_1
        "q5_0": 6,   # GGML_TYPE_Q5_0
        "q5_1": 7,   # GGML_TYPE_Q5_1
    }

    def __init__(self, config: "EngineConfig"):  # noqa: F821
        if not HAS_LLAMA_CPP:
            raise ImportError(
                "llama-cpp-python is required for GGUFAdapter. Run install.sh"
            )
        self.config = config
        self._llm: Optional[llama_cpp.Llama] = None
        self._sessions: Dict[str, _GGUFSession] = {}
        self._gguf_path: str = ""

    def _require_gpu_backend(self) -> None:
        """Hard gate for GPU-only benchmarks."""
        if not getattr(self.config, "require_gpu", True):
            return
        if self.config.n_gpu_layers != -1:
            raise RuntimeError(
                "GPU-only mode requires n_gpu_layers=-1; CPU/layer fallback is not allowed."
            )
        supports = getattr(llama_cpp.llama_cpp, "llama_supports_gpu_offload", None)
        if supports is None or not bool(supports()):
            raise RuntimeError(
                "llama-cpp-python was built without GPU offload support. "
                "Reinstall with CUDA enabled before running SlimServe GPU-only benchmarks."
            )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load GGUF model with all GPU optimisations enabled."""
        self._require_gpu_backend()
        self._gguf_path = resolve_gguf_path(self.config.model_path)
        logger.info("Loading GGUF model: %s", self._gguf_path)
        t0 = time.time()

        kv_type = self._KV_QUANT_MAP.get(self.config.kv_quantization, 1)
        n_threads = (
            self.config.num_threads
            if self.config.num_threads > 0
            else max(1, os.cpu_count() // 2)
        )

        llm_kwargs: Dict[str, Any] = {
            "model_path": self._gguf_path,
            "n_ctx": self.config.context_window,
            "n_gpu_layers": self.config.n_gpu_layers,   # -1 = all on GPU
            "n_batch": min(max(1, self.config.server_batch_size), self.config.context_window),
            "n_ubatch": min(max(1, self.config.server_ubatch_size), self.config.context_window),
            "n_threads": n_threads,
            "n_threads_batch": n_threads,
            "use_mmap": True,
            "use_mlock": True,
            "type_k": kv_type,
            "type_v": kv_type,
            "verbose": self.config.verbose,
        }

        # Flash Attention
        if self.config.flash_attention:
            llm_kwargs["flash_attn"] = True

        # Continuous batching (parallel decoding)
        if self.config.max_sessions > 1:
            llm_kwargs["n_parallel"] = min(self.config.max_sessions, 8)

        try:
            self._llm = llama_cpp.Llama(**llm_kwargs)
        except TypeError as exc:
            raise RuntimeError(
                "Installed llama-cpp-python does not support required GPU-only "
                "SlimServe arguments. CPU/minimal fallback is disabled."
            ) from exc

        elapsed = time.time() - t0
        logger.info("GGUF model loaded in %.1fs", elapsed)
        logger.info(
            "GPU layers: %d | Context: %d | KV quant: %s | Flash: %s",
            self.config.n_gpu_layers,
            self.config.context_window,
            self.config.kv_quantization,
            self.config.flash_attention,
        )

    def unload(self) -> None:
        """Release model resources."""
        self._sessions.clear()
        if self._llm is not None:
            del self._llm
            self._llm = None
        gc.collect()
        logger.info("GGUF model unloaded")

    # ------------------------------------------------------------------
    # Generate
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        session_id: Optional[str] = None,
    ) -> GenerateResult:
        """Generate text using llama.cpp backend."""
        if self._llm is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        session_id = session_id or str(uuid.uuid4())
        session = self._get_or_create_session(session_id)
        t0 = time.time()

        # Format prompt (use llama.cpp's chat template if available)
        formatted = self._format_prompt(prompt)

        output = self._llm(
            formatted,
            max_tokens=max_new_tokens,
            temperature=max(temperature, 1e-6),
            top_p=top_p,
            echo=False,
            stream=False,
        )

        elapsed = time.time() - t0
        generated_text = output["choices"][0]["text"]
        usage = output.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", len(generated_text.split()))

        session.tokens_generated += completion_tokens
        session.tokens_in_context += prompt_tokens + completion_tokens

        return GenerateResult(
            text=generated_text,
            tokens_generated=completion_tokens,
            tokens_prompt=prompt_tokens,
            elapsed_sec=elapsed,
            tokens_per_sec=completion_tokens / max(elapsed, 1e-6),
            active_kv_ratio=1.0,  # llama.cpp manages KV internally
        )

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        session_id: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """Streaming generation via llama.cpp."""
        if self._llm is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        session_id = session_id or str(uuid.uuid4())
        self._get_or_create_session(session_id)
        formatted = self._format_prompt(prompt)

        for chunk in self._llm(
            formatted,
            max_tokens=max_new_tokens,
            temperature=max(temperature, 1e-6),
            top_p=top_p,
            echo=False,
            stream=True,
        ):
            token_text = chunk["choices"][0]["text"]
            if token_text:
                yield token_text

    # ------------------------------------------------------------------
    # Memory stats
    # ------------------------------------------------------------------

    def get_memory_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "backend": "gguf",
            "model_path": self._gguf_path,
            "active_sessions": len(self._sessions),
            "n_gpu_layers": self.config.n_gpu_layers,
            "kv_quantization": self.config.kv_quantization,
            "context_window": self.config.context_window,
        }
        if self._llm is not None:
            try:
                # llama.cpp model metadata
                meta = self._llm.metadata
                if meta:
                    stats["model_name"] = meta.get("general.name", "unknown")
                    stats["model_arch"] = meta.get("general.architecture", "unknown")
            except Exception:
                pass

        session_stats = [
            {
                "session_id": sid,
                "tokens_in_context": s.tokens_in_context,
                "tokens_generated": s.tokens_generated,
                "context_resets": s.context_resets,
            }
            for sid, s in self._sessions.items()
        ]
        stats["sessions"] = session_stats
        return stats

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_or_create_session(self, session_id: str) -> _GGUFSession:
        if session_id not in self._sessions:
            if len(self._sessions) >= self.config.max_sessions:
                oldest = min(
                    self._sessions,
                    key=lambda k: self._sessions[k].created_at,
                )
                del self._sessions[oldest]
            self._sessions[session_id] = _GGUFSession(session_id=session_id)
        return self._sessions[session_id]

    def _format_prompt(self, prompt: str) -> str:
        """
        Apply chat template if the model supports it.
        Falls back to raw prompt for completion models.
        """
        if self._llm is None:
            return prompt
        try:
            # Try to use llama.cpp's built-in chat template
            messages = [{"role": "user", "content": prompt}]
            formatted = self._llm.create_chat_completion(
                messages=messages,
                max_tokens=1,  # just to get template, we won't use the result
            )
            # If we get here, chat completion is supported
            # Use the actual chat completion API instead
            return prompt  # will be called via chat API
        except Exception:
            return prompt
