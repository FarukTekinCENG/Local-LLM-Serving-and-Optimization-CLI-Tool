"""
SlimServe Engine — Unified Model Inference Entry Point
======================================================
Auto-detects model format (HuggingFace vs GGUF) and dispatches to the
appropriate adapter. Provides a single clean API for all model sources:

    engine = Engine("meta-llama/Llama-3.2-1B")            # HF Hub
    engine = Engine("/path/to/model.safetensors_dir")      # HF local
    engine = Engine("/path/to/model.gguf")                 # GGUF direct
    engine = Engine("ollama://llama3.2")                   # Ollama cache
    engine = Engine("lmstudio://llama-3.2-1b")             # LM Studio

All SlimServe optimisations are applied automatically based on the config.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Union

from .config import EngineConfig
from .adapters.base import GenerateResult
from .gguf_modes import is_cpp_gguf_engine_mode

logger = logging.getLogger("slimserve.engine")


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------

def _detect_backend(model_path: str) -> str:
    """
    Auto-detect whether to use the HuggingFace or GGUF backend.

    Rules:
    - Ends with .gguf → gguf
    - Starts with ollama:// or lmstudio:// → gguf
    - Exists as a directory with config.json → hf
    - Has a slash (HF Hub id like "meta-llama/Llama-3.2-1B") → hf
    - Otherwise → hf (default, will fail at load time if wrong)
    """
    mp = model_path.strip()

    if mp.endswith(".gguf"):
        return "llama_server"
    if mp.startswith("ollama://") or mp.startswith("lmstudio://"):
        return "gguf"

    local = Path(mp)
    if local.exists():
        if local.is_dir():
            # Check for HuggingFace config.json
            if (local / "config.json").exists():
                return "hf"
            # Check for any .gguf inside
            gguf_files = list(local.glob("*.gguf"))
            if gguf_files:
                return "gguf"
        elif local.suffix == ".gguf":
            return "llama_server"

    # HuggingFace Hub ID (e.g. "meta-llama/Llama-3.2-1B")
    return "hf"


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class Engine:
    """
    SlimServe high-performance inference engine.

    Parameters
    ----------
    model_path : str
        Model identifier. Accepted formats:
        - HuggingFace Hub ID: "meta-llama/Llama-3.2-1B"
        - Local HF directory: "/path/to/model/"
        - GGUF file: "/path/to/model.gguf"
        - Ollama model: "ollama://llama3.2"
        - LM Studio model: "lmstudio://model-name"
    config : EngineConfig | dict | None
        Engine configuration. If None, uses optimised defaults.
        If dict, passed to EngineConfig.from_dict().

    Examples
    --------
    >>> engine = Engine("HuggingFaceTB/SmolLM-135M")
    >>> result = engine.generate("What is the capital of France?")
    >>> print(result.text)
    >>> print(f"Speed: {result.tokens_per_sec:.1f} tok/s")
    """

    def __init__(
        self,
        model_path: str,
        config: Optional[Union[EngineConfig, dict]] = None,
    ):
        if config is None:
            self.config = EngineConfig(model_path=model_path)
        elif isinstance(config, dict):
            cfg_dict = dict(config)
            cfg_dict["model_path"] = model_path
            self.config = EngineConfig.from_dict(cfg_dict)
        else:
            self.config = config
            self.config.model_path = model_path

        # Detect backend if set to auto
        if self.config.backend == "auto":
            self.config.backend = _detect_backend(model_path)

        logger.info(
            "SlimServe Engine | model=%s | backend=%s | device=%s",
            model_path,
            self.config.backend,
            self.config.device,
        )

        # Instantiate adapter
        self._adapter = self._build_adapter()
        self._loaded = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> "Engine":
        """Load model into memory. Returns self for chaining."""
        if not self._loaded:
            self._adapter.load()
            self._loaded = True
        return self

    def __enter__(self) -> "Engine":
        return self.load()

    def __exit__(self, *_) -> None:
        self.unload()

    def unload(self) -> None:
        """Release model from memory."""
        if self._loaded:
            self._adapter.unload()
            self._loaded = False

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
        """
        Generate text for a given prompt.

        Parameters
        ----------
        prompt : str
            Input text prompt.
        max_new_tokens : int
            Maximum tokens to generate.
        temperature : float
            Sampling temperature. 0 = greedy.
        top_p : float
            Nucleus sampling probability threshold.
        session_id : str | None
            Optional session ID for multi-turn conversations.
            Reusing the same session_id preserves KV cache between calls.

        Returns
        -------
        GenerateResult
            Contains: text, tokens_generated, tokens_prompt,
            elapsed_sec, tokens_per_sec, active_kv_ratio.
        """
        self._ensure_loaded()
        return self._adapter.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            session_id=session_id,
        )

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        session_id: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """
        Streaming generation — yields text tokens as they are produced.

        Usage
        -----
        for token in engine.generate_stream("Tell me a story"):
            print(token, end="", flush=True)
        """
        self._ensure_loaded()
        yield from self._adapter.generate_stream(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            session_id=session_id,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        session_id: Optional[str] = None,
    ) -> GenerateResult:
        """
        OpenAI-style chat interface.

        Parameters
        ----------
        messages : list of {"role": str, "content": str}
            Chat history. Roles: "system", "user", "assistant".

        Example
        -------
        >>> result = engine.chat([
        ...     {"role": "system", "content": "You are a helpful assistant."},
        ...     {"role": "user", "content": "What is 2+2?"},
        ... ])
        """
        self._ensure_loaded()
        prompt = self._format_chat_messages(messages)
        return self.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            session_id=session_id,
        )

    # ------------------------------------------------------------------
    # Stats / info
    # ------------------------------------------------------------------

    def memory_stats(self) -> Dict[str, Any]:
        """Return current memory usage and session statistics."""
        self._ensure_loaded()
        return self._adapter.get_memory_stats()

    def benchmark(
        self,
        prompt: str = "Explain quantum computing in simple terms.",
        max_new_tokens: int = 128,
        n_runs: int = 3,
    ) -> Dict[str, Any]:
        """
        Quick benchmark: measures token/s over n_runs.

        Returns dict with: mean_tok_s, min_tok_s, max_tok_s,
        mean_latency_ms, active_kv_ratio.
        """
        self._ensure_loaded()
        results = []
        for i in range(n_runs):
            r = self.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                session_id=f"bench_{i}",
            )
            results.append(r)

        tok_s_list = [r.tokens_per_sec for r in results]
        latencies = [r.elapsed_sec * 1000 for r in results]
        return {
            "backend": self.config.backend,
            "model": self.config.model_path,
            "n_runs": n_runs,
            "max_new_tokens": max_new_tokens,
            "mean_tok_s": round(sum(tok_s_list) / len(tok_s_list), 2),
            "min_tok_s": round(min(tok_s_list), 2),
            "max_tok_s": round(max(tok_s_list), 2),
            "mean_latency_ms": round(sum(latencies) / len(latencies), 1),
            "kv_compaction": self.config.kv_compaction_enabled,
            "layer_skip": self.config.layer_skip_enabled,
            "flash_attention": self.config.flash_attention,
            "active_kv_ratio": round(results[-1].active_kv_ratio, 4),
        }

    @property
    def backend(self) -> str:
        """Returns 'hf' or 'gguf'."""
        return self.config.backend

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_adapter(self):
        if self.config.backend == "llama_server":
            if is_cpp_gguf_engine_mode(self.config.gguf_engine_mode):
                from .adapters.gguf_core_cpp_adapter import GGUFCoreCppAdapter

                return GGUFCoreCppAdapter(self.config)
            from .adapters.gguf_core_python_adapter import GGUFCorePythonAdapter

            return GGUFCorePythonAdapter(self.config)
        if self.config.backend == "gguf":
            from .adapters.gguf_adapter import GGUFAdapter
            return GGUFAdapter(self.config)
        else:
            from .adapters.hf_adapter import HFAdapter
            return HFAdapter(self.config)

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            logger.info("Auto-loading model (call engine.load() for explicit control)")
            self.load()

    def _format_chat_messages(self, messages: List[Dict[str, str]]) -> str:
        """
        Format chat messages into a prompt string.
        Uses a generic ChatML-style template that works with most models.
        """
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"<|system|>\n{content}\n")
            elif role == "user":
                parts.append(f"<|user|>\n{content}\n")
            elif role == "assistant":
                parts.append(f"<|assistant|>\n{content}\n")
        parts.append("<|assistant|>\n")
        return "".join(parts)

    def __repr__(self) -> str:
        return (
            f"SlimServe Engine("
            f"model={self.config.model_path!r}, "
            f"backend={self.config.backend!r}, "
            f"loaded={self._loaded})"
        )
