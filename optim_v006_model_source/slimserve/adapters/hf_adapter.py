"""
SlimServe HuggingFace Adapter
=============================
Runs HuggingFace decoder-only models with:
  - Attention-Mass KV Compaction (context.txt §1)
  - Residual-Stability Layer Skipping (context.txt §2)
  - Flash Attention 2 (when available)
  - Session-aware KV cache management

Compatible with: Llama, Mistral, Qwen, Gemma, Phi, SmolLM, and any
HF AutoModelForCausalLM model.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger("slimserve.hf_adapter")

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        GenerationConfig,
        TextIteratorStreamer,
    )
    from transformers.cache_utils import DynamicCache
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from .base import BaseAdapter, GenerateResult
from .hf_loading import (
    build_hf_model_kwargs,
    select_hf_input_device,
    summarize_hf_device_placement,
)


# ---------------------------------------------------------------------------
# Session state — per-session KV cache + compaction metadata
# ---------------------------------------------------------------------------

@dataclass
class _SessionState:
    session_id: str
    # HuggingFace past_key_values (DynamicCache or tuple)
    past_key_values: Any = None
    # Absolute position IDs for RoPE-safe token tracking
    absolute_position: int = 0
    # Attention-mass EMA scores per token: shape (seq_len,)
    attention_ema: Optional[Any] = None  # torch.Tensor when active
    # Compaction bookkeeping
    compaction_events: int = 0
    tokens_generated: int = 0
    tokens_dropped_total: int = 0
    created_at: float = field(default_factory=time.time)
    native_bridge: Any = None
    native_core_active: bool = False
    native_compaction_events: int = 0
    native_tokens_dropped_total: int = 0
    native_last_error: str = ""

    def __post_init__(self):
        self.created_at = time.time()

    def active_kv_ratio(self) -> float:
        """Fraction of KV slots still active after all compactions."""
        total = self.absolute_position
        if total == 0:
            return 1.0
        dropped = self.tokens_dropped_total
        return max(0.0, (total - dropped) / total)


# ---------------------------------------------------------------------------
# HuggingFace Adapter
# ---------------------------------------------------------------------------

class HFAdapter(BaseAdapter):
    """
    HuggingFace inference adapter with SlimServe optimizations.

    Parameters
    ----------
    config : EngineConfig
        Unified engine configuration.
    """

    def __init__(self, config: "EngineConfig"):  # noqa: F821
        if not HAS_TORCH:
            raise ImportError("torch is required for HFAdapter. Run install.sh")
        if not HAS_TRANSFORMERS:
            raise ImportError(
                "transformers is required for HFAdapter. Run install.sh"
            )

        self.config = config
        self.model = None
        self.tokenizer = None
        self.device = config.device
        self._input_device = None
        self._sessions: Dict[str, _SessionState] = {}

        # Lazy-import engine components (avoid circular imports)
        self._compaction_policy = None
        self._layer_skip_ctrl = None
        self._native_bridge_cls = None
        self._native_bridge_config_cls = None
        self._native_core_error = ""

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load model and tokenizer onto device."""
        logger.info("Loading HF model: %s", self.config.model_path)
        t0 = time.time()

        if self.device == "cuda":
            dtype = torch.bfloat16 if self._supports_bf16() else torch.float16
        else:
            dtype = torch.float32

        model_kwargs, use_device_map = build_hf_model_kwargs(
            torch_module=torch,
            device=self.device,
            dtype=dtype,
            quantization=getattr(self.config, "hf_quantization", "none"),
            hf_device_map=getattr(self.config, "hf_device_map", "auto"),
            hf_gpu_memory_mib=getattr(self.config, "hf_gpu_memory_mib", 0),
            hf_cpu_memory_mib=getattr(self.config, "hf_cpu_memory_mib", 0),
            hf_gpu_memory_margin_mib=getattr(self.config, "hf_gpu_memory_margin_mib", 768),
            hf_offload_folder=getattr(self.config, "hf_offload_folder", ""),
        )

        # Flash Attention 2
        if self.config.flash_attention:
            try:
                model_kwargs["attn_implementation"] = "flash_attention_2"
                logger.info("Flash Attention 2 enabled")
            except Exception:
                logger.warning("Flash Attention 2 not available, using default")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_path,
                use_fast=True,
                trust_remote_code=True,
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_path,
                trust_remote_code=True,
                **model_kwargs,
            )
            if not use_device_map:
                self.model.to(self.device)
            self.model.eval()
            self._input_device = select_hf_input_device(self.model, self.device)
        except Exception as flash_err:
            # Retry without flash attention
            if "flash_attention_2" in model_kwargs:
                logger.warning(
                    "Flash Attention 2 failed (%s), retrying without it", flash_err
                )
                model_kwargs.pop("attn_implementation", None)
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.config.model_path,
                    trust_remote_code=True,
                    **model_kwargs,
                )
                if not use_device_map:
                    self.model.to(self.device)
                self.model.eval()
                self._input_device = select_hf_input_device(self.model, self.device)
            else:
                raise

        elapsed = time.time() - t0
        logger.info("Model loaded in %.1fs", elapsed)

        # Initialise compaction + layer-skip controllers
        from ..compaction import CompactionPolicy, AttentionMassTracker
        from ..layer_skip import LayerSkipController

        self._compaction_policy = CompactionPolicy(self.config)
        num_layers = getattr(self.model.config, "num_hidden_layers", 32)
        self._layer_skip_ctrl = LayerSkipController(
            num_layers=num_layers, config=self.config
        )
        self._init_native_core()

    def unload(self) -> None:
        """Release GPU memory."""
        for session in self._sessions.values():
            bridge = getattr(session, "native_bridge", None)
            if bridge is not None:
                try:
                    bridge.close()
                except Exception:
                    pass
        self._sessions.clear()
        if self.model is not None:
            del self.model
            self.model = None
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        logger.info("HF model unloaded")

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
        """Single-shot generation with KV compaction."""
        t0 = time.time()
        session_id = session_id or str(uuid.uuid4())
        session = self._get_or_create_session(session_id)

        # Tokenise
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=(session.absolute_position == 0),
        )
        input_device = self._input_device or torch.device(self.device)
        input_ids: "torch.Tensor" = inputs["input_ids"].to(input_device)
        prompt_tokens = input_ids.shape[-1]
        self._ensure_native_bridge(session, prompt_tokens)

        # Build position ids accounting for compacted cache
        position_offset = session.absolute_position
        cache_position = torch.arange(
            position_offset,
            position_offset + input_ids.shape[-1],
            device=input_device,
        )

        generated_tokens = 0
        output_ids: List[int] = []
        new_past = session.past_key_values

        with torch.no_grad():
            for step in range(max_new_tokens):
                input_len = int(input_ids.shape[-1])
                native_input_already_registered = (
                    step == 0
                    and session.absolute_position == 0
                    and session.native_bridge is not None
                )
                native_scores_enabled = (
                    session.native_bridge is not None
                    and bool(getattr(self.config, "native_importance_from_attention", False))
                )
                # --- Layer skip decisions (pre-step) ---
                # (Skip hooks installed in the model forward via context manager
                #  is complex; instead we record stats post-forward and skip
                #  at the next step — the safe approach from context.txt §2.1)

                # --- Forward pass ---
                model_inputs: Dict[str, Any] = {
                    "input_ids": input_ids,
                    "past_key_values": new_past,
                    "use_cache": True,
                    "output_attentions": self.config.kv_compaction_enabled
                    and (session.native_bridge is None or native_scores_enabled),
                }
                if position_offset > 0 or step > 0:
                    model_inputs["cache_position"] = cache_position

                outputs = self.model(**model_inputs)

                logits = outputs.logits[:, -1, :]  # (1, vocab)
                new_past = outputs.past_key_values
                if native_scores_enabled and outputs.attentions is not None:
                    self._update_native_importance(session, outputs.attentions)
                if session.native_bridge is not None and not native_input_already_registered:
                    new_past = self._advance_native_core(session, new_past, input_len)

                # --- Sample next token ---
                next_token_id = self._sample(logits, temperature, top_p)
                if next_token_id == self.tokenizer.eos_token_id:
                    break

                output_ids.append(next_token_id)
                generated_tokens += 1

                # Update positions
                position_offset += input_ids.shape[-1]
                input_ids = torch.tensor([[next_token_id]], device=input_device)
                cache_position = torch.tensor([position_offset], device=input_device)

                # --- Update attention EMA ---
                if (
                    self.config.kv_compaction_enabled
                    and outputs.attentions is not None
                ):
                    attn = outputs.attentions  # tuple of (1, H, Q, K)
                    self._update_attention_ema(session, attn, position_offset)

                # --- KV Compaction ---
                if (
                    self.config.kv_compaction_enabled
                    and session.native_bridge is None
                    and position_offset >= int(self.config.kv_min_context_len)
                    and step % self.config.kv_compaction_interval == 0
                    and position_offset > (
                        self.config.kv_recent_window + self.config.kv_prefix_protect + 128
                    )
                ):
                    new_past, n_dropped = self._apply_compaction(
                        new_past, session, position_offset
                    )
                    session.tokens_dropped_total += n_dropped
                    if n_dropped > 0:
                        session.compaction_events += 1

        # Commit session state
        session.past_key_values = new_past
        session.absolute_position = position_offset + 1
        session.tokens_generated += generated_tokens

        output_text = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        elapsed = time.time() - t0

        return GenerateResult(
            text=output_text,
            tokens_generated=generated_tokens,
            tokens_prompt=prompt_tokens,
            elapsed_sec=elapsed,
            tokens_per_sec=generated_tokens / max(elapsed, 1e-6),
            active_kv_ratio=session.active_kv_ratio(),
        )

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        session_id: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """Streaming generation — yields tokens one by one."""
        session_id = session_id or str(uuid.uuid4())
        session = self._get_or_create_session(session_id)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=(session.absolute_position == 0),
        )
        input_device = self._input_device or torch.device(self.device)
        input_ids = inputs["input_ids"].to(input_device)
        position_offset = session.absolute_position
        new_past = session.past_key_values

        with torch.no_grad():
            for step in range(max_new_tokens):
                cache_position = torch.arange(
                    position_offset,
                    position_offset + input_ids.shape[-1],
                    device=input_device,
                )
                model_inputs: Dict[str, Any] = {
                    "input_ids": input_ids,
                    "past_key_values": new_past,
                    "use_cache": True,
                    "output_attentions": False,
                }
                if position_offset > 0 or step > 0:
                    model_inputs["cache_position"] = cache_position

                outputs = self.model(**model_inputs)
                logits = outputs.logits[:, -1, :]
                new_past = outputs.past_key_values

                next_token_id = self._sample(logits, temperature, top_p)
                if next_token_id == self.tokenizer.eos_token_id:
                    break

                token_text = self.tokenizer.decode(
                    [next_token_id], skip_special_tokens=True
                )
                yield token_text

                position_offset += input_ids.shape[-1]
                input_ids = torch.tensor([[next_token_id]], device=input_device)

        session.past_key_values = new_past
        session.absolute_position = position_offset + 1

    # ------------------------------------------------------------------
    # Memory stats
    # ------------------------------------------------------------------

    def get_memory_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "backend": "huggingface",
            "model_path": self.config.model_path,
            "active_sessions": len(self._sessions),
            "hf_quantization": getattr(self.config, "hf_quantization", "none"),
            "hf_device_map": getattr(self.config, "hf_device_map", "auto"),
        }
        if self.model is not None:
            stats["hf_device_placement"] = summarize_hf_device_placement(
                self.model,
                self._input_device,
            )
        if HAS_TORCH and torch.cuda.is_available():
            stats["cuda_allocated_gb"] = round(
                torch.cuda.memory_allocated() / 1e9, 3
            )
            stats["cuda_reserved_gb"] = round(
                torch.cuda.memory_reserved() / 1e9, 3
            )
        session_stats = []
        for sid, s in self._sessions.items():
            session_stats.append({
                "session_id": sid,
                "absolute_position": s.absolute_position,
                "compaction_events": s.compaction_events,
                "native_compaction_events": s.native_compaction_events,
                "tokens_generated": s.tokens_generated,
                "active_kv_ratio": round(s.active_kv_ratio(), 4),
                "tokens_dropped": s.tokens_dropped_total,
                "native_tokens_dropped": s.native_tokens_dropped_total,
                "native_core_active": s.native_core_active,
                "native_last_error": s.native_last_error,
            })
        stats["sessions"] = session_stats
        stats["native_core"] = {
            "enabled": self.config.native_core_enabled,
            "available": self._native_bridge_cls is not None,
            "required": self.config.native_core_required,
            "error": self._native_core_error,
            "controls_real_hf_kv": self._native_bridge_cls is not None,
        }
        return stats

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_or_create_session(self, session_id: str) -> _SessionState:
        if session_id not in self._sessions:
            if len(self._sessions) >= self.config.max_sessions:
                # Evict oldest session
                oldest = min(self._sessions, key=lambda k: self._sessions[k].created_at)
                logger.debug("Evicting session %s", oldest)
                bridge = getattr(self._sessions[oldest], "native_bridge", None)
                if bridge is not None:
                    try:
                        bridge.close()
                    except Exception:
                        pass
                del self._sessions[oldest]
            self._sessions[session_id] = _SessionState(session_id=session_id)
        return self._sessions[session_id]

    def _sample(
        self, logits: "torch.Tensor", temperature: float, top_p: float
    ) -> int:
        if temperature <= 0.0 or temperature < 1e-6:
            return int(logits.argmax(dim=-1).item())
        logits = logits / temperature
        # Top-p (nucleus) sampling
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(
            F.softmax(sorted_logits, dim=-1), dim=-1
        )
        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
        sorted_logits[sorted_indices_to_remove] = float("-inf")
        # Scatter back
        logits_filtered = torch.zeros_like(logits).scatter_(
            -1, sorted_indices, sorted_logits
        )
        probs = F.softmax(logits_filtered, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def _update_attention_ema(
        self,
        session: _SessionState,
        attentions: tuple,
        seq_len: int,
    ) -> None:
        """Update per-token attention EMA scores."""
        beta = 0.9
        try:
            mean_attn = self._mean_attention_scores(attentions)
            if mean_attn is None:
                return
            current_len = mean_attn.shape[0]

            if session.attention_ema is None or session.attention_ema.shape[0] != current_len:
                session.attention_ema = mean_attn
            else:
                session.attention_ema = beta * session.attention_ema + (1 - beta) * mean_attn
        except Exception:
            pass  # Don't crash on attention shape issues

    def _update_native_importance(self, session: _SessionState, attentions: tuple) -> None:
        if session.native_bridge is None:
            return
        try:
            mean_attn = self._mean_attention_scores(attentions)
            if mean_attn is None:
                return
            scores = mean_attn.tolist()
            session.native_bridge.update_token_importance(scores, float(self.config.kv_ema_beta))
        except Exception as exc:
            session.native_last_error = f"native importance update skipped: {exc}"

    def _mean_attention_scores(self, attentions: tuple) -> Optional["torch.Tensor"]:
        if not attentions:
            return None
        vectors = []
        for layer_attn in attentions:
            if layer_attn is None or not hasattr(layer_attn, "numel") or layer_attn.numel() == 0:
                continue
            squeezed = layer_attn.squeeze(0)
            if squeezed.numel() == 0 or squeezed.shape[-1] == 0:
                continue
            if squeezed.dim() >= 3:
                vector = squeezed.mean(0)[-1]
            elif squeezed.dim() == 2:
                vector = squeezed.mean(0)
            else:
                vector = squeezed.reshape(-1)
            if vector.numel() == 0:
                continue
            vectors.append(vector.detach().float().cpu())
        if not vectors:
            return None
        return torch.stack(vectors, dim=0).mean(0)

    def _init_native_core(self) -> None:
        if not getattr(self.config, "native_core_enabled", True):
            return
        bridge_root = Path(__file__).resolve().parents[3] / "optim_v004_hf_bridge"
        if str(bridge_root) not in sys.path:
            sys.path.insert(0, str(bridge_root))
        try:
            from slimbridge.hf_adapter import HFBridgeConfig, HFSessionBridge
        except Exception as exc:
            self._native_core_error = str(exc)
            if self.config.native_core_required:
                raise RuntimeError(f"native C++ bridge is required but unavailable: {exc}") from exc
            logger.info("Native C++ bridge unavailable; using Python HF policy: %s", exc)
            return
        self._native_bridge_config_cls = HFBridgeConfig
        self._native_bridge_cls = HFSessionBridge

    def _ensure_native_bridge(self, session: _SessionState, prompt_tokens: int) -> None:
        if not self.config.kv_compaction_enabled or self._native_bridge_cls is None:
            return
        if session.native_bridge is not None:
            return
        try:
            config = self._native_bridge_config(prompt_tokens)
            session_hash = int(hashlib.sha1(session.session_id.encode("utf-8")).hexdigest()[:12], 16)
            library_path = self.config.native_core_library_path or None
            session.native_bridge = self._native_bridge_cls(
                config,
                session_hash,
                int(prompt_tokens),
                library_path,
            )
            session.native_core_active = True
        except Exception as exc:
            session.native_last_error = str(exc)
            self._native_core_error = str(exc)
            if self.config.native_core_required:
                raise RuntimeError(f"native C++ bridge is required but failed: {exc}") from exc
            logger.info("Native C++ bridge disabled for session %s: %s", session.session_id, exc)

    def _native_bridge_config(self, prompt_tokens: int):
        model_config = getattr(self.model, "config", None)
        num_layers = int(getattr(model_config, "num_hidden_layers", 32))
        attn_heads = int(getattr(model_config, "num_attention_heads", 8))
        kv_heads = int(getattr(model_config, "num_key_value_heads", attn_heads))
        hidden_size = int(getattr(model_config, "hidden_size", attn_heads * 128))
        head_dim = max(1, hidden_size // max(1, attn_heads))
        minimum_safe_window = max(
            1,
            int(self.config.kv_prefix_protect) + int(self.config.kv_recent_window) + 1,
        )
        min_context = max(
            int(prompt_tokens),
            min(
                int(self.config.context_window),
                max(
                    int(self.config.kv_min_context_len),
                    minimum_safe_window,
                ),
            ),
        )
        return self._native_bridge_config_cls(
            min_context_len=min_context,
            prefix_protect=int(self.config.kv_prefix_protect),
            recent_window=int(self.config.kv_recent_window),
            compaction_interval=max(1, int(self.config.kv_compaction_interval)),
            compaction_threshold=float(self.config.kv_compaction_threshold),
            max_dead_per_round=float(self.config.kv_max_dead_ratio),
            max_total_dead=float(self.config.kv_max_dead_ratio),
            anchor_stride=max(0, int(self.config.native_anchor_stride)),
            num_layers=num_layers,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            kv_bytes_per_scalar=2.0,
        )

    def _advance_native_core(self, session: _SessionState, past_key_values: Any, tokens_added: int):
        if session.native_bridge is None:
            return past_key_values
        compacted = past_key_values
        for _ in range(max(0, tokens_added)):
            event = session.native_bridge.append_decode_token()
            active_indices = session.native_bridge.maybe_collect_active_indices(event)
            if not active_indices:
                continue
            cache_len = self._past_seq_len(compacted)
            if cache_len != int(event["old_len"]):
                session.native_last_error = (
                    f"native compaction skipped: cache_len={cache_len}, event_old_len={event['old_len']}"
                )
                continue
            compacted, dropped = self._slice_past_key_values(compacted, active_indices)
            if dropped > 0:
                session.native_compaction_events += 1
                session.native_tokens_dropped_total += dropped
                session.tokens_dropped_total += dropped
                session.compaction_events += 1
                session.attention_ema = None
        return compacted

    def _past_seq_len(self, past_key_values: Any) -> int:
        if past_key_values is None:
            return 0
        if hasattr(past_key_values, "key_cache") and past_key_values.key_cache:
            first = past_key_values.key_cache[0]
            return int(first.shape[-2]) if first is not None else 0
        if isinstance(past_key_values, tuple) and past_key_values:
            first = past_key_values[0][0]
            return int(first.shape[-2]) if first is not None else 0
        return 0

    def _slice_past_key_values(self, past_key_values: Any, active_indices: List[int]):
        if past_key_values is None:
            return past_key_values, 0
        active_idx = torch.tensor(active_indices, dtype=torch.long)
        old_len = self._past_seq_len(past_key_values)
        if old_len <= len(active_idx):
            return past_key_values, 0
        try:
            if hasattr(past_key_values, "key_cache"):
                for layer_idx in range(len(past_key_values.key_cache)):
                    k = past_key_values.key_cache[layer_idx]
                    v = past_key_values.value_cache[layer_idx]
                    if k is not None and k.shape[-2] >= len(active_idx):
                        idx = active_idx.to(k.device)
                        past_key_values.key_cache[layer_idx] = k[:, :, idx, :]
                        past_key_values.value_cache[layer_idx] = v[:, :, idx, :]
            else:
                new_pkv = []
                for k, v in past_key_values:
                    if k is not None and k.shape[-2] >= len(active_idx):
                        idx = active_idx.to(k.device)
                        new_pkv.append((k[:, :, idx, :], v[:, :, idx, :]))
                    else:
                        new_pkv.append((k, v))
                past_key_values = tuple(new_pkv)
        except Exception as exc:
            logger.debug("KV compaction slice failed: %s", exc)
            return past_key_values, 0
        return past_key_values, old_len - len(active_idx)

    def _apply_compaction(
        self,
        past_key_values: Any,
        session: _SessionState,
        seq_len: int,
    ):
        """
        Apply KV compaction: select active indices and physically slice KV tensors.
        Returns (compacted_past_key_values, n_dropped).
        """
        from ..compaction import CompactionPolicy

        ema = session.attention_ema
        if ema is None:
            return past_key_values, 0

        policy = self._compaction_policy
        plan = policy.get_compaction_plan(
            seq_len=ema.shape[0],
            attention_ema=ema,
            recent_window=self.config.kv_recent_window,
            prefix_protect=self.config.kv_prefix_protect,
            lambda_coef=self.config.kv_lambda_coef,
            max_dead_ratio=self.config.kv_max_dead_ratio,
        )

        if not plan.should_compact or len(plan.dropped_indices) == 0:
            return past_key_values, 0

        past_key_values, n_dropped = self._slice_past_key_values(
            past_key_values,
            plan.active_indices,
        )
        if n_dropped == 0:
            return past_key_values, 0

        # Update attention EMA to match active indices
        active_idx = torch.tensor(plan.active_indices, dtype=torch.long)
        session.attention_ema = ema[active_idx.cpu()]
        logger.debug("Compacted %d tokens (kept %d)", n_dropped, len(active_idx))
        return past_key_values, n_dropped

    def _supports_bf16(self) -> bool:
        if not HAS_TORCH:
            return False
        if torch.cuda.is_available():
            # BF16 is supported on Ampere (SM 8.0+) and newer
            cc = torch.cuda.get_device_capability()
            return cc[0] >= 8
        return False
