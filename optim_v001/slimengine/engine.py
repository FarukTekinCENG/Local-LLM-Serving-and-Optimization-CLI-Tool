from __future__ import annotations

import inspect
import time
from statistics import mean, median
from typing import Any, Dict, Optional

from .cache_state import CacheState
from .config import SlimServeConfig
from .policy import StructuralKVPolicy


def _percentile(values, pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return float(ordered[idx])


class SlimServeEngine:
    """HuggingFace-compatible long-context inference wrapper."""

    def __init__(self, model_name: str, config: Optional[SlimServeConfig] = None, device: str = "auto"):
        self.config = config or SlimServeConfig()
        self.config.validate()
        self.model_name = model_name
        self.device_name = device
        self.device = None
        self.model = None
        self.tokenizer = None
        self.policy = StructuralKVPolicy(self.config)
        self.decode_latencies_ms: list[float] = []
        self.last_state: Optional[CacheState] = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "SlimServeEngine requires torch and transformers. "
                "Run ./optim_v001/scripts/auto_install.sh."
            ) from exc

        if self.device_name == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.device_name)

        dtype = "auto"
        if self.config.dtype != "auto":
            dtype = getattr(torch, self.config.dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.config.trust_remote_code,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            trust_remote_code=self.config.trust_remote_code,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()

    def _forward_supports(self, name: str) -> bool:
        try:
            return name in inspect.signature(self.model.forward).parameters
        except Exception:
            return False

    def _cuda_sync(self) -> None:
        import torch

        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _decode_kwargs(self, next_token, state: CacheState) -> Dict[str, Any]:
        import torch

        pos = int(state.absolute_position_cursor)
        kwargs: Dict[str, Any] = {
            "input_ids": next_token,
            "past_key_values": state.past_key_values,
            "use_cache": True,
            "output_attentions": False,
        }
        if self._forward_supports("position_ids"):
            kwargs["position_ids"] = torch.tensor([[pos]], dtype=torch.long, device=self.device)
        if self.config.use_cache_position and self._forward_supports("cache_position"):
            kwargs["cache_position"] = torch.tensor([pos], dtype=torch.long, device=self.device)
        return kwargs

    def _maybe_compact(self, state: CacheState, step: int) -> Optional[Dict[str, float]]:
        if step % self.config.compaction_interval != 0:
            return None
        candidates = self.policy.select_dead_candidates(state)
        if candidates:
            state.mark_dead(candidates)
        if not self.policy.should_compact(state):
            return None
        active = state.active_indices()
        if int(active.numel()) == state.seq_len:
            return None
        return state.compact(active)

    def generate(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        import torch

        max_new_tokens = int(max_new_tokens or self.config.max_new_tokens)
        self.decode_latencies_ms = []
        with torch.no_grad():
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            input_ids = inputs["input_ids"]
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=inputs.get("attention_mask"),
                use_cache=True,
                output_attentions=False,
            )

            protected = self.policy.build_prompt_protection_mask(input_ids, self.device)
            state = CacheState(self.device)
            state.init_from_prefill(outputs.past_key_values, int(input_ids.shape[-1]), protected)
            self.last_state = state

            next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
            generated = input_ids[0].detach().cpu().tolist()

            for step in range(1, max_new_tokens + 1):
                pos = int(state.absolute_position_cursor)
                start = time.perf_counter()
                outputs = self.model(**self._decode_kwargs(next_token, state))
                state.append_generated_token(outputs.past_key_values, pos)
                next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
                self._cuda_sync()
                self.decode_latencies_ms.append((time.perf_counter() - start) * 1000.0)
                generated.append(int(next_token.item()))
                self._maybe_compact(state, step)
                if self.tokenizer.eos_token_id is not None and int(next_token.item()) == self.tokenizer.eos_token_id:
                    break

        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def report(self) -> Dict[str, Any]:
        state = self.last_state
        last_event = state.compactions[-1] if state and state.compactions else None
        ratio = last_event["active_kv_ratio"] if last_event else None
        return {
            "model": self.model_name,
            "final_seq_len": state.seq_len if state else None,
            "absolute_position_cursor": state.absolute_position_cursor if state else None,
            "num_compactions": len(state.compactions) if state else 0,
            "last_compaction": last_event,
            "last_active_kv_ratio": ratio,
            "estimated_capacity_gain": (1.0 / ratio) if ratio else None,
            "avg_decode_latency_ms": float(mean(self.decode_latencies_ms)) if self.decode_latencies_ms else None,
            "p50_decode_latency_ms": float(median(self.decode_latencies_ms)) if self.decode_latencies_ms else None,
            "p95_decode_latency_ms": _percentile(self.decode_latencies_ms, 95),
        }
