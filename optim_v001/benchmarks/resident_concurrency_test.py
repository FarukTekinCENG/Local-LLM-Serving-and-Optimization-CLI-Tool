from __future__ import annotations

import argparse
import gc
import inspect
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from common import build_long_prompt, cuda_snapshot, cuda_sync, require_runtime_deps, reset_cuda

from slimengine import CacheState, SlimServeConfig, SlimServeEngine


np, torch = require_runtime_deps()


@dataclass
class TrialResult:
    mode: str
    model_name: str
    context_tokens: int
    max_new_tokens: int
    num_sessions: int
    completed_sessions: int
    oom: bool
    total_time_sec: float
    avg_decode_latency_ms: Optional[float]
    p50_decode_latency_ms: Optional[float]
    p95_decode_latency_ms: Optional[float]
    allocated_mb: float
    reserved_mb: float
    max_allocated_mb: float
    max_reserved_mb: float
    total_mb: float
    avg_final_seq_len: Optional[float]
    avg_num_compactions: Optional[float]
    avg_active_kv_ratio: Optional[float]
    estimated_capacity_gain_from_kv: Optional[float]


class BaseSession:
    def __init__(self, engine: SlimServeEngine, prompt: str, max_new_tokens: int):
        self.engine = engine
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.done = False
        self.step = 0
        self.latencies_ms: List[float] = []
        self.next_token = None
        self.generated_ids: List[int] = []

    def is_done(self) -> bool:
        return self.done or self.step >= self.max_new_tokens


class BaselineSession(BaseSession):
    def __init__(self, engine: SlimServeEngine, prompt: str, max_new_tokens: int):
        super().__init__(engine, prompt, max_new_tokens)
        self.past_key_values = None

    @torch.no_grad()
    def prefill(self) -> None:
        inputs = self.engine.tokenizer(self.prompt, return_tensors="pt").to(self.engine.device)
        outputs = self.engine.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            use_cache=True,
            output_attentions=False,
        )
        self.past_key_values = outputs.past_key_values
        self.next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        self.generated_ids = inputs["input_ids"][0].detach().cpu().tolist()

    @torch.no_grad()
    def decode_one(self) -> None:
        if self.is_done():
            self.done = True
            return
        start = time.perf_counter()
        outputs = self.engine.model(
            input_ids=self.next_token,
            past_key_values=self.past_key_values,
            use_cache=True,
            output_attentions=False,
        )
        self.past_key_values = outputs.past_key_values
        self.next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        cuda_sync(torch)
        self.latencies_ms.append((time.perf_counter() - start) * 1000.0)
        self.generated_ids.append(int(self.next_token.item()))
        self.step += 1
        if self.engine.tokenizer.eos_token_id is not None and int(self.next_token.item()) == self.engine.tokenizer.eos_token_id:
            self.done = True


class OptimizedSession(BaseSession):
    def __init__(self, engine: SlimServeEngine, prompt: str, max_new_tokens: int):
        super().__init__(engine, prompt, max_new_tokens)
        self.state: Optional[CacheState] = None

    def _supports(self, name: str) -> bool:
        try:
            return name in inspect.signature(self.engine.model.forward).parameters
        except Exception:
            return False

    @torch.no_grad()
    def prefill(self) -> None:
        inputs = self.engine.tokenizer(self.prompt, return_tensors="pt").to(self.engine.device)
        outputs = self.engine.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            use_cache=True,
            output_attentions=False,
        )
        protected = self.engine.policy.build_prompt_protection_mask(inputs["input_ids"], self.engine.device)
        self.state = CacheState(self.engine.device)
        self.state.init_from_prefill(outputs.past_key_values, int(inputs["input_ids"].shape[-1]), protected)
        self.next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        self.generated_ids = inputs["input_ids"][0].detach().cpu().tolist()

    @torch.no_grad()
    def decode_one(self) -> None:
        if self.is_done():
            self.done = True
            return
        pos = int(self.state.absolute_position_cursor)
        kwargs: Dict[str, Any] = {
            "input_ids": self.next_token,
            "past_key_values": self.state.past_key_values,
            "use_cache": True,
            "output_attentions": False,
        }
        if self._supports("position_ids"):
            kwargs["position_ids"] = torch.tensor([[pos]], dtype=torch.long, device=self.engine.device)
        if self.engine.config.use_cache_position and self._supports("cache_position"):
            kwargs["cache_position"] = torch.tensor([pos], dtype=torch.long, device=self.engine.device)

        start = time.perf_counter()
        outputs = self.engine.model(**kwargs)
        self.state.append_generated_token(outputs.past_key_values, pos)
        self.next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        cuda_sync(torch)
        self.latencies_ms.append((time.perf_counter() - start) * 1000.0)
        self.generated_ids.append(int(self.next_token.item()))
        self.step += 1
        self.engine._maybe_compact(self.state, self.step)
        if self.engine.tokenizer.eos_token_id is not None and int(self.next_token.item()) == self.engine.tokenizer.eos_token_id:
            self.done = True

    def final_seq_len(self) -> int:
        return self.state.seq_len if self.state else 0

    def num_compactions(self) -> int:
        return len(self.state.compactions) if self.state else 0

    def last_ratio(self) -> Optional[float]:
        if not self.state or not self.state.compactions:
            return None
        return self.state.compactions[-1]["active_kv_ratio"]


def make_session(mode: str, engine: SlimServeEngine, prompt: str, max_new_tokens: int):
    if mode == "baseline":
        return BaselineSession(engine, prompt, max_new_tokens)
    if mode == "optimized":
        return OptimizedSession(engine, prompt, max_new_tokens)
    raise ValueError(mode)


def run_trial(args, mode: str, sessions_n: int, cfg: SlimServeConfig) -> TrialResult:
    reset_cuda(torch)
    start_total = time.perf_counter()
    engine = None
    sessions = []
    try:
        engine = SlimServeEngine(args.model, cfg, args.device)
        prompts = [build_long_prompt(engine.tokenizer, args.context) for _ in range(sessions_n)]
        for prompt in prompts:
            sess = make_session(mode, engine, prompt, args.max_new_tokens)
            sess.prefill()
            sessions.append(sess)
            snap = cuda_snapshot(torch)
            if torch.cuda.is_available() and snap["allocated_mb"] > 0.95 * snap["total_mb"]:
                raise torch.cuda.OutOfMemoryError("approaching GPU memory limit")

        while True:
            active = [s for s in sessions if not s.is_done()]
            if not active:
                break
            for sess in active:
                sess.decode_one()

        snap = cuda_snapshot(torch)
        lat = [x for sess in sessions for x in sess.latencies_ms]
        optimized = [s for s in sessions if isinstance(s, OptimizedSession)]
        ratios = [s.last_ratio() for s in optimized if s.last_ratio() is not None]
        gains = [(1.0 / r) for r in ratios if r]
        return TrialResult(
            mode=mode,
            model_name=args.model,
            context_tokens=args.context,
            max_new_tokens=args.max_new_tokens,
            num_sessions=sessions_n,
            completed_sessions=sum(1 for s in sessions if s.is_done()),
            oom=False,
            total_time_sec=time.perf_counter() - start_total,
            avg_decode_latency_ms=float(np.mean(lat)) if lat else None,
            p50_decode_latency_ms=float(np.percentile(lat, 50)) if lat else None,
            p95_decode_latency_ms=float(np.percentile(lat, 95)) if lat else None,
            allocated_mb=snap["allocated_mb"],
            reserved_mb=snap["reserved_mb"],
            max_allocated_mb=snap["max_allocated_mb"],
            max_reserved_mb=snap["max_reserved_mb"],
            total_mb=snap["total_mb"],
            avg_final_seq_len=float(np.mean([s.final_seq_len() for s in optimized])) if optimized else None,
            avg_num_compactions=float(np.mean([s.num_compactions() for s in optimized])) if optimized else None,
            avg_active_kv_ratio=float(np.mean(ratios)) if ratios else None,
            estimated_capacity_gain_from_kv=float(np.mean(gains)) if gains else None,
        )
    except torch.cuda.OutOfMemoryError:
        snap = cuda_snapshot(torch)
        return TrialResult(
            mode=mode,
            model_name=args.model,
            context_tokens=args.context,
            max_new_tokens=args.max_new_tokens,
            num_sessions=sessions_n,
            completed_sessions=sum(1 for s in sessions if s.is_done()),
            oom=True,
            total_time_sec=time.perf_counter() - start_total,
            avg_decode_latency_ms=None,
            p50_decode_latency_ms=None,
            p95_decode_latency_ms=None,
            allocated_mb=snap["allocated_mb"],
            reserved_mb=snap["reserved_mb"],
            max_allocated_mb=snap["max_allocated_mb"],
            max_reserved_mb=snap["max_reserved_mb"],
            total_mb=snap["total_mb"],
            avg_final_seq_len=None,
            avg_num_compactions=None,
            avg_active_kv_ratio=None,
            estimated_capacity_gain_from_kv=None,
        )
    finally:
        del sessions
        del engine
        gc.collect()
        reset_cuda(torch)


def find_max(args, mode: str, cfg: SlimServeConfig) -> Dict[str, Any]:
    trials = []
    last_success = 0
    for n in range(args.start, args.max_sessions + 1):
        print(f"[trial] mode={mode} sessions={n}", flush=True)
        result = run_trial(args, mode, n, cfg)
        result_dict = asdict(result)
        print(json.dumps(result_dict, ensure_ascii=False), flush=True)
        trials.append(result_dict)
        if result.oom:
            break
        last_success = n
    return {"mode": mode, "max_successful_sessions": last_success, "trials": trials}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM-135M")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--max-sessions", type=int, default=8)
    parser.add_argument("--out", default="resident_concurrency_results.json")
    parser.add_argument("--min-context-len", type=int, default=1024)
    parser.add_argument("--prefix-protect", type=int, default=128)
    parser.add_argument("--recent-window", type=int, default=256)
    parser.add_argument("--compaction-threshold", type=float, default=0.30)
    parser.add_argument("--max-dead-per-round", type=float, default=0.05)
    parser.add_argument("--max-total-dead", type=float, default=0.35)
    args = parser.parse_args()

    cfg = SlimServeConfig(
        min_context_len=args.min_context_len,
        prefix_protect=args.prefix_protect,
        recent_window=args.recent_window,
        compaction_threshold=args.compaction_threshold,
        max_dead_per_round=args.max_dead_per_round,
        max_total_dead=args.max_total_dead,
        max_new_tokens=args.max_new_tokens,
    )
    baseline = find_max(args, "baseline", cfg)
    optimized = find_max(args, "optimized", cfg)
    b = baseline["max_successful_sessions"]
    o = optimized["max_successful_sessions"]
    summary = {
        "model": args.model,
        "context": args.context,
        "max_new_tokens": args.max_new_tokens,
        "baseline_max_sessions": b,
        "optimized_max_sessions": o,
        "capacity_gain": (o / b) if b else None,
        "baseline": baseline,
        "optimized": optimized,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
