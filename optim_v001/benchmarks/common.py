from __future__ import annotations

from typing import Dict


def require_runtime_deps():
    try:
        import numpy as np
        import torch
    except ImportError as exc:
        raise SystemExit(
            "Missing runtime dependencies. Run ./optim_v001/scripts/auto_install.sh first."
        ) from exc
    return np, torch


def cuda_sync(torch) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_cuda(torch) -> None:
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def cuda_snapshot(torch) -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "max_allocated_mb": 0.0,
            "max_reserved_mb": 0.0,
            "total_mb": 0.0,
        }

    cuda_sync(torch)
    props = torch.cuda.get_device_properties(0)
    return {
        "allocated_mb": torch.cuda.memory_allocated() / 1024**2,
        "reserved_mb": torch.cuda.memory_reserved() / 1024**2,
        "max_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "max_reserved_mb": torch.cuda.max_memory_reserved() / 1024**2,
        "total_mb": props.total_memory / 1024**2,
    }


def build_long_prompt(tokenizer, target_tokens: int) -> str:
    chunk = (
        "[DOC] SlimServe v001 kapasite testi. Proje hedefi uzun context inference "
        "sirasinda KV-cache footprint dusurmek, daha fazla resident session tasimak "
        "ve RoPE mutlak pozisyon semantigini bozmadan hard compaction yapmaktir. "
        "Metric: active_kv_ratio, resident_sessions, p95_latency. "
    )
    pieces = []
    while True:
        pieces.append(chunk)
        text = "\n".join(pieces)
        n = len(tokenizer(text, return_tensors="pt")["input_ids"][0])
        if n >= target_tokens:
            break
    return text + "\n\nSoru: SlimServe v001 hangi maliyeti azaltir?"
