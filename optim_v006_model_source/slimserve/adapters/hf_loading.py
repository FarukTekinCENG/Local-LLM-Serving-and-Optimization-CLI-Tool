from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict


def has_accelerate() -> bool:
    return importlib.util.find_spec("accelerate") is not None


def _cuda_memory_cap_mib(torch_module: Any, configured_mib: int, margin_mib: int) -> int:
    if configured_mib > 0:
        return configured_mib
    if not torch_module.cuda.is_available():
        return 0
    try:
        free_bytes, _total_bytes = torch_module.cuda.mem_get_info()
    except Exception:
        return 0
    free_mib = int(free_bytes // (1024 * 1024))
    return max(512, free_mib - max(0, margin_mib))


def _max_memory(
    torch_module: Any,
    *,
    device: str,
    hf_device_map: str,
    hf_gpu_memory_mib: int,
    hf_cpu_memory_mib: int,
    hf_gpu_memory_margin_mib: int,
) -> Dict[Any, str]:
    if device != "cuda" or hf_device_map != "auto":
        return {}
    memory: Dict[Any, str] = {}
    gpu_cap_mib = _cuda_memory_cap_mib(
        torch_module,
        int(hf_gpu_memory_mib),
        int(hf_gpu_memory_margin_mib),
    )
    if gpu_cap_mib > 0:
        memory[0] = f"{gpu_cap_mib}MiB"
    if int(hf_cpu_memory_mib) > 0:
        memory["cpu"] = f"{int(hf_cpu_memory_mib)}MiB"
    return memory


def build_hf_model_kwargs(
    *,
    torch_module: Any,
    device: str,
    dtype: Any,
    quantization: str = "none",
    hf_device_map: str = "auto",
    hf_gpu_memory_mib: int = 0,
    hf_cpu_memory_mib: int = 0,
    hf_gpu_memory_margin_mib: int = 768,
    hf_offload_folder: str = "",
) -> tuple[Dict[str, Any], bool]:
    model_kwargs: Dict[str, Any] = {"torch_dtype": dtype}
    quantization = quantization or "none"
    hf_device_map = hf_device_map or "auto"
    if hf_device_map not in {"auto", "gpu"}:
        raise ValueError(f"Unsupported hf_device_map: {hf_device_map}")

    use_device_map = device == "cuda" and torch_module.cuda.is_available() and has_accelerate()
    if quantization != "none":
        if device != "cuda":
            raise RuntimeError(f"{quantization} requires device='cuda'")
        use_device_map = True
        if quantization == "bnb-4bit":
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                llm_int8_enable_fp32_cpu_offload=hf_device_map == "auto",
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_module.float16,
            )
        elif quantization == "bnb-8bit":
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=hf_device_map == "auto",
            )
        elif quantization == "prequantized":
            model_kwargs.pop("quantization_config", None)
        else:
            raise ValueError(f"Unsupported hf_quantization: {quantization}")

    if use_device_map:
        model_kwargs["device_map"] = {"": 0} if hf_device_map == "gpu" else "auto"
        model_kwargs["low_cpu_mem_usage"] = True
        if hf_device_map == "auto":
            model_kwargs["offload_buffers"] = True
            max_memory = _max_memory(
                torch_module,
                device=device,
                hf_device_map=hf_device_map,
                hf_gpu_memory_mib=hf_gpu_memory_mib,
                hf_cpu_memory_mib=hf_cpu_memory_mib,
                hf_gpu_memory_margin_mib=hf_gpu_memory_margin_mib,
            )
            if max_memory:
                model_kwargs["max_memory"] = max_memory
            if hf_offload_folder:
                offload_path = Path(hf_offload_folder).expanduser()
                offload_path.mkdir(parents=True, exist_ok=True)
                model_kwargs["offload_folder"] = str(offload_path)
                model_kwargs["offload_state_dict"] = True

    return model_kwargs, use_device_map


def select_hf_input_device(model: Any, fallback_device: str):
    import torch

    def _normalize_device(value: Any):
        try:
            device = torch.device(value)
        except Exception:
            return None
        if device.type == "meta":
            return None
        return device

    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        values = list(device_map.values())
        if any(str(value) in {"cpu", "disk"} for value in values):
            cpu_device = _normalize_device("cpu")
            if cpu_device is not None:
                return cpu_device
        for value in values:
            text = str(value)
            if text.startswith("cuda") or isinstance(value, int):
                device = _normalize_device(value if not isinstance(value, int) else f"cuda:{value}")
                if device is not None:
                    return device
        for value in values:
            if str(value) == "disk":
                continue
            device = _normalize_device(value)
            if device is not None:
                return device

    try:
        embeddings = model.get_input_embeddings()
        first_embedding_param = next(embeddings.parameters())
        if first_embedding_param.device.type != "meta":
            return first_embedding_param.device
    except Exception:
        pass
    model_device = getattr(model, "device", None)
    if model_device is not None:
        try:
            device = torch.device(model_device)
            if device.type not in {"meta", "cuda"} or torch.cuda.is_available():
                return device
        except Exception:
            pass
    try:
        first_param = next(model.parameters())
        if first_param.device.type != "meta":
            return first_param.device
    except Exception:
        pass
    if fallback_device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cpu" if fallback_device == "cuda" else fallback_device)


def summarize_hf_device_placement(model: Any, input_device: Any | None = None) -> Dict[str, Any]:
    device_map = getattr(model, "hf_device_map", None)
    summary: Dict[str, Any] = {
        "input_device": str(input_device) if input_device is not None else "",
        "device_map_mode": "none",
        "device_counts": {},
        "offloaded_modules": [],
    }
    if not isinstance(device_map, dict):
        try:
            summary["single_device"] = str(next(model.parameters()).device)
        except Exception:
            summary["single_device"] = ""
        return summary

    summary["device_map_mode"] = "accelerate"
    counts: Dict[str, int] = {}
    offloaded = []
    for module_name, device in device_map.items():
        device_name = str(device)
        counts[device_name] = counts.get(device_name, 0) + 1
        if device_name in {"cpu", "disk"}:
            offloaded.append(module_name)
    summary["device_counts"] = counts
    summary["offloaded_modules"] = offloaded[:32]
    summary["offloaded_module_count"] = len(offloaded)
    return summary
