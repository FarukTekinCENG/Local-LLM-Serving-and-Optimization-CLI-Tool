from __future__ import annotations

import gc
import hashlib
import importlib.util
import os
from pathlib import Path
from typing import Any, Dict


_DEFAULT_CPU_OFFLOAD_MIB = 8192


def has_accelerate() -> bool:
    return importlib.util.find_spec("accelerate") is not None


def _cuda_memory_cap_mib(torch_module: Any, configured_mib: int, margin_mib: int) -> int:
    if configured_mib > 0:
        return configured_mib
    if not torch_module.cuda.is_available():
        return 0
    try:
        torch_module.cuda.empty_cache()
    except Exception:
        pass
    try:
        free_bytes, _total_bytes = torch_module.cuda.mem_get_info()
    except Exception:
        return 0
    free_mib = int(free_bytes // (1024 * 1024))
    return max(512, free_mib - max(0, margin_mib))


def _default_cpu_memory_cap_mib(
    margin_mib: int = 1024,
    max_cap_mib: int = _DEFAULT_CPU_OFFLOAD_MIB,
) -> int:
    mem_available_mib = 0
    try:
        with Path("/proc/meminfo").open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    mem_available_mib = int(line.split()[1]) // 1024
                    break
    except Exception:
        mem_available_mib = 0
    if mem_available_mib <= 0:
        try:
            pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            mem_available_mib = pages * page_size // (1024 * 1024)
        except Exception:
            mem_available_mib = 0
    if mem_available_mib <= 0:
        return 0
    usable_mib = max(512, mem_available_mib - max(0, int(margin_mib)))
    return min(usable_mib, max(512, int(max_cap_mib)))


def _default_offload_folder(model_ref: str = "") -> str:
    digest = hashlib.sha1(model_ref.encode("utf-8")).hexdigest()[:12] if model_ref else "default"
    return str(Path.cwd() / ".cache" / "model-engine-hf-offload" / digest)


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
    cpu_cap_mib = int(hf_cpu_memory_mib)
    if cpu_cap_mib <= 0 and gpu_cap_mib > 0:
        cpu_cap_mib = _default_cpu_memory_cap_mib()
    if cpu_cap_mib > 0:
        memory["cpu"] = f"{cpu_cap_mib}MiB"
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
    model_ref: str = "",
) -> tuple[Dict[str, Any], bool]:
    model_kwargs: Dict[str, Any] = {"dtype": dtype}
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
            offload_path = Path(hf_offload_folder or _default_offload_folder(model_ref)).expanduser()
            offload_path.mkdir(parents=True, exist_ok=True)
            model_kwargs["offload_folder"] = str(offload_path)
            model_kwargs["offload_state_dict"] = True

    return model_kwargs, use_device_map


def hf_meta_parameter_counts(model: Any) -> tuple[int, int]:
    meta_count = 0
    total_count = 0
    try:
        for parameter in model.parameters():
            total_count += 1
            if bool(getattr(parameter, "is_meta", False)):
                meta_count += 1
    except Exception:
        return 0, 0
    return meta_count, total_count


def _clear_cuda_cache_if_available() -> None:
    gc.collect()
    try:
        import torch
    except Exception:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _is_usable_meta_offload_model(model: Any, meta_count: int, total_count: int) -> bool:
    if meta_count == 0:
        return True
    if total_count <= 0 or meta_count >= total_count:
        return False
    device_map = getattr(model, "hf_device_map", None)
    return isinstance(device_map, dict) and "disk" in {str(device) for device in device_map.values()}


def _auto_disk_fallback_kwargs(model_kwargs: Dict[str, Any], model_ref: str) -> Dict[str, Any]:
    fallback = dict(model_kwargs)
    fallback["device_map"] = "auto"
    fallback["low_cpu_mem_usage"] = True
    fallback["offload_buffers"] = True
    fallback["offload_state_dict"] = True
    max_memory = dict(fallback.get("max_memory") or {})
    cpu_cap_mib = _default_cpu_memory_cap_mib()
    if cpu_cap_mib > 0:
        max_memory["cpu"] = f"{cpu_cap_mib}MiB"
    offload_path = Path(str(fallback.get("offload_folder") or _default_offload_folder(model_ref))).expanduser()
    offload_path.mkdir(parents=True, exist_ok=True)
    fallback["offload_folder"] = str(offload_path)
    fallback["max_memory"] = max_memory
    return fallback


def load_hf_causal_lm_with_fallback(
    model_cls: Any,
    model_ref: str,
    model_kwargs: Dict[str, Any],
    *,
    trust_remote_code: bool = True,
) -> tuple[Any, bool]:
    kwargs = dict(model_kwargs)
    if trust_remote_code:
        kwargs.setdefault("trust_remote_code", True)
    model = model_cls.from_pretrained(model_ref, **kwargs)
    meta_count, total_count = hf_meta_parameter_counts(model)
    if _is_usable_meta_offload_model(model, meta_count, total_count):
        return model, False

    if kwargs.get("device_map") != "auto":
        raise RuntimeError(
            "HF model loaded with unmaterialized meta parameters "
            f"({meta_count}/{total_count}); device_map={kwargs.get('device_map')!r}"
        )

    del model
    _clear_cuda_cache_if_available()
    fallback_kwargs = _auto_disk_fallback_kwargs(kwargs, model_ref)
    model = model_cls.from_pretrained(model_ref, **fallback_kwargs)
    fallback_meta_count, fallback_total_count = hf_meta_parameter_counts(model)
    if not _is_usable_meta_offload_model(model, fallback_meta_count, fallback_total_count):
        raise RuntimeError(
            "HF model stayed fully on meta tensors after disk-offload fallback "
            f"({fallback_meta_count}/{fallback_total_count}); original_meta={meta_count}/{total_count}"
        )
    return model, True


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
