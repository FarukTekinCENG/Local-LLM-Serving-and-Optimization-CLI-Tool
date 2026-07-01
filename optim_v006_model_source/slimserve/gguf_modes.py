from __future__ import annotations

OPTIM_GGUF_CORE_PYTHON = "optim_gguf_core_python"
OPTIM_GGUF_CORE_CPP = "optim_gguf_core_cpp"

GGUF_ENGINE_MODES = (
    OPTIM_GGUF_CORE_PYTHON,
    OPTIM_GGUF_CORE_CPP,
)


def validate_gguf_engine_mode(mode: str) -> str:
    normalized = str(mode or "").strip()
    if normalized not in GGUF_ENGINE_MODES:
        choices = ", ".join(GGUF_ENGINE_MODES)
        raise ValueError(f"Unknown gguf_engine_mode: {mode!r}. Expected one of: {choices}")
    return normalized


def is_cpp_gguf_engine_mode(mode: str) -> bool:
    return validate_gguf_engine_mode(mode) == OPTIM_GGUF_CORE_CPP
