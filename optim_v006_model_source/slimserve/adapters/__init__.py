"""SlimServe adapters package."""
from .base import BaseAdapter, GenerateResult
from .hf_adapter import HFAdapter
from .gguf_adapter import GGUFAdapter, resolve_gguf_path
from .llama_server_adapter import LlamaServerAdapter

__all__ = [
    "BaseAdapter",
    "GenerateResult",
    "HFAdapter",
    "GGUFAdapter",
    "LlamaServerAdapter",
    "resolve_gguf_path",
]
