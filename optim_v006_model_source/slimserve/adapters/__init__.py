"""SlimServe adapters package."""
from .base import BaseAdapter, GenerateResult
from .hf_adapter import HFAdapter
from .gguf_adapter import GGUFAdapter, resolve_gguf_path

__all__ = ["BaseAdapter", "GenerateResult", "HFAdapter", "GGUFAdapter", "resolve_gguf_path"]
