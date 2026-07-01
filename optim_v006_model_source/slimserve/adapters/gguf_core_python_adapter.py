from __future__ import annotations

from .llama_server_adapter import LlamaServerAdapter
from ..gguf_modes import OPTIM_GGUF_CORE_PYTHON


class GGUFCorePythonAdapter(LlamaServerAdapter):
    """
    Current production GGUF mode.

    This keeps the existing Python-managed integration that starts a local
    CUDA llama.cpp `llama-server` process and applies runtime profiles around it.
    """

    engine_mode = OPTIM_GGUF_CORE_PYTHON

    def get_memory_stats(self):
        stats = super().get_memory_stats()
        stats["gguf_engine_mode"] = self.engine_mode
        stats["gguf_engine_mode_effective"] = self.engine_mode
        return stats
