"""SlimServe — High-performance inference engine for open-source models."""
from .engine import Engine
from .config import EngineConfig
__version__ = "0.6.0"
__all__ = ["Engine", "EngineConfig"]
