from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Generator
from dataclasses import dataclass

@dataclass
class GenerateResult:
    text: str
    tokens_generated: int
    tokens_prompt: int
    elapsed_sec: float
    tokens_per_sec: float
    active_kv_ratio: float  # after compaction

class BaseAdapter(ABC):
    @abstractmethod
    def load(self) -> None:
        pass

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        session_id: Optional[str]
    ) -> GenerateResult:
        pass

    @abstractmethod
    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        session_id: Optional[str]
    ) -> Generator[str, None, None]:
        pass

    @abstractmethod
    def get_memory_stats(self) -> Dict[str, Any]:
        pass

    @abstractmethod
    def unload(self) -> None:
        pass
