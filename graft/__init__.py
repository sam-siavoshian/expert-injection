"""graft: put a frozen expert network inside a frozen language model through a small trained bridge."""
from .api import attach, ports, Grafted, DEFAULT_UNRELATED
from .llm import SplitLLM
from .bridge import ExpertSocket, Writer, SelectWriter, SelectGate, Reader, Gate, Graft
from . import solve

__all__ = ["attach", "ports", "Grafted", "SplitLLM", "ExpertSocket", "Writer", "SelectWriter", "SelectGate", "solve", "Reader", "Gate", "Graft", "DEFAULT_UNRELATED"]
__version__ = "0.1.0"
