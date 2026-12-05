"""Metryki jakości odpowiedzi LLM na benchmarkach QA (sędzia LLM + reguły).

Moduły: data (benchmark + wyniki -> QAItem), judge (sędzia z cache), base (Metric, @register),
metrics/ (konkretne metryki), runner (uruchamianie i zapis), calibration (zgodność z człowiekiem).
CLI: python -m scripts.llm_metrics --help
"""
from .base import METRICS, Metric, register
from .data import Fact, QAItem, load_items
from .judge import make_judge
from .runner import get_metrics, run, save

__all__ = ["METRICS", "Metric", "register", "Fact", "QAItem", "load_items", "make_judge", "get_metrics",
           "run", "save"]
