"""Prompty LLM z thelpy_rag/config/prompts.yaml (jedno miejsce na wszystkie teksty promptów RAG)."""
from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

PROMPTS_PATH = Path(__file__).parent / "config" / "prompts.yaml"


@cache
def load_prompts(path: str | Path = PROMPTS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def prompts(section: str) -> dict:
    """Sekcja pliku YAML, np. prompts("qa")["system_pl"]."""
    return load_prompts()[section]
