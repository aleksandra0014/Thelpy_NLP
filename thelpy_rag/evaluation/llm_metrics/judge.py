"""Sędzia LLM ze strukturalnym wyjściem (JSON Schema) i cache na dysku.

Backendy:
  gemini — Gemini API (REST, klucz w GEMINI_API_KEY). Dla sesji testowych / niereale.
  ollama — lokalnie, domyślnie gemma3:12b. Dla prawdziwych sesji (dane nie opuszczają komputera).

Sędzia powinien być z innej rodziny niż oceniane modele (qwen, bielik), żeby nie faworyzował swojego.
Każde wywołanie jest cache'owane po sha(backend, model, system, prompt, schema): ponowne uruchomienie
tych samych ocen nic nie kosztuje, a zmiana promptu metryki automatycznie unieważnia cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path

import requests

from ... import config

CACHE_DIR = Path(os.environ.get("JUDGE_CACHE_DIR", "data/judge_cache"))
DEFAULT_MODELS = {"gemini": os.environ.get("JUDGE_GEMINI_MODEL", "gemini-3.5-flash"),
                  "ollama": os.environ.get("JUDGE_OLLAMA_MODEL", "gemma3:12b")}
# domyślny limit zapytań na minutę (darmowy plan Gemini: 5); po włączeniu billingu: JUDGE_GEMINI_RPM=0
DEFAULT_RPM = {"gemini": float(os.environ.get("JUDGE_GEMINI_RPM", "5")) or None, "ollama": None}


class JudgeError(RuntimeError):
    pass


class JudgeTruncated(JudgeError):
    """Odpowiedź ucięta na limicie tokenów (zwykle zapętlenie przy wymuszonym JSON-ie). Przy temperature 0
    ponowienie da to samo, więc nie ponawiamy."""


class Judge(ABC):
    backend: str

    def __init__(self, model: str | None = None, cache_dir: Path | str | None = CACHE_DIR, retries: int = 8,
                 rpm: float | None = None, log=print):
        """rpm: maks. zapytań na minutę (np. 5 na darmowym planie Gemini); None = bez ograniczenia."""
        self.model = model or DEFAULT_MODELS[self.backend]
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.retries = retries
        self.min_interval = 60.0 / rpm if rpm else 0.0
        self.log = log
        self._last_call = 0.0
        self.calls = self.cache_hits = 0

    @property
    def name(self) -> str:
        return f"{self.backend}:{self.model}"

    def ask(self, prompt: str, schema: dict, system: str | None = None) -> dict:
        """Jedno wywołanie sędziego -> dict zgodny ze schema."""
        key = hashlib.sha256(json.dumps([self.backend, self.model, system, prompt, schema],
                                        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["output"]
        out = self._with_retries(prompt, schema, system)
        missing = [k for k in schema.get("required", []) if k not in out]
        if missing:
            raise JudgeError(f"{self.name}: brak pól {missing} w odpowiedzi {out}")
        self.calls += 1
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"judge": self.name, "system": system, "prompt": prompt, "output": out},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
        return out

    def _with_retries(self, prompt, schema, system) -> dict:
        err = None
        for attempt in range(self.retries):
            wait = self._last_call + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                return self._call(prompt, schema, system)
            except JudgeTruncated:
                raise
            except (requests.RequestException, json.JSONDecodeError, KeyError, JudgeError) as e:
                err = e
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status == 429:
                    if re.search(r"per ?day|PerDay", str(e), re.I):
                        break   # dzienny limit — czekanie nic nie da; postęp jest w cache, wznowisz jutro
                    delay = retry_delay(str(e)) or 30.0
                    self.log(f"  limit zapytań ({self.name}), czekam {delay:.0f} s…")
                    time.sleep(delay + 1)
                    continue
                if status is not None and status < 500:
                    break   # błąd klienta (zły klucz, zły model) — ponawianie nic nie da
                time.sleep(min(2 ** attempt * 2, 60))
        raise JudgeError(f"{self.name}: {err}") from err

    @abstractmethod
    def _call(self, prompt: str, schema: dict, system: str | None) -> dict: ...


def retry_delay(message: str) -> float | None:
    """Czas oczekiwania z komunikatu 429 ("Please retry in 28.48s" / retryDelay "28s")."""
    m = re.search(r"retry in ([\d.]+)\s*s", message, re.I) or re.search(r"retryDelay\W+([\d.]+)s", message)
    return float(m.group(1)) if m else None


class OllamaJudge(Judge):
    backend = "ollama"

    def __init__(self, model=None, url: str = config.OLLAMA_URL, num_ctx: int | None = None, **kw):
        super().__init__(model, **kw)
        self.url = url.rstrip("/")
        self.num_ctx = num_ctx or config.JUDGE_OLLAMA_NUM_CTX

    def _call(self, prompt, schema, system):
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        r = requests.post(f"{self.url}/api/chat", timeout=600, json={
            "model": self.model, "messages": messages, "stream": False, "format": schema, "think": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx}})
        r.raise_for_status()
        body = r.json()
        if body.get("done_reason") == "length":
            raise JudgeTruncated(f"{self.name}: odpowiedź ucięta na limicie tokenów (num_ctx={self.num_ctx}, "
                                 f"prompt: {body.get('prompt_eval_count')}, wygenerowano: {body.get('eval_count')}); "
                                 "model się zapętlił albo kontekst jest za mały (JUDGE_OLLAMA_NUM_CTX)")
        return json.loads(body["message"]["content"])


class GeminiJudge(Judge):
    backend = "gemini"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model=None, api_key: str | None = None, **kw):
        super().__init__(model, **kw)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise JudgeError("brak klucza: ustaw GEMINI_API_KEY")

    def _call(self, prompt, schema, system):
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                     "responseJsonSchema": schema}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        r = requests.post(self.URL.format(model=self.model), json=body, timeout=300,
                          headers={"x-goog-api-key": self.api_key})
        if not r.ok:   # komunikat z API (np. model wycofany, przekroczony limit) zamiast samego kodu HTTP
            try:
                msg = r.json()["error"]["message"]
            except (ValueError, KeyError):
                msg = r.text[:300]
            raise requests.HTTPError(f"{r.status_code}: {msg}", response=r)
        cand = r.json()["candidates"][0]
        text = "".join(p.get("text", "") for p in cand["content"]["parts"] if not p.get("thought"))
        return json.loads(text)


BACKENDS = {"gemini": GeminiJudge, "ollama": OllamaJudge}


def make_judge(backend: str, model: str | None = None, **kw) -> Judge:
    return BACKENDS[backend](model, **kw)
