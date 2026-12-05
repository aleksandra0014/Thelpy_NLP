"""Embeddingi dense przez Hugging Face (torch) — do ewaluacji i late chunkingu.

W odróżnieniu od OllamaEmbedder daje też embeddingi tokenów (`token_embeddings`), czego wymaga
late chunking. Jeden interfejs dla trzech modeli; pooling i instrukcje zgodne z kartami modeli:

  bge-m3        BAAI/bge-m3                CLS, query bez instrukcji
  jina-v3       jinaai/jina-embeddings-v3  mean, adaptery LoRA retrieval.query / retrieval.passage
  qwen3-0.6b    Qwen/Qwen3-Embedding-0.6B  ostatni token (lewy padding), query z "Instruct: ...\\nQuery: "
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .. import config


@dataclass(frozen=True)
class ModelSpec:
    hf_name: str
    pooling: str                 # cls | mean | last
    max_length: int
    query_template: str = "{q}"  # {q} = pytanie, {instruction} = config.QUERY_INSTRUCTION
    trust_remote_code: bool = False
    late_note: str = ""          # zastrzeżenie do late chunkingu (raport)


MODELS = {
    "bge-m3": ModelSpec("BAAI/bge-m3", "cls", 8192,
                        late_note="late: mean-pool tokenów zamiast CLS (model trenowany na CLS)"),
    "jina-v3": ModelSpec("jinaai/jina-embeddings-v3", "mean", 8192, trust_remote_code=True,
                         late_note="late: natywnie wspierane (mean pooling)"),
    "qwen3-0.6b": ModelSpec("Qwen/Qwen3-Embedding-0.6B", "last", 32768,
                            query_template="Instruct: {instruction}\nQuery: {q}",
                            late_note="late: model causal — token widzi tylko kontekst z lewej"),
}


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class HFEmbedder:
    """embed_documents / embed_query zwracają wektory znormalizowane L2 (np.ndarray float32)."""

    def __init__(self, name: str, device: str | None = None, batch_size: int = 16,
                 doc_max_length: int = 1024):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if name not in MODELS:
            raise ValueError(f"Nieznany model '{name}' — dostępne: {', '.join(MODELS)}")
        self.name, self.spec = name, MODELS[name]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.batch_size = batch_size
        self.doc_max_length = doc_max_length

        t0 = time.perf_counter()
        kw = {"trust_remote_code": True} if self.spec.trust_remote_code else {}
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.spec.hf_name, **kw, **({"padding_side": "left"} if self.spec.pooling == "last" else {}))
        self.model = AutoModel.from_pretrained(self.spec.hf_name, dtype=self.dtype, **kw).to(self.device).eval()
        self._jina_tasks = getattr(self.model, "_adaptation_map", None)   # jina-v3: {task: id adaptera}
        self._jina_prompts = (getattr(self.model.config, "task_instructions", None) or {}) if self._jina_tasks else {}
        _sync()
        self.load_seconds = time.perf_counter() - t0

    # --- forward -------------------------------------------------------------
    def _forward(self, enc: dict, task: str | None):
        import torch
        kw = {}
        if self._jina_tasks is not None and task:
            kw["adapter_mask"] = torch.full((enc["input_ids"].shape[0],), self._jina_tasks[task],
                                            dtype=torch.int32, device=self.device)
        with torch.inference_mode():
            out = self.model(**enc, **kw)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    def _pool(self, hidden, mask):
        import torch
        if self.spec.pooling == "cls":
            v = hidden[:, 0]
        elif self.spec.pooling == "mean":
            m = mask.unsqueeze(-1).to(hidden.dtype)
            v = (hidden * m).sum(1) / m.sum(1).clamp(min=1)
        else:  # last — lewy padding, więc ostatnia pozycja to ostatni token
            v = hidden[:, -1]
        return torch.nn.functional.normalize(v.float(), dim=-1)

    def _jina_prefix(self, task: str | None) -> str:
        return self._jina_prompts.get(task, "") if task else ""

    def _encode(self, texts: list[str], task: str | None, max_length: int) -> np.ndarray:
        prefix = self._jina_prefix(task)
        texts = [prefix + t for t in texts]
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))   # mniej paddingu
        out = [None] * len(texts)
        for i in range(0, len(order), self.batch_size):
            idx = order[i:i + self.batch_size]
            enc = self.tokenizer([texts[j] for j in idx], padding=True, truncation=True,
                                 max_length=max_length, return_tensors="pt").to(self.device)
            vecs = self._pool(self._forward(enc, task), enc["attention_mask"]).cpu().numpy()
            for j, v in zip(idx, vecs):
                out[j] = v
        return np.stack(out).astype(np.float32)

    # --- API -----------------------------------------------------------------
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "retrieval.passage", self.doc_max_length)

    def embed_queries(self, queries: list[str], instruction: str = config.QUERY_INSTRUCTION) -> np.ndarray:
        qs = [self.spec.query_template.format(q=q, instruction=instruction) for q in queries]
        return self._encode(qs, "retrieval.query", 512)

    def embed_query(self, query: str, instruction: str = config.QUERY_INSTRUCTION) -> np.ndarray:
        return self.embed_queries([query], instruction)[0]

    def token_embeddings(self, text: str, task: str = "retrieval.passage") -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Embeddingi ostatniej warstwy dla każdego tokenu tekstu + pozycje znakowe tokenów w `text`.
        Tokeny specjalne / prefiks instrukcji mają offset (-1, -1)."""
        prefix = self._jina_prefix(task)
        enc = self.tokenizer(prefix + text, return_offsets_mapping=True, truncation=True,
                             max_length=self.spec.max_length, return_tensors="pt")
        offsets = [(a - len(prefix), b - len(prefix)) if b > a and a >= len(prefix) else (-1, -1)
                   for a, b in enc.pop("offset_mapping")[0].tolist()]
        enc = enc.to(self.device)
        hidden = self._forward(enc, task)[0].float().cpu().numpy()
        return hidden, offsets

    def dimension(self) -> int:
        return int(self.embed_documents(["test"]).shape[1])

    def close(self):
        """Zwalnia VRAM (przed załadowaniem kolejnego modelu)."""
        import gc
        import torch
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
