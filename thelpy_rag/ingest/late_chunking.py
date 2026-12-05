"""Late chunking (Günther i in., 2024): najpierw embeddingi tokenów całej sesji, potem mean-pool po chunku.

Tokeny chunka "widzą" kontekst sesji (atencja przez cały tekst okna), więc embedding chunka zawiera
informację spoza niego — bez duplikowania tekstu jak przy overlapie.

Sesja dłuższa niż okno (8k tokenów, 6 GB VRAM) jest dzielona na makro-okna po `window_tokens`
z overlapem `window_overlap`; chunk jest liczony w tym oknie, w którym leży najbardziej centralnie.
Rozmiar okna = ile kontekstu "widzi" chunk; to istotny parametr (dla bge-m3 / Qwena większe okno
rozmywa embedding, jina-v3 — trenowana pod late chunking — zyskuje).
Wymaga `chunk.extra["char_span"]` (pozycja w chunking.render_session(session)[0]).
"""
from __future__ import annotations

import numpy as np

from ..embeddings.hf import HFEmbedder


def default_overlap(window_tokens: int) -> int:
    """Overlap okien >= najdłuższy chunk (512 tokenów bge ≈ 650 Qwena), żeby każdy chunk zmieścił się w oknie."""
    return 1024 if window_tokens > 2048 else window_tokens * 3 // 4


def macro_windows(embedder: HFEmbedder, full_text: str, window_tokens: int = 4096,
                  window_overlap: int | None = None) -> list[tuple[int, int]]:
    """Zakresy znakowe okien po <= window_tokens tokenów modelu (bez tokenów specjalnych)."""
    window_overlap = default_overlap(window_tokens) if window_overlap is None else window_overlap
    offs = embedder.tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    size = min(window_tokens, embedder.spec.max_length) - 16   # zapas na tokeny specjalne / prefiks
    step = size - window_overlap
    windows = []
    for start in range(0, len(offs), step):
        end = min(start + size, len(offs))
        windows.append((offs[start][0], offs[end - 1][1]))
        if end >= len(offs):
            break
    return windows


def _pick_window(span: tuple[int, int], windows: list[tuple[int, int]]) -> int:
    c0, c1 = span
    inside = [i for i, (a, b) in enumerate(windows) if a <= c0 and c1 <= b]
    if inside:   # najbardziej centralnie = największy margines do krawędzi okna
        return max(inside, key=lambda i: min(c0 - windows[i][0], windows[i][1] - c1))
    return max(range(len(windows)), key=lambda i: min(c1, windows[i][1]) - max(c0, windows[i][0]))


def late_chunk_embeddings(embedder: HFEmbedder, full_text: str, chunks: list, window_tokens: int = 4096,
                          window_overlap: int | None = None) -> np.ndarray:
    """Macierz [n_chunks, dim] (L2) — mean-pool embeddingów tokenów leżących w char_span chunka."""
    windows = macro_windows(embedder, full_text, window_tokens, window_overlap)
    picks = [_pick_window(tuple(c.extra["char_span"]), windows) for c in chunks]
    out = [None] * len(chunks)
    for w in sorted(set(picks)):
        a, b = windows[w]
        hidden, offsets = embedder.token_embeddings(full_text[a:b])
        starts = np.array([s + a if s >= 0 else -1 for s, _ in offsets])
        ends = np.array([e + a if s >= 0 else -1 for s, e in offsets])
        for i in (i for i, p in enumerate(picks) if p == w):
            c0, c1 = chunks[i].extra["char_span"]
            mask = (starts >= 0) & (ends > c0) & (starts < c1)   # tokeny zachodzące na chunk
            if not mask.any():
                raise ValueError(f"Chunk {chunks[i].chunk_id} nie ma tokenów w oknie {w}")
            v = hidden[mask].mean(0)
            out[i] = v / (np.linalg.norm(v) or 1.0)
    return np.stack(out).astype(np.float32)
