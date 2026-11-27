"""Métricas de OCR: distância de Levenshtein e taxa de erro de caracteres (CER)."""

from __future__ import annotations

from ..models.text import normalize


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(predicted: str, truth: str) -> float:
    """Character Error Rate = edições / caracteres da verdade (após normalizar caixa e acentos). 0 = perfeito."""
    p, t = normalize(predicted), normalize(truth)
    if not t:
        return 0.0 if not p else 1.0
    return levenshtein(p, t) / len(t)
