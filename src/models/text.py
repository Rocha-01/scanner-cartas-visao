"""Normalização de texto para comparar o resultado do OCR com os nomes do catálogo."""

from __future__ import annotations

import re
import unicodedata

_SPACES = re.compile(r"\s+")
_ALLOWED = re.compile(r"[^\w\s'\-,:!?./&]", re.UNICODE)
_QUOTES = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'", "“": '"', "”": '"', "—": "-", "–": "-", "|": " "})


def normalize(text: str) -> str:
    """Minúsculas, sem acentos e com espaços simples ("Anel Solar" == "anel  solar" == "ANEL SOLAR")."""
    text = text.replace("Æ", "Ae").replace("æ", "ae").translate(_QUOTES)
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return _SPACES.sub(" ", without_marks.lower()).strip()


def compact(text: str) -> str:
    """Só letras e dígitos: ignora pontuação e espaços que o OCR costuma errar."""
    return "".join(ch for ch in normalize(text) if ch.isalnum())


def clean_ocr(raw: str) -> str:
    """Remove ruído típico do OCR (símbolos, aspas tortas, espaços repetidos). Não corrige letras."""
    text = unicodedata.normalize("NFC", raw).translate(_QUOTES)
    text = _ALLOWED.sub(" ", text)
    text = re.sub(r"_+", " ", text)
    text = _SPACES.sub(" ", text).strip()
    return text.strip(" '-,.:!?/&")


def _is_junk(token: str) -> bool:
    letters = sum(ch.isalpha() for ch in token)
    return len(token) <= 3 or letters < len(token)


def query_variants(text: str) -> list[str]:
    """Texto completo e prefixos: o OCR às vezes junta ao nome os símbolos do custo de mana ("Raio 7").

    Um prefixo só é usado se TODAS as palavras descartadas parecerem ruído (curtas ou com dígitos).
    """
    words = text.split()
    out: list[str] = []
    for n in range(len(words), 0, -1):
        if not all(_is_junk(w) for w in words[n:]):
            break
        q = " ".join(words[:n])
        if len(compact(q)) >= 3 and q not in out:
            out.append(q)
    return out
