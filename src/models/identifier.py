"""Etapa 4 (parte 2) e etapa 5: OCR do nome da carta e interpretação da saída.

carta corrigida -> recorte da faixa do nome (ROI) -> pré-processamento -> OCR -> busca no catálogo
-> nível de confiança (ALTA / MÉDIA / BAIXA / NENHUMA).

O resultado é sempre uma SUGESTÃO: um nome só é exibido como identificado com confiança ALTA ou MÉDIA.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

from ..preprocessing.ocr_prep import prepare_name_roi
from .catalog import CardCatalog, Match
from .ocr import OcrError, OcrResult, Tesseract
from .text import clean_ocr, compact, query_variants

# Faixa do nome na carta corrigida (frações da largura/altura). Medido em cartas reais no JARVIS-MTG.
NAME_TOP, NAME_BOTTOM = 0.047, 0.100
NAME_LEFT = 0.055
NAME_RIGHTS = (0.80, 0.70)      # o custo de mana fica à direita; o 2º recorte o exclui com mais folga


class Level(Enum):
    HIGH = "ALTA"       # nome exato no catálogo e OCR confiante
    MEDIUM = "MÉDIA"    # nome muito parecido com um único candidato claro
    LOW = "BAIXA"       # candidatos fracos ou ambíguos -> não identificada
    NONE = "NENHUMA"    # nada legível / OCR desligado


@dataclass
class Identification:
    level: Level
    message: str
    ocr_text: str = ""
    ocr_confidence: float = -1.0
    candidates: list[Match] = field(default_factory=list)
    name_roi: np.ndarray | None = None          # recorte colorido da faixa do nome
    ocr_input: np.ndarray | None = None         # imagem binarizada enviada ao OCR
    upside_down: bool = False
    elapsed_ms: float = 0.0

    @property
    def best(self) -> Match | None:
        return self.candidates[0] if self.candidates and self.level in (Level.HIGH, Level.MEDIUM) else None

    @property
    def label(self) -> str:
        b = self.best
        if b is None:
            return "não identificada"
        return b.card.name_pt if b.language == "pt" and b.card.name_pt else b.card.name_en


def name_roi_rect(right: float = NAME_RIGHTS[0], w: int = 630, h: int = 880) -> tuple[int, int, int, int]:
    """Retângulo (x0, y0, x1, y1) da faixa do nome no espaço da carta corrigida."""
    return int(NAME_LEFT * w), int(NAME_TOP * h), int(right * w), int(NAME_BOTTOM * h)


MIN_FUZZY_CHARS = 5     # textos curtos ("mm o") casam por acaso com nomes curtos ("Mó"): nunca passam de BAIXA


def classify(ocr_conf: float, matches: list[Match], min_score: float, text: str = "") -> Level:
    if not matches:
        return Level.NONE
    best = matches[0]
    second = matches[1].score if len(matches) > 1 else 0.0
    if best.exact and ocr_conf >= 60:
        return Level.HIGH
    if not best.exact and text and len(compact(text)) < MIN_FUZZY_CHARS:
        return Level.LOW
    if best.exact or (best.score >= max(min_score, 0.85) and best.score - second >= 0.08):
        return Level.MEDIUM
    if best.score >= min_score and best.score - second >= 0.12:
        return Level.MEDIUM
    return Level.LOW


class CardIdentifier:
    def __init__(self, catalog: CardCatalog | None, ocr: Tesseract | None):
        self.catalog = catalog
        self.ocr = ocr

    @property
    def available(self) -> bool:
        return self.catalog is not None and self.ocr is not None

    def identify(self, card: np.ndarray, min_score: float = 0.72) -> Identification:
        t0 = time.perf_counter()
        if not self.available:
            return Identification(Level.NONE, "OCR ou catálogo indisponível.")
        best: Identification | None = None
        # 1º a carta em pé; se não der certo, girada 180° (carta de cabeça para baixo na mesa).
        for upside_down in (False, True):
            img = cv2.rotate(card, cv2.ROTATE_180) if upside_down else card
            for right in NAME_RIGHTS:
                r = self._read(img, right, min_score)
                r.upside_down = upside_down
                if best is None or _rank(r) > _rank(best):
                    best = r
                if best.level == Level.HIGH:
                    break
            if best.level in (Level.HIGH, Level.MEDIUM):
                break
        assert best is not None
        best.elapsed_ms = (time.perf_counter() - t0) * 1000
        return best

    def _read(self, card: np.ndarray, right: float, min_score: float) -> Identification:
        x0, y0, x1, y1 = name_roi_rect(right, card.shape[1], card.shape[0])
        roi = card[y0:y1, x0:x1]
        stages = prepare_name_roi(roi)
        best = Identification(Level.NONE, "Nenhum texto legível na faixa do nome.", name_roi=roi,
                              ocr_input=stages.get("binary"))
        for key in ("binary", "sharp"):
            try:
                ocr: OcrResult = self.ocr.read_line(stages[key])
            except OcrError as e:
                return Identification(Level.NONE, f"Erro no OCR: {e}", name_roi=roi)
            text = clean_ocr(ocr.text)
            if len(compact(text)) < 3:
                continue
            matches: list[Match] = []
            query = text
            for q in query_variants(text):
                matches, query = self.catalog.search(q), q
                if matches and matches[0].exact:
                    break
            level = classify(ocr.confidence, matches, min_score, query)
            msg = {
                Level.HIGH: "Nome encontrado no catálogo.",
                Level.MEDIUM: "Nome provável (confira).",
                Level.LOW: "Texto lido, mas sem candidato confiável no catálogo.",
                Level.NONE: "Texto lido não corresponde a nenhuma carta.",
            }[level]
            r = Identification(level, msg, text, ocr.confidence, matches, roi, stages[key])
            if _rank(r) > _rank(best):
                best = r
            if level == Level.HIGH:
                break
        return best


def better(a: Identification | None, b: Identification) -> Identification:
    """A melhor de duas leituras da mesma carta (usado no vídeo, onde a carta é lida mais de uma vez)."""
    return b if a is None or _rank(b) >= _rank(a) else a


def _rank(r: Identification) -> tuple[int, float]:
    order = {Level.NONE: 0, Level.LOW: 1, Level.MEDIUM: 2, Level.HIGH: 3}
    return order[r.level], r.candidates[0].score if r.candidates else 0.0
