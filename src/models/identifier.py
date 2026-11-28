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
# Deslocamentos verticais extras da faixa: o contorno achado numa foto real pode ser a borda da carta, a moldura
# interna (faixa mais para cima) ou incluir a margem da foto/escaneamento (faixa mais para baixo).
NAME_WINDOWS = ((0.017, 0.070), (0.077, 0.130), (0.0, 0.100))   # (topo, base) alternativos da faixa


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
    roi_rect: tuple[int, int, int, int] | None = None   # faixa lida, em coordenadas da carta corrigida

    @property
    def best(self) -> Match | None:
        return self.candidates[0] if self.candidates and self.level in (Level.HIGH, Level.MEDIUM) else None

    @property
    def label(self) -> str:
        b = self.best
        if b is None:
            return "não identificada"
        return b.matched_name          # nome como aparece na carta (a face lida, no idioma lido)


def name_roi_rect(right: float = NAME_RIGHTS[0], w: int = 630, h: int = 880,
                  window: tuple[float, float] = (NAME_TOP, NAME_BOTTOM)) -> tuple[int, int, int, int]:
    """Retângulo (x0, y0, x1, y1) da faixa do nome no espaço da carta corrigida."""
    return int(NAME_LEFT * w), int(window[0] * h), int(right * w), int(window[1] * h)


MIN_FUZZY_CHARS = 6     # textos curtos ("mm o", "E x STO") casam por acaso com nomes curtos: nunca passam de BAIXA
MIN_EXACT_WEAK = 6      # nome exato mas OCR pouco confiante: só vale como MÉDIA se tiver ao menos 6 letras
MIN_FUZZY_NAME = 8      # casamento APROXIMADO só vale para nomes com ≥ 8 letras: "Oready" (pedaço de "Forgeborn
                        # Oreads") casava com a face "Ready" (0,91) — nomes curtos casam por acaso com fragmentos


FLIP_SCORE = 0.30      # orientation_score acima disso: carta provavelmente de cabeça para baixo


def orientation_score(warped: np.ndarray) -> float:
    """> 0 quando a carta corrigida parece estar de cabeça para baixo (sem OCR, ~1 ms).

    Numa carta em pé a caixa de texto (clara e pouco saturada) fica na metade de baixo e a arte em cima. Mede a
    fração de pixels "de caixa de texto" (entre os 30 % mais claros da carta e com pouca saturação) na faixa de cima
    menos na de baixo. Fotos reais identificadas: cartas em pé de -0,75 a -0,25 (uma exceção, arte clara: +0,24);
    a carta da câmera de cabeça para baixo: +0,55.
    """
    hsv = cv2.cvtColor(warped[::4, ::4], cv2.COLOR_BGR2HSV)     # 1/16 dos pixels basta para uma fração
    v, s = hsv[..., 2], hsv[..., 1]
    like = (v >= np.percentile(v, 70)) & (s < 90)
    h, w = like.shape
    m = w // 10
    top = like[int(0.10 * h):int(0.40 * h), m:w - m].mean()
    bottom = like[int(0.60 * h):int(0.90 * h), m:w - m].mean()
    return float(top - bottom)


def classify(ocr_conf: float, matches: list[Match], min_score: float, text: str = "") -> Level:
    if not matches:
        return Level.NONE
    best = matches[0]
    second = matches[1].score if len(matches) > 1 else 0.0
    if best.exact and ocr_conf >= 60:
        return Level.HIGH
    if not best.exact and text and len(compact(text)) < MIN_FUZZY_CHARS:
        return Level.LOW
    if best.exact and len(compact(best.matched_name)) < MIN_EXACT_WEAK:
        return Level.LOW        # ex.: "FARDO" lido de uma carta borrada — palavra curta e OCR inseguro
    if not best.exact and len(compact(best.matched_name)) < MIN_FUZZY_NAME:
        return Level.LOW
    if best.exact or (best.score >= max(min_score, 0.85) and best.score - second >= 0.08):
        return Level.MEDIUM
    if best.score >= min_score and best.score - second >= 0.12:
        return Level.MEDIUM
    return Level.LOW


_MESSAGES = {
    Level.HIGH: "Nome encontrado no catálogo.",
    Level.MEDIUM: "Nome provável (confira).",
    Level.LOW: "Texto lido, mas sem candidato confiável no catálogo.",
    Level.NONE: "Texto lido não corresponde a nenhuma carta.",
}
TITLE_BAND = 0.20        # faixa superior da carta corrigida onde o título é procurado (fração da altura)


class CardIdentifier:
    def __init__(self, catalog: CardCatalog | None, ocr: Tesseract | None):
        self.catalog = catalog
        self.ocr = ocr

    @property
    def available(self) -> bool:
        return self.catalog is not None and self.ocr is not None

    N_STAGES = 4

    def _plan(self, card: np.ndarray, min_score: float):
        """Tentativas (de cabeça para baixo?, função), da mais barata/provável à mais cara, agrupadas em etapas."""
        up, down = card, cv2.rotate(card, cv2.ROTATE_180)
        return [
            # etapa 0 (~1 s): faixa fixa, normal e estreita (custo de mana largo). Ao vivo a orientação já foi
            # estimada (orientation_score), então a 1ª leitura costuma ser a certa — medido na câmera real: 0,8 s
            [(False, lambda: self._read(up, NAME_RIGHTS[0], min_score)),
             (False, lambda: self._read(up, NAME_RIGHTS[1], min_score))],
            # etapa 1: título localizado pelo OCR (contorno incluiu margem/sleeve, carta pequena, outro layout)
            [(False, lambda: self._locate_title(up, min_score, clahe=False))],
            # etapa 2: janelas verticais alternativas + título com CLAHE
            [*[(False, (lambda wd=wd: self._read(up, NAME_RIGHTS[0], min_score, wd))) for wd in NAME_WINDOWS],
             (False, lambda: self._locate_title(up, min_score, clahe=True))],
            # etapa 3: carta de cabeça para baixo (só corrige uma estimativa de orientação errada)
            [(True, lambda: self._read(down, NAME_RIGHTS[0], min_score)),
             (True, lambda: self._locate_title(down, min_score, clahe=False))],
        ]

    def identify(self, card: np.ndarray, min_score: float = 0.82, stage: int | None = None) -> Identification:
        """Lê o nome da carta corrigida.

        `stage=None` (imagens): todas as etapas, parando na primeira leitura ALTA. `stage=k` (câmera ao vivo): só a
        etapa k — cada leitura fica em ~1–2 s em vez de 5–8 s, e as leituras seguintes da mesma carta tentam as
        outras etapas (o rastreador alterna k e combina os resultados por consenso).

        1. Recorte FIXO da faixa do nome (rápido; acerta quando o contorno achado é a borda da carta).
        2. Se não deu ALTA: o Tesseract LOCALIZA as linhas de texto no topo da carta e cada linha é testada no
           catálogo. Necessário em cartas reais, onde o contorno achado pode ser a moldura interna, incluir a margem
           da foto, ou a carta ter outro layout (cartas antigas, molduras especiais, cartas de duas faces).
        3. Se ainda não identificou: tudo de novo com a carta girada 180° (de cabeça para baixo).
        """
        t0 = time.perf_counter()
        if not self.available:
            return Identification(Level.NONE, "OCR ou catálogo indisponível.")
        plan = self._plan(card, min_score)
        stages = plan if stage is None else [plan[stage % len(plan)]]
        best: Identification | None = None
        for attempts in stages:
            for upside_down, attempt in attempts:
                r = attempt()
                r.upside_down = upside_down
                if best is None or _rank(r) > _rank(best):
                    best = r
                if best.level == Level.HIGH:
                    break
            if best.level == Level.HIGH or (best.level == Level.MEDIUM and stage is None and attempts is plan[1]):
                break
        assert best is not None
        best.elapsed_ms = (time.perf_counter() - t0) * 1000
        return best

    # ------------------------------------------------------------------------------------------------
    def _match(self, text: str, conf: float, min_score: float) -> tuple[Level, list[Match]]:
        matches: list[Match] = []
        query = text
        for q in query_variants(text):
            matches, query = self.catalog.search(q), q
            if matches and matches[0].exact:
                break
        return classify(conf, matches, min_score, query), matches

    def _read_crop(self, roi: np.ndarray, rect: tuple[int, int, int, int], min_score: float) -> Identification:
        """OCR de uma linha (psm 7) sobre um recorte, com as duas variações de pré-processamento."""
        stages = prepare_name_roi(roi)
        best = Identification(Level.NONE, "Nenhum texto legível na faixa do nome.", name_roi=roi,
                              ocr_input=stages.get("binary"), roi_rect=rect)
        for key in ("binary", "sharp", "branco"):
            if key not in stages:
                continue
            try:
                ocr: OcrResult = self.ocr.read_line(stages[key])
            except OcrError as e:
                return Identification(Level.NONE, f"Erro no OCR: {e}", name_roi=roi, roi_rect=rect)
            text = clean_ocr(ocr.text)
            if len(compact(text)) < 3:
                continue
            level, matches = self._match(text, ocr.confidence, min_score)
            r = Identification(level, _MESSAGES[level], text, ocr.confidence, matches, roi, stages[key], roi_rect=rect)
            if _rank(r) > _rank(best):
                best = r
            if level == Level.HIGH:
                break
        return best

    def _read(self, card: np.ndarray, right: float, min_score: float,
              window: tuple[float, float] = (NAME_TOP, NAME_BOTTOM)) -> Identification:
        rect = name_roi_rect(right, card.shape[1], card.shape[0], window)
        x0, y0, x1, y1 = rect
        return self._read_crop(card[y0:y1, x0:x1], rect, min_score)

    def _locate_title(self, card: np.ndarray, min_score: float, clahe: bool = False) -> Identification:
        """Procura o título nas linhas de texto do topo da carta (Tesseract em modo bloco, psm 6).

        Em tons de cinza simples primeiro: o CLAHE realça a textura da arte logo abaixo do título e, em fotos
        reais, fez o Tesseract juntar título e arte numa linha de lixo (medido: "Magitek Scythe" só sem CLAHE).
        """
        h, w = card.shape[:2]
        band = card[: int(TITLE_BAND * h)]
        scale = 1.5
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if clahe:
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 8)).apply(gray)
        try:
            lines = self.ocr.read_lines(gray, psm=6)
        except OcrError as e:
            return Identification(Level.NONE, f"Erro no OCR: {e}")
        best = Identification(Level.NONE, "Nenhuma linha de texto no topo da carta.")
        best_line = None
        for ln in lines[:4]:                                   # de cima para baixo
            text = clean_ocr(ln.text)
            if len(compact(text)) < 3:
                continue
            level, matches = self._match(text, ln.confidence, min_score)
            x0, y0, x1, y1 = (int(v / scale) for v in ln.box)
            pad = max(4, (y1 - y0) // 2)
            rect = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(band.shape[0], y1 + pad))
            r = Identification(level, _MESSAGES[level] + " (título localizado pelo OCR)", text, ln.confidence,
                               matches, card[rect[1]:rect[3], rect[0]:rect[2]], None, roi_rect=rect)
            if _rank(r) > _rank(best):
                best, best_line = r, rect
            if level == Level.HIGH:
                return best
        if best_line is not None:                              # releitura da linha escolhida, recortada justa
            x0, y0, x1, y1 = best_line
            refined = self._read_crop(card[y0:y1, x0:x1], best_line, min_score)
            if _rank(refined) > _rank(best):
                refined.message = refined.message + " (título localizado pelo OCR)"
                best = refined
        return best


def better(a: Identification | None, b: Identification) -> Identification:
    """A melhor de duas leituras da mesma carta (usado no vídeo, onde a carta é lida mais de uma vez)."""
    return b if a is None or _rank(b) >= _rank(a) else a


def _rank(r: Identification) -> tuple[int, float]:
    order = {Level.NONE: 0, Level.LOW: 1, Level.MEDIUM: 2, Level.HIGH: 3}
    return order[r.level], r.candidates[0].score if r.candidates else 0.0
