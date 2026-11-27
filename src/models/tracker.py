"""Rastreamento simples de cartas entre quadros de vídeo/câmera (versão reduzida do `tracker.py` do JARVIS-MTG).

- Associação: guloso pela maior IoU entre o quadrilátero previsto de cada trilha e as detecções novas.
- Estabilização: média móvel exponencial dos 4 cantos (reduz o "tremido" do contorno entre quadros).
- Trajetória: histórico dos centros, desenhado como uma linha.
- OCR por trilha: só roda quando a carta aparece ou enquanto não foi identificada, o que mantém a taxa de quadros.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..metrics.geometry import quad_iou
from .card_detector import CardDetection, order_points, upright_corners
from .identifier import Identification, Level


@dataclass
class Track:
    track_id: int
    quad: np.ndarray                      # cantos suavizados (imagem original)
    detection: CardDetection
    identification: Identification | None = None
    history: deque = field(default_factory=lambda: deque(maxlen=60))
    age: int = 0
    misses: int = 0
    ocr_attempts: int = 0
    frames_since_ocr: int = 10 ** 6

    @property
    def center(self) -> tuple[float, float]:
        c = self.quad.mean(axis=0)
        return float(c[0]), float(c[1])

    @property
    def orientation_locked(self) -> bool:
        """Depois que o nome é lido, a ordem dos cantos fica travada e acompanha a rotação da carta."""
        ident = self.identification
        return ident is not None and ident.level in (Level.HIGH, Level.MEDIUM)

    @property
    def needs_ocr(self) -> bool:
        ident = self.identification
        if ident is not None and ident.level == Level.HIGH:
            return False
        if ident is not None and ident.level == Level.MEDIUM:      # tenta confirmar, com menos frequência
            return self.ocr_attempts < 4 and self.frames_since_ocr >= 30
        # tenta logo que a trilha fica estável (2 quadros) e depois a cada 15 quadros, no máximo 6 vezes
        return self.age >= 2 and self.ocr_attempts < 6 and self.frames_since_ocr >= 15


def _align(prev: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Reordena os cantos de `new` para corresponder aos de `prev` (evita "pulo" quando a carta gira ~45°)."""
    best, best_d = new, float("inf")
    for k in range(4):
        cand = np.roll(new, k, axis=0)
        d = float(np.linalg.norm(cand - prev, axis=1).sum())
        if d < best_d:
            best, best_d = cand, d
    return best


class CardTracker:
    def __init__(self, iou_threshold: float = 0.3, max_misses: int = 8):
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.tracks: list[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def update(self, detections: list[CardDetection], smoothing: float) -> list[Track]:
        alpha = float(np.clip(smoothing, 0.05, 1.0))
        pairs = sorted(
            ((quad_iou(t.quad, d.quad), ti, di) for ti, t in enumerate(self.tracks) for di, d in enumerate(detections)),
            reverse=True,
        )
        used_t, used_d = set(), set()
        for iou, ti, di in pairs:
            if iou < self.iou_threshold or ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t, d = self.tracks[ti], detections[di]
            new_q = _align(t.quad, order_points(d.quad))
            t.quad = alpha * new_q + (1 - alpha) * t.quad          # suavização exponencial
            if not t.orientation_locked:
                # orientação ainda desconhecida: "em pé" pela posição na imagem (deslocamento cíclico dos mesmos
                # cantos, então a suavização acima não é afetada)
                t.quad = upright_corners(t.quad)
            t.detection = d
            t.age += 1
            t.misses = 0
            t.frames_since_ocr += 1
            t.history.append(t.center)

        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.misses += 1
                t.frames_since_ocr += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]

        for di, d in enumerate(detections):
            if di not in used_d:
                t = Track(self._next_id, upright_corners(d.quad).copy(), d)
                t.history.append(t.center)
                self.tracks.append(t)
                self._next_id += 1
        return [t for t in self.tracks if t.misses == 0]

    @staticmethod
    def set_identification(track: Track, ident: Identification) -> None:
        """Guarda a leitura; se o nome foi lido com a carta girada 180°, gira a ordem dos cantos da trilha para que
        a carta corrigida fique em pé nos próximos quadros (a orientação passa a ser conhecida)."""
        if ident.upside_down:
            track.quad = np.roll(track.quad, 2, axis=0)
            ident.upside_down = False
            if track.identification is not None:
                track.identification.upside_down = False
        track.identification = ident
