"""Rastreamento simples de cartas entre quadros de vídeo/câmera (versão reduzida do `tracker.py` do JARVIS-MTG).

- Associação: guloso pela maior IoU entre o quadrilátero previsto de cada trilha e as detecções novas.
- Estabilização: média móvel exponencial dos 4 cantos (reduz o "tremido" do contorno entre quadros).
- Trajetória: histórico dos centros, desenhado como uma linha.
- OCR por trilha: só roda quando a carta aparece ou enquanto não foi identificada, o que mantém a taxa de quadros.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from ..metrics.geometry import quad_iou
from .card_detector import CardDetection, order_points, upright_corners
from .identifier import MIN_FUZZY_NAME, Identification, Level
from .text import compact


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
    votes: Counter = field(default_factory=Counter)        # carta candidata -> nº de leituras que apontaram para ela
    vote_match: dict = field(default_factory=dict)         # carta candidata -> melhor Match visto
    flipped: bool = False      # orientação estimada antes do OCR: girar 180° a ordem "em pé" pela posição
    flip_streak: int = 0       # quadros seguidos em que a carta pareceu de cabeça para baixo
    jumps: int = 0             # quadros seguidos com detecção de tamanho muito diferente (ver MAX_JUMP)

    @property
    def confirmed(self) -> bool:
        """Vista em pelo menos 3 quadros: só então aparece e vai para o OCR (manchas de textura "piscam")."""
        return self.age >= MIN_TRACK_AGE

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
        # leitura em etapas (ver CardIdentifier.identify): uma etapa a cada 10 quadros, até 2 voltas completas
        return self.confirmed and self.ocr_attempts < 8 and self.frames_since_ocr >= 10


MIN_TRACK_AGE = 2           # quadros confirmando a trilha além do primeiro
GRAVE_FRAMES = 60           # por quantos quadros uma trilha perdida pode ser "ressuscitada" com o mesmo ID e nome
MAX_JUMP = 1.35             # razão de área entre detecção e trilha acima da qual a detecção é tratada como desvio
JUMP_FRAMES = 5             # ... a menos que o novo tamanho persista por tantos quadros (a carta foi aproximada)


def _area(q: np.ndarray) -> float:
    q = np.asarray(q, np.float64)
    return 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1))))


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
        self.graveyard: list[tuple[int, Track]] = []       # (quadros desde que sumiu, trilha)
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self.graveyard.clear()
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
            ratio = _area(d.quad) / max(_area(t.quad), 1.0)
            # Salto brusco de tamanho numa trilha estável: quase sempre uma máscara que pegou a carta + a sombra (ou
            # só a moldura interna) num quadro isolado. Misturar esse quadrilátero na média estragava o recorte por
            # vários quadros (medido na câmera real). Conta como vista, mas mantém o contorno — salvo se persistir.
            jump = t.age >= MIN_TRACK_AGE + 2 and not (1 / MAX_JUMP < ratio < MAX_JUMP)
            t.jumps = t.jumps + 1 if jump else 0
            if not jump or t.jumps >= JUMP_FRAMES:
                new_q = _align(t.quad, order_points(d.quad))
                t.quad = alpha * new_q + (1 - alpha) * t.quad      # suavização exponencial
                t.detection = d
                t.jumps = 0
            if not t.orientation_locked:
                # orientação ainda desconhecida: "em pé" pela posição na imagem (deslocamento cíclico dos mesmos
                # cantos, então a suavização acima não é afetada)
                t.quad = upright_corners(t.quad)
                if t.flipped:
                    t.quad = np.roll(t.quad, 2, axis=0)
            t.age += 1
            t.misses = 0
            t.frames_since_ocr += 1
            t.history.append(t.center)

        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.misses += 1
                t.frames_since_ocr += 1
        lost = [t for t in self.tracks if t.misses > self.max_misses]
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        # trilhas perdidas que já tinham nome vão para o "cemitério" por alguns quadros
        self.graveyard = [(age + 1, t) for age, t in self.graveyard if age + 1 <= GRAVE_FRAMES]
        self.graveyard += [(0, t) for t in lost if t.identification is not None or t.votes]

        for di, d in enumerate(detections):
            if di not in used_d:
                t = self._revive(d) or Track(self._next_id, upright_corners(d.quad).copy(), d)
                if t.track_id == self._next_id:
                    self._next_id += 1
                t.history.append(t.center)
                self.tracks.append(t)
        return [t for t in self.tracks if t.misses == 0]

    def _revive(self, d: CardDetection) -> Track | None:
        """Reidentificação: a carta sumiu por alguns quadros (mão na frente, reflexo, detecção falhou) e reapareceu
        no mesmo lugar — volta com o MESMO ID, o nome já lido e os votos, em vez de recomeçar a leitura do zero."""
        best, best_iou = None, 0.3
        for i, (_, t) in enumerate(self.graveyard):
            iou = quad_iou(t.quad, d.quad)
            if iou > best_iou:
                best, best_iou = i, iou
        if best is None:
            return None
        _, t = self.graveyard.pop(best)
        if t.orientation_locked:
            t.quad = _align(t.quad, order_points(d.quad))
        else:
            t.quad = upright_corners(d.quad).copy()
            if t.flipped:
                t.quad = np.roll(t.quad, 2, axis=0)
        t.detection, t.misses, t.age, t.jumps = d, 0, max(t.age, MIN_TRACK_AGE), 0
        return t

    @staticmethod
    def vote(track: Track, ident: Identification) -> Identification:
        """Consenso entre leituras: cada leitura vota na carta mais parecida (similaridade ≥ 0,80, mesmo que o nível
        dela seja BAIXA). Duas leituras independentes — de etapas diferentes, em quadros diferentes — apontando a
        mesma carta, sem outra carta com 2 votos, confirmam o nome como MÉDIA."""
        if not ident.candidates or ident.candidates[0].score < 0.80:
            return ident
        top = ident.candidates[0]
        if not top.exact and len(compact(top.matched_name)) < MIN_FUZZY_NAME:
            return ident                       # mesma regra do classify: nome curto só vale se lido exatamente
        key = top.card.name_en
        track.votes[key] += 1
        if key not in track.vote_match or top.score > track.vote_match[key].score:
            track.vote_match[key] = top
        rivals = [k for k, n in track.votes.items() if k != key and n >= 2]
        if ident.level in (Level.LOW, Level.NONE) and track.votes[key] >= 2 and not rivals:
            n = track.votes[key]
            return Identification(Level.MEDIUM, f"Confirmado por {n} leituras independentes (consenso).", ident.ocr_text,
                                  ident.ocr_confidence, [track.vote_match[key]] + ident.candidates[1:], ident.name_roi,
                                  ident.ocr_input, ident.upside_down, ident.elapsed_ms, ident.roi_rect)
        return ident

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
