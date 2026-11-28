"""Orquestra a pipeline completa para um quadro (imagem estática ou quadro de vídeo).

aquisição -> validação -> pré-processamento -> detecção + perspectiva -> OCR + catálogo -> interpretação
-> (vídeo) rastreamento/suavização -> representação gráfica (src/visualization) -> métricas.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .acquisition.sources import validate_frame
from .config import CATALOG_FILE, Params
from .models.card_detector import CardDetection, detect_cards, order_points, side_lengths, warp_card
from .models.async_ocr import AsyncIdentifier
from .models.catalog import CardCatalog, CatalogError
from .models.identifier import FLIP_SCORE, CardIdentifier, Identification, Level, better, orientation_score
from .models.ocr import try_create_ocr
from .models.tracker import CardTracker
from .preprocessing.pipeline import PreprocessResult, preprocess_frame


OCR_WORKERS = 4
GOOD_CARD_PX = 220      # abaixo disso a leitura pela câmera é instável (medido na câmera simulada: ~170 px)
MIN_CARD_PX = 120       # largura mínima da carta: cartas de ~95 px (fotos reais) só davam lixo; as de ~160 px (vídeo) são legíveis


def too_small(quad: np.ndarray) -> bool:
    return min(side_lengths(order_points(quad))) < MIN_CARD_PX


def touches_border(quad: np.ndarray, shape: tuple, margin: int = 4) -> bool:
    """True se algum canto está (quase) fora da imagem: a carta está parcialmente fora do quadro."""
    h, w = shape[:2]
    q = np.asarray(quad)
    return bool((q[:, 0] < margin).any() or (q[:, 1] < margin).any()
                or (q[:, 0] > w - 1 - margin).any() or (q[:, 1] > h - 1 - margin).any())


@dataclass
class CardResult:
    card_id: int                          # nº na imagem ou ID da trilha no vídeo
    quad: np.ndarray                      # cantos (suavizados no vídeo) na imagem original
    detection: CardDetection
    warped: np.ndarray                    # carta corrigida 630x880
    homography: np.ndarray                # carta corrigida -> imagem original
    identification: Identification | None
    trajectory: list[tuple[float, float]] = field(default_factory=list)
    ocr_pending: bool = False             # leitura em andamento em segundo plano (modo ao vivo)
    hint: str = ""                        # orientação ao usuário quando não dá para ler (ex.: "aproxime a carta")

    @property
    def level(self) -> Level:
        return self.identification.level if self.identification else Level.NONE

    @property
    def label(self) -> str:
        return self.identification.label if self.identification else "—"


@dataclass
class FrameAnalysis:
    image: np.ndarray
    pre: PreprocessResult
    cards: list[CardResult]
    timings_ms: dict[str, float]
    message: str = ""

    @property
    def total_ms(self) -> float:
        return sum(self.timings_ms.values())


class ScannerPipeline:
    def __init__(self, catalog: CardCatalog | None = None, load_resources: bool = True):
        self.status: list[str] = []
        self.catalog = catalog
        ocr = None
        if load_resources:
            if self.catalog is None:
                try:
                    self.catalog = CardCatalog.load(CATALOG_FILE)
                    self.status.append(f"Catálogo: {len(self.catalog)} cartas")
                except CatalogError as e:
                    self.status.append(f"Catálogo indisponível: {e}")
            ocr, info = try_create_ocr()
            self.status.append(f"OCR: {info}" if ocr else f"OCR desativado: {info}")
        self.identifier = CardIdentifier(self.catalog, ocr)
        self.tracker = CardTracker()
        self._async: AsyncIdentifier | None = None

    # ---------------------------------------------------------------- imagem estática
    def analyze_image(self, image: np.ndarray, params: Params) -> FrameAnalysis:
        image = validate_frame(image, "imagem")
        pre, dets, timings = self._detect(image, params)
        t0 = time.perf_counter()
        warps = [warp_card(image, d.quad) for d in dets]
        # O OCR roda num processo do Tesseract por chamada: várias cartas em paralelo aproveitam os núcleos da CPU.
        with ThreadPoolExecutor(max_workers=OCR_WORKERS) as pool:
            idents = list(pool.map(lambda wd: self._identify(wd[0][0], params, wd[1]), zip(warps, dets)))
        cards = [CardResult(i, d.quad, d, w, h_inv, ident)
                 for i, (d, (w, h_inv), ident) in enumerate(zip(dets, warps, idents), 1)]
        timings["perspectiva+ocr"] = (time.perf_counter() - t0) * 1000
        return FrameAnalysis(image, pre, cards, timings, self._message(cards, params))

    # ---------------------------------------------------------------- vídeo / câmera
    def analyze_frame(self, frame: np.ndarray, params: Params, max_ocr_per_frame: int = 1,
                      async_ocr: bool = False) -> FrameAnalysis:
        """Analisa um quadro de vídeo/câmera mantendo o rastreamento entre chamadas.

        `async_ocr=True` (modo ao vivo): o OCR roda em segundo plano e o resultado aparece alguns quadros depois,
        sem congelar a imagem. Com `False` (avaliação), o OCR roda no próprio quadro — resultado determinístico.
        """
        frame = validate_frame(frame, "quadro")
        pre, dets, timings = self._detect(frame, params)
        t0 = time.perf_counter()
        tracks = self.tracker.update(dets, params.smoothing)
        timings["rastreamento"] = (time.perf_counter() - t0) * 1000
        runner = self._async_runner() if async_ocr and self.identifier.available else None
        if runner is not None:                       # aplica as leituras que terminaram em segundo plano
            by_id = {t.track_id: t for t in self.tracker.tracks}
            for tid, ident in runner.collect():
                if tid in by_id:
                    self._apply(by_id[tid], ident)

        t0 = time.perf_counter()
        cards, ocr_budget = [], max_ocr_per_frame
        # só trilhas confirmadas (vistas em 3 quadros) aparecem e são lidas; prioridade para quem ainda não tem nome
        visible = [t for t in tracks if t.confirmed]
        order = sorted(visible, key=lambda t: (t.identification is not None and t.identification.best is not None,
                                               t.ocr_attempts, t.track_id))
        warps = {t.track_id: warp_card(frame, t.quad, ordered=True) for t in visible}
        for t in visible:                            # orientação antes do OCR (a 1ª leitura já sai em pé)
            if t.orientation_locked:
                continue
            t.flip_streak = t.flip_streak + 1 if orientation_score(warps[t.track_id][0]) > FLIP_SCORE else 0
            if t.flip_streak >= 2:
                t.flipped, t.flip_streak = not t.flipped, 0
                t.quad = np.roll(t.quad, 2, axis=0)
                warps[t.track_id] = warp_card(frame, t.quad, ordered=True)
        for t in order:
            warped, _ = warps[t.track_id]
            if (params.ocr_enabled and ocr_budget > 0 and t.needs_ocr and self.identifier.available
                    and t.flip_streak == 0                         # orientação ainda em dúvida: espera 1 quadro
                    and not too_small(t.quad)):                    # longe demais da câmera: nome ilegível
                stage = t.ocr_attempts % self.identifier.N_STAGES  # cada leitura tenta uma etapa diferente
                if runner is None:
                    self._apply(t, self.identifier.identify(warped, params.min_match_score, stage))
                    warps[t.track_id] = warp_card(frame, t.quad, ordered=True)   # a orientação pode ter mudado
                    started = True
                else:
                    started = runner.submit(t.track_id, warped, params.min_match_score, stage)
                if started:
                    t.ocr_attempts += 1
                    t.frames_since_ocr = 0
                    ocr_budget -= 1
        for t in sorted(visible, key=lambda t: t.track_id):
            warped, h_inv = warps[t.track_id]
            ident = t.identification if params.ocr_enabled else None
            pending = bool(runner and params.ocr_enabled and runner.is_pending(t.track_id))
            hint = ""
            if params.ocr_enabled and (ident is None or ident.best is None):
                width = min(side_lengths(order_points(t.quad)))
                if width < MIN_CARD_PX:
                    hint = "aproxime a carta"
                elif width < GOOD_CARD_PX and t.ocr_attempts >= 2:
                    hint = "aproxime a carta (nome pequeno)"
                elif touches_border(t.quad, frame.shape) and t.ocr_attempts >= 1:
                    # a leitura é tentada mesmo assim: se o contorno passou no teste de proporção, o corte é pequeno
                    # (ex.: só o sleeve sai da imagem, medido na câmera real) e o nome costuma estar inteiro
                    hint = "carta cortada pela borda"
            cards.append(CardResult(t.track_id, t.quad.copy(), t.detection, warped, h_inv, ident, list(t.history),
                                    pending, hint))
        timings["perspectiva+ocr"] = (time.perf_counter() - t0) * 1000
        return FrameAnalysis(frame, pre, cards, timings, self._message(cards, params))

    def _apply(self, track, ident: Identification) -> None:
        ident = self.tracker.vote(track, ident)          # consenso entre leituras de quadros diferentes
        if better(track.identification, ident) is ident:
            self.tracker.set_identification(track, ident)

    def reset_tracking(self) -> None:
        self.tracker.reset()
        if self._async is not None:
            self._async.reset()

    @property
    def ocr_queue(self) -> int:
        return self._async.queue_size if self._async is not None else 0

    def _async_runner(self) -> AsyncIdentifier:
        if self._async is None:
            self._async = AsyncIdentifier(self.identifier,
                                          alive=lambda tid: any(t.track_id == tid for t in self.tracker.tracks))
        return self._async

    def close(self) -> None:
        if self._async is not None:
            self._async.close()
            self._async = None

    # ---------------------------------------------------------------- internos
    def _detect(self, image: np.ndarray, params: Params):
        pre = preprocess_frame(image, params)
        timings = dict(pre.timings_ms)
        t0 = time.perf_counter()
        dets = detect_cards(pre, image, params)
        timings["contornos"] = (time.perf_counter() - t0) * 1000
        return pre, dets, timings

    def _identify(self, warped: np.ndarray, params: Params, det: CardDetection | None = None) -> Identification | None:
        if not params.ocr_enabled or not self.identifier.available:
            return None
        if det is not None and too_small(det.quad):
            return Identification(Level.NONE, f"Carta pequena demais na imagem ({min(side_lengths(det.quad)):.0f} px "
                                  f"de largura; mínimo {MIN_CARD_PX}) para ler o nome.")
        return self.identifier.identify(warped, params.min_match_score)

    def _message(self, cards: list[CardResult], params: Params) -> str:
        if not cards:
            return ("Nenhuma carta detectada. Dicas: fundo liso e contrastante, carta inteira no quadro, "
                    "reduza 'Área mínima' ou os limiares do Canny.")
        ok = sum(c.level in (Level.HIGH, Level.MEDIUM) for c in cards)
        if not params.ocr_enabled:
            return f"{len(cards)} carta(s) detectada(s) (OCR desligado)."
        if not self.identifier.available:
            return f"{len(cards)} carta(s) detectada(s); identificação indisponível (sem OCR/catálogo)."
        return f"{len(cards)} carta(s) detectada(s), {ok} identificada(s)."
