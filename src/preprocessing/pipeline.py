"""Etapa 3 da pipeline: pré-processamento do quadro para localizar as cartas.

Sequência (cada operação é justificada em docs/PIPELINE.md):

1. Redimensionamento com proporção mantida  -> tempo de processamento previsível, independente da câmera.
2. Conversão BGR -> tons de cinza            -> a borda da carta é uma mudança de brilho, a cor não é necessária.
3. CLAHE (equalização local de contraste)    -> compensa sombras e luz desigual sobre a mesa.
4. Filtro gaussiano                          -> remove ruído do sensor e textura fina da mesa antes do Canny.
5. Detector de bordas Canny                  -> contorno da carta.
6. Morfologia (dilatação + fechamento)       -> fecha falhas no contorno (cantos arredondados, reflexos).
7. (alternativa) Limiarização adaptativa     -> usada quando o Canny não encontra cartas (pouco contraste).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import Params


@dataclass
class PreprocessResult:
    work: np.ndarray              # imagem colorida redimensionada (espaço "de trabalho")
    gray: np.ndarray
    equalized: np.ndarray
    blurred: np.ndarray
    edges: np.ndarray             # Canny
    mask: np.ndarray              # Canny + morfologia (entrada da busca de contornos)
    scale: float                  # work = original * scale
    timings_ms: dict[str, float] = field(default_factory=dict)
    _alt_mask: np.ndarray | None = None
    _params: Params | None = None

    def alt_mask(self) -> np.ndarray:
        """Máscara alternativa por limiarização adaptativa (calculada sob demanda)."""
        if self._alt_mask is None:
            p = self._params or Params()
            thr = cv2.adaptiveThreshold(self.blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, 31, 5)
            self._alt_mask = _close(cv2.Canny(thr, 50, 150), p.morph_kernel)
        return self._alt_mask

    def light_mask(self) -> np.ndarray:
        """Bordas do Canny só levemente dilatadas (3x3). Em cartas reais, com muita textura, a morfologia forte
        preenche a carta inteira e une cartas vizinhas; aqui o contorno fino de cada carta continua fechado."""
        return cv2.dilate(self.edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    def coarse_mask(self, target: int = 200) -> tuple[np.ndarray, int]:
        """Máscara em escala reduzida (maior lado ~`target` px) e o fator de redução.

        Mesas com textura (carpete, madeira, tecido) enchem a imagem de bordas curtas que se ligam à borda da carta;
        na imagem reduzida (média por área) a textura fina some e a borda da carta, longa e de alto contraste, fica.
        As regiões fechadas são preenchidas e uma abertura apaga linhas finas encostadas (a borda de uma sombra
        colada na carta, a faixa entre a carta e a borda da imagem), deixando só blocos sólidos (7 px: 5 px
        deixava a faixa — medido na 2ª gravação da câmera real). Sem CLAHE: ele devolveria o contraste à textura.
        """
        f = max(1, round(max(self.gray.shape[:2]) / target))
        small = cv2.resize(self.gray, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA) if f > 1 else self.gray
        edges = cv2.Canny(cv2.GaussianBlur(small, (3, 3), 0), 50, 150)
        edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(edges)
        cv2.drawContours(filled, contours, -1, 255, -1)
        return cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))), f

    def to_original(self, pts: np.ndarray) -> np.ndarray:
        """Mapeia pontos do espaço de trabalho para a imagem original."""
        return np.asarray(pts, np.float32) / self.scale


def resize_keep_aspect(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Reduz a imagem para que o maior lado tenha `max_side` px, sem distorcer. Nunca amplia."""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale == 1.0:
        return image, 1.0
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def _odd(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 else k + 1


def _close(edges: np.ndarray, k: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(k), _odd(k)))
    dilated = cv2.dilate(edges, kernel, iterations=1)
    return cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel, iterations=2)


def preprocess_frame(image: np.ndarray, params: Params) -> PreprocessResult:
    t = {}
    t0 = time.perf_counter()
    work, scale = resize_keep_aspect(image, params.work_size)
    t["redimensionar"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=max(0.1, params.clahe_clip), tileGridSize=(8, 8))
    equalized = clahe.apply(gray)
    k = _odd(params.blur_kernel)
    blurred = cv2.GaussianBlur(equalized, (k, k), 0)
    t["cinza+clahe+blur"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    low, high = sorted((params.canny_low, params.canny_high))
    edges = cv2.Canny(blurred, low, max(high, low + 1))
    mask = _close(edges, params.morph_kernel)
    t["canny+morfologia"] = (time.perf_counter() - t0) * 1000

    return PreprocessResult(work, gray, equalized, blurred, edges, mask, scale, t, _params=params)
