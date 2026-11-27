"""Mapeamento de coordenadas entre os espaços usados na aplicação.

Espaços:
- CARTA       : carta corrigida 630x880 (saída da homografia)   --H_inv-->  IMAGEM ORIGINAL
- TRABALHO    : imagem reduzida para o pré-processamento         --/scale--> IMAGEM ORIGINAL
- IMAGEM      : quadro original da câmera/arquivo
- INTERFACE   : área de exibição (canvas), com letterbox: a imagem é escalada para caber mantendo a proporção
                e centralizada; as faixas que sobram ficam vazias.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ViewMapper:
    """Transformação imagem <-> interface: escala uniforme + translação (letterbox)."""

    scale: float
    offset_x: float
    offset_y: float
    image_w: int
    image_h: int

    @classmethod
    def fit(cls, image_w: int, image_h: int, view_w: int, view_h: int) -> "ViewMapper":
        s = min(view_w / max(image_w, 1), view_h / max(image_h, 1))
        return cls(s, (view_w - image_w * s) / 2, (view_h - image_h * s) / 2, image_w, image_h)

    @property
    def display_size(self) -> tuple[int, int]:
        return max(1, round(self.image_w * self.scale)), max(1, round(self.image_h * self.scale))

    def image_to_view(self, pts) -> np.ndarray:
        p = np.asarray(pts, np.float64)
        return np.stack([p[..., 0] * self.scale + self.offset_x, p[..., 1] * self.scale + self.offset_y], axis=-1)

    def view_to_image(self, pts) -> np.ndarray:
        p = np.asarray(pts, np.float64)
        return np.stack([(p[..., 0] - self.offset_x) / self.scale, (p[..., 1] - self.offset_y) / self.scale], axis=-1)

    def contains_view_point(self, x: float, y: float) -> bool:
        ix, iy = self.view_to_image((x, y))
        return 0 <= ix < self.image_w and 0 <= iy < self.image_h


def card_to_image(points_card: np.ndarray, homography_inv: np.ndarray) -> np.ndarray:
    """Projeta pontos do espaço da carta corrigida de volta na imagem original (transformação de perspectiva)."""
    pts = np.asarray(points_card, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, homography_inv).reshape(-1, 2)


def point_in_quad(pt: tuple[float, float], quad: np.ndarray) -> bool:
    return cv2.pointPolygonTest(np.asarray(quad, np.float32).reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), False) >= 0
