"""Etapa 4 (parte 1): detecção das cartas por contornos e correção de perspectiva.

Método clássico (sem rede neural): busca contornos externos na máscara de bordas, aproxima cada um por um
quadrilátero e aceita os que têm área suficiente e proporção próxima de 63 x 88 mm (carta padrão).
A carta é então "desentortada" com uma homografia (transformação de perspectiva) para 630 x 880 px.

Baseado em `jarvis_scanner/vision.py` (JARVIS-MTG); a versão original procurava uma única carta, esta aceita
várias por quadro.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import Params
from ..preprocessing.pipeline import PreprocessResult

CARD_W, CARD_H = 630, 880
CARD_RATIO = 63 / 88


@dataclass
class CardDetection:
    quad: np.ndarray            # 4 cantos (tl, tr, br, bl) em coordenadas da IMAGEM ORIGINAL
    area_fraction: float        # área da carta / área da imagem
    aspect_error: float         # desvio relativo da proporção 63:88
    fill: float                 # área do contorno / área do quadrilátero (1 = retângulo perfeito)
    method: str = "canny"       # máscara que gerou a detecção ("canny" ou "adaptativa")
    homography: np.ndarray | None = field(default=None, repr=False)  # carta corrigida -> imagem original

    @property
    def score(self) -> float:
        """Confiança geométrica da detecção (0..1): forma de retângulo e proporção de carta."""
        return float(max(0.0, min(1.0, self.fill * (1.0 - self.aspect_error))))

    @property
    def center(self) -> tuple[float, float]:
        c = self.quad.mean(axis=0)
        return float(c[0]), float(c[1])

    @property
    def angle_deg(self) -> float:
        """Inclinação da borda superior em relação à horizontal (rotação no plano da imagem)."""
        tl, tr = self.quad[0], self.quad[1]
        return float(np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0])))


def order_points(pts: np.ndarray) -> np.ndarray:
    """Ordena 4 pontos em (topo-esq, topo-dir, baixo-dir, baixo-esq)."""
    # Ordena pelo ângulo em torno do centro (sentido horário na imagem, y para baixo) e começa no canto com a menor
    # soma x+y. A versão anterior escolhia cada canto por soma/diferença das coordenadas e, com a carta a ~45°,
    # podia escolher o MESMO canto duas vezes (quadrilátero cruzado -> perspectiva errada -> OCR nunca lia).
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def side_lengths(q: np.ndarray) -> tuple[float, float]:
    w = (np.linalg.norm(q[0] - q[1]) + np.linalg.norm(q[3] - q[2])) / 2
    h = (np.linalg.norm(q[0] - q[3]) + np.linalg.norm(q[1] - q[2])) / 2
    return float(w), float(h)


def upright_corners(quad: np.ndarray) -> np.ndarray:
    """Cantos na ordem que coloca a carta em pé (se o quadrilátero estiver deitado, gira a ordem 90°)."""
    q = order_points(quad)
    w, h = side_lengths(q)
    if w > h:
        q = np.array([q[3], q[0], q[1], q[2]], np.float32)
    return q


def warp_card(image: np.ndarray, quad: np.ndarray, ordered: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Corrige a perspectiva. Devolve (carta 630x880, homografia inversa carta->imagem).

    `ordered=True`: os cantos já estão na ordem (topo-esq, topo-dir, baixo-dir, baixo-esq) DA CARTA — usado no vídeo,
    onde o rastreador mantém a identidade de cada canto enquanto a carta gira. Sem isso, a ordem seria refeita pela
    posição na imagem a cada quadro e a carta corrigida "viraria" 90°/180° no meio da rotação.
    """
    src = np.asarray(quad, np.float32) if ordered else upright_corners(quad)
    dst = np.array([[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]], np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, m, (CARD_W, CARD_H), flags=cv2.INTER_CUBIC)
    return warped, np.linalg.inv(m)


def _quad_from_contour(c: np.ndarray, area: float) -> tuple[np.ndarray, float] | None:
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            q = order_points(approx)
            return q, area / max(cv2.contourArea(q), 1.0)
    # Cantos arredondados ou leve oclusão: usa o retângulo de área mínima, se o contorno o preencher bem.
    box = cv2.boxPoints(cv2.minAreaRect(c))
    fill = area / max(cv2.contourArea(box), 1.0)
    if fill < 0.88:
        return None
    return order_points(box), fill


def _as_card(c: np.ndarray, total: float, params: Params, method: str) -> CardDetection | None:
    area = cv2.contourArea(c)
    found = _quad_from_contour(c, area)
    if found is None:
        return None
    q, fill = found
    sw, sh = side_lengths(q)
    if min(sw, sh) < 20:
        return None
    ratio = min(sw, sh) / max(sw, sh)
    aspect_error = abs(ratio - CARD_RATIO) / CARD_RATIO
    if aspect_error > params.max_aspect_error:
        return None
    return CardDetection(q, area / total, aspect_error, min(fill, 1.0), method)


def _split_blob(c: np.ndarray, shape: tuple[int, int], min_area: float) -> list[np.ndarray]:
    """Separa cartas próximas que viraram um único contorno (unidas pela sombra ou pela dilatação).

    Preenche o contorno e aplica erosões crescentes até que ele se divida em partes; cada parte é dilatada de
    volta com o mesmo elemento estruturante (limitada à máscara original) para recuperar o tamanho.
    """
    blob = np.zeros(shape, np.uint8)
    cv2.drawContours(blob, [c], -1, 255, -1)
    for r in (4, 8, 12, 18, 25):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        parts, _ = cv2.findContours(cv2.erode(blob, k), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        parts = [p for p in parts if cv2.contourArea(p) >= 0.5 * min_area]
        if len(parts) >= 2:
            out = []
            for p in parts:
                piece = np.zeros(shape, np.uint8)
                cv2.drawContours(piece, [p], -1, 255, -1)
                piece = cv2.bitwise_and(cv2.dilate(piece, k), blob)
                cs, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cs:
                    out.append(max(cs, key=cv2.contourArea))
            return out
    return []


def _find_in_mask(mask: np.ndarray, params: Params, method: str) -> list[CardDetection]:
    total = float(mask.shape[0] * mask.shape[1])
    min_area = params.min_area_pct / 100.0 * total
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
        area = cv2.contourArea(c)
        if area < min_area:
            break
        if area > 0.97 * total:          # contorno da própria moldura da imagem
            continue
        det = _as_card(c, total, params, method)
        if det is not None:
            out.append(det)
        elif area >= 1.6 * min_area:     # pode ser mais de uma carta unida
            for piece in _split_blob(c, mask.shape[:2], min_area):
                if cv2.contourArea(piece) >= min_area:
                    d = _as_card(piece, total, params, method + "+separação")
                    if d is not None:
                        out.append(d)
    return out


def detect_cards(pre: PreprocessResult, image: np.ndarray, params: Params) -> list[CardDetection]:
    """Detecta as cartas e calcula a homografia de cada uma. Lista vazia = nenhuma carta (não é erro)."""
    dets = _find_in_mask(pre.mask, params, "canny")
    if not dets:
        dets = _find_in_mask(pre.alt_mask(), params, "adaptativa")
    for d in dets:
        d.quad = pre.to_original(d.quad)          # espaço de trabalho -> imagem original
    # ordem de leitura estável: de cima para baixo, da esquerda para a direita
    dets.sort(key=lambda d: (round(d.center[1] / 80), d.center[0]))
    return dets
