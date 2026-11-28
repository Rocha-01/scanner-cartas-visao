"""Etapa 6: conversão dos resultados em elementos gráficos, por composição de camadas.

Camadas (de baixo para cima):
1. imagem original;
2. preenchimento translúcido de cada carta (cor = nível de confiança; mistura alfa);
3. contornos, cantos e a faixa do nome projetada de volta pela homografia inversa;
4. trajetória (vídeo);
5. rótulos com fundo e legenda (texto renderizado com Pillow para suportar acentos).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import Params
from ..models.card_detector import CARD_H, CARD_W
from ..models.identifier import Level, name_roi_rect
from ..pipeline import CardResult, FrameAnalysis
from .mapping import card_to_image

# Cores BGR por nível de confiança
LEVEL_COLORS = {
    Level.HIGH: (80, 200, 60),      # verde
    Level.MEDIUM: (0, 200, 255),    # amarelo
    Level.LOW: (0, 120, 255),       # laranja
    Level.NONE: (220, 160, 60),     # azul (detectada, sem identificação)
}
LEGEND = [
    (Level.HIGH, "Identificada (ALTA)"),
    (Level.MEDIUM, "Provável (MÉDIA)"),
    (Level.LOW, "Incerta (BAIXA)"),
    (Level.NONE, "Detectada, sem nome"),
]
SELECTED_COLOR = (255, 0, 255)

_FONT_CANDIDATES = [
    "DejaVuSans.ttf", "arial.ttf", "segoeui.ttf",
    "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
]


@lru_cache(maxsize=16)
def get_font(size: int) -> ImageFont.ImageFont:
    for name in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size) if hasattr(ImageFont, "load_default") else ImageFont.load_default()


def _thickness(img: np.ndarray) -> int:
    return max(1, round(max(img.shape[:2]) / 700))


def _label_text(c: CardResult) -> str:
    ident = c.identification
    if c.ocr_pending and (ident is None or ident.best is None):
        return f"#{c.card_id} lendo o nome…"
    if c.hint and (ident is None or ident.best is None):
        return f"#{c.card_id} {c.hint}"
    if ident is None:
        return f"#{c.card_id} carta"
    if ident.best is not None:
        return f"#{c.card_id} {c.label} · {ident.level.value} {ident.best.score:.2f}"
    if ident.ocr_text:
        return f"#{c.card_id} ? “{ident.ocr_text[:22]}” · {ident.level.value}"
    return f"#{c.card_id} não identificada"


def name_roi_corners(card: CardResult) -> np.ndarray:
    """Cantos da faixa do nome no espaço da carta, girados 180° se o nome foi lido com a carta de cabeça para baixo."""
    ident = card.identification
    x0, y0, x1, y1 = ident.roi_rect if ident is not None and ident.roi_rect else name_roi_rect()
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    if card.identification is not None and card.identification.upside_down:
        pts = np.array([CARD_W - 1, CARD_H - 1], np.float32) - pts
    return pts


def draw_analysis(analysis: FrameAnalysis, params: Params, selected_id: int | None = None,
                  show_legend: bool = True, label_min_y: int = 0) -> np.ndarray:
    """`label_min_y`: rótulos não sobem acima desta linha (o modo ao vivo tem uma barra de status no topo)."""
    img = analysis.image.copy()
    th = _thickness(img)

    # --- camada 2: preenchimento translúcido (composição alfa só dentro dos polígonos)
    fill = img.copy()
    for c in analysis.cards:
        cv2.fillPoly(fill, [c.quad.astype(np.int32)], LEVEL_COLORS[c.level])
    mask = np.zeros(img.shape[:2], np.uint8)
    for c in analysis.cards:
        cv2.fillPoly(mask, [c.quad.astype(np.int32)], 255)
    a = float(np.clip(params.overlay_alpha, 0, 1))
    blended = cv2.addWeighted(fill, a, img, 1 - a, 0)
    img[mask > 0] = blended[mask > 0]

    # --- camada 3: contornos, cantos, faixa do nome
    for c in analysis.cards:
        color = SELECTED_COLOR if c.card_id == selected_id else LEVEL_COLORS[c.level]
        q = c.quad.astype(np.int32)
        cv2.polylines(img, [q], True, color, th * 3 if c.card_id == selected_id else th * 2, cv2.LINE_AA)
        for k, p in enumerate(q):
            cv2.circle(img, tuple(int(v) for v in p), th * (4 if k == 0 else 3), (255, 255, 255) if k == 0 else color,
                       -1, cv2.LINE_AA)
        roi_img = card_to_image(name_roi_corners(c), c.homography).astype(np.int32)
        cv2.polylines(img, [roi_img], True, (255, 255, 255), max(1, th), cv2.LINE_AA)

    # --- camada 4: trajetórias
    if params.show_trajectory:
        for c in analysis.cards:
            pts = np.array(c.trajectory, np.int32)
            for i in range(1, len(pts)):
                fade = i / len(pts)
                col = tuple(int(v * fade) for v in LEVEL_COLORS[c.level])
                cv2.line(img, tuple(pts[i - 1]), tuple(pts[i]), col, th * 2, cv2.LINE_AA)

    # --- camada 5: textos (sprites renderizados pelo Pillow e colados com mistura alfa)
    size = max(14, round(max(img.shape[:2]) / 55))
    for c in analysis.cards:
        color = SELECTED_COLOR if c.card_id == selected_id else LEVEL_COLORS[c.level]
        # o rótulo acompanha o tamanho DA CARTA (numa grade de cartas, o tamanho da imagem gerava rótulos maiores que
        # as cartas, sobrepostos) e é encurtado com "…" se passar da largura da carta
        card_w = min(np.linalg.norm(c.quad[0] - c.quad[1]), np.linalg.norm(c.quad[1] - c.quad[2]))
        c_size = int(max(11, min(size, card_w / 14)))
        text = _label_text(c)
        spr = text_sprite(text, c_size, (0, 0, 0), color[::-1])
        while spr[1].shape[1] > card_w * 1.05 and len(text) > 8:
            text = text[:-4].rstrip(" ·") + "…"
            spr = text_sprite(text, c_size, (0, 0, 0), color[::-1])
        sh, sw = spr[1].shape[:2]
        tl = c.quad[np.argmin(c.quad.sum(axis=1))]
        y = tl[1] - sh - 6 if tl[1] - sh - 6 > label_min_y else max(float(tl[1]) + 4, label_min_y)
        x = min(max(0.0, float(tl[0])), img.shape[1] - sw)
        blit(img, spr, x, y)
    if show_legend and analysis.cards:
        _draw_legend(img, size)
    return img


@lru_cache(maxsize=2048)
def text_sprite(text: str, size: int, fg: tuple = (255, 255, 255), bg: tuple | None = None,
                pad: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Texto renderizado UMA vez numa imagem pequena (BGR float + alfa), guardado em cache.

    Motivo: no Pillow o custo de `ImageDraw.text` cresce com o tamanho da imagem de destino (~4 ms por rótulo num
    quadro 960x540, ~0,4 ms numa área pequena). Rótulos se repetem entre quadros, então o cache os torna ~gratuitos.
    `fg`/`bg` em RGB; `bg=None` deixa o fundo transparente.
    """
    font = get_font(size)
    left, _, right, _ = font.getbbox(text)
    ascent, descent = font.getmetrics()
    w, h = max(1, right - left) + 2 * pad, ascent + descent + 2 * pad
    im = Image.new("RGBA", (w, h), (*bg, 225) if bg else (*fg, 0))
    ImageDraw.Draw(im).text((pad - left, pad), text, font=font, fill=(*fg, 255))
    arr = np.asarray(im).astype(np.float32)
    return arr[..., 2::-1].copy(), arr[..., 3:4] / 255.0


def blit(img: np.ndarray, sprite: tuple[np.ndarray, np.ndarray], x: float, y: float) -> None:
    """Cola o sprite em (x, y) com mistura alfa, recortando o que sair da imagem."""
    bgr, alpha = sprite
    h, w = alpha.shape[:2]
    H, W = img.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    a = alpha[y0 - y:y1 - y, x0 - x:x1 - x]
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (bgr[y0 - y:y1 - y, x0 - x:x1 - x] * a + roi * (1 - a)).astype(np.uint8)


def shade(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, factor: float = 0.4) -> None:
    """Escurece um retângulo (fundo translúcido para textos)."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * factor).astype(np.uint8)


def _draw_legend(img: np.ndarray, size: int) -> None:
    sprites = [text_sprite(t, size) for _, t in LEGEND]
    line_h = sprites[0][1].shape[0]
    box_h = line_h * len(LEGEND) + 12
    width = max(s[1].shape[1] for s in sprites) + line_h + 16
    x, y = 10, img.shape[0] - box_h - 10
    shade(img, x, y, x + width, y + box_h)
    for i, ((lvl, _), spr) in enumerate(zip(LEGEND, sprites)):
        yy = y + 6 + i * line_h
        cv2.rectangle(img, (x + 8, yy + 5), (x + line_h - 2, yy + line_h - 5), LEVEL_COLORS[lvl], -1)
        blit(img, spr, x + line_h + 2, yy)


def edges_view(analysis: FrameAnalysis) -> np.ndarray:
    """Máscara de bordas (entrada da busca de contornos) redimensionada para o tamanho original."""
    h, w = analysis.image.shape[:2]
    m = cv2.resize(analysis.pre.mask, (w, h), interpolation=cv2.INTER_NEAREST)
    out = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    for c in analysis.cards:
        cv2.polylines(out, [c.quad.astype(np.int32)], True, LEVEL_COLORS[c.level], _thickness(out) * 2, cv2.LINE_AA)
    return out


def heatmap_view(analysis: FrameAnalysis, alpha: float = 0.55) -> np.ndarray:
    """Mapa de calor da densidade de bordas (onde há mais estrutura visual), sobreposto à imagem."""
    edges = analysis.pre.edges.astype(np.float32)
    k = max(3, (max(edges.shape) // 30) | 1)
    density = cv2.GaussianBlur(edges, (k, k), 0)
    density = cv2.normalize(density, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h, w = analysis.image.shape[:2]
    heat = cv2.applyColorMap(cv2.resize(density, (w, h)), cv2.COLORMAP_JET)
    return cv2.addWeighted(heat, alpha, analysis.image, 1 - alpha, 0)


def _titled(img: np.ndarray, title: str, height: int) -> np.ndarray:
    s = height / img.shape[0]
    panel = cv2.resize(img, (max(1, round(img.shape[1] * s)), height), interpolation=cv2.INTER_AREA)
    if panel.ndim == 2:
        panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
    pil = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil, "RGBA")
    font = get_font(max(14, height // 22))
    tw = draw.textlength(title, font=font)
    draw.rectangle([0, 0, tw + 16, font.size + 14 if hasattr(font, "size") else 30], fill=(0, 0, 0, 170))
    draw.text((8, 5), title, font=font, fill=(255, 255, 255, 255))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def comparison_view(analysis: FrameAnalysis, result: np.ndarray, height: int = 480) -> np.ndarray:
    """Original | pré-processada (CLAHE + blur) | bordas + morfologia | resultado final, lado a lado."""
    panels = [
        _titled(analysis.image, "1. Original", height),
        _titled(analysis.pre.blurred, "2. Cinza + CLAHE + blur", height),
        _titled(analysis.pre.mask, "3. Canny + morfologia", height),
        _titled(result, "4. Resultado", height),
    ]
    top = np.hstack(panels[:2])
    bottom = np.hstack(panels[2:])
    w = max(top.shape[1], bottom.shape[1])
    pad = lambda im: cv2.copyMakeBorder(im, 0, 0, 0, w - im.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30))  # noqa
    return np.vstack([pad(top), pad(bottom)])


def card_detail_view(card: CardResult, height: int = 360) -> np.ndarray:
    """Carta corrigida com a ROI do nome marcada (espaço da carta)."""
    img = card.warped.copy()
    cv2.polylines(img, [name_roi_corners(card).astype(np.int32)], True, (255, 0, 255), 3)
    s = height / img.shape[0]
    return cv2.resize(img, (round(img.shape[1] * s), height), interpolation=cv2.INTER_AREA)


VIEW_MODES = ["Resultado", "Bordas (Canny + morfologia)", "Mapa de calor das bordas", "Comparação lado a lado"]


def render(analysis: FrameAnalysis, params: Params, mode: str | int, selected: int | None = None,
           label_min_y: int = 0) -> np.ndarray:
    """Converte a análise na imagem exibida, conforme o modo de visualização (nome ou índice de VIEW_MODES)."""
    if isinstance(mode, int):
        mode = VIEW_MODES[mode % len(VIEW_MODES)]
    if mode == VIEW_MODES[1]:
        return edges_view(analysis)
    if mode == VIEW_MODES[2]:
        return heatmap_view(analysis)
    result = draw_analysis(analysis, params, selected, label_min_y=label_min_y)
    if mode == VIEW_MODES[3]:
        return comparison_view(analysis, result)
    return result


def save_image(path: str | Path, image: np.ndarray) -> None:
    p = Path(path)
    ok, buf = cv2.imencode(p.suffix or ".png", image)
    if not ok:
        raise OSError(f"Falha ao codificar {p.name}")
    buf.tofile(str(p))
