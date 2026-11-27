"""Gerador de cenas sintéticas com verdade de referência (ground truth) para demonstração e métricas.

Por que sintético? As ilustrações das cartas reais têm direitos autorais da Wizards of the Coast. As cartas
desenhadas aqui têm só o NOME real (dado factual do catálogo) e layout/arte gerados por código, de modo que
podem ser distribuídas no repositório. A posição exata de cada carta é conhecida, o que permite medir IoU,
precisão, revocação e erro do OCR. Fotos reais podem ser usadas normalmente na interface.

Baseado em `tests/synth.py` do JARVIS-MTG (fundo de madeira, perspectiva, ruído, gradiente de luz).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CARD_W, CARD_H = 630, 880
FRAME_COLORS = [(196, 168, 92), (60, 110, 170), (50, 50, 55), (170, 70, 60), (70, 130, 80), (150, 150, 150)]  # RGB
_SERIF = ["georgiab.ttf", "C:/Windows/Fonts/georgiab.ttf", "DejaVuSerif-Bold.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "timesbd.ttf"]


def _font(size: int) -> ImageFont.ImageFont:
    for name in _SERIF:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_card(name: str, seed: int = 0, mana: str = "2G") -> np.ndarray:
    """Desenha uma carta 630x880 (BGR) com o nome na faixa superior, no layout aproximado de uma carta real."""
    rng = np.random.default_rng(seed)
    frame = FRAME_COLORS[seed % len(FRAME_COLORS)]
    im = Image.new("RGB", (CARD_W, CARD_H), (12, 12, 12))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([20, 20, CARD_W - 21, CARD_H - 21], radius=18, fill=frame)

    # faixa do nome
    bar = [int(0.045 * CARD_W), int(0.038 * CARD_H), int(0.955 * CARD_W), int(0.108 * CARD_H)]
    d.rounded_rectangle(bar, radius=10, fill=(236, 226, 204), outline=(40, 40, 40), width=2)
    size = 38
    font = _font(size)
    max_w = 0.70 * CARD_W
    while d.textlength(name, font=font) > max_w and size > 20:
        size -= 2
        font = _font(size)
    bbox = d.textbbox((0, 0), name, font=font)
    ty = (bar[1] + bar[3]) / 2 - (bbox[1] + bbox[3]) / 2
    d.text((int(0.068 * CARD_W), ty), name, font=font, fill=(15, 15, 15))

    # símbolos de mana à direita (círculos)
    x = bar[2] - 26
    for sym in reversed(mana):
        d.ellipse([x - 15, ty + 4, x + 15, ty + 34], fill=(200, 200, 190), outline=(20, 20, 20), width=2)
        d.text((x - 7, ty + 6), sym, font=_font(22), fill=(10, 10, 10))
        x -= 34

    # arte (gradiente + formas aleatórias)
    ax0, ay0, ax1, ay1 = int(0.07 * CARD_W), int(0.12 * CARD_H), int(0.93 * CARD_W), int(0.55 * CARD_H)
    c1, c2 = rng.integers(30, 220, 3), rng.integers(30, 220, 3)
    grad = np.linspace(0, 1, ay1 - ay0)[:, None, None]
    art = (c1 * (1 - grad) + c2 * grad).astype(np.uint8).repeat(ax1 - ax0, axis=1)
    art_im = Image.fromarray(art)
    ad = ImageDraw.Draw(art_im)
    for _ in range(6):
        cx, cy, r = rng.integers(0, ax1 - ax0), rng.integers(0, ay1 - ay0), rng.integers(20, 90)
        ad.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    im.paste(art_im, (ax0, ay0))
    d.rectangle([ax0, ay0, ax1, ay1], outline=(20, 20, 20), width=3)

    # faixa de tipo e caixa de texto (barras cinza no lugar de texto)
    tb = [bar[0], int(0.565 * CARD_H), bar[2], int(0.625 * CARD_H)]
    d.rounded_rectangle(tb, radius=8, fill=(236, 226, 204), outline=(40, 40, 40), width=2)
    d.text((tb[0] + 16, tb[1] + 10), "Criatura — Exemplo", font=_font(24), fill=(20, 20, 20))
    box = [ax0, int(0.64 * CARD_H), ax1, int(0.92 * CARD_H)]
    d.rectangle(box, fill=(242, 236, 222), outline=(40, 40, 40), width=2)
    for i in range(5):
        y = box[1] + 24 + i * 40
        d.rectangle([box[0] + 20, y, box[0] + 20 + int(rng.integers(250, 480)), y + 12], fill=(180, 175, 165))
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def background(w: int, h: int, kind: str = "madeira", seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "escuro":                                              # mesa preta: pouco contraste com a borda
        out = np.full((h, w, 3), 22, np.float32) + rng.normal(0, 4, (h, w))[..., None]
    elif kind == "feltro":
        base = np.full((h, w, 3), (60, 90, 30), np.float32)          # verde (BGR)
        grain = rng.normal(0, 8, (h, w)).astype(np.float32)
        out = base + grain[..., None]
    else:
        base = np.full((h, w, 3), (40, 70, 110), np.float32)         # madeira escura (BGR)
        grain = rng.normal(0, 18, (h // 4 + 1, w // 4 + 1)).astype(np.float32)
        grain = cv2.resize(cv2.GaussianBlur(grain, (0, 0), 3), (w, h))
        stripes = (np.sin(np.linspace(0, 40, w))[None, :] * 10).astype(np.float32)
        out = base + (grain + stripes)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def card_corners(center, height: float, angle_deg: float, tilt: float = 0.0) -> np.ndarray:
    """Cantos (tl, tr, br, bl) de uma carta centrada em `center`, girada e com perspectiva (`tilt` estreita o topo)."""
    ch = height
    cw = ch * CARD_W / CARD_H
    c = np.array([[-cw / 2, -ch / 2], [cw / 2, -ch / 2], [cw / 2, ch / 2], [-cw / 2, ch / 2]], np.float32)
    c[0, 0] += tilt * cw
    c[1, 0] -= tilt * cw
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    return (c @ rot.T + np.array(center, np.float32)).astype(np.float32)


def paste_card(img: np.ndarray, card: np.ndarray, corners: np.ndarray, shadow: bool = True) -> np.ndarray:
    h, w = card.shape[:2]
    H, W = img.shape[:2]
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    m = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
    out = img.copy()
    if shadow:
        sh = np.zeros((H, W), np.uint8)
        cv2.fillPoly(sh, [(corners + 6).astype(np.int32)], 255)
        sh = cv2.GaussianBlur(sh, (21, 21), 0).astype(np.float32)[..., None] / 255
        out = (out.astype(np.float32) * (1 - 0.45 * sh)).astype(np.uint8)
    warped = cv2.warpPerspective(card, m, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, (W, H))
    out[mask > 127] = warped[mask > 127]
    return out


def degrade(img: np.ndarray, blur: float = 0, noise: float = 0, light: float = 0, seed: int = 0) -> np.ndarray:
    out = img
    if light:
        grad = np.linspace(1 - light, 1 + light / 2, img.shape[1], dtype=np.float32)[None, :, None]
        out = np.clip(out.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    if noise:
        rng = np.random.default_rng(seed + 1)
        out = np.clip(out.astype(np.float32) + rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    return out


@dataclass
class SceneCard:
    name: str
    language: str
    center: tuple[float, float]
    height: float
    angle: float = 0.0
    tilt: float = 0.0
    upside_down: bool = False


@dataclass
class SceneSpec:
    file: str
    category: str
    cards: list[SceneCard] = field(default_factory=list)
    size: tuple[int, int] = (1280, 720)
    bg: str = "madeira"
    blur: float = 0.0
    noise: float = 0.0
    light: float = 0.0
    seed: int = 0
    distractor: bool = False          # objeto retangular que NÃO tem proporção de carta
    glare: bool = False               # reflexo de luz sobre o nome da 1ª carta


def render_scene(spec: SceneSpec) -> tuple[np.ndarray, list[dict]]:
    w, h = spec.size
    img = background(w, h, spec.bg, spec.seed)
    if spec.distractor:   # porta-copos quadrado: não deve ser detectado como carta
        cv2.rectangle(img, (int(w * 0.62), int(h * 0.25)), (int(w * 0.62) + 260, int(h * 0.25) + 260), (210, 210, 205), -1)
    truth = []
    for i, c in enumerate(spec.cards):
        card = render_card(c.name, seed=spec.seed * 7 + i)
        if c.upside_down:
            card = cv2.rotate(card, cv2.ROTATE_180)
        corners = card_corners(c.center, c.height, c.angle, c.tilt)
        img = paste_card(img, card, corners)
        truth.append({"name": c.name, "language": c.language, "quad": corners.round(1).tolist(),
                      "upside_down": c.upside_down})
        if spec.glare and i == 0:
            tl, tr, bl = corners[0], corners[1], corners[3]
            p = tl + 0.35 * (tr - tl) + 0.07 * (bl - tl)
            r = int(np.linalg.norm(tr - tl) * 0.22)
            layer = np.zeros(img.shape[:2], np.float32)
            cv2.ellipse(layer, (int(p[0]), int(p[1])), (r, r // 2), 0, 0, 360, 1.0, -1)
            layer = cv2.GaussianBlur(layer, (0, 0), r / 4)[..., None]
            img = np.clip(img * (1 - layer) + 255 * layer, 0, 255).astype(np.uint8)
    img = degrade(img, spec.blur, spec.noise, spec.light, spec.seed)
    return img, truth
