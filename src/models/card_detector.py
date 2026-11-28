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


MIN_SOLIDITY = {"bordas finas": 0.80}   # demais máscaras (preenchidas pela morfologia): 0.88
MIN_SOLIDITY_DEFAULT = 0.88


def solidity(c: np.ndarray) -> float:
    """Área do contorno / área da envoltória convexa: ~1 para um retângulo, menor para uma mancha recortada."""
    return cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1.0)


def _as_card(c: np.ndarray, total: float, params: Params, method: str) -> CardDetection | None:
    area = cv2.contourArea(c)
    # Texturas (carpete, madeira) viram manchas na máscara de bordas; o contorno de uma mancha é serrilhado e, às
    # vezes, a aproximação por 4 vértices passa no teste de proporção. Medido na gravação da câmera da equipe:
    # manchas de textura com solidez ≤ 0,86; cartas ≥ 0,88 (máscaras preenchidas) e ≥ 0,86 (bordas finas).
    if solidity(c) < MIN_SOLIDITY.get(method.split("+")[0], MIN_SOLIDITY_DEFAULT):
        return None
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
    # Só a região da mancha (recorte com margem) e a transformada de distância: "distância à borda > r" é a erosão por
    # um disco de raio r, então UM cálculo substitui as 5 erosões com elementos de até 51x51 px sobre a imagem inteira
    # (medido: de ~52 ms para poucos ms por quadro na câmera, onde as manchas de textura disparam a separação).
    x, y, w, h = cv2.boundingRect(c)
    pad = 2
    blob = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    cv2.drawContours(blob, [c - [x - pad, y - pad]], -1, 255, -1)
    dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    for r in (4, 8, 12, 18, 25):
        core = (dist > r).astype(np.uint8) * 255
        parts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        parts = [p for p in parts if cv2.contourArea(p) >= 0.5 * min_area]
        if len(parts) >= 2:
            out = []
            for p in parts:
                piece = np.full(blob.shape, 255, np.uint8)
                cv2.drawContours(piece, [p], -1, 0, -1)
                # dilatação de volta pelo mesmo raio = pontos a até r da parte, limitados à mancha original
                grown = ((cv2.distanceTransform(piece, cv2.DIST_L2, 5) <= r) & (blob > 0)).astype(np.uint8) * 255
                cs, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cs:
                    out.append(max(cs, key=cv2.contourArea) + [x - pad, y - pad])
            return out
    return []


def _is_frame(d: CardDetection, w: int, h: int, tol: float = 0.03) -> bool:
    """O quadrilátero é a própria moldura da imagem (3+ cantos nos cantos da imagem): acontece quando a textura da mesa
    enche a máscara até a borda — e, com a imagem em pé do celular (~9:16 recortada), a moldura tem quase a proporção
    de uma carta. Ela "engolia" a carta verdadeira na seleção (fica o maior contorno)."""
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    lim = tol * float(np.hypot(w, h))
    near = sum(float(np.min(np.linalg.norm(corners - p, axis=1))) < lim for p in np.asarray(d.quad, np.float32))
    return near >= 3


def _line_intersection(l1, l2) -> np.ndarray | None:
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-6:
        return None
    t = ((x2 - x1) * (-vy2) - (y2 - y1) * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1], np.float32)


def refine_quad(gray: np.ndarray, quad: np.ndarray, band: float) -> np.ndarray:
    """Refina os cantos de um quadrilátero achado na escala reduzida (erro de ~1 px reduzido = 4 px aqui).

    Para cada lado, pega os pixels de borda (Canny sem CLAHE) a até `band` px do lado, longe dos cantos, e ajusta
    uma reta robusta (Huber: a textura da mesa perto do lado pesa pouco); os novos cantos são as intersecções das
    retas vizinhas. Lado sem bordas suficientes ou canto que "fugiria" mais que 2x a banda: mantém o original.
    Sem isso, uma carta a poucos px da borda da imagem era dada como cortada (canto estimado fora da imagem).
    """
    q = np.asarray(quad, np.float32).reshape(4, 2)
    h, w = gray.shape[:2]
    m = int(np.ceil(band)) + 2
    x0, y0 = max(int(q[:, 0].min()) - m, 0), max(int(q[:, 1].min()) - m, 0)
    x1, y1 = min(int(q[:, 0].max()) + m + 1, w), min(int(q[:, 1].max()) + m + 1, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return q
    edges = cv2.Canny(cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 0), 50, 150)
    ys, xs = np.nonzero(edges)
    if len(xs) < 20:
        return q
    pts = np.stack([xs + x0, ys + y0], axis=1).astype(np.float32)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1:
            return q
        u = d / length
        rel = pts - a
        along = rel @ u
        dist = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        sel = pts[(dist <= band) & (along > 0.15 * length) & (along < 0.85 * length)]
        if len(sel) < max(10, 0.2 * length):
            lines.append((u[0], u[1], a[0], a[1]))           # poucas bordas: mantém o lado original
            continue
        vx, vy, cx, cy = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((vx, vy, cx, cy))
    out = []
    for i in range(4):
        c = _line_intersection(lines[(i - 1) % 4], lines[i])
        if c is None or np.linalg.norm(c - q[i]) > 2 * band:
            return q
        out.append(c)
    return np.array(out, np.float32)


MIN_CONTENT_STD = 20.0


def content_contrast(image: np.ndarray, quad: np.ndarray) -> float:
    """Desvio-padrão do cinza no miolo da região corrigida (63x88 px). Medido: cartas verdadeiras (fotos reais,
    cenas sintéticas, vídeos, câmera) >= 25; quadriláteros falsos na sombra escura / mesa da câmera real <= 23,
    quase todos <= 18."""
    dst = np.array([[0, 0], [62, 0], [62, 87], [0, 87]], np.float32)
    m = cv2.getPerspectiveTransform(upright_corners(quad), dst)
    small = cv2.warpPerspective(image, m, (63, 88), flags=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return float(gray[8:-8, 6:-6].std())


def _inside(a: CardDetection, b: CardDetection) -> bool:
    """O centro de `a` está dentro do quadrilátero de `b`."""
    return cv2.pointPolygonTest(b.quad.reshape(-1, 1, 2).astype(np.float32), a.center, False) >= 0


def _is_group(d: CardDetection, cands: list[CardDetection]) -> bool:
    kids = [k for k in cands if k is not d and k.area_fraction < 0.9 * d.area_fraction and _inside(k, d)]
    for a in kids:
        peers = [a]
        for b in kids:
            if b is a or not (0.6 < b.area_fraction / a.area_fraction < 1.67):
                continue
            if all(not _inside(b, q) and not _inside(q, b) for q in peers):
                peers.append(b)
        if len(peers) >= 3 or (len(peers) == 2 and sum(q.area_fraction for q in peers) >= 0.8 * d.area_fraction):
            return True
    return False


def _select(cands: list[CardDetection]) -> list[CardDetection]:
    """Escolhe as cartas entre os candidatos de TODOS os níveis da hierarquia de contornos.

    1. Grupo: um quadrilátero que contém candidatos separados entre si, de tamanhos parecidos, que juntos cobrem
       quase todo ele (a grade de cartas; duas cartas encostadas, que juntas têm quase a proporção de uma carta
       deitada) não é uma carta — descartado. Dentro de UMA carta também há retângulos separados com proporção
       parecida (caixa da arte, caixa de texto), mas eles cobrem só ~65 % dela: por isso o limite de 80 %.
    2. Duplicatas aninhadas: a borda externa e a moldura interna da MESMA carta são ambas retângulos 63:88.
       Fica o maior (a borda); a moldura só sobra quando a borda não aparece (ex.: carta preta sobre mesa preta).
    """
    keep = [d for d in cands if not _is_group(d, cands)]
    selected: list[CardDetection] = []
    for d in sorted(keep, key=lambda x: x.area_fraction, reverse=True):
        clash = next((i for i, s in enumerate(selected) if _inside(d, s) or _inside(s, d)), None)
        if clash is None:
            selected.append(d)
        elif selected[clash].area_fraction < 1.15 * d.area_fraction and d.score > selected[clash].score:
            # quase-duplicatas (mesma carta vista por máscaras diferentes): fica o contorno de melhor forma, não o
            # maior — o maior pode incluir a sombra e "encostar" na borda da imagem (medido no vídeo de teste)
            selected[clash] = d
    return selected


def _candidates(mask: np.ndarray, params: Params, method: str) -> list[CardDetection]:
    total = float(mask.shape[0] * mask.shape[1])
    min_area = params.min_area_pct / 100.0 * total
    # RETR_CCOMP: todos os contornos, inclusive os internos (com RETR_EXTERNAL, cartas lado a lado — grade, cartas
    # encostadas — viravam um único contorno externo e nenhuma era encontrada), sabendo quais são externos.
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    order = sorted(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]), reverse=True)[:300]
    cands = []
    for i in order:
        c = contours[i]
        area = cv2.contourArea(c)
        if area < min_area:
            break
        if area > 0.97 * total:          # contorno da própria moldura da imagem
            continue
        det = _as_card(c, total, params, method)
        if det is not None:
            cands.append(det)
        elif area >= 1.6 * min_area and hierarchy[0][i][3] == -1:   # contorno externo: pode ser cartas unidas
            for piece in _split_blob(c, mask.shape[:2], min_area):
                if cv2.contourArea(piece) >= min_area:
                    d = _as_card(piece, total, params, method + "+separação")
                    if d is not None:
                        cands.append(d)
    return cands


def detect_cards(pre: PreprocessResult, image: np.ndarray, params: Params) -> list[CardDetection]:
    """Detecta as cartas e calcula a homografia de cada uma. Lista vazia = nenhuma carta (não é erro)."""
    # candidatos de três máscaras, escolhidos juntos: morfologia forte (contorno com falhas), bordas finas (cartas
    # lado a lado em fotos reais) e limiarização adaptativa (pouco contraste, desfoque)
    coarse, f = pre.coarse_mask()
    reduced = _candidates(coarse, params, "reduzida")
    for d in reduced:                            # escala reduzida -> espaço de trabalho, cantos refinados
        d.quad = refine_quad(pre.gray, d.quad * f, band=2.0 * f)
    h, w = pre.gray.shape[:2]
    cands = (_candidates(pre.mask, params, "canny") + _candidates(pre.light_mask(), params, "bordas finas")
             + _candidates(pre.alt_mask(), params, "adaptativa"))
    dets = _select([d for d in cands if not _is_frame(d, w, h)])
    # escala reduzida só como reserva: onde a escala normal não achou carta (cantos menos precisos — medido na
    # câmera simulada: competindo com a escala normal, trocava contornos bons por piores)
    for d in _select([d for d in reduced if not _is_frame(d, w, h)]):
        if not any(_inside(d, s) or _inside(s, d) for s in dets):
            dets.append(d)
    for d in dets:
        d.quad = pre.to_original(d.quad)          # espaço de trabalho -> imagem original
    # carta tem conteúdo (caixa de texto clara, arte, moldura); sombra e mesa lisa não
    dets = [d for d in dets if content_contrast(image, d.quad) >= MIN_CONTENT_STD]
    # ordem de leitura estável: de cima para baixo, da esquerda para a direita
    dets.sort(key=lambda d: (round(d.center[1] / 80), d.center[0]))
    return dets
