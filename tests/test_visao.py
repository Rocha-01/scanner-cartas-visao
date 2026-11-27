"""Pré-processamento, detecção, perspectiva, mapeamento de coordenadas, rastreamento e métricas."""

import cv2
import numpy as np
import pytest

from src.config import Params
from src.metrics import cer, levenshtein, match_detections, quad_iou
from src.models.card_detector import CARD_H, CARD_W, detect_cards, order_points, warp_card
from src.models.tracker import CardTracker
from src.preprocessing import preprocess_frame, resize_keep_aspect
from src.synthetic import SceneCard, SceneSpec, background, render_scene
from src.visualization import ViewMapper, card_to_image


def scene(**kw):
    spec = SceneSpec("t.jpg", "teste", [SceneCard("Lightning Bolt", "en", (640, 360), 560, **kw)], seed=3)
    return render_scene(spec)


def test_resize_mantem_proporcao():
    img = np.zeros((1080, 1920, 3), np.uint8)
    out, s = resize_keep_aspect(img, 960)
    assert out.shape[:2] == (540, 960) and s == pytest.approx(0.5)
    small, s2 = resize_keep_aspect(np.zeros((100, 200, 3), np.uint8), 960)
    assert small.shape[:2] == (100, 200) and s2 == 1.0      # nunca amplia


def test_preprocessamento_gera_mascara_binaria():
    img, _ = scene()
    pre = preprocess_frame(img, Params())
    assert pre.mask.shape == pre.work.shape[:2]
    assert set(np.unique(pre.mask)) <= {0, 255}


@pytest.mark.parametrize("angle, tilt", [(0, 0), (25, 0), (-35, 0.1)])
def test_detecta_carta_com_iou_alto(angle, tilt):
    img, truth = scene(angle=angle, tilt=tilt)
    pre = preprocess_frame(img, Params())
    dets = detect_cards(pre, img, Params())
    assert len(dets) == 1
    assert quad_iou(dets[0].quad, np.array(truth[0]["quad"])) > 0.9


def test_mesa_vazia_sem_deteccoes():
    img = background(1280, 720, seed=1)
    assert detect_cards(preprocess_frame(img, Params()), img, Params()) == []


def test_parametro_area_minima_filtra():
    img, _ = scene()
    p = Params(min_area_pct=40)               # carta ocupa ~24 % da imagem
    assert detect_cards(preprocess_frame(img, p), img, p) == []


def test_perspectiva_e_homografia_inversa():
    img, truth = scene(angle=20, tilt=0.08)
    quad = np.array(truth[0]["quad"], np.float32)
    warped, h_inv = warp_card(img, quad)
    assert warped.shape[:2] == (CARD_H, CARD_W)
    corners = np.array([[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]], np.float32)
    back = card_to_image(corners, h_inv)
    assert quad_iou(back, quad) > 0.98       # carta -> imagem recupera os cantos originais


def test_mapeamento_interface_ida_e_volta():
    m = ViewMapper.fit(1280, 720, 800, 800)
    assert m.scale == pytest.approx(0.625)
    assert m.offset_x == pytest.approx(0) and m.offset_y == pytest.approx((800 - 450) / 2)
    pts = np.array([[0, 0], [1279, 719], [640, 360]], float)
    assert np.allclose(m.view_to_image(m.image_to_view(pts)), pts)
    assert not m.contains_view_point(400, 10)   # faixa vazia do letterbox


def test_order_points():
    q = order_points(np.array([[10, 90], [90, 90], [10, 10], [90, 10]]))
    assert q.tolist() == [[10, 10], [90, 10], [90, 90], [10, 90]]


@pytest.mark.parametrize("angle", [0, 30, 45, 60, 90, 135, -45])
def test_order_points_sempre_quatro_cantos_distintos(angle):
    """Regressão: a ~45° a ordenação antiga repetia um canto e a perspectiva saía cruzada."""
    from src.synthetic import card_corners
    q = order_points(card_corners((500, 300), 300, angle)[[2, 0, 3, 1]])
    assert len({tuple(p) for p in q.round(2).tolist()}) == 4
    assert cv2.contourArea(q) > 0                   # sentido horário na imagem (área com sinal positivo)


def test_rastreador_mantem_id_e_suaviza():
    from src.models.card_detector import CardDetection
    tr = CardTracker()
    base = np.array([[100, 100], [200, 100], [200, 240], [100, 240]], np.float32)
    ids = []
    for i in range(5):
        jitter = base + (8 if i % 2 else -8)
        tracks = tr.update([CardDetection(jitter, 0.1, 0.0, 1.0)], smoothing=0.3)
        ids.append(tracks[0].track_id)
    assert set(ids) == {1}
    # com suavização, o tremor de ±8 px fica bem menor que 8
    assert np.abs(tracks[0].quad - base).max() < 8
    assert len(tracks[0].history) == 5


def test_metricas_texto_e_deteccao():
    assert levenshtein("kitten", "sitting") == 3
    assert cer("Raio", "Raio") == 0 and cer("Ra1o", "Raio") == pytest.approx(0.25)
    a = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32)
    assert quad_iou(a, a) == pytest.approx(1.0)
    assert quad_iou(a, a + 20) == 0.0
    matched, fp, fn = match_detections([a, a + 100], [a])
    assert len(matched) == 1 and fp == 1 and fn == 0
