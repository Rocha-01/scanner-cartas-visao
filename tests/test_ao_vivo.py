"""Modo ao vivo: OCR em segundo plano, orientação das trilhas, diagnóstico da câmera e desenho rápido de textos."""

import time

import numpy as np
import pytest

from src.acquisition import VideoSource
from src.acquisition.quality import FrameHealth
from src.config import SAMPLE_VIDEOS, Params
from src.models.identifier import Identification, Level
from src.models.tracker import CardTracker
from src.pipeline import ScannerPipeline
from src.visualization.overlay import blit, text_sprite


@pytest.mark.ocr
def test_ocr_assincrono_identifica_sem_travar_o_quadro(catalog, ocr):
    pipe = ScannerPipeline(catalog=catalog, load_resources=False)
    pipe.identifier.ocr = ocr
    src = VideoSource(SAMPLE_VIDEOS / "mesa_demo.mp4")
    worst, names = 0.0, set()
    wanted = {"Hell Swarm", "Curse of Silence"}
    deadline = time.time() + 15                    # o 1º OCR é mais lento (Tesseract "frio"); não depende do nº de quadros
    try:
        for _ in range(60):                        # as duas cartas estão inteiras nos primeiros quadros do vídeo
            frame = src.read()
        while time.time() < deadline and not wanted <= names:
            t0 = time.perf_counter()
            an = pipe.analyze_frame(frame, Params(), async_ocr=True)   # mesmo quadro, como uma câmera parada
            worst = max(worst, time.perf_counter() - t0)
            names |= {c.label for c in an.cards if c.level in (Level.HIGH, Level.MEDIUM)}
            time.sleep(0.03)
    finally:
        src.release()
        pipe.close()
    assert wanted <= names
    assert worst < 0.3                             # nenhum quadro espera o OCR (que leva ~0,5 s)


def test_rastreador_trava_orientacao_e_corrige_cabeca_para_baixo():
    from src.models.card_detector import CardDetection
    tr = CardTracker()
    q = np.array([[100, 100], [200, 100], [200, 240], [100, 240]], np.float32)
    t = tr.update([CardDetection(q, 0.1, 0, 1)], 1.0)[0]
    ident = Identification(Level.HIGH, "ok", upside_down=True)
    tr.set_identification(t, ident)
    assert t.orientation_locked and not ident.upside_down
    assert np.allclose(t.quad[0], [200, 240])      # o "topo-esquerdo" da carta agora é o canto oposto


def test_diagnostico_camera_escura_e_congelada():
    dark, frozen, ok = FrameHealth(), FrameHealth(), FrameHealth()
    rng = np.random.default_rng(0)
    still = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    for _ in range(30):
        w_dark = dark.update(np.full((720, 1280, 3), 3, np.uint8))
        w_frozen = frozen.update(still)
        w_ok = ok.update(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
    assert "escura" in w_dark and "congelada" in w_frozen and w_ok is None


def test_sprite_de_texto_com_acentos_e_recorte_na_borda():
    img = np.zeros((50, 80, 3), np.uint8)
    spr = text_sprite("Maldição", 16, (255, 255, 255), (0, 0, 255))
    blit(img, spr, 60, 40)                          # metade fora da imagem: não pode dar erro
    assert img[45:, 60:].any() and text_sprite("Maldição", 16, (255, 255, 255), (0, 0, 255)) is spr


# ------------------------------------------------------------------ robustez da câmera (gravação da equipe)
def test_mancha_de_textura_nao_vira_carta():
    """Contorno serrilhado (mancha de carpete na máscara) com proporção de carta: rejeitado pela solidez."""
    import cv2
    from src.config import Params
    from src.models.card_detector import _as_card, solidity
    rng = np.random.default_rng(1)
    blob = np.zeros((400, 400), np.uint8)
    pts = []
    for k in range(60):                                 # "retângulo" 63:88 com borda muito irregular
        a = 2 * np.pi * k / 60
        r = 1.0 + rng.uniform(-0.35, 0.35)
        pts.append((200 + 110 * r * np.cos(a), 200 + 150 * r * np.sin(a)))
    c = np.array(pts, np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(blob, [c], 255)
    contour = max(cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    assert solidity(contour) < 0.88
    assert _as_card(contour, float(blob.size), Params(), "canny") is None
    rect = np.array([[100, 50], [226, 50], [226, 226], [100, 226]], np.int32).reshape(-1, 1, 2)
    assert solidity(rect) > 0.99


def test_trilha_so_aparece_depois_de_confirmada_e_volta_com_o_mesmo_id():
    from src.models.card_detector import CardDetection
    tr = CardTracker()
    q = np.array([[100, 100], [200, 100], [200, 240], [100, 240]], np.float32)
    det = lambda: CardDetection(q.copy(), 0.1, 0, 1)          # noqa: E731
    t = tr.update([det()], 0.5)[0]
    assert not t.confirmed                                    # 1º quadro: ainda não aparece
    tr.update([det()], 0.5)
    t = tr.update([det()], 0.5)[0]
    assert t.confirmed
    tr.set_identification(t, Identification(Level.HIGH, "ok"))
    for _ in range(12):                                       # some (mão na frente) por mais que max_misses
        tr.update([], 0.5)
    assert tr.tracks == []
    back = tr.update([det()], 0.5)[0]                         # reaparece no mesmo lugar
    assert back.track_id == t.track_id and back.identification.level == Level.HIGH and back.confirmed


def test_consenso_de_duas_leituras_confirma_e_nome_curto_aproximado_nao():
    from src.models.catalog import CardInfo, Match
    tr = CardTracker()
    from src.models.card_detector import CardDetection
    t = tr.update([CardDetection(np.zeros((4, 2), np.float32) + [[0, 0], [10, 0], [10, 14], [0, 14]], 0.1, 0, 1)], 1)[0]
    long_card = CardInfo("Thirst for Meaning", "", "", "")
    read = lambda s: Identification(Level.LOW, "x", "Thing for Mening", 40, [Match(long_card, long_card.name_en, "en", s, False)])  # noqa: E731
    assert tr.vote(t, read(0.83)).level == Level.LOW          # 1 voto
    assert tr.vote(t, read(0.84)).level == Level.MEDIUM       # 2 leituras independentes concordam
    short = CardInfo("Ready // Willing", "", "", "")
    from src.models.tracker import Track
    t2 = Track(99, np.zeros((4, 2), np.float32), None)
    r = Identification(Level.LOW, "x", "Oready", 40, [Match(short, "Ready", "en", 0.91, False)])
    tr.vote(t2, r)
    assert tr.vote(t2, r).level == Level.LOW                  # "Oready" ≈ "Ready": nome curto só vale se exato


def test_nome_curto_aproximado_fica_baixa():
    from src.models.catalog import CardInfo, Match
    from src.models.identifier import classify
    m = [Match(CardInfo("Ready // Willing", "", "", ""), "Ready", "en", 0.91, False)]
    assert classify(80, m, 0.82, "Oready") == Level.LOW


# ---------------------------------------------------------------- câmera real (celular como webcam)
def test_faixas_pretas_do_celular_sao_cortadas_e_quadro_preto_nao_decide():
    from src.acquisition.sources import BarCropper, content_box
    rng = np.random.default_rng(0)
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, 380:900] = rng.integers(30, 120, (720, 520, 3), dtype=np.uint8)   # imagem em pé no meio
    assert content_box(frame) == (380, 900, 0, 720)
    assert content_box(np.zeros_like(frame)) is None                           # câmera iniciando: sem decisão
    mesa_escura = rng.integers(0, 60, (720, 1280, 3), dtype=np.uint8)          # textura escura: não é faixa
    assert content_box(mesa_escura) == (0, 1280, 0, 720)
    crop = BarCropper()
    assert crop(np.zeros_like(frame)).shape == frame.shape                     # 1º quadro preto não trava o recorte
    assert crop(frame).shape == (720, 520, 3)


def test_moldura_da_imagem_nao_e_carta():
    from src.models.card_detector import CardDetection, _is_frame
    moldura = CardDetection(np.array([[0, 0], [507, 0], [507, 719], [0, 719]], np.float32), 0.99, 0.0, 1.0)
    carta = CardDetection(np.array([[100, 330], [430, 340], [424, 580], [100, 568]], np.float32), 0.2, 0.0, 1.0)
    assert _is_frame(moldura, 508, 720) and not _is_frame(carta, 508, 720)


def test_orientacao_estimada_pela_caixa_de_texto():
    from src.models.identifier import FLIP_SCORE, orientation_score
    card = np.full((880, 630, 3), (40, 60, 90), np.uint8)       # arte escura e colorida
    card[540:800, 50:580] = (215, 225, 230)                     # caixa de texto clara embaixo
    assert orientation_score(card) < -FLIP_SCORE
    assert orientation_score(np.ascontiguousarray(card[::-1, ::-1])) > FLIP_SCORE


def test_regiao_lisa_sem_conteudo_nao_e_carta():
    from src.models.card_detector import MIN_CONTENT_STD, content_contrast
    rng = np.random.default_rng(1)
    img = rng.integers(20, 40, (400, 400, 3), dtype=np.uint8)  # sombra / mesa lisa
    q = np.array([[50, 50], [200, 50], [200, 260], [50, 260]], np.float32)
    assert content_contrast(img, q) < MIN_CONTENT_STD
    img[120:240, 60:190] = 230                                  # "caixa de texto" clara
    assert content_contrast(img, q) >= MIN_CONTENT_STD


def test_salto_de_tamanho_isolado_nao_estraga_o_contorno():
    from src.models.card_detector import CardDetection
    tr = CardTracker()
    q = np.array([[100, 100], [330, 100], [330, 420], [100, 420]], np.float32)
    big = np.array([[40, 60], [330, 60], [330, 470], [40, 470]], np.float32)    # carta + sombra num quadro
    for _ in range(6):
        tr.update([CardDetection(q, 0.2, 0.0, 1.0)], 1.0)
    tr.update([CardDetection(big, 0.4, 0.0, 1.0)], 1.0)
    t = tr.tracks[0]
    assert np.allclose(np.sort(t.quad, axis=0), np.sort(q, axis=0)) and t.jumps == 1
    for _ in range(5):                                          # o novo tamanho persiste: a carta foi aproximada
        tr.update([CardDetection(big, 0.4, 0.0, 1.0)], 1.0)
    assert np.allclose(np.sort(tr.tracks[0].quad, axis=0), np.sort(big, axis=0))


@pytest.mark.skipif(not (SAMPLE_VIDEOS / "camera_real_1.mp4").exists(), reason="gravação da câmera real ausente")
def test_carta_real_na_mesa_com_textura_e_detectada_numa_unica_trilha():
    from src.models.card_detector import detect_cards
    from src.preprocessing.pipeline import preprocess_frame
    p = Params()
    src = VideoSource(SAMPLE_VIDEOS / "camera_real_1.mp4")
    found, extra, i = 0, 0, 0
    while (frame := src.read()) is not None:
        if i % 10 == 0 and i >= 30:
            dets = detect_cards(preprocess_frame(frame, p), frame, p)
            found += len(dets) >= 1
            extra += len(dets) > 1
        i += 1
    src.release()
    assert found >= 25 and extra <= 1          # 28 quadros amostrados
