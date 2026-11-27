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
