"""Tratamento de entradas inválidas: nenhuma deve derrubar a aplicação, todas viram InputError com mensagem."""

import numpy as np
import pytest

from src.acquisition import CameraSource, InputError, VideoSource, load_image
from src.acquisition.sources import validate_frame
from src.config import DATA_SAMPLES, SAMPLE_IMAGES, SAMPLE_VIDEOS

INVALID = DATA_SAMPLES / "invalidos"


def test_carrega_imagem_valida():
    img = load_image(SAMPLE_IMAGES / "facil_01.jpg")
    assert img.ndim == 3 and img.dtype == np.uint8


@pytest.mark.parametrize("name, expected", [
    ("imagem_corrompida.jpg", "corrompido"),
    ("arquivo_vazio.png", "vazio"),
    ("documento.txt", "não suportado"),
    ("imagem_minuscula.jpg", "resolução muito baixa"),
])
def test_arquivos_invalidos(name, expected):
    with pytest.raises(InputError, match=expected):
        load_image(INVALID / name)


def test_arquivo_inexistente():
    with pytest.raises(InputError, match="não encontrado"):
        load_image(SAMPLE_IMAGES / "nao_existe.jpg")


def test_video_invalido():
    with pytest.raises(InputError):
        VideoSource(INVALID / "documento.txt")


def test_video_de_demonstracao_abre():
    v = VideoSource(SAMPLE_VIDEOS / "mesa_demo.mp4")
    assert v.read() is not None
    v.release()


def test_camera_inexistente_da_mensagem_clara():
    with pytest.raises(InputError, match="Nenhuma câmera"):
        CameraSource(index=97)


def test_validate_frame_converte_cinza_e_bgra():
    assert validate_frame(np.zeros((100, 100), np.uint8)).shape == (100, 100, 3)
    assert validate_frame(np.zeros((100, 100, 4), np.uint8)).shape == (100, 100, 3)
    with pytest.raises(InputError):
        validate_frame(None)
