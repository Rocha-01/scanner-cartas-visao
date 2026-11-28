"""Etapa 1 e 2 da pipeline: aquisição (imagem, vídeo, câmera) e validação da entrada.

Todos os erros previsíveis viram `InputError` com uma mensagem em português, que a interface mostra ao usuário
sem encerrar a aplicação.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MIN_SIDE = 64              # imagens menores que isso não têm resolução para ler o nome da carta
MAX_FILE_MB = 200


class InputError(Exception):
    """Entrada inválida ou indisponível (arquivo, vídeo ou câmera)."""


def _check_file(path: str | Path, allowed: set[str], kind: str) -> Path:
    p = Path(path)
    if not str(path).strip():
        raise InputError(f"Nenhum arquivo de {kind} foi selecionado.")
    if not p.exists():
        raise InputError(f"Arquivo não encontrado: {p}")
    if not p.is_file():
        raise InputError(f"O caminho não é um arquivo: {p}")
    if p.suffix.lower() not in allowed:
        raise InputError(
            f"Formato '{p.suffix or '(sem extensão)'}' não suportado para {kind}. "
            f"Use: {', '.join(sorted(allowed))}."
        )
    size_mb = p.stat().st_size / 1e6
    if size_mb == 0:
        raise InputError(f"O arquivo está vazio: {p.name}")
    if size_mb > MAX_FILE_MB:
        raise InputError(f"Arquivo muito grande ({size_mb:.0f} MB; limite {MAX_FILE_MB} MB).")
    return p


def load_image(path: str | Path) -> np.ndarray:
    """Lê uma imagem colorida (BGR, uint8). Funciona com caminhos com acentos no Windows."""
    p = _check_file(path, IMAGE_EXTENSIONS, "imagem")
    # cv2.imread falha com caminhos não-ASCII no Windows; imdecode sobre os bytes evita o problema.
    data = np.fromfile(str(p), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise InputError(f"Não foi possível decodificar '{p.name}': o arquivo está corrompido ou não é uma imagem.")
    return validate_frame(image, p.name)


def validate_frame(image: np.ndarray | None, origin: str = "quadro") -> np.ndarray:
    """Garante uma imagem BGR uint8 com tamanho mínimo; converte tons de cinza e BGRA."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise InputError(f"{origin}: imagem vazia.")
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    h, w = image.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise InputError(f"{origin}: resolução muito baixa ({w}x{h}); o mínimo é {MIN_SIDE}px no menor lado.")
    return image


class VideoSource:
    """Vídeo gravado. `read()` devolve None no fim do arquivo."""

    is_live = False

    def __init__(self, path: str | Path):
        p = _check_file(path, VIDEO_EXTENSIONS, "vídeo")
        self.name = p.name
        self.cap = cv2.VideoCapture(str(p))
        if not self.cap.isOpened():
            raise InputError(f"Não foi possível abrir o vídeo '{p.name}' (codec não suportado ou arquivo corrompido).")
        ok, first = self.cap.read()
        if not ok or first is None:
            self.cap.release()
            raise InputError(f"O vídeo '{p.name}' não tem quadros legíveis.")
        validate_frame(first, p.name)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 25.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        self.cap.release()


class CameraSource:
    """Webcam (UVC/DirectShow). Lança `InputError` se a câmera não existir ou não entregar imagem."""

    is_live = True

    def __init__(self, index: int = 0, width: int = 1920, height: int = 1080):
        # 1080p quando a câmera suporta (a câmera usa a maior resolução que tiver até esse valor): 1,5x mais pixels
        # em cada carta do que 720p — o nome de uma carta a ~50 cm da câmera fica legível para o OCR
        self.name = f"Câmera {index}"
        self.cap = _open_camera(index)
        if self.cap is None:
            raise InputError(
                f"Nenhuma câmera disponível no índice {index}. Verifique se ela está conectada, se outro programa "
                "a está usando e se o Windows permite o acesso (Configurações › Privacidade › Câmera)."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 30.0      # alguns drivers devolvem -1
        self.index = index
        self.failures = 0

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.failures += 1
            if self.failures > 30:
                raise InputError(f"{self.name} parou de enviar imagens (desconectada?).")
            return np.empty(0)          # quadro perdido: o chamador ignora e tenta de novo
        self.failures = 0
        return frame

    def release(self) -> None:
        self.cap.release()


def _open_camera(index: int) -> cv2.VideoCapture | None:
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                return cap
        cap.release()
    return None


def list_cameras(max_index: int = 4) -> list[int]:
    """Índices de câmeras que abrem e entregam um quadro (pode levar alguns segundos)."""
    found = []
    for i in range(max_index + 1):
        cap = _open_camera(i)
        if cap is not None:
            found.append(i)
            cap.release()
    return found
