"""Diagnóstico simples do sinal da câmera ao vivo (escura, congelada ou desfocada).

Motivação: nesta máquina de teste havia três "câmeras" — uma quase preta (tampada/sem luz), uma estática
(câmera virtual de um software de vídeo) e uma totalmente preta. Sem um aviso, o usuário veria só "nenhuma carta".
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class FrameHealth:
    def __init__(self, window: int = 30):
        self.brightness: deque[float] = deque(maxlen=window)
        self.motion: deque[float] = deque(maxlen=window)
        self.sharp: deque[float] = deque(maxlen=window)
        self._prev: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> str | None:
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.brightness.append(float(gray.mean()))
        self.sharp.append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
        if self._prev is not None:
            self.motion.append(float(np.abs(gray - self._prev).mean()))
        self._prev = gray
        return self.warning()

    def warning(self) -> str | None:
        if len(self.brightness) < self.brightness.maxlen:
            return None
        if max(self.brightness) < 12:
            return "Imagem escura: a câmera está tampada, sem luz ou é o índice errado (tecla C troca)."
        if self.motion and max(self.motion) < 0.05:
            return "Imagem congelada: pode ser uma câmera virtual ou o índice errado (tecla C troca)."
        if np.median(self.sharp) < 8:
            return "Imagem muito desfocada: ajuste o foco ou afaste a carta da lente."
        return None
