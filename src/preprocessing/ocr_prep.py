"""Pré-processamento da região de interesse (faixa do nome) antes do OCR.

Adaptado de `jarvis_scanner/vision.py` (projeto JARVIS-MTG, do mesmo autor), simplificado: uma única variação
binarizada + uma em tons de cinza com nitidez.

1. Ampliação para ~110 px de altura (o Tesseract funciona melhor com letras de 30-40 px).
2. Remoção de ruído (Non-Local Means).
3. CLAHE para contraste local e inversão automática se o texto for claro sobre fundo escuro.
4. Nitidez (unsharp mask) e limiarização adaptativa.
5. Remoção dos componentes conectados que tocam a borda (resto da moldura, não letras).
"""

from __future__ import annotations

import cv2
import numpy as np

TARGET_HEIGHT = 110


def _clear_border_components(binary: np.ndarray) -> np.ndarray:
    inv = cv2.bitwise_not(binary)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    h, w = binary.shape
    out = binary.copy()
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if y == 0 or x == 0 or y + bh >= h or x + bw >= w:
            out[labels == i] = 255
    return out


def prepare_name_roi(region: np.ndarray) -> dict[str, np.ndarray]:
    """Devolve as etapas intermediárias; `sharp` e `binary` são as entradas usadas pelo OCR."""
    if region is None or region.size == 0:
        return {}
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if region.ndim == 3 else region
    factor = max(1.0, TARGET_HEIGHT / max(gray.shape[0], 1))
    gray = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=9, templateWindowSize=7, searchWindowSize=21)
    eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2, 8)).apply(denoised)
    if np.median(eq) < 110:          # texto claro sobre fundo escuro: inverte
        eq = cv2.bitwise_not(eq)
    blur = cv2.GaussianBlur(eq, (0, 0), 1.2)
    sharp = cv2.addWeighted(eq, 1.4, blur, -0.4, 0)
    binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                   blockSize=max(15, (TARGET_HEIGHT // 2) | 1), C=12)
    binary = _clear_border_components(binary)
    pad = lambda im: cv2.copyMakeBorder(im, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)  # noqa: E731
    return {"ampliada": gray, "sem_ruido": denoised, "clahe": eq, "sharp": pad(sharp), "binary": pad(binary)}
