"""Métricas de desempenho: tempo por etapa e quadros por segundo."""

from __future__ import annotations

import time


class FpsMeter:
    """Quadros por segundo com média móvel exponencial (estável para exibir na interface)."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.fps = 0.0
        self._last: float | None = None

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last is not None:
            dt = now - self._last
            if dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0 else self.alpha * inst + (1 - self.alpha) * self.fps
        self._last = now
        return self.fps
