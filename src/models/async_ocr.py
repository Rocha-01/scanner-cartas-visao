"""OCR em segundo plano para o modo ao vivo (câmera).

O OCR de uma carta leva ~0,4–0,7 s, enquanto detectar e rastrear leva ~7 ms. Se o OCR rodasse no mesmo laço,
a imagem congelaria a cada leitura. Aqui ele roda numa thread própria: o laço da câmera entrega a carta corrigida
(cópia) e segue desenhando os quadros; quando a leitura termina, o resultado é aplicado à trilha com o mesmo ID.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import numpy as np

from .identifier import CardIdentifier, Identification


@dataclass
class OcrJob:
    track_id: int
    card: np.ndarray
    min_score: float
    generation: int          # muda quando o rastreamento é reiniciado: descarta resultados antigos
    stage: int | None = None  # etapa da leitura (ver CardIdentifier.identify)


class AsyncIdentifier:
    def __init__(self, identifier: CardIdentifier, max_pending: int = 2, workers: int = 2,
                 alive=lambda track_id: True):
        self.identifier = identifier
        self.alive = alive        # a trilha ainda existe? (leituras de cartas que sumiram são descartadas sem rodar)
        self._jobs: queue.Queue[OcrJob | None] = queue.Queue(maxsize=max_pending)
        self._done: queue.Queue[tuple[int, int, Identification]] = queue.Queue()
        self._pending: set[int] = set()
        self._lock = threading.Lock()
        self.generation = 0
        # 2 threads: cada leitura é um processo do Tesseract, então duas cartas são lidas ao mesmo tempo
        self._threads = [threading.Thread(target=self._run, name=f"ocr-assincrono-{i}", daemon=True)
                         for i in range(workers)]
        for t in self._threads:
            t.start()

    def submit(self, track_id: int, card: np.ndarray, min_score: float, stage: int | None = None) -> bool:
        """Agenda a leitura. Devolve False se a fila estiver cheia ou a trilha já estiver na fila."""
        with self._lock:
            if track_id in self._pending:
                return False
            try:
                self._jobs.put_nowait(OcrJob(track_id, card.copy(), min_score, self.generation, stage))
            except queue.Full:
                return False
            self._pending.add(track_id)
            return True

    def is_pending(self, track_id: int) -> bool:
        with self._lock:
            return track_id in self._pending

    @property
    def queue_size(self) -> int:
        with self._lock:
            return len(self._pending)

    def collect(self) -> list[tuple[int, Identification]]:
        """Resultados prontos desde a última chamada (só os da geração atual do rastreamento)."""
        out = []
        while True:
            try:
                gen, tid, ident = self._done.get_nowait()
            except queue.Empty:
                return out
            if gen == self.generation:
                out.append((tid, ident))

    def reset(self) -> None:
        with self._lock:
            self.generation += 1
            self._pending.clear()
            while True:
                try:
                    self._jobs.get_nowait()
                except queue.Empty:
                    break

    def close(self) -> None:
        self.reset()
        for _ in self._threads:
            try:
                self._jobs.put(None, timeout=1)
            except queue.Full:
                pass
        # espera a leitura em andamento terminar (até ~1 leitura): encerrar o programa no meio de uma chamada ao
        # Tesseract deixava a pasta temporária em uso e o Python mostrava um erro ao sair
        for t in self._threads:
            t.join(timeout=5)

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            if not self.alive(job.track_id):         # a carta sumiu enquanto esperava na fila
                with self._lock:
                    self._pending.discard(job.track_id)
                continue
            try:
                ident = self.identifier.identify(job.card, job.min_score, job.stage)
            except Exception as e:  # noqa: BLE001 — erro no OCR não pode matar a thread
                from .identifier import Level
                ident = Identification(Level.NONE, f"Erro no OCR: {e}")
            with self._lock:
                self._pending.discard(job.track_id)
            self._done.put((job.generation, job.track_id, ident))
