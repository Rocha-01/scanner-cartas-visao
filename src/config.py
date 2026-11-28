"""Caminhos do projeto (sempre relativos à raiz do repositório) e parâmetros ajustáveis pela interface."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_SAMPLES = ROOT / "data_samples"
SAMPLE_IMAGES = DATA_SAMPLES / "imagens"          # fotos REAIS de cartas (conjunto principal)
SAMPLE_SYNTH = DATA_SAMPLES / "sinteticas"        # cenas geradas por código, com a posição exata de cada carta
SAMPLE_VIDEOS = DATA_SAMPLES / "video"
CATALOG_FILE = DATA_SAMPLES / "catalogo_cartas.csv.gz"
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class Params:
    """Todos os parâmetros que a interface permite alterar sem editar o código.

    Os valores padrão foram escolhidos com o conjunto de teste em `data_samples/` (ver docs/METRICAS.md).
    """

    # --- Pré-processamento -------------------------------------------------------------------
    work_size: int = 960            # maior lado da imagem de trabalho (px); mantém a proporção
    clahe_clip: float = 2.0         # limite do CLAHE (equalização local de contraste)
    blur_kernel: int = 5            # tamanho do filtro gaussiano (ímpar)
    canny_low: int = 40             # limiar inferior do Canny
    canny_high: int = 140           # limiar superior do Canny
    morph_kernel: int = 5           # elemento estruturante da dilatação/fechamento

    # --- Detecção de cartas ----------------------------------------------------------------
    min_area_pct: float = 3.0       # área mínima de uma carta (% da imagem)
    max_aspect_error: float = 0.20  # desvio tolerado da proporção 63:88 (0.20 = 20 %)

    # --- Identificação (OCR + catálogo) ----------------------------------------------------
    ocr_enabled: bool = True
    min_match_score: float = 0.82   # similaridade mínima para MÉDIA (0,72 deixava passar "BY anal og" → "Canal")

    # --- Representação gráfica / vídeo -----------------------------------------------------
    smoothing: float = 0.5          # peso do quadro novo na média exponencial dos cantos (1 = sem suavização)
    overlay_alpha: float = 0.35     # transparência da camada de preenchimento
    show_trajectory: bool = True

    def with_(self, **changes) -> "Params":
        return replace(self, **changes)
