"""Gera as figuras usadas no README, na documentação e na apresentação (docs/capturas/).

    python tools/gerar_figuras.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acquisition import load_image  # noqa: E402
from src.config import RESULTS_DIR, ROOT, SAMPLE_IMAGES, SAMPLE_SYNTH, Params  # noqa: E402
from src.models.identifier import name_roi_rect  # noqa: E402
from src.pipeline import ScannerPipeline  # noqa: E402
from src.preprocessing import prepare_name_roi  # noqa: E402
from src.visualization import comparison_view, draw_analysis, save_image  # noqa: E402
from src.visualization.overlay import _titled  # noqa: E402

OUT = ROOT / "docs" / "capturas"


def pipeline_steps(pipe: ScannerPipeline, file: str) -> np.ndarray:
    """Todas as etapas para uma imagem: quadro -> máscara -> carta corrigida -> ROI -> entrada do OCR."""
    params = Params()
    img = load_image(file)
    an = pipe.analyze_image(img, params)
    card = an.cards[0]
    h = 300
    row1 = [_titled(img, "1. Original", h), _titled(an.pre.equalized, "2. Cinza + CLAHE", h),
            _titled(an.pre.edges, "3. Canny", h), _titled(an.pre.mask, "4. Morfologia", h)]
    ident = card.identification
    x0, y0, x1, y1 = ident.roi_rect if ident is not None and ident.roi_rect else name_roi_rect()   # faixa realmente lida
    warped = card.warped.copy()
    cv2.rectangle(warped, (x0, y0), (x1, y1), (255, 0, 255), 4)
    stages = prepare_name_roi(card.warped[y0:y1, x0:x1])
    result = draw_analysis(an, params)
    row2 = [_titled(result, "5. Detecção + resultado", h), _titled(warped, "6. Perspectiva corrigida", h)]
    roi_panel = np.full((h, 520, 3), 245, np.uint8)
    y = 10
    for key, title in (("ampliada", "7. ROI ampliada"), ("clahe", "8. Sem ruído + CLAHE"), ("binary", "9. Entrada do OCR")):
        im = cv2.cvtColor(stages[key], cv2.COLOR_GRAY2BGR)
        im = cv2.resize(im, (500, max(1, round(500 * im.shape[0] / im.shape[1]))))
        im = _titled(im, title, min(im.shape[0], 85))
        roi_panel[y:y + im.shape[0], 10:10 + im.shape[1]] = im
        y += im.shape[0] + 8
    row2.append(roi_panel)
    w1 = sum(p.shape[1] for p in row1)
    r2 = np.hstack(row2)
    r2 = cv2.copyMakeBorder(r2, 0, 0, 0, max(0, w1 - r2.shape[1]), cv2.BORDER_CONSTANT, value=(30, 30, 30))
    return np.vstack([np.hstack(row1), r2[:, :w1]])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = ScannerPipeline()
    save_image(OUT / "etapas_pipeline.jpg", pipeline_steps(pipe, SAMPLE_SYNTH / "perspectiva_01.jpg"))
    save_image(OUT / "etapas_pipeline_real.jpg", pipeline_steps(pipe, SAMPLE_IMAGES / "91e1eEo2AoL.jpg"))
    an = pipe.analyze_image(load_image(SAMPLE_IMAGES / "91xdX91Fg6L.jpg"), Params())
    save_image(OUT / "comparacao_grade_real.jpg", comparison_view(an, draw_analysis(an, Params()), 360))
    an = pipe.analyze_image(load_image(SAMPLE_SYNTH / "multiplas_01.jpg"), Params())
    save_image(OUT / "comparacao_multiplas_01.jpg", comparison_view(an, draw_analysis(an, Params()), 360))
    # exemplos de acerto e erro (gerados por tools/avaliar.py em results/saidas_*)
    for folder, prefix, names in (
        ("saidas_reais", "saida_real_", ["91xdX91Fg6L.jpg", "91e1eEo2AoL.jpg", "Bee_Sting_card_from_Portal-354x472_large.jpg",
                                         "dfc-1.jpg", "images (1).jpg"]),
        ("saidas_sinteticas", "saida_", ["multiplas_02.jpg", "limite_03_cartas_encostadas.jpg", "limite_04_fundo_escuro.jpg",
                                         "limite_06_reflexo_no_nome.jpg", "negativo_02_objeto_quadrado.jpg"]),
    ):
        for name in names:
            src = RESULTS_DIR / folder / name
            if src.exists():
                shutil.copy(src, OUT / (prefix + name.replace(" ", "_").replace("(", "").replace(")", "")))
    print(f"figuras em {OUT}")


if __name__ == "__main__":
    main()
