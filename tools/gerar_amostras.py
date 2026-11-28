"""Gera as entradas de demonstração e o conjunto de teste com verdade de referência.

    python tools/gerar_amostras.py

Saídas (caminhos relativos à raiz do projeto):
    data_samples/sinteticas/*.jpg       cenas sintéticas de teste (30)
    data_samples/sinteticas/verdade.json  posição (4 cantos) e nome de cada carta em cada cena
    data_samples/video/mesa_demo.mp4    vídeo de 6 s com 3 cartas em movimento
    data_samples/video/verdade.json     posição e ID de cada carta em cada quadro
    data_samples/invalidos/             arquivos propositalmente inválidos (teste de tratamento de erros)
    data_samples/video/camera_simulada.mp4  "webcam" simulada: cartas REAIS pequenas sobre mesa de carpete, com
                                        ruído, desfoque, JPEG, tremor e variação de exposição (+ camera_simulada.json)

O gerador é determinístico (sementes fixas): rodar de novo produz os mesmos arquivos.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CATALOG_FILE, DATA_SAMPLES, SAMPLE_SYNTH, SAMPLE_VIDEOS  # noqa: E402
from src.models.catalog import CardCatalog  # noqa: E402
from src.synthetic import SceneCard, SceneSpec, background, card_corners, paste_card, render_card, render_scene  # noqa: E402


def build_specs(names_en: list[str], names_pt: list[str]) -> list[SceneSpec]:
    rng = np.random.default_rng(42)
    names = [(n, "en") for n in names_en] + [(n, "pt") for n in names_pt]
    rng.shuffle(names)
    it = iter(names)
    specs: list[SceneSpec] = []

    def card(**kw):
        n, lang = next(it)
        return SceneCard(n, lang, **kw)

    for i in range(8):        # fácil: frontal, pouca rotação
        specs.append(SceneSpec(f"facil_{i + 1:02d}.jpg", "fácil",
                               [card(center=(640 + rng.uniform(-150, 150), 360), height=rng.uniform(560, 640),
                                     angle=rng.uniform(-10, 10))], seed=i))
    for i in range(6):        # rotação forte + perspectiva (+ uma de cabeça para baixo)
        specs.append(SceneSpec(f"perspectiva_{i + 1:02d}.jpg", "perspectiva/rotação",
                               [card(center=(640, 370), height=rng.uniform(500, 600), angle=rng.uniform(-40, 40),
                                     tilt=rng.uniform(0.05, 0.14), upside_down=(i == 5))],
                               bg="feltro" if i % 2 else "madeira", seed=100 + i))
    hard = [dict(blur=2.2), dict(noise=14), dict(light=0.6), dict(blur=1.2, noise=8, light=0.3)]
    for i, deg in enumerate(hard):   # difícil: desfoque, ruído, iluminação desigual
        specs.append(SceneSpec(f"dificil_{i + 1:02d}.jpg", "difícil",
                               [card(center=(640, 360), height=rng.uniform(420, 600), angle=rng.uniform(-20, 20))],
                               seed=200 + i, **deg))
    layouts = [[(330, 360), (900, 360)], [(250, 380), (640, 340), (1030, 380)],
               [(380, 360), (900, 380)], [(260, 360), (640, 360), (1020, 360)]]
    for i, centers in enumerate(layouts):   # várias cartas
        h = 420 if len(centers) == 3 else 520
        specs.append(SceneSpec(f"multiplas_{i + 1:02d}.jpg", "várias cartas",
                               [card(center=c, height=h, angle=rng.uniform(-15, 15)) for c in centers],
                               bg="feltro" if i % 2 else "madeira", seed=300 + i))
    # limites: casos em que se ESPERA falha parcial, para documentar as limitações do método
    specs.append(SceneSpec("limite_01_carta_pequena.jpg", "limites", [card(center=(640, 360), height=150, angle=5)],
                           seed=500))
    specs.append(SceneSpec("limite_02_desfoque_extremo.jpg", "limites", [card(center=(640, 360), height=560, angle=-6)],
                           seed=501, blur=5.0))
    specs.append(SceneSpec("limite_03_cartas_encostadas.jpg", "limites",
                           [card(center=(500, 360), height=520, angle=0), card(center=(500 + 520 * 63 / 88, 360),
                                                                              height=520, angle=0)], seed=502))
    specs.append(SceneSpec("limite_04_fundo_escuro.jpg", "limites", [card(center=(640, 360), height=560, angle=12)],
                           seed=503, bg="escuro"))
    specs.append(SceneSpec("limite_05_perspectiva_extrema.jpg", "limites",
                           [card(center=(640, 380), height=520, angle=0, tilt=0.30)], seed=504))
    specs.append(SceneSpec("limite_06_reflexo_no_nome.jpg", "limites", [card(center=(640, 360), height=580, angle=4)],
                           seed=505, glare=True))
    specs.append(SceneSpec("negativo_01_mesa_vazia.jpg", "negativo", [], seed=400))
    specs.append(SceneSpec("negativo_02_objeto_quadrado.jpg", "negativo", [], seed=401, distractor=True, bg="feltro"))
    return specs


def write_jpg(path: Path, img: np.ndarray, q: int = 90) -> None:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    assert ok
    buf.tofile(str(path))


def make_images(catalog: CardCatalog) -> None:
    SAMPLE_SYNTH.mkdir(parents=True, exist_ok=True)
    specs = build_specs(catalog.random_names(20, seed=1, lang="en"), catalog.random_names(20, seed=2, lang="pt"))
    manifest = []
    for s in specs:
        img, truth = render_scene(s)
        write_jpg(SAMPLE_SYNTH / s.file, img)
        manifest.append({"file": s.file, "category": s.category, "cards": truth,
                         "conditions": {"blur": s.blur, "noise": s.noise, "light": s.light, "bg": s.bg}})
    (SAMPLE_SYNTH / "verdade.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(specs)} imagens em {SAMPLE_SYNTH}")


def make_video(catalog: CardCatalog, seconds: float = 6.0, fps: int = 20) -> None:
    SAMPLE_VIDEOS.mkdir(parents=True, exist_ok=True)
    w, h = 960, 540
    names = catalog.random_names(2, seed=7, lang="en") + catalog.random_names(1, seed=8, lang="pt")
    cards = [render_card(n, seed=50 + i) for i, n in enumerate(names)]
    bg = background(w, h, "madeira", seed=9)
    path = SAMPLE_VIDEOS / "mesa_demo.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise SystemExit("Não foi possível criar o vídeo (codec mp4v indisponível).")
    n_frames = int(seconds * fps)
    frames_truth = []
    for f in range(n_frames):
        t = f / (n_frames - 1)
        objs = [
            (0, (140 + 300 * t, 150 + 15 * np.sin(6 * t)), 220, -10 + 50 * t),     # desliza e gira
            (1, (780, 230), 260, 90 * min(1.0, max(0.0, (t - 0.3) / 0.4))),        # parada, depois gira 90°
        ]
        if t >= 0.35:                                                             # entra pela base
            objs.append((2, (300, 700 - 290 * min(1.0, (t - 0.35) / 0.3)), 230, 5))
        img = bg.copy()
        truth = []
        for obj_id, center, height, angle in objs:
            corners = card_corners(center, height, angle)
            img = paste_card(img, cards[obj_id], corners)
            visible = bool((corners[:, 1] < h).all() and (corners[:, 1] > 0).all())
            truth.append({"id": obj_id + 1, "name": names[obj_id], "quad": corners.round(1).tolist(), "inteira": visible})
        writer.write(img)
        frames_truth.append(truth)
    writer.release()
    (SAMPLE_VIDEOS / "verdade.json").write_text(
        json.dumps({"fps": fps, "names": names, "frames": frames_truth}, ensure_ascii=False), encoding="utf-8")
    print(f"vídeo: {path} ({n_frames} quadros)")


def carpet_table(w: int, h: int, seed: int = 11) -> np.ndarray:
    """Mesa escura com textura de carpete, uma área iluminada por um abajur e a borda de uma tigela branca.

    Reproduz o cenário da gravação da câmera da equipe em que a textura iluminada virava "carta" falsa.
    """
    rng = np.random.default_rng(seed)
    fine = rng.normal(0, 22, (h, w)).astype(np.float32)
    fine = cv2.GaussianBlur(fine, (0, 0), 1.1)
    coarse = cv2.resize(rng.normal(0, 10, (h // 16, w // 16)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lamp = np.exp(-(((xx - 0.22 * w) / (0.25 * w)) ** 2 + ((yy - 0.62 * h) / (0.32 * h)) ** 2)) * 70
    gray = 38 + fine * (0.6 + lamp / 70) + coarse + lamp
    img = np.clip(np.stack([gray * 0.95, gray * 0.97, gray], axis=-1), 0, 255).astype(np.uint8)
    cv2.ellipse(img, (int(0.25 * w), -int(0.18 * h)), (int(0.22 * w), int(0.3 * h)), 0, 0, 180, (225, 225, 230), -1)
    return img


def real_card_images() -> tuple[list[str], list[np.ndarray]]:
    """Cartas reais recortadas (e corrigidas pela homografia) da foto da grade digitalizada."""
    from src.acquisition import load_image
    from src.config import SAMPLE_IMAGES, Params
    from src.models.card_detector import detect_cards, warp_card
    from src.preprocessing import preprocess_frame

    img = load_image(SAMPLE_IMAGES / "91xdX91Fg6L.jpg")
    p = Params()
    dets = detect_cards(preprocess_frame(img, p), img, p)
    wanted = {6: "Forgeborn Oreads", 13: "Thirst for Meaning", 14: "Rakdos Charm"}   # posições na grade (0 = 1ª)
    names, cards = [], []
    for idx, name in wanted.items():
        cards.append(warp_card(img, dets[idx].quad)[0])
        names.append(name)
    return names, cards


def make_camera_sim(seconds: float = 10.0, fps: int = 20, name: str = "camera_simulada", scale: float = 1.0) -> None:
    """`scale`: tamanho das cartas (1.0 = ~170 px de largura, como na gravação da equipe; 1.45 = ~250 px)."""
    SAMPLE_VIDEOS.mkdir(parents=True, exist_ok=True)
    w, h = 1280, 720
    names, cards = real_card_images()
    table = carpet_table(w, h)
    rng = np.random.default_rng(5)
    path = SAMPLE_VIDEOS / f"{name}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(seconds * fps)
    frames_truth = []
    for f in range(n):
        t = f / fps
        objs = [(0, (1040, 360), 250 * scale, 4)]                             # parada desde o início
        if t >= 2.0:                                                          # desliza da esquerda até o meio
            k = min(1.0, (t - 2.0) / 2.0)
            objs.append((1, (-160 + 860 * k, 400), 240 * scale, -8 + 10 * k))
        if t >= 5.5:                                                          # colocada de repente (mão)
            objs.append((2, (330, 250 + 40 * (scale - 1)), 230 * scale, 90))
        img = table.copy()
        truth = []
        for obj_id, center, height, angle in objs:
            jitter = rng.normal(0, 1.2, 2)                                    # tremor da câmera/mão
            corners = card_corners(np.array(center) + jitter, height, angle + rng.normal(0, 0.3))
            img = paste_card(img, cards[obj_id], corners)
            inside = bool((corners[:, 0] > 0).all() and (corners[:, 0] < w).all())
            truth.append({"id": obj_id + 1, "name": names[obj_id], "quad": corners.round(1).tolist(), "inteira": inside})
        gain = 1.0 + 0.05 * np.sin(f / 7.0)                                   # exposição automática variando
        img = cv2.GaussianBlur(np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8), (0, 0), 0.9)
        img = np.clip(img.astype(np.float32) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 55])   # compressão da webcam
        writer.write(cv2.imdecode(buf, cv2.IMREAD_COLOR))
        frames_truth.append(truth)
    writer.release()
    (SAMPLE_VIDEOS / f"{name}.json").write_text(
        json.dumps({"fps": fps, "names": names, "frames": frames_truth}, ensure_ascii=False), encoding="utf-8")
    print(f"câmera simulada: {path} ({n} quadros)")


def make_invalid() -> None:
    d = DATA_SAMPLES / "invalidos"
    d.mkdir(parents=True, exist_ok=True)
    (d / "imagem_corrompida.jpg").write_bytes(b"isto nao e um JPEG" * 20)
    (d / "arquivo_vazio.png").write_bytes(b"")
    (d / "documento.txt").write_text("formato não suportado", encoding="utf-8")
    write_jpg(d / "imagem_minuscula.jpg", np.full((40, 30, 3), 128, np.uint8))
    print(f"arquivos inválidos em {d}")


if __name__ == "__main__":
    cat = CardCatalog.load(CATALOG_FILE)
    make_images(cat)
    make_video(cat)
    make_camera_sim()
    make_camera_sim(name="camera_simulada_perto", scale=1.45)
    make_invalid()
