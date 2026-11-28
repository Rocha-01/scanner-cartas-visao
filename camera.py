"""Scanner de Cartas — modo AO VIVO: identificação em tempo real pela câmera.

    python camera.py                    # câmera 0
    python camera.py --camera 1         # outra câmera
    python camera.py --listar           # mostra as câmeras disponíveis
    python camera.py --video data_samples/video/mesa_demo.mp4   # simula a câmera com um vídeo (sem webcam)

Mostre as cartas para a câmera sobre um fundo liso e contrastante. A detecção e o rastreamento rodam em todos os
quadros (~7 ms); o OCR roda em segundo plano, então a imagem não congela enquanto o nome é lido.

Teclas: Q/Esc sair · Espaço pausar · S salvar quadro · O liga/desliga OCR · M muda a visualização ·
        R reinicia o rastreamento · C próxima câmera · L limpa o inventário · clique numa carta para selecioná-la.
Janela "Parâmetros": controles deslizantes (Canny, blur, área mínima, similaridade, transparência, suavização).

Cada carta identificada (ALTA ou MÉDIA) entra no inventário da sessão, mostrado à direita e gravado em
results/inventario_<data-hora>.csv (só nomes, nenhuma imagem é salva sem apertar S).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.acquisition import CameraSource, InputError, VideoSource, list_cameras
from src.acquisition.quality import FrameHealth
from src.config import RESULTS_DIR, Params
from src.metrics import FpsMeter
from src.models.identifier import Level
from src.pipeline import FrameAnalysis, ScannerPipeline
from src.visualization import VIEW_MODES, point_in_quad, render, save_image
from src.visualization.overlay import LEVEL_COLORS, blit, shade, text_sprite

WIN = "Scanner de Cartas - ao vivo"
CTRL = "Parametros"
PANEL_W = 340

# (nome do controle, campo de Params, máximo do controle, conversão controle -> valor)
TRACKBARS = [
    ("Canny inferior", "canny_low", 255, lambda v: v),
    ("Canny superior", "canny_high", 255, lambda v: v),
    ("Blur (kernel)", "blur_kernel", 21, lambda v: max(1, v) | 1),
    ("Area min x0.1%", "min_area_pct", 300, lambda v: max(5, v) / 10),
    ("Similaridade %", "min_match_score", 100, lambda v: max(50, v) / 100),
    ("Transparencia %", "overlay_alpha", 100, lambda v: v / 100),
    ("Suavizacao %", "smoothing", 100, lambda v: max(5, v) / 100),
]
TO_TRACKBAR = {
    "min_area_pct": lambda x: round(x * 10), "min_match_score": lambda x: round(x * 100),
    "overlay_alpha": lambda x: round(x * 100), "smoothing": lambda x: round(x * 100),
}


class Inventory:
    """Cartas identificadas na sessão: uma linha por carta física (trilha), gravada em CSV."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self._seen: set[tuple[int, int]] = set()
        self.path: Path | None = None
        self.session = 0

    def update(self, analysis: FrameAnalysis) -> None:
        for c in analysis.cards:
            ident = c.identification
            key = (self.session, c.card_id)
            if ident is None or ident.best is None or key in self._seen:
                continue
            self._seen.add(key)
            b = ident.best
            row = {"hora": time.strftime("%H:%M:%S"), "id": c.card_id, "nome_lido": b.matched_name, "nome_en": b.card.name_en,
                   "nome_pt": b.card.name_pt, "nivel": ident.level.value, "similaridade": round(b.score, 3),
                   "ocr": ident.ocr_text}
            self.rows.append(row)
            self._write(row)

    def _write(self, row: dict) -> None:
        try:
            if self.path is None:
                RESULTS_DIR.mkdir(exist_ok=True)
                self.path = RESULTS_DIR / time.strftime("inventario_%Y%m%d_%H%M%S.csv")
                with open(self.path, "w", encoding="utf-8-sig", newline="") as f:
                    csv.DictWriter(f, fieldnames=list(row)).writeheader()
            with open(self.path, "a", encoding="utf-8-sig", newline="") as f:
                csv.DictWriter(f, fieldnames=list(row)).writerow(row)
        except OSError as e:
            print(f"[aviso] não foi possível gravar o inventário: {e}")

    def new_session(self) -> None:
        """Depois de reiniciar o rastreamento os IDs recomeçam; uma nova sessão evita confundir #1 antigo e novo."""
        self.session += 1

    def clear(self) -> None:
        self.rows.clear()
        self._seen.clear()
        self.path = None


class LiveScanner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.params = Params()
        self.pipeline = ScannerPipeline()
        for line in self.pipeline.status:
            print(line)
        self.source = None
        self.cameras: list[int] = []
        self.mode = 0
        self.paused = False
        self.selected: int | None = None
        self.analysis: FrameAnalysis | None = None
        self.view: np.ndarray | None = None
        self.message = ""
        self.message_until = 0.0
        self.health = FrameHealth()
        self.fps = FpsMeter()
        self.inventory = Inventory()

    # ------------------------------------------------------------------ fontes
    def open_source(self) -> None:
        a = self.args
        if a.video:
            self.source = VideoSource(a.video)
        else:
            self.source = CameraSource(a.camera, a.largura, a.altura)
        self.health = FrameHealth()
        self.pipeline.reset_tracking()
        self.inventory.new_session()
        self.flash(f"Fonte: {self.source.name}")

    def next_camera(self) -> None:
        if self.args.video:
            self.flash("Usando vídeo: não há outra câmera para trocar.")
            return
        if not self.cameras:
            self.flash("Procurando câmeras…")
            self.cameras = list_cameras() or [self.args.camera]
        cur = self.args.camera
        nxt = self.cameras[(self.cameras.index(cur) + 1) % len(self.cameras)] if cur in self.cameras else self.cameras[0]
        self.source.release()
        self.args.camera = nxt
        try:
            self.open_source()
        except InputError as e:
            self.flash(str(e))
            self.args.camera = cur
            self.open_source()

    def flash(self, text: str, seconds: float = 3.0) -> None:
        self.message, self.message_until = text, time.time() + seconds
        print(text)

    # ------------------------------------------------------------------ controles
    def build_controls(self) -> None:
        cv2.namedWindow(CTRL, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(CTRL, 420, 320)
        for label, key, maxv, _ in TRACKBARS:
            v = getattr(self.params, key)
            cv2.createTrackbar(label, CTRL, int(TO_TRACKBAR.get(key, lambda x: x)(v)), maxv, lambda _v: None)

    def read_controls(self) -> None:
        try:
            changes = {key: conv(cv2.getTrackbarPos(label, CTRL)) for label, key, _, conv in TRACKBARS}
        except cv2.error:            # janela de parâmetros fechada pelo usuário: mantém os valores atuais
            return
        self.params = self.params.with_(**changes)

    def on_mouse(self, event, x, y, _flags, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or self.analysis is None or VIEW_MODES[self.mode] == VIEW_MODES[3]:
            return
        h, w = self.analysis.image.shape[:2]
        if x >= w or y >= h:          # clique no painel lateral
            return
        hit = next((c for c in self.analysis.cards if point_in_quad((x, y), c.quad)), None)
        self.selected = hit.card_id if hit else None

    def handle_key(self, key: int) -> bool:
        if key in (ord("q"), ord("Q"), 27):
            return False
        if key == ord(" "):
            self.paused = not self.paused
            self.flash("Pausado" if self.paused else "Continuando")
        elif key in (ord("s"), ord("S")) and self.view is not None:
            RESULTS_DIR.mkdir(exist_ok=True)
            path = RESULTS_DIR / time.strftime("resultado_camera_%Y%m%d_%H%M%S.png")
            save_image(path, self.view)
            self.flash(f"Quadro salvo em {path.relative_to(RESULTS_DIR.parent)}")
        elif key in (ord("o"), ord("O")):
            self.params = self.params.with_(ocr_enabled=not self.params.ocr_enabled)
            self.flash("OCR " + ("ligado" if self.params.ocr_enabled else "desligado (só detecção)"))
        elif key in (ord("m"), ord("M")):
            self.mode = (self.mode + 1) % len(VIEW_MODES)
            self.flash(f"Visualização: {VIEW_MODES[self.mode]}")
        elif key in (ord("r"), ord("R")):
            self.pipeline.reset_tracking()
            self.inventory.new_session()
            self.selected = None
            self.flash("Rastreamento reiniciado")
        elif key in (ord("c"), ord("C")):
            self.next_camera()
        elif key in (ord("l"), ord("L")):
            self.inventory.clear()
            self.flash("Inventário limpo")
        return True

    # ------------------------------------------------------------------ desenho do painel
    def compose(self, view: np.ndarray, warning: str | None, ms: float) -> np.ndarray:
        """Barra de status sobre a imagem + painel lateral. Textos via sprites em cache (ver overlay.text_sprite)."""
        h, w = view.shape[:2]
        size = max(14, h // 42)
        lh = text_sprite("Ág", size, pad=3)[1].shape[0]
        view = view.copy()

        # barra superior (sobre a imagem)
        an = self.analysis
        ok = sum(c.level in (Level.HIGH, Level.MEDIUM) for c in an.cards) if an else 0
        status = "PAUSADO" if self.paused else "AO VIVO"
        ocr = f"na fila {self.pipeline.ocr_queue}" if self.params.ocr_enabled else "desligado"
        top = (f"● {status}  {self.source.name}   {self.fps.fps:4.1f} qps   {ms:3.0f} ms   "
               f"cartas {len(an.cards) if an else 0}   identificadas {ok}   OCR {ocr}")
        shade(view, 0, 0, w, lh + 4, 0.35)
        blit(view, text_sprite(top, size, (255, 210, 0) if self.paused else (255, 90, 90), pad=3), 6, 2)
        y = lh + 8
        for text, bg, show in ((f"⚠ {warning}", (200, 40, 40), bool(warning)),
                               (self.message, (40, 40, 40), time.time() < self.message_until)):
            if show:
                blit(view, text_sprite(text, size, (255, 255, 255), bg, pad=4), 6, y)
                y += lh + 10

        # painel lateral: carta selecionada + inventário + ajuda
        panel = np.full((h, PANEL_W, 3), 28, np.uint8)
        x0, y = 12, 10

        def line(text, color=(230, 230, 230), bold=False):
            nonlocal y
            blit(panel, text_sprite(text, size + (3 if bold else 0), color, pad=2), x0, y)
            y += lh + (4 if bold else 0)

        line(f"Visualização: {VIEW_MODES[self.mode].split(' (')[0]}", (190, 190, 190))
        y += 6
        sel = next((c for c in an.cards if c.card_id == self.selected), None) if an else None
        if sel is not None:
            ident = sel.identification
            line(f"Selecionada #{sel.card_id}", (255, 0, 255), bold=True)
            line(f"nome: {sel.label[:30]}")
            if ident is not None:
                line(f"nível: {ident.level.value}")
                line(f"OCR: “{ident.ocr_text[:26]}”")
                for m in ident.candidates[:3]:
                    line(f"  {m.score:.2f} {m.matched_name[:24]}", (200, 200, 200))
            elif sel.ocr_pending:
                line("lendo o nome…")
            y += 8
        line(f"Inventário da sessão ({len(self.inventory.rows)})", (255, 255, 255), bold=True)
        max_rows = max(1, (h - y - 4 * lh) // lh)
        for row in self.inventory.rows[-max_rows:]:
            lvl = Level.HIGH if row["nivel"] == Level.HIGH.value else Level.MEDIUM
            cv2.rectangle(panel, (x0, y + 5), (x0 + 9, y + lh - 5), LEVEL_COLORS[lvl], -1)
            name = row["nome_lido"]          # como está na carta (o idioma em que foi lida)
            blit(panel, text_sprite(f"#{row['id']} {name[:28]}", size, (235, 235, 235), pad=2), x0 + 16, y)
            y += lh
        y = h - 3 * lh - 8
        for t in ("Q sair · Espaço pausar · S salvar", "O OCR · M visualização · R reiniciar",
                  "C câmera · L limpar · clique = selecionar"):
            line(t, (150, 150, 150))
        return np.hstack([view, panel])

    # ------------------------------------------------------------------ laço principal
    def run(self, max_frames: int | None = None) -> None:
        self.open_source()
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, 1280 + PANEL_W // 2, 760)
        cv2.setMouseCallback(WIN, self.on_mouse)
        self.build_controls()
        frame = None
        warning = None
        frames = 0
        delay = 0.0 if self.source.is_live else 1.0 / self.source.fps
        try:
            while True:
                t0 = time.perf_counter()
                if not self.paused or frame is None:
                    try:
                        new = self.source.read()
                    except InputError as e:              # câmera desconectada: tenta reabrir
                        self.flash(f"{e} Tentando reconectar…")
                        time.sleep(1.0)
                        try:
                            self.open_source()
                        except InputError:
                            pass
                        continue
                    if new is None:                      # fim do vídeo: recomeça (simulação de câmera)
                        self.source.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.pipeline.reset_tracking()
                        self.inventory.new_session()
                        continue
                    if new.size == 0:                    # quadro perdido
                        continue
                    frame = new
                    warning = self.health.update(frame) if self.source.is_live else None
                self.read_controls()
                self.analysis = self.pipeline.analyze_frame(frame, self.params, async_ocr=True)
                self.inventory.update(self.analysis)
                bar = text_sprite("Ág", max(14, frame.shape[0] // 42), pad=3)[1].shape[0] + 6
                view = render(self.analysis, self.params, self.mode, self.selected, label_min_y=bar)
                if view.shape[0] != frame.shape[0]:      # modo comparação tem outra altura
                    view = cv2.resize(view, (round(view.shape[1] * frame.shape[0] / view.shape[0]), frame.shape[0]))
                ms = (time.perf_counter() - t0) * 1000
                self.fps.tick()
                self.view = self.compose(view, warning, ms)
                cv2.imshow(WIN, self.view)
                wait_ms = max(1, int((delay - (time.perf_counter() - t0)) * 1000)) if delay else 1
                if not self.handle_key(cv2.waitKey(wait_ms) & 0xFF):
                    break
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:   # janela fechada no X
                    break
                frames += 1
                if max_frames and frames >= max_frames:
                    break
        finally:
            self.source.release()
            self.pipeline.close()
            cv2.destroyAllWindows()
            if self.inventory.path:
                print(f"Inventário: {len(self.inventory.rows)} carta(s) em {self.inventory.path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="índice da câmera (padrão 0)")
    ap.add_argument("--largura", type=int, default=1920)
    ap.add_argument("--altura", type=int, default=1080)
    ap.add_argument("--video", help="usa um arquivo de vídeo no lugar da câmera (teste sem webcam)")
    ap.add_argument("--listar", action="store_true", help="lista as câmeras e sai")
    ap.add_argument("--sem-ocr", action="store_true", help="só detecção e rastreamento")
    ap.add_argument("--max-quadros", type=int, help=argparse.SUPPRESS)      # usado em testes automáticos
    args = ap.parse_args()
    if args.listar:
        cams = list_cameras()
        print(f"Câmeras disponíveis: {cams}" if cams else "Nenhuma câmera encontrada.")
        return 0
    app = LiveScanner(args)
    if args.sem_ocr:
        app.params = app.params.with_(ocr_enabled=False)
    try:
        app.run(args.max_quadros)
    except InputError as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
