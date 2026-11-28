"""Scanner de Cartas — interface gráfica (Tkinter).

    python app.py                         # abre a interface
    python app.py --imagem data_samples/imagens/facil_01.jpg
    python app.py --video data_samples/video/mesa_demo.mp4
    python app.py --camera 0

A interface permite escolher a entrada (amostra, imagem, vídeo ou câmera), alterar os parâmetros da pipeline
sem editar o código, alternar entre as visualizações (resultado, bordas, mapa de calor, comparação), clicar numa
carta para ver os detalhes e salvar o resultado (PNG + JSON) em `results/`.
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import tkinter as tk
from dataclasses import asdict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from src import __version__
from src.acquisition import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, CameraSource, InputError, VideoSource, list_cameras, load_image
from src.config import RESULTS_DIR, SAMPLE_IMAGES, SAMPLE_SYNTH, SAMPLE_VIDEOS, Params
from src.metrics import FpsMeter
from src.models.identifier import Level
from src.pipeline import FrameAnalysis, ScannerPipeline
from src.visualization import VIEW_MODES, ViewMapper, card_detail_view, point_in_quad, render, save_image

def to_photo(img_bgr: np.ndarray, size: tuple[int, int]) -> ImageTk.PhotoImage:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB) if img_bgr.ndim == 3 else img_bgr
    interp = cv2.INTER_AREA if size[0] < img_bgr.shape[1] else cv2.INTER_LINEAR
    return ImageTk.PhotoImage(Image.fromarray(cv2.resize(rgb, size, interpolation=interp)))


class App(tk.Tk):
    def __init__(self, args: argparse.Namespace):
        super().__init__()
        self.title(f"Scanner de Cartas — Visão Computacional v{__version__}")
        self.geometry("1500x900")
        self.minsize(1100, 680)
        self.args = args

        self.pipeline: ScannerPipeline | None = None
        self.params = Params()
        self.image: np.ndarray | None = None              # imagem estática atual
        self.analysis: FrameAnalysis | None = None
        self.shown: np.ndarray | None = None              # imagem exibida (para salvar)
        self.selected: int | None = None
        self.mapper: ViewMapper | None = None
        self.source_name = ""
        self.results: queue.Queue = queue.Queue(maxsize=2)
        self.worker: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.fps = FpsMeter()
        self._debounce: str | None = None
        self._photos: dict[str, ImageTk.PhotoImage] = {}
        # cópias simples das opções da interface: a thread de vídeo NÃO pode acessar variáveis do Tk
        self.view_mode = VIEW_MODES[0]
        self.loop_video = True

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(50, self._load_pipeline)
        self.after(30, self._poll)

    # ================================================================== interface
    def _build_ui(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        root = ttk.Frame(self, padding=6)
        root.pack(fill="both", expand=True)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        left = ttk.Notebook(root, width=320)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 6))
        self._build_input_tab(left)
        self._build_params_tab(left)
        self._build_view_tab(left)

        self.canvas = tk.Canvas(root, bg="#1e1e1e", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=0, column=1, sticky="nsew")
        self.canvas.bind("<Configure>", lambda e: self._show())
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Motion>", self._on_motion)

        right = ttk.Frame(root, width=360)
        right.grid(row=0, column=2, sticky="ns", padx=(6, 0))
        right.pack_propagate(False)          # largura fixa; o restante fica para a imagem
        self._build_results_panel(right)

        self.status = tk.StringVar(value="Carregando catálogo e OCR…")
        self.coords = tk.StringVar(value="")
        bar = ttk.Frame(root)
        bar.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Label(bar, textvariable=self.status, anchor="w").pack(side="left", fill="x", expand=True)
        ttk.Label(bar, textvariable=self.coords, anchor="e", foreground="#555").pack(side="right")

    def _build_input_tab(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="Entrada")
        ttk.Label(tab, text="Amostras de demonstração", font=("", 9, "bold")).pack(anchor="w")
        samples = sorted(p.name for p in SAMPLE_IMAGES.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)   # fotos reais
        samples += sorted(f"sinteticas/{p.name}" for p in SAMPLE_SYNTH.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        samples += sorted(f"video/{p.name}" for p in SAMPLE_VIDEOS.glob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)
        self.sample_var = tk.StringVar(value=samples[0] if samples else "")
        cb = ttk.Combobox(tab, textvariable=self.sample_var, values=samples, state="readonly", height=20)
        cb.pack(fill="x", pady=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self.open_sample())
        ttk.Button(tab, text="Abrir amostra", command=self.open_sample).pack(fill="x", pady=2)

        ttk.Separator(tab).pack(fill="x", pady=8)
        ttk.Label(tab, text="Arquivos", font=("", 9, "bold")).pack(anchor="w")
        ttk.Button(tab, text="Abrir imagem…", command=self.open_image_dialog).pack(fill="x", pady=2)
        ttk.Button(tab, text="Abrir vídeo…", command=self.open_video_dialog).pack(fill="x", pady=2)

        ttk.Separator(tab).pack(fill="x", pady=8)
        ttk.Label(tab, text="Câmera", font=("", 9, "bold")).pack(anchor="w")
        row = ttk.Frame(tab)
        row.pack(fill="x")
        ttk.Label(row, text="Índice:").pack(side="left")
        self.cam_var = tk.IntVar(value=0)
        self.cam_box = ttk.Combobox(row, textvariable=self.cam_var, values=[0, 1, 2, 3], width=5)
        self.cam_box.pack(side="left", padx=4)
        ttk.Button(row, text="Procurar", command=self.scan_cameras).pack(side="left")
        ttk.Button(tab, text="Abrir câmera", command=lambda: self.open_camera(self.cam_var.get())).pack(fill="x", pady=2)

        ttk.Separator(tab).pack(fill="x", pady=8)
        self.loop_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab, text="Repetir vídeo ao terminar", variable=self.loop_var,
                        command=lambda: setattr(self, "loop_video", self.loop_var.get())).pack(anchor="w")
        ttk.Button(tab, text="⏹ Parar vídeo/câmera", command=self.stop_stream).pack(fill="x", pady=2)
        ttk.Button(tab, text="⟳ Analisar novamente", command=self.reanalyze).pack(fill="x", pady=2)
        ttk.Button(tab, text="💾 Salvar resultado (PNG + JSON)", command=self.save_result).pack(fill="x", pady=(10, 2))
        self.env_label = ttk.Label(tab, text="", wraplength=290, foreground="#555", justify="left")
        self.env_label.pack(anchor="w", pady=(12, 0))

    def _build_params_tab(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="Parâmetros")
        self.vars: dict[str, tk.Variable] = {}
        p = self.params

        def section(title):
            ttk.Label(tab, text=title, font=("", 9, "bold")).pack(anchor="w", pady=(6, 0))

        def slider(key, label, lo, hi, res):
            var = tk.DoubleVar(value=getattr(p, key))
            self.vars[key] = var
            tk.Scale(tab, label=label, variable=var, from_=lo, to=hi, resolution=res, orient="horizontal",
                     length=290, command=lambda _v: self._on_param_change()).pack(fill="x")

        section("Pré-processamento")
        slider("work_size", "Maior lado da imagem de trabalho (px)", 480, 1600, 40)
        slider("clahe_clip", "CLAHE — limite de contraste", 0.1, 6.0, 0.1)
        slider("blur_kernel", "Filtro gaussiano — kernel (ímpar)", 1, 21, 2)
        slider("canny_low", "Canny — limiar inferior", 0, 255, 1)
        slider("canny_high", "Canny — limiar superior", 0, 255, 1)
        slider("morph_kernel", "Morfologia — kernel", 1, 15, 2)
        section("Detecção")
        slider("min_area_pct", "Área mínima da carta (% da imagem)", 0.5, 30, 0.5)
        slider("max_aspect_error", "Tolerância da proporção 63:88", 0.02, 0.5, 0.01)
        section("Identificação")
        self.vars["ocr_enabled"] = tk.BooleanVar(value=p.ocr_enabled)
        ttk.Checkbutton(tab, text="Ler o nome com OCR", variable=self.vars["ocr_enabled"],
                        command=self._on_param_change).pack(anchor="w")
        slider("min_match_score", "Similaridade mínima com o catálogo", 0.5, 1.0, 0.01)
        ttk.Button(tab, text="Restaurar padrões", command=self.reset_params).pack(fill="x", pady=8)

    def _build_view_tab(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="Visualização")
        self.mode_var = tk.StringVar(value=VIEW_MODES[0])
        for m in VIEW_MODES:
            ttk.Radiobutton(tab, text=m, value=m, variable=self.mode_var, command=self._rerender).pack(anchor="w")
        p = self.params
        for key, label, lo, hi, res in [("overlay_alpha", "Transparência do preenchimento", 0, 1, 0.05),
                                        ("smoothing", "Peso do quadro novo (1 = sem suavização)", 0.05, 1, 0.05)]:
            var = tk.DoubleVar(value=getattr(p, key))
            self.vars[key] = var
            tk.Scale(tab, label=label, variable=var, from_=lo, to=hi, resolution=res, orient="horizontal",
                     length=290, command=lambda _v: self._on_param_change(reanalyze=False)).pack(fill="x", pady=(8, 0))
        self.vars["show_trajectory"] = tk.BooleanVar(value=p.show_trajectory)
        ttk.Checkbutton(tab, text="Mostrar trajetória (vídeo)", variable=self.vars["show_trajectory"],
                        command=lambda: self._on_param_change(reanalyze=False)).pack(anchor="w", pady=6)
        ttk.Label(tab, wraplength=290, foreground="#555", justify="left", text=(
            "Clique numa carta (modos Resultado, Bordas ou Mapa de calor) para ver a carta corrigida, a faixa do "
            "nome e o texto lido. Cores: verde = ALTA, amarelo = MÉDIA, laranja = BAIXA, azul = sem nome.")
        ).pack(anchor="w", pady=8)

    def _build_results_panel(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="Cartas detectadas", font=("", 10, "bold")).pack(anchor="w")
        cols = ("id", "nome", "nivel", "score")
        self.tree = ttk.Treeview(parent, columns=cols, show="headings", height=7)
        for c, t, w in zip(cols, ("#", "Nome", "Nível", "Sim."), (28, 180, 60, 45)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="w" if c == "nome" else "center")
        self.tree.pack(fill="x")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        ttk.Label(parent, text="Carta selecionada", font=("", 10, "bold")).pack(anchor="w", pady=(8, 0))
        imgs = ttk.Frame(parent)
        imgs.pack(fill="x")
        self.card_label = ttk.Label(imgs)
        self.card_label.pack(side="left")
        rois = ttk.Frame(imgs)
        rois.pack(side="left", padx=6, fill="both")
        ttk.Label(rois, text="Faixa do nome (ROI):").pack(anchor="w")
        self.roi_label = ttk.Label(rois)
        self.roi_label.pack(anchor="w")
        ttk.Label(rois, text="Entrada do OCR:").pack(anchor="w", pady=(6, 0))
        self.ocr_label = ttk.Label(rois)
        self.ocr_label.pack(anchor="w")
        self.detail = tk.Text(parent, height=12, width=44, wrap="word", font=("Consolas", 9), relief="flat", bg="#f4f4f4")
        self.detail.pack(fill="x", pady=4)

        ttk.Label(parent, text="Métricas de desempenho", font=("", 10, "bold")).pack(anchor="w", pady=(6, 0))
        self.metrics_var = tk.StringVar(value="—")
        ttk.Label(parent, textvariable=self.metrics_var, font=("Consolas", 9), justify="left").pack(anchor="w")

    # ================================================================== parâmetros
    def _read_params(self) -> Params:
        v = {k: var.get() for k, var in self.vars.items()}
        for k in ("work_size", "blur_kernel", "canny_low", "canny_high", "morph_kernel"):
            v[k] = int(round(v[k]))
        return self.params.with_(**v)

    def _on_param_change(self, reanalyze: bool = True) -> None:
        self.params = self._read_params()
        if self.worker is not None and self.worker.is_alive():
            return                                  # o vídeo/câmera já usa os novos parâmetros no próximo quadro
        if self._debounce:
            self.after_cancel(self._debounce)
        self._debounce = self.after(250, self.reanalyze if reanalyze else self._rerender)

    def reset_params(self) -> None:
        d = Params()
        for k, var in self.vars.items():
            var.set(getattr(d, k))
        self._on_param_change()

    # ================================================================== entradas
    def _load_pipeline(self) -> None:
        self.update_idletasks()
        self.pipeline = ScannerPipeline()
        self.env_label.config(text="\n".join(self.pipeline.status))
        self.status.set("Pronto. " + " · ".join(self.pipeline.status) + " — escolha uma entrada.")
        a = self.args
        try:
            if a.imagem:
                self.open_image(a.imagem)
            elif a.video:
                self.open_video(a.video)
            elif a.camera is not None:
                self.open_camera(a.camera)
            elif self.sample_var.get():
                self.open_sample()
        except InputError as e:
            self._error(str(e))

    def _error(self, msg: str) -> None:
        self.status.set("⚠ " + msg)
        messagebox.showwarning("Não foi possível abrir a entrada", msg, parent=self)

    def open_sample(self) -> None:
        name = self.sample_var.get()
        if not name:
            return
        if name.startswith("video/"):
            self.open_video(SAMPLE_VIDEOS / name.split("/", 1)[1])
        else:
            self.open_image(SAMPLE_SYNTH / name.split("/", 1)[1] if name.startswith("sinteticas/") else SAMPLE_IMAGES / name)

    def _sync_sample(self, path) -> None:
        """Mostra na lista de amostras o arquivo aberto (ou deixa vazio se não for uma amostra)."""
        p = Path(path).resolve()
        folders = {SAMPLE_IMAGES.resolve(): "", SAMPLE_SYNTH.resolve(): "sinteticas/", SAMPLE_VIDEOS.resolve(): "video/"}
        name = folders[p.parent] + p.name if p.parent in folders else ""
        self.sample_var.set(name)

    def open_image_dialog(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(IMAGE_EXTENSIONS))
        path = filedialog.askopenfilename(parent=self, title="Abrir imagem", initialdir=SAMPLE_IMAGES,
                                          filetypes=[("Imagens", exts), ("Todos os arquivos", "*.*")])
        if path:
            self.open_image(path)

    def open_video_dialog(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(VIDEO_EXTENSIONS))
        path = filedialog.askopenfilename(parent=self, title="Abrir vídeo", initialdir=SAMPLE_VIDEOS,
                                          filetypes=[("Vídeos", exts), ("Todos os arquivos", "*.*")])
        if path:
            self.open_video(path)

    def open_image(self, path) -> None:
        self.stop_stream()
        try:
            self.image = load_image(path)
        except InputError as e:
            self._error(str(e))
            return
        self.source_name = Path(path).name
        self.selected = None
        self._sync_sample(path)
        self.reanalyze()

    def open_video(self, path) -> None:
        self.stop_stream()
        try:
            src = VideoSource(path)
        except InputError as e:
            self._error(str(e))
            return
        self._sync_sample(path)
        self._start_stream(src)

    def open_camera(self, index: int) -> None:
        self.stop_stream()
        self.status.set(f"Abrindo câmera {index}…")
        self.update_idletasks()
        try:
            src = CameraSource(int(index))
        except (InputError, ValueError, tk.TclError) as e:
            self._error(str(e))
            return
        self._start_stream(src)

    def scan_cameras(self) -> None:
        self.status.set("Procurando câmeras (índices 0 a 4)…")
        self.update_idletasks()
        found = list_cameras()
        if found:
            self.cam_box.config(values=found)
            self.cam_var.set(found[0])
            self.status.set(f"Câmeras encontradas: {found}")
        else:
            self._error("Nenhuma câmera encontrada. Use uma imagem ou um vídeo de demonstração.")

    # ================================================================== análise
    def reanalyze(self) -> None:
        if self.pipeline is None:
            return
        if self.worker is not None and self.worker.is_alive():
            self.pipeline.reset_tracking()
            return
        if self.image is None:
            self.status.set("Escolha uma imagem, um vídeo ou a câmera.")
            return
        self.status.set(f"Analisando {self.source_name}…")
        image, params, mode, sel = self.image, self.params, self.view_mode, self.selected

        def job():
            try:
                t0 = time.perf_counter()
                an = self.pipeline.analyze_image(image, params)
                t1 = time.perf_counter()
                shown = render(an, params, mode, sel)
                an.timings_ms["desenho"] = (time.perf_counter() - t1) * 1000
                self._push(("frame", an, shown, (time.perf_counter() - t0) * 1000, None))
            except Exception as e:  # noqa: BLE001 — qualquer falha vira mensagem, a interface continua aberta
                self._push(("error", f"Falha na análise: {e}"))

        threading.Thread(target=job, daemon=True).start()

    def _start_stream(self, src) -> None:
        self.image = None
        self.selected = None
        self.source_name = src.name
        self.pipeline.reset_tracking()
        self.stop_event = threading.Event()
        self.fps = FpsMeter()
        self.status.set(f"Reproduzindo {src.name}…")
        stop = self.stop_event

        def loop():
            delay = 1.0 / src.fps if not src.is_live else 0.0
            try:
                while not stop.is_set():
                    t_frame = time.perf_counter()
                    frame = src.read()
                    if frame is None:                              # fim do vídeo
                        if self.loop_video and not src.is_live:
                            src.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            self.pipeline.reset_tracking()
                            continue
                        self._push(("info", f"Fim do vídeo {src.name}."))
                        break
                    if frame.size == 0:                            # quadro perdido da câmera
                        continue
                    params, mode = self.params, self.view_mode
                    an = self.pipeline.analyze_frame(frame, params, async_ocr=True)
                    t1 = time.perf_counter()
                    shown = render(an, params, mode, self.selected)
                    an.timings_ms["desenho"] = (time.perf_counter() - t1) * 1000
                    self._push(("frame", an, shown, (time.perf_counter() - t_frame) * 1000, self.fps.tick()))
                    wait = delay - (time.perf_counter() - t_frame)
                    if wait > 0:
                        stop.wait(wait)
            except InputError as e:
                self._push(("error", str(e)))
            except Exception as e:  # noqa: BLE001
                self._push(("error", f"Falha no processamento do vídeo: {e}"))
            finally:
                src.release()

        self.worker = threading.Thread(target=loop, daemon=True)
        self.worker.start()

    def stop_stream(self) -> None:
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=2)
        self.worker = None

    def _push(self, item) -> None:
        try:
            self.results.put_nowait(item)
        except queue.Full:                      # a interface ainda não desenhou o anterior: descarta o mais antigo
            try:
                self.results.get_nowait()
            except queue.Empty:
                pass
            self.results.put_nowait(item)

    def _poll(self) -> None:
        try:
            while True:
                item = self.results.get_nowait()
                kind = item[0]
                if kind == "frame":
                    _, an, shown, ms, fps = item
                    self.analysis, self.shown = an, shown
                    self._show()
                    self._update_panel(ms, fps)
                elif kind == "error":
                    self._error(item[1])
                else:
                    self.status.set(item[1])
        except queue.Empty:
            pass
        self.after(15, self._poll)

    def _rerender(self) -> None:
        self.view_mode = self.mode_var.get()
        if self.analysis is not None and (self.worker is None or not self.worker.is_alive()):
            self.shown = render(self.analysis, self.params, self.mode_var.get(), self.selected)
            self._show()
            self._update_detail()

    # ================================================================== exibição
    def _show(self) -> None:
        if self.shown is None:
            return
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        h, w = self.shown.shape[:2]
        self.mapper = ViewMapper.fit(w, h, cw, ch)
        self._photos["main"] = to_photo(self.shown, self.mapper.display_size)
        self.canvas.delete("all")
        self.canvas.create_image(self.mapper.offset_x, self.mapper.offset_y, anchor="nw", image=self._photos["main"])

    def _update_panel(self, ms: float, fps: float | None) -> None:
        an = self.analysis
        self.tree.delete(*self.tree.get_children())
        for c in an.cards:
            ident = c.identification
            score = f"{ident.candidates[0].score:.2f}" if ident and ident.candidates else "—"
            self.tree.insert("", "end", iid=str(c.card_id), values=(c.card_id, c.label, c.level.value, score))
        if self.selected is not None and self.tree.exists(str(self.selected)):
            self.tree.selection_set(str(self.selected))
        lines = [f"{k:<18}{v:7.1f} ms" for k, v in an.timings_ms.items()]
        lines.append(f"{'TOTAL':<18}{ms:7.1f} ms")
        if fps is not None:
            lines.append(f"{'Quadros/s':<18}{fps:7.1f}")
        ok = sum(c.level in (Level.HIGH, Level.MEDIUM) for c in an.cards)
        lines.append(f"Cartas: {len(an.cards)}   identificadas: {ok}")
        if fps is not None and self.pipeline.ocr_queue:
            lines.append(f"OCR em segundo plano: {self.pipeline.ocr_queue}")
        self.metrics_var.set("\n".join(lines))
        self.status.set(f"{self.source_name}: {an.message}")
        self._update_detail()

    def _update_detail(self) -> None:
        card = next((c for c in self.analysis.cards if c.card_id == self.selected), None) if self.analysis else None
        self.detail.delete("1.0", "end")
        if card is None:
            for lbl in (self.card_label, self.roi_label, self.ocr_label):
                lbl.config(image="")
            self.detail.insert("end", "Clique numa carta na imagem ou na lista.")
            return
        self._photos["card"] = to_photo(card_detail_view(card, 230), (165, 230))
        self.card_label.config(image=self._photos["card"])
        ident = card.identification
        if ident is not None and ident.name_roi is not None and ident.name_roi.size:
            self._photos["roi"] = to_photo(ident.name_roi, (170, max(12, round(170 * ident.name_roi.shape[0] / ident.name_roi.shape[1]))))
            self.roi_label.config(image=self._photos["roi"])
        if ident is not None and ident.ocr_input is not None:
            o = ident.ocr_input
            self._photos["ocr"] = to_photo(o, (170, max(12, round(170 * o.shape[0] / o.shape[1]))))
            self.ocr_label.config(image=self._photos["ocr"])
        d = card.detection
        cx, cy = card.quad.mean(axis=0)
        txt = [f"Carta #{card.card_id} — {card.label}",
               f"Centro (imagem): ({cx:.0f}, {cy:.0f})  ângulo: {d.angle_deg:.1f}°",
               f"Detecção: score {d.score:.2f}, área {100 * d.area_fraction:.1f}%, método {d.method}"]
        if ident is None:
            if card.ocr_pending:
                txt.append("Identificação: lendo o nome em segundo plano…")
            elif card.hint:
                txt.append(f"Identificação: ainda sem leitura — {card.hint}.")
            elif not self.params.ocr_enabled or not self.pipeline.identifier.available:
                txt.append("Identificação: OCR desligado ou indisponível.")
            else:
                txt.append("Identificação: aguardando a leitura (deixe a carta parada por um instante).")
        else:
            txt += [f"Nível: {ident.level.value} — {ident.message}",
                    f"OCR: “{ident.ocr_text}” (confiança {ident.ocr_confidence:.0f}/100)"
                    + (" [carta de cabeça para baixo]" if ident.upside_down else ""),
                    "Candidatos (similaridade):"]
            for m in ident.candidates[:5]:
                other = m.card.name_pt if m.language == "en" else m.card.name_en
                txt.append(f"  {m.score:.2f} {m.matched_name} [{m.language}]" + (f" / {other}" if other else ""))
            if ident.best:
                txt.append(f"Tipo: {ident.best.card.type_line}   Custo: {ident.best.card.mana_cost}")
            txt.append("O resultado é uma sugestão do sistema; confira a carta física.")
        self.detail.insert("end", "\n".join(txt))

    # ================================================================== interação
    def _image_point(self, event) -> tuple[float, float] | None:
        if self.mapper is None or self.analysis is None or self.mode_var.get() == VIEW_MODES[3]:
            return None
        if not self.mapper.contains_view_point(event.x, event.y):
            return None
        x, y = self.mapper.view_to_image((event.x, event.y))
        return float(x), float(y)

    def _on_motion(self, event) -> None:
        pt = self._image_point(event)
        self.coords.set(f"interface ({event.x}, {event.y}) → imagem ({pt[0]:.0f}, {pt[1]:.0f})" if pt else "")

    def _on_click(self, event) -> None:
        pt = self._image_point(event)
        if pt is None:
            return
        hit = next((c for c in self.analysis.cards if point_in_quad(pt, c.quad)), None)
        self.selected = hit.card_id if hit else None
        if hit and self.tree.exists(str(hit.card_id)):
            self.tree.selection_set(str(hit.card_id))
        self._rerender()

    def _on_tree_select(self, _event) -> None:
        sel = self.tree.selection()
        new = int(sel[0]) if sel else None
        if new != self.selected:
            self.selected = new
            self._rerender()

    def save_result(self) -> None:
        if self.analysis is None or self.shown is None:
            self.status.set("Nada para salvar ainda.")
            return
        RESULTS_DIR.mkdir(exist_ok=True)
        stem = time.strftime("resultado_%Y%m%d_%H%M%S")
        png = RESULTS_DIR / f"{stem}.png"
        try:
            save_image(png, self.shown)
            data = {
                "fonte": self.source_name, "parametros": asdict(self.params), "tempos_ms": self.analysis.timings_ms,
                "cartas": [{
                    "id": c.card_id, "cantos_imagem": c.quad.round(1).tolist(), "nome": c.label,
                    "nivel": c.level.value, "ocr": c.identification.ocr_text if c.identification else None,
                    "candidatos": [{"nome": m.matched_name, "idioma": m.language, "similaridade": round(m.score, 3)}
                                   for m in (c.identification.candidates if c.identification else [])],
                } for c in self.analysis.cards],
            }
            png.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            self.status.set(f"Resultado salvo em {png.relative_to(RESULTS_DIR.parent)} (+ .json)")
        except OSError as e:
            self._error(f"Não foi possível salvar: {e}")

    def _on_close(self) -> None:
        self.stop_stream()
        if self.pipeline is not None:
            self.pipeline.close()
        self.destroy()


def main() -> None:
    ap = argparse.ArgumentParser(description="Scanner de Cartas — interface gráfica")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--imagem", help="abre uma imagem ao iniciar")
    g.add_argument("--video", help="abre um vídeo ao iniciar")
    g.add_argument("--camera", type=int, help="abre a câmera deste índice ao iniciar")
    App(ap.parse_args()).mainloop()


if __name__ == "__main__":
    main()
