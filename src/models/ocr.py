"""OCR local com o Tesseract (executável, licença Apache-2.0). Nenhuma imagem é enviada para a internet.

Adaptado de `jarvis_scanner/ocr.py` (JARVIS-MTG). Usa o modo `--psm 7` (uma única linha de texto), adequado
à faixa do nome da carta, e a saída TSV para obter a confiança de cada palavra.
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class OcrError(RuntimeError):
    pass


@dataclass
class OcrResult:
    text: str
    confidence: float                 # média da confiança das palavras (0..100); -1 = nada lido
    words: list[tuple[str, float]]


def find_tesseract() -> str:
    candidates = [
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        str(Path.home() / "scoop" / "apps" / "tesseract" / "current" / "tesseract.exe"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    raise OcrError(
        "Tesseract não encontrado. Instale-o (ver README, seção Instalação) ou defina a variável "
        "TESSERACT_CMD com o caminho do executável. Sem OCR, a aplicação continua detectando as cartas."
    )


class Tesseract:
    def __init__(self, exe: str | None = None, languages: str = "eng+por", timeout: float = 15.0):
        self.exe = exe or find_tesseract()
        self.timeout = timeout
        available = self.available_languages()
        wanted = [lang for lang in languages.split("+") if lang in available]
        if not wanted:
            raise OcrError(f"Nenhum dos idiomas '{languages}' está instalado no Tesseract (há: {sorted(available)}).")
        self.languages = "+".join(wanted)

    def _run(self, args: list[str]) -> subprocess.CompletedProcess:
        try:
            return subprocess.run([self.exe, *args], capture_output=True, timeout=self.timeout)
        except subprocess.TimeoutExpired as e:
            raise OcrError("O Tesseract demorou demais para responder.") from e
        except OSError as e:
            raise OcrError(f"Falha ao executar o Tesseract: {e}") from e

    def available_languages(self) -> set[str]:
        proc = self._run(["--list-langs"])
        lines = (proc.stdout or proc.stderr).decode(errors="replace").splitlines()
        return {line.strip() for line in lines[1:] if line.strip()}

    def version(self) -> str:
        proc = self._run(["--version"])
        return (proc.stdout or proc.stderr).decode(errors="replace").splitlines()[0].strip()

    def read_line(self, image: np.ndarray) -> OcrResult:
        with tempfile.TemporaryDirectory(prefix="scanner-ocr-") as tmp:
            path = Path(tmp) / "linha.png"
            if not cv2.imwrite(str(path), image):
                raise OcrError("Falha ao preparar a imagem para o OCR.")
            proc = self._run([str(path), "stdout", "-l", self.languages, "--psm", "7", "tsv"])
        if proc.returncode != 0:
            raise OcrError(f"Tesseract falhou: {proc.stderr.decode(errors='replace').strip()}")
        words: list[tuple[str, float]] = []
        reader = csv.DictReader(io.StringIO(proc.stdout.decode("utf-8", errors="replace")),
                                delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            text = (row.get("text") or "").strip()
            try:
                conf = float(row.get("conf") or -1)
            except ValueError:
                conf = -1
            if text and conf >= 0:
                words.append((text, conf))
        if not words:
            return OcrResult("", -1, [])
        return OcrResult(" ".join(w for w, _ in words), sum(c for _, c in words) / len(words), words)


@dataclass
class OcrLine:
    text: str
    confidence: float
    box: tuple[int, int, int, int]        # x0, y0, x1, y1 na imagem enviada ao OCR


def _read_tsv_lines(stdout: bytes) -> list[OcrLine]:
    """Agrupa as palavras da saída TSV por (bloco, parágrafo, linha), mantendo a caixa de cada linha."""
    groups: dict[tuple[int, int, int], list[dict]] = {}
    reader = csv.DictReader(io.StringIO(stdout.decode("utf-8", errors="replace")), delimiter="\t",
                            quoting=csv.QUOTE_NONE)
    for row in reader:
        text = (row.get("text") or "").strip()
        try:
            conf = float(row.get("conf") or -1)
            key = (int(row["block_num"]), int(row["par_num"]), int(row["line_num"]))
            box = [int(row[k]) for k in ("left", "top", "width", "height")]
        except (KeyError, TypeError, ValueError):
            continue
        if text and conf >= 0:
            groups.setdefault(key, []).append({"t": text, "c": conf, "b": box})
    lines = []
    for words in groups.values():
        x0 = min(w["b"][0] for w in words)
        y0 = min(w["b"][1] for w in words)
        x1 = max(w["b"][0] + w["b"][2] for w in words)
        y1 = max(w["b"][1] + w["b"][3] for w in words)
        lines.append(OcrLine(" ".join(w["t"] for w in words), sum(w["c"] for w in words) / len(words), (x0, y0, x1, y1)))
    return sorted(lines, key=lambda l: (l.box[1], l.box[0]))


def _tesseract_lines(self: "Tesseract", image: np.ndarray, psm: int = 6) -> list[OcrLine]:
    """Localiza E lê as linhas de texto de uma região (ex.: topo da carta, ou a imagem inteira com psm 11)."""
    with tempfile.TemporaryDirectory(prefix="scanner-ocr-") as tmp:
        path = Path(tmp) / "regiao.png"
        if not cv2.imwrite(str(path), image):
            raise OcrError("Falha ao preparar a imagem para o OCR.")
        proc = self._run([str(path), "stdout", "-l", self.languages, "--psm", str(psm), "tsv"])
    if proc.returncode != 0:
        raise OcrError(f"Tesseract falhou: {proc.stderr.decode(errors='replace').strip()}")
    return _read_tsv_lines(proc.stdout)


Tesseract.read_lines = _tesseract_lines


def try_create_ocr(languages: str = "eng+por") -> tuple[Tesseract | None, str]:
    """Cria o OCR ou devolve (None, motivo). A aplicação funciona sem OCR (só detecção)."""
    try:
        ocr = Tesseract(languages=languages)
        return ocr, f"{ocr.version()} ({ocr.languages})"
    except OcrError as e:
        return None, str(e)
