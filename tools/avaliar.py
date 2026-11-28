"""Avaliação quantitativa da pipeline no conjunto de teste identificado (data_samples/).

    python tools/avaliar.py                # imagens + vídeo + varredura de parâmetros
    python tools/avaliar.py --sem-video --sem-varredura

Métricas de QUALIDADE
- Detecção: precisão, revocação e F1 com IoU >= 0,5; IoU médio das detecções corretas.
- OCR: CER (taxa de erro de caracteres) e % de nomes lidos exatamente.
- Identificação: acurácia top-1 sobre as cartas detectadas; cobertura (ALTA/MÉDIA); identificações erradas.
- Vídeo: revocação por quadro, trocas de ID e acerto do nome por trilha.
- Câmera (simulada e real, em tempo real): % de quadros com o nome certo, nomes errados, detecções falsas, IDs.
Métricas de DESEMPENHO
- Tempo médio por etapa (ms), tempo total por imagem, tempo de OCR por carta, quadros por segundo no vídeo.

Saídas: results/metricas_reais.csv, results/metricas_sinteticas.csv, results/resumo.json,
results/relatorio_metricas.md, results/saidas_reais/*.jpg e results/saidas_sinteticas/*.jpg
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acquisition import VideoSource, load_image  # noqa: E402
from src.config import RESULTS_DIR, SAMPLE_IMAGES, SAMPLE_SYNTH, SAMPLE_VIDEOS, Params  # noqa: E402
from src.metrics import cer, match_detections  # noqa: E402
from src.models.identifier import Level  # noqa: E402
from src.models.text import compact  # noqa: E402
from src.pipeline import ScannerPipeline  # noqa: E402
from src.visualization import draw_analysis, save_image  # noqa: E402


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else float("nan")


def evaluate_images(pipe: ScannerPipeline, params: Params, save_outputs: bool = True):
    manifest = json.loads((SAMPLE_SYNTH / "verdade.json").read_text(encoding="utf-8"))
    out_dir = RESULTS_DIR / "saidas_sinteticas"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, per_image = [], []
    stage_times = defaultdict(list)
    for item in manifest:
        img = load_image(SAMPLE_SYNTH / item["file"])
        t0 = time.perf_counter()
        an = pipe.analyze_image(img, params)
        total_ms = (time.perf_counter() - t0) * 1000
        for k, v in an.timings_ms.items():
            stage_times[k].append(v)
        stage_times["total"].append(total_ms)
        truth = [np.array(c["quad"], np.float32) for c in item["cards"]]
        matched, fp, fn = match_detections([c.quad for c in an.cards], truth)
        per_image.append({"file": item["file"], "category": item["category"], "tp": len(matched), "fp": fp,
                          "fn": fn, "ms": total_ms})
        for i_pred, j_truth, iou in matched:
            card, gt = an.cards[i_pred], item["cards"][j_truth]
            ident = card.identification
            ocr_text = ident.ocr_text if ident else ""
            best = ident.best if ident else None
            correct = bool(best and compact(gt["name"]) in (compact(best.card.name_en), compact(best.card.name_pt)))
            rows.append({
                "arquivo": item["file"], "categoria": item["category"], "verdade": gt["name"], "idioma": gt["language"],
                "iou": round(iou, 3), "ocr": ocr_text, "cer": round(cer(ocr_text, gt["name"]), 3),
                "ocr_conf": round(ident.ocr_confidence, 1) if ident else -1,
                "previsto": best.matched_name if best else "", "nivel": ident.level.value if ident else "-",
                "score": round(ident.candidates[0].score, 3) if ident and ident.candidates else 0,
                "correto": correct, "ocr_ms": round(ident.elapsed_ms, 1) if ident else 0,
                "cabeca_para_baixo": gt["upside_down"],
            })
        for gt_j in set(range(len(truth))) - {j for _, j, _ in matched}:
            gt = item["cards"][gt_j]
            rows.append({"arquivo": item["file"], "categoria": item["category"], "verdade": gt["name"],
                         "idioma": gt["language"], "iou": 0, "ocr": "", "cer": 1.0, "ocr_conf": -1, "previsto": "",
                         "nivel": "NÃO DETECTADA", "score": 0, "correto": False, "ocr_ms": 0,
                         "cabeca_para_baixo": gt["upside_down"]})
        if save_outputs:
            save_image(out_dir / item["file"], draw_analysis(an, params))
    return rows, per_image, stage_times


def summarize(rows, per_image, stage_times):
    tp = sum(p["tp"] for p in per_image)
    fp = sum(p["fp"] for p in per_image)
    fn = sum(p["fn"] for p in per_image)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    det = [r for r in rows if r["nivel"] != "NÃO DETECTADA"]
    identified = [r for r in det if r["nivel"] in (Level.HIGH.value, Level.MEDIUM.value)]
    return {
        "imagens": len(per_image), "cartas_verdade": tp + fn, "detectadas_corretas": tp,
        "falsos_positivos": fp, "falsos_negativos": fn,
        "precisao": prec, "revocacao": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0,
        "iou_medio": _mean([r["iou"] for r in det]),
        "cer_medio": _mean([r["cer"] for r in det]),
        "leitura_exata_pct": 100 * _mean([r["cer"] == 0 for r in det]) if det else 0,
        "acuracia_top1_pct": 100 * _mean([r["correto"] for r in det]) if det else 0,
        "cobertura_pct": 100 * len(identified) / len(det) if det else 0,
        "identificacoes_erradas": sum(not r["correto"] for r in identified),
        "ms_por_etapa": {k: round(_mean(v), 1) for k, v in stage_times.items()},
        "ms_total_mediana": round(statistics.median(stage_times["total"]), 1),
        "ocr_ms_por_carta": round(_mean([r["ocr_ms"] for r in det if r["ocr_ms"]]), 1),
    }


def by_category(rows, per_image):
    cats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "ok": 0, "n": 0, "cer": []})
    for p in per_image:
        c = cats[p["category"]]
        c["tp"] += p["tp"]; c["fp"] += p["fp"]; c["fn"] += p["fn"]  # noqa: E702
    for r in rows:
        if r["nivel"] == "NÃO DETECTADA":
            continue
        c = cats[r["categoria"]]
        c["n"] += 1; c["ok"] += r["correto"]; c["cer"].append(r["cer"])  # noqa: E702
    return cats


def evaluate_video(pipe: ScannerPipeline, params: Params):
    truth = json.loads((SAMPLE_VIDEOS / "verdade.json").read_text(encoding="utf-8"))
    src = VideoSource(SAMPLE_VIDEOS / "mesa_demo.mp4")
    pipe.reset_tracking()
    assign: dict[int, int] = {}          # id verdade -> id trilha
    switches, hits, total, frame_ms = 0, 0, 0, []
    last_tracks = {}
    f = 0
    while True:
        frame = src.read()
        if frame is None or f >= len(truth["frames"]):
            break
        t0 = time.perf_counter()
        an = pipe.analyze_frame(frame, params)
        frame_ms.append((time.perf_counter() - t0) * 1000)
        gts = [g for g in truth["frames"][f] if g["inteira"]]
        matched, _, _ = match_detections([c.quad for c in an.cards], [np.array(g["quad"]) for g in gts])
        total += len(gts)
        hits += len(matched)
        for i_pred, j_gt, _ in matched:
            gid, tid = gts[j_gt]["id"], an.cards[i_pred].card_id
            if gid in assign and assign[gid] != tid:
                switches += 1
            assign[gid] = tid
            last_tracks[gid] = an.cards[i_pred]
        f += 1
    src.release()
    names_ok = 0
    for gid, card in last_tracks.items():
        best = card.identification.best if card.identification else None
        gt_name = truth["names"][gid - 1]
        names_ok += bool(best and compact(gt_name) in (compact(best.card.name_en), compact(best.card.name_pt)))
    return {
        "quadros": f, "revocacao_por_quadro": hits / total if total else 0, "trocas_de_id": switches,
        "trilhas_com_nome_correto": f"{names_ok}/{len(truth['names'])}",
        "ms_por_quadro_medio": round(_mean(frame_ms), 1), "ms_por_quadro_mediana": round(statistics.median(frame_ms), 1),
        "fps_processamento": round(1000 / statistics.median(frame_ms), 1),
    }


def evaluate_camera(pipe: ScannerPipeline, params: Params, video: str = "camera_simulada"):
    """Modo AO VIVO em tempo real (OCR em segundo plano, quadros no ritmo da câmera) na webcam simulada."""
    truth = json.loads((SAMPLE_VIDEOS / f"{video}.json").read_text(encoding="utf-8"))
    src = VideoSource(SAMPLE_VIDEOS / f"{video}.mp4")
    fps = truth["fps"]
    pipe.reset_tracking()
    per = {n: {"visivel": 0, "certo": 0, "errado": 0, "primeiro": None, "inicio": None, "ids": set()} for n in truth["names"]}
    false_frames, frame_ms, f = 0, [], 0
    t_start = time.perf_counter()
    while (frame := src.read()) is not None and f < len(truth["frames"]):
        target = t_start + f / fps
        while time.perf_counter() < target:            # ritmo da câmera: o OCR em segundo plano tem o tempo real
            time.sleep(0.002)
        t0 = time.perf_counter()
        an = pipe.analyze_frame(frame, params, async_ocr=True)
        frame_ms.append((time.perf_counter() - t0) * 1000)
        gts = [g for g in truth["frames"][f] if g["inteira"]]
        matched, fp, _ = match_detections([c.quad for c in an.cards], [np.array(g["quad"]) for g in gts], 0.3)
        false_frames += fp > 0
        hit = {j: i for i, j, _ in matched}
        for j, g in enumerate(gts):
            st = per[g["name"]]
            st["visivel"] += 1
            if st["inicio"] is None:
                st["inicio"] = f
            if j not in hit:
                continue
            card = an.cards[hit[j]]
            st["ids"].add(card.card_id)
            best = card.identification.best if card.identification else None
            if best is None:
                continue
            if compact(g["name"]) in _card_names(best.card):
                st["certo"] += 1
                if st["primeiro"] is None:
                    st["primeiro"] = f
            else:
                st["errado"] += 1
        f += 1
    src.release()
    pipe.reset_tracking()
    cards = []
    for name, st in per.items():
        first = None if st["primeiro"] is None else round((st["primeiro"] - st["inicio"]) / fps, 2)
        cards.append({"carta": name, "quadros_visivel": st["visivel"], "quadros_nome_certo": st["certo"],
                      "pct_nome_certo": round(100 * st["certo"] / max(st["visivel"], 1), 1),
                      "quadros_nome_errado": st["errado"], "segundos_ate_1o_nome": first, "ids_distintos": len(st["ids"])})
    return {"quadros": f, "quadros_com_deteccao_falsa": false_frames, "ms_por_quadro_mediana": round(statistics.median(frame_ms), 1),
            "cartas": cards}


def evaluate_real_camera(pipe: ScannerPipeline, params: Params, video: str = "camera_real_1"):
    """Gravação da câmera REAL (celular como webcam), em tempo real. Há uma única carta na cena: mais de uma detecção
    num quadro = detecção falsa; nome diferente do esperado = nome errado."""
    truth = json.loads((SAMPLE_VIDEOS / f"{video}.json").read_text(encoding="utf-8"))
    src = VideoSource(SAMPLE_VIDEOS / f"{video}.mp4")
    fps, name = truth["fps"], compact(truth["name"])
    pipe.reset_tracking()
    f, seen, right, wrong, extra, ids, start, first, frame_ms = 0, 0, 0, 0, 0, set(), None, None, []
    t_start = time.perf_counter()
    while (frame := src.read()) is not None:
        while time.perf_counter() < t_start + f / fps:
            time.sleep(0.002)
        t0 = time.perf_counter()
        an = pipe.analyze_frame(frame, params, async_ocr=True)
        frame_ms.append((time.perf_counter() - t0) * 1000)
        extra += len(an.cards) > 1
        if an.cards:
            seen += 1
            start = f if start is None else start
        for c in an.cards:
            ids.add(c.card_id)
            best = c.identification.best if c.identification else None
            if best is None:
                continue
            if name in _card_names(best.card):
                right += 1
                first = f if first is None else first
            else:
                wrong += 1
        f += 1
    src.release()
    pipe.reset_tracking()
    return {"carta": truth["name"], "quadros": f, "quadros_com_carta": seen, "quadros_nome_certo": right,
            "pct_nome_certo": round(100 * right / max(seen, 1), 1), "quadros_nome_errado": wrong,
            "quadros_com_deteccao_extra": extra, "ids_distintos": len(ids),
            "segundos_ate_1o_nome": None if first is None else round((first - start) / fps, 2),
            "ms_por_quadro_mediana": round(statistics.median(frame_ms), 1)}


def sweep(pipe: ScannerPipeline, base: Params):
    """Efeito dos parâmetros de pré-processamento na detecção (OCR desligado para isolar a etapa)."""
    configs = [
        ("padrão (blur 5, Canny 40/140)", base),
        ("sem blur (kernel 1)", base.with_(blur_kernel=1)),
        ("blur forte (kernel 15)", base.with_(blur_kernel=15)),
        ("Canny sensível (10/40)", base.with_(canny_low=10, canny_high=40)),
        ("Canny rígido (150/300)", base.with_(canny_low=150, canny_high=300)),
        ("sem CLAHE (clip 0.1)", base.with_(clahe_clip=0.1)),
        ("sem morfologia (kernel 1)", base.with_(morph_kernel=1)),
        ("tolerância proporção 5%", base.with_(max_aspect_error=0.05)),
    ]
    out = []
    for label, p in configs:
        rows, per_image, times = evaluate_images(pipe, p.with_(ocr_enabled=False), save_outputs=False)
        s = summarize(rows, per_image, times)
        out.append({"config": label, "precisao": s["precisao"], "revocacao": s["revocacao"], "f1": s["f1"],
                    "iou": s["iou_medio"], "ms": s["ms_total_mediana"]})
    return out


def _card_names(card) -> set[str]:
    names = {card.name_en, card.name_pt}
    for n in list(names):
        names |= {f.strip() for f in n.split("//")}
    return {compact(n) for n in names if n}


def evaluate_real(pipe: ScannerPipeline, params: Params):
    """Fotos REAIS: a verdade de referência são os nomes (a posição exata não foi anotada à mão)."""
    truth = json.loads((SAMPLE_IMAGES / "verdade_reais.json").read_text(encoding="utf-8"))
    out_dir = RESULTS_DIR / "saidas_reais"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in truth:
        img = load_image(SAMPLE_IMAGES / item["file"])
        t0 = time.perf_counter()
        an = pipe.analyze_image(img, params)
        ms = (time.perf_counter() - t0) * 1000
        expected = {compact(n): n for n in item["nomes"]}
        found, wrong = set(), []
        for c in an.cards:
            best = c.identification.best if c.identification else None
            if best is None:
                continue
            hit = _card_names(best.card) & set(expected)
            if hit:
                found |= hit
            else:
                wrong.append(best.matched_name)
        save_image(out_dir / item["file"], draw_analysis(an, params))
        rows.append({
            "arquivo": item["file"], "descricao": item["descricao"], "resolucao": f"{img.shape[1]}x{img.shape[0]}",
            "baixa_resolucao": bool(item.get("baixa_resolucao")), "cartas_esperadas": len(expected),
            "cartas_detectadas": len(an.cards), "identificadas_certas": len(found), "identificacoes_erradas": len(wrong),
            "erradas": "; ".join(wrong), "nao_identificadas": "; ".join(n for k, n in expected.items() if k not in found),
            "fora_do_catalogo": "; ".join(item.get("fora_do_catalogo", [])), "ms": round(ms),
        })
    return rows


def summarize_real(rows, only_legible: bool):
    sel = [r for r in rows if not (only_legible and r["baixa_resolucao"])]
    exp = sum(r["cartas_esperadas"] for r in sel)
    tp = sum(r["identificadas_certas"] for r in sel)
    wrong = sum(r["identificacoes_erradas"] for r in sel)
    prec = tp / (tp + wrong) if tp + wrong else 1.0
    rec = tp / exp if exp else 0.0
    return {"imagens": len(sel), "cartas": exp, "certas": tp, "erradas": wrong, "precisao": prec, "revocacao": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "ms_mediana": round(statistics.median(r["ms"] for r in sel)) if sel else 0}


def write_report(summary, cats, rows, video, sweep_rows, status, real_rows=None, camera=None, real_camera=None):
    p = RESULTS_DIR / "relatorio_metricas.md"
    L = ["# Relatório de métricas (gerado por `tools/avaliar.py`)", "",
         f"Gerado em {time.strftime('%Y-%m-%d %H:%M')}. Ambiente: {'; '.join(status)}.", ""]
    if real_rows:
        L += ["## Fotos reais (conjunto principal — data_samples/imagens)", "",
              "Identificação: uma carta conta como certa quando o nome exibido como ALTA ou MÉDIA é a carta da verdade de "
              "referência; errada quando é exibido um nome que não está na imagem.", "",
              "| Conjunto | Imagens | Cartas | Certas | Erradas | Precisão | Revocação | F1 | ms/imagem (mediana) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for label, legible in (("Resolução suficiente", True), ("Todas (inclui baixa resolução)", False)):
            r = summarize_real(real_rows, legible)
            L.append(f"| {label} | {r['imagens']} | {r['cartas']} | {r['certas']} | {r['erradas']} | {r['precisao']:.3f} | "
                     f"{r['revocacao']:.3f} | {r['f1']:.3f} | {r['ms_mediana']} |")
        L += ["", "| Arquivo | Resolução | Esperadas | Detectadas | Certas | Erradas | Não identificadas | ms |",
              "|---|---|---|---|---|---|---|---|"]
        for r in real_rows:
            miss = r["nao_identificadas"] or "—"
            if r["fora_do_catalogo"]:
                miss += f" (fora do catálogo: {r['fora_do_catalogo']})"
            if r["baixa_resolucao"]:
                faltam = r["cartas_esperadas"] - r["identificadas_certas"]
                miss = f"baixa resolução — {faltam} carta(s)"
            err = str(r["identificacoes_erradas"]) + (f" ({r['erradas']})" if r["erradas"] else "")
            L.append(f"| {r['arquivo']} | {r['resolucao']} | {r['cartas_esperadas']} | {r['cartas_detectadas']} | "
                     f"{r['identificadas_certas']} | {err} | {miss} | {r['ms']} |")
        L.append("")
    L += ["## Cenas sintéticas (data_samples/sinteticas) — posição exata conhecida", "", "| Métrica | Valor |", "|---|---|"]
    s = summary
    L += [f"| Imagens / cartas na verdade de referência | {s['imagens']} / {s['cartas_verdade']} |",
          f"| Detecção — precisão / revocação / F1 (IoU ≥ 0,5) | {s['precisao']:.3f} / {s['revocacao']:.3f} / {s['f1']:.3f} |",
          f"| Falsos positivos / falsos negativos | {s['falsos_positivos']} / {s['falsos_negativos']} |",
          f"| IoU médio das detecções corretas | {s['iou_medio']:.3f} |",
          f"| OCR — CER médio | {s['cer_medio']:.3f} |",
          f"| OCR — nomes lidos sem nenhum erro | {s['leitura_exata_pct']:.1f} % |",
          f"| Identificação — acurácia top-1 (cartas detectadas) | {s['acuracia_top1_pct']:.1f} % |",
          f"| Identificação — cobertura (ALTA ou MÉDIA) | {s['cobertura_pct']:.1f} % |",
          f"| Identificações erradas exibidas como ALTA/MÉDIA | {s['identificacoes_erradas']} |",
          f"| Tempo total por imagem (mediana) | {s['ms_total_mediana']} ms |",
          f"| Tempo de OCR + busca por carta (média) | {s['ocr_ms_por_carta']} ms |", "",
          "Tempo médio por etapa (ms): " + ", ".join(f"{k} = {v}" for k, v in s["ms_por_etapa"].items()), "",
          "## Por categoria", "", "| Categoria | TP | FP | FN | Acurácia top-1 | CER médio |", "|---|---|---|---|---|---|"]
    for name, c in cats.items():
        acc = f"{100 * c['ok'] / c['n']:.0f} %" if c["n"] else "—"
        L.append(f"| {name} | {c['tp']} | {c['fp']} | {c['fn']} | {acc} | {_mean(c['cer']):.3f} |"
                 if c["cer"] else f"| {name} | {c['tp']} | {c['fp']} | {c['fn']} | {acc} | — |")
    L += ["", "## Casos com erro ou incerteza", "", "| Arquivo | Verdade | OCR | Previsto | Nível | CER |", "|---|---|---|---|---|---|"]
    bad = [r for r in rows if not r["correto"] or r["cer"] > 0]
    for r in bad:
        L.append(f"| {r['arquivo']} | {r['verdade']} | {r['ocr'] or '—'} | {r['previsto'] or '—'} | {r['nivel']} | {r['cer']} |")
    if not bad:
        L.append("| — | nenhum | | | | |")
    if camera:
        L += ["", "## Câmera ao vivo simulada (tempo real, OCR em segundo plano)", "",
              "Cartas reais recortadas da grade, sobre mesa com textura de carpete e área iluminada, com ruído, desfoque,",
              "JPEG, tremor e variação de exposição (`tools/gerar_amostras.py`). 200 quadros a 20 quadros/s.", "",
              "| Vídeo | Carta | Quadros visível | Nome certo | Nome errado | 1º nome (s) | IDs |", "|---|---|---|---|---|---|---|"]
        for name, r in camera.items():
            for c in r["cartas"]:
                first = "—" if c["segundos_ate_1o_nome"] is None else c["segundos_ate_1o_nome"]
                L.append(f"| {name} | {c['carta']} | {c['quadros_visivel']} | {c['pct_nome_certo']} % | "
                         f"{c['quadros_nome_errado']} | {first} | {c['ids_distintos']} |")
            L.append(f"| {name} | *quadros com detecção falsa* | {r['quadros_com_deteccao_falsa']} de {r['quadros']} | | | "
                     f"| {r['ms_por_quadro_mediana']} ms/quadro |")
    if real_camera:
        L += ["", "## Câmera real (celular como webcam, gravações em data_samples/video/camera_real_*.mp4)", "",
              "Carta real em português, com sleeve, sobre mesa com textura; imagem em pé com faixas pretas laterais.",
              "Avaliada em tempo real (20 quadros/s, OCR em segundo plano). Só há uma carta na cena.", "",
              "| Gravação | Quadros com carta | Nome certo | Nome errado | Detecção extra (falsa) | IDs | 1º nome (s) | ms/quadro |",
              "|---|---|---|---|---|---|---|---|"]
        for name, r in real_camera.items():
            first = "—" if r["segundos_ate_1o_nome"] is None else r["segundos_ate_1o_nome"]
            L.append(f"| {name} | {r['quadros_com_carta']} de {r['quadros']} | {r['pct_nome_certo']} % | "
                     f"{r['quadros_nome_errado']} | {r['quadros_com_deteccao_extra']} | {r['ids_distintos']} | {first} | "
                     f"{r['ms_por_quadro_mediana']} |")
    if video:
        L += ["", "## Vídeo (data_samples/video/mesa_demo.mp4)", "", "| Métrica | Valor |", "|---|---|"]
        L += [f"| {k.replace('_', ' ')} | {v:.3f} |" if isinstance(v, float) and v < 1.5 else f"| {k.replace('_', ' ')} | {v} |"
              for k, v in video.items()]
    if sweep_rows:
        L += ["", "## Varredura de parâmetros (detecção, OCR desligado)", "",
              "| Configuração | Precisão | Revocação | F1 | IoU médio | ms/imagem |", "|---|---|---|---|---|---|"]
        for r in sweep_rows:
            L.append(f"| {r['config']} | {r['precisao']:.3f} | {r['revocacao']:.3f} | {r['f1']:.3f} | {r['iou']:.3f} | {r['ms']} |")
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sem-video", action="store_true")
    ap.add_argument("--sem-varredura", action="store_true")
    args = ap.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    pipe = ScannerPipeline()
    print("\n".join(pipe.status))
    params = Params()
    real_rows = evaluate_real(pipe, params)
    with open(RESULTS_DIR / "metricas_reais.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(real_rows[0].keys()))
        w.writeheader()
        w.writerows(real_rows)
    rows, per_image, times = evaluate_images(pipe, params)
    summary = summarize(rows, per_image, times)
    cats = by_category(rows, per_image)
    with open(RESULTS_DIR / "metricas_sinteticas.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    video = None if args.sem_video else evaluate_video(pipe, params)
    camera = None if args.sem_video else {v: evaluate_camera(pipe, params, v)
                                           for v in ("camera_simulada", "camera_simulada_perto")}
    real_camera = None if args.sem_video else {v: evaluate_real_camera(pipe, params, v)
                                                for v in ("camera_real_1", "camera_real_2")}
    sweep_rows = None if args.sem_varredura else sweep(pipe, params)
    (RESULTS_DIR / "resumo.json").write_text(json.dumps(
        {"reais": {"legiveis": summarize_real(real_rows, True), "todas": summarize_real(real_rows, False),
                   "por_imagem": real_rows},
         "sinteticas": summary, "video": video, "camera_simulada": camera, "camera_real": real_camera,
         "varredura": sweep_rows},
        ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    report = write_report(summary, cats, rows, video, sweep_rows, pipe.status, real_rows, camera, real_camera)
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
