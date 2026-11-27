"""Métricas geométricas: IoU entre quadriláteros (polígonos convexos)."""

from __future__ import annotations

import cv2
import numpy as np


def quad_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Interseção sobre união de dois polígonos convexos (0 = disjuntos, 1 = iguais)."""
    pa = cv2.convexHull(np.asarray(a, np.float32).reshape(-1, 1, 2))
    pb = cv2.convexHull(np.asarray(b, np.float32).reshape(-1, 1, 2))
    area_a, area_b = cv2.contourArea(pa), cv2.contourArea(pb)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(pa, pb)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def match_detections(pred: list[np.ndarray], truth: list[np.ndarray], iou_thr: float = 0.5):
    """Associação gulosa por IoU. Devolve (pares [(i_pred, i_truth, iou)], falsos positivos, falsos negativos)."""
    pairs = sorted(((quad_iou(p, t), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth)), reverse=True)
    used_p, used_t, matched = set(), set(), []
    for iou, i, j in pairs:
        if iou < iou_thr or i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        matched.append((i, j, iou))
    fp = len(pred) - len(matched)
    fn = len(truth) - len(matched)
    return matched, fp, fn
