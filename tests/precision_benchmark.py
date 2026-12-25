"""Controlled precision benchmark for VibeCarInspector.

Builds a synthetic car before/after pair with a known damage ground-truth box,
runs the full pipeline and reports bounding-box IoU, classification state and
false positives. No external image or personal dataset is needed.

Usage:
    python tests/precision_benchmark.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import VibeCarInspector

# Ground truth: synthetic dent on the left door (x 248..318, y 242..295)
GT_BBOX = (248, 242, 70, 53)


def make_car(damage: bool = False, lighting: float = 1.0) -> np.ndarray:
    img = np.full((480, 640, 3), (200, 190, 175), np.uint8)
    cv2.rectangle(img, (0, 340), (640, 480), (120, 120, 120), -1)
    cv2.rectangle(img, (120, 210), (520, 330), (180, 110, 40), -1)
    roof = np.array([[190, 210], [230, 155], [410, 155], [460, 210]], np.int32)
    cv2.fillPoly(img, [roof], (180, 110, 40))
    win = np.array([[215, 205], [245, 165], [400, 165], [440, 205]], np.int32)
    cv2.fillPoly(img, [win], (70, 70, 70))
    cv2.line(img, (325, 165), (325, 205), (30, 30, 30), 2)
    for cx in (200, 440):
        cv2.circle(img, (cx, 330), 38, (25, 25, 25), -1)
        cv2.circle(img, (cx, 330), 18, (170, 170, 170), -1)
    cv2.rectangle(img, (505, 245), (525, 275), (230, 230, 230), -1)
    if damage:
        pts = np.array(
            [[255, 250], [295, 242], [318, 260], [312, 292], [268, 295], [248, 275]],
            np.int32,
        )
        cv2.fillPoly(img, [pts], (30, 30, 140))
        cv2.polylines(img, [pts], True, (20, 20, 20), 3)
    if lighting != 1.0:
        img = np.uint8(np.clip(img.astype(np.float32) * lighting, 0, 255))
    return img


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def main() -> None:
    before, after = make_car(), make_car(damage=True)
    insp = VibeCarInspector()

    res = insp.inspect(before, after, similarity_threshold=0.08,
                       min_area_px=120, yolo=None, isolate_car=False)
    print(f"new damage    : detected={res.damage_detected} states={res.states}")
    for r, s in zip(res.regions, res.states):
        print(f"   bbox={r.bbox} score={r.score:.3f} state={s} IoU={iou(r.bbox, GT_BBOX):.2f}")
    assert res.damage_detected and res.states.count("new") == 1
    assert iou(res.regions[0].bbox, GT_BBOX) >= 0.6

    same = insp.inspect(before, before, similarity_threshold=0.08,
                        min_area_px=120, yolo=None, isolate_car=False)
    print(f"identical     : detected={same.damage_detected} regions={len(same.regions)}")
    assert not same.damage_detected and not same.regions

    light = insp.inspect(before, make_car(lighting=1.12), similarity_threshold=0.08,
                         min_area_px=120, yolo=None, isolate_car=False)
    print(f"lighting drift: detected={light.damage_detected} states={light.states}")
    assert not light.damage_detected

    repaired = insp.inspect(after, before, similarity_threshold=0.08,
                            min_area_px=120, yolo=None, isolate_car=False)
    print(f"repaired      : detected={repaired.damage_detected} states={repaired.states}")
    assert not repaired.damage_detected and "repaired" in repaired.states
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
