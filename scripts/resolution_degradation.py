#!/usr/bin/env python3
"""Measure how crown detection degrades with ground sample distance.

Maxar imagery over Swat measures 0.55 to 0.86 m per pixel. DeepForest's
released weights were trained on NEON imagery at roughly 0.1 m. Detections
over Swat are visibly sparse, but that scene carries no ground truth, so the
shortfall cannot be quantified there.

This isolates resolution as the only variable. DeepForest's own annotated
benchmark scene is degraded to a series of ground sample distances by
downsampling and resampling back to the original pixel grid: framing and
annotations are identical at every step, only the detail differs. Each copy
is scored against the unchanged ground truth.

Matching reuses this project's own iou_matrix, so the figures come from the
same geometry the pipeline uses to merge duplicates.

    python scripts/resolution_degradation.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from deepforest import get_data
from PIL import Image

from geoforest.detector import DeepForestDetector
from geoforest.geometry import iou_matrix

NATIVE_GSD = 0.1
TARGET_GSD = [0.10, 0.20, 0.30, 0.40, 0.56, 0.70, 0.86]


def degrade(scene: Image.Image, factor: float) -> Image.Image:
    """Resample down by ``factor`` and back: detail is lost, framing is not."""
    if factor <= 1.0:
        return scene.copy()
    width, height = scene.size
    small = scene.resize(
        (max(1, round(width / factor)), max(1, round(height / factor))),
        Image.BILINEAR,
    )
    return small.resize((width, height), Image.BILINEAR)


def score(truth: np.ndarray, predicted: np.ndarray, iou_threshold: float):
    """Greedy one-to-one matching, highest IoU first.

    One prediction may claim at most one annotation, so a cluster of boxes
    over a single crown counts once and inflates nothing.
    """
    if len(predicted) == 0 or len(truth) == 0:
        return 0.0, 0.0, 0

    ious = iou_matrix(truth, predicted)
    order = np.dstack(np.unravel_index(np.argsort(ious, axis=None)[::-1], ious.shape))[0]

    used_truth: set[int] = set()
    used_pred: set[int] = set()
    for t, p in order:
        if ious[t, p] < iou_threshold:
            break
        if int(t) in used_truth or int(p) in used_pred:
            continue
        used_truth.add(int(t))
        used_pred.add(int(p))

    matched = len(used_truth)
    return matched / len(truth), matched / len(predicted), matched


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iou", type=float, default=0.4)
    parser.add_argument("--out", type=Path, default=Path("outputs/degradation"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    annotations = pd.read_csv(get_data("testfile_deepforest.csv"))
    truth = annotations[["xmin", "ymin", "xmax", "ymax"]].to_numpy(dtype=float)
    mean_crown_px = float((annotations["xmax"] - annotations["xmin"]).mean())

    with rasterio.open(get_data(annotations["image_path"].iloc[0])) as src:
        bands = src.read([1, 2, 3])
    scene = Image.fromarray(np.transpose(bands, (1, 2, 0)).astype("uint8"))

    detector = DeepForestDetector()
    print(
        f"{len(truth)} annotated crowns, mean width {mean_crown_px:.1f} px "
        f"at {NATIVE_GSD} m\n"
    )
    print(
        f"{'GSD m':>7}{'crown px':>10}{'box px':>10}"
        f"{'found':>8}{'recall':>9}{'precision':>11}"
    )

    rows = []
    for gsd in TARGET_GSD:
        factor = gsd / NATIVE_GSD
        degraded = degrade(scene, factor)
        degraded.save(args.out / f"gsd_{gsd:.2f}.png")

        boxes = detector.predict(np.asarray(degraded, dtype=np.uint8))
        mean_box_px = float((boxes[:, 2] - boxes[:, 0]).mean()) if len(boxes) else 0.0
        recall, precision, matched = score(truth, boxes[:, :4], args.iou)
        crown_px = mean_crown_px / factor

        print(
            f"{gsd:>7.2f}{crown_px:>10.1f}{mean_box_px:>10.1f}{len(boxes):>8}{recall:>9.3f}{precision:>11.3f}"
        )
        rows.append(
            {
                "gsd_m": gsd,
                "effective_crown_px": round(crown_px, 1),
                "mean_box_px": round(mean_box_px, 1),
                "detections": len(boxes),
                "matched": matched,
                "recall": round(recall, 4),
                "precision": round(precision, 4),
            }
        )

    pd.DataFrame(rows).to_csv(args.out / "degradation.csv", index=False)
    print(f"\nwrote {args.out / 'degradation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
