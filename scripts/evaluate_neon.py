"""Score the detector on NEON plots through the pipeline the service runs.

    python scripts/evaluate_neon.py --images DIR --annotations annotations.zip

The model is chosen the way the service chooses it (``GEOFOREST_DETECTOR`` and
``GEOFOREST_WEIGHTS``). Two matching rules are reported:

* ``centre``: the predicted centre falls inside the reference crown radius
  (lenient; comparable with the earlier local results);
* ``iou``: box overlap (intersection over union) above 0.4.

Matching is one to one. Only square plots are scored, as before.
"""

from __future__ import annotations

import argparse
import csv
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geoforest.detector import get_detector
from geoforest.pipeline import run_pipeline

IOU_THRESHOLD = 0.4


def reference_boxes(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    root = ET.fromstring(archive.read(f"annotations/{name}.xml"))
    return np.array(
        [
            [float(box.find(key).text) for key in ("xmin", "ymin", "xmax", "ymax")]
            for box in root.iter("bndbox")
        ]
    ).reshape(-1, 4)


def match_centres(pred: np.ndarray, truth: np.ndarray) -> int:
    if not len(pred) or not len(truth):
        return 0
    pred_centre = (pred[:, :2] + pred[:, 2:]) / 2
    true_centre = (truth[:, :2] + truth[:, 2:]) / 2
    radius = (truth[:, 2:] - truth[:, :2]).sum(axis=1) / 4
    cost = np.linalg.norm(pred_centre[:, None] - true_centre[None], axis=2)
    cost = cost / np.maximum(radius, 1e-6)
    rows, cols = linear_sum_assignment(np.minimum(cost, 10))
    return int((cost[rows, cols] <= 1).sum())


def match_iou(pred: np.ndarray, truth: np.ndarray) -> int:
    if not len(pred) or not len(truth):
        return 0
    low = np.maximum(pred[:, None, :2], truth[None, :, :2])
    high = np.minimum(pred[:, None, 2:], truth[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(axis=2)
    area_pred = (pred[:, 2:] - pred[:, :2]).prod(axis=1)
    area_true = (truth[:, 2:] - truth[:, :2]).prod(axis=1)
    iou = inter / (area_pred[:, None] + area_true[None] - inter)
    hit = iou > IOU_THRESHOLD
    rows, cols = linear_sum_assignment(hit.astype(float), maximize=True)
    return int(hit[rows, cols].sum())


def prf(matched: int, counted: int, reference: int) -> tuple[float, float, float]:
    precision = matched / max(counted, 1)
    recall = matched / max(reference, 1)
    total = precision + recall
    return precision, recall, 2 * precision * recall / total if total else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=Path, required=True, help="plot .tif folder")
    parser.add_argument("--annotations", type=Path, required=True, help="NEON zip")
    parser.add_argument("--gsd", type=float, default=0.1, help="metres per pixel")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    detector = get_detector()
    if not detector.is_real_model:
        sys.exit("the stub detector is active; set GEOFOREST_DETECTOR=deepforest")

    rows = []
    with zipfile.ZipFile(args.annotations) as archive:
        for path in sorted(args.images.glob("*.tif")):
            image = Image.open(path).convert("RGB")
            if image.width != image.height:
                print("skipped, not square:", path.name)
                continue
            truth = reference_boxes(archive, path.stem)
            result = run_pipeline(np.asarray(image), detector=detector, gsd=args.gsd)
            pred = result.detections[:, :4]
            rows.append(
                {
                    "plot": path.stem,
                    "reference": len(truth),
                    "counted": result.count,
                    "matched_centre": match_centres(pred, truth),
                    "matched_iou": match_iou(pred, truth),
                }
            )
    if not rows:
        sys.exit(f"no square .tif plots found in {args.images}")

    reference = np.array([row["reference"] for row in rows])
    counted = np.array([row["counted"] for row in rows])
    error = np.abs(counted - reference)
    print(f"model              {detector.name}")
    print(f"plots              {len(rows)}")
    print(f"reference crowns   {reference.sum()}")
    print(f"counted            {counted.sum()}")
    for rule in ("centre", "iou"):
        matched = sum(row[f"matched_{rule}"] for row in rows)
        precision, recall, f1 = prf(matched, counted.sum(), reference.sum())
        print(f"{rule:<7} P {precision:.2f}  R {recall:.2f}  F1 {f1:.2f}")
    median = np.median(error / np.maximum(reference, 1))
    print(f"median count error {median:.0%}")
    print(f"plots within 20%   {np.mean(error <= 0.2 * reference):.0%}")

    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"neon_{detector.name}.csv"
    with target.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("per-plot results  ", target)


if __name__ == "__main__":
    main()
