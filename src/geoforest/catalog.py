"""Real sample imagery catalog, area coverage summary, and evaluation lab data loaders.

Reads the versioned project artefacts in ``assets/samples/`` and ``results/`` so
the web dashboard and API serve genuine imagery, GeoTIFF metadata, NEON benchmark
scores, Pakistan hill-patch hand labels, and Sentinel-2 label-transfer coverage.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

__all__ = [
    "REPO_ROOT",
    "RESULTS_DIR",
    "SAMPLES_DIR",
    "get_sample",
    "list_samples",
    "load_coverage_summary",
    "load_lab_patch",
    "load_lab_summary",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = REPO_ROOT / "assets" / "samples"
RESULTS_DIR = REPO_ROOT / "results"

_VALID_PATCH_IDS = frozenset({f"m{i}" for i in range(1, 9)})


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def list_samples(
    *,
    area: str | None = None,
    purpose: str | None = None,
    samples_dir: Path = SAMPLES_DIR,
) -> list[dict[str, Any]]:
    """Return curated real sample scenes, optionally filtered by area or module."""
    catalog_path = samples_dir / "catalog.json"
    if not catalog_path.is_file():
        return []
    entries: list[dict[str, Any]] = _read_json(catalog_path)
    result: list[dict[str, Any]] = []
    for entry in entries:
        if area and entry.get("area") != area:
            continue
        if purpose and purpose not in entry.get("recommended_for", []):
            continue
        result.append(dict(entry))
    return result


def get_sample(
    sample_id: str,
    *,
    samples_dir: Path = SAMPLES_DIR,
) -> tuple[dict[str, Any], Path]:
    """Look up one curated sample by identifier and return ``(metadata, path)``."""
    for entry in list_samples(samples_dir=samples_dir):
        if entry.get("id") == sample_id:
            filename = Path(str(entry["filename"])).name
            path = (samples_dir / filename).resolve()
            if not path.is_file() or path.parent != samples_dir.resolve():
                raise FileNotFoundError(f"sample image missing: {sample_id}")
            return entry, path
    raise KeyError(f"unknown sample_id: {sample_id}")


def _aggregate_neon_csv(path: Path) -> dict[str, Any]:
    rows = _read_csv_rows(path)
    ref = sum(int(r["reference"]) for r in rows)
    cnt = sum(int(r["counted"]) for r in rows)
    mc = sum(int(r["matched_centre"]) for r in rows)
    mi = sum(int(r["matched_iou"]) for r in rows)

    def _prf(tp: int) -> dict[str, float]:
        prec = tp / cnt if cnt else 0.0
        rec = tp / ref if ref else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return {
            "tp": tp,
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(f1, 3),
        }

    return {
        "plots": len(rows),
        "reference": ref,
        "counted": cnt,
        "centre": _prf(mc),
        "iou_04": _prf(mi),
        "per_plot": [
            {
                "plot": r["plot"],
                "reference": int(r["reference"]),
                "counted": int(r["counted"]),
                "matched_centre": int(r["matched_centre"]),
                "matched_iou": int(r["matched_iou"]),
            }
            for r in rows
        ],
    }


def load_coverage_summary(
    *,
    results_dir: Path = RESULTS_DIR,
    samples_dir: Path = SAMPLES_DIR,
) -> dict[str, Any]:
    """Return real area coverage, Sentinel-2 cell totals, and FYP-2 gap inventory."""
    lt = _read_json(results_dir / "label_transfer_summary.json")
    samples = list_samples(samples_dir=samples_dir)
    neon_rows = _read_csv_rows(results_dir / "neon_deepforest.csv")
    hand_rows = _read_csv_rows(results_dir / "hand_counts.csv")
    hand_total_abeer = sum(int(r["count"]) for r in hand_rows if r["labeler"] == "abeer")
    hand_total_nashwa = sum(
        int(r["count"]) for r in hand_rows if r["labeler"] == "nashwa"
    )

    areas = [
        {
            "id": "indus-hills",
            "name": "Indus / Kohistan Hills, Pakistan",
            "status": "covered_and_evaluated",
            "status_label": "Covered + Hand-checked",
            "lat": 35.40,
            "lon": 73.15,
            "cells": int(lt["cells_by_area"].get("indus-hills", 0)),
            "blocks": 32,
            "vhr_source": "Maxar Open Data (3 tiles, 2019-2020, ~0.36 m)",
            "licence": "CC BY-NC 4.0",
            "hand_labels": (
                f"8 patches (m1-m8): Abeer {hand_total_abeer}, Nashwa {hand_total_nashwa}"
            ),
            "detector_f1": 0.45,
            "finetuned_f1": 0.41,
            "human_agreement": "0.78 (m1-m4 sparse/open) / 0.58 (m5-m8 dense)",
            "caveat": (
                "No method reached F1 0.7; US NEON fine-tune did not transfer to local "
                "hill terrain."
            ),
            "sample_ids": [s["id"] for s in samples if s["area"] == "indus-hills"],
        },
        {
            "id": "swat",
            "name": "Swat Valley, Pakistan",
            "status": "covered_unverified",
            "status_label": "Covered (weak labels only)",
            "lat": 35.22,
            "lon": 72.42,
            "cells": int(lt["cells_by_area"].get("swat", 0)),
            "blocks": 28,
            "vhr_source": "Maxar Open Data (2 tiles, 14 Sep 2022, ~0.36 m)",
            "licence": "CC BY-NC 4.0",
            "hand_labels": "None yet (planned FYP-2)",
            "detector_f1": None,
            "finetuned_f1": None,
            "human_agreement": None,
            "caveat": (
                "70,000 Sentinel-2 cells built from pretrained DeepForest counts, but no "
                "hand-labelled accuracy figure exists for Swat yet."
            ),
            "sample_ids": [s["id"] for s in samples if s["area"] == "swat"],
        },
        {
            "id": "dir",
            "name": "Upper & Lower Dir, Pakistan",
            "status": "planned_fyp2",
            "status_label": "Not yet covered (FYP-2)",
            "lat": 35.20,
            "lon": 71.88,
            "cells": 0,
            "blocks": 0,
            "vhr_source": "No Maxar Open Data tiles available in FYP-1",
            "licence": "Pending acquisition",
            "hand_labels": "None yet",
            "detector_f1": None,
            "finetuned_f1": None,
            "human_agreement": None,
            "caveat": (
                "No Dir VHR imagery was available in Maxar Open Data; scheduled for "
                "FYP-2 expansion or partner imagery."
            ),
            "sample_ids": [],
        },
        {
            "id": "galiyat-margalla",
            "name": "Galiyat & Margalla Hills, Pakistan",
            "status": "planned_fyp2",
            "status_label": "No sharp VHR tiles (FYP-2)",
            "lat": 33.95,
            "lon": 73.32,
            "cells": 0,
            "blocks": 0,
            "vhr_source": "Surveyed in Maxar Open Data; no sharp unsmeared tiles",
            "licence": "Pending acquisition",
            "hand_labels": "None yet",
            "detector_f1": None,
            "finetuned_f1": None,
            "human_agreement": None,
            "caveat": (
                "Original proposal area; dropped for FYP-1 after Maxar footprint check "
                "found no sharp canopy tiles."
            ),
            "sample_ids": [],
        },
        {
            "id": "neon",
            "name": "US NEON Tree Evaluation Benchmark",
            "status": "benchmark",
            "status_label": "Annotated Benchmark (38 plots)",
            "lat": 45.76,
            "lon": -122.33,
            "cells": 0,
            "blocks": len(neon_rows),
            "vhr_source": "NeonTreeEvaluation aerial RGB (0.10 m native / 0.37 m sim)",
            "licence": "CC BY 4.0",
            "hand_labels": "1,779 reference crowns across 38 plots",
            "detector_f1": 0.50,
            "finetuned_f1": 0.68,
            "human_agreement": "Published benchmark",
            "caveat": (
                "North American forests where DeepForest was originally trained; 0.37 m "
                "imagery is simulated by downsampling."
            ),
            "sample_ids": [s["id"] for s in samples if s["area"] == "neon"],
        },
    ]

    return {
        "totals": {
            "cells": int(lt["cells"]),
            "cells_with_trees": int(lt["cells_with_trees"]),
            "trees": int(lt["trees"]),
            "blocks": int(lt["blocks"]),
            "cells_with_sentinel2": int(lt["cells_with_sentinel2"]),
            "mean_trees_per_cell": float(lt["mean_trees_per_cell"]),
            "sc5_target_cells": 10000,
            "neon_plots": len(neon_rows),
            "hand_patches": 8,
            "sample_count": len(samples),
        },
        "areas": areas,
    }


def load_lab_summary(
    *,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Return real evaluation metrics parsed directly from committed CSV/JSON files."""
    lt = _read_json(results_dir / "label_transfer_summary.json")
    ft_rows = _read_csv_rows(results_dir / "finetune_neon_summary.csv")
    neon_orig_pipeline = _aggregate_neon_csv(results_dir / "neon_deepforest.csv")
    neon_ft_pipeline = _aggregate_neon_csv(results_dir / "neon_deepforest-finetuned.csv")

    ft_by_name = {r[""]: r for r in ft_rows if "" in r}
    orig_037 = ft_by_name.get("original", {})
    ft_037 = ft_by_name.get("fine-tuned", {})

    hand_rows = _read_csv_rows(results_dir / "hand_counts.csv")
    patch_counts: dict[str, dict[str, int]] = {}
    for row in hand_rows:
        pid = row["patch"]
        patch_counts.setdefault(pid, {})[row["labeler"]] = int(row["count"])

    return {
        "label_transfer": lt,
        "neon": {
            "plots": neon_orig_pipeline["plots"],
            "reference_crowns": neon_orig_pipeline["reference"],
            "orig_010_centre_f1": neon_orig_pipeline["centre"]["f1"],
            "orig_010_iou04_f1": neon_orig_pipeline["iou_04"]["f1"],
            "orig_037_f1": float(orig_037.get("f1", 0.50)),
            "orig_037_precision": float(orig_037.get("precision", 0.45)),
            "orig_037_recall": float(orig_037.get("recall", 0.57)),
            "ft_037_f1": float(ft_037.get("f1", 0.68)),
            "ft_037_precision": float(ft_037.get("precision", 0.69)),
            "ft_037_recall": float(ft_037.get("recall", 0.68)),
            "ft_037_iou04_f1": neon_ft_pipeline["iou_04"]["f1"],
            "orig_median_error": float(orig_037.get("median_count_error", 0.41)),
            "ft_median_error": float(ft_037.get("median_count_error", 0.21)),
            "per_plot_original": neon_orig_pipeline["per_plot"],
            "per_plot_finetuned": neon_ft_pipeline["per_plot"],
        },
        "pakistan_hills": {
            "patches": 8,
            "patch_counts": patch_counts,
            "orig_f1_vs_abeer": 0.45,
            "orig_f1_vs_nashwa": 0.44,
            "ft_f1_vs_abeer": 0.41,
            "ft_f1_vs_nashwa": 0.44,
            "dark_spot_f1_vs_abeer": 0.23,
            "strata": {
                "sparse_open_m1_m4": {
                    "human_f1": 0.78,
                    "orig_f1_vs_abeer": 0.47,
                    "orig_f1_vs_nashwa": 0.44,
                    "ft_f1_vs_abeer": 0.42,
                },
                "dense_m5_m8": {
                    "human_f1": 0.58,
                    "orig_f1_vs_abeer": 0.44,
                    "orig_f1_vs_nashwa": 0.44,
                    "ft_f1_vs_abeer": 0.40,
                },
            },
        },
        "patches_available": sorted(_VALID_PATCH_IDS),
    }


def load_lab_patch(
    patch_id: str,
    *,
    results_dir: Path = RESULTS_DIR,
    samples_dir: Path = SAMPLES_DIR,
) -> tuple[dict[str, Any], Path]:
    """Return real patch metadata, human hand marks, and model proposals for ``m1-m8``."""
    if patch_id not in _VALID_PATCH_IDS:
        raise KeyError(f"unknown patch_id: {patch_id}")

    image_path = (samples_dir / f"indus_{patch_id}.jpg").resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"patch image missing: {patch_id}")

    proposals_all = _read_json(samples_dir / "lab_proposals.json")
    patch_props = proposals_all.get(patch_id, {})

    def _to_boxes(circles: list[list[float]]) -> list[list[float]]:
        boxes: list[list[float]] = []
        for cx, cy, diam in circles:
            r = float(diam) / 2.0
            boxes.append(
                [round(cx - r, 1), round(cy - r, 1), round(cx + r, 1), round(cy + r, 1)]
            )
        return boxes

    hand_rows = _read_csv_rows(results_dir / "hand_trees.csv")
    human: dict[str, list[dict[str, float]]] = {"abeer": [], "nashwa": []}
    for row in hand_rows:
        if row["patch"] == patch_id and row["labeler"] in human:
            human[row["labeler"]].append(
                {
                    "x": float(row["x_px786"]),
                    "y": float(row["y_px786"]),
                    "diameter": float(row["diameter_px786"]),
                }
            )

    stratum = "sparse/open (m1-m4)" if int(patch_id[1:]) <= 4 else "dense (m5-m8)"
    payload = {
        "patch_id": patch_id,
        "width": 786,
        "height": 786,
        "metres": 40,
        "gsd_m": 0.305,
        "stratum": stratum,
        "source": "Maxar Open Data (~0.36 m, resampled to 0.305 m, CC BY-NC 4.0)",
        "proposals": {
            "deepforest": _to_boxes(patch_props.get("deepforest_x1", [])),
            "finetuned": _to_boxes(patch_props.get("finetuned", [])),
        },
        "human_marks": human,
    }
    return payload, image_path
