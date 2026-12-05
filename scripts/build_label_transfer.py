"""Label transfer: tree counts per Sentinel-2 10 m cell from 0.305 m Maxar imagery.

    python build_dataset.py              # builds any block not built yet, then merges
    set DEVICE=cuda && python build_dataset.py

FR19  detections are projected onto the 10 m grid and counted per cell.
FR20  every cell records the source tile and acquisition date (and the Sentinel-2 scene).
FR21  cells not fully covered by the sharp imagery are left out.

The detector is the pretrained DeepForest, run on 40 m windows exactly as it was scored
against our hand labels (F1 about 0.45 there). Treat the counts as weak labels, not truth.
Imagery: Maxar Open Data (CC BY-NC 4.0) and Sentinel-2 L2A (Copernicus), via Earth Search.
"""

import json
import os
import re
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
import torch
from PIL import Image, ImageDraw
from rasterio.warp import transform as warp_points
from rasterio.windows import Window

# Without these, reading a cloud-hosted scene can list its whole folder and hang.
os.environ.update(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    GDAL_HTTP_TIMEOUT="60",
    GDAL_HTTP_CONNECTTIMEOUT="20",
    GDAL_HTTP_MAX_RETRY="3",
)

HERE = Path(__file__).resolve().parent
FYP = HERE.parent
DEVICE = os.environ.get("DEVICE", "cpu")
CELL, BLOCK, WINDOW = 10, 500, 40  # metres
CORES = 16  # core squares per block side: 31.25 m each
DETECTOR = "weecology/deepforest-tree (pretrained), 40 m windows"
STAC = "https://earth-search.aws.element84.com/v1/search"

SWAT = FYP / "nashwa" / "geoforest-ai" / "data" / "maxar"
HILLS = FYP / "count-experiment" / "maxar"
TILES = [  # (file, area, blocks to take)
    (SWAT / "031133223113_2022-09-14.tif", "swat", 16),
    (SWAT / "031133223111_2022-09-14.tif", "swat", 12),
    (HILLS / "031133231110_2020-06-17.tif", "indus-hills", 16),
    (HILLS / "031133231111_2019-11-29.tif", "indus-hills", 8),
    (HILLS / "031133320000_2019-11-29.tif", "indus-hills", 8),
]


def choose_blocks(path, wanted):
    """Fully covered 500 m blocks, spread evenly from the greenest to the barest."""
    with rasterio.open(path) as src:
        res, b = src.res[0], src.bounds
        scale = 5 / res  # look at the tile at about 5 m
        shape = (3, int(src.height / scale), int(src.width / scale))
        r, g, bl = src.read([1, 2, 3], out_shape=shape).astype("int16")
    valid = (r > 0) | (g > 0) | (bl > 0)
    green = valid & (2 * g - r - bl > 12)
    found = []
    for x in range(int(np.ceil(b.left / CELL)) * CELL, int(b.right - BLOCK), BLOCK):
        for y in range(int(np.ceil(b.bottom / CELL)) * CELL, int(b.top - BLOCK), BLOCK):
            c0, c1 = int((x - b.left) / 5), int((x + BLOCK - b.left) / 5)
            r0, r1 = int((b.top - y - BLOCK) / 5), int((b.top - y) / 5)
            if valid[r0:r1, c0:c1].mean() > 0.995:
                found.append((float(green[r0:r1, c0:c1].mean()), x, y))
    found.sort(reverse=True)
    if not found:
        return []
    picks = np.unique(
        np.linspace(0, len(found) - 1, min(wanted, len(found))).round().astype(int)
    )
    return [(found[k][1], found[k][2], found[k][0]) for k in picks]


def load_model():
    from deepforest import main as df_main

    model = df_main.deepforest()
    model.load_model("weecology/deepforest-tree")
    return model.model.to(DEVICE).eval()


def detect_block(model, path, x0, y0):
    """Run 40 m windows over the block; keep each detection once by core square."""
    margin = (WINDOW - BLOCK / CORES) / 2
    with rasterio.open(path) as src:
        res, left, top = src.res[0], src.bounds.left, src.bounds.top
        col = round((x0 - margin - left) / res)
        row = round((top - (y0 + BLOCK + margin)) / res)
        side = round((BLOCK + 2 * margin) / res)
        image = src.read(
            [1, 2, 3], window=Window(col, row, side, side), boundless=True, fill_value=0
        )
    origin_x, origin_y = (
        left + col * res,
        top - row * res,
    )  # world position of the array's corner
    px = round(WINDOW / res)
    core = BLOCK / CORES
    jobs, found = [], []
    for i in range(CORES):
        for j in range(CORES):
            wx, wy = (
                x0 + i * core - margin,
                y0 + j * core + core + margin,
            )  # window left, top
            c, r = round((wx - origin_x) / res), round((origin_y - wy) / res)
            c, r = max(0, min(c, side - px)), max(0, min(r, side - px))
            jobs.append((i, j, c, r))
    size = 8 if DEVICE == "cuda" else 4
    for start in range(0, len(jobs), size):
        batch = jobs[start : start + size]
        tensors = [
            torch.from_numpy(image[:, r : r + px, c : c + px].astype("float32") / 255).to(
                DEVICE
            )
            for _, _, c, r in batch
        ]
        with torch.inference_mode():
            outputs = model(tensors)
        for (i, j, c, r), out in zip(batch, outputs, strict=False):
            for (bx0, by0, bx1, by1), score in zip(
                out["boxes"].cpu().numpy(), out["scores"].cpu().numpy(), strict=False
            ):
                x = origin_x + (c + (bx0 + bx1) / 2) * res
                y = origin_y - (r + (by0 + by1) / 2) * res
                if (
                    x0 + i * core <= x < x0 + (i + 1) * core
                    and y0 + j * core <= y < y0 + (j + 1) * core
                ):
                    found.append((x, y, (bx1 - bx0 + by1 - by0) / 2 * res, float(score)))
    return image, (origin_x, origin_y, res), np.array(found).reshape(-1, 4)


def covered_share(image, origin, x0, y0):
    """Share of each 10 m cell that has imagery."""
    origin_x, origin_y, res = origin
    valid = image.any(axis=0)
    n = BLOCK // CELL
    xs = origin_x + (np.arange(image.shape[2]) + 0.5) * res
    ys = origin_y - (np.arange(image.shape[1]) + 0.5) * res
    ci, cj = (
        np.floor((xs - x0) / CELL).astype(int),
        np.floor((ys - y0) / CELL).astype(int),
    )
    inx, iny = (ci >= 0) & (ci < n), (cj >= 0) & (cj < n)
    total, good = np.zeros((n, n)), np.zeros((n, n))
    sub = valid[np.ix_(iny, inx)]
    index = (cj[iny][:, None] * n + ci[inx][None, :]).ravel()
    np.add.at(total.ravel(), index, 1)
    np.add.at(good.ravel(), index, sub.ravel())
    return good / np.maximum(total, 1)  # [row j (south to north), column i]


def sentinel(x0, y0, epsg, taken):
    """Reflectance for the block from the clearest Sentinel-2 scene near Maxar date."""
    lon, lat = warp_points(
        f"EPSG:{epsg}", "EPSG:4326", [x0, x0 + BLOCK], [y0, y0 + BLOCK]
    )
    when = date.fromisoformat(taken)
    lo = date.fromordinal(when.toordinal() - 75)
    hi = date.fromordinal(when.toordinal() + 75)
    window = f"{lo}T00:00:00Z/{hi}T23:59:59Z"
    body = {
        "collections": ["sentinel-2-l2a"],
        "bbox": [min(lon), min(lat), max(lon), max(lat)],
        "datetime": window,
        "query": {"eo:cloud_cover": {"lt": 25}},
        "limit": 100,
    }
    items = requests.post(STAC, json=body, timeout=120).json().get("features", [])

    def zone(item):
        props = item["properties"]
        return int(
            str(props.get("proj:epsg") or props.get("proj:code", "0")).split(":")[-1]
        )

    items = [i for i in items if zone(i) == epsg]  # same map zone, so 10 m cells line up

    def rank(item):
        gap = abs(
            (
                datetime.fromisoformat(item["properties"]["datetime"][:10]).date() - when
            ).days
        )
        return gap + item["properties"]["eo:cloud_cover"] * 2

    n = BLOCK // CELL
    for item in sorted(items, key=rank)[:8]:
        bands = {}
        try:
            for name in ("blue", "green", "red", "nir", "scl"):
                with rasterio.open(item["assets"][name]["href"]) as src:
                    size = src.res[0]
                    col, row = (
                        (x0 - src.bounds.left) / size,
                        (src.bounds.top - y0 - BLOCK) / size,
                    )
                    count = round(BLOCK / size)
                    if (
                        col < 0
                        or row < 0
                        or col + count > src.width
                        or row + count > src.height
                    ):
                        raise ValueError("block not inside this scene")
                    data = src.read(
                        1, window=Window(round(col), round(row), count, count)
                    )
                if count != n:  # the 20 m scene-classification layer
                    data = np.repeat(np.repeat(data, n // count, 0), n // count, 1)
                bands[name] = data[::-1]  # south to north, like the cell rows
        except (ValueError, rasterio.errors.RasterioIOError):
            continue
        clear = ~np.isin(bands["scl"], [0, 1, 3, 8, 9, 10])
        if clear.mean() > 0.8:
            return item["id"], item["properties"]["datetime"][:10], bands, clear
    return "", "", None, None


def preview(image, origin, x0, y0, trees, path):
    origin_x, origin_y, res = origin
    im = Image.fromarray(np.moveaxis(image, 0, 2))
    draw = ImageDraw.Draw(im)
    for x, y, diameter, _ in trees:
        cx, cy, r = (x - origin_x) / res, (origin_y - y) / res, diameter / res / 2
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 212, 0), width=2)
    im.save(path, quality=88)


def build(model, path, area, x0, y0, out):
    with rasterio.open(path) as src:
        epsg, res = src.crs.to_epsg(), src.res[0]
    quadkey, taken = re.match(r"(\d+)_(\d{4}-\d\d-\d\d)", path.name).groups()
    image, origin, trees = detect_block(model, path, x0, y0)
    share = covered_share(image, origin, x0, y0)
    scene, scene_date, bands, clear = sentinel(x0, y0, epsg, taken)
    n = BLOCK // CELL
    counts, scores = np.zeros((n, n), int), np.zeros((n, n))
    for x, y, _, score in trees:
        i, j = int((x - x0) // CELL), int((y - y0) // CELL)
        counts[j, i] += 1
        scores[j, i] += score
    xs = [x0 + i * CELL + CELL / 2 for j in range(n) for i in range(n)]
    ys = [y0 + j * CELL + CELL / 2 for j in range(n) for i in range(n)]
    lon, lat = warp_points(f"EPSG:{epsg}", "EPSG:4326", xs, ys)
    rows = []
    for k, (j, i) in enumerate((j, i) for j in range(n) for i in range(n)):
        if share[j, i] < 0.999:
            continue
        rows.append(
            {
                "cell_id": f"{epsg}_E{x0 + i * CELL}_N{y0 + j * CELL}",
                "utm_epsg": epsg,
                "x_min": x0 + i * CELL,
                "y_min": y0 + j * CELL,
                "lon": round(lon[k], 6),
                "lat": round(lat[k], 6),
                "area": area,
                "tree_count": counts[j, i],
                "mean_score": round(scores[j, i] / counts[j, i], 3)
                if counts[j, i]
                else "",
                "source_tile": quadkey,
                "source_date": taken,
                "source_gsd_m": round(res, 4),
                "detector": DETECTOR,
                "s2_scene": scene,
                "s2_date": scene_date,
                **{
                    f"s2_{b}": int(bands[b][j, i]) if bands else ""
                    for b in ("blue", "green", "red", "nir")
                },
                "s2_clear": bool(clear[j, i]) if bands else "",
            }
        )
    pd.DataFrame(rows).to_csv(out, index=False)
    preview(image, origin, x0, y0, trees, HERE / "previews" / (out.stem + ".jpg"))
    return len(rows), len(trees), scene_date


def merge():
    files = sorted((HERE / "cells").glob("*.csv"))
    if not files:
        return
    table = pd.concat(
        [pd.read_csv(f, dtype={"source_tile": str}) for f in files], ignore_index=True
    ).drop_duplicates("cell_id")
    table.to_csv(HERE / "cells_all.csv", index=False)
    summary = {
        "cells": len(table),
        "cells_with_trees": int((table.tree_count > 0).sum()),
        "trees": int(table.tree_count.sum()),
        "blocks": len(files),
        "cells_with_sentinel2": int(table.s2_scene.notna().sum()),
        "cells_by_area": table.area.value_counts().to_dict(),
        "mean_trees_per_cell": round(float(table.tree_count.mean()), 2),
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2))
    print("MERGED", json.dumps(summary), flush=True)


def main():
    torch.set_num_threads(8)
    (HERE / "cells").mkdir(exist_ok=True)
    (HERE / "previews").mkdir(exist_ok=True)
    plan = [
        (path, area, x, y, green)
        for path, area, wanted in TILES
        for x, y, green in choose_blocks(path, wanted)
    ]
    print(f"{len(plan)} blocks of {BLOCK} m, device {DEVICE}", flush=True)
    model = load_model()
    for number, (path, area, x, y, green) in enumerate(plan, 1):
        out = HERE / "cells" / f"{path.stem}_E{x}_N{y}.csv"
        if out.exists():
            continue
        start = time.time()
        cells, trees, scene_date = build(model, path, area, x, y, out)
        elapsed = (time.time() - start) / 60
        print(
            f"block {number}/{len(plan)} {area} {path.stem[:12]}: "
            f"{cells} cells, {trees} trees, green {green:.0%}, "
            f"Sentinel-2 {scene_date or 'none found'}, {elapsed:.1f} min",
            flush=True,
        )
        merge()
    merge()
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
