# %% [markdown]
# # Fine-tune DeepForest for ~0.37 m imagery
# Trains on NEON training tiles reduced to the sharpness of our Maxar tiles, then
# scores the original and the fine-tuned model on the same NEON evaluation plots.
#
# **Colab:** Runtime > Change runtime type > GPU.
# **Kaggle:** turn on GPU and Internet, then Run all.
#
# Data: NeonTreeEvaluation, Zenodo record 5914554, CC BY 4.0 (~600 MB downloaded).
# The 0.37 m images are *simulated* from aerial photos, not real satellite imagery.

# %%
# !pip install -q "deepforest==2.1.0" rasterio

# %%
import io
import os
import random
import struct
import time
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

Image.MAX_IMAGE_PIXELS = None
SMOKE = os.environ.get("SMOKE") == "1"  # tiny local run, only checks the code works
WORK = Path(os.environ.get("WORK", "work"))
WIN = 131  # 40 m on the 0.305 m grid, same as our patches
EPOCHS = 1 if SMOKE else 10
VAL_TILES = ["2019_DELA_5_423000_3601000_image_crop"]
if not SMOKE:
    VAL_TILES.append("2018_BART_4_322000_4882000_image_crop")
SMOKE_TILES = ["2018_BART_4_322000_4882000_image_crop", *VAL_TILES]
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
for d in ("tiles", "eval", "windows"):
    (WORK / d).mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Download only what is needed

# %%
BASE = "https://zenodo.org/records/5914554/files/{}?download=1"


def get_range(url, a, b):
    """Bytes a..b of a remote file, waiting politely if Zenodo rate-limits."""
    for attempt in range(8):
        try:
            r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=600)
            if r.status_code == 206 and len(r.content) == b - a + 1:
                return r.content
            wait = int(r.headers.get("retry-after", 10 * (attempt + 1)))
        except requests.RequestException:
            wait = 10 * (attempt + 1)
        time.sleep(wait)
    raise OSError(f"could not download bytes {a}-{b} of {url}")


class Remote(io.RawIOBase):
    """Just enough of a file object for zipfile to read the index of a remote zip."""

    def __init__(self, url):
        self.url, self.pos, self.cache = url, 0, {}
        self.size = int(
            requests.head(url, allow_redirects=True, timeout=120).headers[
                "content-length"
            ]
        )

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos + n)
        out, block = bytearray(), 1 << 16
        while self.pos < end:
            k = self.pos // block
            if k not in self.cache:
                self.cache[k] = get_range(
                    self.url, k * block, min(self.size, (k + 1) * block) - 1
                )
            piece = self.cache[k][self.pos - k * block : end - k * block]
            out += piece
            self.pos += len(piece)
        return bytes(out)


def fetch_member(url, info, out):
    """Download one file from a remote zip in a single request and check its CRC."""
    if out.exists():
        return
    head = get_range(url, info.header_offset, info.header_offset + 29)
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    data = get_range(url, start, start + info.compress_size - 1)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    assert zlib.crc32(data) == info.CRC, f"corrupt download: {info.filename}"
    out.write_bytes(data)
    print("got", out.name, f"{len(data) / 1e6:.1f} MB", flush=True)


def members(url):
    return [
        i
        for i in zipfile.ZipFile(Remote(url)).infolist()
        if "__MACOSX" not in i.filename
        and i.filename.endswith(".tif")
        and "RGB/" in i.filename
    ]


ann_path = WORK / "annotations.zip"
if not ann_path.exists():
    ann_path.write_bytes(
        requests.get(BASE.format("annotations.zip"), timeout=600).content
    )
ann = zipfile.ZipFile(ann_path)
ann_names = {
    Path(n).stem: n
    for n in ann.namelist()
    if n.startswith("annotations/") and n.endswith(".xml")
}

# %%
url = BASE.format("training.zip")
wanted = [
    i
    for i in members(url)
    if Path(i.filename).stem in ann_names
    and (not SMOKE or Path(i.filename).stem in SMOKE_TILES)
]
print(
    len(wanted),
    "training tiles,",
    round(sum(i.compress_size for i in wanted) / 1e6),
    "MB",
)
for i in wanted:
    fetch_member(url, i, WORK / "tiles" / Path(i.filename).name)

# %%
# Evaluation plots: the same 40 chosen for the local baseline (2 non-square skipped).
PLOTS = [
    "ABBY",
    "BART",
    "BLAN",
    "BONA",
    "CLBJ",
    "DELA",
    "DSNY",
    "HARV",
    "JERC",
    "LENO",
    "MLBS",
    "NIWO",
    "ONAQ",
    "OSBS",
    "SCBI",
    "SERC",
    "SJER",
    "SOAP",
    "TALL",
    "TEAK",
    "UNDE",
    "WREF",
]


def pick_plots(names, n=40, seed=42):
    import re

    plot = re.compile(r"^([A-Z]{4})_\d+(_\d{4})?$")
    rng, by_site = random.Random(seed), {}
    for name in sorted(x for x in names if x in ann_names and plot.match(x)):
        by_site.setdefault(name[:4], []).append(name)
    for v in by_site.values():
        rng.shuffle(v)
    return [
        v[i]
        for i in range(max(map(len, by_site.values())))
        for _, v in sorted(by_site.items())
        if i < len(v)
    ][:n]


local_eval = Path(os.environ.get("EVAL_DIR", WORK / "eval"))
if not list(local_eval.glob("*.tif")):
    url = BASE.format("evaluation.zip")
    by_stem = {Path(i.filename).stem: i for i in members(url)}
    for name in pick_plots(by_stem):
        fetch_member(url, by_stem[name], local_eval / f"{name}.tif")
eval_paths = sorted(local_eval.glob("*.tif"))
print(len(eval_paths), "evaluation images")

# %% [markdown]
# ## Reduce to 0.37 m and cut 40 m training windows
# Windows overlapping an evaluation plot on the ground are dropped. Some tiles are
# only partly annotated, so only windows with at least 3 marked crowns are used.


# %%
def reduce(im):
    """0.1 m -> 0.37 m of real detail, then onto the 0.305 m grid our tiles use."""

    def size(m):
        return tuple(round(v * 0.1 / m) for v in im.size)

    return im.resize(size(0.37), Image.LANCZOS).resize(size(0.305), Image.BICUBIC)


def boxes_of(name):
    root = ET.fromstring(ann.read(ann_names[name]))
    return np.array(
        [
            [float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
            for b in root.iter("bndbox")
        ]
    ).reshape(-1, 4)


def geo(path):
    with rasterio.open(path) as src:
        return str(src.crs), src.bounds, src.transform


eval_geo = [geo(p)[:2] for p in eval_paths]


def overlaps_eval(crs, left, bottom, right, top):
    return any(
        c == crs
        and left < b.right
        and right > b.left
        and bottom < b.top
        and top > b.bottom
        for c, b in eval_geo
    )


rows, dropped = {"train": [], "val": []}, 0
for path in sorted((WORK / "tiles").glob("*.tif")):
    name = path.stem
    split = "val" if name in VAL_TILES else "train"
    crs, _, transform = geo(path)
    native = Image.open(path).convert("RGB")
    grid = reduce(native)
    kx, ky = grid.width / native.width, grid.height / native.height
    boxes = boxes_of(name) * [kx, ky, kx, ky]
    stride = WIN // 2 if split == "train" else WIN
    for y in range(0, grid.height - WIN + 1, stride):
        for x in range(0, grid.width - WIN + 1, stride):
            cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
            inside = (cx >= x) & (cx < x + WIN) & (cy >= y) & (cy < y + WIN)
            if inside.sum() < 3:
                continue
            left, top = transform * (x / kx, y / ky)
            right, bottom = transform * ((x + WIN) / kx, (y + WIN) / ky)
            if overlaps_eval(crs, left, bottom, right, top):
                dropped += 1
                continue
            local = np.clip(boxes[inside] - [x, y, x, y], 0, WIN).round().astype(int)
            local = local[
                (local[:, 2] - local[:, 0] >= 3) & (local[:, 3] - local[:, 1] >= 3)
            ]
            file = f"{name}_{x}_{y}.png"
            grid.crop((x, y, x + WIN, y + WIN)).save(WORK / "windows" / file)
            rows[split] += [(file, *b, "Tree") for b in local.tolist()]
    print(split, name, flush=True)

for split, r in rows.items():
    df = pd.DataFrame(r, columns=["image_path", "xmin", "ymin", "xmax", "ymax", "label"])
    df.to_csv(WORK / f"{split}.csv", index=False)
    print(split, df.image_path.nunique(), "windows,", len(df), "crowns")
print("windows dropped for overlapping evaluation plots:", dropped)

# %% [markdown]
# ## Scoring
# Same lenient rule as the local test: one-to-one match, a hit if the predicted
# centre is inside the reference crown radius.


# %%
def detect(model, im):
    net = model.model
    net.eval()
    device = next(net.parameters()).device
    t = torch.tensor(np.asarray(im, dtype="float32")).permute(2, 0, 1).to(device) / 255
    with torch.no_grad():
        return net([t])[0]["boxes"].cpu().numpy().reshape(-1, 4)


def match(pred, truth):
    if not len(pred) or not len(truth):
        return 0
    pc = (pred[:, :2] + pred[:, 2:]) / 2
    tc = (truth[:, :2] + truth[:, 2:]) / 2
    radius = ((truth[:, 2] - truth[:, 0]) + (truth[:, 3] - truth[:, 1])) / 4
    cost = np.linalg.norm(pc[:, None] - tc[None], axis=2) / np.maximum(radius, 0.2)
    r, c = linear_sum_assignment(np.minimum(cost, 10))
    return int((cost[r, c] <= 1).sum())


def summarise(df):
    p = df.matched.sum() / max(df["count"].sum(), 1)
    r = df.matched.sum() / max(df.reference.sum(), 1)
    err = (df["count"] - df.reference).abs()
    return {
        "images": len(df),
        "reference": int(df.reference.sum()),
        "counted": int(df["count"].sum()),
        "precision": round(p, 2),
        "recall": round(r, 2),
        "f1": round(2 * p * r / (p + r) if p + r else 0.0, 2),
        "median_count_error": round(
            float(np.median(err / df.reference.clip(lower=1))), 2
        ),
        "within_20pct": round(float(np.mean(err <= 0.2 * df.reference)), 2),
    }


def score_eval(model):
    out = []
    for path in eval_paths:
        native = Image.open(path).convert("RGB")
        if native.width != native.height:
            continue
        grid = reduce(native)
        truth = boxes_of(path.stem) * (grid.width / native.width)
        pred = detect(model, grid)
        out.append(
            {
                "image": path.stem,
                "reference": len(truth),
                "count": len(pred),
                "matched": match(pred, truth),
            }
        )
    return pd.DataFrame(out)


val = pd.read_csv(WORK / "val.csv")


def score_val(model):
    out = []
    for file, g in val.groupby("image_path"):
        truth = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        pred = detect(model, Image.open(WORK / "windows" / file).convert("RGB"))
        out.append(
            {"reference": len(truth), "count": len(pred), "matched": match(pred, truth)}
        )
    return summarise(pd.DataFrame(out))


# %% [markdown]
# ## Train
# The epoch is chosen on validation tiles only; evaluation plots are held out.

# %%
from deepforest import main as df_main  # noqa: E402
from pytorch_lightning import Callback  # noqa: E402

model = df_main.deepforest()
model.load_model("weecology/deepforest-tree")
if torch.cuda.is_available():
    model.model.to("cuda")
before = score_eval(model)
print("original model, evaluation plots:", summarise(before))

best = {"f1": score_val(model)["f1"], "epoch": 0}
torch.save(model.model.state_dict(), WORK / "best.pt")
print("original model, validation:", best["f1"])


class KeepBest(Callback):
    def on_train_epoch_end(self, trainer, module):
        s = score_val(module)
        print(f"\nepoch {trainer.current_epoch + 1}: validation {s}")
        if s["f1"] > best["f1"]:
            best.update(f1=s["f1"], epoch=trainer.current_epoch + 1)
            torch.save(module.model.state_dict(), WORK / "best.pt")
        module.model.train()


model.config.train.csv_file = str(WORK / "train.csv")
model.config.train.root_dir = str(WORK / "windows")
model.config.train.epochs = EPOCHS
model.config.batch_size = 2 if SMOKE else 4
model.config.workers = 0 if SMOKE else 2
model.config.log_root = str(WORK / "logs")
# No progress bar: Lightning's rich bar hijacks print() in notebooks and can crash.
model.create_trainer(
    callbacks=[KeepBest()],
    enable_progress_bar=False,
    **({"limit_train_batches": 3} if SMOKE else {}),
)
model.trainer.fit(model)

# %% [markdown]
# ## Result: before and after, same plots

# %%
model.model.load_state_dict(torch.load(WORK / "best.pt", map_location="cpu"))
if torch.cuda.is_available():
    model.model.to("cuda")
after = score_eval(model)
table = pd.DataFrame(
    [summarise(before), summarise(after)], index=["original", "fine-tuned"]
)
print(table.T.to_string())
print("chosen epoch:", best["epoch"], "(0 means training never beat the original)")
table.to_csv(WORK / "results.csv")
before.merge(
    after, on=["image", "reference"], suffixes=("_original", "_finetuned")
).to_csv(WORK / "results_per_image.csv", index=False)
print("Download from", WORK.resolve(), ": best.pt, results.csv, results_per_image.csv")
