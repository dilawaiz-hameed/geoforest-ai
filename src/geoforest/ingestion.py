"""Batch and single-scene imagery ingestion with metadata and provenance (Module M0).

Covers functional requirements FR35--FR38 and success criterion SC8:
- FR35: normalise imagery of any bit depth or channel count to 8-bit RGB;
- FR36: ingest from local directories and remote tile URLs without interactive upload;
- FR37: retain geospatial metadata (CRS, bounds, pixel scale) from GeoTIFF tags;
- FR38: record source identifier, acquisition date, and ingestion time per scene.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from geoforest.detector import Detector
from geoforest.pipeline import run_pipeline

__all__ = [
    "IMAGE_EXTENSIONS",
    "MAX_REMOTE_BYTES",
    "GeoMetadata",
    "IngestedScene",
    "SceneProvenance",
    "extract_geotiff_metadata",
    "infer_acquisition_date",
    "ingest_bytes",
    "ingest_directory",
    "ingest_file",
    "ingest_url",
    "normalise_to_rgb",
    "run_batch_ingestion",
]

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"})
MAX_REMOTE_BYTES = 64 * 1024 * 1024

_TAG_PIXEL_SCALE = 33550
_TAG_TIEPOINT = 33922
_TAG_GEO_KEYS = 34735
_TAG_DATETIME = 306
_KEY_GEOGRAPHIC_CRS = 2048
_KEY_PROJECTED_CRS = 3072

_ISO_DATE_RE = re.compile(r"(?<!\d)(20\d{2}-\d{2}-\d{2})(?!\d)")
_COMPACT_DATE_RE = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)")
_YEAR_RE = re.compile(r"(?:^|[_\-/])(20\d{2})(?:$|[_\-/.])")


@dataclass(frozen=True)
class GeoMetadata:
    """Geospatial metadata retained from a GeoTIFF source (FR37)."""

    crs: str | None = None
    bounds: tuple[float, float, float, float] | None = None
    gsd: float | None = None

    def to_dict(self) -> dict:
        return {
            "crs": self.crs,
            "bounds": list(self.bounds) if self.bounds is not None else None,
            "gsd": self.gsd,
        }


@dataclass(frozen=True)
class SceneProvenance:
    """Traceability record for one ingested scene (FR38)."""

    source_id: str
    source_uri: str
    acquisition_date: str | None
    ingested_at: str
    sha256: str
    width: int
    height: int
    source_bands: int
    source_dtype: str
    geo: GeoMetadata

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "source_uri": self.source_uri,
            "acquisition_date": self.acquisition_date,
            "ingested_at": self.ingested_at,
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "source_bands": self.source_bands,
            "source_dtype": self.source_dtype,
            "geo": self.geo.to_dict(),
        }


@dataclass(frozen=True)
class IngestedScene:
    """Normalised 8-bit RGB scene paired with its provenance record."""

    image: np.ndarray
    provenance: SceneProvenance


def normalise_to_rgb(
    array: np.ndarray,
    *,
    band_order: tuple[int, int, int] = (0, 1, 2),
    channels_first: bool = False,
) -> np.ndarray:
    """Normalise an image array of any bit depth or channel layout to 8-bit RGB (FR35).

    Supports 2D greyscale ``(H, W)``, single-channel ``(H, W, 1)``, 3-band RGB,
    and multi-band arrays (e.g. RGBA, 4-band RGB+NIR, 6-band Pléiades Neo).
    """
    data = np.asarray(array)
    if data.ndim not in (2, 3) or data.size == 0:
        raise ValueError(f"expected a non-empty 2D or 3D image array, got {data.shape}")

    if data.ndim == 2:
        rgb = np.stack([data, data, data], axis=-1)
    else:
        if channels_first:
            data = np.moveaxis(data, 0, -1)
        channels = data.shape[2]
        if channels == 1:
            rgb = np.repeat(data, 3, axis=2)
        elif channels >= 3:
            if len(band_order) != 3 or any(
                not (0 <= idx < channels) for idx in band_order
            ):
                raise ValueError(
                    f"band_order {band_order} out of range for {channels} channels"
                )
            rgb = data[:, :, list(band_order)]
        else:
            raise ValueError(f"unsupported channel count: {channels}")

    if rgb.dtype == np.uint8:
        return np.ascontiguousarray(rgb)

    work = rgb.astype(np.float64, copy=False)
    finite = np.isfinite(work)
    if not finite.any():
        return np.zeros(rgb.shape, dtype=np.uint8)
    work = np.where(finite, work, 0.0)

    if np.issubdtype(rgb.dtype, np.floating):
        low, high = float(work.min()), float(work.max())
        if low >= 0.0 and high <= 1.0:
            scaled = work * 255.0
        elif high > low:
            scaled = (work - low) * (255.0 / (high - low))
        else:
            scaled = np.zeros_like(work)
    else:
        low, high = float(work.min()), float(work.max())
        if low >= 0.0 and high <= 255.0:
            scaled = work
        elif high > low:
            scaled = (work - low) * (255.0 / (high - low))
        else:
            scaled = np.zeros_like(work)

    return np.ascontiguousarray(np.clip(np.rint(scaled), 0, 255).astype(np.uint8))


def extract_geotiff_metadata(image: Image.Image) -> GeoMetadata:
    """Read CRS, bounds, and metric pixel scale from GeoTIFF tags without GDAL (FR37)."""
    tags = getattr(image, "tag_v2", None)
    if not tags:
        return GeoMetadata()

    crs: str | None = None
    geo_keys = tags.get(_TAG_GEO_KEYS)
    if geo_keys and len(geo_keys) >= 4:
        num_keys = int(geo_keys[3])
        projected: int | None = None
        geographic: int | None = None
        for idx in range(num_keys):
            base = 4 + idx * 4
            if base + 3 >= len(geo_keys):
                break
            key_id, location, _count, value = (
                int(geo_keys[base]),
                int(geo_keys[base + 1]),
                int(geo_keys[base + 2]),
                int(geo_keys[base + 3]),
            )
            if location != 0 or value <= 0 or value == 32767:
                continue
            if key_id == _KEY_PROJECTED_CRS:
                projected = value
            elif key_id == _KEY_GEOGRAPHIC_CRS:
                geographic = value
        epsg = projected or geographic
        if epsg is not None:
            crs = f"EPSG:{epsg}"

    scale = tags.get(_TAG_PIXEL_SCALE)
    tiepoint = tags.get(_TAG_TIEPOINT)
    gsd: float | None = None
    bounds: tuple[float, float, float, float] | None = None

    if scale and len(scale) >= 2 and scale[0] > 0 and scale[1] > 0:
        sx, sy = float(scale[0]), float(scale[1])
        if 0.02 <= sx <= 100.0:
            gsd = sx
        if tiepoint and len(tiepoint) >= 6:
            i, j, _k, x, y, _z = (float(v) for v in tiepoint[:6])
            west = x - i * sx
            north = y + j * sy
            east = west + image.width * sx
            south = north - image.height * sy
            bounds = (west, south, east, north)

    return GeoMetadata(crs=crs, bounds=bounds, gsd=gsd)


def infer_acquisition_date(name: str, tags: dict | None = None) -> str | None:
    """Infer an acquisition date (ISO string or year) from a scene name or TIFF tags."""
    if match := _ISO_DATE_RE.search(name):
        return match.group(1)
    if match := _COMPACT_DATE_RE.search(name):
        year, month, day = match.groups()
        if 1 <= int(month) <= 12 and 1 <= int(day) <= 31:
            return f"{year}-{month}-{day}"
    if tags:
        raw_dt = tags.get(_TAG_DATETIME)
        if isinstance(raw_dt, str):
            norm = raw_dt.strip().replace(":", "-", 2)
            if match := _ISO_DATE_RE.search(norm):
                return match.group(1)
    if match := _YEAR_RE.search(name):
        return match.group(1)
    return None


def _decode_bytes(
    payload: bytes,
    *,
    source_id: str,
    source_uri: str,
    band_order: tuple[int, int, int] = (0, 1, 2),
    acquisition_date: str | None = None,
) -> IngestedScene:
    try:
        opened = Image.open(io.BytesIO(payload))
        opened.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"{source_id}: file is not a readable image") from exc

    geo = extract_geotiff_metadata(opened)
    tags = getattr(opened, "tag_v2", None)
    raw = np.asarray(opened)
    source_bands = 1 if raw.ndim == 2 else int(raw.shape[2])
    source_dtype = str(raw.dtype)
    rgb = normalise_to_rgb(raw, band_order=band_order)

    provenance = SceneProvenance(
        source_id=source_id,
        source_uri=source_uri,
        acquisition_date=acquisition_date or infer_acquisition_date(source_id, tags),
        ingested_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        sha256=hashlib.sha256(payload).hexdigest(),
        width=int(rgb.shape[1]),
        height=int(rgb.shape[0]),
        source_bands=source_bands,
        source_dtype=source_dtype,
        geo=geo,
    )
    return IngestedScene(image=rgb, provenance=provenance)


def ingest_bytes(
    payload: bytes,
    *,
    source_id: str,
    source_uri: str | None = None,
    band_order: tuple[int, int, int] = (0, 1, 2),
    acquisition_date: str | None = None,
) -> IngestedScene:
    """Ingest one in-memory image or GeoTIFF payload with metadata and provenance."""
    return _decode_bytes(
        payload,
        source_id=source_id,
        source_uri=source_uri or f"upload://{source_id}",
        band_order=band_order,
        acquisition_date=acquisition_date,
    )


def ingest_file(
    path: Path | str,
    *,
    band_order: tuple[int, int, int] = (0, 1, 2),
    acquisition_date: str | None = None,
) -> IngestedScene:
    """Ingest one local image or GeoTIFF file with metadata and provenance."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"scene file not found: {resolved}")
    payload = resolved.read_bytes()
    return _decode_bytes(
        payload,
        source_id=resolved.name,
        source_uri=resolved.as_uri(),
        band_order=band_order,
        acquisition_date=acquisition_date,
    )


def ingest_url(
    url: str,
    *,
    timeout: float = 30.0,
    max_bytes: int = MAX_REMOTE_BYTES,
    band_order: tuple[int, int, int] = (0, 1, 2),
    acquisition_date: str | None = None,
) -> IngestedScene:
    """Ingest one remote tile from an HTTP(S) URL without an interactive upload (FR36)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"unsupported remote tile URL: {url!r}")

    request = urllib.request.Request(url, headers={"User-Agent": "geoforest-ai/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError(f"remote tile exceeds {max_bytes} byte limit: {url}")

    name = Path(parsed.path).name or "remote_tile"
    return _decode_bytes(
        payload,
        source_id=name,
        source_uri=url,
        band_order=band_order,
        acquisition_date=acquisition_date,
    )


def ingest_directory(
    directory: Path | str,
    *,
    recursive: bool = False,
    extensions: frozenset[str] = IMAGE_EXTENSIONS,
    band_order: tuple[int, int, int] = (0, 1, 2),
) -> list[IngestedScene]:
    """Ingest all image files in a local directory in deterministic order (FR36)."""
    root = Path(directory).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"ingestion directory not found: {root}")

    candidates = root.rglob("*") if recursive else root.iterdir()
    files = sorted(
        path
        for path in candidates
        if path.is_file() and path.suffix.lower() in extensions
    )
    return [ingest_file(path, band_order=band_order) for path in files]


def run_batch_ingestion(
    sources: Sequence[str | Path],
    *,
    detector: Detector | None = None,
    tile_size: int = 400,
    overlap: float = 0.25,
    iou_threshold: float = 0.3,
    gsd: float | None = None,
    recursive: bool = False,
    band_order: tuple[int, int, int] = (0, 1, 2),
    manifest_path: Path | str | None = None,
    timeout: float = 30.0,
) -> list[dict]:
    """Ingest directories, files, and remote URLs, run detection, and write provenance.

    Satisfies SC8 (non-interactive batch ingestion with recorded provenance).
    """
    scenes: list[IngestedScene] = []
    for source in sources:
        text = str(source)
        if text.startswith(("http://", "https://")):
            scenes.append(ingest_url(text, timeout=timeout, band_order=band_order))
        else:
            path = Path(source)
            if path.is_dir():
                scenes.extend(
                    ingest_directory(path, recursive=recursive, band_order=band_order)
                )
            else:
                scenes.append(ingest_file(path, band_order=band_order))

    records: list[dict] = []
    for scene in scenes:
        effective_gsd = gsd if gsd is not None else scene.provenance.geo.gsd
        result = run_pipeline(
            scene.image,
            detector=detector,
            tile_size=tile_size,
            overlap=overlap,
            iou_threshold=iou_threshold,
            gsd=effective_gsd,
        )
        records.append(
            {
                "provenance": scene.provenance.to_dict(),
                "summary": result.to_summary(),
            }
        )

    if manifest_path is not None:
        out = Path(manifest_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")

    return records
