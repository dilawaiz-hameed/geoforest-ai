"""FastAPI service exposing detection, M0 batch ingestion, and the Spatial Glass UI."""

from __future__ import annotations

import io
import json
import logging
import mimetypes
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from geoforest import __version__
from geoforest.auth import (
    auth_enabled,
    issue_token,
    verify_credentials,
    verify_request_auth,
)
from geoforest.catalog import (
    REPO_ROOT,
    get_sample,
    list_samples,
    load_coverage_summary,
    load_lab_patch,
    load_lab_summary,
)
from geoforest.detector import get_detector
from geoforest.ingestion import ingest_bytes, ingest_file
from geoforest.pipeline import run_pipeline

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_EDGE_PX = 4096
THUMB_MAX_EDGE_PX = 360
GEOTIFF_PIXEL_SCALE_TAG = 33550
WEB_DIR = REPO_ROOT / "app" / "web"

_FAVICON_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    b'<rect width="32" height="32" rx="8" fill="#18794e"/>'
    b'<path d="M16 5l7 9h-4l5 7h-6v6h-4v-6H8l5-7H9z" fill="#fff"/>'
    b"</svg>"
)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if os.environ.get("GEOFOREST_PRELOAD") == "1":
        await run_in_threadpool(detector)
    yield


app = FastAPI(
    title="GeoForest AI",
    version=__version__,
    summary="Individual tree detection and counting from satellite imagery.",
    lifespan=_lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _static_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/") and response.status_code == 200:
        response.headers.setdefault("Cache-Control", "public, max-age=300")
    return response


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

_detector = None


def _configure_torch_threads() -> None:
    raw = os.environ.get("GEOFOREST_TORCH_THREADS", "").strip()
    if not raw:
        return
    try:
        threads = int(raw)
        if threads > 0:
            import torch

            torch.set_num_threads(threads)
    except Exception:
        logger.debug("skipping torch thread configuration", exc_info=True)


def detector():
    """Load the detector once, on first request (or startup if GEOFOREST_PRELOAD=1)."""
    global _detector
    if _detector is None:
        _configure_torch_threads()
        _detector = get_detector()
        logger.info("detector ready: %s", _detector.name)
    return _detector


@lru_cache(maxsize=64)
def _cached_sample_render(path_str: str, mtime_ns: int, mode: str) -> tuple[bytes, str]:
    """Render and cache sample image bytes (raw, preview PNG, or compact JPEG thumb)."""
    del mtime_ns  # included in cache key to invalidate if the file changes on disk
    path = Path(path_str)
    if mode == "thumb":
        if path.suffix.lower() in {".tif", ".tiff"}:
            img = Image.fromarray(ingest_file(path).image)
        else:
            img = Image.open(path).convert("RGB")
        img.thumbnail((THUMB_MAX_EDGE_PX, THUMB_MAX_EDGE_PX), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82, optimize=True)
        return buf.getvalue(), "image/jpeg"

    if mode == "preview" and path.suffix.lower() in {".tif", ".tiff"}:
        scene = ingest_file(path)
        buf = io.BytesIO()
        Image.fromarray(scene.image).save(buf, format="PNG", compress_level=6)
        return buf.getvalue(), "image/png"

    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return path.read_bytes(), media_type


def geotiff_gsd(image: Image.Image) -> float | None:
    """Metres per pixel from a GeoTIFF in a metric projection, else ``None``.

    Geographic (degree) coordinates give tiny values and are ignored.
    """
    scale = getattr(image, "tag_v2", {}).get(GEOTIFF_PIXEL_SCALE_TAG)
    if scale and 0.02 <= scale[0] <= 100:
        return float(scale[0])
    return None


class Health(BaseModel):
    status: str
    version: str
    build_sha: str = "local"
    detector: str
    is_real_model: bool
    needs_gsd: bool = False
    fixed_tile_size: int | None = None
    auth_required: bool = False


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    token: str
    username: str


class DetectionRecord(BaseModel):
    id: int
    x0: float
    y0: float
    x1: float
    y1: float
    score: float


class DetectResponse(BaseModel):
    count: int
    raw_count: int
    duplicates_removed: int
    tile_count: int
    elapsed_s: float
    detector_name: str
    is_real_model: bool
    tile_size: int
    overlap: float
    iou_threshold: float
    scene_width: int
    scene_height: int
    input_gsd: float | None = None
    detections: list[DetectionRecord]


def require_auth(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str | None:
    """Reject unauthenticated requests when env-configured auth is active."""
    if not auth_enabled():
        return None
    principal = verify_request_auth(authorization, x_api_key)
    if principal is None:
        raise HTTPException(
            status_code=401,
            detail="authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return principal


@app.get("/", include_in_schema=False)
def index() -> Response:
    """Serve the GeoForest AI web interface."""
    index_path = WEB_DIR / "index.html"
    if not index_path.is_file():
        return PlainTextResponse("GeoForest AI API is running.", status_code=200)
    return FileResponse(
        index_path,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(
        content=_FAVICON_SVG,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/_stcore/health", include_in_schema=False)
def legacy_ui_health() -> PlainTextResponse:
    """Health compatibility endpoint used by Render and OCI CD checks."""
    return PlainTextResponse("ok")


@app.get("/health", response_model=Health)
def health() -> Health:
    active = detector()
    build_sha = os.environ.get("GEOFOREST_BUILD_SHA", "local").strip() or "local"
    return Health(
        status="ok",
        version=__version__,
        build_sha=build_sha,
        detector=active.name,
        is_real_model=active.is_real_model,
        needs_gsd=getattr(active, "input_gsd", None) is not None,
        fixed_tile_size=getattr(active, "tile_size", None),
        auth_required=auth_enabled(),
    )


@app.post("/auth/login", response_model=LoginResponse)
def login(credentials: LoginRequest) -> LoginResponse:
    """Authenticate an env-configured operator account (no self-signup)."""
    if not auth_enabled():
        raise HTTPException(status_code=400, detail="authentication is not enabled")
    username = credentials.username.strip()
    if not verify_credentials(username, credentials.password):
        raise HTTPException(
            status_code=401,
            detail="invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return LoginResponse(token=issue_token(username), username=username)


def _run_detect_bytes(
    payload: bytes,
    *,
    tile_size: int,
    overlap: float,
    iou_threshold: float,
    gsd: float | None,
) -> DetectResponse:
    try:
        source = Image.open(io.BytesIO(payload))
        if gsd is None:
            gsd = geotiff_gsd(source)
        image = source.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=415, detail="file is not a readable image"
        ) from exc

    if max(image.size) > MAX_EDGE_PX:
        raise HTTPException(
            status_code=413,
            detail=f"image edge exceeds {MAX_EDGE_PX} px; tile it before upload",
        )

    try:
        result = run_pipeline(
            np.asarray(image),
            detector=detector(),
            tile_size=tile_size,
            overlap=overlap,
            iou_threshold=iou_threshold,
            gsd=gsd,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return DetectResponse(**result.to_summary(), detections=result.to_records())


@app.post(
    "/detect",
    response_model=DetectResponse,
    dependencies=[Depends(require_auth)],
)
async def detect(
    file: UploadFile = File(...),
    tile_size: int = 400,
    overlap: float = 0.25,
    iou_threshold: float = 0.3,
    gsd: float | None = None,
) -> DetectResponse:
    """Detect and count tree crowns in an uploaded scene.

    ``gsd`` is the scene's metres per pixel. It is read from a GeoTIFF when
    omitted, and a fine-tuned model refuses a scene without it.
    """
    payload = await file.read()
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
        )
    return await run_in_threadpool(
        _run_detect_bytes,
        payload,
        tile_size=tile_size,
        overlap=overlap,
        iou_threshold=iou_threshold,
        gsd=gsd,
    )


@app.post(
    "/samples/{sample_id}/detect",
    response_model=DetectResponse,
    dependencies=[Depends(require_auth)],
)
async def detect_sample(
    sample_id: str,
    tile_size: int = 400,
    overlap: float = 0.25,
    iou_threshold: float = 0.3,
    gsd: float | None = None,
) -> DetectResponse:
    """Run detection directly on a bundled sample without re-uploading it."""
    try:
        meta, path = get_sample(sample_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    effective_gsd = gsd if gsd is not None else meta.get("gsd_m")
    payload = await run_in_threadpool(path.read_bytes)
    return await run_in_threadpool(
        _run_detect_bytes,
        payload,
        tile_size=tile_size,
        overlap=overlap,
        iou_threshold=iou_threshold,
        gsd=effective_gsd,
    )


def _render_preview_bytes(payload: bytes, filename: str) -> Response:
    try:
        scene = ingest_bytes(payload, source_id=filename)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    if max(scene.provenance.width, scene.provenance.height) > MAX_EDGE_PX:
        raise HTTPException(
            status_code=413,
            detail=f"image edge exceeds {MAX_EDGE_PX} px; tile it before upload",
        )

    buf = io.BytesIO()
    Image.fromarray(scene.image).save(buf, format="PNG", compress_level=6)
    headers = {
        "X-Image-Width": str(scene.provenance.width),
        "X-Image-Height": str(scene.provenance.height),
        "X-Source-Bands": str(scene.provenance.source_bands),
        "X-Source-Dtype": scene.provenance.source_dtype,
    }
    if scene.provenance.geo.crs:
        headers["X-Geo-CRS"] = scene.provenance.geo.crs
    if scene.provenance.geo.gsd is not None:
        headers["X-Geo-GSD"] = str(scene.provenance.geo.gsd)
    return Response(content=buf.getvalue(), media_type="image/png", headers=headers)


@app.post("/preview", dependencies=[Depends(require_auth)])
async def preview_image(file: UploadFile = File(...)) -> Response:
    """Normalise an uploaded image or GeoTIFF to 8-bit PNG for browser display."""
    payload = await file.read()
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
        )
    return await run_in_threadpool(
        _render_preview_bytes, payload, file.filename or "upload.img"
    )


@app.get("/samples", dependencies=[Depends(require_auth)])
def get_samples(area: str | None = None, purpose: str | None = None) -> dict[str, Any]:
    """List curated real imagery samples across study areas."""
    return {"samples": list_samples(area=area, purpose=purpose)}


@app.get("/samples/{sample_id}/image", dependencies=[Depends(require_auth)])
def get_sample_image(
    sample_id: str, preview: bool = False, thumb: bool = False
) -> Response:
    """Serve cached raw sample bytes, 8-bit PNG preview, or compact JPEG thumbnail."""
    try:
        meta, path = get_sample(sample_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    headers = {
        "X-Sample-Id": sample_id,
        "X-Sample-Area": str(meta.get("area", "")),
        "X-Sample-Licence": str(meta.get("licence", "")),
        "X-Sample-Filename": path.name,
        "Cache-Control": "private, max-age=3600",
    }
    if meta.get("gsd_m") is not None:
        headers["X-Sample-GSD"] = str(meta["gsd_m"])

    mode = "thumb" if thumb else ("preview" if preview else "raw")
    content, media_type = _cached_sample_render(str(path), path.stat().st_mtime_ns, mode)
    return Response(content=content, media_type=media_type, headers=headers)


def _record_ingested_scene(
    scene_obj,
    *,
    area_tag: str | None = None,
    run_detection: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prov = scene_obj.provenance
    normalised = prov.source_dtype != "uint8" or prov.source_bands != 3
    status = "normalised" if normalised else "accepted"
    manifest_rec: dict[str, Any] = prov.to_dict()
    if area_tag:
        manifest_rec["area"] = area_tag
    if run_detection:
        active = detector()
        det_res = run_pipeline(
            scene_obj.image,
            detector=active,
            gsd=prov.geo.gsd,
        )
        manifest_rec["detection"] = det_res.to_summary()

    row = {
        "file": prov.source_id,
        "format": Path(prov.source_id).suffix.lstrip(".").upper() or "IMG",
        "width": prov.width,
        "height": prov.height,
        "bands": prov.source_bands,
        "dtype": prov.source_dtype,
        "crs": prov.geo.crs,
        "bounds": list(prov.geo.bounds) if prov.geo.bounds else None,
        "gsd_m": prov.geo.gsd,
        "acquisition_date": prov.acquisition_date,
        "sha256": prov.sha256[:16],
        "status": status,
        "reason": None,
        "count": manifest_rec.get("detection", {}).get("count"),
    }
    return row, manifest_rec


def _run_batch_ingest(
    uploaded_payloads: list[tuple[str, bytes]] | None,
    *,
    area: str | None,
    include_edge_cases: bool,
    run_detection: bool,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    manifest_records: list[dict[str, Any]] = []

    if uploaded_payloads:
        for name, payload in uploaded_payloads:
            if len(payload) > MAX_UPLOAD_BYTES:
                rows.append(
                    {
                        "file": name,
                        "format": Path(name).suffix.lstrip(".").upper() or "FILE",
                        "bands": None,
                        "dtype": None,
                        "crs": None,
                        "gsd_m": None,
                        "status": "rejected",
                        "reason": f"exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
                    }
                )
                continue
            try:
                scene = ingest_bytes(payload, source_id=name)
            except ValueError as exc:
                rows.append(
                    {
                        "file": name,
                        "format": Path(name).suffix.lstrip(".").upper() or "FILE",
                        "bands": None,
                        "dtype": None,
                        "crs": None,
                        "gsd_m": None,
                        "status": "rejected",
                        "reason": str(exc),
                    }
                )
                continue
            max_edge = max(scene.provenance.width, scene.provenance.height)
            if max_edge > MAX_EDGE_PX:
                rows.append(
                    {
                        "file": name,
                        "format": Path(name).suffix.lstrip(".").upper() or "IMG",
                        "bands": scene.provenance.source_bands,
                        "dtype": scene.provenance.source_dtype,
                        "crs": scene.provenance.geo.crs,
                        "gsd_m": scene.provenance.geo.gsd,
                        "status": "rejected",
                        "reason": f"edge {max_edge} px exceeds {MAX_EDGE_PX}",
                    }
                )
                continue
            row, rec = _record_ingested_scene(scene, run_detection=run_detection)
            rows.append(row)
            manifest_records.append(rec)
    else:
        target_area = None if (not area or area == "all") else area
        batch_samples = list_samples(area=target_area, purpose="batch")
        for sample in batch_samples:
            meta, path = get_sample(sample["id"])
            scene = ingest_file(path, acquisition_date=meta.get("acquisition_date"))
            row, rec = _record_ingested_scene(
                scene,
                area_tag=meta.get("area"),
                run_detection=run_detection,
            )
            if row["gsd_m"] is None and meta.get("gsd_m") is not None:
                row["gsd_m"] = meta["gsd_m"]
                rec["geo"]["gsd"] = meta["gsd_m"]
            if row["crs"] is None and meta.get("crs"):
                row["crs"] = meta["crs"]
                rec["geo"]["crs"] = meta["crs"]
            rows.append(row)
            manifest_records.append(rec)

        if include_edge_cases:
            try:
                ingest_bytes(
                    b"not-a-valid-tiff-payload", source_id="corrupt_tile_test.tif"
                )
            except ValueError as exc:
                rows.append(
                    {
                        "file": "corrupt_tile_test.tif",
                        "format": "TIF",
                        "bands": None,
                        "dtype": None,
                        "crs": None,
                        "gsd_m": None,
                        "status": "rejected",
                        "reason": str(exc),
                    }
                )

    accepted = sum(1 for r in rows if r["status"] in {"accepted", "normalised"})
    normalised = sum(1 for r in rows if r["status"] == "normalised")
    rejected = sum(1 for r in rows if r["status"] == "rejected")
    manifest_jsonl = "\n".join(json.dumps(rec) for rec in manifest_records)

    return {
        "summary": {
            "total": len(rows),
            "accepted": accepted,
            "normalised": normalised,
            "rejected": rejected,
        },
        "items": rows,
        "manifest_jsonl": manifest_jsonl,
    }


@app.post("/batch/ingest", dependencies=[Depends(require_auth)])
async def batch_ingest(
    files: list[UploadFile] | None = File(default=None),
    area: str | None = None,
    include_edge_cases: bool = False,
    run_detection: bool = False,
) -> dict[str, Any]:
    """Run real M0 batch ingestion (FR35-FR38) over uploads or curated area samples."""
    uploaded_payloads: list[tuple[str, bytes]] | None = None
    if files:
        uploaded_payloads = [
            (upload.filename or "unnamed", await upload.read()) for upload in files
        ]
    return await run_in_threadpool(
        _run_batch_ingest,
        uploaded_payloads,
        area=area,
        include_edge_cases=include_edge_cases,
        run_detection=run_detection,
    )


@app.get("/coverage", dependencies=[Depends(require_auth)])
def coverage() -> dict[str, Any]:
    """Return real area coverage, Sentinel-2 cell totals, and FYP-2 gap inventory."""
    return load_coverage_summary()


@app.get("/lab/summary", dependencies=[Depends(require_auth)])
def lab_summary() -> dict[str, Any]:
    """Return real evaluation metrics from committed NEON and Pakistan hill CSVs."""
    return load_lab_summary()


@app.get("/lab/patches/{patch_id}", dependencies=[Depends(require_auth)])
def lab_patch(patch_id: str) -> dict[str, Any]:
    """Return real patch metadata, human hand labels, and model proposals (m1-m8)."""
    try:
        payload, _ = load_lab_patch(patch_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return payload


@app.get("/lab/patches/{patch_id}/image", dependencies=[Depends(require_auth)])
def lab_patch_image(patch_id: str) -> Response:
    """Serve the real 786x786 image for Pakistan hill patch m1-m8."""
    try:
        _, path = load_lab_patch(patch_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    content, media_type = _cached_sample_render(str(path), path.stat().st_mtime_ns, "raw")
    return Response(
        content=content,
        media_type=media_type,
        headers={"Cache-Control": "private, max-age=3600"},
    )
