"""FastAPI service exposing the core detection and counting module."""

from __future__ import annotations

import io
import logging
import os

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from geoforest import __version__
from geoforest.auth import (
    auth_enabled,
    issue_token,
    verify_credentials,
    verify_request_auth,
)
from geoforest.detector import get_detector
from geoforest.pipeline import run_pipeline

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_EDGE_PX = 4096
GEOTIFF_PIXEL_SCALE_TAG = 33550

app = FastAPI(
    title="GeoForest AI",
    version=__version__,
    summary="Individual tree detection and counting from satellite imagery.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_detector = None


def detector():
    """Load the detector once, on first request rather than at import."""
    global _detector
    if _detector is None:
        _detector = get_detector()
        logger.info("detector ready: %s", _detector.name)
    return _detector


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
