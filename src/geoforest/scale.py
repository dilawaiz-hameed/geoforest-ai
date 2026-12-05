"""Bring a scene to the resolution a detector was trained on.

A model fine-tuned on one ground sample distance (metres per pixel) gives
meaningless counts on another, so the scene is resampled before tiling and
the boxes are mapped back afterwards.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

__all__ = ["MAX_GSD", "to_detector_scale"]

MAX_GSD = 1.0
"""Coarser than this, individual crowns are not countable."""

_SAME = 0.05


def to_detector_scale(
    scene: np.ndarray, gsd: float, grid_gsd: float, detail_gsd: float
) -> np.ndarray:
    """Resample an RGB scene from ``gsd`` onto the detector's ``grid_gsd``.

    Imagery sharper than the grid is first reduced to ``detail_gsd`` and then
    resampled onto the grid, which is how the training data was made. Imagery
    already on the grid (within 5%) is returned unchanged.

    Raises:
        ValueError: If ``gsd`` is not positive or coarser than :data:`MAX_GSD`.
    """
    if not 0 < gsd <= MAX_GSD:
        raise ValueError(f"gsd must be in (0, {MAX_GSD}] metres per pixel, got {gsd}")
    if abs(gsd - grid_gsd) <= _SAME * grid_gsd:
        return scene

    height, width = scene.shape[:2]

    def size(metres_per_px: float) -> tuple[int, int]:
        return (
            max(1, round(width * gsd / metres_per_px)),
            max(1, round(height * gsd / metres_per_px)),
        )

    image = Image.fromarray(scene)
    if gsd < grid_gsd:
        image = image.resize(size(detail_gsd), Image.Resampling.LANCZOS)
    return np.asarray(image.resize(size(grid_gsd), Image.Resampling.BICUBIC))
