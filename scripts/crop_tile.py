#!/usr/bin/env python3
"""Cut a workable window out of a Maxar GeoTIFF.

A Maxar analysis-ready tile is around 17,000 pixels square. It will not open
in an image viewer, will not upload, and will not fit in memory. Most of a
flood-response tile is river, bare ground and rooftops, so the window has to
be chosen rather than guessed.

Two modes:

    # look at the whole tile, downsampled, and pick a spot
    python scripts/crop_tile.py TILE.tif overview.png --overview

    # cut the window you picked
    python scripts/crop_tile.py TILE.tif swat_crop.png --x 6000 --y 6000
"""

from __future__ import annotations

import argparse

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tif", help="source GeoTIFF")
    parser.add_argument("out", help="PNG to write")
    parser.add_argument(
        "--overview",
        action="store_true",
        help="write a downsampled view of the whole tile instead",
    )
    parser.add_argument("--x", type=int, default=6000, help="window left edge, px")
    parser.add_argument("--y", type=int, default=6000, help="window top edge, px")
    parser.add_argument("--size", type=int, default=2000, help="window side, px")
    args = parser.parse_args()

    with rasterio.open(args.tif) as src:
        print(f"tile is {src.width} x {src.height} px")

        if args.overview:
            width = 1200
            height = round(width * src.height / src.width)
            bands = src.read([1, 2, 3], out_shape=(3, height, width))
            scale = src.width / width
            print(
                f"overview {width} x {height}; "
                f"multiply overview coordinates by {scale:.1f} for --x and --y"
            )
        else:
            if args.x + args.size > src.width or args.y + args.size > src.height:
                print("Error: window falls outside the tile.")
                return 2
            bands = src.read(
                [1, 2, 3], window=Window(args.x, args.y, args.size, args.size)
            )

    array = np.transpose(bands, (1, 2, 0)).astype("uint8")
    if array.max() == 0:
        print("Warning: the window is entirely black - nodata. Pick another spot.")

    Image.fromarray(array).save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
