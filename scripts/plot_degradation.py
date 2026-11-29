#!/usr/bin/env python3
"""Plot what resolution does to crown detection.

Two panels over the same axis, because the table tells two stories and they
only make sense together. The top panel shows performance collapsing. The
bottom shows why: box width stops tracking crown width, so beyond roughly
0.2 m the model is no longer detecting individual crowns at all.

Reads the CSV written by resolution_degradation.py.

    python scripts/plot_degradation.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

GREEN = "#2F6B4F"
ORANGE = "#C0561F"
GREY = "#56655C"
SWAT_GSD = 0.56


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=Path, default=Path("outputs/degradation/degradation.csv")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/degradation/degradation.png")
    )
    args = parser.parse_args()

    if not args.csv.exists():
        print(f"Error: {args.csv} not found. Run resolution_degradation.py first.")
        return 2

    data = pd.read_csv(args.csv)

    figure, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(7.5, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1], "hspace": 0.12},
    )

    top.plot(data.gsd_m, data.recall, "o-", color=GREEN, lw=2, label="Recall")
    top.plot(data.gsd_m, data.precision, "s--", color=GREY, lw=1.5, label="Precision")
    top.set_ylabel("Score")
    top.set_ylim(0, 1)
    top.set_title(
        "Crown detection against ground sample distance",
        fontsize=13,
        fontweight="bold",
        loc="left",
    )
    top.legend(frameon=False, loc="upper right")

    bottom.plot(
        data.gsd_m,
        data.effective_crown_px,
        "o-",
        color=GREEN,
        lw=2,
        label="Annotated crown width",
    )
    bottom.plot(
        data.gsd_m,
        data.mean_box_px,
        "s-",
        color=ORANGE,
        lw=2,
        label="Predicted box width",
    )
    bottom.set_ylabel("Width (pixels)")
    bottom.set_xlabel("Ground sample distance (m per pixel)")
    bottom.legend(frameon=False, loc="lower left")

    for axis in (top, bottom):
        axis.axvline(SWAT_GSD, color=ORANGE, ls=":", lw=1.5)
        axis.grid(alpha=0.25, lw=0.6)
        axis.spines[["top", "right"]].set_visible(False)

    top.annotate(
        "Maxar over Swat\n0.56 m",
        xy=(SWAT_GSD, 0.95),
        xytext=(SWAT_GSD + 0.04, 0.9),
        color=ORANGE,
        fontsize=9,
        fontweight="bold",
    )
    bottom.annotate(
        "boxes stop tracking crowns:\nthe model is finding clumps",
        xy=(0.80, 24.4),
        xytext=(0.30, 32),
        color=ORANGE,
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.2},
    )

    figure.savefig(args.out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
