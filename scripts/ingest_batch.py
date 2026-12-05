"""Non-interactive batch ingestion CLI over directories, files, and URLs (M0 / SC8).

python scripts/ingest_batch.py --input data/tiles --out outputs/provenance.jsonl
python scripts/ingest_batch.py --input https://example.org/tile.tif --out out.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geoforest.detector import get_detector
from geoforest.ingestion import run_batch_ingestion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="local directories, image files, or http(s) tile URLs",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/provenance.jsonl"),
        help="path for JSONL provenance and count manifest",
    )
    parser.add_argument("--recursive", action="store_true", help="recurse into folders")
    parser.add_argument("--tile-size", type=int, default=400)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    parser.add_argument("--gsd", type=float, default=None, help="override metres per px")
    args = parser.parse_args()

    detector = get_detector()
    records = run_batch_ingestion(
        args.input,
        detector=detector,
        tile_size=args.tile_size,
        overlap=args.overlap,
        iou_threshold=args.iou_threshold,
        gsd=args.gsd,
        recursive=args.recursive,
        manifest_path=args.out,
    )
    total_trees = sum(r["summary"]["count"] for r in records)
    print(
        f"Ingested {len(records)} scene(s) with {detector.name} "
        f"(real={detector.is_real_model}); total trees={total_trees}; "
        f"manifest -> {args.out}"
    )


if __name__ == "__main__":
    main()
