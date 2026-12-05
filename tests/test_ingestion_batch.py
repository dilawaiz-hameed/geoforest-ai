"""Tests for Module M0 batch ingestion, normalisation, GeoTIFF metadata, and provenance."""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from geoforest.detector import StubDetector
from geoforest.ingestion import (
    GeoMetadata,
    extract_geotiff_metadata,
    infer_acquisition_date,
    ingest_directory,
    ingest_file,
    ingest_url,
    normalise_to_rgb,
    run_batch_ingestion,
)


def _geotiff_bytes(
    width: int = 80,
    height: int = 60,
    *,
    scale: tuple[float, float, float] = (0.5, 0.5, 0.0),
    tiepoint: tuple[float, ...] = (0.0, 0.0, 0.0, 340000.0, 3920000.0, 0.0),
    epsg: int = 32643,
    projected: bool = True,
    dt: str | None = None,
) -> bytes:
    """Write an in-memory RGB GeoTIFF with standard TIFF geo tags."""
    img = Image.fromarray(np.full((height, width, 3), 120, dtype=np.uint8))
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[33550] = scale
    ifd[33922] = tiepoint
    key_id = 3072 if projected else 2048
    ifd[34735] = (1, 1, 0, 1, key_id, 0, 1, epsg)
    if dt is not None:
        ifd[306] = dt
    buf = io.BytesIO()
    img.save(buf, format="TIFF", tiffinfo=ifd)
    return buf.getvalue()


class TestNormaliseToRgb:
    """FR35: normalise bit depth and channel layout to 8-bit RGB."""

    def test_uint8_rgb_passthrough(self):
        arr = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        out = normalise_to_rgb(arr)
        assert out.dtype == np.uint8
        assert out.shape == (3, 4, 3)
        np.testing.assert_array_equal(out, arr)

    def test_greyscale_2d_and_single_channel(self):
        grey = np.full((10, 12), 80, dtype=np.uint8)
        out2d = normalise_to_rgb(grey)
        out3d = normalise_to_rgb(grey[:, :, None])
        assert out2d.shape == (10, 12, 3)
        np.testing.assert_array_equal(out2d, out3d)

    def test_multiband_and_custom_band_order(self):
        # 6-band Pléiades-like array, channels-first and channels-last
        six = np.zeros((8, 9, 6), dtype=np.uint8)
        six[:, :, 3] = 200  # NIR
        six[:, :, 2] = 100
        six[:, :, 1] = 50
        out = normalise_to_rgb(six, band_order=(3, 2, 1))
        assert out.shape == (8, 9, 3)
        assert tuple(out[0, 0]) == (200, 100, 50)

        chw = np.moveaxis(six, -1, 0)
        out_chw = normalise_to_rgb(chw, band_order=(3, 2, 1), channels_first=True)
        np.testing.assert_array_equal(out, out_chw)

    def test_uint16_scales_to_uint8(self):
        arr = np.array([[[0, 32768, 65535]]], dtype=np.uint16)
        out = normalise_to_rgb(arr)
        assert out.dtype == np.uint8
        assert out[0, 0, 0] == 0
        assert out[0, 0, 2] == 255
        assert 126 <= out[0, 0, 1] <= 129

    def test_uint16_already_in_byte_range_and_constant(self):
        small = np.array([[[10, 20, 30]]], dtype=np.uint16)
        np.testing.assert_array_equal(normalise_to_rgb(small), small.astype(np.uint8))

        const = np.full((4, 4, 3), 5000, dtype=np.uint16)
        np.testing.assert_array_equal(
            normalise_to_rgb(const), np.zeros((4, 4, 3), np.uint8)
        )

    def test_float_unit_range_arbitrary_range_and_nan(self):
        unit = np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32)
        out_unit = normalise_to_rgb(unit)
        assert tuple(out_unit[0, 0]) == (0, 128, 255)

        wide = np.array([[[10.0, 20.0, 30.0]]], dtype=np.float32)
        out_wide = normalise_to_rgb(wide)
        assert tuple(out_wide[0, 0]) == (0, 128, 255)

        const = np.full((2, 2, 3), 5.0, dtype=np.float32)
        np.testing.assert_array_equal(
            normalise_to_rgb(const), np.zeros((2, 2, 3), np.uint8)
        )

        all_nan = np.full((2, 2, 3), np.nan, dtype=np.float32)
        np.testing.assert_array_equal(
            normalise_to_rgb(all_nan), np.zeros((2, 2, 3), np.uint8)
        )

    @pytest.mark.parametrize(
        "bad,kwargs",
        [
            (np.zeros((10,), dtype=np.uint8), {}),
            (np.zeros((0, 10, 3), dtype=np.uint8), {}),
            (np.zeros((4, 4, 2), dtype=np.uint8), {}),
            (np.zeros((4, 4, 3), dtype=np.uint8), {"band_order": (0, 1, 5)}),
        ],
    )
    def test_rejects_invalid_inputs(self, bad, kwargs):
        with pytest.raises(ValueError):
            normalise_to_rgb(bad, **kwargs)


class TestGeoMetadataAndDates:
    """FR37 & FR38: GeoTIFF CRS/bounds/GSD extraction and acquisition date inference."""

    def test_projected_geotiff_metadata(self):
        img = Image.open(
            io.BytesIO(_geotiff_bytes(80, 60, scale=(0.5, 0.5, 0.0), epsg=32643))
        )
        meta = extract_geotiff_metadata(img)
        assert meta.crs == "EPSG:32643"
        assert meta.gsd == pytest.approx(0.5)
        assert meta.bounds == pytest.approx((340000.0, 3919970.0, 340040.0, 3920000.0))
        assert meta.to_dict()["crs"] == "EPSG:32643"

    def test_geographic_geotiff_ignores_degree_gsd(self):
        raw = _geotiff_bytes(
            20,
            10,
            scale=(0.0001, 0.0001, 0.0),
            tiepoint=(0.0, 0.0, 0.0, 72.3, 35.0, 0.0),
            epsg=4326,
            projected=False,
        )
        meta = extract_geotiff_metadata(Image.open(io.BytesIO(raw)))
        assert meta.crs == "EPSG:4326"
        assert meta.gsd is None
        assert meta.bounds is not None

    def test_plain_png_has_empty_geometadata(self):
        buf = io.BytesIO()
        Image.new("RGB", (16, 16)).save(buf, format="PNG")
        meta = extract_geotiff_metadata(Image.open(io.BytesIO(buf.getvalue())))
        assert meta == GeoMetadata()

    def test_infer_acquisition_date_variants(self):
        assert infer_acquisition_date("031133231110_2020-06-17.tif") == "2020-06-17"
        assert infer_acquisition_date("tile_20220914_swat.tif") == "2022-09-14"
        assert infer_acquisition_date("ABBY_063_2019.tif") == "2019"
        assert (
            infer_acquisition_date("scene.tif", {306: "2021:05:11 10:20:00"})
            == "2021-05-11"
        )
        assert infer_acquisition_date("plain_scene.png") is None


class TestDirectoryAndUrlIngestion:
    """FR36, FR38, SC8: directory + remote URL ingestion with provenance manifest."""

    def test_ingest_directory_and_file(self, tmp_path: Path):
        (tmp_path / "notes.txt").write_text("ignore me")
        (tmp_path / "031133231110_2020-06-17.tif").write_bytes(_geotiff_bytes(64, 64))
        sub = tmp_path / "nested"
        sub.mkdir()
        Image.new("L", (40, 30), color=90).save(sub / "swat_2022-09-14.png")

        flat = ingest_directory(tmp_path, recursive=False)
        assert [s.provenance.source_id for s in flat] == ["031133231110_2020-06-17.tif"]
        assert flat[0].provenance.acquisition_date == "2020-06-17"
        assert flat[0].provenance.geo.crs == "EPSG:32643"
        assert flat[0].provenance.ingested_at.endswith("Z")

        deep = ingest_directory(tmp_path, recursive=True)
        assert len(deep) == 2
        assert deep[1].image.shape == (30, 40, 3)

    def test_missing_file_or_dir_and_bad_image_raise(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            ingest_file(tmp_path / "missing.tif")
        with pytest.raises(NotADirectoryError):
            ingest_directory(tmp_path / "missing_dir")
        bad = tmp_path / "corrupt.png"
        bad.write_bytes(b"not an image")
        with pytest.raises(ValueError, match="readable image"):
            ingest_file(bad)

    def test_ingest_url_success_and_guards(self, monkeypatch):
        payload = _geotiff_bytes(50, 40, dt="2023:08:01 09:00:00")

        class _FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        monkeypatch.setattr(
            urllib.request, "urlopen", lambda req, timeout=30.0: _FakeResponse(payload)
        )

        scene = ingest_url("https://example.org/tiles/swat_tile.tif")
        assert scene.provenance.source_id == "swat_tile.tif"
        assert scene.provenance.source_uri == "https://example.org/tiles/swat_tile.tif"
        assert scene.provenance.acquisition_date == "2023-08-01"
        assert scene.provenance.geo.crs == "EPSG:32643"

        with pytest.raises(ValueError, match="byte limit"):
            ingest_url("https://example.org/tiles/swat_tile.tif", max_bytes=10)

        with pytest.raises(ValueError, match="unsupported remote tile URL"):
            ingest_url("file:///etc/passwd")

    def test_run_batch_ingestion_writes_provenance_manifest(
        self, tmp_path: Path, monkeypatch
    ):
        tile_dir = tmp_path / "tiles"
        tile_dir.mkdir()
        (tile_dir / "tile_2020-06-17.tif").write_bytes(_geotiff_bytes(120, 100))
        single = tmp_path / "extra_2022-09-14.png"
        Image.new("RGB", (100, 90), color=(40, 90, 40)).save(single)
        remote_bytes = _geotiff_bytes(90, 80)

        class _FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda req, timeout=30.0: _FakeResponse(remote_bytes),
        )

        manifest = tmp_path / "out" / "provenance.jsonl"
        records = run_batch_ingestion(
            [tile_dir, single, "https://example.org/maxar/031133231110_2020-06-17.tif"],
            detector=StubDetector(),
            manifest_path=manifest,
        )

        assert len(records) == 3
        lines = manifest.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 3
        for raw_line in lines:
            rec = json.loads(raw_line)
            prov = rec["provenance"]
            summ = rec["summary"]
            assert prov["source_id"]
            assert prov["source_uri"]
            assert prov["ingested_at"].endswith("Z")
            assert len(prov["sha256"]) == 64
            assert summ["count"] + summ["duplicates_removed"] == summ["raw_count"]
            assert summ["is_real_model"] is False
