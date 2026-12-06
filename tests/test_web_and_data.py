"""Tests for the Spatial Glass web UI, real sample catalog, coverage, lab, and M0 batch API."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api.main as api_module
from geoforest.catalog import (
    get_sample,
    list_samples,
    load_coverage_summary,
    load_lab_patch,
    load_lab_summary,
)
from geoforest.detector import StubDetector
from geoforest.ingestion import ingest_bytes


@pytest.fixture
def client(monkeypatch) -> TestClient:
    monkeypatch.delenv("GEOFOREST_AUTH_USERS", raising=False)
    monkeypatch.delenv("GEOFOREST_API_KEY", raising=False)
    monkeypatch.setattr(api_module, "_detector", StubDetector(boxes_per_tile=3))
    return TestClient(api_module.app)


@pytest.fixture
def authed_client(monkeypatch) -> TestClient:
    monkeypatch.setenv("GEOFOREST_AUTH_USERS", "panel:secret123")
    monkeypatch.setenv("GEOFOREST_SESSION_SECRET", "test-secret-for-spatial-glass")
    monkeypatch.setattr(api_module, "_detector", StubDetector(boxes_per_tile=3))
    return TestClient(api_module.app)


def _png_bytes(width: int = 80, height: int = 60) -> bytes:
    buf = io.BytesIO()
    arr = np.full((height, width, 3), 120, dtype=np.uint8)
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class TestCatalogModule:
    def test_list_samples_covers_all_three_active_areas(self) -> None:
        all_samples = list_samples()
        areas = {s["area"] for s in all_samples}
        assert {"indus-hills", "swat", "neon"} <= areas
        assert len(list_samples(area="swat")) >= 4
        assert len(list_samples(purpose="batch")) >= 4
        assert list_samples(samples_dir=Path("/nonexistent-dir-xyz")) == []

    def test_get_sample_returns_real_file_and_rejects_unknown(self) -> None:
        meta, path = get_sample("neon_abby_063")
        assert meta["area"] == "neon"
        assert path.is_file()
        assert path.suffix == ".tif"

        with pytest.raises(KeyError):
            get_sample("does_not_exist")

    def test_get_sample_missing_file_on_disk(self, tmp_path: Path) -> None:
        (tmp_path / "catalog.json").write_text(
            json.dumps([{"id": "ghost", "filename": "missing.png"}]),
            encoding="utf-8",
        )
        with pytest.raises(FileNotFoundError):
            get_sample("ghost", samples_dir=tmp_path)

    def test_coverage_summary_matches_label_transfer_totals(self) -> None:
        cov = load_coverage_summary()
        assert cov["totals"]["cells"] == 149892
        assert cov["totals"]["blocks"] == 60
        area_ids = {a["id"] for a in cov["areas"]}
        assert {"indus-hills", "swat", "dir", "galiyat-margalla", "neon"} == area_ids
        dir_area = next(a for a in cov["areas"] if a["id"] == "dir")
        assert dir_area["cells"] == 0
        assert dir_area["status"] == "planned_fyp2"

    def test_lab_summary_and_patches_load_real_csv_data(self) -> None:
        summary = load_lab_summary()
        assert summary["neon"]["plots"] == 38
        assert summary["neon"]["ft_037_f1"] == pytest.approx(0.68, abs=0.01)
        assert summary["neon"]["ft_037_iou04_f1"] == pytest.approx(0.67, abs=0.02)
        assert summary["patches_available"] == [f"m{i}" for i in range(1, 9)]

        patch, path = load_lab_patch("m1")
        assert path.is_file()
        assert patch["width"] == 786
        assert len(patch["human_marks"]["abeer"]) == 17
        assert len(patch["human_marks"]["nashwa"]) == 19
        assert len(patch["proposals"]["deepforest"]) > 0

        with pytest.raises(KeyError):
            load_lab_patch("m99")

    def test_lab_patch_missing_image_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_lab_patch("m1", samples_dir=tmp_path)

    def test_ingest_bytes_round_trip(self) -> None:
        scene = ingest_bytes(_png_bytes(64, 48), source_id="mem_2022-09-14.png")
        assert scene.image.shape == (48, 64, 3)
        assert scene.provenance.acquisition_date == "2022-09-14"


class TestWebAndDataEndpoints:
    def test_root_serves_spatial_glass_html_and_legacy_health(
        self, client: TestClient
    ) -> None:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "GeoForest AI" in resp.text
        assert "/static/app.js" in resp.text

        st = client.get("/_stcore/health")
        assert st.status_code == 200
        assert st.text == "ok"

        fav = client.get("/favicon.ico")
        assert fav.status_code == 200
        assert "svg" in fav.headers["content-type"]
        assert "max-age=" in fav.headers.get("cache-control", "")

        css = client.get("/static/styles.css")
        assert css.status_code == 200
        assert "max-age=" in css.headers.get("cache-control", "")

    def test_samples_endpoints_and_geotiff_preview(self, client: TestClient) -> None:
        listing = client.get("/samples")
        assert listing.status_code == 200
        samples = listing.json()["samples"]
        assert len(samples) >= 10

        raw = client.get("/samples/neon_abby_063/image")
        assert raw.status_code == 200
        assert raw.headers["x-sample-area"] == "neon"

        preview = client.get("/samples/neon_abby_063/image?preview=true")
        assert preview.status_code == 200
        assert preview.headers["content-type"] == "image/png"
        assert "max-age=" in preview.headers.get("cache-control", "")
        im = Image.open(io.BytesIO(preview.content))
        assert im.size == (400, 400)

        thumb = client.get("/samples/indus_hill_scene/image?thumb=true")
        assert thumb.status_code == 200
        assert thumb.headers["content-type"] == "image/jpeg"
        th_img = Image.open(io.BytesIO(thumb.content))
        assert max(th_img.size) <= 360

        det = client.post("/samples/neon_abby_063/detect?tile_size=256&overlap=0.2")
        assert det.status_code == 200
        det_body = det.json()
        assert det_body["count"] + det_body["duplicates_removed"] == det_body["raw_count"]
        assert client.post("/samples/nope/detect").status_code == 404

        assert client.get("/samples/nope/image").status_code == 404

    def test_preview_endpoint_extracts_geotiff_headers_and_rejects_bad_input(
        self, client: TestClient
    ) -> None:
        _, tif_path = get_sample("neon_abby_063")
        resp = client.post(
            "/preview",
            files={"file": (tif_path.name, tif_path.read_bytes(), "image/tiff")},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/png"
        assert resp.headers["x-geo-crs"] == "EPSG:32610"
        assert float(resp.headers["x-geo-gsd"]) == pytest.approx(0.1)

        bad = client.post(
            "/preview",
            files={"file": ("bad.txt", b"not-an-image", "text/plain")},
        )
        assert bad.status_code == 415

    def test_batch_ingest_curated_pack_and_uploaded_files(
        self, client: TestClient
    ) -> None:
        pack = client.post(
            "/batch/ingest?area=neon&include_edge_cases=true&run_detection=true"
        )
        assert pack.status_code == 200
        body = pack.json()
        assert body["summary"]["accepted"] >= 3
        assert body["summary"]["normalised"] >= 1
        assert body["summary"]["rejected"] == 1
        lines = [json.loads(line) for line in body["manifest_jsonl"].splitlines() if line]
        assert len(lines) == body["summary"]["accepted"]
        assert all("sha256" in rec and "detection" in rec for rec in lines)

        upload = client.post(
            "/batch/ingest",
            files=[
                ("files", ("good_2022-09-14.png", _png_bytes(), "image/png")),
                ("files", ("broken.tif", b"corrupt-bytes", "image/tiff")),
            ],
        )
        assert upload.status_code == 200
        up_body = upload.json()
        assert up_body["summary"]["accepted"] == 1
        assert up_body["summary"]["rejected"] == 1

    def test_coverage_and_lab_endpoints(self, client: TestClient) -> None:
        cov = client.get("/coverage")
        assert cov.status_code == 200
        assert cov.json()["totals"]["cells"] == 149892

        lab = client.get("/lab/summary")
        assert lab.status_code == 200
        assert lab.json()["neon"]["plots"] == 38

        patch = client.get("/lab/patches/m1")
        assert patch.status_code == 200
        assert patch.json()["patch_id"] == "m1"

        patch_img = client.get("/lab/patches/m1/image")
        assert patch_img.status_code == 200
        assert patch_img.headers["content-type"] == "image/jpeg"

        assert client.get("/lab/patches/m99").status_code == 404
        assert client.get("/lab/patches/m99/image").status_code == 404

    def test_new_data_endpoints_enforce_auth_when_enabled(
        self, authed_client: TestClient
    ) -> None:
        # Public HTML shell and health remain accessible so the UI can show the sign-in gate
        assert authed_client.get("/").status_code == 200
        assert authed_client.get("/health").json()["auth_required"] is True

        for path in ("/samples", "/coverage", "/lab/summary", "/lab/patches/m1"):
            assert authed_client.get(path).status_code == 401
        assert authed_client.post("/batch/ingest?area=neon").status_code == 401
        assert authed_client.post("/samples/neon_abby_063/detect").status_code == 401

        login = authed_client.post(
            "/auth/login", json={"username": "panel", "password": "secret123"}
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['token']}"}
        assert authed_client.get("/samples", headers=headers).status_code == 200
        assert authed_client.get("/coverage", headers=headers).status_code == 200
        assert authed_client.get("/lab/summary", headers=headers).status_code == 200

    def test_web_js_dom_ids_and_helpers_consistent(self) -> None:
        import re
        from pathlib import Path

        web_dir = Path(__file__).resolve().parents[1] / "app" / "web"
        html = (web_dir / "index.html").read_text(encoding="utf-8")
        js = (web_dir / "app.js").read_text(encoding="utf-8")

        html_ids = set(re.findall(r'id="([^"]+)"', html))
        js_ids = set(re.findall(r'\$\("#([A-Za-z0-9_-]+)"\)', js))
        assert js_ids - html_ids == set()
        assert "function resetDetectionOutputs()" in js
