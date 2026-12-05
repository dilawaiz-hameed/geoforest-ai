"""Resolution handling for a detector trained at one scale.

No torch: a fake detector stands in for the fine-tuned model.
"""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, TiffImagePlugin

import api.main
from geoforest.detector import DeepForestDetector, get_detector
from geoforest.pipeline import run_pipeline
from geoforest.scale import to_detector_scale


class WindowedDetector:
    """One box at a fixed place in each tile, recording the tiles it saw."""

    name = "windowed"
    is_real_model = True
    tile_size = 131
    input_gsd = 0.305
    detail_gsd = 0.37

    def __init__(self):
        self.shapes = []

    def predict(self, tile):
        self.shapes.append(tile.shape[:2])
        return np.array([[10.0, 10.0, 30.0, 30.0, 0.9]])


def plot(size=400):
    return np.zeros((size, size, 3), dtype=np.uint8)


class TestToDetectorScale:
    def test_sharp_plot_matches_the_training_grid(self):
        """A 40 m NEON plot (400 px at 0.1 m) becomes 131 px, as in training."""
        assert to_detector_scale(plot(), 0.1, 0.305, 0.37).shape == (131, 131, 3)

    def test_scene_already_on_the_grid_is_untouched(self):
        scene = plot(200)
        assert to_detector_scale(scene, 0.31, 0.305, 0.37) is scene

    def test_coarser_scene_is_enlarged(self):
        assert to_detector_scale(plot(100), 0.61, 0.305, 0.37).shape == (200, 200, 3)

    @pytest.mark.parametrize("gsd", [0, -0.1, 10.0])
    def test_unusable_resolution_is_refused(self, gsd):
        with pytest.raises(ValueError, match="gsd"):
            to_detector_scale(plot(), gsd, 0.305, 0.37)


class TestWindowedPipeline:
    def test_detector_fixes_the_tile_size(self):
        detector = WindowedDetector()
        result = run_pipeline(plot(), detector=detector, tile_size=400, gsd=0.1)
        assert result.tile_size == 131
        assert detector.shapes == [(131, 131)]
        assert result.input_gsd == 0.1

    def test_boxes_come_back_in_input_pixels(self):
        result = run_pipeline(plot(), detector=WindowedDetector(), gsd=0.1)
        factor = 400 / 131
        np.testing.assert_allclose(
            result.detections[0], [10 * factor] * 2 + [30 * factor] * 2 + [0.9]
        )
        assert (result.scene_width, result.scene_height) == (400, 400)

    def test_counts_reconcile_across_windows(self):
        result = run_pipeline(plot(1200), detector=WindowedDetector(), gsd=0.1)
        assert result.tile_count > 1
        assert result.count + result.duplicates_removed == result.raw_count

    def test_missing_resolution_is_refused(self):
        with pytest.raises(ValueError, match="resolution"):
            run_pipeline(plot(), detector=WindowedDetector())


class TestFineTunedSelection:
    def test_weights_rename_the_model_and_set_its_conditions(self):
        detector = DeepForestDetector(weights="best.pt")
        assert detector.name == "deepforest-finetuned"
        assert (detector.tile_size, detector.input_gsd) == (131, 0.305)
        assert detector.score_threshold == 0.1

    def test_released_model_is_unchanged(self):
        detector = DeepForestDetector()
        assert detector.name == "deepforest"
        assert detector.score_threshold == 0.2
        assert not hasattr(detector, "tile_size")

    def test_environment_selects_the_weights(self, monkeypatch):
        monkeypatch.setenv("GEOFOREST_WEIGHTS", "best.pt")
        monkeypatch.setattr(DeepForestDetector, "_load", lambda self: object())
        assert get_detector("deepforest").name == "deepforest-finetuned"

    def test_unloadable_weights_give_the_stub_not_the_released_model(self, monkeypatch):
        def missing(self):
            raise FileNotFoundError(self.weights)

        monkeypatch.setenv("GEOFOREST_WEIGHTS", "nowhere.pt")
        monkeypatch.setattr(DeepForestDetector, "_load", missing)
        assert get_detector("deepforest").name == "stub"


class TestApiResolution:
    @pytest.fixture
    def client(self, monkeypatch):
        monkeypatch.setattr(api.main, "_detector", WindowedDetector())
        return TestClient(api.main.app)

    def post(self, client, payload, name, **params):
        return client.post(
            "/detect", params=params, files={"file": (name, payload, "image/tiff")}
        )

    def tiff(self, pixel_scale=None):
        tags = TiffImagePlugin.ImageFileDirectory_v2()
        if pixel_scale:
            tags[33550] = (pixel_scale, pixel_scale, 0.0)
            tags.tagtype[33550] = 12  # DOUBLE
        buffer = io.BytesIO()
        Image.fromarray(plot()).save(buffer, format="TIFF", tiffinfo=tags)
        return buffer.getvalue()

    def test_health_says_what_the_model_needs(self, client):
        body = client.get("/health").json()
        assert body["needs_gsd"] is True
        assert body["fixed_tile_size"] == 131

    def test_geotiff_resolution_is_used(self, client):
        response = self.post(client, self.tiff(0.1), "plot.tif")
        assert response.status_code == 200
        assert response.json()["input_gsd"] == pytest.approx(0.1)

    def test_stated_resolution_wins(self, client):
        response = self.post(client, self.tiff(0.1), "plot.tif", gsd=0.305)
        assert response.json()["input_gsd"] == 0.305

    def test_unknown_resolution_is_refused(self, client):
        response = self.post(client, self.tiff(), "plot.tif")
        assert response.status_code == 422
        assert "resolution" in response.json()["detail"]
