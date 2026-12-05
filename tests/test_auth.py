"""Unit and API tests for login-only authentication and build metadata."""

from __future__ import annotations

import hashlib
import hmac
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app
from geoforest import auth


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture(autouse=True)
def clean_auth_env(monkeypatch):
    for var in (
        "GEOFOREST_AUTH_USERS",
        "GEOFOREST_API_KEY",
        "GEOFOREST_SESSION_SECRET",
        "GEOFOREST_BUILD_SHA",
    ):
        monkeypatch.delenv(var, raising=False)


def png_bytes(width=320, height=240, seed=3):
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


class TestAuthHelpers:
    def test_open_mode_by_default(self):
        assert auth.configured_users() == {}
        assert auth.configured_api_key() is None
        assert auth.auth_enabled() is False

    def test_parses_users_with_commas_semicolons_and_colons_in_password(
        self, monkeypatch
    ):
        monkeypatch.setenv(
            "GEOFOREST_AUTH_USERS",
            " reviewer:pass:with:colon , admin:secret ; malformed ; :nopass ; nouser: ",
        )
        assert auth.configured_users() == {
            "reviewer": "pass:with:colon",
            "admin": "secret",
        }
        assert auth.auth_enabled() is True

    def test_verify_credentials_accepts_valid_and_rejects_bad(self, monkeypatch):
        monkeypatch.setenv("GEOFOREST_AUTH_USERS", "dilawaiz:forest2026")
        assert auth.verify_credentials("dilawaiz", "forest2026") is True
        assert auth.verify_credentials("dilawaiz", "wrong") is False
        assert auth.verify_credentials("unknown", "forest2026") is False

    def test_issue_and_verify_token_roundtrip(self, monkeypatch):
        monkeypatch.setenv("GEOFOREST_AUTH_USERS", "abeer:s3cr3t")
        token = auth.issue_token("abeer", ttl_s=60, now=1_000)
        assert auth.verify_token(token, now=1_030) == "abeer"
        assert auth.verify_token(token, now=1_061) is None

    def test_explicit_session_secret_invalidates_tokens_when_rotated(self, monkeypatch):
        monkeypatch.setenv("GEOFOREST_AUTH_USERS", "nashwa:pass123")
        monkeypatch.setenv("GEOFOREST_SESSION_SECRET", "secret-v1")
        token = auth.issue_token("nashwa", ttl_s=60, now=2_000)
        assert auth.verify_token(token, now=2_010) == "nashwa"

        monkeypatch.setenv("GEOFOREST_SESSION_SECRET", "secret-v2")
        assert auth.verify_token(token, now=2_010) is None

    def test_verify_token_rejects_malformed_tampered_and_revoked(self, monkeypatch):
        monkeypatch.setenv("GEOFOREST_AUTH_USERS", "abeer:pass1")
        token = auth.issue_token("abeer", ttl_s=60, now=3_000)

        assert auth.verify_token("not-a-valid-token") is None
        assert auth.verify_token(token[:-1] + ("0" if token[-1] != "0" else "1")) is None

        # Valid signature over a non-integer expiry
        bad_exp_payload = "YWJlZXI=.notanint"
        bad_exp_sig = hmac.new(
            auth._signing_key(), bad_exp_payload.encode("ascii"), hashlib.sha256
        ).hexdigest()
        assert auth.verify_token(f"{bad_exp_payload}.{bad_exp_sig}", now=3_000) is None

        # Valid signature over invalid UTF-8 bytes in base64 username
        bad_b64_payload = "__4=.9999999999"
        bad_b64_sig = hmac.new(
            auth._signing_key(), bad_b64_payload.encode("ascii"), hashlib.sha256
        ).hexdigest()
        assert auth.verify_token(f"{bad_b64_payload}.{bad_b64_sig}", now=3_000) is None

        # Removing user from GEOFOREST_AUTH_USERS revokes existing tokens
        monkeypatch.setenv("GEOFOREST_SESSION_SECRET", "stable")
        token2 = auth.issue_token("abeer", ttl_s=60, now=3_000)
        monkeypatch.setenv("GEOFOREST_AUTH_USERS", "other:pass2")
        assert auth.verify_token(token2, now=3_010) is None

    def test_verify_request_auth_headers(self, monkeypatch):
        monkeypatch.setenv("GEOFOREST_AUTH_USERS", "reviewer:demo")
        monkeypatch.setenv("GEOFOREST_API_KEY", "k-12345")
        token = auth.issue_token("reviewer", ttl_s=60, now=4_000)

        assert auth.verify_request_auth(None, "k-12345", now=4_010) == "api-key"
        assert auth.verify_request_auth(None, "wrong-key", now=4_010) is None
        assert auth.verify_request_auth(f"Bearer {token}", None, now=4_010) == "reviewer"
        assert auth.verify_request_auth(f"bearer {token}", None, now=4_010) == "reviewer"
        assert auth.verify_request_auth("Basic abc", None, now=4_010) is None
        assert auth.verify_request_auth(None, None, now=4_010) is None


class TestApiAuthAndBuildSha:
    def test_health_reports_default_build_sha_and_open_mode(self, client):
        body = client.get("/health").json()
        assert body["build_sha"] == "local"
        assert body["auth_required"] is False

    def test_health_reports_configured_build_sha(self, client, monkeypatch):
        monkeypatch.setenv("GEOFOREST_BUILD_SHA", "abcdef1234567890")
        body = client.get("/health").json()
        assert body["build_sha"] == "abcdef1234567890"

    def test_login_disabled_returns_400_in_open_mode(self, client):
        response = client.post(
            "/auth/login", json={"username": "reviewer", "password": "secret"}
        )
        assert response.status_code == 400

    def test_protected_detect_flow_with_login_token(self, client, monkeypatch):
        monkeypatch.setenv("GEOFOREST_AUTH_USERS", "reviewer:eval-2026")
        assert client.get("/health").json()["auth_required"] is True

        # Unauthenticated /detect is rejected with 401
        unauth = client.post(
            "/detect", files={"file": ("scene.png", png_bytes(), "image/png")}
        )
        assert unauth.status_code == 401
        assert unauth.headers.get("www-authenticate") == "Bearer"

        # Invalid credentials rejected
        bad_login = client.post(
            "/auth/login", json={"username": "reviewer", "password": "wrong"}
        )
        assert bad_login.status_code == 401

        # No self-signup route exists
        assert (
            client.post(
                "/auth/signup", json={"username": "new", "password": "pw"}
            ).status_code
            == 404
        )

        # Valid login returns bearer token that unlocks /detect
        ok_login = client.post(
            "/auth/login", json={"username": " reviewer ", "password": "eval-2026"}
        )
        assert ok_login.status_code == 200
        token = ok_login.json()["token"]
        assert ok_login.json()["username"] == "reviewer"

        authed = client.post(
            "/detect",
            files={"file": ("scene.png", png_bytes(), "image/png")},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert authed.status_code == 200
        body = authed.json()
        assert body["count"] == len(body["detections"])

    def test_protected_detect_flow_with_api_key(self, client, monkeypatch):
        monkeypatch.setenv("GEOFOREST_API_KEY", "geoforest-demo-key")
        assert client.get("/health").json()["auth_required"] is True

        assert (
            client.post(
                "/detect", files={"file": ("scene.png", png_bytes(), "image/png")}
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/detect",
                files={"file": ("scene.png", png_bytes(), "image/png")},
                headers={"X-API-Key": "wrong"},
            ).status_code
            == 401
        )
        ok = client.post(
            "/detect",
            files={"file": ("scene.png", png_bytes(), "image/png")},
            headers={"X-API-Key": "geoforest-demo-key"},
        )
        assert ok.status_code == 200
