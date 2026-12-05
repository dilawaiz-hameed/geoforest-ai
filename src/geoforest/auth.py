"""Env-configured login-only authentication for the API and operator UI.

Authentication is opt-in so local development and automated tests run without
extra setup. Setting either ``GEOFOREST_AUTH_USERS`` (``user:pass`` pairs
separated by commas or semicolons) or ``GEOFOREST_API_KEY`` enables protection
on ``POST /detect`` and switches the Streamlit interface to a sign-in gate.
There is intentionally no self-registration path.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import time

DEFAULT_TOKEN_TTL_S = 12 * 3600


def configured_users() -> dict[str, str]:
    """Return ``{username: password}`` parsed from ``GEOFOREST_AUTH_USERS``."""
    raw = os.environ.get("GEOFOREST_AUTH_USERS", "").strip()
    if not raw:
        return {}

    users: dict[str, str] = {}
    for entry in re.split(r"[,;\n]+", raw):
        item = entry.strip()
        if ":" not in item:
            continue
        username, password = item.split(":", 1)
        username = username.strip()
        if username and password:
            users[username] = password
    return users


def configured_api_key() -> str | None:
    """Return the configured ``GEOFOREST_API_KEY``, or ``None`` if unset."""
    key = os.environ.get("GEOFOREST_API_KEY", "").strip()
    return key or None


def auth_enabled() -> bool:
    """Return ``True`` when at least one user account or API key is configured."""
    return bool(configured_users()) or configured_api_key() is not None


def _signing_key() -> bytes:
    explicit = os.environ.get("GEOFOREST_SESSION_SECRET", "").strip()
    if explicit:
        return explicit.encode("utf-8")
    seed = (
        "geoforest-session-key:"
        + os.environ.get("GEOFOREST_AUTH_USERS", "")
        + ":"
        + os.environ.get("GEOFOREST_API_KEY", "")
    )
    return hashlib.sha256(seed.encode("utf-8")).digest()


def verify_credentials(username: str, password: str) -> bool:
    """Constant-time check of ``username`` and ``password`` against env users."""
    users = configured_users()
    expected = users.get(username)
    if expected is None:
        # Compare against a dummy value so response time does not reveal valid usernames.
        hmac.compare_digest(password, "__geoforest_dummy_password__")
        return False
    return hmac.compare_digest(password, expected)


def issue_token(
    username: str,
    ttl_s: int = DEFAULT_TOKEN_TTL_S,
    *,
    now: int | None = None,
) -> str:
    """Issue a signed HMAC-SHA256 bearer token for ``username``."""
    current = int(time.time()) if now is None else int(now)
    expires = current + int(ttl_s)
    user_b64 = base64.urlsafe_b64encode(username.encode("utf-8")).decode("ascii")
    payload = f"{user_b64}.{expires}"
    signature = hmac.new(
        _signing_key(), payload.encode("ascii"), hashlib.sha256
    ).hexdigest()
    return f"{payload}.{signature}"


def verify_token(token: str, *, now: int | None = None) -> str | None:
    """Return the username for a valid, unexpired token, else ``None``."""
    parts = token.strip().split(".")
    if len(parts) != 3:
        return None
    user_b64, expires_str, signature = parts

    payload = f"{user_b64}.{expires_str}"
    expected_sig = hmac.new(
        _signing_key(), payload.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(signature, expected_sig):
        return None

    try:
        expires = int(expires_str)
    except ValueError:
        return None

    current = int(time.time()) if now is None else int(now)
    if expires < current:
        return None

    try:
        username = base64.urlsafe_b64decode(user_b64.encode("ascii")).decode("utf-8")
    except Exception:
        return None

    if username not in configured_users():
        return None
    return username


def verify_request_auth(
    authorization: str | None,
    api_key: str | None,
    *,
    now: int | None = None,
) -> str | None:
    """Verify ``X-API-Key`` or ``Authorization: Bearer <token>`` headers."""
    expected_key = configured_api_key()
    if (
        expected_key is not None
        and api_key is not None
        and hmac.compare_digest(api_key.strip(), expected_key)
    ):
        return "api-key"

    if authorization:
        scheme, _, value = authorization.strip().partition(" ")
        if scheme.lower() == "bearer" and value:
            return verify_token(value, now=now)

    return None
