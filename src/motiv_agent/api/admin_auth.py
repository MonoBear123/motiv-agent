"""Isolated admin token and HttpOnly signed session cookie authentication."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Cookie, Depends, Header, HTTPException

from motiv_agent.api.dependencies import RuntimeDep
from motiv_agent.config import Settings

ADMIN_SESSION_COOKIE_NAME = "admin_session"
ADMIN_SESSION_TTL_SECONDS = 12 * 3600


class AdminUiAuthRedirectError(Exception):
    """Raised when an unauthenticated browser requests a protected /admin UI page."""


@dataclass(frozen=True)
class AdminContext:
    """Authenticated administrator identity and request correlation ID."""

    actor: str
    request_id: str
    auth_method: Literal["token", "session"]


def _resolve_signing_key(settings: Settings) -> bytes:
    if settings.admin_session_secret and settings.admin_session_secret.strip():
        return settings.admin_session_secret.strip().encode("utf-8")
    token = (settings.admin_api_token or "").strip()
    return hashlib.sha256(f"motiv-admin-session:{token}".encode()).digest()


def verify_admin_token(candidate: str | None, settings: Settings) -> bool:
    """Constant-time validation of candidate token against configured admin_api_token."""
    expected = (settings.admin_api_token or "").strip()
    if not expected or candidate is None:
        return False
    return hmac.compare_digest(candidate.strip(), expected)


def create_session_cookie_value(
    settings: Settings,
    *,
    actor: str = "admin",
    ttl_seconds: int = ADMIN_SESSION_TTL_SECONDS,
) -> str:
    """Build HMAC-SHA256 signed HttpOnly session token without embedding raw API token."""
    payload = {
        "actor": actor.strip() or "admin",
        "exp": int(time.time()) + ttl_seconds,
    }
    raw_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(raw_json).rstrip(b"=").decode("ascii")
    sig = hmac.new(
        _resolve_signing_key(settings),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return f"{payload_b64}.{sig}"


def verify_session_cookie_value(cookie_value: str | None, settings: Settings) -> str | None:
    """Validate HMAC-signed session cookie and return actor name, or None if invalid/expired."""
    if not cookie_value or "." not in cookie_value:
        return None
    parts = cookie_value.split(".", 1)
    if len(parts) != 2:
        return None
    payload_b64, actual_sig = parts
    if not payload_b64 or not actual_sig:
        return None

    expected_sig = hmac.new(
        _resolve_signing_key(settings),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(actual_sig, expected_sig):
        return None

    try:
        padding = "=" * (-len(payload_b64) % 4)
        decoded = base64.urlsafe_b64decode(payload_b64 + padding)
        payload = json.loads(decoded.decode("utf-8"))
    except Exception:
        return None

    if not isinstance(payload, dict):
        return None
    exp = payload.get("exp")
    if not isinstance(exp, int) or exp < int(time.time()):
        return None
    actor = str(payload.get("actor") or "admin").strip()
    return actor or "admin"


def require_admin_enabled(runtime: RuntimeDep) -> None:
    """Fail with 404 Not Found whenever admin_panel_enabled is False."""
    if not runtime.settings.admin_panel_enabled:
        raise HTTPException(status_code=404, detail="Not Found")


async def require_admin(
    runtime: RuntimeDep,
    x_admin_token: Annotated[str | None, Header(alias="X-Admin-Token")] = None,
    x_admin_actor: Annotated[str | None, Header(alias="X-Admin-Actor")] = None,
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
    admin_session: Annotated[str | None, Cookie(alias=ADMIN_SESSION_COOKIE_NAME)] = None,
) -> AdminContext:
    """Authenticate /admin/api/* via X-Admin-Token header or signed admin_session cookie."""
    if not runtime.settings.admin_panel_enabled:
        raise HTTPException(status_code=404, detail="Not Found")

    request_id = (x_request_id or "").strip() or uuid4().hex
    actor_override = (x_admin_actor or "").strip() or None

    if x_admin_token is not None:
        if not verify_admin_token(x_admin_token, runtime.settings):
            raise HTTPException(status_code=401, detail="Invalid admin token.")
        return AdminContext(
            actor=actor_override or "admin",
            request_id=request_id,
            auth_method="token",
        )

    session_actor = verify_session_cookie_value(admin_session, runtime.settings)
    if session_actor is not None:
        return AdminContext(
            actor=actor_override or session_actor,
            request_id=request_id,
            auth_method="session",
        )

    raise HTTPException(status_code=401, detail="Admin authentication required.")


async def require_admin_ui_page(
    runtime: RuntimeDep,
    x_admin_actor: Annotated[str | None, Header(alias="X-Admin-Actor")] = None,
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
    admin_session: Annotated[str | None, Cookie(alias=ADMIN_SESSION_COOKIE_NAME)] = None,
) -> AdminContext:
    """Authenticate UI page GET requests via signed cookie, redirecting to /admin/login."""
    if not runtime.settings.admin_panel_enabled:
        raise HTTPException(status_code=404, detail="Not Found")

    session_actor = verify_session_cookie_value(admin_session, runtime.settings)
    if session_actor is None:
        raise AdminUiAuthRedirectError()

    request_id = (x_request_id or "").strip() or uuid4().hex
    actor = (x_admin_actor or "").strip() or session_actor
    return AdminContext(actor=actor, request_id=request_id, auth_method="session")


async def require_admin_ui_action(
    runtime: RuntimeDep,
    x_admin_actor: Annotated[str | None, Header(alias="X-Admin-Actor")] = None,
    x_request_id: Annotated[str | None, Header(alias="X-Request-ID")] = None,
    admin_session: Annotated[str | None, Cookie(alias=ADMIN_SESSION_COOKIE_NAME)] = None,
) -> AdminContext:
    """Authenticate mutating HTMX UI requests strictly via signed admin_session cookie."""
    if not runtime.settings.admin_panel_enabled:
        raise HTTPException(status_code=404, detail="Not Found")

    session_actor = verify_session_cookie_value(admin_session, runtime.settings)
    if session_actor is None:
        raise HTTPException(
            status_code=401,
            detail="Admin session required.",
            headers={"HX-Redirect": "/admin/login"},
        )

    request_id = (x_request_id or "").strip() or uuid4().hex
    actor = (x_admin_actor or "").strip() or session_actor
    return AdminContext(actor=actor, request_id=request_id, auth_method="session")


AdminDep = Annotated[AdminContext, Depends(require_admin)]
AdminUiPageDep = Annotated[AdminContext, Depends(require_admin_ui_page)]
AdminUiActionDep = Annotated[AdminContext, Depends(require_admin_ui_action)]
