"""PII masking and secret-stripping utilities for admin endpoints and logs."""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel

_SENSITIVE_KEY_TOKENS: tuple[str, ...] = ("otp", "password", "token", "secret")
_MSISDN_KEY_TOKENS: tuple[str, ...] = ("msisdn", "phone")
_PHONE_IN_TEXT_RE = re.compile(r"(?<!\d)(?:\+7|7|8)(?:[\s\-()]*\d){10}(?!\d)")


def mask_msisdn(value: str | None) -> str | None:
    """Mask a phone number leaving country code and last 4 digits (e.g. +7***4567)."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return stripped

    digits = "".join(ch for ch in stripped if ch.isdigit())
    if len(digits) == 11 and digits[0] in ("7", "8"):
        return f"+7***{digits[-4:]}"
    if len(digits) == 10 and not stripped.startswith("+"):
        return f"+7***{digits[-4:]}"
    if len(digits) >= 6:
        prefix = f"+{digits[0]}" if stripped.startswith("+") else digits[0]
        return f"{prefix}***{digits[-4:]}"
    return "***"


def _mask_phones_in_text(text: str) -> str:
    return _PHONE_IN_TEXT_RE.sub(lambda match: mask_msisdn(match.group(0)) or "***", text)


def _is_sensitive_key(key: str) -> bool:
    key_cf = key.casefold()
    return any(tok in key_cf for tok in _SENSITIVE_KEY_TOKENS)


def _is_msisdn_key(key: str) -> bool:
    key_cf = key.casefold()
    return any(tok in key_cf for tok in _MSISDN_KEY_TOKENS)


def sanitize_dialog_payload(obj: Any) -> Any:
    """Recursively strip secret/OTP keys and mask phone numbers in strings and MSISDN fields."""
    if obj is None:
        return None
    if isinstance(obj, BaseModel):
        return sanitize_dialog_payload(obj.model_dump(mode="python"))
    if isinstance(obj, Enum):
        return sanitize_dialog_payload(obj.value)
    if isinstance(obj, datetime | date):
        return obj.isoformat()
    if isinstance(obj, dict):
        sanitized: dict[str, Any] = {}
        for raw_key, raw_val in obj.items():
            key_str = str(raw_key)
            if _is_sensitive_key(key_str):
                continue
            if _is_msisdn_key(key_str) and isinstance(raw_val, str):
                sanitized[key_str] = mask_msisdn(raw_val)
            else:
                sanitized[key_str] = sanitize_dialog_payload(raw_val)
        return sanitized
    if isinstance(obj, list | tuple | set):
        return [sanitize_dialog_payload(item) for item in obj]
    if isinstance(obj, str):
        return _mask_phones_in_text(obj)
    if isinstance(obj, int | float | bool):
        return obj
    return _mask_phones_in_text(str(obj))
