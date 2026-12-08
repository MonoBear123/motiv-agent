"""Pure Python Russian and relative date parsing utilities."""

from __future__ import annotations

import re
from datetime import date, timedelta

_ISO_DATE_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
_RU_DOT_DATE_RE = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](20\d{2})\b")
_RU_WORD_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+"
    r"(январ[яь]?|янв\.?|феврал[яь]?|фев\.?|март[а]?|мар\.?|апрел[яь]?|апр\.?|"
    r"ма[яй]|июн[яь]?|июл[яь]?|август[а]?|авг\.?|сентябр[яь]?|сен(?:т)?\.?|"
    r"октябр[яь]?|окт\.?|ноябр[яь]?|ноя\.?|декабр[яь]?|дек\.?)"
    r"(?:\s+(20\d{2})(?:\s*г\.?)?)?\b",
    re.IGNORECASE,
)

_MONTH_PREFIXES: tuple[tuple[str, int], ...] = (
    ("янв", 1),
    ("фев", 2),
    ("мар", 3),
    ("апр", 4),
    ("май", 5),
    ("мая", 5),
    ("июн", 6),
    ("июл", 7),
    ("авг", 8),
    ("сен", 9),
    ("окт", 10),
    ("ноя", 11),
    ("дек", 12),
)


def _resolve_month(token: str) -> int | None:
    low = token.strip().rstrip(".").casefold()
    for prefix, month in _MONTH_PREFIXES:
        if low.startswith(prefix):
            return month
    return None


def parse_russian_date(text: str, *, reference_date: date | None = None) -> str | None:
    """Parse ISO, DD.MM.YYYY, verbal Russian, or relative ('сегодня'/'вчера') dates to ISO."""
    if not text or not text.strip():
        return None
    ref = reference_date or date.today()
    low = text.casefold()

    iso_match = _ISO_DATE_RE.search(text)
    if iso_match:
        year, month, day = (int(x) for x in iso_match.groups())
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            pass

    dot_match = _RU_DOT_DATE_RE.search(text)
    if dot_match:
        day, month, year = (int(x) for x in dot_match.groups())
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            pass

    word_match = _RU_WORD_DATE_RE.search(text)
    if word_match:
        day_raw, month_raw, year_raw = word_match.groups()
        month_num = _resolve_month(month_raw)
        if month_num is not None:
            year_num = int(year_raw) if year_raw else ref.year
            try:
                return date(year_num, month_num, int(day_raw)).isoformat()
            except ValueError:
                pass

    if re.search(r"\bпозавчера\b", low):
        return (ref - timedelta(days=2)).isoformat()
    if re.search(r"\bвчера\b", low):
        return (ref - timedelta(days=1)).isoformat()
    if re.search(r"\bсегодня\b", low):
        return ref.isoformat()

    return None
