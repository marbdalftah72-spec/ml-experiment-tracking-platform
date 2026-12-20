"""Small shared helpers: ids, timestamps, hashing, flattening."""
from __future__ import annotations

import hashlib
import re
import time
import uuid
from typing import Any, Iterable, Mapping

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def new_id(prefix: str = "") -> str:
    """Return a short unique id, optionally prefixed (``run-ab12cd34``)."""
    token = uuid.uuid4().hex[:12]
    return f"{prefix}-{token}" if prefix else token


def now_ts() -> float:
    """Current Unix timestamp in seconds."""
    return time.time()


def format_ts(ts: float | None) -> str:
    """Format a Unix timestamp as ``YYYY-MM-DD HH:MM:SS`` (UTC)."""
    if ts is None:
        return "-"
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ts))


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def slugify(text: str) -> str:
    slug = _SLUG_RE.sub("-", text.strip().lower()).strip("-")
    return slug or "unnamed"


def flatten(mapping: Mapping[str, Any], parent: str = "", sep: str = ".") -> dict[str, Any]:
    """Flatten nested dicts into dotted keys."""
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        full = f"{parent}{sep}{key}" if parent else str(key)
        if isinstance(value, Mapping):
            out.update(flatten(value, full, sep))
        else:
            out[full] = value
    return out


def chunked(items: Iterable[Any], size: int) -> list[list[Any]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    items = list(items)
    return [items[i:i + size] for i in range(0, len(items), size)]


def human_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TiB"  # pragma: no cover


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
