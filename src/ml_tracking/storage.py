"""Atomic JSON persistence for the whole tracking store."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .errors import StorageError

STORE_FILE = "store.json"
SCHEMA_VERSION = 1


def empty_state() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "experiments": {}, "runs": {}, "datasets": {},
        "models": [], "audit": [],
    }


class JsonStore:
    """Persists one JSON document with write-to-temp + atomic rename."""

    def __init__(self, path: str | Path):
        self.root = Path(path)
        self.file = self.root / STORE_FILE

    def exists(self) -> bool:
        return self.file.is_file()

    def load(self) -> dict[str, Any]:
        if not self.exists():
            return empty_state()
        try:
            data = json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StorageError(f"cannot read store {self.file}: {exc}") from exc
        if not isinstance(data, dict) or "experiments" not in data:
            raise StorageError(f"store {self.file} has an unrecognised format")
        state = empty_state()
        state.update(data)
        return state

    def save(self, state: dict[str, Any]) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(state, indent=2, sort_keys=True)
            fd, tmp_name = tempfile.mkstemp(dir=self.root, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                os.replace(tmp_name, self.file)
            except BaseException:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
        except OSError as exc:
            raise StorageError(f"cannot write store {self.file}: {exc}") from exc

    def size_bytes(self) -> int:
        return self.file.stat().st_size if self.exists() else 0
