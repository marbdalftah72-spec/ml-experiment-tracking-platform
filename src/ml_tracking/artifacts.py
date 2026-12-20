"""Artifact registry helpers: checksums, verification, summaries."""
from __future__ import annotations

import os
from pathlib import Path

from .errors import ValidationError
from .models import Artifact
from .utils import human_bytes, new_id, sha256_hex
from .validation import validate_artifact_kind, validate_name


def build_artifact(run_id: str, name: str, kind: str = "other",
                   content: bytes | str | None = None,
                   uri: str = "", size_bytes: int | None = None) -> Artifact:
    name = validate_name(name, "artifact name")
    kind = validate_artifact_kind(kind)
    checksum = ""
    size = 0
    if content is not None:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        checksum = sha256_hex(raw)
        size = len(raw)
    elif size_bytes is not None:
        if size_bytes < 0:
            raise ValidationError("size_bytes must be >= 0")
        size = size_bytes
    return Artifact(id=new_id("art"), run_id=run_id, name=name, kind=kind,
                    size_bytes=size, checksum=checksum, uri=uri)


def artifact_from_file(run_id: str, path: str | Path, kind: str = "other",
                       name: str | None = None) -> Artifact:
    file_path = Path(path)
    if not file_path.is_file():
        raise ValidationError(f"artifact file does not exist: {path}")
    data = file_path.read_bytes()
    return build_artifact(run_id, name or file_path.name, kind=kind,
                          content=data, uri=str(file_path.resolve()))


def verify_artifact(artifact: Artifact, content: bytes | str) -> bool:
    if not artifact.checksum:
        return False
    return sha256_hex(content) == artifact.checksum


def summarize_artifacts(artifacts: list[Artifact]) -> dict:
    by_kind: dict[str, int] = {}
    total = 0
    for artifact in artifacts:
        by_kind[artifact.kind] = by_kind.get(artifact.kind, 0) + 1
        total += artifact.size_bytes
    return {"count": len(artifacts), "total_bytes": total,
            "total_human": human_bytes(total), "by_kind": by_kind}


def safe_artifact_path(root: str | Path, artifact_name: str) -> Path:
    """Join root + name, refusing path traversal outside root."""
    root_path = Path(root).resolve()
    candidate = (root_path / artifact_name).resolve()
    if os.path.commonpath([root_path, candidate]) != str(root_path):
        raise ValidationError(f"artifact path escapes root: {artifact_name!r}")
    return candidate
