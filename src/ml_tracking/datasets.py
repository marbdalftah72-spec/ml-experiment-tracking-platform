"""Dataset registry helpers."""
from __future__ import annotations

from typing import Any

from .errors import ValidationError
from .models import Dataset
from .utils import new_id, sha256_hex
from .validation import validate_name, validate_non_negative_int, validate_tags

SPLITS = ("train", "validation", "test", "full", "")


def build_dataset(name: str, version: str = "1", rows: int = 0,
                  features: int = 0, content: bytes | str | None = None,
                  checksum: str = "", source: str = "", split: str = "",
                  tags: list[str] | None = None) -> Dataset:
    name = validate_name(name, "dataset name")
    if split not in SPLITS:
        raise ValidationError(f"split must be one of {SPLITS}, got {split!r}")
    if content is not None:
        checksum = sha256_hex(content)
    return Dataset(
        id=new_id("data"), name=name, version=str(version),
        rows=validate_non_negative_int(rows, "rows"),
        features=validate_non_negative_int(features, "features"),
        checksum=checksum, source=source, split=split,
        tags=validate_tags(tags))


def dataset_key(dataset: Dataset) -> tuple[str, str]:
    return (dataset.name, dataset.version)


def summarize_datasets(datasets: list[Dataset]) -> dict[str, Any]:
    return {
        "count": len(datasets),
        "total_rows": sum(d.rows for d in datasets),
        "names": sorted({d.name for d in datasets}),
        "splits": sorted({d.split for d in datasets if d.split}),
    }
