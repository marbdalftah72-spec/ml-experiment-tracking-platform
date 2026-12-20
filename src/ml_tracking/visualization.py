"""Terminal visualization: sparklines, ASCII bar and line charts."""
from __future__ import annotations

from typing import Sequence

from .errors import ValidationError
from .metrics import normalize

_BLOCKS = "▁▂▃▄▅▆▇█"


def sparkline(values: Sequence[float]) -> str:
    if not values:
        return ""
    scaled = normalize(values)
    return "".join(_BLOCKS[min(len(_BLOCKS) - 1, int(v * len(_BLOCKS)))]
                   for v in scaled)


def bar_chart(labels: Sequence[str], values: Sequence[float],
              width: int = 40) -> str:
    if len(labels) != len(values):
        raise ValidationError("labels and values must have the same length")
    if not labels:
        return "(no data)"
    if width <= 0:
        raise ValidationError("width must be positive")
    label_width = max(len(str(label)) for label in labels)
    max_value = max(values) if max(values) != 0 else 1.0
    lines = []
    for label, value in zip(labels, values):
        filled = int(round((value / max_value) * width)) if value > 0 else 0
        lines.append(f"{str(label):<{label_width}} | {'█' * filled:<{width}} {value:.4g}")
    return "\n".join(lines)


def line_chart(values: Sequence[float], height: int = 8, width: int = 60) -> str:
    if not values:
        return "(no data)"
    if height < 2 or width < 4:
        raise ValidationError("line chart needs height >= 2 and width >= 4")
    data = list(values)
    if len(data) > width:  # downsample by bucket means
        bucket = len(data) / width
        data = [sum(data[int(i * bucket):int((i + 1) * bucket)] or [data[-1]]) /
                len(data[int(i * bucket):int((i + 1) * bucket)] or [data[-1]])
                for i in range(width)]
    scaled = normalize(data)
    rows: list[list[str]] = [[" "] * len(data) for _ in range(height)]
    for x, value in enumerate(scaled):
        y = height - 1 - int(round(value * (height - 1)))
        rows[y][x] = "*"
    lo, hi = min(values), max(values)
    lines = [f"{hi:.4g} |" + "".join(rows[0])]
    lines += ["      |" + "".join(row) for row in rows[1:-1]]
    lines.append(f"{lo:.4g} |" + "".join(rows[-1]))
    lines.append("      +" + "-" * len(data))
    return "\n".join(lines)
