"""Run querying: structured filters plus a small safe expression language.

Expression examples::

    metric.accuracy > 0.9
    status == finished and param.lr < 0.05
    tag:vision or name contains baseline
    not (status == failed)
"""
from __future__ import annotations

import operator
import re
from typing import Any, Callable

from .errors import QueryError
from .models import Run

_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "==": operator.eq, "!=": operator.ne, ">": operator.gt,
    ">=": operator.ge, "<": operator.lt, "<=": operator.le,
}

_TOKEN_RE = re.compile(r"""
    \s*(?:
        (?P<lparen>\() | (?P<rparen>\)) |
        (?P<op>==|!=|>=|<=|>|<) |
        (?P<quoted>'[^']*'|"[^"]*") |
        (?P<word>[A-Za-z0-9_.\-:/]+)
    )""", re.VERBOSE)


def _tokenize(expression: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(expression):
        if expression[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(expression, pos)
        if not match:
            raise QueryError(f"cannot parse query near: {expression[pos:pos + 20]!r}")
        pos = match.end()
        kind = match.lastgroup
        tokens.append((kind, match.group(match.lastgroup)))  # type: ignore[arg-type]
    return tokens


def _coerce(text: str) -> Any:
    if len(text) >= 2 and text[0] in "'\"" and text[-1] == text[0]:
        return text[1:-1]
    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _field_value(run: Run, field: str) -> Any:
    if field.startswith("metric."):
        return run.latest_metric(field[len("metric."):])
    if field.startswith("param."):
        return run.params.get(field[len("param."):])
    if field.startswith("tag:"):
        return field[len("tag:"):] in run.tags
    if field in ("status", "name", "id", "experiment_id"):
        return getattr(run, field)
    raise QueryError(f"unknown query field: {field!r}")


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> tuple[str, str]:
        token = self.peek()
        if token is None:
            raise QueryError("unexpected end of query")
        self.pos += 1
        return token

    def parse(self) -> Callable[[Run], bool]:
        predicate = self.parse_or()
        if self.pos != len(self.tokens):
            raise QueryError("trailing tokens in query")
        return predicate

    def parse_or(self) -> Callable[[Run], bool]:
        left = self.parse_and()
        while self.peek() and self.peek()[1].lower() == "or":
            self.take()
            right = self.parse_and()
            left = (lambda l, r: lambda run: l(run) or r(run))(left, right)
        return left

    def parse_and(self) -> Callable[[Run], bool]:
        left = self.parse_unary()
        while self.peek() and self.peek()[1].lower() == "and":
            self.take()
            right = self.parse_unary()
            left = (lambda l, r: lambda run: l(run) and r(run))(left, right)
        return left

    def parse_unary(self) -> Callable[[Run], bool]:
        token = self.peek()
        if token is None:
            raise QueryError("unexpected end of query")
        if token[1].lower() == "not":
            self.take()
            inner = self.parse_unary()
            return lambda run: not inner(run)
        if token[0] == "lparen":
            self.take()
            inner = self.parse_or()
            closing = self.take()
            if closing[0] != "rparen":
                raise QueryError("expected closing parenthesis")
            return inner
        return self.parse_comparison()

    def parse_comparison(self) -> Callable[[Run], bool]:
        kind, field = self.take()
        if kind not in ("word",):
            raise QueryError(f"expected a field, got {field!r}")
        if not (field.startswith(("metric.", "param.", "tag:"))
                or field in ("status", "name", "id", "experiment_id")):
            raise QueryError(f"unknown query field: {field!r}")
        nxt = self.peek()
        if field.startswith("tag:") and (nxt is None or nxt[1].lower() in ("and", "or") or nxt[0] == "rparen"):
            return lambda run: bool(_field_value(run, field))
        if nxt is None:
            raise QueryError(f"expected an operator after {field!r}")
        if nxt[1].lower() == "contains":
            self.take()
            _, raw = self.take()
            needle = str(_coerce(raw))
            return lambda run: needle in str(_field_value(run, field) or "")
        if nxt[0] != "op":
            raise QueryError(f"expected comparison operator, got {nxt[1]!r}")
        _, op_text = self.take()
        value_kind, raw = self.take()
        if value_kind in ("op", "lparen", "rparen"):
            raise QueryError(f"expected a value after {op_text!r}, got {raw!r}")
        expected = _coerce(raw)
        compare = _OPS[op_text]

        def predicate(run: Run) -> bool:
            actual = _field_value(run, field)
            if actual is None:
                return op_text == "!="
            try:
                return bool(compare(actual, expected))
            except TypeError:
                return bool(compare(str(actual), str(expected)))
        return predicate


def compile_query(expression: str) -> Callable[[Run], bool]:
    if not expression or not expression.strip():
        raise QueryError("query expression is empty")
    return _Parser(_tokenize(expression.strip())).parse()


def filter_runs(runs: list[Run], expression: str | None = None,
                status: str | None = None, tag: str | None = None,
                experiment_id: str | None = None) -> list[Run]:
    result = list(runs)
    if experiment_id is not None:
        result = [r for r in result if r.experiment_id == experiment_id]
    if status is not None:
        result = [r for r in result if r.status == status]
    if tag is not None:
        result = [r for r in result if tag in r.tags]
    if expression:
        predicate = compile_query(expression)
        result = [r for r in result if predicate(r)]
    return result


def sort_runs(runs: list[Run], by: str = "started_at",
              descending: bool = False) -> list[Run]:
    def key(run: Run) -> Any:
        if by.startswith("metric."):
            value = run.latest_metric(by[len("metric."):])
            return (value is None, value if value is not None else 0.0)
        if by in ("started_at", "name", "status"):
            return getattr(run, by)
        raise QueryError(f"cannot sort by {by!r}")
    return sorted(runs, key=key, reverse=descending)
