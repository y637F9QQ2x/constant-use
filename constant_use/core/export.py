"""CSV and JSON exports of one trace (every row, not only the ones the report shows).

CSV cells that are text and start with ``=``, ``+``, ``-``, ``@``, a tab or a
carriage return get a leading ``'`` so a spreadsheet does not run them as a
formula.  JSON is written with sorted keys, so the same trace always gives
the same file; integers are given as numbers and as hex strings.

The size of an export is bounded: a row writes at most
:data:`MAX_EXPORTED_MEMBERS` members of a set, an export at most
:data:`MAX_EXPORTED_MEMBERS_TOTAL` in all (the rest are counted, ``+N more``
and ``values_more``), and a CSV cell stays within :data:`MAX_CELL`
characters.  ``should_cancel`` is asked every
:data:`~.aggregate.POLL_ROWS` rows (:class:`~.errors.AnalysisCancelled`).
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Callable, Dict, List, Mapping, Optional

from .aggregate import Overview, check_cancel, overview
from .model import (DEFAULT_LIMITS, KIND_CONSTANT, KIND_GLOBAL, KIND_STACK, MAX_TEXT, Fact, Limits, ParamInfo, Row,
                    Target, TraceResult)
from .render import ValueContext, describe_fact, escape_text, format_hex
from .report import path_text
from .values import is_int, mask, to_signed

__all__ = ("CSV_COLUMNS", "JSON_FORMAT", "JSON_VERSION", "MAX_CELL", "MAX_EXPORTED_MEMBERS",
           "MAX_EXPORTED_MEMBERS_TOTAL", "guard_cell", "to_csv", "to_json")

CSV_COLUMNS = ("call_site", "caller", "depth", "path", "via", "kind", "value_hex", "value_signed", "values", "ranges",
               "size", "rendered", "string", "symbol", "enum", "reason")
JSON_FORMAT = "constant-use"
JSON_VERSION = 1
MAX_EXPORTED_MEMBERS = 4096
"""Most members of one value set written per row (the rest are counted)."""
MAX_EXPORTED_MEMBERS_TOTAL = 1 << 18
"""Most set members one export writes over all its rows (the rest are counted)."""
MAX_CELL = 65536
"""Longest CSV cell."""
_MORE_ROOM = 32
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")

ShouldCancel = Optional[Callable[[], Any]]


def guard_cell(text: str) -> str:
    return "'" + text if text.startswith(_FORMULA_START) else text


def _text(value: object, limit: int = MAX_TEXT) -> str:
    return escape_text(value if isinstance(value, str) else str(value), limit)


def _context(row: Row, contexts: Optional[Mapping[int, ValueContext]]) -> Optional[ValueContext]:
    fact = row.fact
    if contexts is None or fact.kind != KIND_CONSTANT or not is_int(fact.value):
        return None
    return contexts.get(fact.value & mask(fact.size))


def _value_hex(row: Row) -> str:
    fact = row.fact
    if not is_int(fact.value):
        return ""
    if fact.kind == KIND_STACK:
        return f"-{-fact.value:#x}" if fact.value < 0 else f"{fact.value:#x}"
    return format_hex(fact.value, fact.size)


def _count(fact: Fact) -> int:
    """How many members the fact's set has (``values`` may hold only the smallest of them)."""
    total = fact.total if is_int(fact.total) else 0
    return max(total, len(fact.values))


class _Budget:
    """The set members an export may still write."""

    def __init__(self) -> None:
        self.left = MAX_EXPORTED_MEMBERS_TOTAL

    def members(self, values: tuple) -> List[int]:
        taken = list(values[:min(MAX_EXPORTED_MEMBERS, self.left)])
        self.left -= len(taken)
        return taken


def _values_cell(fact: Fact, budget: _Budget) -> str:
    """The members as hex, as many as fit in one cell, then the real ``+N more``."""
    if not fact.values:
        return ""
    parts: List[str] = []
    length = 0
    for member in fact.values[:min(MAX_EXPORTED_MEMBERS, budget.left)]:
        part = format_hex(member, fact.size)
        if length + len(part) + 1 > MAX_CELL - _MORE_ROOM:
            break
        parts.append(part)
        length += len(part) + 1
    budget.left -= len(parts)
    hidden = _count(fact) - len(parts)
    if not parts:
        return f"{hidden} more"
    return " ".join(parts) + (f" +{hidden} more" if hidden > 0 else "")


def _view(result: TraceResult, max_set_values: int, given: Optional[Overview],
          should_cancel: ShouldCancel) -> Overview:
    if isinstance(given, Overview):
        return given
    return overview(result.rows, max_set_values, should_cancel=should_cancel)


def to_csv(result: TraceResult, contexts: Optional[Mapping[int, ValueContext]] = None, max_set_values: int = 64, *,
           view: Optional[Overview] = None, should_cancel: ShouldCancel = None) -> str:
    view = _view(result, max_set_values, view, should_cancel)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    budget = _Budget()
    for index, row in enumerate(view.rows):
        check_cancel(should_cancel, index)
        fact = row.fact
        value, detail = describe_fact(fact, contexts, max_set_values, 1024)
        context = _context(row, contexts)
        signed: Any = ""
        if fact.kind in (KIND_CONSTANT, KIND_GLOBAL) and is_int(fact.value):
            signed = to_signed(fact.value, fact.size)
        ranges = " ".join(f"{s}:{e}:{st}" for s, e, st in fact.ranges)
        cells = (f"{row.address:#x}", row.function_name, row.depth, path_text(row), row.via, fact.kind,
                 _value_hex(row), signed, _values_cell(fact, budget), ranges, fact.size,
                 f"{value} ({detail})" if detail else value,
                 context.string if context else "", context.symbol if context else "", context.enum if context else "",
                 fact.reason or fact.note)
        writer.writerow([guard_cell(_text(cell, MAX_CELL)) if isinstance(cell, str) else cell for cell in cells])
    return buffer.getvalue()


def _hex(value: Optional[int]) -> Optional[str]:
    return f"{value:#x}" if is_int(value) and value >= 0 else (f"-{-value:#x}" if is_int(value) else None)


def _row_json(row: Row, contexts: Optional[Mapping[int, ValueContext]], max_set_values: int,
              budget: _Budget) -> Dict[str, Any]:
    fact = row.fact
    value, detail = describe_fact(fact, contexts, max_set_values, 1024)
    context = _context(row, contexts)
    members = budget.members(fact.values)
    return {
        "call_site": row.address,
        "call_site_hex": f"{row.address:#x}",
        "caller": _text(row.function_name),
        "depth": row.depth,
        "path": [{"address": hop.address, "address_hex": f"{hop.address:#x}", "function": _text(hop.function_name),
                  "parameter": hop.parameter} for hop in row.path],
        "via": _text(row.via),
        "kind": fact.kind,
        "value": fact.value if is_int(fact.value) else None,
        "value_hex": _hex(fact.value),
        "values": members,
        "values_hex": [f"{v:#x}" for v in members],
        "values_more": max(0, _count(fact) - len(members)),
        "ranges": [{"start": s, "end": e, "step": st} for s, e, st in fact.ranges],
        "signed": fact.signed,
        "size": fact.size,
        "pointer": fact.pointer,
        "label": _text(fact.label),
        "reason": _text(fact.reason),
        "note": _text(fact.note),
        "truncated": fact.truncated,
        "rendered": _text(value, 1024),
        "details": _text(detail, 1024),
        "string": context.string if context else "",
        "symbol": context.symbol if context else "",
        "enum": context.enum if context else "",
    }


def to_json(result: TraceResult, target: Target, param: ParamInfo,
            contexts: Optional[Mapping[int, ValueContext]] = None, limits: Limits = DEFAULT_LIMITS, *,
            view: Optional[Overview] = None, should_cancel: ShouldCancel = None) -> str:
    view = _view(result, limits.max_set_values, view, should_cancel)
    summary = view.summary
    values = []
    for index, group in enumerate(view.groups):
        check_cancel(should_cancel, index)
        value, detail = describe_fact(group.fact, contexts, limits.max_set_values, 1024)
        values.append(_encode({
            "kind": group.kind,
            "value": group.value,
            "value_hex": _hex(group.value),
            "count": group.count,
            "in_set": group.possible,
            "callers": [_text(name) for name in group.callers],
            "more_callers": group.more_callers,
            "first_call_site": group.first_address,
            "rendered": _text(value, 1024),
            "details": _text(detail, 1024),
        }))
    budget = _Budget()
    rows: List[str] = []
    for index, row in enumerate(view.rows):
        check_cancel(should_cancel, index)
        rows.append(_encode(_row_json(row, contexts, limits.max_set_values, budget)))
    document = {
        "format": JSON_FORMAT,
        "version": JSON_VERSION,
        "target": {"name": _text(target.name), "kind": _text(target.kind), "address": target.address,
                   "address_hex": f"{target.address:#x}"},
        "parameter": {"index": param.index, "number": param.index + 1, "label": _text(param.label),
                      "name": _text(param.name),
                      "type": _text(param.type_text), "size": param.size, "signed": param.signed,
                      "pointer": param.pointer, "enum": _text(param.enum_name), "prototype": param.has_prototype},
        "limits": {"max_depth": limits.max_depth, "max_sites": limits.max_sites, "max_rows": limits.max_rows,
                   "max_set_values": limits.max_set_values},
        "summary": {"rows": summary.rows, "call_sites": summary.call_sites, "direct_call_sites": summary.direct_sites,
                    "sites_visited": result.sites_visited, "nodes_visited": result.nodes_visited,
                    "resolved": summary.resolved, "cancelled": result.cancelled, "truncated": result.truncated,
                    "warnings": [_text(w, 1024) for w in result.warnings],
                    "notes": [_text(n, 1024) for n in result.notes],
                    "values_uncounted": view.uncounted,
                    "kinds": {kind: count for kind, count in summary.kinds},
                    "untraced": [{"reason": _text(reason), "rows": count} for reason, count in summary.untraced]},
        "values": values,
        "rows": rows,
    }
    return _document(document)


def _encode(item: Any) -> str:
    """One JSON value on one line (the C encoder: no indentation), keys sorted."""
    return json.dumps(item, ensure_ascii=False, sort_keys=True)


def _document(document: Dict[str, Any]) -> str:
    """The document with sorted keys, one key per line and one entry of ``values`` and ``rows`` per line.

    The entries of those two lists are already encoded, so a large export is
    built as one string per row instead of millions of small pieces.
    """
    lines = []
    for key in sorted(document):
        item = document[key]
        if key in ("values", "rows"):
            body = ",\n".join(f"  {entry}" for entry in item)
            lines.append(f" {_encode(key)}: [\n{body}\n ]" if item else f" {_encode(key)}: []")
        else:
            lines.append(f" {_encode(key)}: {_encode(item)}")
    return "{\n" + ",\n".join(lines) + "\n}\n"
