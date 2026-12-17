"""Comment lines and tag texts for call sites, and how they replace earlier ones.

Every comment line the plugin writes starts with :data:`PREFIX`, then the
target and parameter (``[constant-use] CreateFileW arg2: ...``), so a re-run
replaces only its own lines and "Remove Tags and Comments" finds them all;
the user's own comment text is always kept.  Tag texts start with
``<target> arg<N>:`` for the same reason.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

from .aggregate import sort_rows
from .model import MAX_COMMENT_LINES, MAX_TAG_DATA, MAX_TEXT, Row
from .render import ValueContext, describe_fact, escape_text

__all__ = ("MAX_LINE", "PREFIX", "comment_head", "comment_lines", "label", "merge_comment", "strip_comment",
           "tag_data", "tag_head")

PREFIX = "[constant-use]"
MAX_LINE = 240
_MAX_LABEL = 80


def label(text: object) -> str:
    """A target or parameter name as it appears in comments and tags (one line, at most 80 characters)."""
    return escape_text(text, _MAX_LABEL) or "?"


def comment_head(target_label: str, param_label: str) -> str:
    return f"{PREFIX} {label(target_label)} {label(param_label)}:"


def tag_head(target_label: str, param_label: str) -> str:
    return f"{label(target_label)} {label(param_label)}:"


def _value_text(row: Row, contexts: Optional[Mapping[int, ValueContext]], max_set_values: int) -> str:
    value, detail = describe_fact(row.fact, contexts, max_set_values, MAX_TEXT)
    text = f"{value} ({detail})" if detail else value
    if row.path:
        text += " via " + " > ".join(escape_text(hop.function_name, _MAX_LABEL) for hop in row.path)
    return text


def comment_lines(rows: Sequence[Row], target_label: str, param_label: str,
                  contexts: Optional[Mapping[int, ValueContext]] = None, max_set_values: int = 64,
                  max_lines: int = MAX_COMMENT_LINES) -> List[str]:
    """One line per distinct value at one call site, at most ``max_lines`` plus an ``and N more`` line."""
    head = comment_head(target_label, param_label)
    distinct: Dict[str, None] = {}  # insertion-ordered, constant-time membership
    for row in sort_rows(rows, "value"):
        distinct.setdefault(escape_text(f"{head} {_value_text(row, contexts, max_set_values)}", MAX_LINE))
    lines = list(distinct)
    limit = max(1, max_lines)
    if len(lines) > limit:
        hidden = len(lines) - limit
        lines = lines[:limit] + [f"{head} and {hidden} more values (see the report)"]
    return lines


def _lines(existing: object) -> List[str]:
    return existing.split("\n") if isinstance(existing, str) and existing else []


def merge_comment(existing: object, lines: Sequence[str], target_label: str, param_label: str) -> str:
    """``existing`` without earlier lines for this target and parameter, followed by ``lines``."""
    head = comment_head(target_label, param_label)
    kept = [line for line in _lines(existing) if not line.startswith(head)]
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept + list(lines))


def strip_comment(existing: object) -> str:
    """``existing`` without any line this plugin wrote."""
    kept = [line for line in _lines(existing) if not line.startswith(PREFIX)]
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept)


def tag_data(rows: Sequence[Row], target_label: str, param_label: str,
             contexts: Optional[Mapping[int, ValueContext]] = None, max_set_values: int = 8) -> str:
    """One line of at most :data:`MAX_TAG_DATA` characters: ``<target> arg<N>: <values>``."""
    head = tag_head(target_label, param_label)
    distinct: Dict[str, None] = {}
    for row in sort_rows(rows, "value"):
        value, _detail = describe_fact(row.fact, contexts, max_set_values, MAX_TAG_DATA)
        distinct.setdefault(escape_text(value, MAX_TAG_DATA))
    texts = list(distinct)
    shown: List[str] = []
    for index, text in enumerate(texts):
        rest = len(texts) - index - 1
        candidate = f"{head} {', '.join(shown + [text])}"
        suffix = f" (+{rest} more)" if rest else ""
        if len(candidate) + len(suffix) > MAX_TAG_DATA:
            break
        shown.append(text)
    hidden = len(texts) - len(shown)
    data = f"{head} {', '.join(shown)}" if shown else head
    if hidden:
        data += f" (+{hidden} more)"
    return data[:MAX_TAG_DATA]
