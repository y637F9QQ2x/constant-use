"""The Markdown and plain-text reports of one trace.

Sections: a header (target, parameter, counts, cancelled/truncated notes and
warnings), ``Values`` (distinct values with counts and callers), ``Call
sites`` (every row by address, at most :data:`~.model.MAX_REPORT_ROWS`),
``Not traced`` (rows grouped by reason) and ``Annotations`` when tags or
comments were written.  Every text cell is escaped, so a name from the binary
cannot break a table or inject markup.

The rows, the summary and the distinct values come from one
:func:`~.aggregate.overview`, which a caller that builds several reports and
exports computes once and passes in; ``should_cancel`` is asked every
:data:`~.aggregate.POLL_ROWS` rows (:class:`~.errors.AnalysisCancelled`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .aggregate import MAX_COUNTED_MEMBERS, MAX_GROUPS, Overview, ValueGroup, check_cancel, overview
from .model import KIND_SET, KIND_UNTRACED, MAX_REPORT_ROWS, MAX_TEXT, ParamInfo, Row, Target, TraceResult
from .render import ValueContext, describe_fact, escape_text
from .values import is_int

__all__ = ("MAX_REASONS", "ReportOptions", "describe_group", "markdown_report", "md_escape", "path_text",
           "plaintext_report")

MAX_REASONS = 1000
_MD_SPECIAL = "`*_[]<>#|"
"""Characters escaped with a backslash in Markdown text (after the backslash itself)."""

ShouldCancel = Optional[Callable[[], Any]]


@dataclass(frozen=True, slots=True)
class ReportOptions:
    max_depth: int = 3
    max_set_values: int = 64
    max_rows_shown: int = MAX_REPORT_ROWS
    annotations: Tuple[Tuple[str, str], ...] = ()
    exported: str = ""
    notes: Tuple[str, ...] = ()


def md_escape(text: object, max_len: int = MAX_TEXT) -> str:
    """Text for one Markdown table cell or line: one line, special characters escaped, length capped."""
    plain = escape_text(text if isinstance(text, str) else str(text), max_len).replace("\\", "\\\\")
    for char in _MD_SPECIAL:
        plain = plain.replace(char, "\\" + char)
    return plain


def path_text(row: Row) -> str:
    return " > ".join(f"{hop.function_name} ({hop.address:#x}, arg{hop.parameter + 1})" for hop in row.path)


def _target_line(target: Target) -> str:
    return f"{target.name} ({target.kind} at {target.address:#x})"


def _param_line(param: ParamInfo) -> str:
    parts = [f"{param.label}"]
    if param.name and param.name != param.label:
        parts.append(param.name)
    if param.type_text:
        parts.append(f"type {param.type_text}")
    if not param.has_prototype:
        parts.append("no prototype")
    return ", ".join(parts)


def describe_group(group: ValueGroup, contexts: Optional[Mapping[int, ValueContext]],
                   max_set_values: int) -> Tuple[str, str]:
    return describe_fact(group.fact, contexts, max_set_values, MAX_TEXT)


def _callers(group: ValueGroup) -> str:
    text = ", ".join(group.callers)
    return f"{text} and {group.more_callers} more" if group.more_callers else text


def _first_sites(ordered: Sequence[Row]) -> Dict[str, List[int]]:
    """The first three addresses of the untraced rows of each reason (``ordered`` is by address)."""
    found: Dict[str, List[int]] = {}
    for row in ordered:
        if row.fact.kind != KIND_UNTRACED:
            continue
        addresses = found.setdefault(row.fact.reason, [])
        if len(addresses) < 3 and row.address not in addresses:
            addresses.append(row.address)
    return found


def _header(target: Target, param: ParamInfo, result: TraceResult, options: ReportOptions,
            view: Overview) -> List[Tuple[str, str]]:
    summary = view.summary
    # A trace a limit or a cancel cut short found only part of the call sites, rows and values: lower bounds.
    least = "at least " if result.truncated or result.cancelled else ""
    items = [
        ("Target", _target_line(target)),
        ("Parameter", _param_line(param)),
        ("Wrapper levels", f"{options.max_depth} (deepest used: {summary.max_depth_used})"),
        ("Call sites visited", f"{least}{result.sites_visited}"),
        ("Rows", f"{least}{summary.rows} at {summary.call_sites}{' or more' if least else ''} addresses"),
        # Values past the aggregation caps were not counted, so the count is a lower bound then too.
        ("Distinct values", f"{'at least ' if least or view.uncounted else ''}{len(view.groups)}"),
        ("Resolved", f"{summary.resolved} of {summary.rows} rows ({summary.resolved_ratio * 100:.0f}%)"),
    ]
    shown = options.max_set_values
    big_sets = sum(1 for row in view.rows
                   if row.fact.kind == KIND_SET and max(row.fact.total, len(row.fact.values)) > shown)
    if result.cancelled:
        items.append(("Cancelled", "the trace was cancelled; the rows below are what was found until then, and no "
                                   "tags, comments or files were written"))
    if result.truncated:
        items.append(("Truncated", "a limit was reached; see the warnings"))
    for warning in result.warnings:
        items.append(("Warning", warning))
    for note in result.notes:
        items.append(("Note", note))
    if big_sets:
        items.append(("Note", f"{big_sets} value sets have more members than shown (raise the Values Shown per Set "
                              "setting)"))
    if view.uncounted:
        items.append(("Note", f"{view.uncounted} values were not counted under Values (more than {MAX_GROUPS} "
                              f"distinct values or {MAX_COUNTED_MEMBERS} set members)"))
    for note in options.notes:
        items.append(("Note", note))
    if options.exported:
        items.append(("Exported", options.exported))
    return items


def _no_rows_text(target: Target, result: TraceResult) -> str:
    if result.cancelled:
        return "The trace was cancelled before any call site was traced."
    return (f"No call sites of {escape_text(target.name)} were found. Finish the analysis, or check for indirect "
            "calls, callbacks and exports (they have no direct call sites), and run the command again.")


def _view(result: TraceResult, options: ReportOptions, given: Optional[Overview],
          should_cancel: ShouldCancel) -> Overview:
    if isinstance(given, Overview):
        return given
    return overview(result.rows, options.max_set_values, should_cancel=should_cancel)


def markdown_report(target: Target, param: ParamInfo, result: TraceResult,
                    contexts: Optional[Mapping[int, ValueContext]] = None,
                    options: ReportOptions = ReportOptions(), *, view: Optional[Overview] = None,
                    should_cancel: ShouldCancel = None) -> str:
    view = _view(result, options, view, should_cancel)
    groups = view.groups
    out = [f"# Constant Use: {md_escape(target.name)} {md_escape(param.label)}", ""]
    for name, value in _header(target, param, result, options, view):
        out.append(f"- **{name}:** {md_escape(value, 1024)}")
    out.append("")
    if not result.rows:
        out += [md_escape(_no_rows_text(target, result), 1024), ""]
        return "\n".join(out)
    shown = max(1, options.max_rows_shown) if is_int(options.max_rows_shown) else MAX_REPORT_ROWS
    out += ["## Values", ""]
    if groups:
        out += ["| Value | Rendering | Count | In a set | Callers |", "|---|---|---|---|---|"]
        for index, group in enumerate(groups[:shown]):
            check_cancel(should_cancel, index)
            value, detail = describe_group(group, contexts, options.max_set_values)
            out.append(f"| {md_escape(value)} | {md_escape(detail)} | {group.count} | {group.possible} | "
                       f"{md_escape(_callers(group), 1024)} |")
        if len(groups) > shown:
            out.append("")
            out.append(f"{len(groups) - shown} more values are in the CSV and JSON exports.")
    else:
        out.append("No value was traced.")
    out += ["", "## Call sites", "", "| Address | Caller | Value | Details | Path | Via |", "|---|---|---|---|---|---|"]
    rows = view.rows
    for index, row in enumerate(rows[:shown]):
        check_cancel(should_cancel, index)
        value, detail = describe_fact(row.fact, contexts, options.max_set_values, MAX_TEXT)
        out.append(f"| {row.address:#x} | {md_escape(row.function_name)} | {md_escape(value)} | {md_escape(detail)} | "
                   f"{md_escape(path_text(row), 1024)} | {md_escape(row.via)} |")
    if len(rows) > shown:
        out += ["", f"Only the first {shown} of {len(rows)} rows are shown; export the table (CSV or JSON) for all "
                    "of them."]
    summary = view.summary
    if summary.untraced:
        firsts = _first_sites(rows)
        out += ["", "## Not traced", "", "| Reason | Rows | First call sites |", "|---|---|---|"]
        for reason, count in summary.untraced[:MAX_REASONS]:
            sites = ", ".join(f"{address:#x}" for address in firsts.get(reason, []))
            out.append(f"| {md_escape(reason)} | {count} | {sites} |")
        if len(summary.untraced) > MAX_REASONS:
            out += ["", f"{len(summary.untraced) - MAX_REASONS} more reasons are in the exports."]
    if options.annotations:
        out += ["", "## Annotations", "", "| What | Count |", "|---|---|"]
        for name, value in options.annotations:
            out.append(f"| {md_escape(name)} | {md_escape(value)} |")
    out.append("")
    return "\n".join(out)


def plaintext_report(target: Target, param: ParamInfo, result: TraceResult,
                     contexts: Optional[Mapping[int, ValueContext]] = None,
                     options: ReportOptions = ReportOptions(), *, view: Optional[Overview] = None,
                     should_cancel: ShouldCancel = None) -> str:
    view = _view(result, options, view, should_cancel)
    groups = view.groups
    out = [f"Constant Use: {escape_text(target.name)} {escape_text(param.label)}", ""]
    for name, value in _header(target, param, result, options, view):
        out.append(f"{name}: {escape_text(value, 1024)}")
    out.append("")
    if not result.rows:
        out += [_no_rows_text(target, result), ""]
        return "\n".join(out)
    shown = max(1, options.max_rows_shown) if is_int(options.max_rows_shown) else MAX_REPORT_ROWS
    out += ["Values (value | rendering | count | in a set | callers):"]
    for index, group in enumerate(groups[:shown]):
        check_cancel(should_cancel, index)
        value, detail = describe_group(group, contexts, options.max_set_values)
        out.append(f"  {value} | {detail} | {group.count} | {group.possible} | {escape_text(_callers(group), 1024)}")
    if len(groups) > shown:
        out.append(f"  ... {len(groups) - shown} more values in the CSV and JSON exports")
    out += ["", "Call sites (address | caller | value | details | path | via):"]
    rows = view.rows
    for index, row in enumerate(rows[:shown]):
        check_cancel(should_cancel, index)
        value, detail = describe_fact(row.fact, contexts, options.max_set_values, MAX_TEXT)
        out.append(f"  {row.address:#x} | {escape_text(row.function_name)} | {value} | {detail} | "
                   f"{escape_text(path_text(row), 1024)} | {escape_text(row.via)}")
    if len(rows) > shown:
        out.append(f"  ... {len(rows) - shown} more rows in the CSV and JSON exports")
    summary = view.summary
    if summary.untraced:
        out += ["", "Not traced (reason | rows):"]
        for reason, count in summary.untraced[:MAX_REASONS]:
            out.append(f"  {escape_text(reason)} | {count}")
        if len(summary.untraced) > MAX_REASONS:
            out.append(f"  ... {len(summary.untraced) - MAX_REASONS} more reasons in the exports")
    if options.annotations:
        out += ["", "Annotations:"]
        for name, value in options.annotations:
            out.append(f"  {escape_text(name)}: {escape_text(value)}")
    out.append("")
    return "\n".join(out)
