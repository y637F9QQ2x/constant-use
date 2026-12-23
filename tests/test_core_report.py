"""The Markdown and plain-text reports."""

from __future__ import annotations

import pytest

from constant_use.core.aggregate import overview
from constant_use.core.errors import AnalysisCancelled
from constant_use.core.model import Fact, Hop, ParamInfo, Row, Target, TraceResult
from constant_use.core.render import ValueContext
from constant_use.core.report import ReportOptions, markdown_report, md_escape, path_text, plaintext_report

TARGET = Target(0x1000, "CreateFileInternal", "function", 0x1000)
PARAM = ParamInfo(1, "dwDesiredAccess", "uint32_t", 4)


def row(address, fact, *, function="caller", path=()):
    return Row(address, 0, function, len(path), path, "thunk j_X" if address == 0x30 else "", fact)


def result(rows, **fields):
    values = {"sites_visited": len(rows), "nodes_visited": 9, "cancelled": False, "truncated": False, "warnings": ()}
    values.update(fields)
    return TraceResult(tuple(rows), **values)


def sample():
    return result([
        row(0x20, Fact("constant", value=0x80000000, size=4)),
        row(0x10, Fact("constant", value=0, size=4)),
        row(0x30, Fact("set", values=(0, 1), size=4)),
        row(0x40, Fact("constant", value=0x80, size=4), path=(Hop(0x99, "CreateFileW", 1),)),
        row(0x50, Fact("untraced", reason="no direct callers: parameter 2 of CreateFile2")),
        row(0x60, Fact("untraced", reason="no direct callers: parameter 2 of CreateFile2")),
    ])


def test_sections_and_counts():
    text = markdown_report(TARGET, PARAM, sample(), {0x80000000: ValueContext(enum="GENERIC_READ")})
    assert text.startswith("# Constant Use: CreateFileInternal arg2\n")
    for heading in ("## Values", "## Call sites", "## Not traced"):
        assert f"\n{heading}\n" in text
    assert "## Annotations" not in text
    assert "- **Parameter:** arg2, dwDesiredAccess, type uint32\\_t" in text
    assert "- **Resolved:** 4 of 6 rows (67%)" in text
    assert "| 0x80000000 | signed -2147483648; GENERIC\\_READ | 1 | 0 | caller |" in text
    assert "| 0x0 |  | 1 | 1 | caller |" in text
    assert "| 0x40 | caller | 0x80 |  | CreateFileW (0x99, arg2) |  |" in text
    assert "| no direct callers: parameter 2 of CreateFile2 | 2 | 0x50, 0x60 |" in text
    call_sites = text.split("## Call sites")[1].split("## Not traced")[0]
    addresses = [line.split(" | ")[0] for line in call_sites.splitlines() if line.startswith("| 0x")]
    assert addresses == ["| 0x10", "| 0x20", "| 0x30", "| 0x40", "| 0x50", "| 0x60"]


def test_banners_warnings_notes_and_annotations():
    data = result([row(0x10, Fact("set", values=tuple(range(100)), size=4))], cancelled=True, truncated=True,
                  warnings=("more than 5 call sites; the rest were not traced",))
    options = ReportOptions(max_depth=5, max_set_values=8, annotations=(("Tags added", "1"),), exported="out.csv",
                            notes=("analysis is still running",))
    text = markdown_report(TARGET, ParamInfo(0, has_prototype=False), data, None, options)
    for needle in ("- **Cancelled:**", "- **Truncated:**", "- **Warning:** more than 5 call sites",
                   "- **Note:** 1 value sets have more members than shown (raise the Values Shown per Set setting)",
                   "- **Note:** analysis is still running", "- **Exported:** out.csv", "## Annotations",
                   "| Tags added | 1 |", "no prototype", "Wrapper levels:** 5"):
        assert needle in text, needle
    plain = plaintext_report(TARGET, PARAM, data, None, options)
    assert "Cancelled:" in plain and "Annotations:" in plain and "  Tags added: 1" in plain


def test_complete_traces_print_exact_counts():
    text = markdown_report(TARGET, PARAM, sample())
    for needle in ("- **Call sites visited:** 6\n", "- **Rows:** 6 at 6 addresses\n", "- **Distinct values:** 4\n"):
        assert needle in text, needle
    assert "at least" not in text and "or more addresses" not in text


@pytest.mark.parametrize("fields", [{"truncated": True}, {"cancelled": True}, {"truncated": True, "cancelled": True}])
def test_cut_short_traces_print_lower_bounds(fields):
    rows = sample().rows
    data = result(rows, **fields)
    text = markdown_report(TARGET, PARAM, data)
    for needle in ("- **Call sites visited:** at least 6\n", "- **Rows:** at least 6 at 6 or more addresses\n",
                   "- **Distinct values:** at least 4\n"):
        assert needle in text, needle
    plain = plaintext_report(TARGET, PARAM, data)
    for needle in ("Call sites visited: at least 6\n", "Rows: at least 6 at 6 or more addresses\n",
                   "Distinct values: at least 4\n"):
        assert needle in plain, needle


def test_no_rows():
    text = markdown_report(TARGET, PARAM, result([]))
    assert "No call sites of CreateFileInternal were found." in text and "## Values" not in text
    text = markdown_report(TARGET, PARAM, result([], cancelled=True))
    assert "cancelled before any call site" in text
    assert "No call sites of" in plaintext_report(TARGET, PARAM, result([]))


def test_the_display_cap_points_to_the_export():
    rows = [row(0x1000 + i, Fact("constant", value=i, size=4)) for i in range(30)]
    text = markdown_report(TARGET, PARAM, result(rows), None, ReportOptions(max_rows_shown=10))
    assert "Only the first 10 of 30 rows are shown; export the table (CSV or JSON) for all of them." in text
    assert "20 more values are in the CSV and JSON exports." in text
    plain = plaintext_report(TARGET, PARAM, result(rows), None, ReportOptions(max_rows_shown=10))
    assert "... 20 more rows in the CSV and JSON exports" in plain
    text = markdown_report(TARGET, PARAM, result(rows), None, ReportOptions(max_rows_shown="many"))
    assert "Only the first" not in text


def test_no_traced_values():
    text = markdown_report(TARGET, PARAM, result([row(0x10, Fact("untraced", reason="why"))]))
    assert "No value was traced." in text


def test_escaping_keeps_tables_intact():
    hostile = "a|b`c*d_e[f]g<script>h\\i#j\nk"
    rows = [Row(0x10, 0, hostile, 0, (Hop(1, hostile, 0),), hostile, Fact("untraced", reason=hostile))]
    text = markdown_report(Target(1, hostile, "function", 1), PARAM, result(rows))
    for line in text.splitlines():
        if line.startswith("| 0x"):
            assert line.count(" | ") == 5, line
    assert "<script>" not in text and "\\<script\\>" in text
    assert md_escape("a|b") == "a\\|b" and md_escape("x\ny") == "x\\\\x0ay" and md_escape(5) == "5"
    assert len(md_escape("z" * 1000)) == 256


def test_path_text():
    hops = (Hop(0x10, "Outer", 0), Hop(0x20, "Inner", 2))
    assert path_text(Row(1, 0, "f", 2, hops, "", Fact("constant"))) == "Outer (0x10, arg1) > Inner (0x20, arg3)"


def test_plaintext_report_sections():
    plain = plaintext_report(TARGET, PARAM, sample())
    for needle in ("Constant Use: CreateFileInternal arg2", "Values (value | rendering | count | in a set | callers):",
                   "Call sites (address | caller | value | details | path | via):", "Not traced (reason | rows):",
                   "  0x30 | caller | {0x0, 0x1} | one of 2 values |  | thunk j_X"):
        assert needle in plain, needle


def test_result_notes_and_uncounted_values_are_shown():
    data = result([row(0x10, Fact("constant", value=1, size=4))], notes=("2 values were left out",))
    text = markdown_report(TARGET, PARAM, data)
    assert "- **Note:** 2 values were left out" in text
    view = overview(data.rows, 64, max_groups=1)
    many = result([row(0x10 + i, Fact("constant", value=i, size=4)) for i in range(3)])
    text = markdown_report(TARGET, PARAM, many, view=overview(many.rows, 64, max_groups=1))
    assert "2 values were not counted under Values" in text and view.uncounted == 0


def test_capped_distinct_values_of_a_complete_trace_are_a_lower_bound():
    many = result([row(0x10 + i, Fact("constant", value=i, size=4)) for i in range(3)])
    text = markdown_report(TARGET, PARAM, many, view=overview(many.rows, 64, max_groups=1))
    assert "- **Distinct values:** at least 1\n" in text
    assert "- **Call sites visited:** at least" not in text and "or more addresses" not in text
    plain = plaintext_report(TARGET, PARAM, many, view=overview(many.rows, 64, max_groups=1))
    assert "Distinct values: at least 1\n" in plain
    exact = markdown_report(TARGET, PARAM, many, view=overview(many.rows, 64))
    assert "- **Distinct values:** 3\n" in exact


def test_a_given_overview_is_used_as_it_is():
    data = sample()
    view = overview(data.rows)
    assert markdown_report(TARGET, PARAM, data, view=view) == markdown_report(TARGET, PARAM, data)
    assert plaintext_report(TARGET, PARAM, data, view=view) == plaintext_report(TARGET, PARAM, data)
    empty = overview(())
    assert "No value was traced." in markdown_report(TARGET, PARAM, data, view=empty)


def test_reports_poll_for_cancellation():
    data = result([row(i, Fact("constant", value=i, size=4)) for i in range(3000)])
    for build in (markdown_report, plaintext_report):
        with pytest.raises(AnalysisCancelled):
            build(TARGET, PARAM, data, should_cancel=lambda: True)
        view = overview(data.rows)
        polls = []
        with pytest.raises(AnalysisCancelled):
            build(TARGET, PARAM, data, view=view, should_cancel=lambda: polls.append(1) or len(polls) > 2)


def test_report_cells_of_large_sets_keep_their_count():
    members = tuple((1 << 63) + i for i in range(500))
    text = markdown_report(TARGET, PARAM, result([row(0x10, Fact("set", values=members, size=8))]),
                           options=ReportOptions(max_set_values=500))
    line = next(line for line in text.splitlines() if line.startswith("| 0x10 |"))
    assert " more | one of 500 values |" in line


def test_the_plaintext_report_notes_values_and_reasons_left_out():
    from constant_use.core.report import MAX_REASONS
    rows = [row(0x1000 + i, Fact("constant", value=i, size=4)) for i in range(30)]
    plain = plaintext_report(TARGET, PARAM, result(rows), None, ReportOptions(max_rows_shown=10))
    assert "  ... 20 more values in the CSV and JSON exports" in plain
    complete = plaintext_report(TARGET, PARAM, result(rows[:5]), None, ReportOptions(max_rows_shown=10))
    assert "more values" not in complete
    untraced = [row(0x1000 + i, Fact("untraced", reason=f"reason {i}")) for i in range(MAX_REASONS + 7)]
    plain = plaintext_report(TARGET, PARAM, result(untraced))
    assert "  ... 7 more reasons in the exports" in plain
    plain = plaintext_report(TARGET, PARAM, result(untraced[:MAX_REASONS]))
    assert "more reasons" not in plain
