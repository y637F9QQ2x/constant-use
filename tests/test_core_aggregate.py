"""Distinct values, summaries and row ordering."""

from __future__ import annotations

import pytest

from constant_use.core import aggregate
from constant_use.core.aggregate import (MAX_CALLERS, POLL_ROWS, check_cancel, distinct_values, fact_sort_key,
                                         overview, sort_rows, summarize)
from constant_use.core.errors import AnalysisCancelled
from constant_use.core.model import Fact, Hop, Row


def row(address, value=None, *, kind="constant", function="f", depth=0, path=(), size=4, **fields):
    fact = Fact(kind, value=value, size=size, **fields)
    return Row(address, 0, function, depth, path, "", fact)


def test_counts_and_ordering():
    rows = [row(0x30, 1, function="a"), row(0x10, 1, function="b"), row(0x20, 0, function="c"),
            row(0x40, 2, function="a"), row(0x50, 2, function="a")]
    groups = distinct_values(rows)
    assert [(g.value, g.count) for g in groups] == [(1, 2), (2, 2), (0, 1)]
    assert groups[0].callers == ("b", "a") and groups[0].first_address == 0x10
    assert groups[1].callers == ("a",)


def test_set_members_count_as_possible():
    rows = [row(0x10, kind="set", values=(0, 1)), row(0x20, kind="set", values=(0, 1)), row(0x30, 1)]
    groups = distinct_values(rows)
    assert [(g.value, g.count, g.possible) for g in groups] == [(1, 1, 2), (0, 0, 2)]
    assert groups[0].fact.kind == "constant" and not groups[0].fact.pointer
    many = distinct_values([row(0x10, kind="set", values=tuple(range(1000)))], 64)
    assert len(many) == 64
    assert len(distinct_values([row(0x10, kind="set", values=tuple(range(100)))], 0)) == 64


def test_caller_overflow_is_counted():
    rows = [row(0x10 + i, 7, function=f"f{i}") for i in range(MAX_CALLERS + 5)]
    (group,) = distinct_values(rows)
    assert len(group.callers) == MAX_CALLERS and group.more_callers == 5 and group.count == MAX_CALLERS + 5


def test_other_kinds_are_grouped_and_untraced_rows_are_left_out():
    rows = [
        row(1, kind="not-in-set", values=(0,)), row(2, kind="not-in-set", values=(0,)),
        row(3, kind="range", ranges=((0, 9, 1),)), row(4, kind="stack-address", value=-8, label="v"),
        row(5, kind="global", value=1, label="g"), row(6, kind="call-result", label="foo"),
        row(7, kind="call-result", label="foo"), row(8, kind="untraced", reason="why"),
    ]
    groups = distinct_values(rows)
    assert [(g.kind, g.count) for g in groups] == [("not-in-set", 2), ("call-result", 2), ("range", 1),
                                                   ("stack-address", 1), ("global", 1)]
    assert groups[3].value == -8


def test_values_of_different_sizes_share_a_group():
    groups = distinct_values([row(1, 0xFF, size=1), row(2, 0xFF, size=4), row(3, 0x1FF, size=1)])
    assert [(g.value, g.count) for g in groups] == [(0xFF, 3)]


def test_summary():
    rows = [row(1, 1), row(1, 2, depth=1, path=(Hop(9, "w", 0),)), row(2, kind="untraced", reason="b"),
            row(3, kind="untraced", reason="a"), row(4, kind="untraced", reason="b"), row(5, kind="call-result")]
    summary = summarize(rows)
    assert summary.rows == 6 and summary.call_sites == 5 and summary.direct_sites == 5
    assert summary.kinds == (("constant", 2), ("call-result", 1), ("untraced", 3))
    assert summary.untraced == (("b", 2), ("a", 1))
    assert summary.resolved == 2 and summary.resolved_ratio == pytest.approx(1 / 3) and summary.max_depth_used == 1
    empty = summarize([])
    assert empty.rows == 0 and empty.resolved_ratio == 0.0


def test_sort_rows_is_deterministic():
    rows = [row(0x20, 1, function="b"), row(0x10, 3, function="a"), row(0x10, 2, function="c"),
            row(0x10, 2, function="c", depth=1, path=(Hop(5, "w", 1),))]
    assert [(r.address, r.fact.value, r.depth) for r in sort_rows(rows)] == [(0x10, 2, 0), (0x10, 3, 0), (0x10, 2, 1),
                                                                              (0x20, 1, 0)]
    assert [r.fact.value for r in sort_rows(rows, "value")] == [1, 2, 2, 3]
    assert [r.function_name for r in sort_rows(rows, "function")] == ["a", "b", "c", "c"]
    with pytest.raises(ValueError):
        sort_rows(rows, "size")


def test_fact_sort_keys():
    assert fact_sort_key(Fact("constant", value=5))[1] == 5
    assert fact_sort_key(Fact("set", values=(4, 2)))[1] == 2
    assert fact_sort_key(Fact("range", ranges=((-3, 3, 1),)))[1] == -3
    assert fact_sort_key(Fact("untraced", reason="r")) == (7, 0, "r")
    assert fact_sort_key(Fact("odd-kind"))[0] == 8


def test_counts_are_call_sites_and_phi_constants_count_in_a_set():
    hop_a, hop_b = (Hop(0x100, "W", 0),), (Hop(0x200, "W", 0),)
    rows = [row(0x10, 3, depth=1, path=hop_a), row(0x10, 3, depth=1, path=hop_b),  # a diamond: one call site
            row(0x20, 0), row(0x20, 1),  # a phi join of 0 and 1 at one call site and path
            row(0x30, 0), row(0x40, 0, depth=1, path=hop_a), row(0x40, kind="call-result", label="f", depth=1,
                                                                    path=hop_a)]
    groups = {g.value: (g.count, g.possible) for g in distinct_values(rows) if g.kind == "constant"}
    assert groups == {3: (1, 0), 0: (1, 2), 1: (0, 1)}


def test_a_value_passed_exactly_and_in_a_set_at_one_site_counts_once():
    rows = [row(0x10, 5), row(0x10, kind="set", values=(5, 6), depth=1, path=(Hop(1, "w", 0),))]
    groups = {g.value: (g.count, g.possible) for g in distinct_values(rows)}
    assert groups == {5: (1, 0), 6: (0, 1)}


def test_the_overview_caps_its_work_and_counts_the_rest(monkeypatch):
    rows = [row(0x10 + i, i) for i in range(10)] + [row(0x100, kind="set", values=tuple(range(100, 200)))]
    view = overview(rows, 64, max_groups=4)
    assert len(view.groups) == 4 and view.uncounted == 6 + 64
    assert view.summary.rows == 11 and [r.address for r in view.rows] == sorted(r.address for r in rows)
    assert overview(rows, 64, max_groups="many").uncounted == 0
    monkeypatch.setattr(aggregate, "MAX_COUNTED_MEMBERS", 10)
    capped = overview([row(1, kind="set", values=tuple(range(50)))], 64)
    assert len(capped.groups) == 10 and capped.uncounted == 40


def test_the_overview_polls_for_cancellation():
    rows = [row(i, i) for i in range(3000)]
    polls = []

    def should_cancel():
        polls.append(1)
        return len(polls) >= 3

    with pytest.raises(AnalysisCancelled):
        overview(rows, should_cancel=should_cancel)
    with pytest.raises(AnalysisCancelled):
        check_cancel(lambda: True, POLL_ROWS * 2)
    check_cancel(lambda: True, 1)  # asked only every POLL_ROWS rows
    check_cancel(None, 0)
