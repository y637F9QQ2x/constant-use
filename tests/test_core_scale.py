"""Work and memory at scale: large value sets, many rows, wide phi joins.

With CONSTANT_USE_PERF set, each test has a CPU bound of 30 seconds (it only
catches an algorithmic regression). Where memory was the problem, a
``tracemalloc`` bound is always checked.
"""

from __future__ import annotations

import json
import os
import time
import tracemalloc

from constant_use.core.aggregate import MAX_COUNTED_MEMBERS, overview
from constant_use.core.export import MAX_EXPORTED_MEMBERS_TOTAL, to_csv, to_json
from constant_use.core.model import OP_COPY, OP_SET, Fact, Limits, ParamInfo, Row, Target, TraceResult
from constant_use.core.report import markdown_report, plaintext_report
from constant_use.core.trace import _SET_WEIGHT, trace_parameter
from oracles import DictOracle

CPU_SECONDS = 30.0
MIB = 1024 * 1024
TARGET = Target(0x1000, "Target", "function", 0x1000)
PARAM = ParamInfo(0)


class Measure:
    """CPU time and the peak and current traced memory of the block (``trace`` turns tracemalloc on)."""

    def __init__(self, trace: bool = False) -> None:
        self.trace = trace
        self.peak = self.current = 0

    def __enter__(self) -> "Measure":
        if self.trace:
            tracemalloc.start()
        self.start = time.process_time()
        return self

    def __exit__(self, *exc) -> None:
        self.cpu = time.process_time() - self.start
        if self.trace:
            self.current, self.peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        if os.environ.get("CONSTANT_USE_PERF"):
            assert self.cpu < CPU_SECONDS


def test_many_call_sites_passing_one_huge_set_keep_little_memory():
    oracle = DictOracle()
    oracle.node("big", OP_SET, values=tuple(range(1 << 40, (1 << 40) + 65536)), size=8)
    for number in range(200):
        oracle.site(TARGET.key, 0x10 + number, 1, {0: "big"})
    with Measure(trace=True) as measured:
        result = trace_parameter(oracle, TARGET.key, 0)
        held = tracemalloc.get_traced_memory()[0]
    # before the members were capped, the 200 rows held 450 MiB
    assert held < 8 * MIB and measured.peak < 64 * MIB
    assert len(result.rows) == 200 and all(len(r.fact.values) == 64 and r.fact.set_size == 65536 for r in result.rows)


def distinct_member_rows(count: int, members: int, base: int = 0) -> tuple:
    return tuple(Row(0x1000 + i, 1, "caller", 0, (), "",
                     Fact("set", values=tuple(base + (i << 20) + j for j in range(members)), size=8))
                 for i in range(count))


def test_reports_and_exports_of_many_distinct_sets_are_bounded():
    rows = distinct_member_rows(10000, 64)
    result = TraceResult(rows, len(rows), 0, False, False, ())
    with Measure():
        view = overview(rows, 64)
        markdown = markdown_report(TARGET, PARAM, result, view=view)
        plaintext_report(TARGET, PARAM, result, view=view)
        document = json.loads(to_json(result, TARGET, PARAM, view=view))
        table = to_csv(result, view=view)
    assert len(view.groups) == 65536 and view.uncounted == 10000 * 64 - 65536
    assert f"{10000 * 64 - 65536} values were not counted" in markdown
    assert sum(len(row["values"]) for row in document["rows"]) == MAX_EXPORTED_MEMBERS_TOTAL
    assert len(document["values"]) == 65536 and table.count("\n") == 10001


def test_the_largest_sets_shown_do_not_blow_up_an_export():
    rows = distinct_member_rows(100, 4096, 1 << 63)
    result = TraceResult(rows, len(rows), 0, False, False, ())
    limits = Limits(max_set_values=4096)
    with Measure(trace=True) as measured:
        view = overview(rows, 4096)
        text = to_json(result, TARGET, PARAM, None, limits, view=view)
        table = to_csv(result, None, 4096, view=view)
    assert 100 * 4096 < MAX_COUNTED_MEMBERS and view.uncounted == 100 * 4096 - 65536  # more than 65536 values
    assert len(text) < 64 * MIB and len(table) < 16 * MIB and measured.peak < 256 * MIB
    document = json.loads(text)
    assert sum(len(row["values"]) for row in document["rows"]) == MAX_EXPORTED_MEMBERS_TOTAL
    assert document["rows"][-1]["values_more"] == 4096


# --------------------------------------------------------------------------- use-site constraints over large sets

MEMBERS = 65536
CONVERSIONS = 15
CONSTRAINTS = 4
CHUNK = _SET_WEIGHT // (1 + CONVERSIONS)
"""Members filtered per tick: a set under 15 conversions costs 16 times as much per member."""


def constrained_sets(count: int) -> DictOracle:
    """One argument: 4 range constraints (that allow every value) above 15 zero extensions above a phi of
    ``count`` sets of 65536 members (the shape that took seconds of CPU per set without a single poll)."""
    oracle = DictOracle()
    sets = [oracle.node(f"big{n}", OP_SET, values=tuple(range(n << 20, (n << 20) + MEMBERS)), size=8)
            for n in range(count)]
    previous = oracle.phi("sets", *sets)
    for number in range(CONVERSIONS):
        previous = oracle.copy(f"zx{number}", previous, transform="zx", from_size=8, size=8)
    for number in range(CONSTRAINTS):
        previous = oracle.node(f"use{number}", OP_COPY, children=(previous,), constraint="range",
                               ranges=((0, (1 << 64) - 1, 1),), size=8)
    oracle.site(TARGET.key, 0x10, 1, {0: previous})
    return oracle


def test_filtering_a_large_set_polls_once_per_chunk():
    oracle = constrained_sets(2)
    polls = []
    with Measure():
        result = trace_parameter(oracle, TARGET.key, 0, Limits(poll_every=1), should_cancel=lambda: polls.append(1))
    assert len(polls) >= 2 * CONSTRAINTS * (MEMBERS // CHUNK)  # one poll per chunk of every constraint
    assert not result.cancelled and len(result.rows) == 2
    assert all(row.fact.kind == "set" and row.fact.set_size == MEMBERS and not row.fact.truncated
               for row in result.rows)


def test_a_cancel_while_a_set_is_filtered_stops_before_the_other_sets():
    oracle = constrained_sets(8)
    above = 1 + CONVERSIONS + CONSTRAINTS  # the phi, the conversions and the constraints
    state = {"armed": False}

    def should_cancel():
        if oracle.calls["describe"] <= above:
            return False
        if not state["armed"]:  # the poll of the first set's own description
            state["armed"] = True
            return False
        return True  # the next poll: inside the filtering of the first set

    result = trace_parameter(oracle, TARGET.key, 0, Limits(poll_every=1), should_cancel=should_cancel)
    assert result.cancelled
    assert oracle.calls["describe"] == above + 1  # none of the other 7 sets was described
    (row,) = result.rows
    assert row.fact.kind == "set" and row.fact.truncated  # the unfinished filter is not claimed as exact


def test_filtering_large_sets_counts_against_the_total_node_budget():
    """The work of filtering is charged to ``max_total_nodes`` (one node per chunk), so that budget bounds a phi of
    many large constrained sets: the trace stops inside the first set and describes none of the others."""
    above = 1 + CONVERSIONS + CONSTRAINTS
    per_set = CONSTRAINTS * (MEMBERS // CHUNK)  # the chunks of one set
    oracle = constrained_sets(2)
    result = trace_parameter(oracle, TARGET.key, 0)
    assert result.nodes_visited == above + 2 + 2 * per_set and not result.truncated
    oracle = constrained_sets(8)
    limits = Limits(max_total_nodes=above + 1 + per_set // 2)
    result = trace_parameter(oracle, TARGET.key, 0, limits)
    assert result.truncated and not result.cancelled and result.nodes_visited == limits.max_total_nodes
    assert result.warnings == (f"the analysis budget of {limits.max_total_nodes} IL nodes was used up; the rest "
                               "was not traced",)
    assert oracle.calls["describe"] == above + 1  # none of the other 7 sets was described
    (row,) = result.rows
    assert row.fact.kind == "set" and row.fact.truncated and row.fact.set_size == MEMBERS
    # a budget used up before a set is filtered: the set is kept as it is, marked truncated, never claimed exact
    oracle = constrained_sets(1)
    (row,) = trace_parameter(oracle, TARGET.key, 0, Limits(max_total_nodes=above + 1)).rows
    assert row.fact.kind == "set" and row.fact.truncated


def test_filtering_still_drops_what_the_constraints_rule_out():
    oracle = DictOracle()
    oracle.node("big", OP_SET, values=tuple(range(MEMBERS)), size=4)
    previous = "big"
    for number in range(CONVERSIONS):
        previous = oracle.copy(f"sx{number}", previous, transform="sx", from_size=2, size=4)
    previous = oracle.node("in_range", OP_COPY, children=(previous,), constraint="range",
                           ranges=((-16, 15, 1),), signed=True, size=4)
    previous = oracle.node("not_in_set", OP_COPY, children=(previous,), constraint="not-in-set",
                           values=(0, 0xFFFFFFFF), size=4)
    oracle.site(TARGET.key, 0x10, 1, {0: previous})
    (row,) = trace_parameter(oracle, TARGET.key, 0, Limits(max_set_values=4096)).rows
    expected = sorted({(v - 0x10000 if v & 0x8000 else v) & 0xFFFFFFFF for v in range(MEMBERS)
                       if -16 <= (v - 0x10000 if v & 0x8000 else v) <= 15 and v not in (0, 0xFFFF)})
    assert row.fact.values == tuple(expected) and row.fact.set_size == 30
