"""Work and memory at scale: large value sets, many rows, wide phi joins.

Each test has a CPU bound of 30 seconds (it only catches an algorithmic
regression) and, where memory was the problem, a ``tracemalloc`` bound.
"""

from __future__ import annotations

import json
import os
import time
import tracemalloc

from constant_use.core.aggregate import MAX_COUNTED_MEMBERS, overview
from constant_use.core.export import MAX_EXPORTED_MEMBERS_TOTAL, to_csv, to_json
from constant_use.core.model import OP_SET, Fact, Limits, ParamInfo, Row, Target, TraceResult
from constant_use.core.report import markdown_report, plaintext_report
from constant_use.core.trace import trace_parameter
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
