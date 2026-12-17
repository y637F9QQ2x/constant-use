"""Comment lines and tag texts, and how re-runs replace them."""

from __future__ import annotations

import os
import time

from constant_use.core.annotate import (MAX_LINE, PREFIX, comment_head, comment_lines, label, merge_comment,
                                        strip_comment, tag_data, tag_head)
from constant_use.core.model import MAX_TAG_DATA, Fact, Hop, Row
from constant_use.core.render import ValueContext


def row(value, address=0x10, path=(), **fields):
    return Row(address, 0, "caller", len(path), path, "", Fact("constant", value=value, size=4, **fields))


def test_one_line_per_value():
    lines = comment_lines([row(2), row(1), row(1)], "CreateFileW", "arg2")
    assert lines == [f"{PREFIX} CreateFileW arg2: 0x1", f"{PREFIX} CreateFileW arg2: 0x2"]


def test_lines_carry_details_and_paths():
    contexts = {0x80000000: ValueContext(enum="GENERIC_READ")}
    (line,) = comment_lines([row(0x80000000, path=(Hop(0x30, "Wrapper", 1),))], "T", "arg2", contexts)
    assert line == f"{PREFIX} T arg2: 0x80000000 (signed -2147483648; GENERIC_READ) via Wrapper"


def test_too_many_lines_end_with_a_count():
    lines = comment_lines([row(v) for v in range(20)], "T", "arg1", max_lines=8)
    assert len(lines) == 9 and lines[-1] == f"{PREFIX} T arg1: and 12 more values (see the report)"
    assert len(comment_lines([row(v) for v in range(3)], "T", "arg1", max_lines=0)) == 2


def test_lines_are_single_and_capped():
    (line,) = comment_lines([Row(1, 0, "c", 0, (), "", Fact("untraced", reason="x\ny" * 400))], "T\nX", "arg1")
    assert "\n" not in line and len(line) <= MAX_LINE and line.startswith(f"{PREFIX} T\\x0aX arg1:")


def test_merge_keeps_user_text_and_other_targets():
    existing = "\n".join(["my note", f"{PREFIX} T arg2: 0x1", f"{PREFIX} Other arg1: 0x5", "", ""])
    merged = merge_comment(existing, [f"{PREFIX} T arg2: 0x9"], "T", "arg2")
    assert merged.split("\n") == ["my note", f"{PREFIX} Other arg1: 0x5", f"{PREFIX} T arg2: 0x9"]
    assert merge_comment("", ["a"], "T", "arg2") == "a" and merge_comment(None, [], "T", "arg2") == ""
    assert merge_comment(5, ["a"], "T", "arg2") == "a"


def test_strip_removes_every_plugin_line():
    existing = "\n".join(["keep", f"{PREFIX} T arg2: 0x1", "also keep", f"{PREFIX} U arg1: 0x2", ""])
    assert strip_comment(existing) == "keep\nalso keep"
    assert strip_comment(f"{PREFIX} only") == "" and strip_comment(None) == ""


def test_tag_data_is_one_short_line_with_the_prefix():
    data = tag_data([row(v) for v in range(100)], "CreateFileW", "arg2")
    assert data.startswith(tag_head("CreateFileW", "arg2")) and len(data) <= MAX_TAG_DATA and "\n" not in data
    assert data.endswith("more)")
    assert tag_data([row(1), row(1), row(2)], "T", "arg1") == "T arg1: 0x1, 0x2"
    long_target = tag_data([row(1)], "x" * 300, "arg1")
    assert len(long_target) <= MAX_TAG_DATA and long_target.startswith(tag_head("x" * 300, "arg1"))
    assert tag_data([], "T", "arg1") == "T arg1:"


def test_labels_and_heads():
    assert label("a\nb") == "a\\x0ab" and label("") == "?" and label(None) == "?"
    assert comment_head("T", "arg1") == f"{PREFIX} T arg1:" and len(label("y" * 500)) == 80


def test_many_rows_at_one_call_site_are_deduplicated_in_linear_time():
    rows = [row(i % 50000, path=(Hop(i, "W", 0),)) for i in range(100000)]  # 100000 rows, 50000 distinct lines
    # CPU-time (process_time) algorithmic-regression guard, not a benchmark: load cannot flake it
    start = time.process_time()
    lines = comment_lines(rows, "T", "arg1")
    data = tag_data(rows, "T", "arg1")
    spent = time.process_time() - start
    if os.environ.get("CONSTANT_USE_PERF"):
        assert spent < 30  # with list lookups this took minutes
    assert len(lines) == 9 and lines[-1] == f"{PREFIX} T arg1: and {50000 - 8} more values (see the report)"
    assert data.endswith(" more)") and len(data) <= MAX_TAG_DATA


def test_duplicate_lines_are_counted_once():
    rows = [row(1), row(1), row(2), row(2), row(3)]
    assert comment_lines(rows, "T", "arg1", max_lines=1)[-1] == f"{PREFIX} T arg1: and 2 more values (see the report)"
    assert tag_data(rows, "T", "arg1") == "T arg1: 0x1, 0x2, 0x3"
