"""CSV and JSON exports."""

from __future__ import annotations

import csv
import io
import json

import pytest

from constant_use.core import export
from constant_use.core.aggregate import overview
from constant_use.core.errors import AnalysisCancelled
from constant_use.core.export import CSV_COLUMNS, JSON_FORMAT, JSON_VERSION, MAX_CELL, guard_cell, to_csv, to_json
from constant_use.core.model import Fact, Hop, Limits, ParamInfo, Row, Target, TraceResult
from constant_use.core.render import ValueContext

TARGET = Target(0x1000, "CreateFileW", "function", 0x1000)
PARAM = ParamInfo(1, "dwDesiredAccess", "DWORD", 4, False, False, "", (), True)


def result(rows, **fields):
    values = {"sites_visited": len(rows), "nodes_visited": 3, "cancelled": False, "truncated": False, "warnings": ()}
    values.update(fields)
    return TraceResult(tuple(rows), **values)


def rows():
    return [
        Row(0x20, 1, "=cmd|' /C calc'!A0", 1, (Hop(0x99, "Wrap", 1),), "thunk j_X",
            Fact("constant", value=0xFFFFFFFF, size=4)),
        Row(0x10, 1, "caller", 0, (), "", Fact("set", values=tuple(range(5000)), size=4)),
        Row(0x30, 1, "caller", 0, (), "", Fact("range", ranges=((-1, 5, 1),), signed=True)),
        Row(0x40, 1, "caller", 0, (), "", Fact("stack-address", value=-0x28, label="var_28")),
        Row(0x50, 1, "caller", 0, (), "", Fact("global", value=0x10, size=4, label="g", note="may change")),
        Row(0x60, 1, "\u3042caller", 0, (), "", Fact("untraced", reason="+danger")),
    ]


def parse(text):
    return list(csv.reader(io.StringIO(text)))


def test_csv_round_trip_with_exact_columns():
    contexts = {0xFFFFFFFF: ValueContext(symbol="sym", string="s", string_kind="ascii", enum="ALL")}
    table = parse(to_csv(result(rows()), contexts))
    assert tuple(table[0]) == CSV_COLUMNS and len(table) == 7
    assert all(len(line) == len(CSV_COLUMNS) for line in table)
    record = dict(zip(CSV_COLUMNS, table[2]))
    assert record["call_site"] == "0x20" and record["caller"].startswith("'=cmd") and record["depth"] == "1"
    assert record["path"] == "Wrap (0x99, arg2)" and record["via"] == "thunk j_X" and record["kind"] == "constant"
    assert record["value_hex"] == "0xffffffff" and record["value_signed"] == "-1" and record["size"] == "4"
    assert (record["string"], record["symbol"], record["enum"]) == ("s", "sym", "ALL")
    assert record["rendered"].startswith("0xffffffff (signed -1")
    members = dict(zip(CSV_COLUMNS, table[1]))
    assert members["values"].endswith("+904 more") and members["value_hex"] == ""
    ranges = dict(zip(CSV_COLUMNS, table[3]))
    assert ranges["ranges"] == "'-1:5:1"
    stack = dict(zip(CSV_COLUMNS, table[4]))
    assert stack["value_hex"] == "'-0x28"
    glob = dict(zip(CSV_COLUMNS, table[5]))
    assert glob["value_signed"] == "16" and glob["reason"] == "may change"
    untraced = dict(zip(CSV_COLUMNS, table[6]))
    assert untraced["reason"] == "'+danger" and untraced["caller"] == "\u3042caller"


def test_the_formula_guard():
    for text in ("=1", "+1", "-1", "@x", "\tx", "\rx"):
        assert guard_cell(text) == "'" + text
    assert guard_cell("ok=1") == "ok=1" and guard_cell("") == ""


def test_csv_without_contexts_and_deterministic():
    data = result(rows())
    assert to_csv(data) == to_csv(data)
    assert to_csv(result([])).splitlines() == [",".join(CSV_COLUMNS)]


def test_json_document():
    contexts = {0xFFFFFFFF: ValueContext(symbol="sym", enum="ALL")}
    document = json.loads(to_json(result(rows(), warnings=("w",)), TARGET, PARAM, contexts, Limits(max_depth=5)))
    assert document["format"] == JSON_FORMAT and document["version"] == JSON_VERSION == 1
    assert document["target"] == {"name": "CreateFileW", "kind": "function", "address": 0x1000,
                                  "address_hex": "0x1000"}
    assert document["parameter"]["number"] == 2 and document["parameter"]["label"] == "arg2"
    assert document["limits"]["max_depth"] == 5 and document["summary"]["warnings"] == ["w"]
    assert document["summary"]["rows"] == 6 and document["summary"]["kinds"]["constant"] == 1
    first = document["rows"][0]
    assert first["call_site"] == 0x10 and len(first["values"]) == 4096 and first["values_more"] == 904
    constant = document["rows"][1]
    assert constant["value"] == 0xFFFFFFFF and constant["value_hex"] == "0xffffffff" and constant["enum"] == "ALL"
    assert constant["path"] == [{"address": 0x99, "address_hex": "0x99", "function": "Wrap", "parameter": 1}]
    stack = document["rows"][3]
    assert stack["value"] == -0x28 and stack["value_hex"] == "-0x28"
    assert document["values"][0]["value_hex"] is not None
    assert {v["kind"] for v in document["values"]} >= {"constant", "range", "stack-address", "global"}


def test_json_is_deterministic_and_keeps_non_ascii():
    data = result(rows())
    text = to_json(data, TARGET, PARAM)
    assert text == to_json(data, TARGET, PARAM) and "\u3042caller" in text and text.endswith("\n")
    text.encode("utf-8")


def test_json_escapes_hostile_names():
    hostile = Target(1, "bad\ud800name\u202e\x00", "function", 1)
    text = to_json(result([]), hostile, PARAM)
    document = json.loads(text)
    assert document["target"]["name"] == "bad\\ud800name\\x00"
    text.encode("utf-8")


def test_the_csv_values_cell_keeps_whole_members_and_the_real_count():
    members = tuple(0xD910DDD76215F679 + i for i in range(4096))
    data = result([Row(0x10, 1, "c", 0, (), "", Fact("set", values=members, size=8, total=70000))])
    record = dict(zip(CSV_COLUMNS, parse(to_csv(data, None, 4096))[1]))
    cell = record["values"]
    shown = cell.split(" +")[0].split(" ")
    assert len(cell) <= MAX_CELL and all(len(member) == 18 for member in shown)
    assert cell.endswith(f" +{70000 - len(shown)} more")
    document = json.loads(to_json(data, TARGET, PARAM))
    assert len(document["rows"][0]["values"]) == 4096 and document["rows"][0]["values_more"] == 70000 - 4096


def test_an_export_writes_a_bounded_number_of_members(monkeypatch):
    monkeypatch.setattr(export, "MAX_EXPORTED_MEMBERS_TOTAL", 100)
    rows_ = [Row(0x10 + i, 1, "c", 0, (), "", Fact("set", values=tuple(range(64)), size=4)) for i in range(3)]
    document = json.loads(to_json(result(rows_), TARGET, PARAM))
    assert [len(r["values"]) for r in document["rows"]] == [64, 36, 0]
    assert [r["values_more"] for r in document["rows"]] == [0, 28, 64]
    cells = [dict(zip(CSV_COLUMNS, line))["values"] for line in parse(to_csv(result(rows_)))[1:]]
    assert cells[1].endswith(" +28 more") and cells[2] == "64 more"


def test_exports_carry_notes_and_poll_for_cancellation():
    data = result(rows(), notes=("a note",))
    document = json.loads(to_json(data, TARGET, PARAM))
    assert document["summary"]["notes"] == ["a note"] and document["summary"]["values_uncounted"] == 0
    many = result([Row(i, 1, "c", 0, (), "", Fact("constant", value=i, size=4)) for i in range(3000)])
    view = overview(many.rows)
    for build in (lambda **k: to_csv(many, **k), lambda **k: to_json(many, TARGET, PARAM, **k)):
        with pytest.raises(AnalysisCancelled):
            build(should_cancel=lambda: True)
        polls = []
        with pytest.raises(AnalysisCancelled):
            build(view=view, should_cancel=lambda: polls.append(1) or len(polls) > 2)
