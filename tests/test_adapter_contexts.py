"""The adapter's value rendering: values past the lookup cap, Windows predefined keys and pseudo handles."""

from __future__ import annotations

import pytest

from constant_use import bn_adapter as adapter
from constant_use.core.errors import AnalysisCancelled
from constant_use.core.model import Fact, ParamInfo, Row, TraceResult
from ilgraph import ILGraph


@pytest.fixture
def graph():
    return ILGraph()


def test_values_past_the_context_cap_are_counted(graph, monkeypatch):
    def rows_of(count):
        return tuple(Row(i, 0, "f", 0, (), "", Fact("constant", value=i, size=8)) for i in range(count))

    result = TraceResult(rows_of(5000), 1, 1, False, False, ())
    assert adapter.contexts_left_out(result, ParamInfo(0)) == (5000 - 4096, False)
    assert adapter.contexts_left_out(TraceResult(rows_of(4096), 1, 1, False, False, ()), ParamInfo(0)) == (0, False)
    sets = (Row(1, 0, "f", 0, (), "", Fact("set", values=tuple(range(4000)), size=8)),
            Row(2, 0, "f", 0, (), "", Fact("set", values=tuple(range(3000, 4200)), size=8)))
    assert adapter.contexts_left_out(TraceResult(sets, 1, 1, False, False, ()), ParamInfo(0),
                                     max_set_values=5000) == (4200 - 4096, False)
    monkeypatch.setattr(adapter, "MAX_UNRENDERED_COUNTED", 10)
    assert adapter.contexts_left_out(result, ParamInfo(0)) == (10, True)
    with pytest.raises(AnalysisCancelled):
        adapter.contexts_left_out(result, ParamInfo(0), should_cancel=lambda: True)


@pytest.mark.parametrize("type_text, size, value, name", [
    ("HKEY", 8, 0xFFFFFFFF80000002, "HKEY_LOCAL_MACHINE"),
    ("HKEY", 4, 0x80000001, "HKEY_CURRENT_USER"),
    ("HKEY", 8, 0xFFFFFFFF80000007, "HKEY_CURRENT_USER_LOCAL_SETTINGS"),
    ("HANDLE", 8, 0xFFFFFFFFFFFFFFFF, "INVALID_HANDLE_VALUE / current process"),
    ("HANDLE", 8, 0xFFFFFFFFFFFFFFFE, "current thread"),
    ("HANDLE", 4, 0xFFFFFFFA, "current thread effective token"),
])
def test_contexts_name_windows_predefined_keys_and_pseudo_handles(graph, type_text, size, value, name):
    rows = (Row(1, 0, "f", 0, (), "", Fact("constant", value=value, size=size)),)
    result = TraceResult(rows, 1, 1, False, False, ())
    param = ParamInfo(0, "hKey", type_text, size, pointer=True)
    assert adapter.value_contexts(graph.bv, result, param)[value].enum == name


@pytest.mark.parametrize("type_text, value", [("HKEY", 0x80000002), ("PHKEY", 0xFFFFFFFF80000002),
                                              ("HANDLE", 0xFFFFFFFFFFFFFFFD), ("uint64_t", 0xFFFFFFFFFFFFFFFF)])
def test_pseudo_handle_names_need_the_exact_type_and_value(graph, type_text, value):
    rows = (Row(1, 0, "f", 0, (), "", Fact("constant", value=value, size=8)),)
    param = ParamInfo(0, "h", type_text, 8)
    assert value not in adapter.value_contexts(graph.bv, TraceResult(rows, 1, 1, False, False, ()), param)


def test_an_enumeration_parameter_is_not_read_as_a_pseudo_handle(graph):
    rows = (Row(1, 0, "f", 0, (), "", Fact("constant", value=0xFFFFFFFFFFFFFFFF, size=8)),)
    param = ParamInfo(0, "h", "HANDLE", 8, enum_name="E", enum_members=(("ALL", 0xFFFFFFFFFFFFFFFF),))
    assert adapter.value_contexts(graph.bv, TraceResult(rows, 1, 1, False, False, ()), param)[
        0xFFFFFFFFFFFFFFFF].enum == "ALL"

