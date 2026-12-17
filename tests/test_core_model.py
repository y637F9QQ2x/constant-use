"""The data model: limits validation and immutability."""

from __future__ import annotations

import dataclasses

import pytest

from constant_use.core.model import (DEFAULT_LIMITS, KINDS, OPS, RESOLVED_KINDS, TRANSFORMS, ExprInfo, Fact, Hop,
                                     Limits, ParamInfo, Row, Site, Target, TraceResult)


@pytest.mark.parametrize("field, bad", [
    ("max_depth", -1), ("max_depth", 17), ("max_depth", True), ("max_depth", 2.0),
    ("max_sites", 0), ("max_sites", 200001), ("max_rows", 0), ("max_rows", 500001),
    ("max_nodes_per_argument", 0), ("max_nodes_per_argument", 70000), ("max_total_nodes", 0),
    ("max_total_nodes", 60_000_000), ("max_set_values", 0), ("max_set_values", 4097), ("poll_every", 0),
    ("poll_every", "1"),
])
def test_limits_validation(field, bad):
    with pytest.raises(ValueError, match=field):
        Limits(**{field: bad})


def test_default_limits():
    assert DEFAULT_LIMITS == Limits(3, 20000, 50000, 4096, 2_000_000, 64, 256)
    assert Limits(max_depth=16, max_sites=200000, max_set_values=4096).max_depth == 16


@pytest.mark.parametrize("value", [
    Limits(), Fact("constant"), Hop(1, "f", 0), Row(1, 2, "f", 0, (), "", Fact("constant")), Site(1, 2, "f", None),
    TraceResult((), 0, 0, False, False, ()), Target(1, "t", "function", 1), ParamInfo(0), ExprInfo("const"),
])
def test_records_are_frozen(value):
    field = dataclasses.fields(value)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(value, field, None)


def test_constants_and_labels():
    assert "const" in OPS and len(OPS) == 11 and TRANSFORMS == ("", "zx", "sx", "trunc")
    assert RESOLVED_KINDS < set(KINDS) and "untraced" in KINDS
    assert ParamInfo(1).label == "arg2" and ParamInfo(0, label_text="rcx").label == "rcx"
