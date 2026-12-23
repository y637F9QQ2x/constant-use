"""The tracer: values at call sites, SSA walks, wrapper expansion, limits, cancellation and hostile oracles."""

from __future__ import annotations

import os
import time
import tracemalloc
from collections import Counter

import pytest

from constant_use.core import trace as trace_module
from constant_use.core.aggregate import distinct_values
from constant_use.core.errors import AnalysisCancelled
from constant_use.core.model import (KIND_CALL, KIND_CONSTANT, KIND_GLOBAL, KIND_NOT_IN_SET, KIND_RANGE, KIND_SET,
                                     KIND_STACK, KIND_UNTRACED, MAX_CONSTRAINTS, MAX_PHI_CHILDREN, MAX_RANGES,
                                     MAX_SET_INPUT, MAX_TRANSFORMS, OP_CALL, OP_CONST, OP_COPY,
                                     OP_GLOBAL, OP_NOT_IN_SET, OP_PARAM, OP_PHI, OP_RANGE, OP_SET, OP_STACK,
                                     OP_UNKNOWN, ExprInfo, Fact, Limits, Site)
from constant_use.core.trace import ParamRef, clean_text, sanitize, trace_parameter, trace_value, transform_fact
from oracles import DictOracle

TARGET = 0x1000


def one_site(oracle: DictOracle, handle, *, index: int = 0, address: int = 0x2010, caller: int = 0x2000):
    oracle.names.setdefault(caller, f"caller_{caller:x}")
    oracle.site(TARGET, address, caller, {index: handle})


def facts(result):
    return [row.fact for row in result.rows]


# --------------------------------------------------------------------------- one level


def test_a_constant_at_the_call_site():
    oracle = DictOracle()
    one_site(oracle, oracle.const("c", 0x80, 4))
    result = trace_parameter(oracle, TARGET, 0)
    (row,) = result.rows
    assert row.fact == Fact(KIND_CONSTANT, value=0x80, size=4)
    assert (row.address, row.function, row.function_name, row.depth, row.path, row.via) == \
        (0x2010, 0x2000, "caller_2000", 0, (), "")
    assert result.sites_visited == 1 and not result.cancelled and not result.truncated and result.warnings == ()


def test_constants_are_masked_to_their_size_and_keep_the_pointer_flag():
    oracle = DictOracle()
    one_site(oracle, oracle.const("c", -1, 4, pointer=True, label="lbl", note="from data"))
    (fact,) = facts(trace_parameter(oracle, TARGET, 0))
    assert fact.value == 0xFFFFFFFF and fact.pointer and fact.label == "lbl" and fact.note == "from data"


@pytest.mark.parametrize("op, kind", [(OP_SET, KIND_SET), (OP_NOT_IN_SET, KIND_NOT_IN_SET)])
def test_value_sets_are_kept_as_sets(op, kind):
    oracle = DictOracle()
    one_site(oracle, oracle.node("s", op, values=(1, 0, 1, 2 ** 64 + 5), size=1))
    (fact,) = facts(trace_parameter(oracle, TARGET, 0))
    assert fact.kind == kind and fact.values == (0, 1, 5) and fact.size == 1


def test_ranges_are_kept_as_ranges():
    oracle = DictOracle()
    one_site(oracle, oracle.node("r", OP_RANGE, ranges=((-128, 127, 1),), signed=True, size=1))
    (fact,) = facts(trace_parameter(oracle, TARGET, 0))
    assert fact.kind == KIND_RANGE and fact.ranges == ((-128, 127, 1),) and fact.signed


def test_stack_call_and_global_kinds():
    oracle = DictOracle()
    oracle.site(TARGET, 0x10, 1, {0: oracle.node("s", OP_STACK, value=-0x28, label="var_28")})
    oracle.site(TARGET, 0x20, 1, {0: oracle.node("c", OP_CALL, label="GetMask")})
    oracle.site(TARGET, 0x30, 1, {0: oracle.node("g", OP_GLOBAL, value=0x1_0000_0010, size=4, label="g_flags")})
    oracle.site(TARGET, 0x40, 1, {0: oracle.node("g2", OP_GLOBAL, label="g_unknown")})
    stack, call, glob, unknown = facts(trace_parameter(oracle, TARGET, 0))
    assert stack.kind == KIND_STACK and stack.value == -0x28 and stack.label == "var_28"
    assert call.kind == KIND_CALL and call.reason == "return value of GetMask"
    assert glob.kind == KIND_GLOBAL and glob.value == 0x10 and glob.note == "may change at run time"
    assert unknown.kind == KIND_GLOBAL and unknown.value is None


def test_a_call_without_a_label_and_an_unknown_without_a_note():
    oracle = DictOracle()
    oracle.site(TARGET, 0x10, 1, {0: oracle.node("c", OP_CALL)})
    oracle.site(TARGET, 0x20, 1, {0: oracle.node("u", OP_UNKNOWN)})
    call, unknown = facts(trace_parameter(oracle, TARGET, 0))
    assert call.reason == "return value of an unknown function"
    assert unknown.kind == KIND_UNTRACED and unknown.reason == "unknown expression"


def test_a_copy_chain_is_followed():
    oracle = DictOracle()
    oracle.const("c", 7)
    oracle.copy("b", "c", note="via rsi")
    oracle.copy("a", "b")
    one_site(oracle, "a")
    (fact,) = facts(trace_parameter(oracle, TARGET, 0))
    assert fact.value == 7 and fact.note == "via rsi"


def test_a_phi_of_two_constants_gives_two_rows_at_one_site():
    oracle = DictOracle()
    oracle.const("zero", 0)
    oracle.const("one", 1)
    oracle.phi("rbx3", "zero", "one")
    one_site(oracle, "rbx3")
    result = trace_parameter(oracle, TARGET, 0)
    assert [r.fact.value for r in result.rows] == [0, 1]
    assert {r.address for r in result.rows} == {0x2010}


def test_a_phi_loop_ends_at_the_seen_set():
    oracle = DictOracle()
    oracle.const("x1", 0)
    oracle.phi("x2", "x1", "x3")
    oracle.copy("x3", "x2")  # x3 = x2: a copy loop through the phi
    one_site(oracle, "x2")
    result = trace_parameter(oracle, TARGET, 0)
    assert [r.fact.value for r in result.rows] == [0]
    assert result.nodes_visited == 4


def test_an_arithmetic_loop_uses_the_range_of_the_arithmetic_node():
    oracle = DictOracle()
    oracle.const("x1", 0)
    oracle.node("x3", OP_RANGE, ranges=((1, 100, 1),))  # x3 = x2 + 1: BN's possible values
    oracle.phi("x2", "x1", "x3")
    one_site(oracle, "x2")
    kinds = [f.kind for f in facts(trace_parameter(oracle, TARGET, 0))]
    assert kinds == [KIND_CONSTANT, KIND_RANGE]


def test_the_same_node_under_different_transforms_is_visited_twice():
    oracle = DictOracle()
    oracle.const("c", 0x80, 1)
    oracle.copy("zx", "c", transform="zx", from_size=1, size=4)
    oracle.copy("sx", "c", transform="sx", from_size=1, size=4)
    oracle.phi("p", "zx", "sx")
    one_site(oracle, "p")
    assert [f.value for f in facts(trace_parameter(oracle, TARGET, 0))] == [0x80, 0xFFFFFF80]


def test_transforms_apply_to_sets_and_note_ranges():
    oracle = DictOracle()
    oracle.node("s", OP_SET, values=(0x7F, 0x80), size=1)
    oracle.node("r", OP_RANGE, ranges=((0, 0x80, 1),), size=1)
    oracle.copy("sx_s", "s", transform="sx", from_size=1, size=2)
    oracle.copy("sx_r", "r", transform="sx", from_size=1, size=2)
    oracle.site(TARGET, 0x10, 1, {0: "sx_s"})
    oracle.site(TARGET, 0x20, 1, {0: "sx_r"})
    set_fact, range_fact = facts(trace_parameter(oracle, TARGET, 0))
    assert set_fact.values == (0x7F, 0xFF80) and set_fact.size == 2
    assert range_fact.ranges == ((0, 0x80, 1),) and range_fact.note == "range before sign extension"
    assert range_fact.size == 1  # the bounds are the ones before the conversion, so is the size


def test_too_many_conversions_in_a_row_stop_the_walk():
    oracle = DictOracle()
    oracle.const("c0", 1)
    for index in range(1, 20):
        oracle.copy(f"c{index}", f"c{index - 1}", transform="zx", from_size=4, size=8)
    one_site(oracle, "c19")
    (fact,) = facts(trace_parameter(oracle, TARGET, 0))
    assert fact.kind == KIND_UNTRACED and fact.reason == "too many value conversions in a row" and fact.truncated


# --------------------------------------------------------------------------- wrappers


def wrapper_chain(levels: int, constant: int = 0x40):
    """TARGET <- W1 <- W2 ... <- Wn; each wrapper passes its parameter 1 on; the outermost caller passes a constant."""
    oracle = DictOracle()
    inner = TARGET
    for level in range(1, levels + 1):
        wrapper = level * 0x100
        oracle.names[wrapper] = f"W{level}"
        oracle.param(f"p{level}", wrapper, 1, label="arg2")
        oracle.site(inner, wrapper + 0x10, wrapper, {1: f"p{level}"})
        inner = wrapper
    oracle.names[0x9000] = "Outer"
    oracle.site(inner, 0x9010, 0x9000, {1: oracle.const("outer_value", constant)})
    return oracle


def test_a_wrapper_parameter_is_followed_one_level():
    oracle = wrapper_chain(1)
    (row,) = trace_parameter(oracle, TARGET, 1).rows
    assert row.fact.value == 0x40 and row.depth == 1 and row.address == 0x9010 and row.function_name == "Outer"
    assert [(hop.address, hop.function_name, hop.parameter) for hop in row.path] == [(0x110, "W1", 1)]


def test_three_wrapper_levels_keep_the_path_outermost_first():
    oracle = wrapper_chain(3)
    (row,) = trace_parameter(oracle, TARGET, 1, Limits(max_depth=3)).rows
    assert row.depth == 3 and row.fact.value == 0x40
    assert [hop.function_name for hop in row.path] == ["W3", "W2", "W1"]
    assert [hop.address for hop in row.path] == [0x310, 0x210, 0x110]


def test_the_wrapper_level_limit_is_a_reason():
    oracle = wrapper_chain(3)
    (row,) = trace_parameter(oracle, TARGET, 1, Limits(max_depth=2)).rows
    assert row.fact.kind == KIND_UNTRACED and row.depth == 2 and row.address == 0x310
    assert row.fact.reason == "wrapper level limit: parameter 2 of W3 (raise the Wrapper Levels setting)"
    (row,) = trace_parameter(oracle, TARGET, 1, Limits(max_depth=0)).rows
    assert row.fact.reason.startswith("wrapper level limit: parameter 2 of W1") and row.depth == 0


def test_self_recursion_is_cut():
    oracle = DictOracle()
    oracle.names[TARGET] = "Recursive"
    oracle.param("p", TARGET, 0)
    oracle.site(TARGET, 0x1010, TARGET, {0: "p"})  # Recursive calls itself with its own parameter
    oracle.site(TARGET, 0x2010, 0x2000, {0: oracle.const("c", 9)})
    result = trace_parameter(oracle, TARGET, 0)
    reasons = [f.reason for f in facts(result)]
    assert reasons == ["recursion via Recursive (parameter 1)", ""]
    assert result.rows[1].fact.value == 9


def test_mutual_recursion_is_cut():
    oracle = DictOracle()
    oracle.names.update({0x100: "A", 0x200: "B"})
    oracle.param("pa", 0x100, 0)
    oracle.param("pb", 0x200, 0)
    oracle.site(TARGET, 0x110, 0x100, {0: "pa"})  # A calls TARGET with its parameter
    oracle.site(0x100, 0x210, 0x200, {0: "pb"})  # B calls A with its parameter
    oracle.site(0x200, 0x120, 0x100, {0: "pa"})  # A calls B with its parameter
    (row,) = trace_parameter(oracle, TARGET, 0, Limits(max_depth=8)).rows
    assert row.fact.reason == "recursion via A (parameter 1)" and [h.function_name for h in row.path] == ["B", "A"]


def test_a_wrapper_without_callers_is_a_reason():
    oracle = DictOracle()
    oracle.names[0x100] = "Exported"
    oracle.site(TARGET, 0x110, 0x100, {2: oracle.param("p", 0x100, 2)})
    (row,) = trace_parameter(oracle, TARGET, 2).rows
    assert row.fact.reason == ("no direct callers: parameter 3 of Exported (exported, callback or indirect call)")
    assert row.address == 0x110 and row.depth == 0


def test_a_missing_argument_is_a_reason():
    oracle = DictOracle()
    oracle.site(TARGET, 0x10, 1, {0: oracle.const("c", 1)})
    (row,) = trace_parameter(oracle, TARGET, 3).rows
    assert row.fact.reason == "argument not available at this call"


def test_transforms_of_a_parameter_apply_to_the_values_of_the_callers():
    oracle = DictOracle()
    oracle.names[0x100] = "W"
    oracle.param("p", 0x100, 0, note="low byte")
    oracle.copy("sx", "p", transform="sx", from_size=1, size=4)
    oracle.site(TARGET, 0x110, 0x100, {0: "sx"})
    oracle.site(0x100, 0x9010, 0x9000, {0: oracle.const("c", 0x80, 1)})
    oracle.site(0x100, 0x9020, 0x9000, {0: oracle.node("s", OP_SET, values=(0x7F, 0xFF), size=1)})
    oracle.site(0x100, 0x9030, 0x9000, {0: oracle.node("u", OP_UNKNOWN, note="opaque")})
    constant, members, unknown = facts(trace_parameter(oracle, TARGET, 0))
    assert constant.value == 0xFFFFFF80 and constant.size == 4 and "low byte" in constant.note
    assert members.values == (0x7F, 0xFFFFFFFF)
    assert unknown.kind == KIND_UNTRACED and unknown.reason == "opaque" and unknown.size == 0


def test_a_diamond_expands_each_wrapper_once():
    oracle = DictOracle()
    oracle.names[0x100] = "W"
    oracle.param("p", 0x100, 0)
    oracle.site(TARGET, 0x110, 0x100, {0: "p"})
    oracle.site(TARGET, 0x120, 0x100, {0: "p"})  # W calls TARGET twice with its parameter
    oracle.site(0x100, 0x9010, 0x9000, {0: oracle.const("c", 3)})
    result = trace_parameter(oracle, TARGET, 0)
    assert oracle.listed[0x100] == 1
    assert [(r.fact.value, r.path[0].address) for r in result.rows] == [(3, 0x110), (3, 0x120)]


def test_a_memoized_cut_keeps_its_note():
    oracle = DictOracle()
    oracle.names.update({0x100: "W", 0x200: "Exported"})
    oracle.param("p", 0x100, 0)
    oracle.param("q", 0x200, 0)
    oracle.site(TARGET, 0x110, 0x100, {0: "p"})
    oracle.site(TARGET, 0x120, 0x100, {0: "p"})
    oracle.site(0x100, 0x210, 0x200, {0: "q"})
    result = trace_parameter(oracle, TARGET, 0)
    assert [r.fact.reason.split(":")[0] for r in result.rows] == ["no direct callers"] * 2


# --------------------------------------------------------------------------- the measured CreateFileInternal shape


def kernelbase_oracle():
    """CreateFileInternal argument 2 (index 1): 7 direct constants, 4 wrappers, CreateFileW with 18 callers."""
    oracle = DictOracle()
    oracle.names[TARGET] = "CreateFileInternal"
    direct = (0, 0, 0, 0, 0x80, 0xC0000000, 0xC0000000)
    for number, value in enumerate(direct):
        caller = 0x2000 + number * 0x100
        oracle.names[caller] = f"Caller{number}"
        oracle.site(TARGET, caller + 0x10, caller, {1: oracle.const(f"d{number}", value)})
    for number, name in enumerate(("CreateFileA", "CreateFileW", "CreateFile2", "CreateFile3")):
        wrapper = 0x3000 + number * 0x100
        oracle.names[wrapper] = name
        oracle.param(f"{name}.arg2", wrapper, 1, label="arg2")
        argument = f"{name}.arg2"
        if name == "CreateFileW":  # rdx#1 = rsi#1 = arg2#0
            oracle.copy("rsi#1", argument)
            oracle.copy("rdx#1", "rsi#1")
            argument = "rdx#1"
        oracle.site(TARGET, wrapper + 0x20, wrapper, {1: argument})
    w_values = (0, 0x80000000, 0x40010000, 0x40000000, 0xA0000000, 0x20000, 0x80, 0x100)
    for number in range(18):
        caller = 0x5000 + number * 0x100
        oracle.names[caller] = f"UserOfW{number}"
        handle = oracle.node(f"w{number}", OP_CALL, label="GetMask") if number == 17 else \
            oracle.const(f"w{number}", w_values[number % 8])
        oracle.site(0x3100, caller + 0x30, caller, {1: handle})
    return oracle


def test_the_measured_create_file_internal_shape():
    result = trace_parameter(kernelbase_oracle(), TARGET, 1, Limits(max_depth=3))
    direct = [r for r in result.rows if r.depth == 0 and r.fact.kind == KIND_CONSTANT]
    assert len(direct) == 7 and sorted(r.fact.value for r in direct) == [0, 0, 0, 0, 0x80, 0xC0000000, 0xC0000000]
    through_w = [r for r in result.rows if r.path and r.path[0].function_name == "CreateFileW"]
    assert len(through_w) == 18 and sum(r.fact.kind == KIND_CONSTANT for r in through_w) == 17
    assert all(r.depth == 1 and r.path[0].address == 0x3120 and r.path[0].parameter == 1 for r in through_w)
    stopped = sorted(r.function_name for r in result.rows if r.fact.reason.startswith("no direct callers"))
    assert stopped == ["CreateFile2", "CreateFile3", "CreateFileA"]
    assert result.sites_visited == 11 + 18 and len(result.rows) == 7 + 3 + 18


# --------------------------------------------------------------------------- limits, cancellation, progress


def many_sites(count: int) -> DictOracle:
    oracle = DictOracle()
    for number in range(count):
        oracle.site(TARGET, 0x10000 + number, 1, {0: oracle.const(f"c{number}", number)})
    return oracle


def test_the_call_site_limit_truncates_and_names_the_setting():
    result = trace_parameter(many_sites(50), TARGET, 0, Limits(max_sites=20))
    assert len(result.rows) == 20 and result.sites_visited == 20 and result.truncated
    assert result.warnings == ("more than 20 call sites; the rest were not traced (raise the Call Site Limit setting)",)


def test_the_row_limit_truncates():
    result = trace_parameter(many_sites(50), TARGET, 0, Limits(max_rows=10))
    assert len(result.rows) == 10 and result.truncated and "more than 10 rows" in result.warnings[0]


def test_the_row_limit_also_caps_wrapper_expansions():
    oracle = DictOracle()
    oracle.param("p", 0x100, 0)
    for number in range(5):
        oracle.site(TARGET, 0x110 + number, 0x100, {0: "p"})
    for number in range(5):
        oracle.site(0x100, 0x9000 + number, 0x9000, {0: oracle.const(f"c{number}", number)})
    result = trace_parameter(oracle, TARGET, 0, Limits(max_rows=12))
    # rows found through a wrapper count once per level (the wrapper's own rows, then each copy)
    assert len(result.rows) == 7 and result.truncated and result.warnings == ("more than 12 rows; the rest were not "
                                                                              "traced",)


def test_the_node_budget_per_argument():
    oracle = DictOracle()
    oracle.const("leaf", 1)
    previous = "leaf"
    for number in range(50):
        previous = oracle.copy(f"n{number}", previous)
    one_site(oracle, previous)
    result = trace_parameter(oracle, TARGET, 0, Limits(max_nodes_per_argument=10))
    (fact,) = facts(result)
    assert fact.reason == "budget: more than 10 IL nodes for one argument" and fact.truncated and result.truncated


def test_the_total_node_budget_stops_the_trace():
    oracle = many_sites(30)
    result = trace_parameter(oracle, TARGET, 0, Limits(max_total_nodes=5))
    assert len(result.rows) == 5 and result.truncated and "budget of 5 IL nodes" in result.warnings[0]


def test_cancellation_stops_with_partial_rows():
    polls = []

    def should_cancel():
        polls.append(1)
        return len(polls) >= 3

    result = trace_parameter(many_sites(100), TARGET, 0, Limits(poll_every=4), should_cancel=should_cancel)
    assert result.cancelled and 0 < len(result.rows) < 100 and not result.truncated


def test_a_failing_cancel_callback_counts_as_cancel():
    def broken():
        raise RuntimeError("no")

    result = trace_parameter(many_sites(10), TARGET, 0, Limits(poll_every=1), should_cancel=broken)
    assert result.cancelled and result.rows == ()


def test_progress_is_reported_and_a_failing_callback_is_dropped():
    seen = []
    trace_parameter(many_sites(10), TARGET, 0, Limits(poll_every=2), progress=lambda s, r: seen.append((s, r)))
    assert seen and seen[-1] == (10, 10)

    def broken(sites, rows):
        raise ValueError("display failed")

    result = trace_parameter(many_sites(10), TARGET, 0, Limits(poll_every=1), progress=broken)
    assert len(result.rows) == 10


def test_analysis_cancelled_from_the_oracle_is_a_cancel():
    for method in ("call_sites", "argument", "describe", "function_name"):
        oracle = wrapper_chain(1)
        oracle.fail[method] = AnalysisCancelled("stop")
        result = trace_parameter(oracle, TARGET, 1)
        assert result.cancelled, method


def test_cancelling_while_iterating_the_call_sites():
    class Sites:
        def __iter__(self):
            yield Site(1, 2, "f", "h")
            raise AnalysisCancelled("stop")

    oracle = DictOracle()
    oracle.const("c", 1)
    oracle.args[("h", 0)] = "c"
    oracle.call_sites = lambda key: Sites()
    result = trace_parameter(oracle, TARGET, 0)
    assert result.cancelled and [r.fact.value for r in result.rows] == [1]


# --------------------------------------------------------------------------- hostile oracles


@pytest.mark.parametrize("method", ["argument", "describe"])
@pytest.mark.parametrize("error", [ValueError, MemoryError, RecursionError, KeyError])
def test_oracle_exceptions_become_untraced_rows(method, error):
    oracle = DictOracle()
    one_site(oracle, oracle.const("c", 1))
    oracle.fail[method] = error("boom")
    (fact,) = facts(trace_parameter(oracle, TARGET, 0))
    assert fact.kind == KIND_UNTRACED and fact.reason == f"analysis error: {error.__name__}"


def test_a_failing_call_site_listing_is_a_row():
    oracle = DictOracle()
    oracle.names[TARGET] = "Target"
    oracle.fail["call_sites"] = MemoryError()
    (row,) = trace_parameter(oracle, TARGET, 0).rows
    assert row.fact.reason == "analysis error: MemoryError while listing the callers of Target"
    assert row.address == TARGET


def test_a_listing_that_fails_halfway_keeps_the_rows_before():
    class Sites:
        def __iter__(self):
            yield Site(0x10, 2, "f", "h")
            raise RecursionError("deep")

    oracle = DictOracle()
    oracle.const("c", 1)
    oracle.args[("h", 0)] = "c"
    oracle.call_sites = lambda key: Sites()
    reasons = [f.reason for f in facts(trace_parameter(oracle, "key", 0))]
    assert reasons[0] == "" and reasons[1].startswith("analysis error: RecursionError while listing the callers of")


def test_a_failing_function_name_falls_back_to_the_address():
    oracle = wrapper_chain(1)
    oracle.fail["function_name"] = ValueError()
    (row,) = trace_parameter(oracle, TARGET, 1, Limits(max_depth=0)).rows
    assert "parameter 2 of sub_100" in row.fact.reason
    oracle = DictOracle()
    oracle.fail["function_name"] = ValueError()
    oracle.param("p", "string-key", 0)
    oracle.site(TARGET, 1, "string-key", {0: "p"})
    (row,) = trace_parameter(oracle, TARGET, 0, Limits(max_depth=0)).rows
    assert "of function 'string-key'" in row.fact.reason


def test_unusable_call_sites_are_skipped_with_a_warning():
    oracle = DictOracle()
    oracle.sites[TARGET] = [None, Site("x", 1, "f", "h"), Site(5, [1], "f", "h"), object()]
    result = trace_parameter(oracle, TARGET, 0)
    assert result.rows == () and result.truncated
    assert result.warnings == ("a call site with unreadable analysis data was skipped",)


def test_call_site_attributes_that_raise_are_skipped():
    class Exploding:
        @property
        def address(self):
            raise RuntimeError("bad")

    oracle = DictOracle()
    oracle.sites[TARGET] = [Exploding()]
    assert trace_parameter(oracle, TARGET, 0).rows == ()


@pytest.mark.parametrize("info, reason", [
    ("not an ExprInfo", "analysis data of the wrong type"),
    (ExprInfo("bogus"), "unrecognized analysis data"),
    (ExprInfo(None), "unrecognized analysis data"),
    (ExprInfo(OP_CONST, value=True), "constant without a value"),
    (ExprInfo(OP_CONST, value="5"), "constant without a value"),
    (ExprInfo(OP_SET, values=()), "value set without members"),
    (ExprInfo(OP_SET, values="1,2"), "value set without members"),
    (ExprInfo(OP_RANGE, ranges=((1, 2),)), "value range without bounds"),
    (ExprInfo(OP_PARAM, function=1, index=-1), "parameter reference without a function or index"),
    (ExprInfo(OP_PARAM, function=[1], index=0), "parameter reference without a function or index"),
    (ExprInfo(OP_PARAM, function=1, index=True), "parameter reference without a function or index"),
    (ExprInfo(OP_COPY, children=()), "copy without a source"),
    (ExprInfo(OP_COPY, children="h"), "copy without a source"),
    (ExprInfo(OP_PHI, children=[]), "phi join without sources"),
    (ExprInfo(OP_COPY, children=("h",), transform="rotate"), "unrecognized value conversion"),
])
def test_hostile_answers_become_unknown_and_truncated(info, reason):
    node = sanitize(info)
    assert node.op == OP_UNKNOWN and node.note == reason and node.truncated


def test_sanitize_masks_and_caps_fields():
    node = sanitize(ExprInfo(OP_CONST, key=[1], size=-4, value=2 ** 200 + 3, label="a\x00b\u202ec" * 100,
                             note=7, from_size=99, truncated=True))
    assert node.op == OP_CONST and node.key is None and node.size == 0 and node.value == 3
    assert node.label == ("abc" * 100)[:256] and node.note == "" and node.from_size == 0 and node.truncated
    node = sanitize(ExprInfo(OP_STACK, value=2 ** 64 - 0x28))
    assert node.value == -0x28 and not node.truncated
    node = sanitize(ExprInfo(OP_SET, values=[1, True, "x", 2 ** 70 + 1]))
    assert node.values == (1, 1) and node.truncated
    node = sanitize(ExprInfo(OP_RANGE, ranges=[(0, 1, 1), (0, 2 ** 64, 1), "x"], signed=False))
    assert node.ranges == ((0, 1, 1),) and node.truncated
    node = sanitize(ExprInfo(OP_RANGE, ranges=((-1, 5, 1),), signed=False))
    assert node.op == OP_UNKNOWN
    node = sanitize(ExprInfo(OP_PHI, children=tuple(range(MAX_PHI_CHILDREN + 5))))
    assert len(node.children) == MAX_PHI_CHILDREN and node.truncated
    node = sanitize(ExprInfo(OP_CONST, value=1, values=None, ranges=None, children=None, index=None))
    assert not node.truncated
    node = sanitize(ExprInfo(OP_CONST, value=1, values=5, ranges=5, children=5, size=True, index="x"))
    assert node.truncated


def test_huge_sets_are_capped():
    node = sanitize(ExprInfo(OP_SET, values=range(200000)))
    assert node.op == OP_UNKNOWN  # a range object is not an accepted container
    node = sanitize(ExprInfo(OP_SET, values=tuple(range(70000))))
    assert len(node.values) == 65536 and node.truncated


def test_hostile_answers_never_escape_the_tracer():
    oracle = DictOracle()
    oracle.nodes["huge_phi"] = ExprInfo(OP_PHI, children=tuple(f"leaf{i % 7}" for i in range(100000)))
    for number in range(7):
        oracle.const(f"leaf{number}", number)
    oracle.nodes["bools"] = ExprInfo(OP_CONST, value=True, size=True)
    oracle.nodes["huge"] = ExprInfo(OP_CONST, value=2 ** 200, size=-5)
    oracle.nodes["unknown_op"] = ExprInfo("MLIL_SOMETHING")
    oracle.nodes["dangling_copy"] = ExprInfo(OP_COPY, children=("nowhere",))
    for number, handle in enumerate(("huge_phi", "bools", "huge", "unknown_op", "dangling_copy")):
        oracle.site(TARGET, 0x10 + number, 1, {0: handle})
    result = trace_parameter(oracle, TARGET, 0)
    by_site = {}
    for row in result.rows:
        by_site.setdefault(row.address, []).append(row.fact)
    assert sorted(f.value for f in by_site[0x10]) == list(range(7)) and all(f.truncated for f in by_site[0x10])
    assert by_site[0x11][0].reason == "constant without a value"
    assert by_site[0x12][0].value == 0  # 2**200 masked to 8 bytes
    assert by_site[0x13][0].reason == "unrecognized analysis data"
    assert by_site[0x14][0].reason == "analysis error: KeyError"


# --------------------------------------------------------------------------- the variable-at-a-line mode


def test_trace_value_reports_rows_at_the_line_and_follows_parameters():
    oracle = DictOracle()
    oracle.names[0x100] = "Handler"
    oracle.const("five", 5)
    oracle.param("p", 0x100, 1)
    oracle.phi("x", "five", "p")
    oracle.site(0x100, 0x9010, 0x9000, {1: oracle.const("c", 6)}, name="Main")
    result = trace_value(oracle, "x", 0x100, "Handler", 0x140)
    local, outer = result.rows
    assert (local.address, local.function_name, local.depth, local.fact.value) == (0x140, "Handler", 0, 5)
    assert (outer.address, outer.function_name, outer.depth, outer.fact.value) == (0x9010, "Main", 1, 6)
    assert [(h.address, h.function_name, h.parameter) for h in outer.path] == [(0x140, "Handler", 1)]
    # x = phi(5, the parameter): at the line, 5 is one of several values, and so is 6 from Main
    assert local.joined and outer.joined
    assert {g.value: (g.count, g.possible) for g in distinct_values(result.rows)} == {5: (0, 1), 6: (0, 1)}
    (limited,) = trace_value(oracle, "p", 0x100, "Handler", 0x140, Limits(max_depth=0)).rows
    assert limited.fact.reason.startswith("wrapper level limit")


def test_trace_value_stops_at_the_row_limit_and_on_cancel():
    oracle = DictOracle()
    for number in range(5):
        oracle.const(f"c{number}", number)
    oracle.phi("x", *[f"c{n}" for n in range(5)])
    assert len(trace_value(oracle, "x", 1, "f", 2, Limits(max_rows=2)).rows) == 2
    result = trace_value(oracle, "x", 1, "f", 2, Limits(poll_every=1), should_cancel=lambda: True)
    assert result.cancelled


# --------------------------------------------------------------------------- arguments and helpers


def test_argument_validation():
    oracle = DictOracle()
    with pytest.raises(ValueError):
        trace_parameter(oracle, TARGET, -1)
    with pytest.raises(ValueError):
        trace_parameter(oracle, TARGET, True)
    with pytest.raises(ValueError):
        trace_parameter(oracle, TARGET, 256)
    with pytest.raises(TypeError):
        trace_parameter(oracle, [TARGET], 0)
    with pytest.raises(TypeError):
        trace_parameter(oracle, TARGET, 0, limits="fast")
    with pytest.raises(TypeError):
        trace_value(oracle, "h", 1, "f", "0x10")
    with pytest.raises(TypeError):
        trace_value(oracle, "h", {}, "f", 0x10)


def test_clean_text_and_transform_fact():
    assert clean_text("a\nb\u2028c\u200fd") == "abcd" and clean_text(5) == ""
    fact = Fact(KIND_STACK, value=-8, label="v")
    assert transform_fact(fact, ()) is fact
    noted = transform_fact(fact, (), ("n",), True)
    assert noted.note == "n" and noted.truncated
    moved = transform_fact(fact, (("trunc", 8, 4),))
    assert moved.value == -8 and moved.size == 0  # a stack address is not converted
    glob = transform_fact(Fact(KIND_GLOBAL, value=0x1FF, size=2), (("trunc", 2, 1),))
    assert glob.value == 0xFF and glob.size == 1
    ref = ParamRef(1, 0, "arg1", (), (), False)
    assert ref.index == 0


def test_an_endless_listing_of_unusable_sites_ends_at_the_cap():
    def endless(key):
        while True:
            yield None

    oracle = DictOracle()
    oracle.call_sites = endless
    result = trace_parameter(oracle, TARGET, 0, Limits(max_sites=50))
    assert result.rows == () and result.sites_visited == 50 and result.truncated
    assert "more than 50 call sites" in result.warnings[-1]


# --------------------------------------------------------------------------- results do not depend on site order


def order_graph(edges, reverse):
    """``edges`` = (callee, caller, constant or None for the caller's own parameter 1); sites listed in order."""
    oracle = DictOracle()
    for callee, caller, _value in edges:
        for function in (callee, caller):
            oracle.names[function] = function
            oracle.param(f"{function}.p", function, 0)
    sites = [(callee, 0x100 * (number + 1), caller, value) for number, (callee, caller, value) in enumerate(edges)]
    for callee, address, caller, value in (reversed(sites) if reverse else sites):
        handle = f"{caller}.p" if value is None else oracle.const(f"c{address:x}", value)
        oracle.site(callee, address, caller, {0: handle})
    return oracle


def row_set(result):
    return Counter((r.address, tuple(h.function_name for h in r.path), r.fact.kind, r.fact.value,
                    r.fact.reason.split(" (")[0]) for r in result.rows)


def test_rows_do_not_depend_on_the_order_of_the_call_sites():
    edges = [("T", "A", None), ("T", "B", None), ("A", "W", None), ("A", "D", 7), ("B", "W", None),
             ("W", "A", None), ("W", "C", 5)]
    first = trace_parameter(order_graph(edges, False), "T", 0, Limits(max_depth=4))
    second = trace_parameter(order_graph(edges, True), "T", 0, Limits(max_depth=4))
    assert row_set(first) == row_set(second)
    rows = row_set(first)
    assert rows[(0x400, ("A", "W", "B"), KIND_CONSTANT, 7, "")] == 1  # T <- B <- W <- A <- D passes 7
    cuts = {key for key in rows if key[2] == KIND_UNTRACED}
    assert cuts == {(0x300, ("A", "W", "B"), KIND_UNTRACED, None, "recursion via W"),
                    (0x600, ("W", "A"), KIND_UNTRACED, None, "recursion via A")}


def test_a_recursion_cut_on_one_path_is_not_reused_on_another():
    edges = [("T", "A", None), ("T", "C", None), ("A", "B", None), ("C", "B", None), ("B", "A", None),
             ("A", "D", 9), ("B", "Outer", 7)]
    for reverse in (False, True):
        rows = row_set(trace_parameter(order_graph(edges, reverse), "T", 0, Limits(max_depth=6)))
        assert rows[(0x600, ("A", "B", "C"), KIND_CONSTANT, 9, "")] == 1, reverse  # T <- C <- B <- A <- D
        assert rows[(0x700, ("B", "C"), KIND_CONSTANT, 7, "")] == 1, reverse


# --------------------------------------------------------------------------- bounded work and memory


class PhiChain:
    """phi_i = phi(phi_{i+1}, leaf_0 ... leaf_1022): each pop of a phi pushes 1024 entries (made on demand)."""

    LEAVES = tuple(("leaf", number) for number in range(MAX_PHI_CHILDREN - 1))

    def call_sites(self, key):
        return [Site(0x10, 1, "f", "site")]

    def argument(self, handle, index):
        return ("phi", 0)

    def describe(self, handle):
        if handle[0] == "phi":
            return ExprInfo(OP_PHI, key=handle, children=(("phi", handle[1] + 1),) + self.LEAVES)
        return ExprInfo(OP_CONST, key=handle, value=handle[1], size=4)

    def function_name(self, key):
        return "f"


def test_the_walk_stack_never_outgrows_the_budget():
    tracemalloc.start()
    try:
        # CPU-time (process_time) algorithmic-regression guard, not a benchmark: load cannot flake it
        start = time.process_time()
        result = trace_parameter(PhiChain(), TARGET, 0)
        elapsed = time.process_time() - start
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 16 * 1024 * 1024  # unbounded, the stack held ~4 million entries (350 MiB)
    if os.environ.get("CONSTANT_USE_PERF"):
        assert elapsed < 30
    assert result.rows[-1].fact.reason == "budget: more than 4096 IL nodes for one argument"
    assert all(row.fact.kind == KIND_UNTRACED for row in result.rows)  # only phis were popped: no leaf
    small = trace_parameter(PhiChain(), TARGET, 0, Limits(max_nodes_per_argument=3))
    assert [r.fact.reason for r in small.rows] == ["budget: more than 3 IL nodes for one argument"]


def test_trimming_the_stack_keeps_the_results():
    oracle = DictOracle()
    for number in range(20):
        oracle.const(f"leaf{number}", number)
    oracle.phi("inner", *[f"leaf{n}" for n in range(10, 20)])
    oracle.phi("outer", "inner", *[f"leaf{n}" for n in range(10)])
    one_site(oracle, "outer")
    for budget in range(1, 24):
        values = [f.value for f in facts(trace_parameter(oracle, TARGET, 0, Limits(max_nodes_per_argument=budget)))]
        walked = ([] if budget < 2 else list(range(10, 20))[:budget - 2]) + \
            ([] if budget < 13 else list(range(10))[:budget - 12])
        assert values[:len(walked)] == walked, budget
        assert (len(values) == len(walked) + 1) == (budget < 22), budget  # the 'budget' row while work is left


def test_set_rows_keep_only_the_shown_members_and_share_them():
    oracle = DictOracle()
    oracle.node("big", OP_SET, values=tuple(range(0, 2 * 65536, 2)), size=4)
    for number in range(50):
        oracle.site(TARGET, 0x10 + number, 1, {0: "big"})
    result = trace_parameter(oracle, TARGET, 0, Limits(max_set_values=8))
    found = [row.fact for row in result.rows]
    assert all(f.values == (0, 2, 4, 6, 8, 10, 12, 14) and f.total == 65536 and f.set_size == 65536 for f in found)
    assert len({id(f.values) for f in found}) == 1  # one shared tuple for every row
    whole = trace_parameter(oracle, TARGET, 0, Limits(max_set_values=4096)).rows[0].fact
    assert len(whole.values) == 4096 and whole.total == 65536


def test_capped_sets_keep_their_count_through_conversions():
    oracle = DictOracle()
    oracle.node("s", OP_SET, values=tuple(range(300)), size=1)
    oracle.copy("sx", "s", transform="sx", from_size=1, size=4)
    oracle.copy("tr", "s", transform="trunc", from_size=1, size=1)
    oracle.site(TARGET, 0x10, 1, {0: "sx"})
    oracle.site(TARGET, 0x20, 1, {0: "tr"})
    widened, cut = facts(trace_parameter(oracle, TARGET, 0, Limits(max_set_values=4)))
    assert widened.values == (0, 1, 2, 3) and widened.set_size == 256 and widened.size == 4
    assert cut.values == (0, 1, 2, 3) and cut.set_size == 256 and "count before the conversion" in cut.note


def test_a_value_set_budget_over_all_rows(monkeypatch):
    monkeypatch.setattr(trace_module, "MAX_SET_MEMBERS", 100)
    oracle = DictOracle()
    for number in range(5):
        oracle.node(f"s{number}", OP_SET, values=tuple(range(number, number + 64)), size=4)
        oracle.site(TARGET, 0x10 + number, 1, {0: f"s{number}"})
    result = trace_parameter(oracle, TARGET, 0)
    assert [len(f.values) for f in facts(result)] == [64, 64, 16, 16, 16]
    assert all(f.set_size == 64 for f in facts(result)) and result.truncated
    assert "later sets keep only their 16 smallest members" in result.warnings[0]


def test_a_large_set_polls_for_cancellation():
    oracle = DictOracle()
    oracle.node("big", OP_SET, values=tuple(range(65536)), size=4)
    for number in range(20):
        oracle.site(TARGET, 0x10 + number, 1, {0: "big"})
    polls = []
    trace_parameter(oracle, TARGET, 0, should_cancel=lambda: polls.append(1))
    assert len(polls) >= 20 * 64 // 256  # each 65536-member set counts as 64 IL nodes


def test_copying_wrapper_rows_polls_for_cancellation():
    oracle = DictOracle()
    oracle.names[0x100] = "W"
    oracle.param("p", 0x100, 0)
    oracle.copy("zx", "p", transform="zx", from_size=4, size=8)
    oracle.site(TARGET, 0x110, 0x100, {0: "zx"})
    oracle.site(TARGET, 0x120, 0x100, {0: "zx"})
    for number in range(500):
        oracle.site(0x100, 0x9000 + number, 0x9000, {0: oracle.const(f"c{number}", number)})
    assert len(trace_parameter(oracle, TARGET, 0).rows) == 1000
    polls = []

    def should_cancel():
        polls.append(1)
        return len(polls) >= 1800  # inside the copy of the stored rows for the second call

    result = trace_parameter(oracle, TARGET, 0, Limits(poll_every=1), should_cancel=should_cancel)
    assert result.cancelled and 500 <= len(result.rows) < 1000


# --------------------------------------------------------------------------- not-in-set under conversions


def test_a_not_in_set_survives_extensions_but_not_truncation():
    gone = transform_fact(Fact(KIND_NOT_IN_SET, values=(0x100,), size=2), (("trunc", 2, 1),))
    assert gone.kind == KIND_UNTRACED and gone.reason.startswith("any value") and "not {0x100}" in gone.note
    kept = transform_fact(Fact(KIND_NOT_IN_SET, values=(0, 0x80), size=1), (("sx", 1, 4),))
    assert (kept.kind, kept.values, kept.size) == (KIND_NOT_IN_SET, (0, 0xFFFFFF80), 4)
    vacuous = transform_fact(Fact(KIND_NOT_IN_SET, values=(0x100,), size=2), (("zx", 1, 4),))
    assert vacuous.kind == KIND_UNTRACED  # a 1-byte value is never 0x100: nothing is excluded
    narrowing = transform_fact(Fact(KIND_NOT_IN_SET, values=(1,), size=4), (("zx", 4, 2),))
    assert narrowing.kind == KIND_UNTRACED
    capped = transform_fact(Fact(KIND_NOT_IN_SET, values=(1, 0x100), size=2, total=5), (("zx", 1, 4),))
    assert capped.values == (1,) and capped.total == 4
    oracle = DictOracle()
    oracle.node("n", OP_NOT_IN_SET, values=(0x100,), size=2)
    oracle.copy("t", "n", transform="trunc", from_size=2, size=1)
    one_site(oracle, "t")
    assert facts(trace_parameter(oracle, TARGET, 0))[0].kind == KIND_UNTRACED


# --------------------------------------------------------------------------- use-site constraints


def constrained(oracle, handle, child, **constraint):
    return oracle.node(handle, OP_COPY, children=(child,), **constraint)


def test_a_use_site_exclusion_drops_phi_members_and_caller_values():
    oracle = DictOracle()
    oracle.names[0x100] = "W"
    oracle.const("zero", 0)
    oracle.param("p", 0x100, 0)
    oracle.phi("x", "zero", "p")
    constrained(oracle, "use", "x", constraint="not-in-set", values=(0,), size=4)
    oracle.site(TARGET, 0x110, 0x100, {0: "use"})
    oracle.site(0x100, 0x9010, 0x9000, {0: oracle.const("c0", 0)})
    oracle.site(0x100, 0x9020, 0x9000, {0: oracle.const("c5", 5)})
    oracle.site(0x100, 0x9030, 0x9000, {0: oracle.node("r", OP_CALL, label="Get")})
    result = trace_parameter(oracle, TARGET, 0)
    assert [(r.address, r.fact.kind, r.fact.value) for r in result.rows] == [(0x9020, KIND_CONSTANT, 5),
                                                                             (0x9030, KIND_CALL, None)]
    assert result.rows[1].fact.note == "possible values at the use: not {0x0}"
    assert result.notes == ("2 values found by the walk were left out because Binary Ninja's possible values at "
                            "the use rule them out",)
    limited = trace_parameter(oracle, TARGET, 0, Limits(max_depth=0)).rows
    assert limited[0].fact.reason.startswith("wrapper level limit")
    assert limited[0].fact.note == "possible values at the use: not {0x0}"


def test_every_caller_value_ruled_out_is_a_reason():
    oracle = DictOracle()
    oracle.names[0x100] = "W"
    oracle.param("p", 0x100, 0)
    constrained(oracle, "use", "p", constraint="not-in-set", values=(0,), size=4)
    oracle.site(TARGET, 0x110, 0x100, {0: "use"})
    oracle.site(0x100, 0x9010, 0x9000, {0: oracle.const("c0", 0)})
    (row,) = trace_parameter(oracle, TARGET, 0).rows
    assert row.fact.reason == "the values from the callers are ruled out at the use: parameter 1 of W"


def test_a_use_site_range_filters_constants_and_sets():
    oracle = DictOracle()
    oracle.const("three", 3)
    oracle.const("twenty", 20)
    oracle.node("s", OP_SET, values=(1, 2, 30), size=4)
    oracle.node("far", OP_SET, values=(40, 50), size=4)
    oracle.node("wide", OP_RANGE, ranges=((0, 100, 1),), size=4)
    oracle.phi("x", "three", "twenty", "s", "far", "wide")
    constrained(oracle, "use", "x", constraint="range", ranges=((0, 15, 1), (90, 99, 1)), size=4)
    one_site(oracle, "use")
    found = facts(trace_parameter(oracle, TARGET, 0))
    assert [(f.kind, f.value, f.values) for f in found] == [(KIND_CONSTANT, 3, ()), (KIND_SET, None, (1, 2)),
                                                           (KIND_RANGE, None, ())]
    assert found[2].note == "possible values at the use: 0x0 to 0xf step 0x1, 0x5a to 0x63 step 0x1"
    signed = DictOracle()
    signed.const("minus", 0xFFFFFFFF)
    constrained(signed, "use", "minus", constraint="range", ranges=((-5, 5, 1),), signed=True, size=4)
    one_site(signed, "use")
    assert facts(trace_parameter(signed, TARGET, 0))[0].value == 0xFFFFFFFF  # -1 is in range when signed


def test_a_capped_set_under_a_constraint_keeps_an_upper_bound():
    oracle = DictOracle()
    oracle.node("s", OP_SET, values=tuple(range(100)), size=4)
    constrained(oracle, "use", "s", constraint="not-in-set", values=(0, 1), size=4)
    one_site(oracle, "use")
    (fact,) = facts(trace_parameter(oracle, TARGET, 0, Limits(max_set_values=4)))
    assert fact.values == (2, 3, 4, 5) and fact.set_size == 98
    tracer = trace_module._Tracer(DictOracle(), Limits(), None, None)
    constraint = ("not-in-set", frozenset({1, 2}), False, 4, 0)
    kept = tracer.constrain(Fact(KIND_SET, values=(1, 2), size=4, total=9), (), (constraint,))
    assert kept.values == () and kept.total == 7 and "count before the possible values" in kept.note
    assert tracer.constrain(Fact(KIND_SET, values=(1, 2), size=4), (), (constraint,)) is None


def test_constraints_apply_below_the_conversions_above_them():
    oracle = DictOracle()
    oracle.const("c", 0x80, 1)
    constrained(oracle, "use", "c", constraint="not-in-set", values=(0x80,), size=1)
    oracle.copy("sx", "use", transform="sx", from_size=1, size=4)
    one_site(oracle, "sx")
    (fact,) = facts(trace_parameter(oracle, TARGET, 0))
    assert fact.reason == "every value found is ruled out by Binary Ninja's possible values at the use"
    oracle = DictOracle()
    oracle.const("c", 0x80, 1)
    oracle.copy("sx", "c", transform="sx", from_size=1, size=4)
    constrained(oracle, "use", "sx", constraint="not-in-set", values=(0xFFFFFF80,), size=4)
    one_site(oracle, "use")
    assert facts(trace_parameter(oracle, TARGET, 0))[0].kind == KIND_UNTRACED  # 0x80 sign-extended is excluded


def test_malformed_constraints_are_ignored_and_marked():
    for fields in ({"constraint": "bogus"}, {"constraint": 5}, {"constraint": "not-in-set"},
                   {"constraint": "range", "ranges": ((1, 2),)}):
        node = sanitize(ExprInfo(OP_COPY, children=("h",), **fields))
        assert node.op == OP_COPY and node.constraint == "" and node.truncated, fields
    assert sanitize(ExprInfo(OP_CONST, value=1, constraint="range", ranges=((0, 1, 1),))).truncated
    deep = DictOracle()
    deep.const("c", 1)
    previous = "c"
    for number in range(8):
        previous = constrained(deep, f"u{number}", previous, constraint="range", ranges=((0, 9, 1),))
    one_site(deep, previous)
    (fact,) = facts(trace_parameter(deep, TARGET, 0))
    assert fact.value == 1 and fact.truncated  # only the first 4 constraints are followed


def test_an_ssa_loop_without_a_definition_gives_a_row():
    oracle = DictOracle()
    oracle.phi("x", "x")
    one_site(oracle, "x")
    (fact,) = facts(trace_parameter(oracle, TARGET, 0))
    assert fact.reason == "no value found (the SSA definitions form a loop)" and fact.truncated


def test_wrappers_whose_callers_cannot_be_read_say_so():
    oracle = DictOracle()
    oracle.names[0x100] = "W"
    oracle.site(TARGET, 0x110, 0x100, {0: oracle.param("p", 0x100, 0)})
    oracle.sites[0x100] = [None, object()]
    (row,) = trace_parameter(oracle, TARGET, 0).rows
    assert row.fact.reason == "callers listed but unreadable: parameter 1 of W"
    oracle.sites[0x100] = [Site(0x9010, 0x9000, "f", "h2")]
    oracle.phi("loop", "loop")
    oracle.args[("h2", 0)] = "loop"
    (row,) = trace_parameter(oracle, TARGET, 0).rows
    assert row.fact.reason == "no value found (the SSA definitions form a loop)" and row.depth == 1


def test_running_out_of_memory_inside_the_tracer_is_a_warning(monkeypatch):
    def exhausted(*args, **kwargs):
        raise MemoryError()

    monkeypatch.setattr(trace_module._Tracer, "row", exhausted)
    oracle = DictOracle()
    one_site(oracle, oracle.const("c", 1))
    result = trace_parameter(oracle, TARGET, 0)
    assert result.rows == () and result.truncated and result.warnings[-1].startswith("the trace stopped: MemoryError")
    result = trace_value(oracle, "c", 1, "f", 2)
    assert result.rows == () and "MemoryError" in result.warnings[-1]


@pytest.mark.parametrize("error", [MemoryError, RecursionError])
def test_rows_found_before_running_out_of_memory_or_stack_are_kept(monkeypatch, error):
    oracle = DictOracle()
    for number in range(5):
        one_site(oracle, oracle.const(f"c{number}", 0x10 + number), address=0x2010 + number * 0x10)
    real = trace_module._Tracer.evaluate
    calls = []

    def evaluate(self, handle):
        calls.append(handle)
        if len(calls) > 3:
            raise error()
        return real(self, handle)

    monkeypatch.setattr(trace_module._Tracer, "evaluate", evaluate)
    result = trace_parameter(oracle, TARGET, 0)
    assert [row.fact.value for row in result.rows] == [0x10, 0x11, 0x12]
    assert result.truncated and result.warnings[-1] == (f"the trace stopped: {error.__name__} (lower the limits "
                                                        "and run it again)")
    assert result.sites_visited == 4


@pytest.mark.parametrize("error", [MemoryError, RecursionError])
def test_wrapper_rows_found_before_running_out_of_memory_are_kept(monkeypatch, error):
    oracle = DictOracle()
    oracle.names.update({0x100: "W", 0x300: "Main"})
    one_site(oracle, oracle.const("direct", 7), address=0x2010)
    oracle.site(TARGET, 0x110, 0x100, {0: oracle.param("p", 0x100, 0)})
    oracle.site(0x100, 0x310, 0x300, {0: oracle.const("nine", 9)})
    one_site(oracle, oracle.const("late", 8), address=0x2090)
    real = trace_module._Tracer.evaluate
    seen = []

    def evaluate(self, handle):
        seen.append(handle)
        if handle == "late":
            raise error()
        return real(self, handle)

    monkeypatch.setattr(trace_module._Tracer, "evaluate", evaluate)
    result = trace_parameter(oracle, TARGET, 0)
    assert [row.fact.value for row in result.rows] == [7, 9]
    assert result.rows[1].depth == 1 and result.truncated and error.__name__ in result.warnings[-1]


@pytest.mark.parametrize("error", [MemoryError, RecursionError])
def test_trace_value_keeps_rows_found_before_running_out_of_memory(monkeypatch, error):
    oracle = DictOracle()
    oracle.phi("x", oracle.const("a", 1), oracle.const("b", 2))
    real = trace_module._Tracer.row
    made = []

    def row(self, *args, **kwargs):
        made.append(args)
        if len(made) > 1:
            raise error()
        return real(self, *args, **kwargs)

    monkeypatch.setattr(trace_module._Tracer, "row", row)
    result = trace_value(oracle, "x", 1, "f", 0x40)
    assert len(result.rows) == 1 and result.rows[0].fact.value in (1, 2) and result.rows[0].joined
    assert result.truncated and error.__name__ in result.warnings[-1]


@pytest.mark.parametrize("error", [MemoryError, RecursionError])
def test_a_failed_trace_keeps_the_ruled_out_note_and_reports_progress(monkeypatch, error):
    oracle = DictOracle()
    oracle.const("zero", 0)
    constrained(oracle, "use", "zero", constraint="not-in-set", values=(0,), size=4)
    one_site(oracle, "use", address=0x2010)
    one_site(oracle, oracle.const("seven", 7), address=0x2020)
    one_site(oracle, oracle.const("late", 8), address=0x2030)
    real = trace_module._Tracer.evaluate

    def evaluate(self, handle):
        if handle == "late":
            raise error()
        return real(self, handle)

    monkeypatch.setattr(trace_module._Tracer, "evaluate", evaluate)
    progress = []
    result = trace_parameter(oracle, TARGET, 0, progress=lambda sites, rows: progress.append((sites, rows)))
    assert [row.fact.value for row in result.rows] == [None, 7]
    assert result.rows[0].fact.reason.startswith("every value found is ruled out")
    assert result.truncated and error.__name__ in result.warnings[-1]
    assert result.notes == ("1 values found by the walk were left out because Binary Ninja's possible values at "
                            "the use rule them out",)
    assert progress[-1] == (3, 2)  # the final counts are reported, as for a complete trace


def test_a_failed_note_of_a_failed_trace_gives_no_notes(monkeypatch):
    def exhausted(self):
        raise MemoryError()

    monkeypatch.setattr(trace_module._Tracer, "notes", exhausted)
    tracer = trace_module._Tracer(DictOracle(), Limits(), None, None)
    tracer.ruled_out = 1
    result = tracer.failed(MemoryError(), [])
    assert result.notes == () and result.truncated and "MemoryError" in result.warnings[-1]


def test_a_failed_copy_of_the_partial_rows_gives_no_rows():
    class Exploding(list):
        def __iter__(self):
            raise MemoryError()

    tracer = trace_module._Tracer(DictOracle(), Limits(), None, None)
    result = tracer.failed(MemoryError(), Exploding([object()]))
    assert result.rows == () and result.truncated and "MemoryError" in result.warnings[-1]


# --------------------------------------------------------------------------- joins: exact or one of several


def joined_wrapper(oracle=None):
    """W (1) calls T (2) at 0x110 with x = phi(5, W's parameter); Main calls W(9) at 0x210; Other calls T(5)."""
    oracle = oracle or DictOracle()
    oracle.names.update({1: "W", 2: "T", 3: "Main", 4: "Other"})
    oracle.const("five", 5)
    oracle.param("p", 1, 0)
    oracle.phi("x", "five", "p")
    oracle.site(2, 0x110, 1, {0: "x"})
    oracle.site(1, 0x210, 3, {0: oracle.const("nine", 9)})
    oracle.site(2, 0x310, 4, {0: oracle.const("five_direct", 5)})
    return oracle


def counts(result):
    return {g.value: (g.count, g.possible) for g in distinct_values(result.rows) if g.kind == KIND_CONSTANT}


def test_a_join_with_the_callers_value_counts_the_same_at_every_wrapper_level():
    oracle = joined_wrapper()
    for depth in (0, 1, 3):
        assert counts(trace_parameter(oracle, 2, 0, Limits(max_depth=depth)))[5] == (1, 1), depth
    result = trace_parameter(oracle, 2, 0, Limits(max_depth=1))
    assert counts(result) == {5: (1, 1), 9: (0, 1)}  # 0x210 passes 9 or (in W) 5: 9 is one of several
    by_address = {row.address: row for row in result.rows}
    assert by_address[0x110].joined and by_address[0x210].joined and not by_address[0x310].joined


def test_joined_marks_belong_to_the_copies_not_to_the_stored_wrapper_rows():
    """W also calls T at 0x120 with its plain parameter: the stored rows of W are reused, unmarked there."""
    oracle = joined_wrapper()
    oracle.site(2, 0x120, 1, {0: "p"})
    result = trace_parameter(oracle, 2, 0, Limits(max_depth=1))
    assert oracle.listed[1] == 1  # W's callers were listed once
    through = sorted((row.path[0].address, row.joined) for row in result.rows if row.path)
    assert through == [(0x110, True), (0x120, False)]
    assert counts(result) == {5: (1, 1), 9: (1, 0)}  # one path passes exactly 9: it counts once, exactly


def test_a_single_source_is_exact_and_a_wrapper_keeps_inner_joins():
    oracle = DictOracle()
    oracle.names.update({1: "W", 2: "T", 3: "Main"})
    oracle.param("p", 1, 0)
    oracle.site(2, 0x110, 1, {0: "p"})  # W passes its parameter on as it is
    oracle.const("a", 1)
    oracle.const("b", 2)
    oracle.phi("ab", "a", "b")
    oracle.site(1, 0x210, 3, {0: "ab"})  # Main passes phi(1, 2) to W
    oracle.site(1, 0x220, 3, {0: oracle.const("c", 3)})
    result = trace_parameter(oracle, 2, 0)
    assert [(row.address, row.fact.value, row.joined) for row in result.rows] == [
        (0x210, 1, True), (0x210, 2, True), (0x220, 3, False)]
    assert counts(result) == {1: (0, 1), 2: (0, 1), 3: (1, 0)}


# --------------------------------------------------------------------------- the closed form of conversions


def test_the_closed_form_of_a_conversion_chain_equals_applying_it():
    import random

    from constant_use.core.values import apply_transforms

    rng = random.Random(0xC0DE)
    sizes = (0, 1, 2, 3, 4, 5, 8, 9, 16, -1)
    for _ in range(4000):
        chain = tuple((rng.choice(("zx", "sx", "trunc", "")), rng.choice(sizes), rng.choice(sizes))
                      for _ in range(rng.randint(0, 16)))
        low, sign, high = trace_module._conversion(chain)
        for value in (0, 1, 0x7F, 0x80, 0xFF, 0x8000, 0xFFFFFFFF, 1 << 63, (1 << 64) - 1, rng.getrandbits(64)):
            assert ((value & low) - ((value & sign) << 1)) & high == apply_transforms(value, chain), (chain, value)


def test_the_allowance_of_a_constraint_equals_its_rules():
    import random

    rng = random.Random(0xA110)
    for _ in range(1500):
        size = rng.choice((1, 2, 4, 8, 0, 3))
        signed = rng.random() < 0.5
        if rng.random() < 0.3:
            constraint = ("not-in-set", frozenset(rng.getrandbits(rng.choice((8, 16, 64))) for _ in range(5)), signed,
                          size, 0)
        else:
            low = -(1 << 63) if signed else 0
            ranges = []
            for _ in range(rng.randint(1, 6)):
                start = rng.randint(low, low + (1 << 64) - 1) if rng.random() < 0.3 else rng.randint(-300, 300)
                ranges.append((start, start + rng.randint(-5, 400), rng.choice((1, 4, -2, 0))))
            constraint = ("range", tuple(ranges), signed, size, 0)
        allows = trace_module._allowance(constraint)
        probes = [rng.getrandbits(64) for _ in range(20)] + [v & ((1 << 64) - 1) for item in constraint[1]
                                                             if isinstance(item, tuple) for v in item[:2]]
        probes += [0, 1, 0xFF, 0x80, (1 << 64) - 1, 0xFFFFFF00]
        for value in probes:
            assert allows(value) == (not trace_module._rules_out(constraint, value)), (constraint, value)


# --------------------------------------------------------------------------- fixed caps warn; equal sources merge


def test_a_phi_cut_at_its_source_cap_warns_and_truncates():
    oracle = DictOracle()
    sources = [oracle.const(f"c{number}", number) for number in range(MAX_PHI_CHILDREN + 3)]
    oracle.phi("x", *sources)
    one_site(oracle, "x")
    result = trace_parameter(oracle, TARGET, 0, Limits(max_nodes_per_argument=65536))
    assert len(result.rows) == MAX_PHI_CHILDREN
    assert result.truncated
    assert f"a phi join had more than {MAX_PHI_CHILDREN} sources; the rest were not traced" in result.warnings


def test_a_set_and_a_range_cut_at_their_caps_warn_and_truncate():
    oracle = DictOracle()
    oracle.site(TARGET, 0x10, 1, {0: oracle.node("s", OP_SET, values=tuple(range(MAX_SET_INPUT + 1)), size=4)})
    oracle.site(TARGET, 0x20, 1, {0: oracle.node("r", OP_RANGE, size=4,
                                                 ranges=tuple((n * 4, n * 4 + 1, 1) for n in range(MAX_RANGES + 1)))})
    result = trace_parameter(oracle, TARGET, 0)
    assert result.truncated and len(result.rows) == 2
    assert f"a value set had more than {MAX_SET_INPUT} members; the rest were not read" in result.warnings
    assert f"a value range had more than {MAX_RANGES} parts; the rest were not read" in result.warnings


def test_a_capped_field_the_node_does_not_use_does_not_warn():
    node = sanitize(ExprInfo(OP_CONST, value=1, values=tuple(range(MAX_SET_INPUT + 1)),
                             ranges=tuple((0, 1, 1) for _ in range(MAX_RANGES + 1))))
    assert node.caps == ()
    oracle = DictOracle()
    one_site(oracle, oracle.const("c", 1, values=tuple(range(MAX_SET_INPUT + 1))))
    result = trace_parameter(oracle, TARGET, 0)
    assert result.warnings == () and not result.truncated


def test_too_many_conversions_in_a_row_warn_and_truncate():
    oracle = DictOracle()
    oracle.const("c", 1)
    previous = "c"
    for number in range(MAX_TRANSFORMS + 2):
        previous = oracle.copy(f"z{number}", previous, transform="zx", from_size=4, size=8)
    one_site(oracle, previous)
    result = trace_parameter(oracle, TARGET, 0)
    (fact,) = facts(result)
    assert fact.reason == "too many value conversions in a row"
    assert result.truncated
    assert f"a value went through more than {MAX_TRANSFORMS} conversions in a row; it was not traced" in \
        result.warnings


def test_too_many_use_site_constraints_warn_and_truncate():
    oracle = DictOracle()
    oracle.const("c", 1)
    previous = "c"
    for number in range(MAX_CONSTRAINTS + 2):
        previous = constrained(oracle, f"u{number}", previous, constraint="range", ranges=((0, 9, 1),))
    one_site(oracle, previous)
    result = trace_parameter(oracle, TARGET, 0)
    assert facts(result)[0].value == 1 and result.truncated
    assert f"a value had more than {MAX_CONSTRAINTS} use-site constraints; the rest were not applied" in \
        result.warnings


def test_ruled_out_caller_rows_count_against_the_node_budget(monkeypatch):
    """M call sites in W pass W's parameter under a constraint that rules out every one of W's N caller values:
    the replays are charged to the node budget, so the work stops at it instead of growing as M x N."""
    oracle = DictOracle()
    oracle.names[0x100] = "W"
    oracle.param("p", 0x100, 0)
    constrained(oracle, "use", "p", constraint="not-in-set", values=(0,), size=4)
    for number in range(60):
        oracle.site(TARGET, 0x1000 + number, 0x100, {0: "use"})
        oracle.site(0x100, 0x9000 + number, 0x9000, {0: oracle.const(f"zero{number}", 0)})
    calls = []
    original = trace_module._Tracer.constrain

    def counting(self, *args):
        calls.append(1)
        return original(self, *args)

    monkeypatch.setattr(trace_module._Tracer, "constrain", counting)
    budget = 400
    result = trace_parameter(oracle, TARGET, 0, Limits(max_total_nodes=budget))
    assert result.truncated and f"budget of {budget} IL nodes" in result.warnings[-1]
    assert result.nodes_visited <= budget
    assert len(calls) <= budget + 60  # without the charge: 60 x 60 replays
    calls.clear()
    full = trace_parameter(oracle, TARGET, 0)  # within the default budget the result is complete
    assert not full.truncated and len(full.rows) == 60
    assert all(row.fact.reason.startswith("the values from the callers are ruled out") for row in full.rows)


def test_a_phi_of_equal_constants_is_one_exact_row():
    oracle = DictOracle()
    oracle.const("a", 5, note="first")
    oracle.const("b", 5, note="second")
    oracle.phi("x", "a", "b")
    one_site(oracle, "x")
    result = trace_parameter(oracle, TARGET, 0)
    (row,) = result.rows
    assert row.fact.value == 5 and not row.joined and row.fact.note == "first; second"
    assert counts(result) == {5: (1, 0)}
    (line,) = trace_value(oracle, "x", 0x2000, "caller", 0x2010).rows
    assert line.fact.value == 5 and not line.joined


def test_a_phi_of_equal_and_different_sources_stays_joined():
    oracle = DictOracle()
    oracle.const("a", 5)
    oracle.const("b", 5, truncated=True)
    oracle.const("c", 7)
    oracle.phi("x", "a", "b", "c")
    one_site(oracle, "x")
    result = trace_parameter(oracle, TARGET, 0)
    assert [(row.fact.value, row.fact.truncated, row.joined) for row in result.rows] == [(5, True, True),
                                                                                        (7, False, True)]
    assert counts(result) == {5: (0, 1), 7: (0, 1)}


def test_a_phi_of_the_same_parameter_twice_is_not_a_join():
    oracle = DictOracle()
    oracle.names.update({1: "W", 2: "T", 3: "Main"})
    oracle.param("p1", 1, 0)
    oracle.param("p2", 1, 0)
    oracle.phi("x", "p1", "p2")
    oracle.site(2, 0x110, 1, {0: "x"})
    oracle.site(1, 0x210, 3, {0: oracle.const("nine", 9)})
    result = trace_parameter(oracle, 2, 0)
    (row,) = result.rows
    assert row.fact.value == 9 and not row.joined
    assert counts(result) == {9: (1, 0)}
