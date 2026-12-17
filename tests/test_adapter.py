"""The Binary Ninja adapter over the fake API: call sites, IL descriptions, prototypes, contexts, annotations."""

from __future__ import annotations

import binaryninja as bn
import pytest

from constant_use import bn_adapter as adapter
from constant_use.core.errors import AnalysisCancelled
from constant_use.core.model import (OP_CALL, OP_CONST, OP_COPY, OP_GLOBAL, OP_NOT_IN_SET, OP_PARAM, OP_PHI,
                                     OP_RANGE, OP_SET, OP_STACK, OP_UNKNOWN, Fact, Limits, ParamInfo, Row,
                                     TraceResult)
from constant_use.core.trace import trace_parameter, trace_value
from ilgraph import BASE, OP, REG, RVT, STACK, ILGraph, kernelbase_shape

PVS = bn.PossibleValueSet
RO_DATA = BASE + 0x10000
RW_DATA = BASE + 0x20000


def describe(builder, expr):
    return adapter.BnOracle(builder.bv).describe(adapter._Expr(builder.func, expr))


def describe_var(builder, ssa_var):
    return adapter.BnOracle(builder.bv).describe(adapter._Var(builder.func, builder.ssa_function, ssa_var))


@pytest.fixture
def graph():
    return ILGraph()


@pytest.fixture
def fb(graph):
    return graph.function(BASE + 0x100, "Subject", ("arg1", "arg2"))


# --------------------------------------------------------------------------- expressions


@pytest.mark.parametrize("op, pointer", [("MLIL_CONST", False), ("MLIL_CONST_PTR", True), ("MLIL_EXTERN_PTR", True)])
def test_constant_operations(fb, op, pointer):
    info = describe(fb, fb.const(0x1234, 4, op))
    assert (info.op, info.value, info.size, info.pointer) == (OP_CONST, 0x1234, 4, pointer)
    assert info.key == ("e", fb.func.start, info.key[2])


def test_an_extern_pointer_adds_its_offset(graph, fb):
    """``&extern_sym + 0x10`` is the symbol's address plus the offset, as ExternalPointerValue says too."""
    info = describe(fb, fb.expr("MLIL_EXTERN_PTR", 8, constant=0x400, offset=0x10))
    assert (info.op, info.value, info.pointer) == (OP_CONST, 0x410, True)
    value = describe(fb, fb.use(fb.reg("rdx", 1), 8, value=bn.RegisterValue(0x400, 0x10, RVT.ExternalPointerValue)))
    assert value.value == info.value
    callee = graph.function(BASE + 0x1000, "Callee", ("a",))
    fb.call(BASE + 0x140, 0, [fb.const(1)])
    fb.func._llil[BASE + 0x140].mlils[0]._operands["dest"] = fb.expr("MLIL_EXTERN_PTR", 8, constant=BASE + 0xFF0,
                                                                     offset=0x10)
    assert adapter.target_at(graph.bv, BASE + 0x140).name == "Callee" and callee.func.start == BASE + 0x1000


def test_imports_are_the_address_of_the_import_not_the_table_entry(graph, fb):
    iat = BASE + 0x10800
    graph.bv.add_symbol(bn.SymbolType.ImportAddressSymbol, iat, "CreateFileW")
    note = f"the address of the import, filled in by the loader (import table entry {iat:#x})"
    info = describe(fb, fb.expr("MLIL_IMPORT", 8, constant=iat))
    assert (info.op, info.value, info.label, info.note) == (OP_GLOBAL, None, "CreateFileW", note)
    value = describe(fb, fb.use(fb.reg("rcx", 1), 8, value=bn.RegisterValue(iat, 0, RVT.ImportedAddressValue)))
    assert (value.op, value.value, value.label, value.note) == (OP_GLOBAL, None, "CreateFileW", note)
    possible = describe(fb, fb.expr("MLIL_ADD", 8, left=fb.const(1), right=fb.const(2),
                                    pvs=PVS.of_type(RVT.ImportedAddressValue)))
    assert (possible.op, possible.value, possible.label) == (OP_GLOBAL, None, "an import")
    (fact,) = [row.fact for row in trace_value(adapter.BnOracle(graph.bv), adapter._Expr(fb.func, fb.expr(
        "MLIL_IMPORT", 8, constant=iat)), fb.func.start, "Subject", 1).rows]
    assert (fact.kind, fact.value, fact.label) == ("global", None, "CreateFileW")


def test_constant_data_and_floats(fb):
    data = bn.ConstantData(0x41, 0, RVT.ConstantDataZeroExtendValue, size=1)
    assert describe(fb, fb.expr("MLIL_CONST_DATA", 4, constant=data)).value == 0x41
    aggregate = bn.ConstantData(0x10, 0, RVT.ConstantDataAggregateValue, size=16)
    assert describe(fb, fb.expr("MLIL_CONST_DATA", 16, constant=aggregate)).note == "constant data (aggregate)"
    info = describe(fb, fb.expr("MLIL_FLOAT_CONST", 8, constant=1.5))
    assert info.op == OP_UNKNOWN and info.note == "floating-point constant 1.5"


def test_address_of_locals(fb):
    local = fb.var("var_28", STACK, -0x28)
    info = describe(fb, fb.address_of(local))
    assert (info.op, info.value, info.label) == (OP_STACK, -0x28, "var_28")
    info = describe(fb, fb.expr("MLIL_ADDRESS_OF_FIELD", 8, src=local, offset=8))
    assert (info.value, info.label) == (-0x20, "var_28+0x8")
    info = describe(fb, fb.address_of(fb.var("rcx")))
    assert info.op == OP_UNKNOWN and info.note == "address of rcx (not a stack variable)"


def test_binary_ninja_constants_come_first(fb):
    rdx = fb.reg("rdx", 1)
    info = describe(fb, fb.use(rdx, 4, value=bn.const_value(7)))
    assert (info.op, info.value) == (OP_CONST, 7)
    info = describe(fb, fb.use(rdx, 8, value=bn.RegisterValue(0x400, 8, RVT.ExternalPointerValue)))
    assert info.value == 0x408 and info.pointer
    info = describe(fb, fb.use(rdx, 8, value=bn.RegisterValue(-0x40, 0, RVT.StackFrameOffset)))
    assert (info.op, info.value) == (OP_STACK, -0x40)
    info = describe(fb, fb.use(rdx, 8, value=bn.RegisterValue(5, 0, RVT.ConstantDataSignExtendValue)))
    assert (info.op, info.note) == (OP_CONST, "constant data")
    for kind, note in ((RVT.ReturnAddressValue, "return address"),
                       (RVT.ConstantDataAggregateValue, "constant data (aggregate)"),
                       (RVT.ResultPointerValue, "ResultPointerValue (a pointer into a stack frame)"),
                       (RVT.ParameterPointerValue, "ParameterPointerValue (a pointer into a stack frame)")):
        assert describe(fb, fb.use(rdx, 8, value=bn.RegisterValue(1, 0, kind))).note == note


def test_variables_extensions_and_fields(fb):
    rax = fb.reg("rax", 2)
    info = describe(fb, fb.use(rax, 4))
    assert info.op == OP_COPY and isinstance(info.children[0], adapter._Var) and info.children[0].var == rax
    inner = fb.use(rax, 1)
    for op, transform in (("MLIL_ZX", "zx"), ("MLIL_SX", "sx"), ("MLIL_LOW_PART", "trunc")):
        info = describe(fb, fb.extend(op, inner, 4))
        assert (info.op, info.transform, info.from_size, info.size) == (OP_COPY, transform, 1, 4)
        assert info.children[0].expr is inner
    info = describe(fb, fb.expr("MLIL_VAR_SSA_FIELD", 2, src=rax, offset=0))
    assert (info.op, info.transform, info.note) == (OP_COPY, "trunc", "field of rax")
    info = describe(fb, fb.expr("MLIL_VAR_SSA_FIELD", 2, src=rax, offset=4))
    assert info.op == OP_UNKNOWN and info.note == "field of rax at offset 0x4"
    info = describe(fb, fb.expr("MLIL_VAR_SSA_FIELD", 2, src=rax, offset=4, pvs=PVS.constant(3)))
    assert (info.op, info.value) == (OP_CONST, 3)
    info = describe(fb, fb.expr("MLIL_VAR_SSA_FIELD", 2, src=rax, offset=4, pvs=PVS.not_in_set_of_values([7])))
    assert (info.op, info.values) == (OP_NOT_IN_SET, (7,))  # a high field: Binary Ninja's answer as it is


def test_loads_from_read_only_and_writable_data(graph, fb):
    graph.bv.write_bytes(RO_DATA, (0x11223344).to_bytes(4, "little"))
    graph.bv.write_bytes(RW_DATA, (0x55).to_bytes(4, "little"))
    graph.bv.add_symbol(bn.SymbolType.DataSymbol, RW_DATA, "g_flags")
    info = describe(fb, fb.load(RO_DATA, 4))
    assert (info.op, info.value, info.note, info.label) == (OP_CONST, 0x11223344, f"read-only data at {RO_DATA:#x}",
                                                            f"data_{RO_DATA:x}")
    info = describe(fb, fb.load(RW_DATA, 4))
    assert (info.op, info.value, info.label, info.note) == (OP_GLOBAL, 0x55, "g_flags", "may change at run time")
    assert describe(fb, fb.load(BASE + 0x900000, 4)).note == f"load from {BASE + 0x900000:#x} (not mapped)"
    assert describe(fb, fb.load(RO_DATA, 16)).note == f"load of 16 bytes from data_{RO_DATA:x}"
    graph.bv.fail["read"] = RuntimeError("unreadable")
    assert describe(fb, fb.load(RO_DATA, 4)).note == f"load from data_{RO_DATA:x} (unreadable)"
    assert describe(fb, fb.load(RW_DATA, 4)).value is None
    del graph.bv.fail["read"]
    assert describe(fb, fb.load(RW_DATA, 4, value=bn.const_value(9))).value == 9  # BN's value wins


def test_big_endian_global_values():
    bv = bn.BinaryView(bytes(0x100), start=0x1000, arch=bn.Architecture("ppc", 4, bn.Endianness.BigEndian),
                       segments=[bn.Segment(0x1000, 0x100, bn.SegmentFlag.SegmentReadable)])
    bv.write_bytes(0x1010, b"\x00\x00\x01\x02")
    fb = ILGraph(bv).function(0x1000, "f", ("a",))
    assert describe(fb, fb.load(0x1010, 4)).value == 0x0102


def test_loads_through_registers_and_aliased_variables(fb):
    pointer = fb.use(fb.reg("rcx", 1))
    load = fb.expr("MLIL_LOAD_SSA", 4, src=pointer, src_memory=1)
    assert describe(fb, load).note == "load from memory (the address is not a constant)"
    aliased = fb.expr("MLIL_VAR_ALIASED", 4, src=fb.reg("var_10", 2))
    assert describe(fb, aliased).note == "aliased variable (memory)"
    aliased = fb.expr("MLIL_VAR_ALIASED", 4, src=fb.reg("var_10", 3), pvs=PVS.in_set_of_values([1, 2]))
    assert describe(fb, aliased).values == (1, 2)
    add = fb.expr("MLIL_ADD", 4, left=fb.const(1), right=fb.const(2))
    assert describe(fb, add).note == "unknown expression (MLIL_ADD)"


def test_every_possible_value_set_type(fb):
    def possible(values):
        return describe(fb, fb.expr("MLIL_ADD", 4, left=fb.const(1), right=fb.const(2), pvs=values))

    assert (possible(PVS.constant(5)).op, possible(PVS.constant(5)).value) == (OP_CONST, 5)
    assert possible(PVS.constant_ptr(0x400)).pointer
    assert possible(PVS.of_type(RVT.ConstantDataZeroExtendValue, value=6, size=1)).value == 6
    assert possible(PVS.stack_frame_offset(-0x18)).op == OP_STACK
    info = possible(PVS.in_set_of_values([0, 1]))
    assert (info.op, info.values) == (OP_SET, (0, 1))
    assert possible(PVS.not_in_set_of_values([0])).op == OP_NOT_IN_SET
    info = possible(PVS.signed_range_value([bn.ValueRange(-128, 127, 1)]))
    assert (info.op, info.ranges, info.signed) == (OP_RANGE, ((-128, 127, 1),), True)
    info = possible(PVS.unsigned_range_value([bn.ValueRange(0, 255, 1), bn.ValueRange(512, 1024, 4)]))
    assert info.ranges == ((0, 255, 1), (512, 1024, 4)) and not info.signed
    info = possible(PVS.lookup_table_value([bn.LookupTableEntry([0, 1], 7)], {0: 7, 1: 9}))
    assert (info.op, info.values) == (OP_SET, (7, 9))
    assert possible(PVS.of_type(RVT.ReturnAddressValue)).note == "return address"
    assert possible(PVS.of_type(RVT.ImportedAddressValue)).op == OP_GLOBAL  # see the import test
    assert possible(PVS.of_type(RVT.ExternalPointerValue)).note == "ExternalPointerValue (no value given)"
    assert possible(PVS.of_type(RVT.ResultPointerValue, offset=8)).op == OP_UNKNOWN
    assert possible(PVS.of_type(RVT.EntryValue, reg="rcx")).note == "unknown expression (MLIL_ADD)"
    assert possible(PVS.undetermined()).note == "unknown expression (MLIL_ADD)"
    many = possible(PVS.in_set_of_values(range(70000)))
    assert len(many.values) == 65537  # the core caps and marks it


def test_set_types_have_no_value_attribute_like_the_real_class():
    with pytest.raises(AttributeError):
        PVS.in_set_of_values([1]).value
    with pytest.raises(AttributeError):
        PVS.of_type(RVT.ImportedAddressValue).value


def test_failing_value_reads_fall_back(fb):
    expr = fb.use(fb.reg("rdx", 1))
    expr.raise_on["value"] = RuntimeError("core")
    assert describe(fb, expr).op == OP_COPY
    expr = fb.expr("MLIL_ADD", 4, left=fb.const(1), right=fb.const(2))
    expr.raise_on["possible_values"] = RuntimeError("core")
    assert describe(fb, expr).note == "unknown expression (MLIL_ADD)"


# --------------------------------------------------------------------------- SSA variables


def test_parameters_and_entry_registers(fb):
    info = describe_var(fb, fb.param(1))
    assert (info.op, info.index, info.function, info.label) == (OP_PARAM, 1, fb.func.start, "arg2")
    info = describe_var(fb, fb.reg("rcx", 0))
    assert info.op == OP_UNKNOWN
    assert info.note == "entry value of rcx (not a parameter in the prototype; fix the prototype and re-run)"


def test_composite_parameters(graph):
    fb = graph.function(BASE + 0x200, "ByValue", ("s",), sources=[bn.VariableSourceType.CompositeParameterSourceType])
    assert describe_var(fb, fb.param(0)).note == "composite parameter (a structure passed by value)"


def test_ssa_definitions(fb):
    rsi = fb.reg("rsi", 1)
    fb.copy(rsi, fb.param(1))
    info = describe_var(fb, rsi)
    assert info.op == OP_COPY and info.children[0].expr.operation == OP.MLIL_VAR_SSA
    rbx = fb.reg("rbx", 3)
    sources = [fb.reg("rbx", 1), fb.reg("rbx", 2)]
    fb.phi(rbx, sources)
    info = describe_var(fb, rbx)
    assert info.op == OP_PHI and [child.var for child in info.children] == sources
    result = fb.reg("rax", 4)
    fb.call_result(result, BASE + 0x9000)
    graph_bv = fb.bv
    graph_bv.add_symbol(bn.SymbolType.FunctionSymbol, BASE + 0x9000, "GetMask")
    assert describe_var(fb, result).op == OP_CALL and describe_var(fb, result).label == "GetMask"
    fb.set_value(result, bn.const_value(0x20))
    assert (describe_var(fb, result).op, describe_var(fb, result).value) == (OP_CONST, 0x20)
    assert describe_var(fb, fb.reg("r9", 7)).note == "no definition of r9 version 7"


@pytest.mark.parametrize("op, label", [("MLIL_SYSCALL_SSA", "a system call"),
                                       ("MLIL_CALL_UNTYPED_SSA", "sub_180009100")])
def test_other_defining_calls(fb, op, label):
    result = fb.reg("rax", 1)
    fb.call_result(result, BASE + 0x9100, op)
    assert describe_var(fb, result).label == label


def test_indirect_and_other_definitions(fb):
    result = fb.reg("rax", 1)
    call = fb.expr("MLIL_CALL_SSA", 0, output=[result], dest=fb.use(fb.reg("rcx", 1)), params=[], src_memory=0)
    fb.ssa_function.definitions[result] = call
    assert describe_var(fb, result).label == "an indirect call"
    aliased = fb.reg("var_8", 2)
    fb.ssa_function.definitions[aliased] = fb.expr("MLIL_SET_VAR_ALIASED", 0, dest=aliased, prev=None,
                                                   src=fb.const(1))
    assert describe_var(fb, aliased).note == "aliased variable (memory)"
    field = fb.reg("rax", 9)
    fb.ssa_function.definitions[field] = fb.expr("MLIL_SET_VAR_SSA_FIELD", 0, dest=field, prev=None, offset=0,
                                                 src=fb.const(1))
    assert describe_var(fb, field).note == "partial write to rax"
    odd = fb.reg("rdx", 4)
    fb.ssa_function.definitions[odd] = fb.expr("MLIL_NOP", 0)
    assert describe_var(fb, odd).note == "defined by MLIL_NOP"


def test_other_handles(fb):
    oracle = adapter.BnOracle(fb.bv)
    assert oracle.describe(adapter._Note("why")).note == "why"
    assert oracle.describe(adapter._Value(bn.const_value(3), 8, "x")).value == 3
    assert oracle.describe(adapter._Value(bn.undetermined(), 8, "not a call instruction")).note == \
        "not a call instruction"
    several = oracle.describe(adapter._Several(("a", "b")))
    assert several.op == OP_PHI and several.children == ("a", "b")
    assert oracle.describe("what").truncated


# --------------------------------------------------------------------------- call sites and arguments


def test_call_sites_through_thunks_once_each(graph):
    target = graph.function(BASE + 0x1000, "Target", ("a",))
    thunk = graph.function(BASE + 0x1100, "j_Target", ("a",), is_thunk=True)
    thunk2 = graph.function(BASE + 0x1200, "j_j_Target", ("a",), is_thunk=True)
    thunk.call(BASE + 0x1100, target.func.start, [thunk.use(thunk.param(0))], op="MLIL_TAILCALL")
    thunk2.call(BASE + 0x1200, thunk.func.start, [thunk2.use(thunk2.param(0))], op="MLIL_TAILCALL")
    caller = graph.function(BASE + 0x2000, "Caller", ())
    caller.call(BASE + 0x2010, target.func.start, [caller.const(1)])
    caller.call(BASE + 0x2020, thunk.func.start, [caller.const(2)])
    caller.call(BASE + 0x2030, thunk2.func.start, [caller.const(3)])
    graph.bv.add_call(caller.func, BASE + 0x2030, thunk.func.start)  # the same site reached twice
    sites = adapter.BnOracle(graph.bv).call_sites(target.func.start)
    assert [(s.address, s.via) for s in sites] == [(BASE + 0x2010, ""), (BASE + 0x2020, "thunk j_Target"),
                                                   (BASE + 0x2030, "thunk j_Target")]
    plain = adapter.BnOracle(graph.bv, follow_thunks=False).call_sites(target.func.start)
    assert [s.function_name for s in plain] == ["j_Target", "Caller"]
    result = trace_parameter(adapter.BnOracle(graph.bv), target.func.start, 0)
    assert sorted(r.fact.value for r in result.rows) == [1, 2, 3]


def test_thunk_cycles_end(graph):
    first = graph.function(BASE + 0x1000, "loop_a", ("a",), is_thunk=True)
    second = graph.function(BASE + 0x1100, "loop_b", ("a",), is_thunk=True)
    first.call(BASE + 0x1000, second.func.start, [first.use(first.param(0))], op="MLIL_TAILCALL")
    second.call(BASE + 0x1100, first.func.start, [second.use(second.param(0))], op="MLIL_TAILCALL")
    (site,) = adapter.BnOracle(graph.bv).call_sites(first.func.start)
    assert (site.address, site.function_name, site.via) == (BASE + 0x1000, "loop_a", "thunk loop_b")
    (row,) = trace_parameter(adapter.BnOracle(graph.bv), first.func.start, 0).rows
    assert row.fact.reason == "recursion via loop_a (parameter 1)"


def test_call_site_cap_and_cancel(graph):
    target = graph.function(BASE + 0x1000, "Target", ("a",))
    caller = graph.function(BASE + 0x2000, "Caller", ())
    for number in range(10):
        caller.call(BASE + 0x2000 + number, target.func.start, [caller.const(number)])
    assert len(adapter.BnOracle(graph.bv, max_sites=3).call_sites(target.func.start)) == 4
    for number in range(5000):
        graph.bv.add_call(caller.func, BASE + 0x3000 + number, target.func.start)
    with pytest.raises(AnalysisCancelled):
        adapter.BnOracle(graph.bv, should_cancel=lambda: True).call_sites(target.func.start)


def test_unusable_references_are_skipped(graph):
    target = graph.function(BASE + 0x1000, "Target", ("a",))
    graph.bv._calls.append((None, BASE + 0x10, target.func.start))
    assert adapter.BnOracle(graph.bv).call_sites(target.func.start) == []


def test_arguments_and_fallbacks(graph):
    target = graph.function(BASE + 0x1000, "Target", ("a", "b"))
    caller = graph.function(BASE + 0x2000, "Caller", ())
    caller.call(BASE + 0x2010, target.func.start, [caller.const(1)])
    caller.raw_call_site(BASE + 0x2020, target.func.start)  # an LLIL call without an MLIL call
    caller.parameter_value(BASE + 0x2020, 0, bn.const_value(0x99))
    graph.bv.add_call(caller.func, BASE + 0x2030, target.func.start)  # no IL at all
    untyped = caller.call(BASE + 0x2040, target.func.start, [caller.const(5), caller.const(6)], op="MLIL_CALL_UNTYPED")
    untyped._operands["params"] = [caller.param(0) if caller.param_vars else caller.reg("rcx", 1)]
    oracle = adapter.BnOracle(graph.bv)
    rows = trace_parameter(oracle, target.func.start, 0).rows
    assert [(r.address, r.fact.kind, r.fact.value or r.fact.reason) for r in rows][:3] == [
        (BASE + 0x2010, "constant", 1), (BASE + 0x2020, "constant", 0x99),
        (BASE + 0x2030, "untraced", "no IL at the call (analysis skipped or not finished)")]
    assert rows[1].fact.note == "from Function.get_parameter_at (no MLIL call at this call instruction)"
    reasons = {r.address: r.fact.reason for r in trace_parameter(oracle, target.func.start, 1).rows}
    assert reasons[BASE + 0x2010] == "too few arguments: the call passes 1 argument"
    assert reasons[BASE + 0x2020] == "no MLIL call at this call instruction"


def test_imports_through_the_iat(graph):
    iat = BASE + 0x10800
    graph.bv.add_symbol(bn.SymbolType.ImportAddressSymbol, iat, "CreateFileW")
    ftype = bn.FunctionType(bn.IntegerType(8), [bn.FunctionParameter(bn.PointerType(bn.IntegerType(2)), "lpFileName"),
                                               bn.FunctionParameter(bn.IntegerType(4, False), "dwDesiredAccess")])
    graph.bv.add_data_var(iat, bn.PointerType(ftype))
    caller = graph.function(BASE + 0x2000, "Caller", ())
    caller.call(BASE + 0x2010, iat, [caller.const(0), caller.const(0x80000000, 4)], iat=True)
    target = adapter.target_at(graph.bv, BASE + 0x2010)
    assert (target.key, target.name, target.kind) == (iat, "CreateFileW", "import")
    assert adapter.target_at(graph.bv, iat) == target
    params, varargs = adapter.prototype(graph.bv, target)
    assert [(p.name, p.size, p.pointer) for p in params] == [("lpFileName", 8, True), ("dwDesiredAccess", 4, False)]
    assert not varargs
    (row,) = trace_parameter(adapter.BnOracle(graph.bv), target.key, 1).rows
    assert row.fact.value == 0x80000000


def test_extern_functions_typed_as_data(graph):
    ext = BASE + 0x10900
    graph.bv.add_data_var(ext, bn.FunctionType(None, [bn.FunctionParameter(bn.IntegerType(4), "fd")], True))
    target = adapter.target_at(graph.bv, ext)
    assert (target.kind, target.name) == ("import", f"data_{ext:x}")
    params, varargs = adapter.prototype(graph.bv, target)
    assert [p.name for p in params] == ["fd"] and varargs


def test_target_at_resolution(graph):
    callee = graph.function(BASE + 0x1000, "Callee", ("a",))
    caller = graph.function(BASE + 0x2000, "Caller", ())
    caller.call(BASE + 0x2010, callee.func.start, [caller.const(1)])
    assert adapter.target_at(graph.bv, BASE + 0x2010).name == "Callee"
    assert adapter.target_at(graph.bv, BASE + 0x1000).kind == "function"
    assert adapter.target_at(graph.bv, BASE + 0x2050) is None  # inside a function, no call
    assert adapter.target_at(graph.bv, BASE + 0x8000) is None
    caller.raw_call_site(BASE + 0x2060, BASE + 0x7000)  # no MLIL call: get_callees
    target = adapter.target_at(graph.bv, BASE + 0x2060)
    assert (target.key, target.kind, target.name) == (BASE + 0x7000, "address", f"sub_{BASE + 0x7000:x}")
    graph.bv.add_symbol(bn.SymbolType.ExternalSymbol, BASE + 0x7000, "printf")
    assert adapter.target_at(graph.bv, BASE + 0x2060).kind == "import"
    thunk = graph.function(BASE + 0x1200, "j_x", (), is_thunk=True)
    assert adapter.function_target(thunk.func).kind == "thunk"


def test_prototypes_enums_and_varargs(graph):
    members = [bn.EnumerationMember("FILE_SHARE_READ", 1), bn.EnumerationMember("FILE_SHARE_WRITE", 2),
               bn.EnumerationMember("bad", None)]
    graph.bv.define_type("SHARE", bn.EnumerationType(members, 4, False, "SHARE"))
    types = [bn.NamedTypeReferenceType("SHARE", 4), bn.NamedTypeReferenceType("MISSING", 4), bn.IntegerType(1, True)]
    fb = graph.function(BASE + 0x1000, "Open", ("share", "other", "flag"), types=types, varargs=True)
    params, varargs = adapter.prototype(graph.bv, adapter.function_target(fb.func))
    assert varargs and [p.label for p in params] == ["arg1", "arg2", "arg3"]
    assert params[0].enum_members == (("FILE_SHARE_READ", 1), ("FILE_SHARE_WRITE", 2))
    assert params[0].enum_name == "SHARE" and params[1].enum_members == () and params[2].signed
    info = adapter.param_info(graph.bv, 0, None, None)
    assert info.name == "arg1" and info.type_text == ""
    unknown = adapter.unknown_param(graph.bv, 4)
    assert (unknown.label, unknown.size, unknown.has_prototype) == ("arg5", 8, False)
    broken = graph.bv.add_function(BASE + 0x1800, "Broken", func_type=bn.FunctionType(None, [], broken=True))
    assert adapter.prototype(graph.bv, adapter.function_target(broken)) == ([], False)
    assert adapter.prototype(graph.bv, adapter.function_target(fb.func).__class__(1, "x", "address", 1)) == ([], False)


# --------------------------------------------------------------------------- the measured shape, end to end


def test_the_kernelbase_shape_through_the_adapter():
    shape = kernelbase_shape()
    oracle = adapter.BnOracle(shape["graph"].bv)
    result = trace_parameter(oracle, shape["target"], 1, Limits(max_depth=3))
    direct = sorted(r.fact.value for r in result.rows if r.depth == 0 and r.fact.kind == "constant")
    assert direct == sorted(shape["direct"])
    through_w = [r for r in result.rows if r.path and r.path[0].function_name == "CreateFileW"]
    assert sorted(r.fact.value for r in through_w if r.fact.kind == "constant") == sorted(shape["w_values"])
    assert [r.fact.label for r in through_w if r.fact.kind == "call-result"] == ["GetAccessMask"]
    assert sorted(r.function_name for r in result.rows if "no direct callers" in r.fact.reason) == \
        ["CreateFile2", "CreateFile3", "CreateFileA"]


# --------------------------------------------------------------------------- HLIL variable mode


def test_hlil_variables_and_start(graph):
    fb = graph.function(BASE + 0x1000, "Handler", ("ctx", "code"))
    rcx = fb.var("rcx")
    code = fb.param_vars[1]
    use = fb.use(bn.SSAVariable(rcx, 2))
    call = fb.call(BASE + 0x1040, BASE + 0x9000, [use, fb.use(bn.SSAVariable(rcx, 3)), fb.use(fb.param(1))],
                   register=False)
    hlil = bn.HighLevelILInstruction(bn.HighLevelILFunction(fb.func), BASE + 0x1040, [rcx, code, rcx], call)
    assert adapter.hlil_variables(hlil) == [rcx, code]
    start = adapter.hlil_start(hlil, rcx)
    assert isinstance(start.handle, adapter._Several) and start.variable == "rcx" and start.param_index is None
    start = adapter.hlil_start(hlil, code)
    assert isinstance(start.handle, adapter._Var) and start.handle.var == fb.param(1)
    assert call.operation == OP.MLIL_CALL_SSA
    folded = bn.HighLevelILInstruction(bn.HighLevelILFunction(fb.func), BASE + 0x1050, [code])
    start = adapter.hlil_start(folded, code)
    assert start.handle is None and start.param_index == 1
    with pytest.raises(ValueError, match="not read at"):
        adapter.hlil_start(folded, rcx)
    many = bn.HighLevelILInstruction(bn.HighLevelILFunction(fb.func), 1, [fb.var(f"v{i}") for i in range(100)])
    assert len(adapter.hlil_variables(many)) == adapter.MAX_HLIL_VARS


def test_trace_value_through_the_adapter(graph):
    fb = graph.function(BASE + 0x1000, "Handler", ("ctx", "code"))
    x = fb.reg("eax", 2)
    fb.phi(x, [fb.reg("eax", 1), fb.param(1)])
    fb.define(bn.SSAVariable(fb.ssa_function.definitions[x].src[0].var, 1), fb.const(5, 4))
    caller = graph.function(BASE + 0x2000, "Main", ())
    caller.call(BASE + 0x2010, fb.func.start, [caller.const(0), caller.const(6, 4)])
    oracle = adapter.BnOracle(graph.bv)
    result = trace_value(oracle, adapter._Var(fb.func, fb.ssa_function, x), fb.func.start, "Handler", BASE + 0x1040)
    assert [(r.address, r.fact.value, r.depth) for r in result.rows] == [(BASE + 0x1040, 5, 0), (BASE + 0x2010, 6, 1)]


# --------------------------------------------------------------------------- value contexts


def test_value_contexts(graph):
    bv = graph.bv
    bv.write_bytes(RO_DATA, "C:\\boot.ini".encode("utf-16-le") + b"\x00\x00")
    bv.add_string(RO_DATA, bn.StringType.Utf16String, 22)
    bv.write_bytes(RO_DATA + 0x100, b"raw string\x00")
    bv.write_bytes(RW_DATA, b"writable\x00")
    bv.add_symbol(bn.SymbolType.DataSymbol, RO_DATA + 0x200, "g_table")
    rows = [Row(1, 0, "f", 0, (), "", Fact("constant", value=v, size=8, pointer=True))
            for v in (RO_DATA, RO_DATA + 0x100, RW_DATA, RO_DATA + 0x200, RO_DATA + 0x102, 0x5)]
    rows.append(Row(2, 0, "f", 0, (), "", Fact("set", values=(1, 2), size=4)))
    param = ParamInfo(0, "x", "", 4, enum_members=(("ONE", 1), ("TWO", 2)))
    result = TraceResult(tuple(rows), 1, 1, False, False, ())
    contexts = adapter.value_contexts(bv, result, param)
    assert (contexts[RO_DATA].string, contexts[RO_DATA].string_kind) == ("C:\\boot.ini", "utf-16le")
    assert (contexts[RO_DATA + 0x100].string, contexts[RO_DATA + 0x100].string_kind) == ("raw string", "ascii")
    assert (contexts[RW_DATA].string, contexts[RW_DATA].note) == ("writable", "writable")
    assert contexts[RO_DATA + 0x200].symbol == "g_table"
    assert contexts[RO_DATA + 0x102].string == "w string"  # BN's string starts earlier: decoded at the value itself
    assert 0x5 not in contexts and contexts[1].enum == "ONE" and contexts[2].enum == "TWO"
    with pytest.raises(AnalysisCancelled):
        adapter.value_contexts(bv, result, param, should_cancel=lambda: True)


def test_contexts_only_decode_strings_for_pointers(graph):
    graph.bv.write_bytes(RO_DATA, b"text\x00")
    rows = (Row(1, 0, "f", 0, (), "", Fact("constant", value=RO_DATA, size=8)),)
    assert adapter.value_contexts(graph.bv, TraceResult(rows, 1, 1, False, False, ()), ParamInfo(0)) == {}
    pointer = ParamInfo(0, pointer=True)
    assert adapter.value_contexts(graph.bv, TraceResult(rows, 1, 1, False, False, ()), pointer)[RO_DATA].string == \
        "text"


def test_context_values_are_capped(graph):
    rows = tuple(Row(i, 0, "f", 0, (), "", Fact("constant", value=i, size=8)) for i in range(5000))
    found = adapter._context_values(TraceResult(rows, 1, 1, False, False, ()), 64, False)
    assert len(found) == 4096


# --------------------------------------------------------------------------- annotations


def annotated_graph():
    graph = ILGraph()
    target = graph.function(BASE + 0x1000, "Target", ("a",))
    caller = graph.function(BASE + 0x2000, "Caller", ())
    for number in range(3):
        caller.call(BASE + 0x2010 + number * 0x10, target.func.start, [caller.const(number + 1)])
    result = trace_parameter(adapter.BnOracle(graph.bv), target.func.start, 0)
    return graph, caller.func, result


def test_tags_and_comments_in_one_undo_step():
    graph, func, result = annotated_graph()
    func.set_comment_at(BASE + 0x2010, "my note")
    summary = adapter.apply_annotations(graph.bv, result, "Target", "arg1", tag=True, comment=True)
    assert (summary.addresses, summary.tags_added, summary.comments_written) == (3, 3, 3)
    assert graph.bv.undo_groups == 1 and graph.bv.get_tag_type(adapter.TAG_TYPE).icon == adapter.TAG_ICON
    assert func.get_comment_at(BASE + 0x2010) == "my note\n[constant-use] Target arg1: 0x1"
    assert [t.data for t in func.get_tags_at(BASE + 0x2020)] == ["Target arg1: 0x2"]
    assert dict(summary.rows())["Tags added"] == "3"


def test_reruns_replace_only_their_own_tags_and_lines():
    graph, func, result = annotated_graph()
    graph.bv.create_tag_type("Other", "x")
    func.add_tag("Other", "keep", BASE + 0x2010)
    func.add_tag(adapter.TAG_TYPE, "Elsewhere arg1: 0x9", BASE + 0x2010)
    assert len(func.tags) == 1  # as in Binary Ninja: no tag type, no tag
    graph.bv.create_tag_type(adapter.TAG_TYPE, adapter.TAG_ICON)
    func.add_tag(adapter.TAG_TYPE, "Elsewhere arg1: 0x9", BASE + 0x2010)
    adapter.apply_annotations(graph.bv, result, "Target", "arg1", tag=True, comment=True)
    summary = adapter.apply_annotations(graph.bv, result, "Target", "arg1", tag=True, comment=True)
    assert summary.tags_replaced == 3 and summary.comments_written == 0
    assert sorted(t.data for t in func.get_tags_at(BASE + 0x2010)) == ["Elsewhere arg1: 0x9", "Target arg1: 0x1",
                                                                         "keep"]
    assert func.get_comment_at(BASE + 0x2010).count("[constant-use]") == 1


def test_nothing_is_written_when_cancelled_or_not_asked():
    graph, func, result = annotated_graph()
    assert adapter.apply_annotations(graph.bv, result, "T", "arg1", tag=False, comment=False).addresses == 0
    cancelled = TraceResult(result.rows, 1, 1, True, False, ())
    assert adapter.apply_annotations(graph.bv, cancelled, "T", "arg1", tag=True, comment=True).addresses == 0
    assert func.tags == [] and func.comments == {}


def test_an_exception_reverts_every_change():
    graph, func, result = annotated_graph()
    func.fail["set_comment_at"] = RuntimeError("disk full")
    with pytest.raises(RuntimeError):
        adapter.apply_annotations(graph.bv, result, "Target", "arg1", tag=True, comment=True)
    assert func.tags == [] and graph.bv.reverted == 1 and graph.bv.get_tag_type(adapter.TAG_TYPE) is None


def test_cancelling_annotations_reverts():
    graph, func, result = annotated_graph()
    summary = adapter.apply_annotations(graph.bv, result, "Target", "arg1", tag=True, comment=True,
                                        should_cancel=lambda: True)
    assert summary.cancelled and summary.reverted and func.tags == []
    assert any("every change of this run was undone" in t for t in bn.logs("warn"))


def test_the_undo_fallback_without_transactions():
    graph, func, result = annotated_graph()
    bv = graph.bv
    bv.undoable_transaction = None
    summary = adapter.apply_annotations(bv, result, "Target", "arg1", tag=True, comment=False)
    assert summary.tags_added == 3 and bv.undo_groups == 1
    func.fail["add_tag"] = RuntimeError("no")
    with pytest.raises(RuntimeError):
        adapter.apply_annotations(bv, result, "Target", "arg1", tag=True, comment=False)
    assert len(func.tags) == 3 and bv.reverted == 1
    bv.revert_undo_actions = None
    with pytest.raises(RuntimeError):
        adapter.apply_annotations(bv, result, "Target", "arg1", tag=True, comment=False)
    bv.revert_undo_actions = bn.BinaryView.revert_undo_actions.__get__(bv)
    bv.begin_undo_actions = None
    bv.commit_undo_actions = None
    func.fail.clear()
    assert adapter.apply_annotations(bv, result, "Target", "arg1", tag=True, comment=False).tags_added == 3
    summary = adapter.apply_annotations(bv, result, "Target", "arg1", tag=True, comment=False,
                                        should_cancel=lambda: True)
    assert summary.cancelled and not summary.reverted
    assert any("changes made so far are kept" in t for t in bn.logs("warn"))


def test_rows_outside_functions_are_skipped_and_progress_reported():
    graph = ILGraph()
    graph.function(BASE + 0x2000, "Caller", ())
    rows = tuple(Row(BASE + 0x2000 + i, BASE + 0x2000, "Caller", 0, (), "", Fact("constant", value=i))
                 for i in range(300)) + (Row(BASE + 0x9000, "nokey", "x", 0, (), "", Fact("constant", value=1)),)
    seen = []
    summary = adapter.apply_annotations(graph.bv, TraceResult(rows, 1, 1, False, False, ()), "T", "arg1", tag=False,
                                        comment=True, progress=seen.append)
    assert summary.addresses == 300 and summary.skipped == 1 and seen == ["Annotating call sites (256/301)"]


def test_remove_annotations():
    graph, func, result = annotated_graph()
    func.set_comment_at(BASE + 0x2010, "my note")
    graph.bv.create_tag_type("Other", "x")
    func.add_tag("Other", "keep", BASE + 0x2010)
    adapter.apply_annotations(graph.bv, result, "Target", "arg1", tag=True, comment=True)
    tags, comments = adapter.remove_annotations(graph.bv)
    assert (tags, comments) == (3, 3)
    assert func.get_comment_at(BASE + 0x2010) == "my note" and func.get_comment_at(BASE + 0x2020) == ""
    assert [t.data for _a, _addr, t in func.tags] == ["keep"]
    assert adapter.remove_annotations(graph.bv) == (0, 0)
    adapter.apply_annotations(graph.bv, result, "Target", "arg1", tag=True, comment=True)
    with pytest.raises(AnalysisCancelled):
        adapter.remove_annotations(graph.bv, should_cancel=lambda: True)
    assert len(func.tags) == 4


def test_remove_reports_progress():
    graph = ILGraph()
    for number in range(1100):
        graph.bv.add_function(BASE + number * 0x10, f"f{number}", size=0x10)
    seen = []
    adapter.remove_annotations(graph.bv, progress=seen.append)
    assert seen == ["Removing tags and comments (1024/1100 functions)"]


# --------------------------------------------------------------------------- possible values at a variable use


def test_a_finite_set_at_the_use_is_the_answer(fb):
    rbx = fb.reg("rbx", 3)
    fb.phi(rbx, [fb.reg("rbx", 1), fb.reg("rbx", 2)])
    info = describe(fb, fb.use(rbx, 4, pvs=PVS.in_set_of_values([0, 1])))
    assert (info.op, info.values) == (OP_SET, (0, 1))
    info = describe(fb, fb.use(rbx, 4, pvs=PVS.constant(5)))
    assert (info.op, info.value) == (OP_CONST, 5)
    info = describe(fb, fb.use(rbx, 4, pvs=PVS.stack_frame_offset(-0x10)))
    assert (info.op, info.value) == (OP_STACK, -0x10)
    info = describe(fb, fb.use(rbx, 4, pvs=PVS.of_type(RVT.ReturnAddressValue)))
    assert info.op == OP_COPY and info.constraint == ""  # nothing useful: the walk goes on


def test_excluded_values_and_ranges_at_the_use_become_constraints(fb):
    arg = fb.param(0)
    info = describe(fb, fb.use(arg, 4, pvs=PVS.not_in_set_of_values([0])))
    assert (info.op, info.constraint, info.values) == (OP_COPY, "not-in-set", (0,))
    info = describe(fb, fb.use(arg, 4, pvs=PVS.unsigned_range_value([bn.ValueRange(0, 15, 1)])))
    assert (info.op, info.constraint, info.ranges, info.signed) == (OP_COPY, "range", ((0, 15, 1),), False)
    field = describe(fb, fb.expr("MLIL_VAR_SSA_FIELD", 2, src=arg, offset=0,
                                 pvs=PVS.signed_range_value([bn.ValueRange(-1, 1, 1)])))
    assert (field.transform, field.constraint, field.signed) == ("trunc", "range", True)


def test_a_guard_at_the_call_drops_phi_members_and_annotates_the_rest(graph):
    """phi(0, arg1) passed where Binary Ninja knows the value is not 0 (DeleteVolumeMountPointW shape)."""
    target = graph.function(BASE + 0x1000, "CreateFileInternal", ("name",))
    wrapper = graph.function(BASE + 0x2000, "DeleteVolumeMountPointW", ("path",))
    rcx = wrapper.reg("rcx", 3)
    zero = wrapper.reg("rcx", 1)
    wrapper.define(zero, wrapper.const(0))
    wrapper.phi(rcx, [zero, wrapper.param(0)])
    wrapper.call(BASE + 0x2040, target.func.start, [wrapper.use(rcx, 8, pvs=PVS.not_in_set_of_values([0]))])
    oracle = adapter.BnOracle(graph.bv)
    (row,) = trace_parameter(oracle, target.func.start, 0).rows
    assert row.fact.reason.startswith("no direct callers: parameter 1 of DeleteVolumeMountPointW")
    assert row.fact.note == "possible values at the use: not {0x0}"
    user = graph.function(BASE + 0x3000, "User", ())
    user.call(BASE + 0x3010, wrapper.func.start, [user.const(0)])
    user.call(BASE + 0x3020, wrapper.func.start, [user.const_ptr(BASE + 0x10000)])
    result = trace_parameter(oracle, target.func.start, 0)
    assert [(r.address, r.fact.value) for r in result.rows] == [(BASE + 0x3020, BASE + 0x10000)]
    assert result.notes and result.notes[0].startswith("2 values found by the walk were left out")


def test_a_range_at_the_call_keeps_only_values_inside_it(graph):
    target = graph.function(BASE + 0x1000, "Target", ("a",))
    caller = graph.function(BASE + 0x2000, "Caller", ())
    value = caller.reg("eax", 3)
    caller.phi(value, [caller.reg("eax", 1), caller.reg("eax", 2)])
    caller.define(bn.SSAVariable(caller.ssa_function.definitions[value].src[0].var, 1), caller.const(3, 4))
    caller.define(bn.SSAVariable(caller.ssa_function.definitions[value].src[1].var, 2), caller.const(40, 4))
    caller.call(BASE + 0x2010, target.func.start,
                [caller.use(value, 4, pvs=PVS.unsigned_range_value([bn.ValueRange(0, 15, 1)]))])
    rows = trace_parameter(adapter.BnOracle(graph.bv), target.func.start, 0).rows
    assert [r.fact.value for r in rows] == [3]


# --------------------------------------------------------------------------- IL shapes at call sites


def test_a_call_that_is_not_the_first_llil_instruction_at_its_address(graph):
    target = graph.function(BASE + 0x1000, "Target", ("a",))
    caller = graph.function(BASE + 0x2000, "Caller", ())
    caller.call(BASE + 0x2010, target.func.start, [caller.const(0x55)])
    caller.more_llil(BASE + 0x2010)  # e.g. a delay slot lifted first
    assert caller.func.get_llil_at(BASE + 0x2010).operation == bn.LowLevelILOperation.LLIL_SET_REG
    (row,) = trace_parameter(adapter.BnOracle(graph.bv), target.func.start, 0).rows
    assert row.fact.value == 0x55
    assert adapter.target_at(graph.bv, BASE + 0x2010).name == "Target"


def test_separate_parameter_lists_are_flattened(graph):
    target = graph.function(BASE + 0x1000, "Target", ("a", "b", "c", "d"))
    caller = graph.function(BASE + 0x2000, "Caller", ())
    inner = caller.expr("MLIL_SHARED_PARAM_SLOT", 0, params=[caller.const(2), caller.const(3)])
    listed = caller.expr("MLIL_SEPARATE_PARAM_LIST", 0, params=[caller.const(1), inner])
    caller.call(BASE + 0x2010, target.func.start, [caller.const(0), listed])
    oracle = adapter.BnOracle(graph.bv)
    assert [trace_parameter(oracle, target.func.start, i).rows[0].fact.value for i in range(4)] == [0, 1, 2, 3]
    nested = []
    for _ in range(10):
        nested = [caller.expr("MLIL_SEPARATE_PARAM_LIST", 0, params=nested or [caller.const(9)])]
    assert len(adapter._flat_params(nested)) == 1  # nesting deeper than 4 is not opened


def test_a_jump_listed_among_the_callers_is_not_a_call(graph):
    target = graph.function(BASE + 0x1000, "Target", ("a",))
    caller = graph.function(BASE + 0x2000, "Caller", ())
    caller.raw_call_site(BASE + 0x2010, target.func.start, llil_op="LLIL_JUMP")
    caller.parameter_value(BASE + 0x2010, 0, bn.const_value(0x99))  # not to be reported as a value
    (row,) = trace_parameter(adapter.BnOracle(graph.bv), target.func.start, 0).rows
    assert row.fact.kind == "untraced"
    assert row.fact.reason == "not a call instruction (Binary Ninja lists jumps to a function among its callers)"


def test_a_thunk_target_also_lists_the_calls_of_its_destination(graph):
    target = graph.function(BASE + 0x1000, "Target", ("a",))
    thunk = graph.function(BASE + 0x1100, "j_Target", ("a",), is_thunk=True)
    thunk.call(BASE + 0x1100, target.func.start, [thunk.use(thunk.param(0))], op="MLIL_TAILCALL")
    caller = graph.function(BASE + 0x2000, "Caller", ())
    caller.call(BASE + 0x2010, target.func.start, [caller.const(1)])
    caller.call(BASE + 0x2020, thunk.func.start, [caller.const(2)])
    assert adapter.thunk_destination(graph.bv, thunk.func.start) == target.func.start
    assert adapter.thunk_destination(graph.bv, target.func.start) is None
    rows = trace_parameter(adapter.BnOracle(graph.bv), thunk.func.start, 0).rows
    assert [(r.fact.value, r.via) for r in rows] == [(1, ""), (2, "thunk j_Target")]
    plain = trace_parameter(adapter.BnOracle(graph.bv, follow_thunks=False), thunk.func.start, 0).rows
    assert [r.fact.value for r in plain] == [2]
    iat = BASE + 0x10800
    jmp = graph.function(BASE + 0x1200, "j_CreateFileW", (), is_thunk=True)
    jmp.call(BASE + 0x1200, iat, [], op="MLIL_TAILCALL", iat=True)
    assert adapter.thunk_destination(graph.bv, jmp.func.start) == iat
    lonely = graph.function(BASE + 0x1300, "j_nothing", (), is_thunk=True)
    assert adapter.thunk_destination(graph.bv, lonely.func.start) is None


# --------------------------------------------------------------------------- small helpers


def test_ui_helpers_and_logging():
    adapter.log("info", "hello")
    assert bn.LOG[-1] == ("info", "hello", "Constant Use")
    assert adapter.ui_enabled() is False
    bn.set_ui(True)
    assert adapter.ui_enabled() is True
    adapter.show_message("T", "text", warning=True)
    adapter.show_message("T", "text", error=True)
    adapter.show_message("T", "text")
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.WarningIcon, bn.MessageBoxIcon.ErrorIcon,
                                           bn.MessageBoxIcon.InformationIcon]
    adapter.show_report(None, "t", "md", "plain")
    view = bn.BinaryView(b"")
    adapter.show_report(view, "t", "md", "plain")
    assert bn.REPORTS == [(None, "t", "md", "plain"), (view, "t", "md", "plain")]


def test_ui_probe_failures_are_false(monkeypatch):
    monkeypatch.setattr(bn, "core_ui_enabled", lambda: 1 / 0)
    assert adapter.ui_enabled() is False
    monkeypatch.setattr(bn, "core_ui_enabled", None)
    assert adapter.ui_enabled() is False


def test_view_arch_and_analysis_state():
    bv = bn.BinaryView(b"", arch=bn.Architecture("x86", 4, bn.Endianness.BigEndian))
    assert adapter.view_arch(bv) == (4, True)
    bv.arch = bn.Architecture("odd", 3)
    assert adapter.view_arch(bv) == (8, False)
    assert not adapter.analysis_busy(bv)
    bv.analysis_state = bn.AnalysisState.AnalyzeState
    assert adapter.analysis_busy(bv)
    assert not adapter.analysis_busy(object())


def test_function_names():
    graph = ILGraph()
    fb = graph.function(BASE + 0x1000, "Named", ())
    oracle = adapter.BnOracle(graph.bv)
    assert oracle.function_name(BASE + 0x1000) == "Named" and oracle.function_name(BASE + 0x1000) == "Named"
    graph.bv.add_symbol(bn.SymbolType.ImportAddressSymbol, BASE + 0x10000, "imp\x00name")
    assert oracle.function_name(BASE + 0x10000) == "imp\\x00name"
    assert oracle.function_name(BASE + 0x5000) == f"sub_{BASE + 0x5000:x}" and oracle.function_name("x") == "?"
    assert adapter._function_name(object()) == "?" and fb.func.name == "Named"
    assert adapter._identity(object()) is None and adapter._var_name(object()) == "a variable"
