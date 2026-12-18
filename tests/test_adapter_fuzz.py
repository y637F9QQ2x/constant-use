"""Seeded fuzzing of the adapter over hostile Binary Ninja analysis objects (2000 rounds each).

The objects are duck-typed stand-ins whose attributes have the wrong types,
huge sets and ranges, long phi lists, or raise when they are read.  Every
answer must be an ``ExprInfo`` (or an exception the tracer turns into a
row), every trace a ``TraceResult``, and every text escaped.
"""

from __future__ import annotations

import itertools
import os
import random
import time

import binaryninja as bn

from constant_use import bn_adapter as adapter
from constant_use.core.model import ExprInfo, Fact, ParamInfo, Row, Target, TraceResult
from constant_use.core.render import ValueContext
from constant_use.core.trace import trace_parameter, trace_value
from constant_use.core.values import is_int

ROUNDS = 2000
CPU_SECONDS = 30.0
OPERATIONS = [op for op in bn.MediumLevelILOperation] + [None, 5, "MLIL_CONST"]
VALUE_TYPES = [kind for kind in bn.RegisterValueType] + [None, "ConstantValue", 3]
ERRORS = (RuntimeError, ValueError, KeyError, AttributeError, TypeError, OverflowError, MemoryError, RecursionError)
JUNK = (None, 0, 1, -1, 2 ** 64 - 1, 2 ** 200, -(2 ** 70), True, "7", 3.5, b"x", [1], {"a": 1})
TEXTS = ("", "name", "bad\x00name\n", "\u202eevil\u200b", "\ud800lone", "x" * 5000, "|`*_[]<>#")


class Lazy:
    """A field that is made when it is first read (deep object trees stay cheap)."""

    def __init__(self, make) -> None:
        self.make = make


class Hostile:
    """Attributes from ``fields`` (a :class:`Lazy` one is made on first read); a name in ``raising`` raises."""

    def __init__(self, fields: dict, raising: dict) -> None:
        self.__dict__["_fields"] = fields
        self.__dict__["_raising"] = raising

    def __getattr__(self, name):
        raising = self.__dict__["_raising"]
        if name in raising:
            raise raising[name]
        fields = self.__dict__["_fields"]
        if name in fields:
            if isinstance(fields[name], Lazy):
                fields[name] = fields[name].make()
            return fields[name]
        raise AttributeError(name)

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other


class Maker:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def raising(self, names) -> dict:
        rng = self.rng
        return {name: rng.choice(ERRORS)("hostile") for name in names if rng.random() < 0.08}

    def junk(self):
        return self.rng.choice(JUNK)

    def number(self):
        rng = self.rng
        return rng.getrandbits(rng.choice((8, 32, 64))) if rng.random() < 0.8 else self.junk()

    def register_value(self):
        rng = self.rng
        fields = {"type": rng.choice(VALUE_TYPES), "value": self.number(), "offset": self.number()}
        return Hostile(fields, self.raising(fields))

    def possible(self):
        rng = self.rng
        count = rng.choice((0, 1, 3, 70000 if rng.random() < 0.01 else 10))
        fields = {
            "type": rng.choice(VALUE_TYPES), "value": self.number(), "offset": self.number(),
            "values": rng.choice((set, list, tuple))(rng.getrandbits(64) for _ in range(count))
            if rng.random() < 0.8 else self.junk(),
            "ranges": [Hostile({"start": self.number(), "end": self.number(), "step": self.number()}, {})
                       for _ in range(rng.choice((0, 1, 3, 100 if rng.random() < 0.05 else 2)))]
            if rng.random() < 0.8 else self.junk(),
            "mapping": {rng.getrandbits(8): self.number() for _ in range(rng.choice((0, 3)))}
            if rng.random() < 0.8 else self.junk(),
        }
        return Hostile(fields, self.raising(fields))

    def variable(self):
        rng = self.rng
        fields = {"source_type": rng.choice(list(bn.VariableSourceType) + [None, 9]), "index": self.number(),
                  "storage": self.number(), "name": rng.choice(TEXTS + (None, 5))}
        return Hostile(fields, self.raising(fields))

    def ssa_var(self):
        fields = {"var": self.variable(), "version": self.rng.choice((0, 1, 2, -1, None, "1"))}
        return Hostile(fields, self.raising(fields))

    def ssa_function(self, depth: int):
        rng = self.rng

        def definition(var):
            choice = rng.random()
            if choice < 0.1:
                raise rng.choice(ERRORS)("definition")
            if choice < 0.3:
                return None
            return self.expression(depth + 1)

        fields = {"get_ssa_var_definition": definition,
                  "get_ssa_var_value": lambda var: self.register_value()}
        return Hostile(fields, {})

    def expression(self, depth: int = 0):
        rng = self.rng
        fields = {
            "operation": rng.choice(OPERATIONS), "size": rng.choice((0, 1, 2, 4, 8, 16, -1, None, "4")),
            "expr_index": self.number(), "constant": self.number() if rng.random() < 0.9 else 1.5,
            "offset": self.number(), "value": Lazy(self.register_value), "possible_values": Lazy(self.possible),
            "function": Lazy(lambda: self.ssa_function(depth)) if depth < 3 else None,
        }
        if depth < 3:
            fields["src"] = Lazy(lambda: rng.choice((
                self.expression(depth + 1), self.ssa_var(), self.variable(), self.junk(),
                [self.ssa_var() for _ in range(rng.choice((2, 1500 if rng.random() < 0.02 else 3)))])))
            fields["dest"] = Lazy(lambda: rng.choice((self.expression(depth + 1), self.junk())))
            fields["params"] = Lazy(lambda: rng.choice(([self.expression(depth + 1) for _ in range(2)], self.junk())))
        return Hostile(fields, self.raising(fields))

    def function(self):
        rng = self.rng
        fields = {"start": self.number(), "name": rng.choice(TEXTS + (None,)),
                  "parameter_vars": rng.choice(([self.variable() for _ in range(3)], self.junk(), range(10 ** 9))),
                  "is_thunk": rng.choice((True, False, None, "yes")), "arch": None}
        return Hostile(fields, self.raising(fields))


def hostile_view(rng: random.Random) -> bn.BinaryView:
    data = bytes(rng.getrandbits(8) for _ in range(0x200))
    view = bn.BinaryView(data, start=0x1000, segments=[
        bn.Segment(0x1000, 0x100, bn.SegmentFlag.SegmentReadable),
        bn.Segment(0x1100, 0x100, bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable)])
    for _ in range(rng.randint(0, 4)):
        view.add_symbol(rng.choice(list(bn.SymbolType)), 0x1000 + rng.randrange(0x200), rng.choice(TEXTS))
        view.add_string(0x1000 + rng.randrange(0x200), rng.choice(list(bn.StringType)),
                        rng.choice((0, 1, 5, 600, -3)))
    if rng.random() < 0.1:
        view.fail["read"] = rng.choice(ERRORS)("read")
    return view


class CpuBudget:
    """A CPU-time (``process_time``) algorithmic-regression guard, not a benchmark: load cannot flake it."""

    def __enter__(self):
        self.start = time.process_time()

    def __exit__(self, *exc):
        spent = time.process_time() - self.start
        if os.environ.get("CONSTANT_USE_PERF"):
            assert spent < CPU_SECONDS


def test_fuzz_describe_over_hostile_il():
    rng = random.Random(0xAD47)
    make = Maker(rng)
    with CpuBudget():
        for _ in range(ROUNDS):
            oracle = adapter.BnOracle(hostile_view(rng))
            func = make.function()
            handle = rng.choice((adapter._Expr(func, make.expression()),
                                 adapter._Var(func, make.ssa_function(0), make.ssa_var()),
                                 adapter._Value(make.register_value(), rng.choice((4, 8)), "why"),
                                 adapter._Several(tuple(make.ssa_var() for _ in range(3))), "odd"))
            try:
                info = oracle.describe(handle)
            except Exception:
                info = None  # the tracer turns it into an 'analysis error' row
            assert info is None or isinstance(info, ExprInfo)
            result = trace_value(oracle, handle, 1, "f", 2)
            assert isinstance(result, TraceResult) and all(isinstance(row.fact, Fact) for row in result.rows)


def test_fuzz_value_contexts_over_hostile_views():
    rng = random.Random(0xC0E7)
    with CpuBudget():
        for _ in range(ROUNDS):
            view = hostile_view(rng)
            rows = []
            for number in range(rng.randint(0, 6)):
                value = rng.choice((0x1000 + rng.randrange(0x200), rng.getrandbits(64), 0))
                pointer = rng.random() < 0.5
                fact = rng.choice((Fact("constant", value=value, size=rng.choice((1, 4, 8)), pointer=pointer),
                                   Fact("set", values=tuple(sorted({value, value + 1})), size=8),
                                   Fact("global", value=value, size=8), Fact("untraced", reason="x")))
                rows.append(Row(number, 1, "f", 0, (), "", fact))
            members = tuple((rng.choice(TEXTS), rng.getrandbits(32)) for _ in range(rng.randint(0, 5))) + \
                tuple(rng.choice((("bad", "3"), [5], None)) for _ in range(rng.randint(0, 2)))
            param = ParamInfo(0, size=rng.choice((0, 4)), pointer=rng.random() < 0.5, enum_members=members)
            contexts = adapter.value_contexts(view, TraceResult(tuple(rows), 1, 1, False, False, ()), param)
            for context in contexts.values():
                assert isinstance(context, ValueContext)
                for text in (context.symbol, context.string, context.enum, context.note):
                    assert isinstance(text, str) and not [c for c in text if ord(c) < 0x20 or c == "\u202e"]


def test_fuzz_prototypes_call_sites_and_lines():
    rng = random.Random(0x9A7A)
    make = Maker(rng)
    type_classes = list(bn.TypeClass) + [None, 99]
    with CpuBudget():
        for _ in range(ROUNDS):
            view = hostile_view(rng)
            fields = {"type_class": rng.choice(type_classes), "width": make.junk() if rng.random() < 0.3 else 4,
                      "signed": rng.choice((True, None, "x", Hostile({"value": True}, {}))),
                      "members": rng.choice(([Hostile({"name": rng.choice(TEXTS), "value": make.number()}, {})
                                              for _ in range(3)], make.junk(), range(10 ** 9))),
                      "target": rng.choice((lambda bv: None, make.junk())), "parameters": make.junk()}
            hostile_type = Hostile(fields, make.raising(fields))
            info = adapter.param_info(view, rng.randint(0, 255), rng.choice(TEXTS + (None,)), hostile_type)
            assert isinstance(info, ParamInfo) and "\n" not in info.type_text and "\n" not in info.label
            func = make.function()
            func.__dict__["_fields"]["type"] = hostile_type
            view._functions[0x1000] = func
            params, varargs = adapter.prototype(view, Target(0x1000, "t", "function", 0x1000))
            assert isinstance(params, list) and isinstance(varargs, bool)
            references = [Hostile({"function": rng.choice((make.function(), None, make.junk())),
                                   "address": make.number(), "arch": None}, make.raising(("function", "address")))
                          for _ in range(rng.randint(0, 5))]
            view.get_callers = lambda address, refs=references: iter(refs)
            oracle = adapter.BnOracle(view, follow_thunks=rng.random() < 0.5)
            try:
                sites = oracle.call_sites(0x1000)
            except Exception:
                sites = []
            assert all(isinstance(site.address, int) for site in sites)
            result = trace_parameter(oracle, 0x1000, rng.randint(0, 3))
            assert isinstance(result, TraceResult)
            instruction = Hostile({"function": Hostile({"source_function": make.function()}, {}),
                                   "address": make.number(), "mlil": make.expression(), "mlils": make.junk(),
                                   "vars_read": [make.variable() for _ in range(rng.randint(0, 3))]}, {})
            variables = adapter.hlil_variables(instruction)
            assert len(variables) <= adapter.MAX_HLIL_VARS
            try:
                start = adapter.hlil_start(instruction, rng.choice(variables or [make.variable()]))
            except Exception:
                continue  # the command reports it and stops
            assert isinstance(start, adapter.LineStart)


class Counted(Hostile):
    """A :class:`Hostile` that counts how often its ``operands`` are read (in ``reads``)."""

    def __init__(self, fields: dict, raising: dict, reads: list) -> None:
        super().__init__(fields, raising)
        self.__dict__["_reads"] = reads

    def __getattr__(self, name):
        if name == "operands":
            self.__dict__["_reads"].append(1)
        return super().__getattr__(name)


USE = bn.MediumLevelILOperation.MLIL_VAR_SSA
USE_FIELD = bn.MediumLevelILOperation.MLIL_VAR_SSA_FIELD


def operand_tree(make: Maker, wanted: bn.Variable, reads: list):
    """A random MLIL SSA operand tree: reads of ``wanted`` (and of other variables), cycles, nested and huge
    lists, junk operands and attributes that raise."""
    rng = make.rng
    pool: list = []

    def node(depth: int):
        roll = rng.random()
        if depth and roll < 0.35:
            var = wanted if rng.random() < 0.8 else make.variable()
            if rng.random() < 0.7:
                src = bn.SSAVariable(var, rng.choice((0, 1, 2, 3)))
            else:
                src = rng.choice((make.ssa_var(), make.junk()))
            fields = {"operation": rng.choice((USE, USE_FIELD)), "src": src,
                      "expr_index": rng.choice((rng.randint(0, 5), make.junk()))}
            made = Counted(fields, make.raising(("src", "expr_index", "operation")), reads)
        else:
            fields = {"operation": rng.choice(OPERATIONS), "expr_index": make.number(),
                      "operands": Lazy(lambda: children(depth))}
            made = Counted(fields, make.raising(("operation", "operands")), reads)
        pool.append(made)
        return made

    def children(depth: int):
        choice = rng.random()
        if choice < 0.05:
            return make.junk()  # not a list
        if choice < 0.1 and pool:
            return [rng.choice(pool), rng.choice(pool)]  # a cycle back into the tree
        if choice < 0.13:
            nested: list = [node(depth + 1)]
            for _ in range(rng.choice((10, 5000))):
                nested = [nested]  # lists inside lists, deeper than any recursion limit
            return nested
        if choice < 0.16:
            return [node(depth + 1)] * rng.choice((100, 100_000))  # one expression, very many times
        if depth > 40 and rng.random() < 0.5:
            return [make.junk(), make.junk()]
        return [node(depth + 1) if rng.random() < 0.6 else rng.choice((make.junk(), make.ssa_var()))
                for _ in range(rng.randint(0, 4))]

    return node(0)


def test_fuzz_the_operand_walk_of_a_line_over_hostile_trees():
    rng = random.Random(0x0FE7)
    make = Maker(rng)
    function = bn.Function(None, 0x1000, "f")
    wanted = bn.Variable(function, bn.VariableSourceType.RegisterVariableSourceType, 0, 7)
    identity = adapter._identity(wanted)
    found_any = 0
    with CpuBudget():
        for _ in range(ROUNDS):
            reads: list = []
            tree = operand_tree(make, wanted, reads)
            found = adapter._use_expressions(tree, identity)
            assert isinstance(found, list) and len(found) <= adapter.MAX_HLIL_VARS
            assert len(reads) <= adapter._MAX_OPERAND_NODES  # the walk is capped, whatever the tree
            marks = set()
            for expr in found:
                assert expr.operation in (USE, USE_FIELD) and expr.src.var == wanted
                assert isinstance(expr.src.version, int)
                size = adapter._safe(lambda expr=expr: expr.size)
                offset = adapter._safe(lambda expr=expr: expr.offset) if expr.operation == USE_FIELD else 0
                marks.add((expr.src.version, expr.operation, size if is_int(size) else None,
                           offset if is_int(offset) else None))
            assert len(marks) == len(found)  # each SSA version read in the same way once
            found_any += bool(found)
            instruction = Hostile({"function": Hostile({"source_function": make.function()}, {}),
                                   "address": rng.getrandbits(32), "mlil": tree, "mlils": make.junk()}, {})
            try:
                start = adapter.hlil_start(instruction, wanted)
            except Exception:
                continue  # the command reports it and stops
            assert isinstance(start, adapter.LineStart)
            if found:
                handles = start.handle.handles if isinstance(start.handle, adapter._Several) else (start.handle,)
                assert [handle.expr for handle in handles] == found
    assert found_any > ROUNDS // 10


def hostile_llil_function(make: Maker):
    """``Function.llil_if_available`` of a thunk: one block whose last instruction may be a tail call, or junk."""
    rng = make.rng

    def instruction():
        call = make.expression()
        call.__dict__["_fields"]["operation"] = rng.choice((bn.MediumLevelILOperation.MLIL_TAILCALL,
                                                             bn.MediumLevelILOperation.MLIL_CALL,
                                                             rng.choice(OPERATIONS)))
        fields = {"mlils": rng.choice(([call], [call, make.expression()], make.junk())), "mlil": call,
                  "address": make.number(), "operation": rng.choice(list(bn.LowLevelILOperation) + [None])}
        return Hostile(fields, make.raising(fields))

    roll = rng.random()
    if roll < 0.1:
        return make.junk()
    if roll < 0.2:
        return Hostile({}, {"basic_blocks": rng.choice(ERRORS)("blocks")})
    block = rng.choice(([instruction() for _ in range(rng.randint(0, 4))], make.junk(),
                        Hostile({}, {"__getitem__": KeyError("x")})))
    blocks = rng.choice(([block], [block, block], [], itertools.count(), make.junk()))
    return Hostile({"basic_blocks": blocks}, {})


def test_fuzz_thunk_destinations_over_hostile_llil():
    rng = random.Random(0x7A11)
    make = Maker(rng)
    resolved = 0
    with CpuBudget():
        for _ in range(ROUNDS):
            view = hostile_view(rng)
            functions = {}
            for address in (0x1000, 0x1040, 0x1080):
                func = make.function()
                fields = func.__dict__["_fields"]
                fields["start"] = address  # Binary Ninja's functions always have one
                func.__dict__["_raising"].pop("start", None)
                fields["is_thunk"] = rng.random() < 0.8
                fields["llil_if_available"] = Lazy(lambda: hostile_llil_function(make))
                fields["get_llils_at"] = rng.choice((lambda *a: [], lambda *a: make.junk(),
                                                     lambda *a: [hostile_llil_function(make)]))
                fields["get_llil_at"] = lambda *a: None
                functions[address] = func
            view._functions.update(functions)
            callees = rng.choice(([], [rng.choice((0x1040, 0x1080, 2 ** 64 + 5, -8))], [make.junk()],
                                  itertools.count(0x1000, 0x40)))
            view.get_callees = lambda addr, func=None, arch=None, callees=callees: callees
            if rng.random() < 0.1:
                view.get_callees = lambda *a: (_ for _ in ()).throw(RuntimeError("callees"))
            destination = adapter.thunk_destination(view, 0x1000)
            assert destination is None or (isinstance(destination, int) and 0 <= destination < 2 ** 64)
            resolved += destination is not None
            view.get_functions_containing = lambda addr, plat=None: [functions[0x1000]]
            target = adapter.target_at(view, 0x1000)
            assert target is None or (isinstance(target.key, int) and 0 <= target.key < 2 ** 64)
    assert resolved > ROUNDS // 20
