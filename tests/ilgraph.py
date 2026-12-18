"""Build fake MLIL SSA functions (on top of the fake Binary Ninja API) for the adapter and plugin tests.

``ILGraph`` owns a view; ``ILGraph.function`` adds a function with a
prototype and parameter variables and returns a :class:`FunctionBuilder`
that creates SSA variables, expressions, definitions, phi joins and calls.
A call registers itself with the view (``get_callers``), the function's
LLIL-to-MLIL mapping (``get_llils_at(...)``, each with its non-SSA ``mlils``)
and the SSA form, like Binary Ninja's own IL.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import binaryninja as bn

OP = bn.MediumLevelILOperation
REG = bn.VariableSourceType.RegisterVariableSourceType
STACK = bn.VariableSourceType.StackVariableSourceType
RVT = bn.RegisterValueType
BASE = 0x180000000
SIZE = 0x40000


class FunctionBuilder:
    def __init__(self, graph: "ILGraph", func: bn.Function) -> None:
        self.graph = graph
        self.bv = graph.bv
        self.func = func
        self.mlil = bn.MediumLevelILFunction(func)
        self.ssa_function = bn.MediumLevelILFunction(func, ssa=True)
        self.mlil._ssa_form = self.ssa_function
        self.ssa_function._non_ssa_form = self.mlil
        func._mlil = self.mlil
        self._storage = 1000
        self.param_vars: List[bn.Variable] = []

    # -- variables

    def var(self, name: str, source: Any = REG, storage: Optional[int] = None,
            vtype: Optional[bn.Type] = None) -> bn.Variable:
        """A variable ``name``; ``vtype`` is its type in the function (``Variable.type``; None gives it none)."""
        if storage is None:
            self._storage += 1
            storage = self._storage
        variable = bn.Variable(self.func, source, 0, storage)
        self.func._var_names[variable._identity] = name
        if vtype is not None:
            self.func._var_types[variable._identity] = vtype
        return variable

    def set_params(self, names: Sequence[str], sources: Optional[Sequence[Any]] = None) -> List[bn.Variable]:
        kinds = list(sources) if sources is not None else [REG] * len(names)
        self.param_vars = [self.var(name, kind, 100 + i) for i, (name, kind) in enumerate(zip(names, kinds))]
        self.func._params = list(self.param_vars)
        return self.param_vars

    def param(self, index: int) -> bn.SSAVariable:
        return bn.SSAVariable(self.param_vars[index], 0)

    def ssa(self, var: bn.Variable, version: int) -> bn.SSAVariable:
        return bn.SSAVariable(var, version)

    def reg(self, name: str, version: int, vtype: Optional[bn.Type] = None) -> bn.SSAVariable:
        """A fresh register variable ``name`` (of type ``vtype``) at ``version``."""
        return bn.SSAVariable(self.var(name, vtype=vtype), version)

    # -- expressions

    def expr(self, op: str, size: int = 8, address: int = 0, value: Optional[bn.RegisterValue] = None,
             pvs: Optional[bn.PossibleValueSet] = None, **operands: Any) -> bn.MediumLevelILInstruction:
        return bn.MediumLevelILInstruction(self.ssa_function, OP[op], size, address or self.func.start, operands,
                                           value, pvs)

    def const(self, value: int, size: int = 8, op: str = "MLIL_CONST") -> bn.MediumLevelILInstruction:
        return self.expr(op, size, constant=value)

    def const_ptr(self, value: int, size: int = 8) -> bn.MediumLevelILInstruction:
        return self.const(value, size, "MLIL_CONST_PTR")

    def use(self, ssa_var: bn.SSAVariable, size: int = 8, value: Optional[bn.RegisterValue] = None,
            pvs: Optional[bn.PossibleValueSet] = None) -> bn.MediumLevelILInstruction:
        return self.expr("MLIL_VAR_SSA", size, value=value, pvs=pvs, src=ssa_var)

    def extend(self, op: str, src: bn.MediumLevelILInstruction, size: int) -> bn.MediumLevelILInstruction:
        return self.expr(op, size, src=src)

    def load(self, address: int, size: int = 8, pvs: Optional[bn.PossibleValueSet] = None,
             value: Optional[bn.RegisterValue] = None) -> bn.MediumLevelILInstruction:
        return self.expr("MLIL_LOAD_SSA", size, value=value, pvs=pvs, src=self.const_ptr(address), src_memory=0)

    def address_of(self, var: bn.Variable, size: int = 8) -> bn.MediumLevelILInstruction:
        return self.expr("MLIL_ADDRESS_OF", size, src=var)

    # -- definitions

    def define(self, dest: bn.SSAVariable, src: bn.MediumLevelILInstruction) -> bn.MediumLevelILInstruction:
        instr = self.expr("MLIL_SET_VAR_SSA", src.size, dest=dest, src=src)
        self.ssa_function.definitions[dest] = instr
        return instr

    def copy(self, dest: bn.SSAVariable, src: bn.SSAVariable, size: int = 8) -> bn.MediumLevelILInstruction:
        return self.define(dest, self.use(src, size))

    def phi(self, dest: bn.SSAVariable, sources: Sequence[bn.SSAVariable]) -> bn.MediumLevelILInstruction:
        instr = self.expr("MLIL_VAR_PHI", 0, dest=dest, src=list(sources))
        self.ssa_function.definitions[dest] = instr
        return instr

    def call_result(self, dest: bn.SSAVariable, callee: int, op: str = "MLIL_CALL_SSA") -> bn.MediumLevelILInstruction:
        operands: Dict[str, Any] = {"output": [dest], "params": []}
        if "SYSCALL" not in op:
            operands["dest"] = self.const_ptr(callee)
        if op.endswith("UNTYPED_SSA"):
            operands["stack"] = None
        else:
            operands["src_memory"] = 0
        instr = self.expr(op, 0, **operands)
        self.ssa_function.definitions[dest] = instr
        return instr

    def set_value(self, ssa_var: bn.SSAVariable, value: bn.RegisterValue) -> None:
        self.ssa_function.var_values[ssa_var] = value

    # -- calls

    def call(self, address: int, callee: int, params: Sequence[Any], op: str = "MLIL_CALL",
             iat: bool = False, register: bool = True) -> bn.MediumLevelILInstruction:
        """A call at ``address``; ``iat`` calls through a pointer at ``callee`` (``call [callee]``)."""
        dest = self.expr("MLIL_LOAD_SSA", 8, src=self.const_ptr(callee), src_memory=0) if iat else \
            self.const_ptr(callee)
        operands: Dict[str, Any] = {"output": [], "dest": dest, "params": list(params)}
        if op.endswith("UNTYPED"):
            operands["stack"] = None
        else:
            operands["src_memory"] = 0
        ssa = self.expr(f"{op}_SSA", 0, address, **operands)
        plain = bn.MediumLevelILInstruction(self.mlil, OP[op], 0, address,
                                            {k: v for k, v in operands.items() if k != "src_memory"})
        plain._ssa = ssa
        llil_op = bn.LowLevelILOperation.LLIL_TAILCALL if "TAILCALL" in op else bn.LowLevelILOperation.LLIL_CALL
        self.func._llil[address] = bn.LowLevelILInstruction(None, address, [plain], llil_op)
        if register:
            self.bv.add_call(self.func, address, callee)
        return ssa

    def raw_call_site(self, address: int, callee: int, mlils: Sequence[Any] = (), llil_op: str = "LLIL_CALL") -> None:
        """A reference that Binary Ninja lists as a caller whose IL has no MLIL call: an LLIL call without
        MLIL (``llil_op`` = ``LLIL_CALL``), or a jump (``LLIL_JUMP``)."""
        self.func._llil[address] = bn.LowLevelILInstruction(None, address, list(mlils),
                                                            bn.LowLevelILOperation[llil_op])
        self.bv.add_call(self.func, address, callee)

    def more_llil(self, address: int, llil_op: str = "LLIL_SET_REG") -> bn.LowLevelILInstruction:
        """Another LLIL instruction lifted from ``address``, placed before the ones already there."""
        extra = bn.LowLevelILInstruction(None, address, [], bn.LowLevelILOperation[llil_op])
        first = self.func._llil.get(address)
        self.func._llil[address] = extra
        if first is not None:
            self.func._more_llil.setdefault(address, []).insert(0, first)
        return extra

    def parameter_value(self, address: int, index: int, value: bn.RegisterValue) -> None:
        self.func._parameter_values[(address, index)] = value

    def one_block(self, addresses: Sequence[int]) -> bn.LowLevelILFunction:
        """The function's LLIL as one basic block of the LLIL instructions at ``addresses`` (in that order);
        an address without one gets an ``LLIL_SET_REG``.  ``Function.llil_if_available`` returns it."""
        instructions = []
        for address in addresses:
            found = self.func._llil.get(address)
            if found is None:
                found = self.func._llil[address] = bn.LowLevelILInstruction(None, address, [],
                                                                            bn.LowLevelILOperation.LLIL_SET_REG)
            instructions.append(found)
        self.func._llil_function = bn.LowLevelILFunction(self.func, [bn.LowLevelILBasicBlock(instructions)])
        return self.func._llil_function


class ILGraph:
    def __init__(self, bv: Optional[bn.BinaryView] = None) -> None:
        if bv is None:
            segments = [bn.Segment(BASE, 0x10000, bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable),
                        bn.Segment(BASE + 0x10000, 0x10000, bn.SegmentFlag.SegmentReadable),
                        bn.Segment(BASE + 0x20000, 0x20000,
                                   bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable)]
            bv = bn.BinaryView(bytes(SIZE), start=BASE, segments=segments, filename="kernelbase.dll")
        self.bv = bv
        self.builders: Dict[int, FunctionBuilder] = {}

    def function(self, start: int, name: str, params: Sequence[str] = (), *,
                 types: Optional[Sequence[bn.Type]] = None, varargs: bool = False, is_thunk: bool = False,
                 sources: Optional[Sequence[Any]] = None) -> FunctionBuilder:
        kinds = list(types) if types is not None else [bn.IntegerType(8, False) for _ in params]
        ftype = bn.FunctionType(bn.IntegerType(4), [bn.FunctionParameter(t, n) for t, n in zip(kinds, params)],
                                varargs)
        func = self.bv.add_function(start, name, func_type=ftype, is_thunk=is_thunk, size=0x100)
        builder = FunctionBuilder(self, func)
        builder.set_params(list(params), sources)
        self.builders[start] = builder
        return builder


def kernelbase_shape(graph: Optional[ILGraph] = None, create_file_w_callers: int = 18) -> Dict[str, Any]:
    """The measured CreateFileInternal shape, built synthetically.

    ``CreateFileInternal`` (argument index 1, the desired access) has 11 call
    sites in 10 functions: 7 pass a constant (0 four times, 0x80 once,
    0xc0000000 twice) and 4 are wrappers that pass their own second parameter
    on: CreateFileW through two register copies (``rsi#1 = arg2#0``, ``rdx#1 =
    rsi#1``), CreateFile2 and CreateFile3 directly and CreateFileA through
    one copy.  CreateFileW has ``create_file_w_callers`` callers: all but the
    last pass a constant, the last passes the result of another call.
    """
    graph = graph or ILGraph()
    names = ("lpFileName", "dwDesiredAccess", "dwShareMode", "lpSecurityAttributes", "dwCreationDisposition",
             "dwFlags")
    internal = graph.function(BASE + 0x1000, "CreateFileInternal", names)
    target = internal.func.start
    sites: List[int] = []
    direct = (0, 0, 0, 0, 0x80, 0xC0000000, 0xC0000000)
    for index, value in enumerate(direct):
        caller = graph.function(BASE + 0x2000 + index * 0x100, f"Caller{index}", ("a", "b"))
        address = caller.func.start + 0x10
        caller.call(address, target, [caller.const(0x1000), caller.const(value, 4), caller.const(1, 4)])
        sites.append(address)
    wrappers = {}
    for index, name in enumerate(("CreateFileA", "CreateFileW", "CreateFile2", "CreateFile3")):
        wrapper = graph.function(BASE + 0x3000 + index * 0x100, name, ("lpFileName", "dwDesiredAccess", "dwShare"))
        address = wrapper.func.start + 0x20
        if name == "CreateFileW":
            rsi = wrapper.reg("rsi", 1)
            rdx = wrapper.reg("rdx", 1)
            wrapper.copy(rsi, wrapper.param(1), 4)
            wrapper.copy(rdx, rsi, 4)
            argument = wrapper.use(rdx, 4)
        elif name == "CreateFileA":
            r8 = wrapper.reg("r8", 1)
            wrapper.copy(r8, wrapper.param(1), 4)
            argument = wrapper.use(r8, 4)
        else:
            argument = wrapper.use(wrapper.param(1), 4)
        wrapper.call(address, target, [wrapper.const(0), argument, wrapper.const(0, 4)])
        sites.append(address)
        wrappers[name] = wrapper
    create_file_w = wrappers["CreateFileW"].func.start
    w_values = []
    for index in range(create_file_w_callers):
        caller = graph.function(BASE + 0x5000 + index * 0x100, f"UserOfW{index}", ("x",))
        address = caller.func.start + 0x30
        if index == create_file_w_callers - 1:
            result = caller.reg("rdx_2", 3)
            caller.call_result(result, BASE + 0x9000)
            argument = caller.use(result, 4)
        else:
            value = (0, 0x80000000, 0x40010000, 0x40000000, 0xA0000000, 0x20000, 0x80, 0x100)[index % 8]
            w_values.append(value)
            argument = caller.const(value, 4)
        caller.call(address, create_file_w, [caller.const(0x2000), argument, caller.const(3, 4)])
    graph.bv.add_symbol(bn.SymbolType.FunctionSymbol, BASE + 0x9000, "GetAccessMask")
    return {"graph": graph, "target": target, "sites": sorted(sites), "direct": direct, "w_values": w_values,
            "wrappers": {name: builder.func.start for name, builder in wrappers.items()}}
