"""Binary Ninja glue: targets, prototypes, the MLIL SSA oracle, value contexts and annotations.

:class:`BnOracle` implements the oracle protocol of :mod:`.core.trace`:

* ``call_sites`` lists ``bv.get_callers`` of a function or import address,
  follows thunks (iteratively, at most :data:`MAX_THUNK_DEPTH` levels, with a
  visited set; a thunk target is replaced by its destination) and lists each
  call address once;
* ``argument`` finds the MLIL call at a call site (every LLIL instruction at
  the address from ``get_llils_at``, their ``mlils``, then ``ssa_form``) and
  returns its parameter expression, with ``separate_param_list`` and
  ``shared_param_slot`` wrappers flattened; without an MLIL call it asks
  ``Function.get_parameter_at`` only when the LLIL there is a call (callers
  include jumps);
* ``describe`` reports one MLIL SSA expression or SSA variable as an
  :class:`~.core.model.ExprInfo`: constants, stack addresses, copies,
  extensions, phi joins, call results, loads from read-only or writable data,
  import addresses, possible-value sets and ranges, the caller's own
  parameters (version 0 of a variable in ``parameter_vars``) and the reasons
  for everything else.  At a variable use Binary Ninja's path-sensitive
  possible values come first: a constant or finite set there is the answer,
  excluded values and ranges become a constraint on the walk.

The core checks every answer, so an API difference shows up as an untraced
row, not as a crash.
"""

from __future__ import annotations

import itertools
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import binaryninja as bn

from .core.annotate import PREFIX, comment_lines, merge_comment, strip_comment, tag_data, tag_head
from .core.errors import AnalysisCancelled
from .core.model import (KIND_CONSTANT, KIND_GLOBAL, KIND_SET, MAX_CONTEXTS, MAX_DECODED_CHARS, MAX_PHI_CHILDREN,
                         MAX_SET_INPUT, MAX_STRING_READ, OP_CALL, OP_CONST, OP_COPY, OP_GLOBAL, OP_NOT_IN_SET,
                         OP_PARAM, OP_PHI, OP_RANGE, OP_SET, OP_STACK, OP_UNKNOWN, ExprInfo, ParamInfo, Row, Site,
                         Target, TraceResult)
from .core.render import EnumTable, ValueContext, enum_table, enum_text, escape_text, pseudo_handle_text
from .core.strings import decode_string
from .core.values import int_from_bytes, is_int, mask

__all__ = [
    "LOGGER_NAME", "MAX_THUNK_DEPTH", "TAG_ICON", "TAG_TYPE", "AnnotationSummary", "BnOracle", "LineStart",
    "MAX_UNRENDERED_COUNTED", "analysis_busy", "apply_annotations", "contexts_left_out", "function_target", "hlil_start", "hlil_variables", "log", "param_info",
    "prototype", "remove_annotations", "show_message", "show_report", "target_at", "thunk_destination", "ui_enabled",
    "value_contexts", "view_arch",
]

LOGGER_NAME = "Constant Use"
TAG_TYPE = "Constant Use"
TAG_ICON = "\U0001F522"
MAX_THUNK_DEPTH = 4
MAX_HLIL_VARS = 64
MAX_PARAMS = 256
MAX_UNRENDERED_COUNTED = 65536
"""Distinct values past :data:`MAX_CONTEXTS` that :func:`contexts_left_out` counts before it says "at least"."""
_MAX_OPERAND_NODES = 4096
"""Operands of one line's MLIL SSA expression visited to find the reads of a variable."""
_POLL_REFS = 4096
_POLL_ANNOTATIONS = 256

_CALL_OPS = frozenset({"MLIL_CALL", "MLIL_CALL_UNTYPED", "MLIL_TAILCALL", "MLIL_TAILCALL_UNTYPED"})
_SSA_CALL_OPS = frozenset({"MLIL_CALL_SSA", "MLIL_CALL_UNTYPED_SSA", "MLIL_TAILCALL_SSA", "MLIL_TAILCALL_UNTYPED_SSA"})
_DEFINING_CALL_OPS = _SSA_CALL_OPS | {"MLIL_SYSCALL_SSA", "MLIL_SYSCALL_UNTYPED_SSA", "MLIL_INTRINSIC_SSA",
                                      "MLIL_MEMORY_INTRINSIC_SSA"}
_ADDRESS_OPS = frozenset({"MLIL_CONST", "MLIL_CONST_PTR", "MLIL_IMPORT", "MLIL_EXTERN_PTR"})
"""Operations whose ``constant`` is an address (a call target, or the address of a load)."""
_LLIL_CALL_OPS = frozenset({"LLIL_CALL", "LLIL_CALL_STACK_ADJUST", "LLIL_TAILCALL", "LLIL_CALL_SSA",
                            "LLIL_TAILCALL_SSA"})
_PARAM_LIST_OPS = frozenset({"MLIL_SEPARATE_PARAM_LIST", "MLIL_SHARED_PARAM_SLOT"})
_MAX_PARAM_NESTING = 4
_NON_SSA_FORMS = frozenset({"MediumLevelILFunctionGraph", "MappedMediumLevelILFunctionGraph"})
_LOAD_OPS = frozenset({"MLIL_LOAD", "MLIL_LOAD_SSA"})
_USE_OPS = frozenset({"MLIL_VAR_SSA", "MLIL_VAR_SSA_FIELD"})
_EXTEND_OPS = (("MLIL_ZX", "zx"), ("MLIL_SX", "sx"), ("MLIL_LOW_PART", "trunc"))
_CONSTANT_VALUES = frozenset({"ConstantValue", "ConstantPointerValue", "ExternalPointerValue"})
_IMPORT_NOTE = "the address of the import, filled in by the loader"
_CONSTANT_DATA = frozenset({"ConstantDataValue", "ConstantDataZeroExtendValue", "ConstantDataSignExtendValue"})
_FRAME_POINTERS = frozenset({"ResultPointerValue", "ParameterPointerValue"})
_IMPORT_SYMBOLS = frozenset({"ImportAddressSymbol", "ImportedFunctionSymbol", "ExternalSymbol"})
_STRING_KINDS = (("AsciiString", "ascii", "ascii"), ("Utf8String", "utf-8", "utf-8"),
                 ("Utf16String", "utf-16le", "utf-16-le"), ("Utf32String", "utf-32le", "utf-32-le"))

Progress = Optional[Callable[[str], None]]
ShouldCancel = Optional[Callable[[], bool]]


# --------------------------------------------------------------------------- logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def ui_enabled() -> bool:
    check = getattr(bn, "core_ui_enabled", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:  # a UI probe must never break a command
        return False


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv: Any, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


# --------------------------------------------------------------------------- small readers


def _name(value: Any) -> str:
    """The member name of a Binary Ninja enum value (``""`` for anything else)."""
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else ""


def _safe(read: Callable[[], Any], default: Any = None) -> Any:
    try:
        return read()
    except Exception:
        return default


def _int(value: Any) -> Optional[int]:
    return int(value) if is_int(value) else None


def view_arch(bv: Any) -> Tuple[int, bool]:
    """``(pointer size, big endian)`` of the view (8 / little endian when unknown)."""
    size = _safe(lambda: bv.address_size)
    if size not in (2, 4, 8):
        size = 8
    big = _name(_safe(lambda: bv.endianness)) == "BigEndian"
    return int(size), big


def analysis_busy(bv: Any) -> bool:
    """Whether Binary Ninja's analysis of ``bv`` is still running."""
    state = _name(_safe(lambda: getattr(bv, "analysis_progress", None).state))
    return bool(state) and state != "IdleState"


def _identity(var: Any) -> Optional[Tuple[int, int, int]]:
    try:
        return (int(var.source_type), int(var.index), int(var.storage))
    except Exception:
        return None


def _var_name(var: Any) -> str:
    return escape_text(_safe(lambda: var.name, ""), 96) or "a variable"


def _function_name(func: Any) -> str:
    name = _safe(lambda: func.name, "")
    if isinstance(name, str) and name:
        return escape_text(name, 256)
    start = _safe(lambda: func.start)
    return f"sub_{start:x}" if is_int(start) else "?"


def _is_thunk(func: Any) -> bool:
    return bool(_safe(lambda: func.is_thunk, False))


# --------------------------------------------------------------------------- targets and prototypes


def function_target(func: Any) -> Target:
    start = int(func.start)
    return Target(start, _function_name(func), "thunk" if _is_thunk(func) else "function", start)


def _target_for_address(bv: Any, address: int) -> Target:
    func = _safe(lambda: bv.get_function_at(address))
    if func is not None:
        return function_target(func)
    symbol = _safe(lambda: bv.get_symbol_at(address))
    name = escape_text(_safe(lambda: symbol.name, ""), 256) if symbol is not None else ""
    kind = "import" if symbol is not None and _name(_safe(lambda: symbol.type)) in _IMPORT_SYMBOLS else "address"
    return Target(address, name or f"sub_{address:x}", kind, address)


def _call_instructions(llil: Any) -> List[Any]:
    """The MLIL call instructions of an LLIL instruction (``mlils``, or ``mlil`` on older builds)."""
    if llil is None:
        return []
    found = _safe(lambda: list(llil.mlils), None)
    if found is None:
        single = _safe(lambda: llil.mlil)
        found = [single] if single is not None else []
    return [item for item in found if _name(_safe(lambda item=item: item.operation)) in _CALL_OPS]


def _llils_at(func: Any, address: int, arch: Any) -> List[Any]:
    """Every LLIL instruction at ``address`` (an address can lift to several); ``get_llil_at`` as a fallback."""
    found = [item for item in itertools.islice(func.get_llils_at(address, arch) or (), 64) if item is not None]
    if not found:
        single = func.get_llil_at(address, arch)
        found = [single] if single is not None else []
    return found


def _address(number: int, size: int) -> int:
    """``number`` as an address of ``size`` bytes.

    Binary Ninja 6.0 returns MLIL constants (``MediumLevelILConst`` and the
    other ``constant`` properties use ``_get_int``) and register values
    (``BNRegisterValue.value`` is a ``c_longlong``) signed, so an address with
    the top bit set (a kernel address) comes back negative; ``BinaryView.read``
    raises for a negative address.
    """
    return number & mask(size)


def _address_constant(expr: Any, size: int) -> Optional[int]:
    """The address an address constant stands for (with an extern pointer's offset added), as ``size`` bytes."""
    operation = _name(_safe(lambda: expr.operation))
    if operation not in _ADDRESS_OPS:
        return None
    number = _int(_safe(lambda: expr.constant))
    if number is not None and operation == "MLIL_EXTERN_PTR":
        number += _int(_safe(lambda: expr.offset)) or 0
    return _address(number, size) if number is not None else None


def _callee_of(call: Any, size: int) -> Optional[int]:
    dest = _safe(lambda: call.dest)
    found = _address_constant(dest, size)
    if found is None and _name(_safe(lambda: dest.operation)) in _LOAD_OPS:
        found = _address_constant(_safe(lambda: dest.src), size)
    return found


def _flat_params(params: Any, nesting: int = 0) -> List[Any]:
    """Call parameters with ``separate_param_list`` and ``shared_param_slot`` wrappers replaced by their own."""
    found: List[Any] = []
    for item in itertools.islice(params or (), MAX_PARAMS):
        if nesting < _MAX_PARAM_NESTING and _name(_safe(lambda item=item: item.operation)) in _PARAM_LIST_OPS:
            found.extend(_flat_params(_safe(lambda item=item: item.params, []), nesting + 1))
        else:
            found.append(item)
        if len(found) >= MAX_PARAMS:
            break
    return found[:MAX_PARAMS]


def _first_callee(bv: Any, func: Any, llils: Sequence[Any], address: Any, size: int) -> Optional[int]:
    """The callee of the first MLIL call of ``llils``, else the first callee Binary Ninja lists at ``address``."""
    for llil in llils:
        for call in _call_instructions(llil):
            callee = _callee_of(call, size)
            if callee is not None:
                return callee
    if not is_int(address):
        return None
    callees = _safe(lambda: list(itertools.islice(bv.get_callees(address, func), 1)), []) or []
    return _address(callees[0], size) if callees and is_int(callees[0]) else None


def _tail_target(bv: Any, func: Any) -> Optional[int]:
    """What the tail call of a thunk jumps to (a function or an import).

    Binary Ninja 6.0's ``Function.is_thunk`` is ``llil_if_available.is_thunk``:
    one LLIL basic block whose last instruction is a tail call.  The start of
    the thunk is tried first (a one-instruction ``jmp``), then that last
    instruction (a stub of several instructions: an arm64 ``adrp; ldr; br``
    stub, an x86-64 ``endbr64; bnd jmp`` PLT entry).
    """
    size = view_arch(bv)[0]
    start = _safe(lambda: func.start)
    found = _first_callee(bv, func, _safe(lambda: _llils_at(func, start, func.arch), []) or [], start, size)
    if found is not None:
        return found
    llil_function = _safe(lambda: func.llil_if_available)
    if llil_function is None:
        return None
    blocks = _safe(lambda: list(itertools.islice(llil_function.basic_blocks, 2)), []) or []
    if len(blocks) != 1:
        return None
    last = _safe(lambda: blocks[0][-1])
    if last is None:
        return None
    return _first_callee(bv, func, [last], _safe(lambda: last.address), size)


def thunk_destination(bv: Any, address: int) -> Optional[int]:
    """The function or import that the thunk at ``address`` (or a chain of thunks) leads to.

    None when ``address`` is not a thunk, or the chain loops, cannot be read
    or is longer than :data:`MAX_THUNK_DEPTH`.
    """
    current = address
    seen = {address}
    for _ in range(MAX_THUNK_DEPTH + 1):
        func = _safe(lambda current=current: bv.get_function_at(current))
        if func is None or not _is_thunk(func):
            return current if current != address else None
        target = _tail_target(bv, func)
        if target is None or target in seen:
            return None
        seen.add(target)
        current = target
    return None


def _import_target(bv: Any, address: int) -> Optional[Target]:
    symbol = _safe(lambda: bv.get_symbol_at(address))
    if symbol is not None and _name(_safe(lambda: symbol.type)) in _IMPORT_SYMBOLS:
        return Target(address, escape_text(_safe(lambda: symbol.name, ""), 256) or f"data_{address:x}", "import",
                      address)
    variable = _safe(lambda: bv.get_data_var_at(address))
    if variable is not None and _function_type(_safe(lambda: variable.type)) is not None:
        name = escape_text(_safe(lambda: symbol.name, ""), 256) if symbol is not None else ""
        return Target(address, name or f"data_{address:x}", "import", address)
    return None


def target_at(bv: Any, address: int) -> Optional[Target]:
    """What to trace at ``address``: the callee of the call there, else an import there, else a function start."""
    size = view_arch(bv)[0]
    for func in _safe(lambda: list(bv.get_functions_containing(address)), []) or []:
        llils = _safe(lambda func=func: _llils_at(func, address, func.arch), []) or []
        callee = _first_callee(bv, func, llils, address, size)
        if callee is not None:
            return _target_for_address(bv, callee)
    found = _import_target(bv, address)
    if found is not None:
        return found
    func = _safe(lambda: bv.get_function_at(address))
    return function_target(func) if func is not None else None


def _function_type(type_obj: Any) -> Any:
    """``type_obj`` when it is a function type, its target when it points at one, else None."""
    if type_obj is None:
        return None
    type_class = _name(_safe(lambda: type_obj.type_class))
    if type_class == "PointerTypeClass":
        type_obj = _safe(lambda: type_obj.target)
        type_class = _name(_safe(lambda: type_obj.type_class))
    return type_obj if type_class == "FunctionTypeClass" else None


def param_info(bv: Any, index: int, name: Any, type_obj: Any) -> ParamInfo:
    """What a parameter's type says: size, sign, pointer, enumeration members (named references resolved)."""
    resolved = type_obj
    if _name(_safe(lambda: type_obj.type_class)) == "NamedTypeReferenceClass":
        resolved = _safe(lambda: type_obj.target(bv)) or type_obj
    type_class = _name(_safe(lambda: resolved.type_class))
    size = _int(_safe(lambda: resolved.width)) or _int(_safe(lambda: type_obj.width)) or 0
    signed = bool(getattr(_safe(lambda: resolved.signed), "value", _safe(lambda: resolved.signed, False)))
    members: Tuple[Tuple[str, int], ...] = ()
    enum_name = ""
    if type_class == "EnumerationTypeClass":
        listed = _safe(lambda: list(itertools.islice(resolved.members, 4096)), []) or []
        members = tuple((str(m.name), int(m.value)) for m in listed
                        if isinstance(_safe(lambda m=m: m.name), str) and is_int(_safe(lambda m=m: m.value)))
        enum_name = escape_text(_safe(lambda: str(type_obj), ""), 128)
    text = escape_text(_safe(lambda: str(type_obj), ""), 128) if type_obj is not None else ""
    label = escape_text(name, 96) if isinstance(name, str) else ""
    return ParamInfo(index, label or f"arg{index + 1}", text, size if 0 < size <= 64 else 0, signed,
                     type_class == "PointerTypeClass", enum_name, members, True)


def prototype(bv: Any, target: Target) -> Tuple[List[ParamInfo], bool]:
    """``(parameters, has variable arguments)`` of the target's prototype (``([], False)`` without one)."""
    func = _safe(lambda: bv.get_function_at(target.address))
    ftype = _function_type(_safe(lambda: func.type)) if func is not None else None
    if ftype is None:
        variable = _safe(lambda: bv.get_data_var_at(target.address))
        ftype = _function_type(_safe(lambda: variable.type)) if variable is not None else None
    if ftype is None:
        return [], False
    params = _safe(lambda: list(itertools.islice(ftype.parameters, MAX_PARAMS)), []) or []
    varargs = _safe(lambda: ftype.has_variable_arguments, False)
    infos = [param_info(bv, index, _safe(lambda p=p: p.name, ""), _safe(lambda p=p: p.type)) for index, p in
             enumerate(params)]
    return infos, bool(getattr(varargs, "value", varargs))


def unknown_param(bv: Any, index: int) -> ParamInfo:
    """A parameter the prototype does not describe (sizes are the address size)."""
    return ParamInfo(index, f"arg{index + 1}", "", view_arch(bv)[0], False, False, "", (), False)


# --------------------------------------------------------------------------- the oracle


class _Expr:
    """An MLIL SSA expression of ``func``."""

    __slots__ = ("func", "expr")

    def __init__(self, func: Any, expr: Any) -> None:
        self.func = func
        self.expr = expr


class _Var:
    """An SSA variable of ``func`` (``ssa`` is the function's MLIL SSA)."""

    __slots__ = ("func", "ssa", "var")

    def __init__(self, func: Any, ssa: Any, var: Any) -> None:
        self.func = func
        self.ssa = ssa
        self.var = var


class _Value:
    """What ``Function.get_parameter_at`` said about an argument (no MLIL call at the site)."""

    __slots__ = ("value", "size", "reason")

    def __init__(self, value: Any, size: int, reason: str) -> None:
        self.value = value
        self.size = size
        self.reason = reason

    @property
    def note(self) -> str:
        return f"from Function.get_parameter_at ({self.reason})"


class _Note:
    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text


class _Several:
    """Several SSA versions of one variable read at one line."""

    __slots__ = ("handles",)

    def __init__(self, handles: Tuple[Any, ...]) -> None:
        self.handles = handles


def _unknown(note: str, key: Any = None, size: int = 0) -> ExprInfo:
    return ExprInfo(OP_UNKNOWN, key=key, size=size, note=note)


class BnOracle:
    """The tracer's view of one BinaryView (see the module docstring)."""

    def __init__(self, bv: Any, *, follow_thunks: bool = True, max_sites: int = 20000,
                 should_cancel: ShouldCancel = None) -> None:
        self.bv = bv
        self.follow_thunks = follow_thunks
        self.max_sites = max_sites
        self.should_cancel = should_cancel
        self.address_size, self.big_endian = view_arch(bv)
        self.names: Dict[int, str] = {}

    # -- names

    def function_name(self, key: Any) -> str:
        if not is_int(key):
            return "?"
        if key in self.names:
            return self.names[key]
        func = _safe(lambda: self.bv.get_function_at(key))
        if func is not None:
            name = _function_name(func)
        else:
            symbol = _safe(lambda: self.bv.get_symbol_at(key))
            name = escape_text(_safe(lambda: symbol.name, ""), 256) if symbol is not None else ""
            name = name or f"sub_{key:x}"
        if len(self.names) < 65536:
            self.names[key] = name
        return name

    def _data_name(self, address: int) -> str:
        symbol = _safe(lambda: self.bv.get_symbol_at(address))
        name = escape_text(_safe(lambda: symbol.name, ""), 256) if symbol is not None else ""
        return name or f"data_{address:x}"

    # -- call sites

    def _cancelled(self) -> bool:
        return self.should_cancel is not None and bool(self.should_cancel())

    def call_sites(self, key: Any) -> List[Site]:
        """The calls of ``key`` sorted by address, through thunks; at most ``max_sites + 1``.

        With thunks followed, a thunk is replaced by the function or import it
        leads to, so the direct calls of that destination are listed as well
        as the calls through the thunk.
        """
        if self.follow_thunks and is_int(key):
            destination = thunk_destination(self.bv, key)
            key = key if destination is None else destination
        sites: Dict[int, Site] = {}
        pending = deque([(key, (), 0)])
        visited: Set[Any] = set()
        polls = 0
        while pending and len(sites) <= self.max_sites:
            target, via, depth = pending.popleft()
            if target in visited:
                continue
            visited.add(target)
            for ref in self.bv.get_callers(target):
                polls += 1
                if polls % _POLL_REFS == 0 and self._cancelled():
                    raise AnalysisCancelled("cancelled while listing call sites")
                caller = _safe(lambda ref=ref: ref.function)
                address = _safe(lambda ref=ref: ref.address)
                start = _safe(lambda caller=caller: caller.start)
                if caller is None or not is_int(address) or not is_int(start):
                    continue
                if self.follow_thunks and depth < MAX_THUNK_DEPTH and start != key and _is_thunk(caller):
                    pending.append((start, via + (_function_name(caller),), depth + 1))
                    continue
                if address not in sites:
                    sites[address] = Site(address, start, _function_name(caller),
                                          (caller, _safe(lambda ref=ref: ref.arch), address),
                                          "; ".join(f"thunk {name}" for name in via))
                    if len(sites) > self.max_sites:
                        break
        return [sites[address] for address in sorted(sites)]

    # -- arguments

    def argument(self, handle: Any, index: int) -> Any:
        """The argument expression at a call site.

        Every LLIL instruction at the address is searched for an MLIL call.
        Without one, ``Function.get_parameter_at`` is asked only when the
        LLIL there is a call (``get_callers`` also lists jumps); a jump is
        reported as not a call.
        """
        caller, arch, address = handle
        llils = _llils_at(caller, address, arch)
        is_call = False
        for llil in llils:
            is_call = is_call or _name(_safe(lambda llil=llil: llil.operation)) in _LLIL_CALL_OPS
            for call in _call_instructions(llil):
                ssa = _safe(lambda call=call: call.ssa_form)
                if _name(_safe(lambda ssa=ssa: ssa.operation)) not in _SSA_CALL_OPS:
                    continue
                params = _flat_params(ssa.params)
                if index >= len(params):
                    count = len(params)
                    return _Note(f"too few arguments: the call passes {count} argument{'s' if count != 1 else ''}")
                param = params[index]
                if hasattr(param, "operation"):
                    return _Expr(caller, param)
                return _Var(caller, ssa.function, param)
        if llils and not is_call:
            return _Note("not a call instruction (Binary Ninja lists jumps to a function among its callers)")
        reason = "no MLIL call at this call instruction" if llils else \
            "no IL at the call (analysis skipped or not finished)"
        value = caller.get_parameter_at(address, None, index, arch)
        return _Value(value, self.address_size, reason)

    # -- describing IL

    def describe(self, handle: Any) -> ExprInfo:
        if isinstance(handle, _Expr):
            return self._expr(handle)
        if isinstance(handle, _Var):
            return self._var(handle)
        if isinstance(handle, _Value):
            known = self._register_value(handle.value, handle.size, None)
            if known is None or known.op == OP_UNKNOWN:
                return _unknown(handle.reason)
            return replace(known, note="; ".join(text for text in (known.note, handle.note) if text))
        if isinstance(handle, _Several):
            return ExprInfo(OP_PHI, children=handle.handles)
        if isinstance(handle, _Note):
            return _unknown(handle.text)
        return ExprInfo(OP_UNKNOWN, note="unknown analysis object", truncated=True)

    def _register_value(self, value: Any, size: int, key: Any) -> Optional[ExprInfo]:
        """A constant or stack address Binary Ninja already knows (None when it does not)."""
        kind = _name(_safe(lambda: value.type))
        number = _int(_safe(lambda: value.value))
        if kind in _CONSTANT_VALUES and number is not None:
            if kind == "ExternalPointerValue":
                number += _int(_safe(lambda: value.offset)) or 0
            return ExprInfo(OP_CONST, key=key, size=size, value=number, pointer=kind != "ConstantValue")
        if kind == "ImportedAddressValue" and number is not None:
            return self._import(_address(number, self.address_size), size, key)
        if kind in _CONSTANT_DATA and number is not None:
            return ExprInfo(OP_CONST, key=key, size=size, value=number, note="constant data")
        if kind == "ConstantDataAggregateValue":
            return _unknown("constant data (aggregate)", key, size)
        if kind == "StackFrameOffset" and number is not None:
            return ExprInfo(OP_STACK, key=key, size=size, value=number)
        if kind == "ReturnAddressValue":
            return _unknown("return address", key, size)
        if kind in _FRAME_POINTERS:
            return _unknown(f"{kind} (a pointer into a stack frame)", key, size)
        return None

    def _possible(self, values: Any, size: int, key: Any) -> Optional[ExprInfo]:
        """Binary Ninja's possible-value set of an expression (None when it is undetermined)."""
        kind = _name(_safe(lambda: values.type))
        if kind in ("ConstantValue", "ConstantPointerValue") or kind in _CONSTANT_DATA:
            number = _int(_safe(lambda: values.value))
            if number is not None:
                return ExprInfo(OP_CONST, key=key, size=size, value=number, pointer=kind == "ConstantPointerValue")
        if kind == "StackFrameOffset":
            offset = _int(_safe(lambda: values.offset))
            if offset is not None:
                return ExprInfo(OP_STACK, key=key, size=size, value=offset)
        if kind in ("InSetOfValues", "NotInSetOfValues", "LookupTableValue"):
            if kind == "LookupTableValue":
                members = _safe(lambda: list(itertools.islice(values.mapping.values(), MAX_SET_INPUT + 1)), [])
            else:
                members = _safe(lambda: list(itertools.islice(values.values, MAX_SET_INPUT + 1)), [])
            op = OP_NOT_IN_SET if kind == "NotInSetOfValues" else OP_SET
            return ExprInfo(op, key=key, size=size, values=tuple(sorted(m for m in members or () if is_int(m))))
        if kind in ("SignedRangeValue", "UnsignedRangeValue"):
            ranges = _safe(lambda: [(r.start, r.end, r.step) for r in itertools.islice(values.ranges, 65)], [])
            return ExprInfo(OP_RANGE, key=key, size=size, ranges=tuple(ranges or ()), signed=kind == "SignedRangeValue")
        if kind == "ReturnAddressValue":
            return _unknown("return address", key, size)
        if kind == "ImportedAddressValue":  # a possible-value set does not say which import
            return ExprInfo(OP_GLOBAL, key=key, size=size, label="an import", note=_IMPORT_NOTE)
        if kind in _FRAME_POINTERS or kind == "ExternalPointerValue":
            return _unknown(f"{kind} (no value given)", key, size)
        return None

    def _import(self, address: int, size: int, key: Any) -> ExprInfo:
        """The value read from an import table entry: the import's address, known only at run time."""
        address = _address(address, self.address_size)
        return ExprInfo(OP_GLOBAL, key=key, size=size, label=self._data_name(address),
                        note=f"{_IMPORT_NOTE} (import table entry {address:#x})")

    def _use(self, expr: Any, size: int, key: Any) -> Tuple[Optional[ExprInfo], Dict[str, Any]]:
        """What Binary Ninja's possible values say at a variable use (path-sensitive).

        ``(answer, {})`` when they settle the value (a constant, a finite set
        or lookup table, a stack address or an import); ``(None, constraint
        fields)`` when they only exclude values or bound them, so the walk
        goes on and drops what they rule out; ``(None, {})`` otherwise.
        """
        found = self._possible(_safe(lambda: expr.possible_values), size, key)
        if found is None:
            return None, {}
        if found.op in (OP_CONST, OP_SET, OP_STACK, OP_GLOBAL):
            return found, {}
        if found.op == OP_NOT_IN_SET and found.values:
            return None, {"constraint": "not-in-set", "values": found.values}
        if found.op == OP_RANGE and found.ranges:
            return None, {"constraint": "range", "ranges": found.ranges, "signed": found.signed}
        return None, {}

    def _global(self, address: int, size: int, key: Any) -> ExprInfo:
        address = _address(address, self.address_size)
        segment = _safe(lambda: self.bv.get_segment_at(address))
        name = self._data_name(address)
        if segment is None or not _safe(lambda: segment.readable, False):
            return _unknown(f"load from {address:#x} (not mapped)", key, size)
        width = size if 1 <= size <= 8 else 0
        if not width:
            return _unknown(f"load of {size} bytes from {name}", key, size)
        value = int_from_bytes(_safe(lambda: self.bv.read(address, width), b""), width, self.big_endian)
        if not _safe(lambda: segment.writable, True):
            if value is None:
                return _unknown(f"load from {name} (unreadable)", key, size)
            return ExprInfo(OP_CONST, key=key, size=size, value=value, label=name,
                            note=f"read-only data at {address:#x}")
        return ExprInfo(OP_GLOBAL, key=key, size=size, value=value, label=name, note="may change at run time")

    def _expr(self, handle: _Expr) -> ExprInfo:
        expr = handle.expr
        operation = _name(expr.operation)
        size = _int(_safe(lambda: expr.size)) or 0
        key = ("e", _safe(lambda: handle.func.start), _safe(lambda: expr.expr_index, id(expr)))
        if operation == "MLIL_IMPORT":
            address = _int(_safe(lambda: expr.constant))
            if address is not None:
                return self._import(_address(address, self.address_size), size, key)
        if operation in ("MLIL_CONST", "MLIL_CONST_PTR"):
            return ExprInfo(OP_CONST, key=key, size=size, value=expr.constant, pointer=operation != "MLIL_CONST")
        if operation == "MLIL_EXTERN_PTR":
            return ExprInfo(OP_CONST, key=key, size=size, value=_address_constant(expr, self.address_size),
                            pointer=True)
        if operation == "MLIL_CONST_DATA":
            data = expr.constant
            if _name(_safe(lambda: data.type)) in _CONSTANT_DATA and is_int(_safe(lambda: data.value)):
                return ExprInfo(OP_CONST, key=key, size=size, value=data.value, note="constant data")
            return _unknown("constant data (aggregate)", key, size)
        if operation == "MLIL_FLOAT_CONST":
            return _unknown(f"floating-point constant {_safe(lambda: expr.constant)!r}"[:96], key, size)
        if operation in ("MLIL_ADDRESS_OF", "MLIL_ADDRESS_OF_FIELD"):
            var = expr.src
            offset = (_int(_safe(lambda: expr.offset)) or 0) if operation == "MLIL_ADDRESS_OF_FIELD" else 0
            if _name(_safe(lambda: var.source_type)) == "StackVariableSourceType":
                label = _var_name(var) + (f"+{offset:#x}" if offset else "")
                return ExprInfo(OP_STACK, key=key, size=size, value=int(var.storage) + offset, label=label)
            return _unknown(f"address of {_var_name(var)} (not a stack variable)", key, size)
        known = self._register_value(_safe(lambda: expr.value), size, key)
        if known is not None:
            return known
        if operation in _USE_OPS:
            var = expr.src
            offset = (_int(_safe(lambda: expr.offset)) or 0) if operation == "MLIL_VAR_SSA_FIELD" else 0
            if offset:  # a field that is not the low part: only Binary Ninja's possible values say what it is
                found = self._possible(_safe(lambda: expr.possible_values), size, key)
                return found if found is not None else _unknown(f"field of {_var_name(var.var)} at offset "
                                                                f"{offset:#x}", key, size)
            settled, constraint = self._use(expr, size, key)
            if settled is not None:
                return settled
            if operation == "MLIL_VAR_SSA":
                return ExprInfo(OP_COPY, key=key, size=size, children=(_Var(handle.func, expr.function, var),),
                                **constraint)
            return ExprInfo(OP_COPY, key=key, size=size, transform="trunc",
                            children=(_Var(handle.func, expr.function, var),),
                            note=f"field of {_var_name(var.var)}", **constraint)
        for extend, transform in _EXTEND_OPS:
            if operation == extend:
                source = expr.src
                return ExprInfo(OP_COPY, key=key, size=size, transform=transform,
                                from_size=_int(_safe(lambda: source.size)) or 0, children=(_Expr(handle.func, source),))
        if operation in _LOAD_OPS:
            address = _address_constant(_safe(lambda: expr.src), self.address_size)
            if address is not None:
                return self._global(address, size, key)
        found = self._possible(_safe(lambda: expr.possible_values), size, key)
        if found is not None:
            return found
        if operation.startswith("MLIL_VAR_ALIASED"):
            return _unknown("aliased variable (memory)", key, size)
        if operation in _LOAD_OPS:
            return _unknown("load from memory (the address is not a constant)", key, size)
        return _unknown(f"unknown expression ({operation or 'no operation'})", key, size)

    def _var(self, handle: _Var) -> ExprInfo:
        ssa_var = handle.var
        var = ssa_var.var
        version = ssa_var.version
        identity = _identity(var)
        key = ("v", _safe(lambda: handle.func.start), identity, version)
        name = _var_name(var)
        # The variable's width (0 when unknown): a constant Binary Ninja knows for it is masked and rendered at it.
        width = _int(_safe(lambda: var.type.width)) or 0
        width = width if 1 <= width <= 8 else 0
        if version == 0:
            params = [_identity(item) for item in itertools.islice(handle.func.parameter_vars, MAX_PARAMS)]
            if identity is not None and identity in params:
                if _name(_safe(lambda: var.source_type)) == "CompositeParameterSourceType":
                    return _unknown("composite parameter (a structure passed by value)", key, width)
                return ExprInfo(OP_PARAM, key=key, size=width, index=params.index(identity),
                                function=int(handle.func.start), label=name)
            return _unknown(f"entry value of {name} (not a parameter in the prototype; fix the prototype and re-run)",
                            key, width)
        known = self._register_value(_safe(lambda: handle.ssa.get_ssa_var_value(ssa_var)), width, key)
        if known is not None:
            return known
        definition = handle.ssa.get_ssa_var_definition(ssa_var)
        if definition is None:
            return _unknown(f"no definition of {name} version {version}", key, width)
        operation = _name(definition.operation)
        if operation == "MLIL_SET_VAR_SSA":
            return ExprInfo(OP_COPY, key=key, size=width, children=(_Expr(handle.func, definition.src),))
        if operation == "MLIL_VAR_PHI":
            sources = tuple(itertools.islice(definition.src, MAX_PHI_CHILDREN + 1))
            return ExprInfo(OP_PHI, key=key, size=width,
                            children=tuple(_Var(handle.func, handle.ssa, item) for item in sources))
        if operation in _DEFINING_CALL_OPS:
            return ExprInfo(OP_CALL, key=key, size=width, label=self._callee_name(definition))
        if operation.startswith("MLIL_SET_VAR_ALIASED"):
            return _unknown("aliased variable (memory)", key, width)
        if operation == "MLIL_SET_VAR_SSA_FIELD":
            return _unknown(f"partial write to {name}", key, width)
        return _unknown(f"defined by {operation or 'an unknown instruction'}", key, width)

    def _callee_name(self, call: Any) -> str:
        operation = _name(_safe(lambda: call.operation))
        if "SYSCALL" in operation:
            return "a system call"
        if "INTRINSIC" in operation:
            return "an intrinsic"
        callee = _callee_of(call, self.address_size)
        if callee is None:
            return "an indirect call"
        return self.function_name(callee)


# --------------------------------------------------------------------------- High Level IL variable mode


@dataclass(frozen=True)
class LineStart:
    """Where a variable-at-a-line trace starts: an IL handle for the oracle.

    ``param_index`` is set when the line's IL does not read the variable and
    it is the function's parameter ``param_index``: the handle is then the
    parameter's entry value (version 0), traced like a read of it at the line.
    """

    handle: Any
    function_key: int
    function_name: str
    address: int
    param_index: Optional[int]
    variable: str


def _ssa_expression(mlil: Any) -> Any:
    """The MLIL SSA form of the MLIL expression an HLIL instruction maps to.

    Binary Ninja 6.0 already maps HLIL to MLIL SSA (``medium_level_il``
    creates its instruction in ``medium_level_il.ssa_form``); ``ssa_form`` is
    asked only when the function says it is in non-SSA form.
    """
    if mlil is None:
        return None
    if _name(_safe(lambda: mlil.function.il_form)) in _NON_SSA_FORMS:
        return _safe(lambda: mlil.ssa_form)
    return mlil


def hlil_variables(instr: Any) -> List[Any]:
    """The variables an HLIL instruction reads (each once, at most :data:`MAX_HLIL_VARS`)."""
    found: List[Any] = []
    seen: Set[Tuple[int, int, int]] = set()
    for var in itertools.islice(_safe(lambda: instr.vars_read, []) or [], 1024):
        identity = _identity(var)
        if identity is None or identity in seen:
            continue
        seen.add(identity)
        found.append(var)
        if len(found) >= MAX_HLIL_VARS:
            break
    return found


def _use_expressions(ssa: Any, identity: Any) -> List[Any]:
    """The ``MLIL_VAR_SSA`` and ``MLIL_VAR_SSA_FIELD`` expressions in the operand tree of ``ssa`` that read the
    variable ``identity``, at most :data:`MAX_HLIL_VARS`.

    Reads of one SSA version in the same way (operation, size and field
    offset) are kept once: inside one instruction they have the same
    possible values, so a second one would only repeat the rows of the first
    (and make its values look like one of several).  The tree is walked with
    an explicit stack (no recursion), and at most :data:`_MAX_OPERAND_NODES`
    operands are visited; the stack never holds more entries than can still
    be visited.
    """
    found: List[Any] = []
    if identity is None or ssa is None:
        return found
    seen: Set[Tuple[Any, ...]] = set()
    stack: List[Any] = [ssa]
    visited = 0
    while stack and visited < _MAX_OPERAND_NODES and len(found) < MAX_HLIL_VARS:
        item = stack.pop()
        visited += 1
        if isinstance(item, (list, tuple)):
            children: Any = item
        else:
            operation = _name(_safe(lambda item=item: item.operation))
            if not operation:  # a variable, a number or other data: not an expression
                continue
            if operation in _USE_OPS:
                src = _safe(lambda item=item: item.src)
                version = _safe(lambda src=src: src.version)
                if is_int(version) and _identity(_safe(lambda src=src: src.var)) == identity:
                    size = _int(_safe(lambda item=item: item.size))
                    offset = _int(_safe(lambda item=item: item.offset)) if operation == "MLIL_VAR_SSA_FIELD" else 0
                    mark = (version, operation, size, offset)
                    if mark not in seen:
                        seen.add(mark)
                        found.append(item)
                continue
            children = _safe(lambda item=item: item.operands)
            if not isinstance(children, (list, tuple)):
                continue
        room = _MAX_OPERAND_NODES - visited - len(stack)
        if room > 0:
            stack.extend(reversed(list(itertools.islice(children, room))))  # first operand on top
    return found


def hlil_start(instr: Any, var: Any) -> LineStart:
    """Where the values of ``var`` at the HLIL instruction ``instr`` come from (ValueError when it cannot say).

    The start is the MLIL SSA expressions that read ``var`` at the line, so
    Binary Ninja's possible values there (which take the branches before the
    line into account) come first, as at a call argument.  Without such an
    expression, the SSA versions of ``var`` that the line reads; without
    those, a parameter's entry value (High Level IL folded the read into
    another expression).
    """
    func = instr.function.source_function
    address = int(instr.address)
    name = _var_name(var)
    identity = _identity(var)
    mlil = _safe(lambda: instr.mlil)
    if mlil is None:
        mlil = next(iter(_safe(lambda: instr.mlils, []) or []), None)
    ssa = _ssa_expression(mlil)
    start = int(func.start)
    uses = _use_expressions(ssa, identity)
    if uses:
        expressions = tuple(_Expr(func, item) for item in uses)
        handle: Any = expressions[0] if len(expressions) == 1 else _Several(expressions)
        return LineStart(handle, start, _function_name(func), address, None, name)
    reads: List[Any] = []
    versions: Set[int] = set()
    for item in itertools.islice(_safe(lambda: ssa.vars_read, []) or [], 4096):
        version = _safe(lambda item=item: item.version)
        if is_int(version) and _identity(_safe(lambda item=item: item.var)) == identity and version not in versions:
            versions.add(version)
            reads.append(item)
    if reads:
        handles = tuple(_Var(func, ssa.function, item) for item in reads)
        handle = handles[0] if len(handles) == 1 else _Several(handles)
        return LineStart(handle, start, _function_name(func), address, None, name)
    params = [_identity(item) for item in itertools.islice(func.parameter_vars, MAX_PARAMS)]
    if identity is not None and identity in params:
        # The parameter's value on entry: traced like a read of it at the line (the callers are wrapper level 1).
        ssa_function = _safe(lambda: ssa.function) if ssa is not None else None
        if ssa_function is None:
            ssa_function = _safe(lambda: func.mlil.ssa_form)
        entry = _Var(func, ssa_function, bn.SSAVariable(var, 0))
        return LineStart(entry, start, _function_name(func), address, params.index(identity), name)
    raise ValueError(f"{name} is not read at {address:#x} in MLIL SSA (High Level IL may have folded it); pick "
                     "another line or variable")


# --------------------------------------------------------------------------- value contexts


def _string_at(bv: Any, value: int) -> Tuple[str, str]:
    """``(text, kind)`` of the string at ``value``: Binary Ninja's string there, else a short decode."""
    found = _safe(lambda: bv.get_string_at(value))
    if found is not None and _safe(lambda: found.start) == value:
        length = _int(_safe(lambda: found.length)) or 0
        kind = _name(_safe(lambda: found.type))
        for name, label, codec in _STRING_KINDS:
            if kind == name and length > 0:
                raw = _safe(lambda: bv.read(value, min(length, MAX_STRING_READ)), b"") or b""
                text = bytes(raw).decode(codec, "replace")[:MAX_DECODED_CHARS]
                return escape_text(text, MAX_DECODED_CHARS + 3), label
    raw = _safe(lambda: bv.read(value, MAX_STRING_READ), b"") or b""
    decoded = decode_string(bytes(raw), MAX_DECODED_CHARS, 2)
    if decoded is None:
        return "", ""
    return escape_text(decoded.text, MAX_DECODED_CHARS + 3), decoded.kind


def _distinct_values(result: TraceResult, max_set_values: int, pointer_param: bool,
                     should_cancel: ShouldCancel = None) -> Iterator[Tuple[int, bool, int]]:
    """``(value, may be a pointer, size)`` of each distinct value worth a lookup, rows by address."""
    seen: Set[int] = set()
    for count, row in enumerate(sorted(result.rows, key=lambda r: r.address)):
        if count % 256 == 0 and should_cancel is not None and should_cancel():
            raise AnalysisCancelled("cancelled while counting values")
        fact = row.fact
        candidates: Sequence[int] = ()
        pointer = pointer_param
        if fact.kind in (KIND_CONSTANT, KIND_GLOBAL) and is_int(fact.value):
            candidates = (fact.value & mask(fact.size),)
            pointer = pointer or fact.pointer
        elif fact.kind == KIND_SET:
            candidates = fact.values[:max_set_values]
        for value in candidates:
            if value not in seen:
                seen.add(value)
                yield value, pointer, fact.size


def _context_values(result: TraceResult, max_set_values: int, pointer_param: bool) -> List[Tuple[int, bool, int]]:
    """``(value, may be a pointer, size)`` of the distinct values worth a lookup, at most MAX_CONTEXTS."""
    return list(itertools.islice(_distinct_values(result, max_set_values, pointer_param), MAX_CONTEXTS))


def contexts_left_out(result: TraceResult, param: ParamInfo, *, max_set_values: int = 64,
                      should_cancel: ShouldCancel = None) -> Tuple[int, bool]:
    """``(count, at least)``: the distinct values past :data:`MAX_CONTEXTS` that :func:`value_contexts` does not
    look up (no symbol, string or enumeration text); the count stops at :data:`MAX_UNRENDERED_COUNTED`, and
    ``at least`` says it did."""
    rest = itertools.islice(_distinct_values(result, max_set_values, param.pointer, should_cancel), MAX_CONTEXTS,
                            MAX_CONTEXTS + MAX_UNRENDERED_COUNTED + 1)
    count = sum(1 for _value in rest)
    if count > MAX_UNRENDERED_COUNTED:
        return MAX_UNRENDERED_COUNTED, True
    return count, False


def value_contexts(bv: Any, result: TraceResult, param: ParamInfo, *, max_set_values: int = 64,
                   should_cancel: ShouldCancel = None) -> Dict[int, ValueContext]:
    """Symbol, string and enumeration member of each distinct value (at most :data:`MAX_CONTEXTS`)."""
    contexts: Dict[int, ValueContext] = {}
    tables: Dict[int, EnumTable] = {}  # the members, cleaned once per value size
    for count, (value, pointer, size) in enumerate(_context_values(result, max_set_values, param.pointer)):
        if count % 256 == 0 and should_cancel is not None and should_cancel():
            raise AnalysisCancelled("cancelled while rendering values")
        enum = None
        if param.enum_members:
            width = param.size or size
            table = tables.get(width)
            if table is None:
                table = tables[width] = enum_table(param.enum_members, width)
            enum = enum_text(value, table)
        elif param.type_text:  # HKEY and HANDLE: Windows predefined keys and pseudo handles
            enum = pseudo_handle_text(param.type_text, value, param.size or size)
        symbol = string = kind = note = ""
        if _safe(lambda: bool(bv.is_valid_offset(value)), False):
            found = _safe(lambda: bv.get_symbol_at(value))
            symbol = escape_text(_safe(lambda: found.name, ""), 128) if found is not None else ""
            if pointer:
                string, kind = _string_at(bv, value)
                segment = _safe(lambda: bv.get_segment_at(value))
                if string and segment is not None and _safe(lambda: segment.writable, False):
                    note = "writable"
        if enum or symbol or string:
            contexts[value] = ValueContext(symbol, string, kind, enum or "", note)
    return contexts


# --------------------------------------------------------------------------- annotations


class _UndoState:
    reverted = False


@contextmanager
def _undo_group(bv: Any) -> Iterator[_UndoState]:
    """One undo step; an exception inside reverts every change made in it (where the API allows)."""
    state = _UndoState()
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        try:
            with transaction():
                yield state
        except Exception:
            state.reverted = True
            raise
        return
    begin = getattr(bv, "begin_undo_actions", None)
    if not callable(begin):  # no undo support at all: changes stay as they are
        yield state
        return
    token = begin()
    try:
        yield state
    except Exception:
        revert = getattr(bv, "revert_undo_actions", None)
        if callable(revert):
            revert(token)
            state.reverted = True
        else:
            _commit(bv, token)
        raise
    _commit(bv, token)


def _commit(bv: Any, token: Any) -> None:
    commit = getattr(bv, "commit_undo_actions", None)
    if callable(commit):
        commit(token)


@dataclass
class AnnotationSummary:
    tags_added: int = 0
    tags_replaced: int = 0
    comments_written: int = 0
    addresses: int = 0
    skipped: int = 0
    cancelled: bool = False
    reverted: bool = False

    def rows(self) -> Tuple[Tuple[str, str], ...]:
        return (("Call sites annotated", str(self.addresses)), ("Tags added", str(self.tags_added)),
                ("Earlier tags replaced", str(self.tags_replaced)), ("Comments written", str(self.comments_written)),
                ("Addresses outside a known function (skipped)", str(self.skipped)))


def _function_for(bv: Any, key: Any, address: int) -> Any:
    func = _safe(lambda: bv.get_function_at(key)) if is_int(key) else None
    if func is not None:
        return func
    containing = _safe(lambda: list(bv.get_functions_containing(address)), []) or []
    return containing[0] if containing else None


def apply_annotations(bv: Any, result: TraceResult, target_label: str, param_label: str, *, tag: bool,
                      comment: bool, contexts: Optional[Dict[int, ValueContext]] = None, max_set_values: int = 64,
                      should_cancel: ShouldCancel = None, progress: Progress = None) -> AnnotationSummary:
    """Tag and/or comment every call site of ``result`` in one undo step.

    Earlier tags and ``[constant-use]`` comment lines of the same target and
    parameter are replaced; other tags and the user's comment text are kept.
    Cancelling (or any exception) reverts the whole run.
    """
    summary = AnnotationSummary()
    if not (tag or comment) or result.cancelled:
        return summary
    groups: Dict[Tuple[Any, int], List[Row]] = {}
    for row in result.rows:
        groups.setdefault((row.function, row.address), []).append(row)
    head = tag_head(target_label, param_label)
    state = _UndoState()
    try:
        with _undo_group(bv) as state:
            try:
                if tag and bv.get_tag_type(TAG_TYPE) is None:
                    bv.create_tag_type(TAG_TYPE, TAG_ICON)
                ordered = sorted(groups.items(), key=lambda item: (item[0][1], repr(item[0][0])))
                for index, ((key, address), rows) in enumerate(ordered):
                    if index % _POLL_ANNOTATIONS == 0:
                        if should_cancel is not None and should_cancel():
                            raise AnalysisCancelled("cancelled while annotating")
                        if progress is not None and index:
                            progress(f"Annotating call sites ({index}/{len(ordered)})")
                    func = _function_for(bv, key, address)
                    if func is None:
                        summary.skipped += 1
                        continue
                    summary.addresses += 1
                    if tag:
                        for old in list(func.get_tags_at(address)):
                            if _safe(lambda old=old: old.type.name) == TAG_TYPE and \
                                    str(_safe(lambda old=old: old.data, "")).startswith(head):
                                func.remove_user_address_tag(address, old)
                                summary.tags_replaced += 1
                        func.add_tag(TAG_TYPE, tag_data(rows, target_label, param_label, contexts), address)
                        summary.tags_added += 1
                    if comment:
                        existing = func.get_comment_at(address) or ""
                        lines = comment_lines(rows, target_label, param_label, contexts, max_set_values)
                        merged = merge_comment(existing, lines, target_label, param_label)
                        if merged != existing:
                            func.set_comment_at(address, merged)
                            summary.comments_written += 1
            except AnalysisCancelled:
                summary.cancelled = True
                raise
    except AnalysisCancelled:
        summary.reverted = state.reverted
        log("warn", "cancelled while annotating; every change of this run was undone" if summary.reverted else
            "cancelled while annotating; the changes made so far are kept (use Undo to revert them)")
    return summary


def remove_annotations(bv: Any, *, should_cancel: ShouldCancel = None, progress: Progress = None) -> Tuple[int, int]:
    """Remove every "Constant Use" tag and ``[constant-use]`` comment line in one undo step: ``(tags, comments)``."""
    tags = comments = 0
    with _undo_group(bv):
        functions = list(bv.functions)
        for index, func in enumerate(functions):
            if index % 1024 == 0:
                if should_cancel is not None and should_cancel():
                    raise AnalysisCancelled("cancelled while removing tags and comments")
                if progress is not None and index:
                    progress(f"Removing tags and comments ({index}/{len(functions)} functions)")
            for entry in list(func.tags):
                arch, address, found = entry
                if _safe(lambda found=found: found.type.name) == TAG_TYPE:
                    func.remove_user_address_tag(address, found, arch)
                    tags += 1
            for address, text in dict(func.comments).items():
                if PREFIX in (text or ""):
                    stripped = strip_comment(text)
                    if stripped != text:
                        func.set_comment_at(address, stripped)
                        comments += 1
    return tags, comments
