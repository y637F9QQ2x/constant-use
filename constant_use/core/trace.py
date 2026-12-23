"""Trace the values that reach a parameter, across call sites and wrapper functions.

The tracer works on a duck-typed *oracle* that the adapter implements over
Binary Ninja's MLIL SSA (tests use a dictionary-backed one):

``call_sites(function_key) -> Iterable[Site]``
    The calls of a function (or import), each with a handle for ``argument``.
``argument(site_handle, index) -> handle | None``
    The argument expression ``index`` (from 0) at a call.
``describe(handle) -> ExprInfo``
    What one IL expression or SSA variable is (see :mod:`.model`).
``function_name(function_key) -> str``

Every oracle answer is checked: a field of the wrong type or out of range
turns the object into ``OP_UNKNOWN`` and marks the row ``truncated``; an
exception raised by the oracle (``MemoryError`` and ``RecursionError``
included) becomes an untraced row ``analysis error: <type>`` and never
propagates.  :class:`~.errors.AnalysisCancelled` raised by the oracle stops
the trace like a cancellation.

Inside one function, :func:`_Tracer.evaluate` walks copies, extensions and phi
joins with an explicit stack (no recursion), a seen set keyed by
``(key, transforms, constraints)`` (SSA loops end) and a node budget; the
stack never holds more entries than the budget can still pop.  A copy may
carry a use-site constraint (Binary Ninja's possible values at that use):
constants it rules out are dropped and other rows get a note; the members
of a set are filtered in chunks that poll for cancellation and count
against the total node budget.  A value that
is the caller's own parameter becomes a parameter reference, expanded
through the callers of that function up to ``Limits.max_depth`` wrapper
levels; that recursion is at most 16 Python frames deep.  When an argument
has more than one source (a phi join, also of a constant and a parameter),
every row it gives is marked ``joined``: none of its values is passed
exactly.

A wrapper's rows are computed once and reused for every call through it.  The
rows depend on the chain of wrappers above only through the recursion cuts
they contain, so each stored result records which ``(function, parameter)``
pairs it tested and is reused only where those tests come out the same: the
rows never depend on the order of the call sites.

A set keeps at most ``Limits.max_set_values`` of its smallest members and the
count of all of them; equal member lists are shared between rows.
"""

from __future__ import annotations

import bisect
import itertools
import operator
import unicodedata
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, FrozenSet, Iterable, Iterator, List, Optional, Set, Tuple, Union

from .errors import AnalysisCancelled
from .model import (CONSTRAINTS, DEFAULT_LIMITS, KIND_CALL, KIND_CONSTANT, KIND_GLOBAL, KIND_NOT_IN_SET, KIND_RANGE,
                    KIND_SET, KIND_STACK, KIND_UNTRACED, MASK64, MAX_CONSTRAINTS, MAX_PHI_CHILDREN, MAX_RANGES,
                    MAX_SET_INPUT, MAX_SET_MEMBERS, MAX_TEXT, MAX_TRANSFORMS, OP_CALL, OP_CONST, OP_COPY, OP_GLOBAL,
                    OP_NOT_IN_SET, OP_PARAM, OP_PHI, OP_RANGE, OP_SET, OP_STACK, OP_UNKNOWN, OPS, TRANSFORMS, ExprInfo,
                    Fact, Hop, Limits, Row, Site, TraceResult, Transform)
from .render import format_range
from .values import (apply_transforms, in_ranges, is_int, mask, size_or, to_signed, transform_excluded,
                     transform_ranges, transform_set)

__all__ = ("ParamRef", "clean_text", "sanitize", "trace_parameter", "trace_value", "transform_fact")

ShouldCancel = Optional[Callable[[], Any]]
Progress = Optional[Callable[[int, int], Any]]
Range = Tuple[int, int, int]
Constraint = Tuple[str, Any, bool, int, int]
"""``(kind, data, signed, size, depth)``: a use-site constraint; ``depth`` = the conversions above it."""

_MAX_NOTES = 4
_MAX_NAMES = 65536
_MAX_MEMO_VARIANTS = 16
"""Results kept per wrapper parameter and level, for different recursion cuts."""
_MAX_SHARED_SETS = 65536
_SMALL_SET = 16
"""Members a set keeps once :data:`~.model.MAX_SET_MEMBERS` members are held in all."""
_MAX_CONSTRAINT_MEMBERS = 4096
_SET_WEIGHT = 1024
"""Set members that count as one IL node for progress and cancellation polling (and, when a use-site
constraint filters them, against the total node budget)."""
_DROPPED_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})


# --------------------------------------------------------------------------- sanitizing oracle answers


@dataclass(frozen=True, slots=True)
class _Node:
    """An :class:`~.model.ExprInfo` whose every field was checked."""

    op: str
    key: Any = None
    size: int = 0
    value: Optional[int] = None
    values: Tuple[int, ...] = ()
    ranges: Tuple[Range, ...] = ()
    signed: bool = False
    pointer: bool = False
    index: Optional[int] = None
    function: Any = None
    children: Tuple[Any, ...] = ()
    transform: str = ""
    from_size: int = 0
    label: str = ""
    note: str = ""
    truncated: bool = False
    constraint: str = ""
    caps: Tuple[str, ...] = ()
    """Warnings for the fixed caps that cut this answer (the tracer logs them)."""


def clean_text(value: object, limit: int = MAX_TEXT) -> str:
    """``value`` without control, format, surrogate or separator characters, at most ``limit`` characters."""
    if not isinstance(value, str):
        return ""
    head = value[:limit * 4]
    if head.isprintable():  # nothing to drop
        return head[:limit]
    kept = "".join(char for char in head if unicodedata.category(char) not in _DROPPED_CATEGORIES)
    return kept[:limit]


def _hashable(value: object) -> bool:
    try:
        hash(value)
    except Exception:
        return False
    return True


def _int_tuple(raw: object, cap: int) -> Tuple[Tuple[int, ...], bool]:
    """Up to ``cap`` 64-bit ints of ``raw`` and whether anything was dropped."""
    if not isinstance(raw, (tuple, list, set, frozenset)):
        return (), raw not in (None, ())
    picked = list(itertools.islice(raw, cap + 1))
    lossy = len(picked) > cap
    del picked[cap:]
    if picked and set(map(type, picked)) == {int} and min(picked) >= 0 and max(picked) <= MASK64:
        return tuple(picked), lossy  # the common case: plain unsigned 64-bit ints, checked at C speed
    kept = tuple(int(v) & MASK64 for v in picked if is_int(v))
    return kept, lossy or len(kept) != len(picked)


def _ranges(raw: object, signed: bool) -> Tuple[Tuple[Range, ...], bool]:
    if not isinstance(raw, (tuple, list)):
        return (), raw not in (None, ())
    low = -(1 << 63) if signed else 0
    high = (1 << 63) - 1 if signed else MASK64
    kept: List[Range] = []
    lossy = len(raw) > MAX_RANGES
    for item in raw[:MAX_RANGES]:
        if (isinstance(item, (tuple, list)) and len(item) == 3 and all(is_int(v) for v in item)
                and low <= item[0] <= high and low <= item[1] <= high and -MASK64 <= item[2] <= MASK64):
            kept.append((int(item[0]), int(item[1]), int(item[2])))
        else:
            lossy = True
    return tuple(kept), lossy


def _size(value: object) -> Tuple[int, bool]:
    if is_int(value) and 0 <= value <= 64:  # type: ignore[operator]
        return int(value), False  # type: ignore[arg-type]
    return 0, value not in (None, 0)


def _unknown(note: str, truncated: bool = True, key: Any = None) -> _Node:
    return _Node(OP_UNKNOWN, key=key, note=note, truncated=truncated)


def _constraint(info: ExprInfo, op: str, values: Tuple[int, ...], ranges: Tuple[Range, ...]) -> Tuple[str, bool]:
    """The use-site constraint of a copy or phi (``""`` for none) and whether one was dropped as malformed."""
    raw = info.constraint
    if raw in (None, ""):
        return "", False
    if not isinstance(raw, str) or raw not in CONSTRAINTS or op not in (OP_COPY, OP_PHI):
        return "", True
    if (raw == "not-in-set" and not values) or (raw == "range" and not ranges):
        return "", True
    return raw, False


def sanitize(info: object) -> _Node:
    """Check every field of an oracle answer; anything wrong becomes ``OP_UNKNOWN`` (truncated)."""
    if not isinstance(info, ExprInfo):
        return _unknown("analysis data of the wrong type")
    lossy = info.truncated is True
    op = info.op
    if not isinstance(op, str) or op not in OPS:
        return _unknown("unrecognized analysis data")
    key = info.key if _hashable(info.key) else None
    lossy |= key is None and info.key is not None
    size, bad = _size(info.size)
    lossy |= bad
    from_size, bad = _size(info.from_size)
    lossy |= bad
    signed = info.signed is True
    value: Optional[int] = None
    if is_int(info.value):
        value = to_signed(info.value, 8) if op == OP_STACK else int(info.value) & MASK64
    else:
        lossy |= info.value is not None
    values, bad = _int_tuple(info.values, MAX_SET_INPUT)
    lossy |= bad
    ranges, bad = _ranges(info.ranges, signed)
    lossy |= bad
    index = info.index if is_int(info.index) and 0 <= info.index <= 255 else None
    lossy |= index is None and info.index is not None
    function = info.function if _hashable(info.function) else None
    lossy |= function is None and info.function is not None
    children: Tuple[Any, ...] = ()
    if isinstance(info.children, (tuple, list)):
        children = tuple(info.children[:MAX_PHI_CHILDREN])
        lossy |= len(info.children) > MAX_PHI_CHILDREN
    elif info.children is not None:
        lossy = True
    transform = info.transform if isinstance(info.transform, str) and info.transform in TRANSFORMS else None
    label = clean_text(info.label)
    note = clean_text(info.note)
    constraint, bad = _constraint(info, op, values, ranges)
    lossy |= bad
    if transform is None:
        return _unknown("unrecognized value conversion", key=key)
    if op == OP_CONST and value is None:
        return _unknown("constant without a value", key=key)
    if op in (OP_SET, OP_NOT_IN_SET) and not values:
        return _unknown("value set without members", key=key)
    if op == OP_RANGE and not ranges:
        return _unknown("value range without bounds", key=key)
    if op == OP_PARAM and (index is None or function is None):
        return _unknown("parameter reference without a function or index", key=key)
    if op == OP_COPY and not children:
        return _unknown("copy without a source", key=key)
    if op == OP_PHI and not children:
        return _unknown("phi join without sources", key=key)
    caps: List[str] = []
    if op == OP_PHI and len(info.children) > MAX_PHI_CHILDREN:  # type: ignore[arg-type]
        caps.append(f"a phi join had more than {MAX_PHI_CHILDREN} sources; the rest were not traced")
    if ((op in (OP_SET, OP_NOT_IN_SET) or constraint == "not-in-set")
            and isinstance(info.values, (tuple, list, set, frozenset)) and len(info.values) > MAX_SET_INPUT):
        caps.append(f"a value set had more than {MAX_SET_INPUT} members; the rest were not read")
    if ((op == OP_RANGE or constraint == "range")
            and isinstance(info.ranges, (tuple, list)) and len(info.ranges) > MAX_RANGES):
        caps.append(f"a value range had more than {MAX_RANGES} parts; the rest were not read")
    return _Node(op, key, size, value, values, ranges, signed, info.pointer is True, index, function, children,
                 transform, from_size, label, note, lossy, constraint, tuple(caps))


# --------------------------------------------------------------------------- facts


@dataclass(frozen=True, slots=True)
class ParamRef:
    """The value is parameter ``index`` of ``function`` (on entry), through ``transforms`` and ``constraints``."""

    function: Any
    index: int
    label: str
    transforms: Tuple[Transform, ...]
    notes: Tuple[str, ...]
    truncated: bool
    constraints: Tuple[Constraint, ...] = ()


Item = Union[Fact, ParamRef]
_Entry = Tuple[Any, Tuple[Transform, ...], Tuple[str, ...], bool, Tuple[Constraint, ...]]


def _join(notes: Iterable[str]) -> str:
    seen: List[str] = []
    for note in notes:
        if note and note not in seen:
            seen.append(note)
    return "; ".join(seen)[:MAX_TEXT]


def _add_note(notes: Tuple[str, ...], note: str) -> Tuple[str, ...]:
    if not note or note in notes or len(notes) >= _MAX_NOTES:
        return notes
    return notes + (note,)


def _untraced(reason: str, truncated: bool = False, note: str = "") -> Fact:
    return Fact(KIND_UNTRACED, reason=reason[:MAX_TEXT], note=note, truncated=truncated)


def _members_text(values: Iterable[int], limit: int = 8) -> str:
    ordered = sorted(values)
    shown = ", ".join(f"{v:#x}" for v in ordered[:limit])
    return "{" + shown + (f" and {len(ordered) - limit} more" if len(ordered) > limit else "") + "}"


def _with_note(fact: Fact, note: str) -> Fact:
    joined = _join((fact.note, note))
    return fact if joined == fact.note else replace(fact, note=joined)


def transform_fact(fact: Fact, transforms: Tuple[Transform, ...], notes: Tuple[str, ...] = (),
                   truncated: bool = False) -> Fact:
    """``fact`` as it is seen after ``transforms`` (the values of a wrapper's caller, seen inside the wrapper).

    A set is converted member by member; when some members were left out
    and a conversion may merge members, its count is the count before the
    conversion (noted).  The values a not-in-set excludes survive zero and
    sign extension; after a truncation nothing is excluded any more, so the
    fact becomes untraced (``any value``).
    """
    note = _join((fact.note,) + notes)
    lossy = fact.truncated or truncated
    if not transforms:
        if note == fact.note and lossy == fact.truncated:
            return fact
        return replace(fact, note=note, truncated=lossy)
    size = transforms[0][2]
    value, values, ranges, signed, total = fact.value, fact.values, fact.ranges, fact.signed, fact.total
    if fact.kind in (KIND_CONSTANT, KIND_GLOBAL) and value is not None:
        value = apply_transforms(value, transforms)
    elif fact.kind == KIND_NOT_IN_SET:
        excluded = transform_excluded(values, transforms)
        if not excluded:
            return Fact(KIND_UNTRACED, reason="any value: the excluded values do not survive a conversion",
                        note=_join((note, f"before the conversion: not {_members_text(values)}")), truncated=lossy)
        if total > len(values):
            total -= len(set(values)) - len(excluded)
        values = excluded
    elif fact.kind == KIND_SET:
        converted = transform_set(values, transforms)
        if total > len(values):
            if len(converted) < len(set(values)) or any(kind == "trunc" for kind, _f, _t in transforms):
                note = _join((note, "count before the conversion"))
        else:
            total = 0
        values = converted
    elif fact.kind == KIND_RANGE:
        ranges, signed, range_note = transform_ranges(ranges, signed, transforms)
        note = _join((note, range_note))
        if range_note:
            size = fact.size  # the bounds are the ones before the conversion
    else:
        size = fact.size
    return Fact(fact.kind, value, values, ranges, size, signed, fact.pointer, fact.label, fact.reason, note, lossy,
                total)


def _rules_out(constraint: Constraint, value: int) -> bool:
    kind, data, signed, size, _depth = constraint
    if kind == "not-in-set":
        return value & mask(size) in data
    return not in_ranges(value, data, signed, size)


def _constraint_text(constraint: Constraint) -> str:
    kind, data, signed, _size, _depth = constraint
    if kind == "not-in-set":
        return f"possible values at the use: not {_members_text(data)}"
    shown = ", ".join(format_range(start, end, step, signed) for start, end, step in data[:4])
    return f"possible values at the use: {shown}" + (" and more" if len(data) > 4 else "")


Conversion = Tuple[int, int, int]


def _conversion(transforms: Tuple[Transform, ...]) -> Conversion:
    """``(low, sign, high)`` masks with ``((v & low) - ((v & sign) << 1)) & high == apply_transforms(v, transforms)``
    for every 64-bit ``v``.

    A chain of zero extensions, sign extensions and truncations always keeps
    the low bytes of the value, sign-extends them at most once (from the
    narrowest sign extension that reaches the use) and keeps the low bytes
    of the result, so one closed form replaces the chain: the cost of a
    conversion no longer depends on how many conversions there are.
    """
    low, signed, high = 8, False, 8
    for kind, from_size, to_size in reversed(transforms):  # from the definition to the use
        target = size_or(to_size)
        if kind == "sx":
            source = size_or(from_size)
            if source <= high:  # the sign bit is still there: the value is sign-extended from it
                if source <= low:
                    low, signed = source, True
                high = target
            else:  # the bits above `high` are already zero: nothing to extend
                high = min(high, target)
        elif kind == "zx":
            high = min(high, size_or(from_size), target)
        else:
            high = min(high, target)
    return mask(low), (1 << (8 * low - 1)) if signed else 0, mask(high)


def _allowance(constraint: Constraint) -> Callable[[int], bool]:
    """Whether ``constraint`` allows a value (as the use sees it): the negation of :func:`_rules_out`.

    A range constraint looks the value up in its merged bounds by bisection,
    so the cost of one test does not grow with the number of ranges.
    """
    kind, data, signed, size, _depth = constraint
    width = mask(size)
    if kind == "not-in-set":
        return lambda value: value & width not in data
    merged: List[List[int]] = []
    for start, end in sorted((start, end) for start, end, _step in data if start <= end):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    starts = [start for start, _end in merged]
    ends = [end for _start, end in merged]
    top = (1 << (8 * size_or(size) - 1)) if signed else 0
    find = bisect.bisect_right

    def allows(value: int) -> bool:
        number = value & width
        if number & top:
            number -= top << 1
        index = find(starts, number) - 1
        return index >= 0 and number <= ends[index]

    return allows


# --------------------------------------------------------------------------- the tracer


@dataclass(frozen=True, slots=True)
class _Found:
    """The rows of one wrapper parameter, the ``(function, index)`` pairs whose recursion test they depend on,
    and how many call sites were listed and how many of them could not be read."""

    rows: Tuple[Row, ...]
    deps: FrozenSet[Tuple[Any, int]]
    listed: int
    skipped: int


class _Tracer:
    def __init__(self, oracle: Any, limits: Limits, should_cancel: ShouldCancel, progress: Progress) -> None:
        if not isinstance(limits, Limits):
            raise TypeError("limits must be a Limits")
        self.oracle = oracle
        self.limits = limits
        self.should_cancel = should_cancel
        self.progress = progress
        self.sites = 0
        self.nodes = 0
        self.row_count = 0
        self.ticks = 0
        self.cancelled = False
        self.truncated = False
        self.stopped = False
        self.ruled_out = 0
        self.set_members = 0
        self.warnings: List[str] = []
        self.memo: Dict[Tuple[Any, int, int], List[Tuple[FrozenSet[Any], FrozenSet[Any], _Found]]] = {}
        self.names: Dict[Any, str] = {}
        self.shared: Dict[Tuple[int, ...], Tuple[int, ...]] = {}

    # -- bookkeeping

    def warn(self, text: str) -> None:
        self.truncated = True
        if text not in self.warnings:
            self.warnings.append(text)

    def stop(self, text: str) -> None:
        self.warn(text)
        self.stopped = True

    def cancel(self) -> None:
        self.cancelled = True
        self.stopped = True

    def budget_text(self) -> str:
        return f"the analysis budget of {self.limits.max_total_nodes} IL nodes was used up; the rest was not traced"

    def tick(self, weight: int = 1) -> None:
        before = self.ticks
        self.ticks += weight
        if before // self.limits.poll_every == self.ticks // self.limits.poll_every:
            return
        self.report()
        if self.should_cancel is not None:
            try:
                stop = bool(self.should_cancel())
            except Exception:  # a callback that fails counts as a request to stop
                stop = True
            if stop:
                self.cancel()

    def report(self) -> None:
        if self.progress is not None:
            try:
                self.progress(self.sites, self.row_count)
            except Exception:  # progress display is best effort
                self.progress = None

    def row(self, address: int, function: Any, name: str, depth: int, path: Tuple[Hop, ...], via: str,
            fact: Fact, joined: bool = False) -> Optional[Row]:
        if self.row_count >= self.limits.max_rows:
            self.stop(f"more than {self.limits.max_rows} rows; the rest were not traced")
            return None
        self.row_count += 1
        return Row(address, function, name, depth, path, via, fact, joined)

    def function_name(self, key: Any) -> str:
        if key in self.names:
            return self.names[key]
        try:
            name = clean_text(self.oracle.function_name(key)) or "?"
        except AnalysisCancelled:
            self.cancel()
            name = "?"
        except Exception:
            name = f"function {key!r}"[:MAX_TEXT] if not isinstance(key, int) else f"sub_{key & MASK64:x}"
        if len(self.names) < _MAX_NAMES:
            self.names[key] = name
        return name

    # -- sets

    def keep(self, members: Tuple[int, ...], total: int, intern: bool = True) -> Tuple[Tuple[int, ...], int]:
        """At most ``max_set_values`` of the (sorted) ``members`` and the count of all; ``intern`` shares the
        list with equal ones and counts it against :data:`~.model.MAX_SET_MEMBERS`."""
        cap = self.limits.max_set_values
        if self.set_members >= MAX_SET_MEMBERS:
            cap = min(cap, _SMALL_SET)
            if intern:
                self.warn(f"value sets hold more than {MAX_SET_MEMBERS} members in all; later sets keep only their "
                          f"{_SMALL_SET} smallest members and the count")
        kept = members[:cap]
        count = max(total, len(members))
        if intern:
            shared = self.shared.get(kept)
            if shared is None:
                self.set_members += len(kept)
                if len(self.shared) < _MAX_SHARED_SETS:
                    self.shared[kept] = kept
            else:
                kept = shared
        return kept, count if count > len(kept) else 0

    def share(self, fact: Fact, intern: bool = True) -> Fact:
        """``fact`` with its members capped (and shared when ``intern``); other kinds are returned as they are."""
        if fact.kind not in (KIND_SET, KIND_NOT_IN_SET) or not fact.values:
            return fact
        members = fact.values if _ascending(fact.values) else tuple(sorted(set(fact.values)))
        values, total = self.keep(members, fact.total, intern)
        if values is fact.values and total == fact.total:
            return fact
        return replace(fact, values=values, total=total)

    # -- use-site constraints

    def constrain(self, fact: Fact, transforms: Tuple[Transform, ...],
                  constraints: Tuple[Constraint, ...]) -> Optional[Fact]:
        """``fact`` (as defined, before ``transforms``) without what ``constraints`` rule out; None when nothing
        is left.  Kinds without a value get the constraint as a note.

        A set is filtered in chunks that each cost one tick (so a large set
        polls for cancellation while it is filtered); when the trace stops
        meanwhile, the set is returned as it was before that constraint and
        marked truncated, so it never claims a filter that was not finished.
        """
        seen_as: Dict[int, Tuple[int, ...]] = {}  # the members as the use at a depth sees them, by depth
        for constraint in constraints:
            depth = constraint[4]
            below = transforms[depth:]
            if fact.kind == KIND_CONSTANT and is_int(fact.value):
                if _rules_out(constraint, apply_transforms(fact.value, below)):
                    self.ruled_out += 1
                    return None
            elif fact.kind == KIND_SET and fact.values:
                values = fact.values
                allowed = self.filter_set(values, below, constraint, seen_as)
                if allowed is None:
                    return replace(fact, truncated=True)
                if len(allowed) != len(values):
                    if not allowed and fact.total <= len(values):
                        self.ruled_out += 1
                        return None
                    kept = tuple(values[index] for index in allowed)
                    seen_as = {key: tuple(seen[index] for index in allowed) for key, seen in seen_as.items()}
                    total = fact.total - (len(values) - len(kept)) if fact.total > len(values) else 0
                    note = _join((fact.note, "count before the possible values at the use" if total else ""))
                    fact = replace(fact, values=kept, total=total, note=note)
            else:
                fact = _with_note(fact, _constraint_text(constraint))
        return fact

    def filter_set(self, values: Tuple[int, ...], below: Tuple[Transform, ...], constraint: Constraint,
                   seen_as: Dict[int, Tuple[int, ...]]) -> Optional[List[int]]:
        """The indices of the members of ``values`` that ``constraint`` allows; None when the trace stopped.

        The members are converted once per constraint depth (``seen_as``
        keeps them, in the order of ``values``) through the closed form of
        the conversions below the constraint.  The members are walked in
        chunks of ``_SET_WEIGHT // (1 + conversions)``, one tick each, so the
        ticks of a set add up to members x (1 + conversions) x constraints
        / ``_SET_WEIGHT``.  Each chunk also counts as one IL node against
        ``Limits.max_total_nodes``, so that budget bounds the filtering of
        many large sets too.
        """
        step = max(1, _SET_WEIGHT // (1 + len(below)))
        allows = _allowance(constraint)
        depth = constraint[4]
        converted = seen_as.get(depth)
        fresh: Optional[List[int]] = None
        low = sign = high = 0
        if converted is None and below:
            fresh = []
            low, sign, high = _conversion(below)
        allowed: List[int] = []
        for start in range(0, len(values), step):
            if self.nodes >= self.limits.max_total_nodes:
                self.stop(self.budget_text())
                return None
            self.nodes += 1
            self.tick()
            if self.stopped:
                return None
            if fresh is not None:
                part: Any = [((v & low) - ((v & sign) << 1)) & high for v in values[start:start + step]]
                fresh.extend(part)
            elif converted is not None:
                part = converted[start:start + step]
            else:  # no conversion: the use sees the members as they are
                part = values[start:start + step]
            allowed.extend(index for index, seen in enumerate(part, start) if allows(seen))
        if fresh is not None:
            seen_as[depth] = tuple(fresh)
        return allowed

    # -- one expression

    def describe(self, handle: Any) -> _Node:
        try:
            info = self.oracle.describe(handle)
        except AnalysisCancelled:
            self.cancel()
            return _unknown("cancelled", truncated=False)
        except Exception as exc:
            return _unknown(f"analysis error: {type(exc).__name__}", truncated=False)
        node = sanitize(info)
        for text in node.caps:
            self.warn(text)
        if len(node.values) >= _SET_WEIGHT:  # a large set costs as much as many small nodes: poll on time
            self.tick(len(node.values) // _SET_WEIGHT)
        return node

    def evaluate(self, handle: Any) -> List[Item]:
        """Facts and parameter references for the value of ``handle`` (iterative, budgeted)."""
        items: List[Item] = []
        stack: List[_Entry] = [(handle, (), (), False, ())]
        seen = set()
        budget = self.limits.max_nodes_per_argument
        used = 0
        dropped = self.ruled_out
        while stack and not self.stopped:
            if used >= budget:
                items.append(_untraced(f"budget: more than {budget} IL nodes for one argument", True))
                self.warn(f"an argument needed more than {budget} IL nodes; its trace was cut short "
                          "(rows marked 'budget')")
                break
            if self.nodes >= self.limits.max_total_nodes:
                self.stop(self.budget_text())
                break
            current, transforms, notes, lossy, constraints = stack.pop()
            used += 1
            self.nodes += 1
            self.tick()
            node = self.describe(current)
            if self.stopped:
                break
            if node.key is not None:
                mark = (node.key, transforms, constraints)
                if mark in seen:
                    continue
                seen.add(mark)
            lossy = lossy or node.truncated
            if node.op in (OP_COPY, OP_PHI):
                below = constraints
                if node.constraint:
                    if len(constraints) < MAX_CONSTRAINTS:
                        below = constraints + (_constraint_of(node, len(transforms)),)
                    else:
                        lossy = True
                        self.warn(f"a value had more than {MAX_CONSTRAINTS} use-site constraints; the rest were "
                                  "not applied")
                inner_notes = _add_note(notes, node.note)
                if node.op == OP_COPY:
                    if node.transform:
                        if len(transforms) >= MAX_TRANSFORMS:
                            items.append(_untraced("too many value conversions in a row", True))
                            self.warn(f"a value went through more than {MAX_TRANSFORMS} conversions in a row; it "
                                      "was not traced")
                            continue
                        transforms = transforms + ((node.transform, node.from_size, node.size),)
                    stack.append((node.children[0], transforms, inner_notes, lossy, below))
                else:
                    # Each pop costs one unit of the budget, so only the top (budget - used) entries can ever be
                    # popped; one more is kept so that a cut-short walk still reports 'budget'.
                    room = budget - used + 1
                    for child in reversed(node.children[:room]):
                        stack.append((child, transforms, inner_notes, lossy, below))
                    if len(stack) > room:
                        del stack[:len(stack) - room]
            elif node.op == OP_PARAM:
                items.append(ParamRef(node.function, node.index, node.label, transforms,  # type: ignore[arg-type]
                                      _add_note(notes, node.note), lossy, constraints))
            else:
                fact = self.fact(node, transforms, notes, lossy, constraints)
                if fact is not None:
                    items.append(fact)
        if not items and not self.stopped:
            if self.ruled_out > dropped:
                items.append(_untraced("every value found is ruled out by Binary Ninja's possible values at the use",
                                       True))
            else:
                items.append(_untraced("no value found (the SSA definitions form a loop)", True))
        if len(items) > 1:  # sources that give the same value are one value, not a join
            items = _distinct(items)
        return items

    def fact(self, node: _Node, transforms: Tuple[Transform, ...], notes: Tuple[str, ...], lossy: bool,
             constraints: Tuple[Constraint, ...] = ()) -> Optional[Fact]:
        note = _join(notes + (node.note,))
        base: Fact
        if node.op == OP_UNKNOWN:
            base = _untraced(node.note or "unknown expression", lossy, _join(notes))
        elif node.op == OP_CALL:
            label = node.label or "an unknown function"
            base = Fact(KIND_CALL, label=label, reason=f"return value of {label}"[:MAX_TEXT], note=_join(notes),
                        truncated=lossy)
        elif node.op == OP_STACK:
            base = Fact(KIND_STACK, value=node.value, size=node.size, label=node.label, note=note, truncated=lossy)
        elif node.op == OP_CONST:
            base = Fact(KIND_CONSTANT, value=node.value & mask(node.size), size=node.size,  # type: ignore[operator]
                        pointer=node.pointer, label=node.label, note=note, truncated=lossy)
        elif node.op == OP_GLOBAL:
            value = node.value & mask(node.size) if node.value is not None else None
            base = Fact(KIND_GLOBAL, value=value, size=node.size, label=node.label,
                        note=note or "may change at run time", truncated=lossy)
        elif node.op == OP_RANGE:
            base = Fact(KIND_RANGE, ranges=node.ranges, size=node.size, signed=node.signed, note=note,
                        truncated=lossy)
        else:
            kind = KIND_SET if node.op == OP_SET else KIND_NOT_IN_SET
            width = mask(node.size)
            distinct = set(node.values) if max(node.values) <= width else {v & width for v in node.values}
            base = Fact(kind, values=tuple(sorted(distinct)), size=node.size, note=note, truncated=lossy)
        constrained = self.constrain(base, transforms, constraints)
        if constrained is None:
            return None
        if transforms:  # convert only the members that are kept
            constrained = self.share(constrained, intern=False)
        return self.share(transform_fact(constrained, transforms))

    # -- call sites and wrappers

    def listing_failed(self, key: Any, exc: Exception) -> str:
        return f"analysis error: {type(exc).__name__} while listing the callers of {self.function_name(key)}"

    def call_sites(self, key: Any) -> Tuple[Iterator[Any], str]:
        try:
            return iter(self.oracle.call_sites(key)), ""
        except AnalysisCancelled:
            self.cancel()
            return iter(()), ""
        except Exception as exc:
            return iter(()), self.listing_failed(key, exc)

    def argument(self, site: Site, index: int) -> Tuple[Any, Optional[Fact]]:
        try:
            handle = self.oracle.argument(site.handle, index)
        except AnalysisCancelled:
            self.cancel()
            return None, _untraced("cancelled")
        except Exception as exc:
            return None, _untraced(f"analysis error: {type(exc).__name__}")
        if handle is None:
            return None, _untraced("argument not available at this call")
        return handle, None

    def rows_for(self, key: Any, index: int, depth: int, active: FrozenSet[Tuple[Any, int]],
                 out: Optional[List[Row]] = None) -> _Found:
        """Rows for parameter ``index`` of the function ``key`` at every call of it.

        ``out``: the list the rows are appended to (a caller that passes its
        own list keeps the rows found so far when the walk raises).
        """
        if out is None:
            out = []
        deps: Set[Tuple[Any, int]] = set()
        listed = skipped = 0
        iterator, listing_error = self.call_sites(key)
        end = object()
        while not self.stopped:
            try:
                raw = next(iterator, end)
            except AnalysisCancelled:
                self.cancel()
                break
            except Exception as exc:
                listing_error = self.listing_failed(key, exc)
                break
            if raw is end:
                break
            if self.sites >= self.limits.max_sites:
                self.stop(f"more than {self.limits.max_sites} call sites; the rest were not traced "
                          "(raise the Call Site Limit setting)")
                break
            self.sites += 1  # every listed entry counts, so an endless listing ends at the cap
            listed += 1
            self.tick()
            if self.stopped:
                break
            site = _site(raw)
            if site is None:
                skipped += 1
                self.warn("a call site with unreadable analysis data was skipped")
                continue
            handle, failure = self.argument(site, index)
            items: List[Item] = [failure] if failure is not None else self.evaluate(handle)
            joined = len(items) > 1  # one of several values (a join): no row of this argument is exact
            for item in items:
                if self.stopped and not isinstance(item, Fact):
                    break
                if isinstance(item, Fact):
                    made = self.row(site.address, site.function, site.function_name, depth, (), site.via, item,
                                    joined)
                    if made is None:
                        break
                    out.append(made)
                else:
                    rows, sub_deps = self.expand(site, item, depth, active, joined)
                    out.extend(rows)
                    deps |= sub_deps
        if listing_error and not self.stopped:
            failure_row = self.row(int(key) & MASK64 if is_int(key) else 0, key, self.function_name(key), depth, (),
                                   "", _untraced(listing_error))
            if failure_row is not None:
                out.append(failure_row)
        deps.discard((key, index))  # tested against an active set that always holds it
        return _Found(tuple(out), frozenset(deps), listed, skipped)

    def recall(self, pair: Tuple[Any, int], remaining: int, active: FrozenSet[Tuple[Any, int]]) -> Optional[_Found]:
        """A stored result for ``pair`` whose recursion tests come out the same under ``active``."""
        for deps, inside, found in self.memo.get((pair[0], pair[1], remaining), ()):
            if all((tested in active) == (tested in inside) for tested in deps):
                return found
        return None

    def remember(self, pair: Tuple[Any, int], remaining: int, active: FrozenSet[Tuple[Any, int]],
                 found: _Found) -> None:
        variants = self.memo.setdefault((pair[0], pair[1], remaining), [])
        if len(variants) < _MAX_MEMO_VARIANTS:
            variants.append((found.deps, frozenset(tested for tested in found.deps if tested in active), found))

    def expand(self, site: Site, ref: ParamRef, depth: int, active: FrozenSet[Tuple[Any, int]],
               joined: bool = False) -> Tuple[List[Row], Set[Tuple[Any, int]]]:
        """Rows for a value that is parameter ``ref.index`` of the caller: the values its own callers pass.

        Returns the rows and the ``(function, index)`` pairs whose membership
        in ``active`` they depend on.  ``joined``: the parameter is one of
        several sources of the argument, so every row made here is marked
        ``joined`` (on the copies; the stored rows keep their own marks).
        """
        name = self.function_name(ref.function)
        number = ref.index + 1
        pair = (ref.function, ref.index)
        deps: Set[Tuple[Any, int]] = set()
        cut: Optional[str] = None
        if depth >= self.limits.max_depth:
            cut = f"wrapper level limit: parameter {number} of {name} (raise the Wrapper Levels setting)"
        else:
            deps.add(pair)
            if pair in active:
                cut = f"recursion via {name} (parameter {number})"
        found: Optional[_Found] = None
        if cut is None:
            remaining = self.limits.max_depth - depth - 1
            found = self.recall(pair, remaining, active)
            if found is None:
                found = self.rows_for(ref.function, ref.index, depth + 1, active | {pair})
                if not self.stopped:
                    self.remember(pair, remaining, active, found)
            deps |= found.deps
            if not found.rows and not self.stopped:
                if not found.listed:
                    cut = f"no direct callers: parameter {number} of {name} (exported, callback or indirect call)"
                elif found.skipped == found.listed:
                    cut = f"callers listed but unreadable: parameter {number} of {name}"
                else:
                    cut = f"no value found at the callers: parameter {number} of {name}"
        out: List[Row] = []
        if cut is None and found is not None:
            hop = Hop(site.address, site.function_name, ref.index)
            for inner in found.rows:
                self.tick()
                if self.cancelled:
                    break
                fact = self.constrain(inner.fact, ref.transforms, ref.constraints)
                if fact is None:  # a row ruled out costs no row, so it counts against the node budget
                    if self.nodes >= self.limits.max_total_nodes:
                        self.stop(self.budget_text())
                        break
                    self.nodes += 1
                    continue
                fact = self.share(transform_fact(fact, ref.transforms, ref.notes, ref.truncated))
                made = self.row(inner.address, inner.function, inner.function_name, inner.depth,
                                inner.path + (hop,), inner.via, fact, joined or inner.joined)
                if made is None:
                    break
                out.append(made)
            if out or self.stopped:
                return out, deps
            cut = f"the values from the callers are ruled out at the use: parameter {number} of {name}"
        if cut is not None:
            fact = self.constrain(_untraced(cut, ref.truncated, _join(ref.notes)), ref.transforms, ref.constraints)
            made = self.row(site.address, site.function, site.function_name, depth, (), site.via,
                            fact, joined)  # type: ignore[arg-type]
            if made is not None:
                out.append(made)
        return out, deps

    def notes(self) -> Tuple[str, ...]:
        """The notes of the result: how many values the use-site constraints left out."""
        if not self.ruled_out:
            return ()
        return (f"{self.ruled_out} values found by the walk were left out because Binary Ninja's possible "
                "values at the use rule them out",)

    def result(self, rows: List[Row]) -> TraceResult:
        self.report()
        return TraceResult(tuple(rows), self.sites, self.nodes, self.cancelled, self.truncated, tuple(self.warnings),
                           self.notes())

    def failed(self, exc: BaseException, rows: List[Row]) -> TraceResult:
        """The result of a trace that ran out of memory or stack: the rows found until then, the notes, and a
        warning that says so (when even the copy of the rows fails, no rows; when the notes fail, none)."""
        self.warn(f"the trace stopped: {type(exc).__name__} (lower the limits and run it again)")
        try:
            kept = tuple(rows)
        except MemoryError:
            kept = ()
        try:
            notes = self.notes()
        except MemoryError:
            notes = ()
        self.report()  # swallows any error of the progress callback (MemoryError included)
        return TraceResult(kept, self.sites, self.nodes, self.cancelled, True, tuple(self.warnings), notes)


def _distinct(items: List[Item]) -> List[Item]:
    """``items`` with equal values merged (in first-seen order): the notes are joined and the truncated marks
    combined, so two sources of the same value give one item."""
    merged: Dict[Item, Item] = {}
    for item in items:
        if isinstance(item, Fact):
            key: Item = replace(item, note="", truncated=False)
            held = merged.get(key)
            if isinstance(held, Fact):
                item = replace(held, note=_join((held.note, item.note)), truncated=held.truncated or item.truncated)
        else:
            key = replace(item, notes=(), truncated=False)
            held = merged.get(key)
            if isinstance(held, ParamRef):
                notes = held.notes
                for note in item.notes:
                    notes = _add_note(notes, note)
                item = replace(held, notes=notes, truncated=held.truncated or item.truncated)
        merged[key] = item
    return list(merged.values())


def _ascending(values: Tuple[int, ...]) -> bool:
    return all(map(operator.lt, values, values[1:]))  # compared at C speed


def _constraint_of(node: _Node, depth: int) -> Constraint:
    if node.constraint == "not-in-set":
        width = mask(node.size)
        members = sorted({v & width for v in node.values})[:_MAX_CONSTRAINT_MEMBERS]
        return ("not-in-set", frozenset(members), False, node.size, depth)
    return ("range", node.ranges, node.signed, node.size, depth)


def _site(raw: Any) -> Optional[Site]:
    """A checked copy of a call site the oracle listed (None when it cannot be used)."""
    try:
        address = getattr(raw, "address", None)
        function = getattr(raw, "function", None)
        name = getattr(raw, "function_name", "")
        handle = getattr(raw, "handle", None)
        via = getattr(raw, "via", "")
    except Exception:
        return None
    if not is_int(address) or not _hashable(function):
        return None
    return Site(int(address) & MASK64, function, clean_text(name) or "?", handle, clean_text(via))


def trace_parameter(oracle: Any, target_key: Any, index: int, limits: Limits = DEFAULT_LIMITS, *,
                    should_cancel: ShouldCancel = None, progress: Progress = None) -> TraceResult:
    """Every value that reaches parameter ``index`` (from 0) of ``target_key`` at every call of it.

    Values that are the calling function's own parameter are followed into
    the callers of that function, ``limits.max_depth`` wrapper levels deep.
    A cancelled or capped trace returns what was found so far.
    """
    if not is_int(index) or not 0 <= index <= 255:
        raise ValueError("the parameter index must be an integer from 0 to 255")
    if not _hashable(target_key):
        raise TypeError("the target key must be hashable")
    tracer = _Tracer(oracle, limits, should_cancel, progress)
    rows: List[Row] = []  # owned here, so the rows found before a MemoryError or RecursionError are kept
    try:
        tracer.rows_for(target_key, index, 0, frozenset({(target_key, index)}), rows)
    except (MemoryError, RecursionError) as exc:
        return tracer.failed(exc, rows)
    return tracer.result(rows)


def trace_value(oracle: Any, start_handle: Any, function_key: Any, function_name: str, address: int,
                limits: Limits = DEFAULT_LIMITS, *, should_cancel: ShouldCancel = None,
                progress: Progress = None) -> TraceResult:
    """Every value of the IL object ``start_handle`` (a variable read at one line of ``function_key``).

    The values found in the function are rows at ``address``; a value that is
    the function's parameter is followed into its callers as in
    :func:`trace_parameter`.
    """
    if not is_int(address):
        raise TypeError("the address must be an integer")
    if not _hashable(function_key):
        raise TypeError("the function key must be hashable")
    tracer = _Tracer(oracle, limits, should_cancel, progress)
    site = Site(int(address) & MASK64, function_key, clean_text(function_name) or "?", None, "")
    rows: List[Row] = []
    try:
        items = tracer.evaluate(start_handle)
        joined = len(items) > 1  # one of several values at the line
        for item in items:
            tracer.tick()
            if tracer.cancelled:
                break
            if isinstance(item, Fact):
                made = tracer.row(site.address, function_key, site.function_name, 0, (), "", item, joined)
                if made is None:
                    break
                rows.append(made)
            else:
                rows.extend(tracer.expand(site, item, 0, frozenset(), joined)[0])
            if tracer.stopped:
                break
    except (MemoryError, RecursionError) as exc:
        return tracer.failed(exc, rows)
    return tracer.result(rows)
