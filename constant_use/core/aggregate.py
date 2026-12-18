"""Distinct values with counts and callers, per-kind totals and row ordering (all deterministic).

:func:`overview` does the work the report and the exports share in one
pass: the rows by address, the per-kind summary and the distinct values.  It
polls a cancellation callback every :data:`POLL_ROWS` rows and caps its work
(:data:`MAX_GROUPS` distinct values, :data:`MAX_COUNTED_MEMBERS` set members
in all); what was not counted is counted in ``Overview.uncounted``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .errors import AnalysisCancelled
from .model import (KIND_CALL, KIND_CONSTANT, KIND_GLOBAL, KIND_NOT_IN_SET, KIND_RANGE, KIND_SET, KIND_STACK,
                    KIND_UNTRACED, KINDS, RESOLVED_KINDS, Fact, Row)
from .values import is_int, mask

__all__ = ("MAX_CALLERS", "MAX_COUNTED_MEMBERS", "MAX_GROUPS", "POLL_ROWS", "Overview", "Summary", "ValueGroup",
           "check_cancel", "distinct_values", "fact_sort_key", "overview", "sort_rows", "summarize")

MAX_CALLERS = 16
MAX_GROUPS = 65536
"""Most distinct values counted; rows with further values are counted in ``Overview.uncounted``."""
MAX_COUNTED_MEMBERS = 1_000_000
"""Most set members counted over all rows."""
POLL_ROWS = 1024
"""Rows between two calls of a cancellation callback."""

ShouldCancel = Optional[Callable[[], Any]]


def check_cancel(should_cancel: ShouldCancel, index: int) -> None:
    """Raise :class:`~.errors.AnalysisCancelled` when ``should_cancel`` says so (asked every POLL_ROWS rows)."""
    if should_cancel is not None and index % POLL_ROWS == 0 and should_cancel():
        raise AnalysisCancelled("cancelled while building the report")


def _rank(kind: str) -> int:
    return KINDS.index(kind) if kind in KINDS else len(KINDS)


@dataclass(frozen=True, slots=True)
class ValueGroup:
    """One distinct value.

    ``count`` call sites pass exactly it; ``possible`` other call sites pass
    a set that contains it, or one of several values (a phi join, also one
    whose other source is a wrapper's parameter) of which it is one.
    ``callers`` are the calling functions.
    """

    kind: str
    value: Optional[int]
    fact: Fact
    count: int
    possible: int
    callers: Tuple[str, ...]
    more_callers: int
    first_address: int


@dataclass(frozen=True, slots=True)
class Summary:
    rows: int
    call_sites: int
    direct_sites: int
    kinds: Tuple[Tuple[str, int], ...]
    untraced: Tuple[Tuple[str, int], ...]
    resolved: int
    resolved_ratio: float
    max_depth_used: int


@dataclass(frozen=True, slots=True)
class Overview:
    """The rows by address, their summary and their distinct values; ``uncounted`` values hit a cap."""

    rows: Tuple[Row, ...]
    summary: Summary
    groups: Tuple[ValueGroup, ...]
    uncounted: int


def fact_sort_key(fact: Fact) -> Tuple[int, int, str]:
    rank = _rank(fact.kind)
    if fact.kind in (KIND_CONSTANT, KIND_GLOBAL, KIND_STACK) and is_int(fact.value):
        return rank, int(fact.value), fact.label
    if fact.kind in (KIND_SET, KIND_NOT_IN_SET) and fact.values:
        return rank, min(fact.values), ",".join(str(v) for v in fact.values[:8])
    if fact.kind == KIND_RANGE and fact.ranges:
        return rank, fact.ranges[0][0], repr(fact.ranges[:8])
    return rank, 0, fact.label or fact.reason


class _Group:
    __slots__ = ("kind", "value", "fact", "count", "possible", "callers", "seen", "more", "first")

    def __init__(self, kind: str, value: Optional[int], fact: Fact, address: int) -> None:
        self.kind = kind
        self.value = value
        self.fact = fact
        self.count = 0
        self.possible = 0
        self.callers: List[str] = []
        self.seen: Set[str] = set()
        self.more = 0
        self.first = address

    def caller(self, row: Row) -> None:
        self.first = min(self.first, row.address)
        name = row.function_name
        if name in self.seen:
            return
        self.seen.add(name)
        if len(self.callers) < MAX_CALLERS:
            self.callers.append(name)
        else:
            self.more += 1

    def freeze(self) -> ValueGroup:
        return ValueGroup(self.kind, self.value, self.fact, self.count, self.possible, tuple(self.callers),
                          self.more, self.first)


def _group_key(fact: Fact) -> Optional[Tuple[Any, ...]]:
    if fact.kind == KIND_NOT_IN_SET:
        return (fact.kind, fact.values, fact.total)
    if fact.kind == KIND_RANGE:
        return (fact.kind, fact.ranges, fact.signed)
    if fact.kind in (KIND_STACK, KIND_GLOBAL):
        return (fact.kind, fact.label, fact.value)
    if fact.kind == KIND_CALL:
        return (fact.kind, fact.label)
    return None


def _path_key(row: Row) -> Tuple[Tuple[int, int], ...]:
    return tuple((hop.address, hop.parameter) for hop in row.path)


class _Counter:
    """Counts the distinct values of rows in address order, one block of rows per call site."""

    def __init__(self, members: int, max_groups: int) -> None:
        self.members = members
        self.max_groups = max_groups
        self.groups: Dict[Tuple[Any, ...], _Group] = {}
        self.uncounted = 0
        self.counted_members = 0

    def group(self, key: Tuple[Any, ...], make: Callable[[], Fact], kind: str, value: Optional[int],
              row: Row) -> Optional[_Group]:
        found = self.groups.get(key)
        if found is None:
            if len(self.groups) >= self.max_groups:
                self.uncounted += 1
                return None
            found = self.groups[key] = _Group(kind, value, make(), row.address)
        found.caller(row)
        return found

    def integer(self, value: int, size: int, pointer: bool, row: Row) -> Optional[Tuple[Any, ...]]:
        """The group of an integer (already masked to ``size``), or None when no more groups are made."""
        key = (KIND_CONSTANT, value)
        found = self.groups.get(key)
        if found is None:
            if len(self.groups) >= self.max_groups:
                self.uncounted += 1
                return None
            found = self.groups[key] = _Group(KIND_CONSTANT, value, Fact(KIND_CONSTANT, value=value, size=size,
                                                                         pointer=pointer), row.address)
        found.caller(row)
        return key

    def block(self, rows: Sequence[Row]) -> None:
        """The rows of one call site: each value counts once there, exactly or as one of several."""
        per_path: Dict[Tuple[Tuple[int, int], ...], int] = {}
        for row in rows:
            path = _path_key(row)
            per_path[path] = per_path.get(path, 0) + 1
        exact: Set[Tuple[Any, ...]] = set()
        possible: Set[Tuple[Any, ...]] = set()
        for row in rows:
            fact = row.fact
            if fact.kind == KIND_CONSTANT and is_int(fact.value):
                key = self.integer(int(fact.value) & mask(fact.size), fact.size, fact.pointer, row)
                if key is not None:
                    joined = row.joined is True or per_path[_path_key(row)] > 1
                    (possible if joined else exact).add(key)
            elif fact.kind == KIND_SET:
                members = sorted(set(fact.values))[:self.members]
                room = min(len(members), max(0, MAX_COUNTED_MEMBERS - self.counted_members))
                self.uncounted += len(members) - room
                self.counted_members += room
                width = mask(fact.size)
                for member in members[:room]:
                    key = self.integer(member & width, fact.size, False, row)
                    if key is not None:
                        possible.add(key)
            else:
                key = _group_key(fact)
                if key is not None:
                    made = self.group(key, lambda fact=fact: fact, fact.kind,
                                      fact.value if is_int(fact.value) else None, row)
                    if made is not None:
                        exact.add(key)
        for key in exact:
            self.groups[key].count += 1
        for key in possible - exact:
            self.groups[key].possible += 1


def _groups(ordered: Sequence[Row], max_members_per_set: Any, max_groups: int,
            should_cancel: ShouldCancel) -> Tuple[List[ValueGroup], int]:
    members = max_members_per_set if is_int(max_members_per_set) and max_members_per_set > 0 else 64
    counter = _Counter(members, max_groups)
    start = 0
    for index in range(len(ordered) + 1):
        check_cancel(should_cancel, index)
        if index == len(ordered) or ordered[index].address != ordered[start].address:
            if index > start:
                counter.block(ordered[start:index])
            start = index
    frozen = [group.freeze() for group in counter.groups.values()]
    frozen.sort(key=lambda g: (-(g.count + g.possible), -g.count) + fact_sort_key(g.fact))
    return frozen, counter.uncounted


def distinct_values(rows: Iterable[Row], max_members_per_set: int = 64) -> List[ValueGroup]:
    """Distinct values, most frequent first (then by kind and value).

    Constants and the members of value sets share one group per integer;
    at most ``max_members_per_set`` members of each set are counted.  Counts
    are call sites: a value passed at one call site through several wrapper
    paths counts once, and the constants of a phi join (several rows at one
    call site and path, or a row the tracer marked ``joined``) count as
    possible values, like the members of a set.
    Rows that were not traced are left out (see :func:`summarize`).
    """
    return _groups(sort_rows(rows, "address"), max_members_per_set, MAX_GROUPS, None)[0]


def summarize(rows: Sequence[Row], should_cancel: ShouldCancel = None) -> Summary:
    kinds: Dict[str, int] = {}
    reasons: Dict[str, int] = {}
    addresses: Set[int] = set()
    direct: Set[int] = set()
    deepest = 0
    for index, row in enumerate(rows):
        check_cancel(should_cancel, index)
        kinds[row.fact.kind] = kinds.get(row.fact.kind, 0) + 1
        addresses.add(row.address)
        if not row.path:
            direct.add(row.address)
        deepest = max(deepest, row.depth)
        if row.fact.kind == KIND_UNTRACED:
            reasons[row.fact.reason] = reasons.get(row.fact.reason, 0) + 1
    resolved = sum(count for kind, count in kinds.items() if kind in RESOLVED_KINDS)
    total = len(rows)
    return Summary(
        rows=total,
        call_sites=len(addresses),
        direct_sites=len(direct),
        kinds=tuple((kind, kinds[kind]) for kind in KINDS if kind in kinds),
        untraced=tuple(sorted(reasons.items(), key=lambda pair: (-pair[1], pair[0]))),
        resolved=resolved,
        resolved_ratio=resolved / total if total else 0.0,
        max_depth_used=deepest,
    )


def overview(rows: Iterable[Row], max_members_per_set: int = 64, *, should_cancel: ShouldCancel = None,
             max_groups: int = MAX_GROUPS) -> Overview:
    """The rows by address, their summary and their distinct values, in one cancellable pass."""
    check_cancel(should_cancel, 0)
    ordered = sort_rows(rows, "address")
    summary = summarize(ordered, should_cancel)
    groups, uncounted = _groups(ordered, max_members_per_set, max(1, max_groups) if is_int(max_groups) else
                                MAX_GROUPS, should_cancel)
    return Overview(tuple(ordered), summary, tuple(groups), uncounted)


def sort_rows(rows: Iterable[Row], by: str = "address") -> List[Row]:
    """Rows ordered by call-site address, by value or by calling function (ties broken deterministically)."""
    if by == "address":
        return sorted(rows, key=lambda r: (r.address, r.depth, _path_key(r)) + fact_sort_key(r.fact) + (r.via,))
    if by == "value":
        return sorted(rows, key=lambda r: fact_sort_key(r.fact) + (r.address, r.depth, _path_key(r), r.via))
    if by == "function":
        return sorted(rows, key=lambda r: (r.function_name, r.address, r.depth, _path_key(r)) + fact_sort_key(r.fact))
    raise ValueError("sort rows by 'address', 'value' or 'function'")
