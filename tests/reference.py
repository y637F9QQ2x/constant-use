"""A brute-force reference tracer for the property tests: no memo, no budgets, every wrapper expanded again.

It walks one function the way the tracer does (a stack, children of a phi
pushed in reverse, a seen set keyed by ``(key, transforms)``) because node
keys may repeat in the random graphs, so the visiting order decides which
node of a key is read.  Wrapper parameters are expanded by plain recursion at
every call, so it shares nothing with the tracer's memo.  It does not model
use-site constraints (the random graphs have none) and gives up (``None``)
when the work grows past ``max_work``.  A row is ``joined`` when the argument
it came from, or a wrapper's argument on its path, had more than one source.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from constant_use.core.model import (KIND_CALL, KIND_CONSTANT, KIND_GLOBAL, KIND_NOT_IN_SET, KIND_RANGE, KIND_SET,
                                     KIND_STACK, KIND_UNTRACED, MAX_TRANSFORMS, OP_CALL, OP_CONST, OP_COPY, OP_GLOBAL,
                                     OP_PARAM, OP_PHI, OP_RANGE, OP_SET, OP_STACK, OP_UNKNOWN, Fact, Limits)
from constant_use.core.trace import _site, sanitize, transform_fact
from constant_use.core.values import mask

Key = Tuple[int, Tuple[Tuple[int, int], ...], str, Any]
"""``(call site, wrapper path, kind, value)``: what is compared."""


class TooMuchWork(Exception):
    pass


def row_key(address: int, path: Tuple[Tuple[int, int], ...], fact: Fact) -> Key:
    """What a row says about the value; untraced rows are compared by the kind of reason."""
    if fact.kind in (KIND_SET, KIND_NOT_IN_SET):
        value: Any = tuple(sorted(set(fact.values)))
    elif fact.kind == KIND_RANGE:
        value = fact.ranges
    elif fact.kind == KIND_UNTRACED:
        value = fact.reason.split(" via ")[0].split(":")[0]
    elif fact.kind == KIND_CALL:
        value = fact.label
    else:
        value = fact.value
    return (address, path, fact.kind, value)


class Reference:
    def __init__(self, oracle: Any, limits: Limits, max_work: int = 200_000) -> None:
        self.oracle = oracle
        self.limits = limits
        self.work = 0
        self.max_work = max_work

    def spend(self) -> None:
        self.work += 1
        if self.work > self.max_work:
            raise TooMuchWork()

    def describe(self, handle: Any) -> Any:
        """The checked answer, or ``("error", <exception name>)``."""
        try:
            return sanitize(self.oracle.describe(handle))
        except Exception as exc:
            return ("error", type(exc).__name__)

    def walk(self, handle: Any) -> List[Tuple[str, Any]]:
        """``("fact", Fact)`` and ``("param", (function, index, transforms))`` items of one argument."""
        items: List[Tuple[str, Any]] = []
        stack: List[Tuple[Any, tuple]] = [(handle, ())]
        seen = set()
        while stack:
            self.spend()
            current, transforms = stack.pop()
            node = self.describe(current)
            if isinstance(node, tuple):
                items.append(("fact", Fact(KIND_UNTRACED, reason=f"analysis error: {node[1]}")))
                continue
            if node.key is not None:
                if (node.key, transforms, ()) in seen:
                    continue
                seen.add((node.key, transforms, ()))
            if node.op == OP_COPY:
                if node.transform:
                    if len(transforms) >= MAX_TRANSFORMS:
                        items.append(("fact", Fact(KIND_UNTRACED, reason="too many value conversions in a row")))
                        continue
                    transforms = transforms + ((node.transform, node.from_size, node.size),)
                stack.append((node.children[0], transforms))
            elif node.op == OP_PHI:
                stack.extend((child, transforms) for child in reversed(node.children))
            elif node.op == OP_PARAM:
                items.append(("param", (node.function, node.index, transforms)))
            else:
                items.append(("fact", transform_fact(self.leaf(node), transforms)))
        if not items:
            items.append(("fact", Fact(KIND_UNTRACED, reason="no value found (the SSA definitions form a loop)")))
        return list(dict.fromkeys(items))  # sources that give the same value are one value

    @staticmethod
    def leaf(node: Any) -> Fact:
        if node.op == OP_UNKNOWN:
            return Fact(KIND_UNTRACED, reason=node.note or "unknown expression")
        if node.op == OP_CALL:
            return Fact(KIND_CALL, label=node.label or "an unknown function")
        if node.op == OP_STACK:
            return Fact(KIND_STACK, value=node.value, size=node.size)
        if node.op == OP_CONST:
            return Fact(KIND_CONSTANT, value=node.value & mask(node.size), size=node.size)
        if node.op == OP_GLOBAL:
            return Fact(KIND_GLOBAL, value=node.value & mask(node.size) if node.value is not None else None,
                        size=node.size)
        if node.op == OP_RANGE:
            return Fact(KIND_RANGE, ranges=node.ranges, size=node.size, signed=node.signed)
        kind = KIND_SET if node.op == OP_SET else KIND_NOT_IN_SET
        return Fact(kind, values=tuple(sorted({v & mask(node.size) for v in node.values})), size=node.size)

    def rows(self, key: Any, index: int, depth: int, active: FrozenSet[Any]) -> Tuple[List[Tuple[Any, ...]], int,
                                                                                         int]:
        """``(rows as (address, path, fact, joined), listed, skipped)``."""
        out: List[Tuple[Any, ...]] = []
        listed = skipped = 0
        try:
            sites = list(self.oracle.call_sites(key))
        except Exception as exc:
            return [(key & (2 ** 64 - 1) if isinstance(key, int) and not isinstance(key, bool) else 0, (),
                     Fact(KIND_UNTRACED, reason=f"analysis error: {type(exc).__name__} while listing"), False)], 0, 0
        for raw in sites:
            listed += 1
            site = _site(raw)
            if site is None:
                skipped += 1
                continue
            try:
                handle = self.oracle.argument(site.handle, index)
            except Exception as exc:
                out.append((site.address, (), Fact(KIND_UNTRACED, reason=f"analysis error: {type(exc).__name__}"),
                            False))
                continue
            if handle is None:
                out.append((site.address, (), Fact(KIND_UNTRACED, reason="argument not available at this call"),
                            False))
                continue
            items = self.walk(handle)
            joined = len(items) > 1
            for kind, item in items:
                if kind == "fact":
                    out.append((site.address, (), item, joined))
                else:
                    out.extend(self.expand(site.address, item, depth, active, joined))
        return out, listed, skipped

    def expand(self, address: int, ref: Tuple[Any, int, tuple], depth: int, active: FrozenSet[Any],
               joined: bool = False) -> List[Tuple[Any, ...]]:
        function, index, transforms = ref
        self.spend()
        if depth >= self.limits.max_depth:
            return [(address, (), Fact(KIND_UNTRACED, reason="wrapper level limit"), joined)]
        if (function, index) in active:
            return [(address, (), Fact(KIND_UNTRACED, reason="recursion"), joined)]
        inner, listed, skipped = self.rows(function, index, depth + 1, active | {(function, index)})
        if not inner:
            reason = "no direct callers" if not listed else \
                "callers listed but unreadable" if skipped == listed else "no value found at the callers"
            return [(address, (), Fact(KIND_UNTRACED, reason=reason), joined)]
        hop = (address, index)
        return [(where, path + (hop,), transform_fact(fact, transforms), joined or inner_joined)
                for where, path, fact, inner_joined in inner]


def reference_keys(oracle: Any, target: Any, index: int, limits: Limits,
                   joined: bool = False) -> Optional[Dict[Any, int]]:
    """How often each row key occurs in the brute-force trace, or None when it needs too much work.

    With ``joined``, each key ends with the row's ``joined`` mark.
    """
    reference = Reference(oracle, limits)
    try:
        rows, _listed, _skipped = reference.rows(target, index, 0, frozenset({(target, index)}))
    except TooMuchWork:
        return None
    counts: Dict[Any, int] = {}
    for address, path, fact, mark in rows:
        key = row_key(address, path, fact) + ((mark,) if joined else ())
        counts[key] = counts.get(key, 0) + 1
    return counts
