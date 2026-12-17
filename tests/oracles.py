"""A dictionary-backed oracle for the core tests, and the seeded random graphs of the fuzz test."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from constant_use.core.model import (OP_CALL, OP_CONST, OP_COPY, OP_GLOBAL, OP_NOT_IN_SET, OP_PARAM, OP_PHI,
                                     OP_RANGE, OP_SET, OP_STACK, OP_UNKNOWN, OPS, TRANSFORMS, ExprInfo, Site)


class DictOracle:
    """The tracer's oracle protocol over dictionaries; ``fail`` makes a method raise."""

    def __init__(self) -> None:
        self.sites: Dict[Any, List[Any]] = {}
        self.args: Dict[Tuple[Any, int], Any] = {}
        self.nodes: Dict[Any, Any] = {}
        self.names: Dict[Any, Any] = {}
        self.calls: Dict[str, int] = {"call_sites": 0, "argument": 0, "describe": 0, "function_name": 0}
        self.listed: Dict[Any, int] = {}
        self.fail: Dict[str, BaseException] = {}

    # -- building

    def site(self, target: Any, address: int, caller: Any, args: Optional[Dict[int, Any]] = None, via: str = "",
             name: Optional[str] = None) -> Site:
        handle = ("site", target, address)
        made = Site(address, caller, name if name is not None else str(self.names.get(caller, f"f{caller}")),
                    handle, via)
        self.sites.setdefault(target, []).append(made)
        for index, arg in (args or {}).items():
            self.args[(handle, index)] = arg
        return made

    def node(self, handle: Any, op: Any, **fields: Any) -> Any:
        fields.setdefault("key", handle)
        self.nodes[handle] = ExprInfo(op, **fields)
        return handle

    def const(self, handle: Any, value: int, size: int = 4, **fields: Any) -> Any:
        return self.node(handle, OP_CONST, value=value, size=size, **fields)

    def param(self, handle: Any, function: Any, index: int, **fields: Any) -> Any:
        return self.node(handle, OP_PARAM, function=function, index=index, **fields)

    def copy(self, handle: Any, child: Any, **fields: Any) -> Any:
        return self.node(handle, OP_COPY, children=(child,), **fields)

    def phi(self, handle: Any, *children: Any) -> Any:
        return self.node(handle, OP_PHI, children=tuple(children))

    def unknown(self, handle: Any, note: str) -> Any:
        return self.node(handle, OP_UNKNOWN, note=note)

    # -- the protocol

    def _check(self, name: str) -> None:
        self.calls[name] += 1
        failure = self.fail.get(name)
        if failure is not None:
            raise failure

    def call_sites(self, key: Any) -> List[Any]:
        self._check("call_sites")
        self.listed[key] = self.listed.get(key, 0) + 1
        return list(self.sites.get(key, ()))

    def argument(self, handle: Any, index: int) -> Any:
        self._check("argument")
        return self.args.get((handle, index))

    def describe(self, handle: Any) -> Any:
        self._check("describe")
        return self.nodes[handle]

    def function_name(self, key: Any) -> Any:
        self._check("function_name")
        return self.names.get(key, f"f{key}")


class FlakyOracle(DictOracle):
    """Raises a random exception from a random method now and then (seeded)."""

    ERRORS = (ValueError, KeyError, MemoryError, RecursionError, TypeError, ZeroDivisionError, AttributeError)

    def __init__(self, rng: random.Random, rate: float) -> None:
        super().__init__()
        self.rng = rng
        self.rate = rate

    def _check(self, name: str) -> None:
        self.calls[name] += 1
        if self.rng.random() < self.rate:
            raise self.rng.choice(self.ERRORS)("flaky")


_JUNK_TEXT = ("", "a", "x" * 700, "bad\x00name\n", "\u202ertl\u200b", "\ud800lone", "|`*_[]<>#", "=cmd()")


def _junk_int(rng: random.Random) -> Any:
    return rng.choice((0, 1, -1, 4, 8, 255, 2 ** 63, 2 ** 64 - 1, 2 ** 200, -(2 ** 70), True, None, "7", 3.5))


def random_info(rng: random.Random, handles: List[Any], functions: List[Any], huge: bool = True) -> Any:
    """An oracle answer with random, often wrong, fields (``huge``: now and then a 70000-member set or a
    1500-way phi)."""
    if rng.random() < 0.03:
        return rng.choice(({"op": OP_CONST}, None, 42, "const"))
    op = rng.choice(sorted(OPS) + [OP_COPY, OP_PHI, OP_CONST, OP_PARAM, "bogus", None, 5])
    fields: Dict[str, Any] = {}
    roll = rng.random
    fields["key"] = rng.choice((None, rng.choice(handles), [1], ("k", rng.randint(0, 5)), rng.randint(0, 10)))
    if roll() < 0.8:
        fields["size"] = rng.choice((0, 1, 2, 4, 8, 16, 64, 65, -1, True, None, 2 ** 70))
    if roll() < 0.7:
        fields["value"] = _junk_int(rng) if roll() < 0.3 else rng.getrandbits(rng.choice((8, 32, 64)))
    if op in (OP_SET, OP_NOT_IN_SET) or roll() < 0.1:
        count = rng.choice((0, 1, 3, 20, 70000 if huge and roll() < 0.01 else 5))
        fields["values"] = rng.choice((tuple, list, set))(rng.getrandbits(64) for _ in range(count)) \
            if roll() < 0.9 else rng.choice(("1,2", [True, 2 ** 90, "x", 3], None))
    if op == OP_RANGE or roll() < 0.1:
        fields["ranges"] = rng.choice((
            ((0, 255, 1),), ((-(2 ** 63), 2 ** 63 - 1, 1),), ((5, 1, 0),), ((0, 2 ** 64 - 1, 2 ** 64),),
            [(1, 2)], ("x",), tuple((i, i + 10, 2) for i in range(100)), None))
    if roll() < 0.3:
        fields["signed"] = rng.choice((True, False, 1, "yes"))
    if roll() < 0.3:
        fields["pointer"] = rng.choice((True, False, 1))
    if op == OP_PARAM or roll() < 0.1:
        fields["index"] = rng.choice((0, 1, 2, 3, 255, 256, -1, True, None, "1"))
        fields["function"] = rng.choice(functions + [None, [1], "unknown"])
    if op in (OP_COPY, OP_PHI) or roll() < 0.1:
        width = rng.choice((0, 1, 2, 5, 1500 if huge and roll() < 0.02 else 3))
        fields["children"] = rng.choice((tuple, list))(rng.choice(handles + ["dangling"]) for _ in range(width)) \
            if roll() < 0.9 else rng.choice(("h0", 7, None))
    if roll() < 0.4:
        fields["transform"] = rng.choice(TRANSFORMS + ("bogus", None, 3))
        fields["from_size"] = rng.choice((0, 1, 2, 4, 8, -3, 99, True))
    if roll() < 0.3:
        fields["label"] = rng.choice(_JUNK_TEXT + (None, 9))
    if roll() < 0.3:
        fields["note"] = rng.choice(_JUNK_TEXT + (None, 9))
    if roll() < 0.1:
        fields["truncated"] = rng.choice((True, False, 1))
    return ExprInfo(op, **fields)


def random_oracle(rng: random.Random, *, flaky: bool = True, huge: bool = True) -> Tuple[DictOracle, Any, int]:
    """A random call graph with random IL answers: cycles, dangling handles, wrong types, failures.

    ``flaky`` lets the oracle raise random exceptions; ``huge`` allows the
    occasional 70000-member set and 1500-way phi.
    """
    rate = rng.choice((0.0, 0.0, 0.01, 0.1))
    oracle: DictOracle = FlakyOracle(rng, rate) if rate and flaky else DictOracle()
    functions = list(range(rng.randint(1, 8)))
    handles = [f"h{i}" for i in range(rng.randint(1, 40))]
    for function in functions:
        oracle.names[function] = rng.choice((f"f{function}",) * 6 + _JUNK_TEXT + (None, 17))
    for handle in handles:
        if rng.random() < 0.1:
            continue  # dangling: describe raises KeyError
        oracle.nodes[handle] = random_info(rng, handles, functions, huge)
    for function in functions:
        for number in range(rng.randint(0, 6)):
            caller = rng.choice(functions + [99, "string-key", (1, 2)])
            address = rng.choice((rng.getrandbits(32), -5, 2 ** 70, number))
            args = {index: rng.choice(handles + ["dangling"]) for index in range(rng.randint(0, 4))}
            oracle.site(function, address, caller, args)
            if rng.random() < 0.05:
                oracle.sites[function][-1] = rng.choice((None, "site", object(), 3))
    return oracle, rng.choice(functions), rng.randint(0, 3)


ALL_OPS = (OP_CONST, OP_SET, OP_NOT_IN_SET, OP_RANGE, OP_STACK, OP_PARAM, OP_COPY, OP_PHI, OP_CALL, OP_GLOBAL,
           OP_UNKNOWN)


def random_wrapper_graph(rng: random.Random) -> Tuple[DictOracle, Any, int]:
    """A random graph of wrappers: callers pass constants, their own parameters (through copies, conversions and
    phi joins) or call results; recursion, mutual recursion and diamonds are common.  Answers are well formed."""
    oracle = DictOracle()
    functions = list(range(rng.randint(2, 6)))
    for function in functions:
        oracle.names[function] = f"F{function}"
        for index in range(2):
            oracle.param(("p", function, index), function, index)
    counter = [0]

    def fresh() -> str:
        counter[0] += 1
        return f"n{counter[0]}"

    def argument(caller: Any, depth: int = 0) -> Any:
        roll = rng.random()
        if caller in functions and roll < 0.6:
            handle: Any = ("p", caller, rng.randint(0, 1))
            if rng.random() < 0.3:
                kind, sizes = rng.choice((("zx", (1, 4)), ("sx", (1, 4)), ("trunc", (8, 2))))
                handle = oracle.copy(fresh(), handle, transform=kind, from_size=sizes[0], size=sizes[1])
            elif rng.random() < 0.3:
                handle = oracle.copy(fresh(), handle)
            return handle
        if roll < 0.75 and depth < 2:
            return oracle.phi(fresh(), *[argument(caller, depth + 1) for _ in range(rng.randint(2, 3))])
        if roll < 0.9:
            return oracle.const(fresh(), rng.choice((0, 1, 7, 0x80, 0xFFFFFFFF)), 4)
        return oracle.node(fresh(), OP_CALL, label="Get")

    address = 0x1000
    for callee in functions:
        for _ in range(rng.randint(0, 4)):
            caller = rng.choice(functions * 2 + [100 + address])
            oracle.names.setdefault(caller, f"Outer{caller}")
            address += 0x10
            oracle.site(callee, address, caller, {index: argument(caller) for index in range(2)})
    return oracle, rng.choice(functions), rng.randint(0, 1)


def shuffled(oracle: DictOracle, rng: random.Random) -> DictOracle:
    """The same graph with every list of call sites in a random order."""
    copy = DictOracle()
    copy.args, copy.nodes, copy.names = oracle.args, oracle.nodes, oracle.names
    copy.sites = {key: rng.sample(sites, len(sites)) for key, sites in oracle.sites.items()}
    return copy
