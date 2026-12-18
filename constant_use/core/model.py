"""Data model shared by the tracer, the renderers and the adapter.

The adapter describes Binary Ninja objects as :class:`ExprInfo` records (one
per IL expression or SSA variable); the tracer turns them into :class:`Fact`
records and places each fact in a :class:`Row` (one value at one call site).
Everything here is immutable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

__all__ = (
    "DEFAULT_LIMITS", "KINDS", "KIND_CALL", "KIND_CONSTANT", "KIND_GLOBAL", "KIND_NOT_IN_SET", "KIND_RANGE",
    "KIND_SET", "KIND_STACK", "KIND_UNTRACED", "MAX_COMMENT_LINES", "MAX_CONSTRAINTS", "MAX_CONTEXTS",
    "MAX_DECODED_CHARS", "MAX_PHI_CHILDREN", "MAX_RANGES", "MAX_REPORT_ROWS", "MAX_SET_INPUT", "MAX_SET_MEMBERS",
    "MAX_STRING_READ", "MAX_TAG_DATA", "MAX_TEXT", "MAX_TRANSFORMS", "MASK64", "OPS", "OP_CALL", "OP_CONST",
    "OP_COPY", "OP_GLOBAL", "OP_NOT_IN_SET", "OP_PARAM", "OP_PHI", "OP_RANGE", "OP_SET", "OP_STACK", "OP_UNKNOWN",
    "CONSTRAINTS", "RESOLVED_KINDS", "TRANSFORMS", "ExprInfo", "Fact", "Hop", "Limits", "ParamInfo", "Row", "Site",
    "Target", "TraceResult", "Transform",
)

# --------------------------------------------------------------------------- what the adapter reports

OP_CONST = "const"
"""A known integer (``value``); ``pointer`` when Binary Ninja knows it as an address."""
OP_SET = "set"
"""One of several integers (``values``): a possible-value set or a lookup table."""
OP_NOT_IN_SET = "not-in-set"
"""Any integer except ``values``."""
OP_RANGE = "range"
"""An integer in one of ``ranges`` (``(start, end, step)``, inclusive); ``signed`` for signed ranges."""
OP_STACK = "stack"
"""The address of a local variable (``value`` = its stack frame offset, ``label`` = its name)."""
OP_PARAM = "param"
"""The entry value of parameter ``index`` of ``function`` (a key the adapter understands)."""
OP_COPY = "copy"
"""The value of ``children[0]``, through ``transform`` (zx, sx or trunc) when one is given.

A copy may carry a ``constraint``: what Binary Ninja's possible values say
about the value at this use (``"not-in-set"`` with ``values``, or
``"range"`` with ``ranges`` and ``signed``).  Values the constraint rules
out are dropped from what the walk finds below it; other rows get a note.
"""
OP_PHI = "phi"
"""Any of the values of ``children`` (an SSA phi join)."""
OP_CALL = "call"
"""The return value of a call (``label`` = the callee)."""
OP_GLOBAL = "global"
"""A load from writable memory (``label`` = the data, ``value`` = its initial value when known)."""
OP_UNKNOWN = "unknown"
"""Not traced further; ``note`` says why."""

OPS = frozenset({OP_CONST, OP_SET, OP_NOT_IN_SET, OP_RANGE, OP_STACK, OP_PARAM, OP_COPY, OP_PHI, OP_CALL,
                 OP_GLOBAL, OP_UNKNOWN})
TRANSFORMS = ("", "zx", "sx", "trunc")
CONSTRAINTS = ("", "not-in-set", "range")

# --------------------------------------------------------------------------- what a row holds

KIND_CONSTANT = "constant"
KIND_SET = "set"
KIND_NOT_IN_SET = "not-in-set"
KIND_RANGE = "range"
KIND_STACK = "stack-address"
KIND_CALL = "call-result"
KIND_GLOBAL = "global"
KIND_UNTRACED = "untraced"
KINDS = (KIND_CONSTANT, KIND_SET, KIND_NOT_IN_SET, KIND_RANGE, KIND_STACK, KIND_GLOBAL, KIND_CALL, KIND_UNTRACED)
RESOLVED_KINDS = frozenset({KIND_CONSTANT, KIND_SET, KIND_NOT_IN_SET, KIND_RANGE, KIND_STACK, KIND_GLOBAL})
"""Rows that say something about the value (the others say where it comes from or why it is unknown)."""

# --------------------------------------------------------------------------- caps

MASK64 = (1 << 64) - 1
MAX_TEXT = 256
"""Longest label, note or reason kept from the adapter."""
MAX_PHI_CHILDREN = 1024
MAX_SET_INPUT = 65536
"""Most members of one possible-value set that are read from the adapter (a row keeps at most
``Limits.max_set_values`` of them and the count of all)."""
MAX_SET_MEMBERS = 4_000_000
"""Most set members all the rows of one trace hold; later sets keep only their smallest members and the count."""
MAX_CONSTRAINTS = 4
"""Most use-site constraints followed for one value."""
MAX_RANGES = 64
MAX_TRANSFORMS = 16
MAX_CONTEXTS = 4096
"""Most distinct values whose symbol, string and enumeration member are looked up."""
MAX_STRING_READ = 512
"""Bytes read at a pointer to find a string there."""
MAX_DECODED_CHARS = 200
MAX_COMMENT_LINES = 8
MAX_TAG_DATA = 200
MAX_REPORT_ROWS = 5000
"""Call-site rows shown in the Markdown report (the CSV and JSON exports have every row)."""

Transform = Tuple[str, int, int]
"""``(kind, from_size, to_size)``: how a value changes between a definition and a use."""


@dataclass(frozen=True, slots=True)
class ExprInfo:
    """What the adapter reports about one IL object.  The tracer checks every field (see ``trace``)."""

    op: Any
    key: Any = None
    size: Any = 0
    value: Any = None
    values: Any = ()
    ranges: Any = ()
    signed: Any = False
    pointer: Any = False
    index: Any = None
    function: Any = None
    children: Any = ()
    transform: Any = ""
    from_size: Any = 0
    label: Any = ""
    note: Any = ""
    truncated: Any = False
    constraint: Any = ""


@dataclass(frozen=True, slots=True)
class Site:
    """One call of the traced function: ``function`` is the caller's key, ``handle`` is for the oracle."""

    address: int
    function: Any
    function_name: str
    handle: Any
    via: str = ""


@dataclass(frozen=True, slots=True)
class Fact:
    """What is known about one value.

    For a set (or the values a not-in-set excludes), ``values`` holds the
    smallest members in order and ``total`` the number of all of them when
    some were left out (0 when ``values`` holds every member).
    """

    kind: str
    value: Any = None
    values: Tuple[int, ...] = ()
    ranges: Tuple[Tuple[int, int, int], ...] = ()
    size: int = 0
    signed: bool = False
    pointer: bool = False
    label: str = ""
    reason: str = ""
    note: str = ""
    truncated: bool = False
    total: int = 0

    @property
    def set_size(self) -> int:
        """How many members the set has (``values`` may hold only the smallest of them)."""
        total = self.total if isinstance(self.total, int) and not isinstance(self.total, bool) else 0
        return max(total, len(set(self.values)))


@dataclass(frozen=True, slots=True)
class Hop:
    """A wrapper the value went through: the call at ``address`` in ``function_name`` passes its parameter on."""

    address: int
    function_name: str
    parameter: int


@dataclass(frozen=True, slots=True)
class Row:
    """One value at one call site.  ``path`` lists the wrappers in between, outermost first.

    ``joined`` marks a value that is one of several at a join: the argument
    (or a wrapper's argument on ``path``) had more than one source, so this
    call site passes it as one of several values, not exactly.
    """

    address: int
    function: Any
    function_name: str
    depth: int
    path: Tuple[Hop, ...]
    via: str
    fact: Fact
    joined: bool = False


def _check(name: str, value: Any, low: int, high: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{name} must be from {low} to {high}")


@dataclass(frozen=True, slots=True)
class Limits:
    """Caps on one trace; hitting one marks the result truncated.

    ``max_sites`` counts call sites over all wrapper levels; ``max_rows`` counts
    every row created, so a row found through wrappers counts once per level.
    """

    max_depth: int = 3
    max_sites: int = 20000
    max_rows: int = 50000
    max_nodes_per_argument: int = 4096
    max_total_nodes: int = 2_000_000
    max_set_values: int = 64
    poll_every: int = 256

    def __post_init__(self) -> None:
        _check("max_depth", self.max_depth, 0, 16)
        _check("max_sites", self.max_sites, 1, 200_000)
        _check("max_rows", self.max_rows, 1, 500_000)
        _check("max_nodes_per_argument", self.max_nodes_per_argument, 1, 65_536)
        _check("max_total_nodes", self.max_total_nodes, 1, 50_000_000)
        _check("max_set_values", self.max_set_values, 1, 4096)
        _check("poll_every", self.poll_every, 1, 65_536)


DEFAULT_LIMITS = Limits()


@dataclass(frozen=True, slots=True)
class TraceResult:
    """The rows of one trace; ``warnings`` say which limit cut it short, ``notes`` what else the report should say."""

    rows: Tuple[Row, ...]
    sites_visited: int
    nodes_visited: int
    cancelled: bool
    truncated: bool
    warnings: Tuple[str, ...]
    notes: Tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Target:
    """What was traced: a function, an import or a variable at a line (``key`` is for the oracle)."""

    key: Any
    name: str
    kind: str
    address: int


@dataclass(frozen=True, slots=True)
class ParamInfo:
    """The traced parameter (``index`` counts from 0) and what its type says about the values."""

    index: int
    name: str = ""
    type_text: str = ""
    size: int = 0
    signed: bool = False
    pointer: bool = False
    enum_name: str = ""
    enum_members: Tuple[Tuple[str, int], ...] = ()
    has_prototype: bool = True
    label_text: str = ""

    @property
    def label(self) -> str:
        """``label_text`` (a variable's name), else ``arg<N>`` with N counted from 1 as Binary Ninja names them."""
        return self.label_text or f"arg{self.index + 1}"
