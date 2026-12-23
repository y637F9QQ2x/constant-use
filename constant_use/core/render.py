"""Turn values into text: hex, signed decimal, characters, enumeration members, strings and symbols.

Every text that comes from the binary (strings, symbol and member names)
goes through :func:`escape_text`, which escapes control characters, removes
bidirectional and other format characters and caps the length.  A set is
shown with as many of its smallest members as fit in a character budget;
the rest are counted (``and N more``), so the cost of a text never depends
on how large a set is.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .model import (KIND_CALL, KIND_CONSTANT, KIND_GLOBAL, KIND_NOT_IN_SET, KIND_RANGE, KIND_SET, KIND_STACK,
                    MAX_TEXT, Fact)
from .values import is_int, mask, size_or, to_signed

__all__ = ("MAX_ENUM_MEMBERS", "MAX_VALUE_TEXT", "PSEUDO_HANDLES", "EnumTable", "ValueContext", "describe_fact",
           "enum_table", "enum_text", "escape_text", "format_char", "format_hex", "format_range", "format_signed",
           "format_values", "pseudo_handle_text")

MAX_ENUM_MEMBERS = 4096
MAX_VALUE_TEXT = 4096
"""Longest set text :func:`describe_fact` builds; members that do not fit are counted (``and N more``)."""
_MAX_NAME = 96
_MORE_ROOM = 26
"""Characters kept free for `` and N more`` after the members of a set."""
_ESCAPED_CATEGORIES = frozenset({"Cc", "Zl", "Zp", "Cs", "Co", "Cn"})
_CHUNK = 64
"""Characters checked at once with ``str.isprintable`` before any one is looked at alone."""


@dataclass(frozen=True, slots=True)
class ValueContext:
    """What a value points at or means: a symbol, a string, an enumeration member (all escaped already)."""

    symbol: str = ""
    string: str = ""
    string_kind: str = ""
    enum: str = ""
    note: str = ""


def escape_text(value: object, max_len: int = MAX_TEXT) -> str:
    """``value`` with control characters as ``\\xNN``, format (bidi) characters removed, at most ``max_len``."""
    if not isinstance(value, str):
        return ""
    limit = max(4, max_len) if is_int(max_len) else MAX_TEXT
    if len(value) <= limit and value.isprintable():  # the common case: nothing to change
        return value
    head = value[:limit * 4]
    out = []
    for start in range(0, len(head), _CHUNK):
        part = head[start:start + _CHUNK]
        if part.isprintable():  # no control, format, surrogate, private, unassigned or separator character
            out.append(part)
            continue
        for char in part:
            category = unicodedata.category(char)
            if category == "Cf":
                continue
            if category in _ESCAPED_CATEGORIES:
                code = ord(char)
                out.append(f"\\x{code:02x}" if code <= 0xFF else f"\\u{code:04x}" if code <= 0xFFFF else
                           f"\\U{code:08x}")
            else:
                out.append(char)
    text = "".join(out)
    if len(text) > limit or len(value) > len(head):
        text = text[:limit - 3] + "..."
    return text


def format_hex(value: int, size: object = 8) -> str:
    return f"{value & mask(size):#x}"


def format_signed(value: int, size: object = 8) -> Optional[str]:
    """The signed decimal reading of ``value``, only when it differs from the unsigned one."""
    signed = to_signed(value, size)
    return str(signed) if signed < 0 else None


def format_char(value: int, size: object = 8) -> Optional[str]:
    """``'A'`` for a printable character in a 1- or 2-byte value."""
    width = size_or(size)
    if width not in (1, 2) or not is_int(value):
        return None
    code = value & mask(width)
    if width == 1 and not 0x20 <= code < 0x7F:
        return None
    char = chr(code)
    if not char.isprintable() or unicodedata.category(char) in _ESCAPED_CATEGORIES:
        return None
    return f"'{char}'"


@dataclass(frozen=True)
class EnumTable:
    """Enumeration members prepared once for many :func:`enum_text` lookups (names escaped, values masked)."""

    width: int
    exact: Mapping[int, str]
    flags: Tuple[Tuple[str, int], ...]
    """Members other than 0, most bits first (then by value and name): the order flag combinations are tried in."""


def enum_table(members: Any, size: object = 8) -> EnumTable:
    """The members of an enumeration for values of ``size`` bytes (at most :data:`MAX_ENUM_MEMBERS`)."""
    width = mask(size)
    exact: Dict[int, str] = {}
    flags: List[Tuple[str, int]] = []
    for item in tuple(members or ())[:MAX_ENUM_MEMBERS]:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) and is_int(item[1]):
            name, member = escape_text(item[0], _MAX_NAME), item[1] & width
            exact.setdefault(member, name)  # the first member with a value names it
            if member:
                flags.append((name, member))
    flags.sort(key=lambda pair: (-pair[1].bit_count(), pair[1], pair[0]))
    return EnumTable(width, exact, tuple(flags))


def enum_text(value: int, members: Union[EnumTable, Sequence[Tuple[str, int]], None],
              size: object = 8) -> Optional[str]:
    """The member named ``value``, or a combination of disjoint flag members that covers every bit of it.

    ``members`` is a sequence of ``(name, value)`` pairs (at most
    :data:`MAX_ENUM_MEMBERS` are considered) or an :class:`EnumTable` that
    :func:`enum_table` made for ``size``; names are escaped.
    """
    if not is_int(value):
        return None
    table = members if isinstance(members, EnumTable) else enum_table(members, size)
    value &= table.width
    found = table.exact.get(value)
    if found is not None:
        return found
    if value == 0:
        return None
    chosen = []
    covered = 0
    for name, member in table.flags:
        if member & ~value or member & covered:
            continue
        chosen.append((member, name))
        covered |= member
        if covered == value:
            break
    if covered != value:
        return None
    return escape_text(" | ".join(name for _member, name in sorted(chosen)), MAX_TEXT)


_HKEY_NAMES = ("HKEY_CLASSES_ROOT", "HKEY_CURRENT_USER", "HKEY_LOCAL_MACHINE", "HKEY_USERS", "HKEY_PERFORMANCE_DATA",
               "HKEY_CURRENT_CONFIG", "HKEY_DYN_DATA", "HKEY_CURRENT_USER_LOCAL_SETTINGS")

PSEUDO_HANDLES: Mapping[str, Tuple[Tuple[str, int], ...]] = MappingProxyType({
    # winreg.h: ((HKEY)(ULONG_PTR)((LONG)0x8000000N)), sign-extended to the pointer size
    "HKEY": tuple((name, number - 0x80000000) for number, name in enumerate(_HKEY_NAMES)),
    # winbase.h / processthreadsapi.h / ntpsapi.h pseudo handles: (HANDLE)(LONG_PTR)-N
    "HANDLE": (("INVALID_HANDLE_VALUE / current process", -1), ("current thread", -2),
               ("current process token", -4), ("current thread token", -5),
               ("current thread effective token", -6)),
})
"""Windows predefined handle values by the exact type text of the parameter (as signed or sign-extended numbers)."""


def pseudo_handle_text(type_text: object, value: object, size: object = 8) -> Optional[str]:
    """The name of a Windows predefined key or pseudo handle when the parameter's type text is exactly ``HKEY`` or
    ``HANDLE`` and ``value`` (masked to ``size`` bytes) is one of them, else None."""
    if not isinstance(type_text, str) or not is_int(value):
        return None
    table = PSEUDO_HANDLES.get(type_text.strip())
    if table is None:
        return None
    width = mask(size)
    number = value & width  # type: ignore[operator]
    for name, member in table:
        if member & width == number:
            return name
    return None


def _number(value: int, signed: bool) -> str:
    return f"-{-value:#x}" if signed and value < 0 else f"{value:#x}"


def format_range(start: int, end: int, step: int, signed: bool = False) -> str:
    return f"{_number(start, signed)} to {_number(end, signed)} step {abs(step) or 1:#x}"


def _set_text(values: Sequence[int], size: object, max_shown: int, total: object,
              max_text: object) -> Tuple[str, Tuple[int, ...]]:
    """``(text, the members it shows)``: the smallest members in order while the text stays within ``max_text``."""
    ordered = sorted(set(values))
    count = max(int(total) if is_int(total) else 0, len(ordered))  # type: ignore[arg-type]
    budget = (max(int(max_text), 32) if is_int(max_text) else MAX_VALUE_TEXT) - _MORE_ROOM  # type: ignore[arg-type]
    shown: List[int] = []
    parts: List[str] = []
    length = 2
    for member in ordered[:max(0, max_shown)]:
        part = format_hex(member, size)
        if parts and length + len(part) + 2 > budget:
            break
        shown.append(member)
        parts.append(part)
        length += len(part) + 2
    text = "{" + ", ".join(parts) + "}"
    hidden = count - len(shown)
    return (f"{text} and {hidden} more" if hidden else text), tuple(shown)


def format_values(values: Sequence[int], size: object, max_shown: int, total: object = 0,
                  max_text: object = MAX_VALUE_TEXT) -> str:
    """``{0x0, 0x1} and N more``: at most ``max_shown`` members, and only as many as fit in ``max_text``.

    ``total`` is the number of all members when ``values`` holds only some of them.
    """
    return _set_text(values, size, max_shown, total, max_text)[0]


def _string_text(context: ValueContext) -> str:
    if not context.string:
        return ""
    prefix = "L" if context.string_kind in ("utf-16le", "utf-16") else ""
    text = f'{prefix}"{context.string}"'
    return f"{text} ({context.note})" if context.note else text


def _context_parts(value: int, size: int, pointer: bool, context: Optional[ValueContext]) -> list:
    parts = []
    if not pointer:
        signed = format_signed(value, size)
        if signed is not None:
            parts.append(f"signed {signed}")
        char = format_char(value, size)
        if char is not None:
            parts.append(char)
    if context is not None:
        if context.enum:
            parts.append(context.enum)
        if context.string:
            parts.append(_string_text(context))
        if context.symbol:
            parts.append(f"symbol {context.symbol}")
    return parts


def describe_fact(fact: Fact, contexts: Optional[Mapping[int, ValueContext]] = None,
                  max_set_values: int = 64, max_text: int = MAX_VALUE_TEXT) -> Tuple[str, str]:
    """``(value text, detail text)`` of one fact; contexts are looked up by value.

    A set shows at most ``max_set_values`` members, and only as many as fit
    in ``max_text`` characters; the rest are counted.
    """
    lookup = contexts if contexts is not None else {}
    shown = max_set_values if is_int(max_set_values) and max_set_values > 0 else 64
    kind = fact.kind
    details = []
    if kind == KIND_CONSTANT and is_int(fact.value):
        value_text = format_hex(fact.value, fact.size)
        details = _context_parts(fact.value, fact.size, fact.pointer, lookup.get(fact.value & mask(fact.size)))
    elif kind in (KIND_SET, KIND_NOT_IN_SET):
        room = max_text - 4 if is_int(max_text) else MAX_VALUE_TEXT
        value_text, members = _set_text(fact.values, fact.size, shown, fact.total, room)
        if kind == KIND_NOT_IN_SET:
            value_text = "not " + value_text
        else:
            names = [getattr(lookup.get(v), "enum", "") for v in members]
            if names and all(names):
                details.append(", ".join(names))
            details.append(f"one of {fact.set_size} values")
    elif kind == KIND_RANGE:
        value_text = ", ".join(format_range(s, e, st, fact.signed) for s, e, st in fact.ranges)
        details.append("signed range" if fact.signed else "unsigned range")
    elif kind == KIND_STACK:
        offset = fact.value if is_int(fact.value) else None
        where = f" (stack {_number(offset, True)})" if offset is not None else ""
        value_text = f"address of local {escape_text(fact.label, _MAX_NAME) or 'variable'}{where}"
    elif kind == KIND_CALL:
        value_text = f"return value of {escape_text(fact.label, _MAX_NAME) or 'an unknown function'}"
    elif kind == KIND_GLOBAL:
        initial = format_hex(fact.value, fact.size) if is_int(fact.value) else "unknown"
        value_text = f"global {escape_text(fact.label, _MAX_NAME) or 'data'} (initial {initial})"
    else:
        value_text = escape_text(fact.reason, MAX_TEXT) or "not traced"
    if fact.note:
        details.append(escape_text(fact.note, MAX_TEXT))
    if fact.truncated:
        details.append("analysis data incomplete")
    return value_text, "; ".join(details)
