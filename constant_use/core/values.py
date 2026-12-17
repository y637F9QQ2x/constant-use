"""Integer semantics: masks, sign, zero/sign extension, truncation, sets and ranges.

Sizes are in bytes (1 to 8; anything else falls back to a default size).  No
function here loops over the members of a range or the bits of a value, so
the cost never depends on how large a value is.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

from .bytereader import read_uint
from .errors import ParseError
from .model import MAX_RANGES, Transform

__all__ = ("apply_transform", "apply_transforms", "in_ranges", "int_from_bytes", "is_int", "mask", "norm",
           "range_count", "size_or", "summarize_set", "to_signed", "transform_excluded", "transform_ranges",
           "transform_set")

Range = Tuple[int, int, int]


def is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def size_or(size: object, default_size: int = 8) -> int:
    """``size`` when it is 1 to 8 bytes, else ``default_size`` (else 8)."""
    if is_int(size) and 1 <= size <= 8:  # type: ignore[operator]
        return int(size)  # type: ignore[arg-type]
    if is_int(default_size) and 1 <= default_size <= 8:
        return int(default_size)
    return 8


def mask(size: object, default_size: int = 8) -> int:
    return (1 << (8 * size_or(size, default_size))) - 1


def norm(value: object, size: object = 8, default_size: int = 8) -> Optional[int]:
    """``value`` masked to ``size`` bytes; None for anything that is not an int (or is a bool)."""
    if not is_int(value):
        return None
    return int(value) & mask(size, default_size)  # type: ignore[arg-type]


def to_signed(value: int, size: object, default_size: int = 8) -> int:
    width = 8 * size_or(size, default_size)
    value &= (1 << width) - 1
    return value - (1 << width) if value >> (width - 1) else value


def apply_transform(value: int, transform: Transform) -> int:
    kind, from_size, to_size = transform
    if kind == "sx":
        return to_signed(value, from_size) & mask(to_size)
    if kind == "zx":
        return value & mask(from_size) & mask(to_size)
    return value & mask(to_size)


def apply_transforms(value: int, transforms: Sequence[Transform]) -> int:
    """``value`` as it is seen at the use: ``transforms`` run from the use (first) to the definition (last)."""
    for transform in reversed(transforms):
        value = apply_transform(value, transform)
    return value


def transform_set(values: Iterable[int], transforms: Sequence[Transform]) -> Tuple[int, ...]:
    return tuple(sorted({apply_transforms(v, transforms) for v in values}))


def transform_excluded(values: Iterable[int], transforms: Sequence[Transform]) -> Optional[Tuple[int, ...]]:
    """The values a not-in-set excludes, as they are seen after ``transforms``.

    Zero and sign extension keep every exclusion that fits the narrower size
    (a value that does not fit can never occur there, so it excludes
    nothing).  A truncation, or any conversion to a smaller size, maps
    several values onto one, so the exclusion no longer holds: None.
    """
    current = set(values)
    for kind, from_size, to_size in reversed(tuple(transforms)):
        if kind not in ("zx", "sx") or size_or(to_size) < size_or(from_size):
            return None
        narrow = mask(from_size)
        current = {apply_transform(v, (kind, from_size, to_size)) for v in current if 0 <= v <= narrow}
    return tuple(sorted(current))


def transform_ranges(ranges: Sequence[Range], signed: bool,
                     transforms: Sequence[Transform]) -> Tuple[Tuple[Range, ...], bool, str]:
    """``(ranges, signed, note)`` at the use.

    Ranges are kept exactly under zero extension of non-negative bounds (the
    note is then empty).  Under any other conversion they are kept as they
    were before it, and the note names the conversion: ``range before
    truncation``, ``range before sign extension`` or ``range before zero
    extension``.
    """
    kept = tuple(ranges[:MAX_RANGES])
    if not transforms:
        return kept, signed, ""
    kinds = {kind for kind, _from, _to in transforms}
    if kinds <= {"zx"} and not any(start < 0 for start, _e, _s in kept):
        return kept, signed, ""
    if kinds - {"zx", "sx"}:
        what = "truncation"
    elif "sx" in kinds:
        what = "sign extension"
    else:
        what = "zero extension"
    return kept, signed, f"range before {what}"


def in_ranges(value: int, ranges: Sequence[Range], signed: bool, size: object) -> bool:
    """Whether ``value`` (``size`` bytes) lies within the bounds of one of ``ranges``."""
    number = to_signed(value, size) if signed else value & mask(size)
    return any(start <= number <= end for start, end, _step in ranges)


def range_count(start: object, end: object, step: object) -> int:
    """How many values ``start, start + step, ..., end`` (inclusive) holds; 0 when it is empty or malformed."""
    if not (is_int(start) and is_int(end) and is_int(step)):
        return 0
    span = int(end) - int(start)  # type: ignore[arg-type]
    if span < 0:
        return 0
    stride = abs(int(step)) or 1  # type: ignore[arg-type]
    return span // stride + 1


def summarize_set(values: Iterable[int], max_shown: int) -> Tuple[Tuple[int, ...], int]:
    """``(the first max_shown members in order, how many more there are)``."""
    ordered = sorted(set(values))
    shown = max(0, max_shown)
    return tuple(ordered[:shown]), max(0, len(ordered) - shown)


def int_from_bytes(data: object, size: int, big_endian: bool = False) -> Optional[int]:
    """The unsigned integer at the start of ``data``, or None when ``data`` is too short or not bytes."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return None
    try:
        return read_uint(data, size, big_endian)
    except ParseError:
        return None
