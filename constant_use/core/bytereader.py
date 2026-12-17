"""A bounds-checked reader over a ``memoryview``.

Every read checks that the requested length is a non-negative ``int`` (not a
``bool``) that fits in what is left, and raises :class:`~.errors.ParseError`
otherwise; no read can raise ``IndexError`` or ``struct.error``.  The data is
never copied until a read returns bytes.
"""

from __future__ import annotations

from typing import Union

from .errors import ParseError

__all__ = ("ByteReader", "read_uint")

Buffer = Union[bytes, bytearray, memoryview]


def _length(n: object) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise ParseError(f"a length must be an int, not {type(n).__name__}")
    if n < 0:
        raise ParseError(f"negative length {n}")
    return n


class ByteReader:
    """Sequential reads from ``data`` starting at ``offset``."""

    __slots__ = ("_view", "_offset")

    def __init__(self, data: Buffer, offset: int = 0) -> None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("ByteReader needs bytes, bytearray or memoryview")
        view = memoryview(data)
        if view.ndim != 1 or view.itemsize != 1 or not view.c_contiguous:
            view = memoryview(view.tobytes())
        self._view = view
        offset = _length(offset)
        if offset > len(view):
            raise ParseError(f"offset {offset} is past the end ({len(view)} bytes)")
        self._offset = offset

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def remaining(self) -> int:
        return len(self._view) - self._offset

    @property
    def at_end(self) -> bool:
        return self._offset >= len(self._view)

    def _take(self, n: object) -> memoryview:
        count = _length(n)
        if count > self.remaining:
            raise ParseError(f"read of {count} bytes at offset {self._offset}: only {self.remaining} left")
        start = self._offset
        self._offset = start + count
        return self._view[start:start + count]

    def read(self, n: int) -> bytes:
        return bytes(self._take(n))

    def skip(self, n: int) -> None:
        self._take(n)

    def peek(self, n: int = 1) -> bytes:
        count = _length(n)
        if count > self.remaining:
            raise ParseError(f"peek of {count} bytes at offset {self._offset}: only {self.remaining} left")
        return bytes(self._view[self._offset:self._offset + count])

    def uint(self, size: int, big_endian: bool = False) -> int:
        """An unsigned integer of ``size`` bytes (1 to 8)."""
        count = _length(size)
        if not 1 <= count <= 8:
            raise ParseError(f"unsupported integer size {count}")
        return int.from_bytes(self._take(count), "big" if big_endian else "little")

    def u8(self) -> int:
        return self.uint(1)

    def u16le(self) -> int:
        return self.uint(2)

    def u16be(self) -> int:
        return self.uint(2, True)

    def u32(self) -> int:
        return self.uint(4)

    def u32be(self) -> int:
        return self.uint(4, True)

    def u64(self) -> int:
        return self.uint(8)

    def u64be(self) -> int:
        return self.uint(8, True)


def read_uint(data: Buffer, size: int, big_endian: bool = False) -> int:
    """The unsigned integer of ``size`` bytes at the start of ``data`` (ParseError when it is too short)."""
    return ByteReader(data).uint(size, big_endian)
