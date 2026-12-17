"""Decode a short string from the bytes at a pointer (ASCII, UTF-8 or UTF-16LE).

The input is capped at :data:`MAX_INPUT` bytes and read through
:class:`~.bytereader.ByteReader`.  :func:`decode_string` returns None for
anything that does not look like text and never raises on arbitrary bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .bytereader import ByteReader
from .errors import ParseError
from .model import MAX_DECODED_CHARS
from .values import is_int

__all__ = ("MAX_INPUT", "MIN_UNTERMINATED", "DecodedString", "decode_string", "printable")

MAX_INPUT = 4096
MIN_UNTERMINATED = 4
"""Characters a string needs when no terminator follows it within the bytes read."""
_WHITESPACE = "\t\r\n"


@dataclass(frozen=True, slots=True)
class DecodedString:
    kind: str
    text: str
    terminated: bool
    byte_length: int


def printable(char: str) -> bool:
    return char in _WHITESPACE or char.isprintable()


def _printable_ascii(byte: int) -> bool:
    return 0x20 <= byte < 0x7F or byte in (0x09, 0x0A, 0x0D)


def _utf16(buf: bytes, max_chars: int) -> Optional[Tuple[str, bool, int]]:
    reader = ByteReader(buf)
    chars: List[str] = []
    terminated = False
    while len(chars) < max_chars and reader.remaining >= 2:
        unit = reader.u16le()
        if unit == 0:
            terminated = True
            break
        if 0xD800 <= unit <= 0xDBFF:
            if reader.remaining < 2:
                return None
            low = reader.u16le()
            if not 0xDC00 <= low <= 0xDFFF:
                return None
            char = chr(0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00))
        elif 0xDC00 <= unit <= 0xDFFF:
            return None
        else:
            char = chr(unit)
        if not printable(char):
            return None
        chars.append(char)
    length = reader.offset - (2 if terminated else 0)
    return "".join(chars), terminated, length


def _utf8(buf: bytes, max_chars: int) -> Optional[Tuple[str, bool, int]]:
    reader = ByteReader(buf)
    nul = buf.find(b"\0")
    terminated = nul >= 0
    raw = reader.read(nul if terminated else reader.remaining)
    budget = max_chars * 4
    if len(raw) > budget:
        raw = raw[:budget]
        terminated = False
    text = None
    # without a terminator the bytes may end inside a character: drop up to 3 bytes of it
    for cut in ((0,) if terminated else (0, 1, 2, 3)):
        if cut and cut >= len(raw):
            break
        try:
            text = raw[:len(raw) - cut].decode("utf-8", "strict")
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        return None
    if len(text) > max_chars:
        text = text[:max_chars]
        terminated = False
    if not all(printable(char) for char in text):
        return None
    return text, terminated, len(text.encode("utf-8"))


def decode_string(data: object, max_chars: int = MAX_DECODED_CHARS, min_chars: int = 1) -> Optional[DecodedString]:
    """The string at the start of ``data``, or None.

    UTF-16LE is tried when the second byte is zero and the first is printable
    ASCII; then UTF-8 (``ascii`` when every byte is below 0x80).  Every
    character must be printable (or a tab or line break), lone surrogates are
    rejected, and a string without a terminator needs at least
    :data:`MIN_UNTERMINATED` characters.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return None
    limit = max_chars if is_int(max_chars) and 1 <= max_chars <= MAX_INPUT else MAX_DECODED_CHARS
    least = min_chars if is_int(min_chars) and 1 <= min_chars <= limit else 1
    try:
        reader = ByteReader(data)
        buf = reader.read(min(reader.remaining, MAX_INPUT))
        if len(buf) >= 2 and buf[1] == 0 and _printable_ascii(buf[0]):
            found = _utf16(buf, limit)
            if found is not None and _long_enough(found, least):
                text, terminated, length = found
                return DecodedString("utf-16le", text, terminated, length)
        found = _utf8(buf, limit)
    except ParseError:
        return None
    if found is None or not _long_enough(found, least):
        return None
    text, terminated, length = found
    kind = "ascii" if text.isascii() else "utf-8"
    return DecodedString(kind, text, terminated, length)


def _long_enough(found: Tuple[str, bool, int], least: int) -> bool:
    text, terminated, _length = found
    return len(text) >= (least if terminated else max(least, MIN_UNTERMINATED))
