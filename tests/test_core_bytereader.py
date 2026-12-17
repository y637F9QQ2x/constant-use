"""The bounds-checked reader."""

from __future__ import annotations

import array

import pytest

from constant_use.core.bytereader import ByteReader, read_uint
from constant_use.core.errors import ParseError


def test_readers_at_the_boundaries():
    data = bytes(range(1, 17))
    reader = ByteReader(data)
    assert reader.u8() == 1 and reader.u16le() == 0x0302 and reader.u16be() == 0x0405
    assert reader.u32() == 0x09080706 and reader.offset == 9 and reader.remaining == 7
    assert reader.peek(2) == b"\x0a\x0b" and reader.offset == 9
    assert ByteReader(data, 8).u64() == int.from_bytes(data[8:], "little")
    assert ByteReader(data, 8).u64be() == int.from_bytes(data[8:], "big")
    assert ByteReader(data, 12).u32be() == 0x0D0E0F10
    reader = ByteReader(data, 14)
    reader.skip(2)
    assert reader.at_end and reader.remaining == 0 and reader.read(0) == b""
    with pytest.raises(ParseError):
        reader.u8()


@pytest.mark.parametrize("bad", [-1, True, 1.0, "2", None, 2 ** 70])
def test_bad_lengths_raise_parse_error(bad):
    reader = ByteReader(b"abcd")
    with pytest.raises(ParseError):
        reader.read(bad)
    with pytest.raises(ParseError):
        reader.peek(bad)
    with pytest.raises(ParseError):
        reader.skip(bad)
    assert reader.offset == 0


def test_a_failed_read_does_not_move():
    reader = ByteReader(b"abc", 1)
    with pytest.raises(ParseError):
        reader.u32()
    assert reader.offset == 1 and reader.read(2) == b"bc"


@pytest.mark.parametrize("size", [0, 9, -1, True])
def test_unsupported_integer_sizes(size):
    with pytest.raises(ParseError):
        ByteReader(bytes(16)).uint(size)


def test_offsets_are_checked():
    with pytest.raises(ParseError):
        ByteReader(b"ab", 3)
    with pytest.raises(ParseError):
        ByteReader(b"ab", -1)
    assert ByteReader(b"ab", 2).at_end


def test_memoryview_input_is_not_copied_until_read():
    backing = bytearray(b"\x01\x02\x03\x04")
    reader = ByteReader(memoryview(backing))
    backing[0] = 0x7F
    assert reader.u8() == 0x7F


def test_non_byte_views_and_wrong_types():
    words = array.array("H", [0x0201, 0x0403])
    assert ByteReader(memoryview(words)).read(4) == words.tobytes()
    assert ByteReader(memoryview(b"abcdef")[::2]).read(3) == b"ace"
    with pytest.raises(TypeError):
        ByteReader("text")


def test_read_uint():
    assert read_uint(b"\x01\x02", 2) == 0x0201 and read_uint(b"\x01\x02", 2, True) == 0x0102
    with pytest.raises(ParseError):
        read_uint(b"\x01", 2)
