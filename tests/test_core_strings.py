"""Decoding a short string at a pointer."""

from __future__ import annotations

import pytest

from constant_use.core.strings import MAX_INPUT, DecodedString, decode_string, printable


def test_ascii_terminated():
    assert decode_string(b"hello\x00junk") == DecodedString("ascii", "hello", True, 5)


def test_utf8_terminated():
    text = "caf\u00e9 \u3042"
    found = decode_string(text.encode("utf-8") + b"\x00")
    assert found == DecodedString("utf-8", text, True, len(text.encode("utf-8")))


def test_utf16le_terminated():
    found = decode_string("\\\\.\\MountPointManager".encode("utf-16-le") + b"\x00\x00rest")
    assert found is not None and found.kind == "utf-16le" and found.text == "\\\\.\\MountPointManager"
    assert found.terminated and found.byte_length == 2 * len(found.text)


def test_utf16_surrogate_pairs_are_joined():
    text = "a\U0001F600b"
    found = decode_string(text.encode("utf-16-le") + b"\x00\x00")
    assert found is not None and found.text == text


@pytest.mark.parametrize("data", [
    b"a\x00\x00\xd8b\x00\x00\x00",  # lone high surrogate
    b"a\x00\x00\xdcb\x00\x00\x00",  # lone low surrogate
    b"a\x00\x00\xd8\x41\x00\x00\x00",  # high surrogate followed by a non-surrogate
    b"a\x00\x00\xd8",  # high surrogate at the end
])
def test_lone_surrogates_are_rejected_as_utf16(data):
    found = decode_string(data)
    assert found is None or found.kind != "utf-16le"


def test_unterminated_needs_four_characters():
    assert decode_string(b"abc") is None
    assert decode_string(b"abcd") == DecodedString("ascii", "abcd", False, 4)
    assert decode_string("abc".encode("utf-16-le")) is None or decode_string("abc".encode("utf-16-le")).kind == "ascii"
    found = decode_string("abcd".encode("utf-16-le"))
    assert found == DecodedString("utf-16le", "abcd", False, 8)


def test_minimum_length():
    assert decode_string(b"\x00") is None
    assert decode_string(b"a\x00", min_chars=2) is None
    assert decode_string(b"ab\x00", min_chars=2).text == "ab"
    assert decode_string(b"ab\x00", min_chars=0).text == "ab"  # out of range: the default (1) applies


@pytest.mark.parametrize("data", [b"ab\x01cd\x00", b"\xff\xfe\x00", b"abc\x80def\x00", b"\x1b[31mred\x00",
                                  "a\u202eb".encode("utf-8") + b"\x00"])
def test_non_printable_text_is_rejected(data):
    assert decode_string(data) is None


def test_whitespace_is_allowed():
    assert decode_string(b"a\tb\r\nc\x00").text == "a\tb\r\nc"


def test_a_cut_multibyte_character_at_the_end():
    data = "abcd\u3042".encode("utf-8")[:-1]
    assert decode_string(data) == DecodedString("ascii", "abcd", False, 4)
    assert decode_string(b"\xe3\x81") is None


def test_max_chars_and_the_input_cap():
    found = decode_string(b"x" * 10000)
    assert found.text == "x" * 200 and not found.terminated
    assert decode_string(b"x" * 300 + b"\x00", max_chars=50).text == "x" * 50
    assert decode_string(b"x" * 300 + b"\x00", max_chars=0).text == "x" * 200  # invalid: the default
    found = decode_string(b"y" * (MAX_INPUT + 10) + b"\x00", max_chars=MAX_INPUT)
    assert len(found.text) == MAX_INPUT and not found.terminated
    found = decode_string(("z" * 300).encode("utf-16-le"), max_chars=10)
    assert found.text == "z" * 10 and not found.terminated


def test_inputs_of_other_types_and_views():
    assert decode_string("text") is None and decode_string(None) is None
    assert decode_string(memoryview(b"view\x00")).text == "view"
    assert decode_string(bytearray(b"array\x00")).text == "array"


def test_truncated_utf16_buffers():
    # too short for UTF-16 without a terminator: read as the one-character ASCII string it also is
    assert decode_string(b"a\x00b") == DecodedString("ascii", "a", True, 1)
    assert decode_string(b"a\x00b\x00c\x00d\x00e").text == "abcd"


def test_printable():
    assert printable("a") and printable("\n") and not printable("\x00") and not printable("\u200e")
