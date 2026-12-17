"""Integer semantics: masks, sign, extensions, sets and ranges."""

from __future__ import annotations

import pytest

from constant_use.core.values import (apply_transform, apply_transforms, int_from_bytes, is_int, mask, norm,
                                      range_count, size_or, summarize_set, to_signed, transform_ranges,
                                      transform_set)


def test_masks_and_sizes():
    assert mask(1) == 0xFF and mask(4) == 0xFFFFFFFF and mask(8) == 2 ** 64 - 1
    assert mask(0) == 2 ** 64 - 1 and mask(16) == 2 ** 64 - 1 and mask(True) == 2 ** 64 - 1
    assert mask(0, 4) == 0xFFFFFFFF and mask(None, 99) == 2 ** 64 - 1
    assert size_or(3) == 3 and size_or("4", 2) == 2


def test_norm_rejects_and_masks():
    assert norm(-1, 4) == 0xFFFFFFFF and norm(2 ** 200 + 5, 8) == 5 and norm(7, 0) == 7
    assert norm(True) is None and norm("7") is None and norm(1.0) is None
    assert is_int(3) and not is_int(False)


@pytest.mark.parametrize("value, size, signed", [
    (0x7F, 1, 0x7F), (0x80, 1, -0x80), (0xFF, 1, -1), (0xFFFFFFFF, 4, -1), (0x80000000, 4, -2 ** 31),
    (2 ** 63, 8, -2 ** 63), (0x1FF, 1, -1), (0, 2, 0),
])
def test_to_signed(value, size, signed):
    assert to_signed(value, size) == signed


def test_extensions_and_truncation():
    assert apply_transform(0x80, ("sx", 1, 4)) == 0xFFFFFF80
    assert apply_transform(0x80, ("zx", 1, 4)) == 0x80
    assert apply_transform(0x1FF, ("zx", 1, 8)) == 0xFF
    assert apply_transform(0x12345678, ("trunc", 4, 2)) == 0x5678
    assert apply_transform(0x7F, ("sx", 1, 8)) == 0x7F
    assert apply_transform(-1, ("", 8, 4)) == 0xFFFFFFFF
    # zx.q(sx.d(al)): the use first, the definition last
    assert apply_transforms(0x80, (("zx", 4, 8), ("sx", 1, 4))) == 0xFFFFFF80
    assert apply_transforms(0x80, ()) == 0x80


def test_sets_and_ranges_under_transforms():
    assert transform_set((0x7F, 0x80, 0x180), (("sx", 1, 2),)) == (0x7F, 0xFF80)
    assert transform_set((), (("zx", 1, 2),)) == ()
    ranges = ((0, 10, 1),)
    assert transform_ranges(ranges, False, ()) == (ranges, False, "")
    assert transform_ranges(ranges, False, (("zx", 1, 4),)) == (ranges, False, "")
    assert transform_ranges(((-5, 5, 1),), True, (("zx", 1, 4),))[2] == "range before zero extension"
    assert transform_ranges(ranges, False, (("sx", 1, 4),))[2] == "range before sign extension"
    assert transform_ranges(ranges, False, (("trunc", 4, 1),))[2] == "range before truncation"
    assert transform_ranges(ranges, False, (("zx", 2, 4), ("trunc", 4, 2)))[2] == "range before truncation"
    assert len(transform_ranges(tuple((i, i, 1) for i in range(100)), False, ())[0]) == 64


@pytest.mark.parametrize("start, end, step, count", [
    (0, 255, 1, 256), (0, 254, 2, 128), (5, 5, 1, 1), (6, 5, 1, 0), (0, 10, 0, 11), (0, 10, -5, 3),
    (-2 ** 63, 2 ** 63 - 1, 1, 2 ** 64), (0, 2 ** 64 - 1, 2 ** 32, 2 ** 32), ("0", 5, 1, 0), (0, 5, True, 0),
])
def test_range_count_is_arithmetic(start, end, step, count):
    assert range_count(start, end, step) == count


def test_summarize_set():
    assert summarize_set(range(10000), 64) == (tuple(range(64)), 9936)
    assert summarize_set([3, 1, 3], 10) == ((1, 3), 0)
    assert summarize_set([1, 2], -1) == ((), 2)


def test_int_from_bytes():
    assert int_from_bytes(b"\x10\x00\x00\x00", 4) == 0x10
    assert int_from_bytes(b"\x00\x10", 2, True) == 0x10
    assert int_from_bytes(b"\x00", 4) is None and int_from_bytes(None, 4) is None
    assert int_from_bytes(b"\x00" * 16, 16) is None
