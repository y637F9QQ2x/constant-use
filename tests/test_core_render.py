"""Rendering values: hex, signed, characters, enumeration members, escaping and fact descriptions."""

from __future__ import annotations

import pytest

from constant_use.core.model import Fact
from constant_use.core.render import (PSEUDO_HANDLES, ValueContext, describe_fact, enum_table, enum_text, escape_text,
                                      format_char, format_hex, format_range, format_signed, format_values,
                                      pseudo_handle_text)

ACCESS = (("GENERIC_READ", 0x80000000), ("GENERIC_WRITE", 0x40000000), ("GENERIC_EXECUTE", 0x20000000),
          ("GENERIC_ALL", 0x10000000), ("DELETE", 0x10000), ("NONE", 0))


def test_hex_signed_and_char():
    assert format_hex(-1, 4) == "0xffffffff" and format_hex(0, 1) == "0x0"
    assert format_signed(0xFFFFFFFF, 4) == "-1" and format_signed(5, 4) is None
    assert format_signed(0x80, 1) == "-128" and format_signed(0x80, 4) is None
    assert format_char(0x41, 1) == "'A'" and format_char(0x41, 4) is None
    assert format_char(0x1F, 1) is None and format_char(0x7F, 1) is None
    assert format_char(0xE9, 2) == "'\u00e9'" and format_char(0xD800, 2) is None and format_char(0x200E, 2) is None
    assert format_char("A", 1) is None


def test_enum_exact_and_flags():
    assert enum_text(0x80000000, ACCESS, 4) == "GENERIC_READ"
    assert enum_text(0xC0000000, ACCESS, 4) == "GENERIC_WRITE | GENERIC_READ"
    assert enum_text(0, ACCESS, 4) == "NONE"
    assert enum_text(0, ACCESS[:-1], 4) is None
    assert enum_text(0x80000001, ACCESS, 4) is None  # bit 0 is not covered
    assert enum_text(0x10010000, ACCESS, 4) == "DELETE | GENERIC_ALL"
    assert enum_text(-1, (("ALL", 0xFFFFFFFF),), 4) == "ALL"
    assert enum_text("1", ACCESS) is None


def test_enum_prefers_disjoint_multi_bit_members():
    members = (("READ_WRITE", 0x3), ("READ", 0x1), ("WRITE", 0x2), ("EXEC", 0x4))
    assert enum_text(0x7, members) == "READ_WRITE | EXEC"


def test_enum_ignores_malformed_members_and_escapes_names():
    members = (("A\x00B", 1), ("ok", 2), ("bad", "3"), ("\u202eevil", 4), [5], None)
    assert enum_text(1, members) == "A\\x00B" and enum_text(4, members) == "evil"
    assert enum_text(3, members) == "A\\x00B | ok"
    assert enum_text(1, ()) is None and enum_text(1, None) is None
    huge = tuple((f"M{i}", 1 << (i % 64)) for i in range(5000))
    assert enum_text(1 << 63, huge) == "M63"


def test_escape_text():
    assert escape_text("a\nb\x1b\u0085c") == "a\\x0ab\\x1b\\x85c"
    assert escape_text("x\u202ey\u200bz\ufeff") == "xyz"
    assert escape_text("a\u2028b\ud800c") == "a\\u2028b\\ud800c"
    assert escape_text("\U000F0000") == "\\U000f0000"
    assert escape_text("x" * 300, 10) == "xxxxxxx..."
    assert escape_text("x" * 5000, 300).endswith("...") and len(escape_text("x" * 5000, 300)) == 300
    assert escape_text(5) == "" and escape_text("abc", "x") == "abc" and escape_text("abcdef", 1) == "a..."


def test_ranges_and_values():
    assert format_range(0, 255, 1) == "0x0 to 0xff step 0x1"
    assert format_range(-128, 127, 0, True) == "-0x80 to 0x7f step 0x1"
    assert format_values(range(100), 4, 3) == "{0x0, 0x1, 0x2} and 97 more"
    assert format_values((1,), 4, 3) == "{0x1}"


def test_describe_constants_with_context():
    context = ValueContext(symbol="g_name", string="C:\\\\x", string_kind="utf-16le", enum="GENERIC_READ",
                           note="writable")
    value, detail = describe_fact(Fact("constant", value=0x80000000, size=4, note="read-only data at 0x1"),
                                  {0x80000000: context})
    assert value == "0x80000000"
    assert detail == ('signed -2147483648; GENERIC_READ; L"C:\\\\x" (writable); symbol g_name; '
                      'read-only data at 0x1')
    value, detail = describe_fact(Fact("constant", value=0x41, size=1))
    assert (value, detail) == ("0x41", "'A'")
    value, detail = describe_fact(Fact("constant", value=-8 & 0xFFFFFFFFFFFFFFFF, size=8, pointer=True),
                                  {(-8) & 0xFFFFFFFFFFFFFFFF: ValueContext(string="s", string_kind="ascii")})
    assert detail == '"s"'


def test_describe_every_kind():
    contexts = {0: ValueContext(enum="FALSE"), 1: ValueContext(enum="TRUE")}
    assert describe_fact(Fact("set", values=(0, 1), size=4), contexts) == ("{0x0, 0x1}", "FALSE, TRUE; one of 2 values")
    assert describe_fact(Fact("set", values=tuple(range(10000))), None, 64)[0].endswith("and 9936 more}") is False
    assert describe_fact(Fact("set", values=tuple(range(10000))), None, 64)[0].endswith("and 9936 more")
    assert describe_fact(Fact("not-in-set", values=(0,)), None) == ("not {0x0}", "")
    assert describe_fact(Fact("range", ranges=((0, 0xFF, 1),)), None) == ("0x0 to 0xff step 0x1", "unsigned range")
    assert describe_fact(Fact("range", ranges=((-5, 5, 1), (10, 20, 2)), signed=True), None) == \
        ("-0x5 to 0x5 step 0x1, 0xa to 0x14 step 0x2", "signed range")
    assert describe_fact(Fact("stack-address", value=-0x28, label="var_28"), None) == \
        ("address of local var_28 (stack -0x28)", "")
    assert describe_fact(Fact("stack-address", label=""), None) == ("address of local variable", "")
    assert describe_fact(Fact("call-result", label="foo"), None) == ("return value of foo", "")
    assert describe_fact(Fact("call-result"), None) == ("return value of an unknown function", "")
    assert describe_fact(Fact("global", value=0x10, size=4, label="g", note="may change at run time"), None) == \
        ("global g (initial 0x10)", "may change at run time")
    assert describe_fact(Fact("global"), None) == ("global data (initial unknown)", "")
    assert describe_fact(Fact("untraced", reason="aliased variable (memory)", truncated=True), None) == \
        ("aliased variable (memory)", "analysis data incomplete")
    assert describe_fact(Fact("untraced"), None) == ("not traced", "")
    assert describe_fact(Fact("constant"), None) == ("not traced", "")  # a constant without a value
    assert describe_fact(Fact("set", values=(1,)), None, 0)[0] == "{0x1}"


@pytest.mark.parametrize("text", ["|", "`", "<script>", "\x00", "\u202e"])
def test_descriptions_are_single_lines(text):
    value, detail = describe_fact(Fact("untraced", reason=f"why {text}\nnext"), None)
    assert "\n" not in value and "\u202e" not in value


def test_set_texts_fit_their_budget_and_keep_the_true_count():
    members = tuple((1 << 63) + i for i in range(4096))
    text = format_values(members, 8, 4096, 0, 256)
    assert len(text) <= 256 and text.endswith(f"and {4096 - text.count(',') - 1} more")
    assert format_values((1, 2), 4, 64, total=10) == "{0x1, 0x2} and 8 more"
    assert format_values((1, 2), 4, 64, total="x") == "{0x1, 0x2}"
    value, detail = describe_fact(Fact("set", values=members, size=8, total=70000), None, 4096, 256)
    assert len(value) <= 256 and value.endswith(" more") and "one of 70000 values" in detail
    value, _detail = describe_fact(Fact("not-in-set", values=members, size=8), None, 4096, 120)
    assert value.startswith("not {0x8000000000000000") and len(value) <= 120
    contexts = {1: ValueContext(enum="ONE"), 2: ValueContext(enum="TWO")}
    assert describe_fact(Fact("set", values=(1, 2), size=4, total=3), contexts)[1] == "ONE, TWO; one of 3 values"
    assert describe_fact(Fact("set", values=(1, 2), size=4), contexts, 64, "wide")[0] == "{0x1, 0x2}"


def test_enum_tables_give_the_same_answers_as_member_lists():
    table = enum_table(ACCESS, 4)
    for value in (0x80000000, 0xC0000000, 0, 0x80000001, 0x10010000, 0x30000000, 0xFFFFFFFF, 1 << 40):
        assert enum_text(value, table) == enum_text(value, ACCESS, 4), hex(value)
    duplicate = enum_table((("FIRST", 1), ("SECOND", 1)), 4)
    assert enum_text(1, duplicate) == "FIRST" and enum_table(None).flags == ()
    wide = enum_table((("ALL", 0xFFFFFFFF),), 4)
    assert enum_text(-1, wide) == "ALL"


def test_pseudo_handle_text():
    assert pseudo_handle_text("HKEY", 0xFFFFFFFF80000000) == "HKEY_CLASSES_ROOT"
    assert pseudo_handle_text(" HKEY ", 0x80000003, 4) == "HKEY_USERS"
    assert pseudo_handle_text("HKEY", 0x80000003, 8) is None  # zero-extended: not the sign-extended key
    assert pseudo_handle_text("HKEY", 0xFFFFFFFF80000008) is None
    assert pseudo_handle_text("HANDLE", -1 & 0xFFFFFFFFFFFFFFFF) == "INVALID_HANDLE_VALUE / current process"
    assert pseudo_handle_text("HANDLE", 0xFFFFFFFE, 4) == "current thread"
    assert pseudo_handle_text("HANDLE", 0) is None
    assert pseudo_handle_text("HANDLE", -4 & 0xFFFFFFFFFFFFFFFF) == "current process token"
    assert pseudo_handle_text("HANDLE", 0xFFFFFFFB, 4) == "current thread token"
    assert pseudo_handle_text("HANDLE", -6 & 0xFFFFFFFFFFFFFFFF) == "current thread effective token"
    assert pseudo_handle_text("HANDLE", -3 & 0xFFFFFFFFFFFFFFFF) is None
    assert pseudo_handle_text("hkey", 0xFFFFFFFF80000000) is None
    assert pseudo_handle_text(None, 0xFFFFFFFF80000000) is None
    assert pseudo_handle_text("HKEY", "0x80000000") is None
    assert len(PSEUDO_HANDLES["HKEY"]) == 8 and len(PSEUDO_HANDLES["HANDLE"]) == 5
    with pytest.raises(TypeError):
        PSEUDO_HANDLES["X"] = ()  # type: ignore[index]
