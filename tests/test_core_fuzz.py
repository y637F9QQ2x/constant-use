"""Seeded fuzzing of every parser and renderer (at least 2000 mutations each).

With CONSTANT_USE_PERF set, each test also checks a CPU-time bound of 30
seconds, which only catches an algorithmic regression (a hang or a loop
proportional to a value); there is no wall-clock assertion.
"""

from __future__ import annotations

import csv
import io
import json
import os
import random
import time
from collections import Counter

import pytest

from constant_use.core.annotate import comment_lines, merge_comment, strip_comment, tag_data
from constant_use.core.bytereader import ByteReader, read_uint
from constant_use.core.errors import ParseError
from constant_use.core.export import CSV_COLUMNS, to_csv, to_json
from constant_use.core.model import KINDS, MAX_TAG_DATA, Fact, Hop, Limits, ParamInfo, Row, Target, TraceResult
from constant_use.core.render import ValueContext, describe_fact, enum_text, escape_text
from constant_use.core.report import markdown_report, plaintext_report
from constant_use.core.strings import DecodedString, decode_string
from constant_use.core.trace import trace_parameter, trace_value
from constant_use.core.values import int_from_bytes
from oracles import random_oracle, random_wrapper_graph, shuffled
from reference import reference_keys, row_key

ROUNDS = 2000
CPU_SECONDS = 30.0
SEEDS = (b"C:\\Windows\\System32\\kernel32.dll\x00", "\\\\.\\MountPointManager".encode("utf-16-le") + b"\x00\x00",
         "caf\u00e9 \u3042\u3044".encode("utf-8") + b"\x00", b"GET / HTTP/1.1\r\n\x00", b"abcd",
         "x\U0001F600y\U00010348z".encode("utf-16-le") + b"\x00\x00")  # UTF-16 surrogate pairs


class CpuBudget:
    def __enter__(self) -> "CpuBudget":
        self.start = time.process_time()
        return self

    def __exit__(self, *exc) -> None:
        spent = time.process_time() - self.start
        if os.environ.get("CONSTANT_USE_PERF"):
            assert spent < CPU_SECONDS


def mutate(rng: random.Random, seed: bytes) -> bytes:
    data = bytearray(seed)
    choice = rng.random()
    if choice < 0.4 and data:
        for _ in range(rng.randint(1, 8)):
            position = rng.randrange(len(data))
            data[position] ^= 1 << rng.randrange(8)
    elif choice < 0.6:
        data = data[:rng.randint(0, len(data))]
    elif choice < 0.75:
        data = bytearray(rng.getrandbits(8) for _ in range(rng.randint(0, 64)))
    elif choice < 0.85:
        data = data * rng.randint(50, 3000)  # inflated: far more than the 4096-byte input cap
    else:
        data[rng.randint(0, len(data)):rng.randint(0, len(data))] = bytes(rng.getrandbits(8)
                                                                         for _ in range(rng.randint(1, 16)))
    return bytes(data)


def test_fuzz_decode_string():
    rng = random.Random(0xC0DE)
    with CpuBudget():
        for _ in range(ROUNDS):
            data = mutate(rng, rng.choice(SEEDS))
            found = decode_string(data, rng.choice((200, 1, 50, 4096, 0, -3)), rng.choice((1, 2, 4, 0)))
            assert found is None or isinstance(found, DecodedString)
            if found is not None:
                assert len(found.text) <= 4096 and found.kind in ("ascii", "utf-8", "utf-16le")
                assert all(c in "\t\r\n" or c.isprintable() for c in found.text)
            default = decode_string(data)
            assert default is None or len(default.text) <= 200


def test_the_surrogate_pair_seed_decodes_and_its_mutations_stay_safe():
    found = decode_string(SEEDS[-1])
    assert found is not None and found.kind == "utf-16le" and found.text == "x\U0001F600y\U00010348z"
    rng = random.Random(0xD83D)
    with CpuBudget():
        for _ in range(ROUNDS):
            data = bytearray(SEEDS[-1])
            data[rng.choice((2, 3, 4, 5, 8, 9, 10, 11))] = rng.getrandbits(8)  # inside the two surrogate pairs
            if rng.random() < 0.3:
                del data[rng.randint(2, len(data)):]
            found = decode_string(bytes(data))
            assert found is None or all(c in "\t\r\n" or c.isprintable() for c in found.text)


def test_fuzz_byte_reader():
    rng = random.Random(0xB17E)
    lengths = (0, 1, 2, 3, 4, 7, 8, 9, -1, 2 ** 40, True, None, "1", 1.5)
    with CpuBudget():
        for _ in range(ROUNDS):
            data = bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 24)))
            reader = ByteReader(rng.choice((data, bytearray(data), memoryview(data))))
            for _ in range(rng.randint(1, 12)):
                operation = rng.choice(("read", "skip", "peek", "uint", "u8", "u16le", "u16be", "u32", "u32be",
                                        "u64", "u64be"))
                try:
                    if operation in ("read", "skip", "peek", "uint"):
                        getattr(reader, operation)(rng.choice(lengths))
                    else:
                        getattr(reader, operation)()
                except ParseError:
                    pass
                assert 0 <= reader.offset <= len(data) and reader.remaining == len(data) - reader.offset


def test_fuzz_byte_reader_offsets_and_integer_reads():
    rng = random.Random(0x0FF5)
    offsets = (0, 1, 3, 8, 23, 24, 25, -1, 2 ** 70, True, None, "2", 2.0)
    sizes = (0, 1, 2, 4, 8, 9, 16, -1, True, None, "4")
    with CpuBudget():
        for _ in range(ROUNDS):
            data = bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 24)))
            buffer = rng.choice((data, bytearray(data), memoryview(data), memoryview(data * 2)[::2]))
            raw = bytes(memoryview(buffer))  # a strided view is read as its own bytes
            offset = rng.choice(offsets)
            try:
                reader = ByteReader(buffer, offset)
            except ParseError:
                assert not (isinstance(offset, int) and not isinstance(offset, bool) and 0 <= offset <= len(data))
                continue
            assert reader.offset == offset and reader.remaining == len(data) - offset
            size = rng.choice(sizes)
            big = rng.random() < 0.5
            try:
                number = read_uint(buffer, size, big)
            except ParseError:
                number = None
            found = int_from_bytes(buffer, size, big)
            assert found == number
            if found is not None:
                assert found == int.from_bytes(raw[:size], "big" if big else "little")
            assert int_from_bytes(rng.choice(("text", None, 5, [1, 2])), 1) is None


def test_fuzz_trace_over_random_graphs():
    rng = random.Random(0x7AC3)
    with CpuBudget():
        for _ in range(ROUNDS):
            oracle, target, index = random_oracle(rng)
            limits = Limits(max_depth=rng.randint(0, 16), max_sites=rng.choice((1, 5, 50, 20000)),
                            max_rows=rng.choice((1, 10, 500, 50000)),
                            max_nodes_per_argument=rng.choice((1, 16, 4096)),
                            max_total_nodes=rng.choice((10, 1000, 2_000_000)), poll_every=rng.choice((1, 7, 256)))
            cancel_at = rng.choice((None, None, 1, 5, 50))
            polls = []

            def should_cancel():
                polls.append(1)
                return cancel_at is not None and len(polls) >= cancel_at

            if rng.random() < 0.8:
                result = trace_parameter(oracle, target, index, limits, should_cancel=should_cancel,
                                         progress=lambda sites, rows: None)
            else:
                start = rng.choice(sorted(oracle.nodes, key=str) or ["missing"])
                result = trace_value(oracle, start, target, "f", rng.getrandbits(32), limits,
                                     should_cancel=should_cancel)
            assert isinstance(result, TraceResult)
            assert len(result.rows) <= limits.max_rows and result.sites_visited <= limits.max_sites
            for row in result.rows:
                assert row.fact.kind in KINDS and row.depth == len(row.path) <= limits.max_depth
                assert isinstance(row.address, int) and 0 <= row.address < 2 ** 64


_HOSTILE = ("", "|", "`code`", "<script>alert(1)</script>", "=cmd|' /C calc'!A0", "+1", "-2", "@SUM(1)",
            "\x00\x07\x1b[31m", "\u202eevil\u200b", "\ud800", "\U0001F600", "x" * 5000, "a\nb\r\nc", "#heading",
            "[link](http://x)", "*bold*_it_", "\\", "\u3042\u3044")


def table_cells(line: str) -> int:
    """The number of cells of a Markdown table row: pipes that no backslash escapes, minus one."""
    pipes = 0
    escaped = False
    for char in line:
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "|":
            pipes += 1
    return pipes - 1


def hostile_text(rng: random.Random) -> str:
    return "".join(rng.choice(_HOSTILE) for _ in range(rng.randint(0, 3))) + \
        "".join(chr(rng.randint(0, 0x2FFFF)) for _ in range(rng.randint(0, 6)))


def hostile_fact(rng: random.Random) -> Fact:
    kind = rng.choice(KINDS)
    value = rng.choice((None, 0, -1, 2 ** 63, 2 ** 64 - 1, rng.getrandbits(64), -0x28))
    values = tuple(rng.getrandbits(64) for _ in range(rng.choice((0, 1, 3, 8, 70))))  # 70: more than are shown
    ranges = tuple((rng.randint(-2 ** 63, 2 ** 63), rng.randint(-2 ** 63, 2 ** 64), rng.randint(-5, 2 ** 64))
                   for _ in range(rng.choice((0, 1, 3))))
    return Fact(kind, value, values, ranges, rng.choice((0, 1, 2, 4, 8, 64)), rng.random() < 0.5, rng.random() < 0.5,
                hostile_text(rng), hostile_text(rng), hostile_text(rng), rng.random() < 0.2)


def hostile_rows(rng: random.Random) -> list:
    rows = []
    for _ in range(rng.randint(0, 6)):
        path = tuple(Hop(rng.getrandbits(48), hostile_text(rng), rng.randint(0, 255)) for _ in range(rng.randint(0, 3)))
        rows.append(Row(rng.getrandbits(48), rng.choice((1, "k", None)), hostile_text(rng), len(path), path,
                        hostile_text(rng), hostile_fact(rng)))
    return rows


def hostile_contexts(rng: random.Random, rows: list) -> dict:
    contexts = {}
    for row in rows:
        if isinstance(row.fact.value, int) and rng.random() < 0.5:
            contexts[row.fact.value & (2 ** 64 - 1)] = ValueContext(*(escape_text(hostile_text(rng)) for _ in range(5)))
    return contexts


def test_fuzz_report_export_annotate_render():
    rng = random.Random(0x5EED)
    with CpuBudget():
        for _ in range(ROUNDS):
            rows = hostile_rows(rng)
            contexts = hostile_contexts(rng, rows)
            result = TraceResult(tuple(rows), rng.randint(0, 9), rng.randint(0, 9), rng.random() < 0.2,
                                 rng.random() < 0.2, tuple(hostile_text(rng) for _ in range(rng.randint(0, 2))))
            target = Target(rng.getrandbits(32), hostile_text(rng), hostile_text(rng), rng.getrandbits(32))
            param = ParamInfo(rng.randint(0, 255), hostile_text(rng), hostile_text(rng), rng.choice((0, 4)),
                              label_text=rng.choice(("", hostile_text(rng))))
            markdown = markdown_report(target, param, result, contexts)
            markdown.encode("utf-8")
            for section in markdown.split("\n## ")[1:]:
                title, _, body = section.partition("\n")
                columns = {"Values": 5, "Call sites": 6, "Not traced": 3, "Annotations": 2}[title]
                for line in body.splitlines():
                    if line.startswith("|"):
                        assert table_cells(line) == columns, line
            assert not [code for code in range(0x20) if code != 0x0A and chr(code) in markdown]
            plaintext_report(target, param, result, contexts).encode("utf-8")
            table = list(csv.reader(io.StringIO(to_csv(result, contexts))))
            assert len(table) == len(rows) + 1 and all(len(line) == len(CSV_COLUMNS) for line in table)
            for line in table[1:]:
                assert not any(cell[:1] in ("=", "+", "-", "@", "\t", "\r") for cell in line
                               if cell and not cell.lstrip("-").isdigit())
            document = json.loads(to_json(result, target, param, contexts))
            assert document["version"] == 1 and len(document["rows"]) == len(rows)
            label = hostile_text(rng)
            lines = comment_lines(rows, label, "arg1", contexts)
            assert all("\n" not in line for line in lines)
            merged = merge_comment(hostile_text(rng), lines, label, "arg1")
            assert strip_comment(merged).count("[constant-use]") <= merged.count("[constant-use]")
            data = tag_data(rows, label, "arg1", contexts)
            assert len(data) <= MAX_TAG_DATA and "\n" not in data
            for row in rows:
                value, detail = describe_fact(row.fact, contexts)
                (value + detail).encode("utf-8")
            members = tuple((hostile_text(rng), rng.getrandbits(rng.choice((1, 8, 32)))) for _ in range(5))
            found = enum_text(rng.getrandbits(32), members, 4)
            assert found is None or isinstance(found, str)


def comparable(result):
    return Counter(row_key(r.address, tuple((h.address, h.parameter) for h in r.path), r.fact) for r in result.rows)


def test_traces_match_a_brute_force_reference():
    """Over random wrapper graphs, the memoized tracer finds the same rows as plain recursion without a memo."""
    rng = random.Random(0x4EF)
    compared = deep = 0
    with CpuBudget():
        for round_number in range(ROUNDS + 500):
            if round_number < ROUNDS:
                oracle, target, index = random_wrapper_graph(rng)
                limits = Limits(max_depth=rng.randint(0, 5), max_sites=200_000, max_rows=500_000)
            else:  # the hostile graphs of the fuzz test, without random exceptions or huge answers
                oracle, target, index = random_oracle(rng, flaky=False, huge=False)
                limits = Limits(max_depth=rng.randint(0, 3), max_sites=200_000, max_rows=500_000,
                                max_nodes_per_argument=65536, max_total_nodes=50_000_000)
            result = trace_parameter(oracle, target, index, limits)
            if any("budget" in w or "more than" in w for w in result.warnings):
                continue
            expected = reference_keys(oracle, target, index, limits)
            if expected is None:
                continue
            assert comparable(result) == Counter(expected), round_number
            compared += 1
            deep += any(row.depth for row in result.rows)
    assert compared > ROUNDS and deep > ROUNDS // 4


def test_joined_marks_match_a_brute_force_reference():
    """Over random wrapper graphs, a row is ``joined`` exactly when its argument, or a wrapper's argument on its
    path, had more than one source (the memoized rows are marked on their copies only)."""
    rng = random.Random(0x701D)
    compared = marked = exact = 0
    with CpuBudget():
        for round_number in range(ROUNDS + 500):
            if round_number < ROUNDS:
                oracle, target, index = random_wrapper_graph(rng)
                limits = Limits(max_depth=rng.randint(0, 5), max_sites=200_000, max_rows=500_000)
            else:
                oracle, target, index = random_oracle(rng, flaky=False, huge=False)
                limits = Limits(max_depth=rng.randint(0, 3), max_sites=200_000, max_rows=500_000,
                                max_nodes_per_argument=65536, max_total_nodes=50_000_000)
            result = trace_parameter(oracle, target, index, limits)
            if any("budget" in w or "more than" in w for w in result.warnings):
                continue
            expected = reference_keys(oracle, target, index, limits, joined=True)
            if expected is None:
                continue
            found = Counter(comparable_key(row) + (row.joined,) for row in result.rows)
            assert found == Counter(expected), round_number
            compared += 1
            marked += any(row.joined for row in result.rows)
            exact += any(not row.joined and row.path for row in result.rows)
    assert compared > ROUNDS and marked > ROUNDS // 4 and exact > ROUNDS // 8


def comparable_key(row):
    return row_key(row.address, tuple((h.address, h.parameter) for h in row.path), row.fact)


def test_the_order_of_call_sites_never_changes_the_rows():
    rng = random.Random(0x0DE5)
    with CpuBudget():
        for round_number in range(ROUNDS):
            if round_number % 4:
                oracle, target, index = random_wrapper_graph(rng)
            else:
                oracle, target, index = random_oracle(rng, flaky=False, huge=False)
            limits = Limits(max_depth=rng.randint(0, 5))
            first = trace_parameter(oracle, target, index, limits)
            second = trace_parameter(shuffled(oracle, rng), target, index, limits)
            if any("budget" in w or "more than" in w for w in first.warnings + second.warnings):
                continue
            assert Counter(first.rows) == Counter(second.rows), round_number


@pytest.mark.parametrize("seed", range(20))
def test_fuzz_traces_are_deterministic(seed):
    oracle_a, target_a, index_a = random_oracle(random.Random(seed))
    oracle_b, target_b, index_b = random_oracle(random.Random(seed))
    assert trace_parameter(oracle_a, target_a, index_a) == trace_parameter(oracle_b, target_b, index_b)
