"""The commands end to end: forms, background tasks, reports, exports, annotations and the scripting entry."""

from __future__ import annotations

import csv
import io
import json

import binaryninja as bn
import pytest

from constant_use import bn_adapter as adapter
from constant_use import plugin
from ilgraph import BASE, ILGraph, kernelbase_shape

PARAMETER = "Parameter"
NUMBER = "Parameter number (from 1)"
LEVELS = "Wrapper levels (0 to 16)"
TAG = "Tag call sites"
COMMENT = "Comment call sites"
SAVE = "Save the table as CSV or JSON (optional)"


@pytest.fixture
def shape():
    bn.set_ui(True)
    return kernelbase_shape()


def target_function(shape):
    return shape["graph"].bv.get_function_at(shape["target"])


def answer(**fields):
    names = {"parameter": PARAMETER, "number": NUMBER, "levels": LEVELS, "tag": TAG, "comment": COMMENT,
             "save": SAVE}
    bn.queue_response("get_form_input", {names[key]: value for key, value in fields.items()})


def report_text():
    assert bn.REPORTS, "no report was shown"
    return bn.REPORTS[-1][2]


# --------------------------------------------------------------------------- Values Passed to This Function


def test_values_for_function_shows_the_report(shape):
    answer(parameter=1, levels=3)
    task = plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert task.completed and task.can_cancel and task.finished
    view, title, markdown, plaintext = bn.REPORTS[-1]
    assert view is shape["graph"].bv and title == "Constant Use: CreateFileInternal arg2"
    assert "## Values" in markdown and "| 0xc0000000 |" in markdown and "CreateFileW (" in markdown
    assert "Constant Use: CreateFileInternal arg2" in plaintext
    form = bn.FORMS[-1]
    assert form["title"] == "Constant Use: CreateFileInternal"
    assert [getattr(f, "prompt", None) for f in form["fields"]] == [PARAMETER, LEVELS, TAG, COMMENT, SAVE]
    assert form["fields"][0].choices[1] == "arg2 dwDesiredAccess (uint64_t)"
    assert any("tracing CreateFileInternal arg2" in text for text in task.progress_history)
    assert any(text.endswith("call sites, 28 rows") or "Rendering values" in text for text in task.progress_history)
    assert not any(c for c in bn.logs("error"))


def test_wrapper_levels_from_the_form(shape):
    answer(parameter=1, levels=0)
    plugin.values_for_function(shape["graph"].bv, target_function(shape))
    markdown = report_text()
    assert "wrapper level limit: parameter 2 of CreateFileW (raise the Wrapper Levels setting)" in markdown
    assert "UserOfW" not in markdown


def test_a_cancelled_form_does_nothing(shape):
    bn.queue_response("get_form_input", False)
    assert plugin.values_for_function(shape["graph"].bv, target_function(shape)) is None
    assert bn.REPORTS == []


def test_invalid_form_values_are_refused(shape):
    answer(parameter=1, levels=17)
    assert plugin.values_for_function(shape["graph"].bv, target_function(shape)) is None
    assert bn.MESSAGES[-1][1] == "Wrapper levels must be from 0 to 16." and bn.REPORTS == []


def test_csv_and_json_exports(shape, tmp_path):
    path = tmp_path / "out.csv"
    answer(parameter=1, save=str(path))
    plugin.values_for_function(shape["graph"].bv, target_function(shape))
    table = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    assert table[0][0] == "call_site" and len(table) == 29
    assert f"- **Exported:** {str(path)}".replace("\\", "\\\\").replace("_", "\\_") in report_text() or \
        "**Exported:**" in report_text()
    path = tmp_path / "out.json"
    answer(parameter=1, save=f"  {path}  ")
    plugin.values_for_function(shape["graph"].bv, target_function(shape))
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["format"] == "constant-use" and document["summary"]["rows"] == 28
    assert document["parameter"]["name"] == "dwDesiredAccess"


def test_an_unwritable_export_is_logged_and_the_report_still_shows(shape, tmp_path):
    answer(parameter=1, save=str(tmp_path / "missing" / "dir" / "out.csv"))
    task = plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert task.completed and "## Values" in report_text() and "**Exported:**" not in report_text()
    assert any("could not write" in text for text in bn.logs("error"))


def test_tags_and_comments_only_when_chosen(shape):
    bv = shape["graph"].bv
    answer(parameter=1)
    plugin.values_for_function(bv, target_function(shape))
    assert all(not f.tags and not f.comments for f in bv.functions)
    answer(parameter=1, tag=True, comment=True)
    plugin.values_for_function(bv, target_function(shape))
    caller = bv.get_function_at(BASE + 0x2500)
    assert [t.data for t in caller.get_tags_at(BASE + 0x2510)] == ["CreateFileInternal arg2: 0xc0000000"]
    assert caller.get_comment_at(BASE + 0x2510).startswith("[constant-use] CreateFileInternal arg2: 0xc0000000")
    user = bv.get_function_at(BASE + 0x5100)
    assert user.get_comment_at(BASE + 0x5130).endswith("via CreateFileW")
    assert "## Annotations" in report_text() and "| Tags added | 28 |" in report_text()
    assert bv.undo_groups == 1


def test_settings_preselect_the_form(shape):
    plugin._register_settings()
    settings = bn.Settings()
    settings.set_bool("constant_use.tagCallSites", True)
    settings.set_integer("constant_use.maxDepth", 2)
    bn.queue_response("get_form_input", True)
    plugin.values_for_function(shape["graph"].bv, target_function(shape))
    fields = bn.FORMS[-1]["fields"]
    assert fields[1].default == 2 and fields[2].default is True and fields[3].default is False
    assert any(f.tags for f in shape["graph"].bv.functions)


def test_settings_are_clamped_and_fall_back():
    plugin._register_settings()
    settings = bn.Settings()
    settings.set_integer("constant_use.maxDepth", 99)
    settings.set_integer("constant_use.maxCallSites", 0)
    settings.set_integer("constant_use.maxSetValues", 10 ** 9)
    options = plugin.Options.from_settings()
    assert (options.max_depth, options.max_call_sites, options.max_set_values) == (16, 1, 4096)
    assert plugin._clamp(True, "maxDepth") == 3 and plugin._clamp("5", "maxDepth") == 3
    bn.Settings._schema["constant_use.maxDepth"]["type"] = "boolean"  # a broken registration
    bn.Settings._schema["constant_use.followThunks"]["type"] = "number"
    options = plugin.Options.from_settings()
    assert options.max_depth == 3 and options.follow_thunks is True
    bn.Settings.reset()
    assert plugin.Options.from_settings() == plugin.Options()
    assert plugin.Options().limits().max_sites == 20000


def test_settings_registration_failures_are_logged():
    bn.Settings.fail_registration = True
    plugin._register_settings()
    assert any("could not be registered" in text for text in bn.logs("warn"))


def test_no_prototype_asks_for_a_number(shape):
    bv = shape["graph"].bv
    func = bv.add_function(BASE + 0xA000, "Untyped", func_type=bn.FunctionType(None, []))
    answer(number=2)
    plugin.values_for_function(bv, func)
    fields = bn.FORMS[-1]["fields"]
    assert fields[0].prompt == NUMBER and fields[0].default == 1
    assert "arg2, no prototype" in report_text()
    answer(number=0)
    assert plugin.values_for_function(bv, func) is None
    assert bn.MESSAGES[-1][1] == "The parameter number must be from 1 to 256."


def test_varargs_offer_a_number_for_extra_arguments():
    bn.set_ui(True)
    graph = ILGraph()
    printf = graph.function(BASE + 0x1000, "printf", ("format",), varargs=True)
    caller = graph.function(BASE + 0x2000, "main", ())
    caller.call(BASE + 0x2010, printf.func.start, [caller.const_ptr(BASE + 0x10000), caller.const(42, 4)])
    answer(parameter=1, number=2)
    plugin.values_for_function(graph.bv, printf.func)
    fields = bn.FORMS[-1]["fields"]
    assert fields[0].choices == ["arg1 format (uint64_t)", "Other (the number below)"] and fields[1].default == 2
    assert "| 0x2a |" in report_text()
    answer(parameter=0)
    plugin.values_for_function(graph.bv, printf.func)
    assert "arg1, format" in report_text()


def test_choice_labels_are_latin1(shape):
    bv = shape["graph"].bv
    func = bv.add_function(BASE + 0xB000, "Wide",
                           func_type=bn.FunctionType(None, [bn.FunctionParameter(bn.IntegerType(4), "\u540d\u524d")]))
    answer(parameter=0)
    plugin.values_for_function(bv, func)
    assert bn.FORMS[-1]["fields"][0].choices == ["arg1 ?? (int32_t)"]


# --------------------------------------------------------------------------- Values Passed at Call or Import


def test_values_at_a_call_trace_the_callee(shape):
    answer(parameter=1, levels=0)
    plugin.values_at_address(shape["graph"].bv, BASE + 0x2010)
    assert bn.REPORTS[-1][1] == "Constant Use: CreateFileInternal arg2"


def test_values_at_an_address_without_a_target(shape):
    assert plugin.values_at_address(shape["graph"].bv, BASE + 0x30000) is None
    assert "There is no call, import or function start at" in bn.MESSAGES[-1][1]


def test_values_at_an_import():
    bn.set_ui(True)
    graph = ILGraph()
    iat = BASE + 0x10800
    graph.bv.add_symbol(bn.SymbolType.ImportAddressSymbol, iat, "RegOpenKeyExW")
    caller = graph.function(BASE + 0x2000, "Caller", ())
    caller.call(BASE + 0x2010, iat, [caller.const(0x80000002), caller.const_ptr(BASE + 0x10000)], iat=True)
    answer(number=1)
    plugin.values_at_address(graph.bv, iat)
    assert "| 0x80000002 |" in report_text() and "RegOpenKeyExW (import at" in report_text()


# --------------------------------------------------------------------------- Values of Variable at This Line


def line_graph():
    graph = ILGraph()
    fb = graph.function(BASE + 0x1000, "Handler", ("ctx", "code"))
    x = fb.reg("eax", 2)
    one = fb.reg("eax", 1)
    fb.define(one, fb.const(5, 4))
    fb.phi(x, [one, fb.param(1)])
    rcx = fb.var("rcx")
    call = fb.call(BASE + 0x1040, BASE + 0x9000, [fb.use(x, 4), fb.use(bn.SSAVariable(rcx, 0))], register=False)
    caller = graph.function(BASE + 0x2000, "Main", ())
    caller.call(BASE + 0x2010, fb.func.start, [caller.const(0), caller.const(6, 4)])
    mlil = fb.func._llil[BASE + 0x1040].mlil
    assert call is mlil.ssa_form
    # Binary Ninja 6.0 maps an HLIL instruction to the MLIL SSA expression (highlevelil.py medium_level_il)
    hlil = bn.HighLevelILInstruction(bn.HighLevelILFunction(fb.func), BASE + 0x1040, [x.var, rcx, fb.param_vars[1]],
                                     call)
    return graph, fb, hlil


def test_values_of_a_variable_at_a_line():
    bn.set_ui(True)
    graph, fb, hlil = line_graph()
    bn.queue_response("get_choice_input", 0)
    answer(levels=3, tag=True)
    task = plugin.values_at_line(graph.bv, hlil)
    assert task.completed
    assert bn.PROMPTS[0] == ("get_choice_input", ("Variable", "Constant Use", ["eax", "rcx", "code"]))
    assert [getattr(f, "prompt", None) for f in bn.FORMS[-1]["fields"]] == [LEVELS, TAG, COMMENT, SAVE]
    markdown = report_text()
    assert bn.REPORTS[-1][1] == f"Constant Use: Handler@{BASE + 0x1040:#x} eax"
    assert "| 0x5 |" in markdown and "| 0x6 |" in markdown and f"Handler ({BASE + 0x1040:#x}, arg2)" in markdown
    main = graph.bv.get_function_at(BASE + 0x2000)
    assert [t.data for t in main.get_tags_at(BASE + 0x2010)] == [f"Handler@{BASE + 0x1040:#x} eax: 0x6"]


def test_a_variable_that_is_only_a_parameter_traces_the_parameter():
    bn.set_ui(True)
    graph, fb, _hlil = line_graph()
    folded = bn.HighLevelILInstruction(bn.HighLevelILFunction(fb.func), BASE + 0x1050, [fb.param_vars[1]])
    bn.queue_response("get_choice_input", 0)
    answer()
    plugin.values_at_line(graph.bv, folded)
    assert bn.REPORTS[-1][1] == "Constant Use: Handler arg2" and "| 0x6 |" in report_text()


def test_line_errors_and_cancels():
    bn.set_ui(True)
    graph, fb, hlil = line_graph()
    bn.queue_response("get_choice_input", 1)  # rcx#0: read, but not a parameter
    answer()
    plugin.values_at_line(graph.bv, hlil)
    assert "entry value of rcx" in report_text()
    empty = bn.HighLevelILInstruction(bn.HighLevelILFunction(fb.func), BASE + 0x1060, [])
    assert plugin.values_at_line(graph.bv, empty) is None
    assert bn.MESSAGES[-1][1] == "This line reads no variables; pick a line that uses the variable."
    bn.queue_response("get_choice_input", None)
    assert plugin.values_at_line(graph.bv, hlil) is None
    other = bn.HighLevelILInstruction(bn.HighLevelILFunction(fb.func), BASE + 0x1070, [fb.var("r9")])
    bn.queue_response("get_choice_input", 0)
    assert plugin.values_at_line(graph.bv, other) is None
    assert "is not read at" in bn.MESSAGES[-1][1]
    bn.queue_response("get_choice_input", 0)
    bn.queue_response("get_form_input", False)
    assert plugin.values_at_line(graph.bv, hlil) is None


def test_a_parameter_without_a_function_object_at_a_line():
    bn.set_ui(True)
    graph, fb, _hlil = line_graph()
    folded = bn.HighLevelILInstruction(bn.HighLevelILFunction(fb.func), BASE + 0x1050, [fb.param_vars[1]])
    graph.bv._functions.pop(fb.func.start)
    bn.queue_response("get_choice_input", 0)
    answer()
    plugin.values_at_line(graph.bv, folded)
    assert "Constant Use: Handler arg2" == bn.REPORTS[-1][1]


def test_a_folded_parameter_read_counts_wrapper_levels_like_a_plain_one():
    """``Dispatch(code)`` reads code#0; ``Dispatch(code + 1)`` reads a temporary (High Level IL folded the read).
    The callers of Handler are wrapper level 1 on both lines."""
    bn.set_ui(True)
    graph = ILGraph()
    handler = graph.function(BASE + 0x1000, "Handler", ("ctx", "code"))
    code = handler.param_vars[1]
    plain_call = handler.call(BASE + 0x1040, BASE + 0x9000, [handler.use(handler.param(1), 4)], register=False)
    temporary = handler.reg("rax", 1)
    handler.define(temporary, handler.expr("MLIL_ADD", 4, left=handler.use(handler.param(1), 4),
                                           right=handler.const(1, 4)))
    folded_call = handler.call(BASE + 0x1050, BASE + 0x9000, [handler.use(temporary, 4)], register=False)
    function = bn.HighLevelILFunction(handler.func)
    lines = {"plain": bn.HighLevelILInstruction(function, BASE + 0x1040, [code], plain_call),
             "folded": bn.HighLevelILInstruction(function, BASE + 0x1050, [code], folded_call)}
    for number, value in enumerate((3, 7)):
        main = graph.function(BASE + 0x2000 + number * 0x100, f"Main{value}", ())
        main.call(main.func.start + 0x10, handler.func.start, [main.const(0), main.const(value, 4)])
    seen = {}
    for levels in (0, 1, 3):
        for kind, line in lines.items():
            bn.queue_response("get_choice_input", 0)
            answer(levels=levels)
            task = plugin.values_at_line(graph.bv, line)
            seen[(levels, kind)] = [("line" if row.address == line.address else row.address, row.depth, row.fact.kind,
                                     row.fact.value, row.fact.reason.split(":")[0]) for row in task.outcome.result.rows]
        assert seen[(levels, "plain")] == seen[(levels, "folded")], levels
    assert seen[(0, "folded")] == [("line", 0, "untraced", None, "wrapper level limit")]
    assert seen[(1, "folded")] == [(BASE + 0x2010, 1, "constant", 3, ""), (BASE + 0x2110, 1, "constant", 7, "")]
    assert bn.REPORTS[-1][1] == "Constant Use: Handler arg2"  # the folded line is labelled as the parameter


# --------------------------------------------------------------------------- tasks: busy, cancel, failure


def test_one_task_per_view(shape):
    bv = shape["graph"].bv
    plugin._RUNNING.add(plugin._view_key(bv))
    try:
        answer(parameter=1)
        assert plugin.values_for_function(bv, target_function(shape)) is None
        assert "is already running on kernelbase.dll" in bn.MESSAGES[-1][1]
    finally:
        plugin._RUNNING.clear()
    other = bn.BinaryView(b"")
    other.file = None
    assert plugin._view_key(other) == ("object", id(other))


def test_cancellation_gives_a_partial_report_and_no_edits(shape, tmp_path):
    bv = shape["graph"].bv
    bn.cancel_after(0)
    path = tmp_path / "never.csv"
    answer(parameter=1, tag=True, comment=True, levels=3, save=str(path))
    task = plugin.values_for_function(bv, target_function(shape))
    assert task.completed and task.outcome.result.cancelled
    assert "**Cancelled:**" in report_text() and not path.exists()
    assert all(not f.tags and not f.comments for f in bv.functions)
    assert plugin._RUNNING == set()


def test_a_complete_trace_logs_done_at_info(shape):
    answer(parameter=1)
    plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert any(text.startswith("CreateFileInternal arg2: 28 rows from ") and text.endswith("call sites (done)")
               for text in bn.logs("info"))
    assert not any(text.startswith("CreateFileInternal arg2:") for text in bn.logs("warn"))


def test_a_truncated_trace_logs_at_warn_with_every_warning(shape):
    plugin._register_settings()
    bn.Settings().set_integer("constant_use.maxCallSites", 2)
    answer(parameter=1)
    task = plugin.values_for_function(shape["graph"].bv, target_function(shape))
    result = task.outcome.result
    assert result.truncated and not result.cancelled and result.warnings
    warns = bn.logs("warn")
    assert (f"CreateFileInternal arg2: at least {len(result.rows)} rows from at least {result.sites_visited} call "
            "sites (truncated, partial result)") in warns
    for warning in result.warnings:
        assert f"CreateFileInternal arg2: {warning}" in warns
    assert not any(text.endswith("(done)") for text in bn.logs("info"))
    assert "- **Call sites visited:** at least " in report_text()


@pytest.mark.parametrize("left, at_least, text", [
    (7, False, "symbols, strings and enumeration members were looked up for the first 4096 distinct values; 7 more "
               "were not rendered"),
    (65536, True, "symbols, strings and enumeration members were looked up for the first 4096 distinct values; at "
                  "least 65536 more were not rendered"),
])
def test_values_past_the_rendering_cap_are_noted_and_logged(shape, monkeypatch, left, at_least, text):
    monkeypatch.setattr(adapter, "contexts_left_out", lambda *a, **k: (left, at_least))
    answer(parameter=1)
    plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert f"- **Note:** {text}" in report_text() and text in bn.logs("warn")


def test_no_rendering_note_below_the_cap(shape):
    answer(parameter=1)
    plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert "were not rendered" not in report_text()
    assert not any("were not rendered" in text for text in bn.logs("warn"))


def test_cancelling_while_counting_unrendered_values(shape, monkeypatch):
    def cancelled(*args, **kwargs):
        raise plugin.AnalysisCancelled("stop")

    monkeypatch.setattr(adapter, "contexts_left_out", cancelled)
    answer(parameter=1, tag=True)
    task = plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert task.outcome.result.cancelled and not any(f.tags for f in shape["graph"].bv.functions)


def test_a_cancelled_trace_logs_at_warn(shape):
    bn.cancel_after(0)
    answer(parameter=1)
    plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert any(text.startswith("CreateFileInternal arg2: at least ") and text.endswith("(cancelled, partial result)")
               for text in bn.logs("warn"))


def test_cancelling_while_rendering_or_annotating(shape, monkeypatch):
    bv = shape["graph"].bv

    def cancelled(*args, **kwargs):
        raise plugin.AnalysisCancelled("stop")

    monkeypatch.setattr(adapter, "value_contexts", cancelled)
    answer(parameter=1, tag=True)
    task = plugin.values_for_function(bv, target_function(shape))
    assert task.outcome.result.cancelled and not any(f.tags for f in bv.functions)
    monkeypatch.undo()
    monkeypatch.setattr(adapter, "apply_annotations",
                        lambda *a, **k: adapter.AnnotationSummary(cancelled=True, reverted=True))
    answer(parameter=1, tag=True)
    task = plugin.values_for_function(bv, target_function(shape))
    assert task.outcome.result.cancelled and "## Annotations" not in report_text()


def test_task_failures_are_logged_and_shown(shape, monkeypatch):
    monkeypatch.setattr(plugin, "execute", lambda *a, **k: 1 / 0)
    answer(parameter=1)
    task = plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert not task.completed and any("TraceTask failed" in text for text in bn.logs("error"))
    assert bn.MESSAGES[-1][1] == "The command failed; the details are in the log." and plugin._RUNNING == set()
    monkeypatch.setattr(plugin, "execute", lambda *a, **k: (_ for _ in ()).throw(plugin.AnalysisCancelled()))
    answer(parameter=1)
    plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert "cancelled; nothing was changed" in bn.logs("warn")


def test_a_task_that_cannot_start_releases_the_guard(shape, monkeypatch):
    monkeypatch.setattr(plugin.TraceTask, "start", lambda self: 1 / 0)
    answer(parameter=1)
    with pytest.raises(ZeroDivisionError):
        plugin._ask_and_launch(shape["graph"].bv, adapter.function_target(target_function(shape)), "x")
    assert plugin._RUNNING == set()


def test_analysis_still_running_is_noted(shape):
    shape["graph"].bv.analysis_state = bn.AnalysisState.AnalyzeState
    answer(parameter=1)
    plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert "analysis is still running" in report_text()


# --------------------------------------------------------------------------- work after the trace


def test_cancelling_while_the_table_is_built_writes_nothing(shape, tmp_path, monkeypatch):
    bv = shape["graph"].bv
    path = tmp_path / "big.json"
    asked = []

    def cancel_in_export(*args, **kwargs):
        asked.append(kwargs.get("should_cancel"))
        raise plugin.AnalysisCancelled("stop")

    monkeypatch.setattr(plugin, "to_json", cancel_in_export)
    answer(parameter=1, tag=True, comment=True, save=str(path))
    task = plugin.values_for_function(bv, target_function(shape))
    assert task.outcome.result.cancelled and asked and asked[0] is not None
    assert not path.exists() and all(not f.tags and not f.comments for f in bv.functions)
    assert "**Cancelled:**" in report_text()


def test_a_table_too_large_for_memory_is_reported_and_not_written(shape, tmp_path, monkeypatch):
    path = tmp_path / "big.csv"

    def exhausted(*args, **kwargs):
        raise MemoryError()

    monkeypatch.setattr(plugin, "to_csv", exhausted)
    answer(parameter=1, save=str(path))
    task = plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert task.completed and not path.exists() and "**Exported:**" not in report_text()
    assert "the table was too large to build in memory; no file was written" in report_text()
    assert any("too large to build in memory" in text for text in bn.logs("error"))


def test_the_rows_are_counted_once_for_both_reports_and_the_export(shape, tmp_path, monkeypatch):
    calls = []
    real = plugin.overview

    def counting(*args, **kwargs):
        calls.append(kwargs.get("should_cancel"))
        return real(*args, **kwargs)

    monkeypatch.setattr(plugin, "overview", counting)
    answer(parameter=1, save=str(tmp_path / "t.json"))
    plugin.values_for_function(shape["graph"].bv, target_function(shape))
    assert len(calls) == 1 and calls[0] is not None
    assert json.loads((tmp_path / "t.json").read_text(encoding="utf-8"))["summary"]["rows"] == 28


def test_a_thunk_target_says_what_is_listed():
    bn.set_ui(True)
    graph = ILGraph()
    target = graph.function(BASE + 0x1000, "Target", ("a",))
    thunk = graph.function(BASE + 0x1100, "j_Target", ("a",), is_thunk=True)
    thunk.call(BASE + 0x1100, target.func.start, [thunk.use(thunk.param(0))], op="MLIL_TAILCALL")
    caller = graph.function(BASE + 0x2000, "Caller", ())
    caller.call(BASE + 0x2010, target.func.start, [caller.const(1)])
    caller.call(BASE + 0x2020, thunk.func.start, [caller.const(2)])
    answer(parameter=0)
    plugin.values_for_function(graph.bv, thunk.func)
    assert "j\\_Target is a thunk of Target: the calls of both are listed" in report_text()
    assert "| 0x1 |" in report_text() and "| 0x2 |" in report_text()
    bn.Settings.reset()
    plugin._register_settings()
    bn.Settings().set_bool("constant_use.followThunks", False)
    answer(parameter=0)
    plugin.values_for_function(graph.bv, thunk.func)
    assert "Follow Thunks is off: only the calls of the thunk itself are listed" in report_text()
    lonely = graph.function(BASE + 0x1300, "j_nowhere", ("a",), is_thunk=True)
    bn.Settings().set_bool("constant_use.followThunks", True)
    answer(parameter=0)
    plugin.values_for_function(graph.bv, lonely.func)
    assert "j\\_nowhere is a thunk whose destination could not be read" in report_text()


# --------------------------------------------------------------------------- without a UI


def test_commands_without_a_ui_log_the_scripting_entry(shape):
    bn.set_ui(False)
    bv = shape["graph"].bv
    assert plugin.values_for_function(bv, target_function(shape)) is None
    assert plugin.values_at_address(bv, BASE + 0x2010) is None
    assert plugin.values_at_line(bv, object()) is None
    assert bn.PROMPTS == [] and bn.REPORTS == []
    infos = bn.logs("info")
    assert len(infos) == 3 and all("run_query(bv, address, parameter_index" in text for text in infos)
    assert "constant_use.plugin.run_query" in infos[0]


# --------------------------------------------------------------------------- Remove Tags and Comments


def test_remove_tags_and_comments(shape):
    bv = shape["graph"].bv
    answer(parameter=1, tag=True, comment=True)
    plugin.values_for_function(bv, target_function(shape))
    bn.queue_response("show_message_box", bn.MessageBoxButtonResult.NoButton)
    assert plugin.remove_command(bv) is None and any(f.tags for f in bv.functions)
    task = plugin.remove_command(bv)
    assert task.counts == (28, 28) and not any(f.tags or f.comments for f in bv.functions)
    assert bn.MESSAGES[-1][1].startswith("Removed 28 Constant Use tags and the [constant-use] lines of 28 comments")
    plugin.remove_command(bv)
    assert bn.MESSAGES[-1][1].startswith("No Constant Use tags or [constant-use] comment lines were found")
    bn.set_ui(False)
    assert plugin.remove_command(bv).completed


# --------------------------------------------------------------------------- scripting


def test_run_query(shape, tmp_path):
    bv = shape["graph"].bv
    path = tmp_path / "q.json"
    result, markdown = plugin.run_query(bv, shape["target"], 1, depth=1, tag=True, comment=False, save_to=str(path))
    assert len(result.rows) == 28 and markdown.startswith("# Constant Use: CreateFileInternal arg2")
    assert json.loads(path.read_text(encoding="utf-8"))["limits"]["max_depth"] == 1
    assert any(f.tags for f in bv.functions) and not any(f.comments for f in bv.functions)
    assert bn.REPORTS == [] and bn.PROMPTS == []
    result, _ = plugin.run_query(bv, shape["target"], 9)
    assert result.rows[0].fact.reason == "too few arguments: the call passes 3 arguments"


@pytest.mark.parametrize("args, error", [
    ((None, 1, 0), ValueError), (("bv", "0x10", 0), TypeError), (("bv", 1, -1), ValueError),
    (("bv", 1, True), ValueError), (("bv", 1, 256), ValueError),
])
def test_run_query_argument_errors(shape, args, error):
    bv = shape["graph"].bv
    view = bv if args[0] == "bv" else args[0]
    with pytest.raises(error):
        plugin.run_query(view, *args[1:])


def test_run_query_depth_and_target_errors(shape):
    bv = shape["graph"].bv
    with pytest.raises(ValueError, match="depth"):
        plugin.run_query(bv, shape["target"], 0, depth=17)
    with pytest.raises(ValueError, match="no call, import or function start"):
        plugin.run_query(bv, BASE + 0x30000, 0)


# --------------------------------------------------------------------------- wrappers and checks


def test_safe_wrappers():
    def broken(bv):
        raise RuntimeError("bad input")

    bn.set_ui(True)
    assert plugin._safe(broken)(None) is None
    assert any("broken failed: bad input" in text for text in bn.logs("error"))
    assert bn.MESSAGES[-1][1] == "bad input"
    assert plugin._safe_check(lambda bv: 1 / 0)(None) is False
    assert plugin._safe_check(lambda bv: bv)(5) is True
    for command in (plugin.values_for_function, plugin.values_at_address, plugin.values_at_line):
        with pytest.raises(ValueError):
            command(None, None)
    with pytest.raises(ValueError):
        plugin.remove_command(None)
    assert plugin._has_view(1) and not plugin._has_function(1, None) and plugin._has_address(1, 0)
    assert plugin._has_instruction(1, 1) and not plugin._has_instruction(None, 1)


def test_file_name_and_label_helpers():
    view = bn.BinaryView(b"", filename="C:\\samples\\a.dll")
    assert plugin._file_name(view) == "a.dll"
    view.file.filename = ""
    assert plugin._file_name(view) == "view"
    assert plugin._label("caf\u00e9 \u3042") == "caf\u00e9 ?"
