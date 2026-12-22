"""Plugin registration (commands, settings) and the command implementations.

A command asks its questions on the main thread (one form), then traces in
a cancellable background task; only one task runs per view at a time.  Tags,
comments and the optional CSV/JSON file are written only when the trace was
not cancelled, and the tags and comments of one run are one undo step.
Scripts call :func:`run_query`, which does the same work synchronously and
returns the result and the Markdown report.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Set, Tuple

import binaryninja as bn

from . import bn_adapter as adapter
from .core.aggregate import Overview, overview
from .core.errors import AnalysisCancelled
from .core.export import to_csv, to_json
from .core.model import MAX_CONTEXTS, Limits, ParamInfo, Target, TraceResult
from .core.report import ReportOptions, markdown_report, plaintext_report
from .core.trace import trace_parameter, trace_value

__all__ = ["COMMANDS", "MENU", "SETTINGS", "SETTINGS_GROUP", "Options", "Outcome", "Query", "RemoveTask",
           "TraceTask", "execute", "register", "run_query"]

MENU = "Constant Use"
SETTINGS_GROUP = "constant_use"
SAVE_FILTER = "CSV (*.csv);;JSON (*.json)"
MAX_PARAMETER = 256

_REGISTERED = False
_RUNNING: Set[object] = set()
_RUNNING_LOCK = threading.Lock()
_SCOPES = ["SettingsProjectScope", "SettingsResourceScope"]

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("maxDepth", {
        "title": "Wrapper Levels",
        "type": "number",
        "default": 3,
        "minValue": 0,
        "maxValue": 16,
        "description": ("How many levels of wrapper functions a value is followed up when it is the calling "
                        "function's own parameter (0 lists the direct call sites only)."),
        "ignore": _SCOPES,
    }),
    ("maxCallSites", {
        "title": "Call Site Limit",
        "type": "number",
        "default": 20000,
        "minValue": 1,
        "maxValue": 200000,
        "description": "Most call sites traced in one run, over all wrapper levels; the report says when it is hit.",
        "ignore": _SCOPES,
    }),
    ("maxSetValues", {
        "title": "Values Shown per Set",
        "type": "number",
        "default": 64,
        "minValue": 1,
        "maxValue": 4096,
        "description": "Most members of one value set kept, shown, counted and exported; the rest are counted.",
        "ignore": _SCOPES,
    }),
    ("followThunks", {
        "title": "Follow Thunks",
        "type": "boolean",
        "default": True,
        "description": "List the callers of thunks (j_X jumping to X) instead of the thunks themselves.",
        "ignore": _SCOPES,
    }),
    ("tagCallSites", {
        "title": "Tag Call Sites",
        "type": "boolean",
        "default": False,
        "description": "Preselect adding a 'Constant Use' tag with the values at every call site.",
        "ignore": _SCOPES,
    }),
    ("commentCallSites", {
        "title": "Comment Call Sites",
        "type": "boolean",
        "default": False,
        "description": "Preselect adding [constant-use] comment lines with the values at every call site.",
        "ignore": _SCOPES,
    }),
)
_DEFAULTS = {name: props["default"] for name, props in SETTINGS}
_RANGES = {name: (props["minValue"], props["maxValue"]) for name, props in SETTINGS if props["type"] == "number"}


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for name, props in SETTINGS:
        if settings.register_setting(_key(name), json.dumps(props)) is False and not settings.contains(_key(name)):
            adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


def _clamp(value: Any, name: str) -> int:
    low, high = _RANGES[name]
    if isinstance(value, bool) or not isinstance(value, int):
        return int(_DEFAULTS[name])
    return min(max(value, low), high)


@dataclass(frozen=True)
class Options:
    max_depth: int = 3
    max_call_sites: int = 20000
    max_set_values: int = 64
    follow_thunks: bool = True
    tag: bool = False
    comment: bool = False

    @classmethod
    def from_settings(cls, bv: Any = None) -> "Options":
        settings = bn.Settings()

        def number(name: str) -> int:
            try:
                if not settings.contains(_key(name)):
                    return int(_DEFAULTS[name])
                return _clamp(settings.get_integer(_key(name), bv), name)
            except Exception:  # API differences: fall back to the default
                return int(_DEFAULTS[name])

        def flag(name: str) -> bool:
            try:
                if not settings.contains(_key(name)):
                    return bool(_DEFAULTS[name])
                return bool(settings.get_bool(_key(name), bv))
            except Exception:
                return bool(_DEFAULTS[name])

        return cls(max_depth=number("maxDepth"), max_call_sites=number("maxCallSites"),
                   max_set_values=number("maxSetValues"), follow_thunks=flag("followThunks"),
                   tag=flag("tagCallSites"), comment=flag("commentCallSites"))

    def limits(self) -> Limits:
        return Limits(max_depth=self.max_depth, max_sites=self.max_call_sites, max_set_values=self.max_set_values)


@dataclass(frozen=True)
class Query:
    """What to trace: a parameter of ``target``, or (with ``start``) a variable read at one line."""

    target: Target
    param: ParamInfo
    options: Options
    save_to: str = ""
    start: Optional[adapter.LineStart] = None


@dataclass(frozen=True)
class Outcome:
    result: TraceResult
    markdown: str
    plaintext: str
    contexts: dict
    annotations: Optional[adapter.AnnotationSummary]
    exported: str


def _file_name(bv: Any) -> str:
    raw = str(getattr(getattr(bv, "file", None), "filename", "") or "view")
    return raw.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def _notify(text: str, *, level: str = "info") -> None:
    adapter.log(level, text)
    if adapter.ui_enabled():
        adapter.show_message(MENU, text, error=level == "error", warning=level == "warn")


def _label(text: str) -> str:
    """Choice labels and prompts are encoded with the 'charmap' codec (Latin-1) by Binary Ninja."""
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _no_ui(command: str) -> None:
    adapter.log("info", f"{command} asks its questions in a form, which needs the Binary Ninja UI. From a script, "
                        f"call {__name__}.run_query(bv, address, parameter_index, depth=3, tag=False, comment=False, "
                        "save_to=None) instead (parameter_index counts from 0).")


# --------------------------------------------------------------------------- the work


def _export_text(path: str, result: TraceResult, query: Query, contexts: dict, view: Overview,
                 should_cancel: Optional[Callable[[], bool]]) -> Optional[str]:
    """The CSV (or, for a .json name, JSON) table for ``path``; None when it is too large to build in memory.

    Cancelling raises :class:`AnalysisCancelled`; nothing is written here.
    """
    try:
        if Path(path).suffix.lower() == ".json":
            return to_json(result, query.target, query.param, contexts, query.options.limits(), view=view,
                           should_cancel=should_cancel)
        return to_csv(result, contexts, query.options.max_set_values, view=view, should_cancel=should_cancel)
    except MemoryError:
        adapter.log("error", f"the table for {path} is too large to build in memory; nothing was written")
        return None


def _write(path: str, text: str, rows: int) -> str:
    """Write ``text`` to ``path``; returns the path written or ``""``."""
    target = Path(path)
    try:
        target.write_text(text, encoding="utf-8", newline="")
    except (OSError, ValueError, MemoryError) as exc:
        adapter.log("error", f"could not write {target}: {exc}")
        return ""
    adapter.log("info", f"wrote {rows} rows to {target}")
    return str(target)


def _thunk_note(bv: Any, query: Query, oracle: adapter.BnOracle) -> Optional[str]:
    target = query.target
    if target.kind != "thunk" or query.start is not None:
        return None
    if not query.options.follow_thunks:
        return f"{target.name} is a thunk and Follow Thunks is off: only the calls of the thunk itself are listed"
    destination = adapter.thunk_destination(bv, target.key)
    if destination is None:
        return f"{target.name} is a thunk whose destination could not be read: only its own calls are listed"
    return f"{target.name} is a thunk of {oracle.function_name(destination)}: the calls of both are listed"


def execute(bv: Any, query: Query, *, should_cancel: Optional[Callable[[], bool]] = None,
            progress: Optional[Callable[[str], None]] = None) -> Outcome:
    """Trace, render the values, annotate and export as ``query`` says; returns the result and the reports.

    Everything after the trace that grows with the rows (value lookups, the
    counts and the export) polls ``should_cancel`` and runs before anything
    is written; a cancel there writes nothing.  The reports reuse one
    :func:`~.core.aggregate.overview` of the rows.
    """
    options = query.options
    limits = options.limits()
    oracle = adapter.BnOracle(bv, follow_thunks=options.follow_thunks, max_sites=options.max_call_sites,
                              should_cancel=should_cancel)

    def trace_progress(sites: int, rows: int) -> None:
        if progress is not None:
            progress(f"{sites} call sites, {rows} rows")

    def say(text: str) -> None:
        if progress is not None:
            progress(text)

    notes: List[str] = []
    if adapter.analysis_busy(bv):
        notes.append("Binary Ninja's analysis is still running; call sites and values may be incomplete")
    thunk = _thunk_note(bv, query, oracle)
    if thunk:
        notes.append(thunk)
    start = query.start
    if start is not None and start.handle is not None:
        result = trace_value(oracle, start.handle, start.function_key, start.function_name, start.address, limits,
                             should_cancel=should_cancel, progress=trace_progress)
    else:
        result = trace_parameter(oracle, query.target.key, query.param.index, limits, should_cancel=should_cancel,
                                 progress=trace_progress)
    contexts: dict = {}
    summary: Optional[adapter.AnnotationSummary] = None
    view: Optional[Overview] = None
    export_text: Optional[str] = None
    exported = ""
    if not result.cancelled:
        try:
            say("Rendering values")
            contexts = adapter.value_contexts(bv, result, query.param, max_set_values=options.max_set_values,
                                              should_cancel=should_cancel)
            left_out, at_least = adapter.contexts_left_out(result, query.param, max_set_values=options.max_set_values,
                                                           should_cancel=should_cancel)
            if left_out:
                text = (f"symbols, strings and enumeration members were looked up for the first {MAX_CONTEXTS} "
                        f"distinct values; {'at least ' if at_least else ''}{left_out} more were not rendered")
                notes.append(text)
                adapter.log("warn", text)
            say("Counting values")
            view = overview(result.rows, options.max_set_values, should_cancel=should_cancel)
            if query.save_to:
                say("Building the table")
                export_text = _export_text(query.save_to, result, query, contexts, view, should_cancel)
                if export_text is None:
                    notes.append("the table was too large to build in memory; no file was written")
        except AnalysisCancelled:
            result = dataclasses.replace(result, cancelled=True)
    if not result.cancelled and (options.tag or options.comment):
        summary = adapter.apply_annotations(bv, result, query.target.name, query.param.label, tag=options.tag,
                                            comment=options.comment, contexts=contexts,
                                            max_set_values=options.max_set_values, should_cancel=should_cancel,
                                            progress=progress)
        if summary.cancelled:
            result = dataclasses.replace(result, cancelled=True)
    if not result.cancelled and query.save_to and export_text is not None:
        exported = _write(query.save_to, export_text, len(result.rows))
    if view is None:  # cancelled: count what was found without asking again (the caps bound this work)
        view = overview(result.rows, options.max_set_values)
    report_options = ReportOptions(max_depth=options.max_depth, max_set_values=options.max_set_values,
                                   annotations=summary.rows() if summary is not None and not summary.cancelled else (),
                                   exported=exported, notes=tuple(notes))
    markdown = markdown_report(query.target, query.param, result, contexts, report_options, view=view)
    plaintext = plaintext_report(query.target, query.param, result, contexts, report_options, view=view)
    return Outcome(result, markdown, plaintext, contexts, summary, exported)


def run_query(bv: Any, address: int, parameter_index: int, depth: Optional[int] = None, tag: bool = False,
              comment: bool = False, save_to: Optional[str] = None) -> Tuple[TraceResult, str]:
    """Scripting entry: trace parameter ``parameter_index`` (from 0) of what is at ``address``.

    ``address`` is a call (its callee is traced), an import or extern symbol
    or IAT entry, or a function start.  Settings give the defaults; ``depth``
    overrides the Wrapper Levels setting.  Returns ``(TraceResult, Markdown
    report)``; nothing is shown.
    """
    if bv is None:
        raise ValueError("run_query needs a BinaryView")
    if isinstance(address, bool) or not isinstance(address, int):
        raise TypeError("address must be an integer")
    if isinstance(parameter_index, bool) or not isinstance(parameter_index, int) or \
            not 0 <= parameter_index < MAX_PARAMETER:
        raise ValueError(f"parameter_index must be an integer from 0 to {MAX_PARAMETER - 1}")
    options = Options.from_settings(bv)
    if depth is not None:
        if isinstance(depth, bool) or not isinstance(depth, int) or not 0 <= depth <= 16:
            raise ValueError("depth must be an integer from 0 to 16")
        options = dataclasses.replace(options, max_depth=depth)
    options = dataclasses.replace(options, tag=bool(tag), comment=bool(comment))
    target = adapter.target_at(bv, address)
    if target is None:
        raise ValueError(f"no call, import or function start at {address:#x}")
    params, _varargs = adapter.prototype(bv, target)
    param = params[parameter_index] if parameter_index < len(params) else adapter.unknown_param(bv, parameter_index)
    outcome = execute(bv, Query(target, param, options, save_to or ""))
    return outcome.result, outcome.markdown


# --------------------------------------------------------------------------- tasks


def _view_key(bv: Any) -> object:
    session = getattr(getattr(bv, "file", None), "session_id", None)
    return ("session", session) if isinstance(session, int) else ("object", id(bv))


def _launch(bv: Any, task: "_Task") -> Optional["_Task"]:
    """Start ``task`` unless another task of this plugin is running on ``bv``."""
    key = _view_key(bv)
    with _RUNNING_LOCK:
        busy = key in _RUNNING
        if not busy:
            _RUNNING.add(key)
    if busy:
        _notify(f"{MENU} is already running on {_file_name(bv)}. Wait for it to finish (or cancel it in the status "
                "bar) and try again.", level="warn")
        return None
    task.guard = key
    try:
        task.start()
    except Exception:
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        raise
    return task


class _Task(bn.BackgroundTaskThread):
    """A cancellable background task that reports failures and releases the per-view guard."""

    def __init__(self, bv: Any, label: str) -> None:
        super().__init__(f"{MENU}: {label}", True)
        self.bv = bv
        self.guard: Optional[object] = None
        self.completed = False

    def _set_progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _is_cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            self._run()
        except AnalysisCancelled:
            adapter.log("warn", "cancelled; nothing was changed")
        except Exception:
            adapter.log("error", f"{type(self).__name__} failed:\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, "The command failed; the details are in the log.", error=True)
        finally:
            if self.guard is not None:
                with _RUNNING_LOCK:
                    _RUNNING.discard(self.guard)

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


class TraceTask(_Task):
    def __init__(self, bv: Any, query: Query) -> None:
        super().__init__(bv, f"tracing {query.target.name} {query.param.label}")
        self.query = query
        self.outcome: Optional[Outcome] = None

    def _run(self) -> None:
        outcome = execute(self.bv, self.query, should_cancel=self._is_cancelled, progress=self._set_progress)
        self.outcome = outcome
        result = outcome.result
        title = f"{MENU}: {self.query.target.name} {self.query.param.label}"
        adapter.show_report(self.bv, title, outcome.markdown, outcome.plaintext)
        name = f"{self.query.target.name} {self.query.param.label}"
        if result.cancelled or result.truncated:  # rows were left out: say so at warn, with every limit hit
            state = "cancelled, partial result" if result.cancelled else "truncated, partial result"
            adapter.log("warn", f"{name}: at least {len(result.rows)} rows from at least {result.sites_visited} "
                                f"call sites ({state})")
            for warning in result.warnings:
                adapter.log("warn", f"{name}: {warning}")
        else:
            adapter.log("info", f"{name}: {len(result.rows)} rows from {result.sites_visited} call sites (done)")
        self.completed = True


class RemoveTask(_Task):
    def __init__(self, bv: Any) -> None:
        super().__init__(bv, "removing tags and comments")
        self.counts: Tuple[int, int] = (0, 0)

    def _run(self) -> None:
        self.counts = tags, comments = adapter.remove_annotations(self.bv, should_cancel=self._is_cancelled,
                                                                  progress=self._set_progress)
        if tags or comments:
            _notify(f"Removed {tags} Constant Use tags and the [constant-use] lines of {comments} comments in "
                    f"{_file_name(self.bv)}.")
        else:
            _notify(f"No Constant Use tags or [constant-use] comment lines were found in {_file_name(self.bv)}.")
        self.completed = True


# --------------------------------------------------------------------------- the form


def _param_choice(param: ParamInfo) -> str:
    text = param.label
    if param.name and param.name != param.label:
        text += f" {param.name}"
    if param.type_text:
        text += f" ({param.type_text})"
    return _label(text)


def _ask(bv: Any, target: Target, params: List[ParamInfo], varargs: bool, options: Options,
         ask_parameter: bool = True) -> Optional[Tuple[Optional[ParamInfo], Options, str]]:
    """Show the form; ``(parameter, options, save path)`` or None when it was cancelled or invalid."""
    fields: List[Any] = []
    choice = number = None
    if ask_parameter and params:
        labels = [_param_choice(p) for p in params]
        if varargs:
            labels.append(_label("Other (the number below)"))
        choice = bn.ChoiceField(_label("Parameter"), labels, 0)
        fields.append(choice)
    if ask_parameter and (not params or varargs):
        number = bn.IntegerField(_label("Parameter number (from 1)"), len(params) + 1)
        fields.append(number)
    levels = bn.IntegerField(_label("Wrapper levels (0 to 16)"), options.max_depth)
    tag = bn.CheckboxField(_label("Tag call sites"), options.tag)
    comment = bn.CheckboxField(_label("Comment call sites"), options.comment)
    save = bn.SaveFileNameField(_label("Save the table as CSV or JSON (optional)"), SAVE_FILTER,
                                f"{_file_name(bv)}.constant-use.csv")
    fields += [levels, tag, comment, save]
    if not bn.get_form_input(fields, _label(f"{MENU}: {target.name}")):
        return None
    param: Optional[ParamInfo] = None
    if ask_parameter:
        picked = choice.result if choice is not None else None
        if isinstance(picked, int) and not isinstance(picked, bool) and 0 <= picked < len(params):
            param = params[picked]
        else:
            value = number.result if number is not None else None
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_PARAMETER:
                _notify(f"The parameter number must be from 1 to {MAX_PARAMETER}.", level="error")
                return None
            param = params[value - 1] if value - 1 < len(params) else adapter.unknown_param(bv, value - 1)
    depth = levels.result
    if isinstance(depth, bool) or not isinstance(depth, int) or not 0 <= depth <= 16:
        _notify("Wrapper levels must be from 0 to 16.", level="error")
        return None
    chosen = dataclasses.replace(options, max_depth=depth, tag=bool(tag.result), comment=bool(comment.result))
    path = save.result if isinstance(save.result, str) else ""
    return param, chosen, path.strip()


def _ask_and_launch(bv: Any, target: Target, command: str) -> Optional[TraceTask]:
    if not adapter.ui_enabled():
        _no_ui(command)
        return None
    params, varargs = adapter.prototype(bv, target)
    answer = _ask(bv, target, params, varargs, Options.from_settings(bv))
    if answer is None:
        return None
    param, options, path = answer
    return _launch(bv, TraceTask(bv, Query(target, param, options, path)))  # type: ignore[arg-type,return-value]


# --------------------------------------------------------------------------- commands


def _safe(action: Callable) -> Callable:
    @functools.wraps(action)
    def wrapper(*args):
        try:
            return action(*args)
        except Exception as exc:
            adapter.log("error", f"{action.__name__} failed: {exc}\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, str(exc), error=True)
            return None
    return wrapper


def _safe_check(check: Callable) -> Callable:
    @functools.wraps(check)
    def wrapper(*args) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False
    return wrapper


def values_for_function(bv: Any, func: Any) -> Optional[TraceTask]:
    """Command: the values passed to a parameter of the current function."""
    if bv is None or func is None:
        raise ValueError("Values Passed to This Function needs a view and a function")
    return _ask_and_launch(bv, adapter.function_target(func), "Values Passed to This Function")


def values_at_address(bv: Any, address: Any) -> Optional[TraceTask]:
    """Command: the values passed to a parameter of the callee of the call here, or of the import or function here."""
    if bv is None or address is None:
        raise ValueError("Values Passed at Call or Import needs a view and an address")
    target = adapter.target_at(bv, int(address))
    if target is None:
        _notify(f"There is no call, import or function start at {int(address):#x}.", level="warn")
        return None
    return _ask_and_launch(bv, target, "Values Passed at Call or Import")


def values_at_line(bv: Any, instr: Any) -> Optional[TraceTask]:
    """Command: the values of a variable read at the current High Level IL line."""
    if bv is None or instr is None:
        raise ValueError("Values of Variable at This Line needs a view and a High Level IL instruction")
    if not adapter.ui_enabled():
        _no_ui("Values of Variable at This Line")
        return None
    variables = adapter.hlil_variables(instr)
    if not variables:
        _notify("This line reads no variables; pick a line that uses the variable.", level="warn")
        return None
    names = [_label(getattr(var, "name", "") or "?") for var in variables]
    picked = bn.get_choice_input(_label("Variable"), MENU, names)
    if picked is None or not 0 <= picked < len(variables):
        return None
    try:
        start = adapter.hlil_start(instr, variables[picked])
    except ValueError as exc:
        _notify(str(exc), level="warn")
        return None
    if start.param_index is not None:
        # A parameter the line's IL does not read (folded by High Level IL): labelled as the function's
        # parameter, traced from its entry value at the line like any other read, so Wrapper Levels counts
        # the callers the same way.
        func = bv.get_function_at(start.function_key)
        target = adapter.function_target(func) if func is not None else \
            Target(start.function_key, start.function_name, "function", start.function_key)
        params, _varargs = adapter.prototype(bv, target)
        index = start.param_index
        param = params[index] if index < len(params) else adapter.unknown_param(bv, index)
    else:
        target = Target(start.function_key, f"{start.function_name}@{start.address:#x}", "variable", start.address)
        param = ParamInfo(0, start.variable, "", 0, False, False, "", (), True, start.variable)
    answer = _ask(bv, target, [], False, Options.from_settings(bv), ask_parameter=False)
    if answer is None:
        return None
    _param, options, path = answer
    query = Query(target, param, options, path, start)
    return _launch(bv, TraceTask(bv, query))  # type: ignore[return-value]


def remove_command(bv: Any) -> Optional[RemoveTask]:
    """Command: remove every Constant Use tag and [constant-use] comment line (asks first; one undo step)."""
    if bv is None:
        raise ValueError("Remove Tags and Comments needs a view")
    if adapter.ui_enabled():
        answer = bn.show_message_box(MENU, "Remove every Constant Use tag and [constant-use] comment line from this "
                                     "view? Other tags and comment text are kept, and Undo restores them.",
                                     bn.MessageBoxButtonSet.YesNoButtonSet, bn.MessageBoxIcon.QuestionIcon)
        if answer != bn.MessageBoxButtonResult.YesButton:
            return None
    return _launch(bv, RemoveTask(bv))  # type: ignore[return-value]


def _has_view(bv: Any) -> bool:
    return bv is not None


def _has_function(bv: Any, func: Any) -> bool:
    return bv is not None and func is not None


def _has_address(bv: Any, address: Any) -> bool:
    return bv is not None and address is not None


def _has_instruction(bv: Any, instr: Any) -> bool:
    return bv is not None and instr is not None


COMMANDS = (
    ("register_for_function", "Values Passed to This Function...",
     "List the values passed to a parameter of this function at every call site", values_for_function, _has_function),
    ("register_for_address", "Values Passed at Call or Import...",
     "List the values passed to a parameter of the function called here, or of the import or function here",
     values_at_address, _has_address),
    ("register_for_high_level_il_instruction", "Values of Variable at This Line...",
     "List the values of a variable read at this line, followed into the callers", values_at_line, _has_instruction),
    ("register", "Remove Tags and Comments", "Remove every Constant Use tag and [constant-use] comment line",
     remove_command, _has_view),
)


def register() -> None:
    """Register settings and commands once; later calls do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    try:
        _register_settings()
    except Exception as exc:  # the commands work with the defaults; do not lose them over a settings problem
        adapter.log("warn", f"the settings could not be registered ({exc}); their defaults are used")
    for method, name, description, action, check in COMMANDS:
        getattr(bn.PluginCommand, method)(f"{MENU}\\{name}", description, _safe(action), _safe_check(check))
