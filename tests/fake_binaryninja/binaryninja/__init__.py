"""Offline stand-in for the parts of the Binary Ninja Python API used by Constant Use (tests only).

Signatures follow the real API (checked against Binary Ninja 6.0's Python
sources by ``tests/test_api_conformance.py`` when an installation is present)
so that wrong argument lists fail here as they would in the product.  The
behaviour that matters to the plugin is modelled the way the real API
behaves:

* ``PossibleValueSet`` sets only the attributes of its own type, so reading
  ``.value`` of a value set raises ``AttributeError`` as in the real class;
* MLIL instructions expose only the operands of their operation (an operand
  the operation does not have raises ``AttributeError``);
* ``MediumLevelILFunction.get_ssa_var_definition`` returns None for version 0;
* ``HighLevelILInstruction.mlil``/``mlils`` return MLIL SSA expressions (as
  ``highlevelil.py`` builds them in ``medium_level_il.ssa_form``), and
  ``ssa_form`` of an expression that is already SSA raises, because Binary
  Ninja maps its index through the wrong function;
* ``LowLevelILInstruction.mlils`` return non-SSA MLIL, and an address may
  lift to several LLIL instructions (``Function.get_llils_at``; ``get_llil_at``
  returns only the first);
* the ``constant`` (and an extern pointer's ``offset``) of ``MLIL_CONST``,
  ``MLIL_CONST_PTR``, ``MLIL_IMPORT`` and ``MLIL_EXTERN_PTR`` is signed, as
  ``MediumLevelILInstruction._get_int`` returns it, so an address with the top
  bit set comes back negative;
* ``BinaryView.read`` raises ``ValueError`` for a negative address or length,
  while the other address queries take an address as the ``c_ulonglong`` of
  the core call does (a negative address wraps around);
* ``Function.llil_if_available`` is None unless a test sets the function's
  LLIL basic blocks (``Function.is_thunk`` is still a plain flag here);
* ``Function.add_tag`` does nothing when the tag type does not exist;
* an exception inside ``BinaryView.undoable_transaction`` reverts the comments
  and tags changed inside it, and so does ``revert_undo_actions``.

Module-level lists record what the plugin did; ``reset()`` clears every piece
of shared state between tests.  ``tests/ilgraph.py`` builds MLIL SSA functions
on top of these classes.
"""

from __future__ import annotations

import enum
import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

FAKE = True
_U64 = (1 << 64) - 1


def _u64(addr: int) -> int:
    """An address as the ``c_ulonglong`` argument of a core call sees it (negative values wrap around)."""
    return addr & _U64 if isinstance(addr, int) else addr


def _get_int(value: Any) -> Any:
    """``MediumLevelILInstruction._get_int``: the 64-bit operand read as a signed integer."""
    if isinstance(value, int) and not isinstance(value, bool):
        return (value & ((1 << 63) - 1)) - (value & (1 << 63))
    return value

# --------------------------------------------------------------------------- enums (names and values of the public API)


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class RegisterValueType(enum.IntEnum):
    UndeterminedValue = 0
    EntryValue = 1
    ConstantValue = 2
    ConstantPointerValue = 3
    ExternalPointerValue = 4
    StackFrameOffset = 5
    ReturnAddressValue = 6
    ImportedAddressValue = 7
    ResultPointerValue = 8
    ParameterPointerValue = 9
    SignedRangeValue = 10
    UnsignedRangeValue = 11
    LookupTableValue = 12
    InSetOfValues = 13
    NotInSetOfValues = 14
    ConstantDataValue = 32768
    ConstantDataZeroExtendValue = 32769
    ConstantDataSignExtendValue = 32770
    ConstantDataAggregateValue = 32771


class FunctionGraphType(enum.IntEnum):
    InvalidILViewType = -1
    NormalFunctionGraph = 0
    LowLevelILFunctionGraph = 1
    MediumLevelILFunctionGraph = 4
    MediumLevelILSSAFormFunctionGraph = 5
    MappedMediumLevelILFunctionGraph = 6
    MappedMediumLevelILSSAFormFunctionGraph = 7
    HighLevelILFunctionGraph = 8


class LowLevelILOperation(enum.IntEnum):
    LLIL_NOP = 0
    LLIL_SET_REG = 1
    LLIL_JUMP = 54
    LLIL_JUMP_TO = 55
    LLIL_CALL = 56
    LLIL_CALL_STACK_ADJUST = 57
    LLIL_TAILCALL = 58
    LLIL_RET = 59
    LLIL_GOTO = 62


class MediumLevelILOperation(enum.IntEnum):
    MLIL_NOP = 0
    MLIL_SET_VAR = 1
    MLIL_LOAD = 6
    MLIL_VAR = 10
    MLIL_VAR_FIELD = 11
    MLIL_ADDRESS_OF = 13
    MLIL_ADDRESS_OF_FIELD = 14
    MLIL_CONST = 17
    MLIL_CONST_DATA = 18
    MLIL_CONST_PTR = 19
    MLIL_EXTERN_PTR = 20
    MLIL_FLOAT_CONST = 21
    MLIL_IMPORT = 22
    MLIL_ADD = 23
    MLIL_SUB = 25
    MLIL_AND = 27
    MLIL_SX = 50
    MLIL_ZX = 51
    MLIL_LOW_PART = 52
    MLIL_JUMP = 53
    MLIL_CALL = 56
    MLIL_CALL_UNTYPED = 57
    MLIL_SEPARATE_PARAM_LIST = 59
    MLIL_SHARED_PARAM_SLOT = 60
    MLIL_RET = 64
    MLIL_SYSCALL = 81
    MLIL_TAILCALL = 83
    MLIL_TAILCALL_UNTYPED = 84
    MLIL_SET_VAR_SSA = 114
    MLIL_SET_VAR_SSA_FIELD = 115
    MLIL_SET_VAR_ALIASED = 117
    MLIL_VAR_SSA = 119
    MLIL_VAR_SSA_FIELD = 120
    MLIL_VAR_ALIASED = 121
    MLIL_VAR_ALIASED_FIELD = 122
    MLIL_CALL_SSA = 126
    MLIL_CALL_UNTYPED_SSA = 127
    MLIL_SYSCALL_SSA = 128
    MLIL_SYSCALL_UNTYPED_SSA = 129
    MLIL_TAILCALL_SSA = 130
    MLIL_TAILCALL_UNTYPED_SSA = 131
    MLIL_LOAD_SSA = 139
    MLIL_VAR_PHI = 146


class VariableSourceType(enum.IntEnum):
    StackVariableSourceType = 0
    RegisterVariableSourceType = 1
    FlagVariableSourceType = 2
    CompositeReturnValueSourceType = 3
    CompositeParameterSourceType = 4


class TypeClass(enum.IntEnum):
    VoidTypeClass = 0
    BoolTypeClass = 1
    IntegerTypeClass = 2
    FloatTypeClass = 3
    StructureTypeClass = 4
    EnumerationTypeClass = 5
    PointerTypeClass = 6
    ArrayTypeClass = 7
    FunctionTypeClass = 8
    VarArgsTypeClass = 9
    ValueTypeClass = 10
    NamedTypeReferenceClass = 11
    WideCharTypeClass = 12


class StringType(enum.IntEnum):
    AsciiString = 0
    Utf16String = 1
    Utf32String = 2
    Utf8String = 3


class AnalysisState(enum.IntEnum):
    InitialState = 0
    HoldState = 1
    IdleState = 2
    DiscoveryState = 3
    DisassembleState = 4
    AnalyzeState = 5
    ExtendedAnalyzeState = 6


# --------------------------------------------------------------------------- shared recorder state

LOG: List[tuple] = []  # (level, text, logger)
MESSAGES: List[tuple] = []  # (title, text, buttons, icon)
REPORTS: List[tuple] = []  # (view or None, title, contents, plaintext)
PROMPTS: List[tuple] = []  # (function name, args)
FORMS: List[dict] = []  # {"title", "fields"} after the answer was applied
RESPONSES: Dict[str, List[Any]] = {}
STATE: Dict[str, Any] = {"ui": False, "cancel_after": None}


def queue_response(function: str, *values: Any) -> None:
    """Script the next answers of an interaction function (FIFO per function)."""
    RESPONSES.setdefault(function, []).extend(values)


def _answer(function: str, args: tuple, default: Any = None) -> Any:
    PROMPTS.append((function, args))
    queue = RESPONSES.get(function)
    value = queue.pop(0) if queue else default
    if isinstance(value, BaseException):
        raise value
    return value


def set_ui(enabled: bool) -> None:
    STATE["ui"] = bool(enabled)


def cancel_after(polls: Optional[int]) -> None:
    """Make every background task report ``cancelled`` after ``polls`` reads of ``task.cancelled``."""
    STATE["cancel_after"] = polls


def reset() -> None:
    LOG.clear()
    MESSAGES.clear()
    REPORTS.clear()
    PROMPTS.clear()
    FORMS.clear()
    RESPONSES.clear()
    STATE["ui"] = False
    STATE["cancel_after"] = None
    PluginCommand.reset()
    Settings.reset()


# --------------------------------------------------------------------------- logging


def log_debug(text: Any, logger: str = "") -> None:
    LOG.append(("debug", str(text), logger))


def log_info(text: Any, logger: str = "") -> None:
    LOG.append(("info", str(text), logger))


def log_warn(text: Any, logger: str = "") -> None:
    LOG.append(("warn", str(text), logger))


def log_error(text: Any, logger: str = "") -> None:
    LOG.append(("error", str(text), logger))


def logs(level: Optional[str] = None) -> List[str]:
    """Test helper: the logged texts (of one level)."""
    return [text for lvl, text, _logger in LOG if level is None or lvl == level]


# --------------------------------------------------------------------------- plugin commands


class PluginCommand:
    registered: List[Dict[str, Any]] = []

    @classmethod
    def reset(cls) -> None:
        cls.registered = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("PluginCommand registration needs (str, str, callable[, callable])")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append({"kind": kind, "name": name, "description": description, "action": action,
                               "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable,
                             is_valid: Optional[Callable] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Callable,
                              is_valid: Optional[Callable] = None) -> None:
        cls._add("function", name, description, action, is_valid)

    @classmethod
    def register_for_high_level_il_instruction(cls, name: str, description: str, action: Callable,
                                               is_valid: Optional[Callable] = None) -> None:
        cls._add("hlil_instruction", name, description, action, is_valid)

    @classmethod
    def find(cls, name: str) -> Dict[str, Any]:
        matches = [c for c in cls.registered if c["name"] == name]
        if len(matches) != 1:
            raise KeyError(f"{len(matches)} commands named {name!r}")
        return matches[0]


# --------------------------------------------------------------------------- settings


class Settings:
    """Dict-backed settings; values are stored per (key, resource id)."""

    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[tuple, Any] = {}
    fail_registration = False

    def __init__(self, instance_id: Optional[str] = None, handle: Any = None) -> None:
        self.instance_id = instance_id or "default"

    @classmethod
    def reset(cls) -> None:
        cls._groups = {}
        cls._schema = {}
        cls._values = {}
        cls.fail_registration = False

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        if Settings.fail_registration:
            return False
        props = json.loads(properties)
        group = key.split(".", 1)[0]
        if group not in self._groups or "." not in key:
            return False
        for required in ("title", "type", "description"):
            if required not in props:
                raise ValueError(f"setting {key} lacks {required!r}")
        if props["type"] not in ("array", "boolean", "number", "string", "object"):
            raise ValueError(f"setting {key} has an invalid type")
        if props["type"] == "number" and not (props.get("minValue", 0) <= props.get("default", 0)
                                              <= props.get("maxValue", 1 << 53)):
            raise ValueError(f"setting {key}: the default is out of range")
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    @staticmethod
    def _resource_id(resource: Any) -> Any:
        return None if resource is None else id(resource)

    def _get(self, key: str, resource: Any, expected: str) -> Any:
        props = self._schema[key]
        if props["type"] != expected:
            raise TypeError(f"{key} is a {props['type']} setting, not {expected}")
        for scope in (self._resource_id(resource), None):
            if (key, scope) in self._values:
                return self._values[(key, scope)]
        return props.get("default")

    def _set(self, key: str, value: Any, resource: Any, expected: str) -> bool:
        if self._schema.get(key, {}).get("type") != expected:
            raise TypeError(f"{key} is not a {expected} setting")
        self._values[(key, self._resource_id(resource))] = value
        return True

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource, "boolean"))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, resource, "number"))

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource, "boolean")

    def set_integer(self, key: str, value: int, resource: Any = None,
                    scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value), resource, "number")


# --------------------------------------------------------------------------- background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self._progress_text = initial_progress_text
        self.can_cancel = can_cancel
        self._cancel_flag = False
        self.finished = False
        self.cancel_polls = 0
        self.progress_history: List[str] = [initial_progress_text]

    @property
    def progress(self) -> str:
        return self._progress_text

    @progress.setter
    def progress(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("progress text must be a str")
        self._progress_text = value
        self.progress_history.append(value)

    @property
    def cancelled(self) -> bool:
        self.cancel_polls += 1
        limit = STATE["cancel_after"]
        if limit is not None and self.cancel_polls > limit:
            self._cancel_flag = True
        return self._cancel_flag

    @cancelled.setter
    def cancelled(self, value: bool) -> None:
        self._cancel_flag = bool(value)

    def finish(self) -> None:
        self.finished = True

    def cancel(self) -> None:
        self._cancel_flag = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests can inspect the outcome right away."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)
        self.started = False

    def run(self) -> None:
        pass

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Can not call run more than once per thread")
        self.started = True
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        return None


# --------------------------------------------------------------------------- interaction


def core_ui_enabled() -> bool:
    return bool(STATE["ui"])


class LabelField:
    def __init__(self, text: str) -> None:
        self.text = text


class SeparatorField:
    pass


class _InputField:
    def __init__(self, prompt: str, default: Any = None) -> None:
        self.prompt = prompt
        self.default = default
        self.result: Any = None

    def _accept(self, value: Any) -> Any:
        return value

    def _default_result(self) -> Any:
        return self.default


class ChoiceField(_InputField):
    def __init__(self, prompt: str, choices: List[str], default: Optional[int] = None) -> None:
        _InputField.__init__(self, prompt, default)
        for choice in choices:
            choice.encode("charmap")  # the real field encodes every choice with the 'charmap' codec
        self.choices = list(choices)

    def _accept(self, value: Any) -> Any:
        if type(value) is not int or not 0 <= value < len(self.choices):
            raise ValueError(f"ChoiceField answers must be an index below {len(self.choices)}")
        return value

    def _default_result(self) -> Any:
        return 0 if self.default is None else self.default


class IntegerField(_InputField):
    def __init__(self, prompt: str, default: Optional[int] = None) -> None:
        _InputField.__init__(self, prompt, default)

    def _accept(self, value: Any) -> Any:
        if type(value) is not int:
            raise TypeError("IntegerField answers must be int")
        return value

    def _default_result(self) -> Any:
        return 0 if self.default is None else self.default


class CheckboxField(_InputField):
    def __init__(self, prompt: str, default: Optional[bool]) -> None:
        _InputField.__init__(self, prompt, default)

    def _accept(self, value: Any) -> Any:
        if type(value) is not bool:
            raise TypeError("CheckboxField answers must be bool")
        return value

    def _default_result(self) -> Any:
        return bool(self.default)


class SaveFileNameField(_InputField):
    def __init__(self, prompt: str, ext: str = "", default_name: str = "", default: Optional[str] = None) -> None:
        _InputField.__init__(self, prompt, default)
        self.ext = ext
        self.default_name = default_name

    def _accept(self, value: Any) -> Any:
        if not isinstance(value, str):
            raise TypeError("SaveFileNameField answers must be str")
        return value

    def _default_result(self) -> Any:
        return "" if self.default is None else self.default


def get_form_input(fields: List[Any], title: str) -> bool:
    """Answer with ``queue_response("get_form_input", answer)``.

    ``True`` accepts every default, ``False``/``None`` cancels, a list gives
    one value per input field (``...`` keeps a field's default), a dict maps
    prompts to values and a callable receives the fields and returns one of
    those.  Like the real API, results are set on the fields.
    """
    for item in fields:
        if not (item is None or isinstance(item, (str, LabelField, SeparatorField, _InputField))):
            raise TypeError(f"get_form_input does not support {type(item).__name__}")
    inputs = [item for item in fields if isinstance(item, _InputField)]
    answer = _answer("get_form_input", (title, [getattr(item, "prompt", item) for item in fields]), False)
    if callable(answer):
        answer = answer(list(fields))
    FORMS.append({"title": title, "fields": list(fields)})
    if answer is False or answer is None:
        return False
    if answer is True:
        values: List[Any] = [...] * len(inputs)
    elif isinstance(answer, dict):
        unknown = set(answer) - {item.prompt for item in inputs}
        if unknown:
            raise KeyError(f"the form has no fields {sorted(unknown)}")
        values = [answer.get(item.prompt, ...) for item in inputs]
    elif isinstance(answer, (list, tuple)):
        if len(answer) != len(inputs):
            raise ValueError(f"the form has {len(inputs)} input fields, but {len(answer)} answers were queued")
        values = list(answer)
    else:
        raise TypeError("a form answer must be True, False, None, a list, a dict or a callable")
    for item, value in zip(inputs, values):
        item.result = item._default_result() if value is ... else item._accept(value)
    return True


def get_choice_input(prompt: str, title: str, choices: List[str]) -> Optional[int]:
    for choice in choices:
        choice.encode("charmap")
    return _answer("get_choice_input", (prompt, title, list(choices)))


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text, buttons, icon))
    ok = buttons == MessageBoxButtonSet.OKButtonSet
    default = MessageBoxButtonResult.OKButton if ok else MessageBoxButtonResult.YesButton
    return _answer("show_message_box", (title, text), default)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((None, title, contents, plaintext))


# --------------------------------------------------------------------------- values


@dataclass(frozen=True)
class RegisterValue:
    value: int
    offset: int = 0
    type: RegisterValueType = RegisterValueType.UndeterminedValue
    confidence: int = 255
    size: int = 0


def undetermined() -> RegisterValue:
    return RegisterValue(0, 0, RegisterValueType.UndeterminedValue)


def const_value(value: int, kind: RegisterValueType = RegisterValueType.ConstantValue) -> RegisterValue:
    return RegisterValue(value, 0, kind)


@dataclass(frozen=True, eq=False)
class ConstantData(RegisterValue):
    function: Any = None


@dataclass(frozen=True)
class ValueRange:
    start: int
    end: int
    step: int


@dataclass(frozen=True)
class LookupTableEntry:
    from_values: List[int]
    to_value: int


class PossibleValueSet:
    """Like the real class, only the attributes of the set's own type exist."""

    def __init__(self, arch: Any = None, value: Any = None) -> None:
        self._type = RegisterValueType.UndeterminedValue

    @property
    def type(self) -> RegisterValueType:
        return self._type

    @property
    def value(self) -> int:
        return self._value  # AttributeError for types without a value, as in Binary Ninja

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def ranges(self) -> List[ValueRange]:
        return self._ranges

    @property
    def mapping(self) -> Dict[int, int]:
        return self._mapping

    @property
    def values(self) -> set:
        return self._values

    @property
    def count(self) -> int:
        return self._count

    @staticmethod
    def _of(kind: RegisterValueType, **fields: Any) -> "PossibleValueSet":
        result = PossibleValueSet()
        result._type = kind
        for name, item in fields.items():
            setattr(result, f"_{name}", item)
        return result

    @staticmethod
    def undetermined() -> "PossibleValueSet":
        return PossibleValueSet()

    @staticmethod
    def constant(value: int) -> "PossibleValueSet":
        return PossibleValueSet._of(RegisterValueType.ConstantValue, value=value)

    @staticmethod
    def constant_ptr(value: int) -> "PossibleValueSet":
        return PossibleValueSet._of(RegisterValueType.ConstantPointerValue, value=value)

    @staticmethod
    def stack_frame_offset(offset: int) -> "PossibleValueSet":
        return PossibleValueSet._of(RegisterValueType.StackFrameOffset, offset=offset)

    @staticmethod
    def signed_range_value(ranges: List[ValueRange]) -> "PossibleValueSet":
        return PossibleValueSet._of(RegisterValueType.SignedRangeValue, ranges=list(ranges), offset=0,
                                    count=len(ranges))

    @staticmethod
    def unsigned_range_value(ranges: List[ValueRange]) -> "PossibleValueSet":
        return PossibleValueSet._of(RegisterValueType.UnsignedRangeValue, ranges=list(ranges), offset=0,
                                    count=len(ranges))

    @staticmethod
    def in_set_of_values(values: Iterable[int]) -> "PossibleValueSet":
        members = set(values)
        return PossibleValueSet._of(RegisterValueType.InSetOfValues, values=members, count=len(members))

    @staticmethod
    def not_in_set_of_values(values: Iterable[int]) -> "PossibleValueSet":
        members = set(values)
        return PossibleValueSet._of(RegisterValueType.NotInSetOfValues, values=members, count=len(members))

    @staticmethod
    def lookup_table_value(lookup_table: List[LookupTableEntry], mapping: Dict[int, int]) -> "PossibleValueSet":
        return PossibleValueSet._of(RegisterValueType.LookupTableValue, table=list(lookup_table),
                                    mapping=dict(mapping), count=len(lookup_table))

    @staticmethod
    def of_type(kind: RegisterValueType, **fields: Any) -> "PossibleValueSet":
        """Test helper: any other type (EntryValue, ReturnAddressValue, ImportedAddressValue, ...)."""
        return PossibleValueSet._of(kind, **fields)

    def __repr__(self) -> str:
        return f"<pvs {self._type.name}>"


# --------------------------------------------------------------------------- variables


class Variable:
    """Equal when source type, index and storage are (like the real dataclass); the name lives in the function."""

    def __init__(self, func: Any, source_type: Any, index: int, storage: int) -> None:
        self._function = func
        self._source_type = int(source_type)
        self.index = index
        self.storage = storage

    @property
    def source_type(self) -> VariableSourceType:
        return VariableSourceType(self._source_type)

    @property
    def identifier(self) -> int:
        return (self._source_type << 62) ^ (self.index << 32) ^ (self.storage & 0xFFFFFFFF)

    @property
    def _identity(self) -> Tuple[int, int, int]:
        return (self._source_type, self.index, self.storage)

    @property
    def function(self) -> Any:
        return self._function

    @property
    def name(self) -> str:
        names = getattr(self._function, "_var_names", {})
        return names.get(self._identity, f"var_{abs(self.storage):x}")

    @property
    def type(self) -> Optional["Type"]:
        """The variable's type in its function (None when the function gives it none, as in Binary Ninja)."""
        types = getattr(self._function, "_var_types", {})
        return types.get(self._identity)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Variable):
            return NotImplemented
        return self._identity == other._identity

    def __hash__(self) -> int:
        return hash(self._identity)

    def __repr__(self) -> str:
        return f"<var {self.name}>"


@dataclass(frozen=True)
class SSAVariable:
    var: Variable
    version: int

    @property
    def name(self) -> str:
        return self.var.name


class ParameterVariables:
    def __init__(self, var_list: List[Variable], confidence: int = 255, func: Any = None) -> None:
        self._vars = list(var_list)
        self._confidence = confidence
        self._func = func

    def __len__(self) -> int:
        return len(self._vars)

    def __iter__(self) -> Iterator[Variable]:
        return iter(list(self._vars))

    def __getitem__(self, idx: int) -> Variable:
        return self._vars[idx]

    @property
    def vars(self) -> List[Variable]:
        return self._vars

    @property
    def confidence(self) -> int:
        return self._confidence


# --------------------------------------------------------------------------- IL


_OPERANDS: Dict[str, Tuple[str, ...]] = {
    "MLIL_CONST": ("constant",), "MLIL_CONST_PTR": ("constant",), "MLIL_IMPORT": ("constant",),
    "MLIL_EXTERN_PTR": ("constant", "offset"), "MLIL_FLOAT_CONST": ("constant",), "MLIL_CONST_DATA": ("constant",),
    "MLIL_ADDRESS_OF": ("src",), "MLIL_ADDRESS_OF_FIELD": ("src", "offset"), "MLIL_VAR_SSA": ("src",),
    "MLIL_VAR_SSA_FIELD": ("src", "offset"), "MLIL_VAR_ALIASED": ("src",), "MLIL_VAR_ALIASED_FIELD": ("src", "offset"),
    "MLIL_ZX": ("src",), "MLIL_SX": ("src",), "MLIL_LOW_PART": ("src",), "MLIL_LOAD_SSA": ("src", "src_memory"),
    "MLIL_LOAD": ("src",), "MLIL_ADD": ("left", "right"), "MLIL_SUB": ("left", "right"), "MLIL_AND": ("left", "right"),
    "MLIL_SET_VAR_SSA": ("dest", "src"), "MLIL_SET_VAR_SSA_FIELD": ("dest", "prev", "offset", "src"),
    "MLIL_SET_VAR_ALIASED": ("dest", "prev", "src"), "MLIL_VAR_PHI": ("dest", "src"),
    "MLIL_CALL_SSA": ("output", "dest", "params", "src_memory"),
    "MLIL_CALL_UNTYPED_SSA": ("output", "dest", "params", "stack"),
    "MLIL_TAILCALL_SSA": ("output", "dest", "params", "src_memory"),
    "MLIL_TAILCALL_UNTYPED_SSA": ("output", "dest", "params", "stack"),
    "MLIL_SYSCALL_SSA": ("output", "params", "src_memory"), "MLIL_SYSCALL_UNTYPED_SSA": ("output", "params", "stack"),
    "MLIL_CALL": ("output", "dest", "params"), "MLIL_CALL_UNTYPED": ("output", "dest", "params", "stack"),
    "MLIL_TAILCALL": ("output", "dest", "params"), "MLIL_TAILCALL_UNTYPED": ("output", "dest", "params", "stack"),
    "MLIL_SYSCALL": ("output", "params"), "MLIL_SET_VAR": ("dest", "src"), "MLIL_VAR": ("src",),
    "MLIL_JUMP": ("dest",), "MLIL_RET": ("src",), "MLIL_NOP": (),
    "MLIL_SEPARATE_PARAM_LIST": ("params",), "MLIL_SHARED_PARAM_SLOT": ("params",),
}
_SIGNED_CONSTANT_OPS = frozenset({MediumLevelILOperation.MLIL_CONST, MediumLevelILOperation.MLIL_CONST_PTR,
                                  MediumLevelILOperation.MLIL_IMPORT, MediumLevelILOperation.MLIL_EXTERN_PTR})
"""Operations whose ``constant`` (and ``offset``) the real API reads with ``_get_int`` (signed)."""


class MediumLevelILInstruction:
    """One MLIL expression: ``operation``, ``size``, ``address`` and only the operands of its operation."""

    def __init__(self, function: "MediumLevelILFunction", operation: MediumLevelILOperation, size: int,
                 address: int, operands: Dict[str, Any], value: Optional[RegisterValue] = None,
                 possible_values: Optional[PossibleValueSet] = None) -> None:
        names = _OPERANDS[operation.name]
        unknown = set(operands) - set(names)
        if unknown:
            raise TypeError(f"{operation.name} has no operands {sorted(unknown)}")
        self.function = function
        self._operation = operation
        self._size = size
        self._address = address
        self._operands = dict(operands)
        self._value = value
        self._possible = possible_values
        self.expr_index = function._add(self)
        self.instr_index = self.expr_index
        self._ssa: Optional[MediumLevelILInstruction] = None
        self.raise_on: Dict[str, BaseException] = {}

    def __getattr__(self, name: str) -> Any:
        operands = self.__dict__.get("_operands", {})
        if name in operands:
            failure = self.__dict__.get("raise_on", {}).get(name)
            if failure is not None:
                raise failure
            if name in ("constant", "offset") and self.__dict__.get("_operation") in _SIGNED_CONSTANT_OPS:
                return _get_int(operands[name])
            return operands[name]
        raise AttributeError(f"{type(self).__name__} ({self.__dict__.get('_operation')!r}) has no attribute {name!r}")

    @property
    def operation(self) -> MediumLevelILOperation:
        return self._operation

    @property
    def operands(self) -> List[Any]:
        """The operands in the order of the real ``detailed_operands`` (``raise_on["operands"]`` makes it raise)."""
        failure = self.raise_on.get("operands")
        if failure is not None:
            raise failure
        return [getattr(self, name) for name in _OPERANDS[self._operation.name] if name in self._operands]

    @property
    def size(self) -> int:
        return self._size

    @property
    def address(self) -> int:
        return self._address

    @property
    def value(self) -> RegisterValue:
        failure = self.raise_on.get("value")
        if failure is not None:
            raise failure
        return self._value if self._value is not None else undetermined()

    @property
    def possible_values(self) -> PossibleValueSet:
        failure = self.raise_on.get("possible_values")
        if failure is not None:
            raise failure
        return self._possible if self._possible is not None else PossibleValueSet()

    @property
    def ssa_form(self) -> "MediumLevelILInstruction":
        if self.function._is_ssa:
            raise RuntimeError("ssa_form of an MLIL SSA expression is not defined (Binary Ninja maps its index "
                               "through the SSA function)")
        return self._ssa if self._ssa is not None else self

    @property
    def vars_read(self) -> List[Any]:
        """Like the real classes: a call reads its parameters, an assignment and a phi their sources."""
        operation = self._operation.name
        if "CALL" in operation:
            names: Tuple[str, ...] = ("params",)
        elif operation.startswith("MLIL_SET_VAR") or operation == "MLIL_VAR_PHI":
            names = ("src",)
        else:
            names = _OPERANDS[operation]
        found: List[Any] = []
        for name in names:
            item = self._operands.get(name)
            for entry in item if isinstance(item, list) else [item]:
                if isinstance(entry, (SSAVariable, Variable)):
                    found.append(entry)
                elif isinstance(entry, MediumLevelILInstruction):
                    found.extend(entry.vars_read)
        return found

    def __repr__(self) -> str:
        return f"<mlil {self._operation.name} @ {self._address:#x}>"


class MediumLevelILFunction:
    def __init__(self, source_function: Any, ssa: bool = False) -> None:
        self._source_function = source_function
        self._is_ssa = ssa
        self._exprs: List[MediumLevelILInstruction] = []
        self._ssa_form: Optional[MediumLevelILFunction] = None
        self._non_ssa_form: Optional[MediumLevelILFunction] = None
        self.definitions: Dict[SSAVariable, MediumLevelILInstruction] = {}
        self.var_values: Dict[SSAVariable, RegisterValue] = {}
        self.fail_definitions: Optional[BaseException] = None

    def _add(self, expr: MediumLevelILInstruction) -> int:
        self._exprs.append(expr)
        return len(self._exprs) - 1

    @property
    def source_function(self) -> Any:
        return self._source_function

    @property
    def arch(self) -> Any:
        return self._source_function.arch

    @property
    def ssa_form(self) -> Optional["MediumLevelILFunction"]:
        return self if self._is_ssa else self._ssa_form

    @property
    def non_ssa_form(self) -> Optional["MediumLevelILFunction"]:
        return self._non_ssa_form if self._is_ssa else self

    @property
    def il_form(self) -> FunctionGraphType:
        if self._is_ssa:
            return FunctionGraphType.MediumLevelILSSAFormFunctionGraph
        return FunctionGraphType.MediumLevelILFunctionGraph

    def get_ssa_var_definition(self, ssa_var: Any) -> Optional[MediumLevelILInstruction]:
        if not isinstance(ssa_var, SSAVariable):
            raise ValueError("Expected SSAVariable")
        if self.fail_definitions is not None:
            raise self.fail_definitions
        if ssa_var.version == 0:
            return None
        return self.definitions.get(ssa_var)

    def get_ssa_var_value(self, ssa_var: SSAVariable) -> RegisterValue:
        if ssa_var.version == 0 and ssa_var not in self.var_values:
            return RegisterValue(0, 0, RegisterValueType.EntryValue)
        return self.var_values.get(ssa_var, undetermined())


class LowLevelILInstruction:
    def __init__(self, function: Any, address: int, mlils: Sequence[MediumLevelILInstruction],
                 operation: LowLevelILOperation = LowLevelILOperation.LLIL_CALL) -> None:
        for mlil in mlils:
            if mlil.function._is_ssa:
                raise TypeError("LowLevelILInstruction.mlils are non-SSA MLIL expressions")
        self.function = function
        self._address = address
        self._mlils = list(mlils)
        self._operation = operation

    @property
    def address(self) -> int:
        return self._address

    @property
    def operation(self) -> LowLevelILOperation:
        return self._operation

    @property
    def mlils(self) -> List[MediumLevelILInstruction]:
        return list(self._mlils)

    @property
    def mlil(self) -> Optional[MediumLevelILInstruction]:
        return self._mlils[0] if self._mlils else None


class LowLevelILBasicBlock:
    """The LLIL instructions of one basic block; indexing (also negative) as in the real class."""

    def __init__(self, instructions: Sequence[LowLevelILInstruction]) -> None:
        self._instructions = list(instructions)

    def __len__(self) -> int:
        return len(self._instructions)

    def __iter__(self) -> Iterator[LowLevelILInstruction]:
        return iter(list(self._instructions))

    def __getitem__(self, idx: int) -> LowLevelILInstruction:
        size = len(self._instructions)
        if idx >= size or idx < -size:
            raise IndexError("index out of range")
        return self._instructions[idx]


class LowLevelILFunction:
    def __init__(self, source_function: Any, blocks: Sequence[LowLevelILBasicBlock]) -> None:
        self._source_function = source_function
        self._blocks = list(blocks)

    @property
    def source_function(self) -> Any:
        return self._source_function

    @property
    def basic_blocks(self) -> List[LowLevelILBasicBlock]:
        return list(self._blocks)


class HighLevelILFunction:
    def __init__(self, source_function: Any) -> None:
        self._source_function = source_function

    @property
    def source_function(self) -> Any:
        return self._source_function


class HighLevelILInstruction:
    """``mlil`` must be an MLIL SSA expression: Binary Ninja 6.0 maps HLIL to MLIL SSA."""

    def __init__(self, function: HighLevelILFunction, address: int, vars_read: Sequence[Variable],
                 mlil: Optional[MediumLevelILInstruction] = None) -> None:
        if mlil is not None and not mlil.function._is_ssa:
            raise TypeError("HighLevelILInstruction.mlil is an MLIL SSA expression in Binary Ninja 6.0")
        self.function = function
        self._address = address
        self._vars_read = list(vars_read)
        self._mlil = mlil

    @property
    def address(self) -> int:
        return self._address

    @property
    def vars_read(self) -> List[Variable]:
        return list(self._vars_read)

    @property
    def mlil(self) -> Optional[MediumLevelILInstruction]:
        return self._mlil

    @property
    def mlils(self) -> Optional[List[MediumLevelILInstruction]]:
        return [self._mlil] if self._mlil is not None else []


# --------------------------------------------------------------------------- types


@dataclass(frozen=True)
class BoolWithConfidence:
    value: bool
    confidence: int = 255

    def __bool__(self) -> bool:
        return self.value


class Type:
    def __init__(self, type_class: TypeClass, width: int, text: str) -> None:
        self._type_class = type_class
        self._width = width
        self._text = text

    @property
    def type_class(self) -> TypeClass:
        return self._type_class

    @property
    def width(self) -> int:
        return self._width

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f"<type: {self._text}>"


class IntegerType(Type):
    def __init__(self, width: int, sign: bool = True, alternate_name: str = "") -> None:
        super().__init__(TypeClass.IntegerTypeClass, width,
                         alternate_name or f"{'' if sign else 'u'}int{8 * width}_t")
        self._signed = sign

    @property
    def signed(self) -> BoolWithConfidence:
        return BoolWithConfidence(self._signed)


class VoidType(Type):
    def __init__(self) -> None:
        super().__init__(TypeClass.VoidTypeClass, 0, "void")


class PointerType(Type):
    def __init__(self, target: Type, width: int = 8) -> None:
        super().__init__(TypeClass.PointerTypeClass, width, f"{target}*")
        self._target = target

    @property
    def target(self) -> Type:
        return self._target


@dataclass(frozen=True)
class EnumerationMember:
    name: str
    value: Optional[int] = None


class EnumerationType(IntegerType):
    def __init__(self, members: Sequence[EnumerationMember], width: int = 4, sign: bool = False,
                 name: str = "") -> None:
        IntegerType.__init__(self, width, sign, f"enum {name}" if name else "enum")
        self._type_class = TypeClass.EnumerationTypeClass
        self._members = list(members)

    @property
    def members(self) -> List[EnumerationMember]:
        return list(self._members)


class NamedTypeReferenceType(Type):
    def __init__(self, name: str, width: int = 0) -> None:
        super().__init__(TypeClass.NamedTypeReferenceClass, width, name)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def target(self, bv: Any) -> Optional[Type]:
        return bv.get_type_by_name(self._name)


@dataclass
class FunctionParameter:
    type: Type
    name: str = ""


class FunctionType(Type):
    def __init__(self, ret: Optional[Type], params: Sequence[FunctionParameter], variable_arguments: bool = False,
                 broken: bool = False) -> None:
        text = f"{ret or 'void'} ({', '.join(f'{p.type} {p.name}' for p in params)})"
        super().__init__(TypeClass.FunctionTypeClass, 0, text)
        self._return = ret
        self._params = list(params)
        self._varargs = variable_arguments
        self._broken = broken

    @property
    def parameters(self) -> List[FunctionParameter]:
        if self._broken:
            raise RuntimeError("broken type")
        return list(self._params)

    @property
    def has_variable_arguments(self) -> BoolWithConfidence:
        return BoolWithConfidence(self._varargs)

    @property
    def return_value(self) -> Optional[Type]:
        return self._return


# --------------------------------------------------------------------------- core objects


class Architecture:
    def __init__(self, name: str = "x86_64", address_size: int = 8,
                 endianness: Endianness = Endianness.LittleEndian) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, auto: bool = False) -> None:
        self.type = SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else self.full_name
        self.auto = auto

    @property
    def name(self) -> str:
        return self.full_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: {self.name!r} @ {self.address:#x}>"



class Segment:
    def __init__(self, start: int, length: int,
                 flags: int = SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable) -> None:
        self.start = start
        self.length = length
        self.flags = int(flags)

    @property
    def end(self) -> int:
        return self.start + self.length

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)


class FileMetadata:
    _next_session = [1]

    def __init__(self, filename: str = "") -> None:
        self.filename = filename
        self.session_id = FileMetadata._next_session[0]
        FileMetadata._next_session[0] += 1


class DataVariable:
    def __init__(self, address: int, type_obj: Type, auto_discovered: bool = True) -> None:
        self.address = address
        self.type = type_obj
        self.auto_discovered = auto_discovered


@dataclass(frozen=True)
class ReferenceSource:
    function: Any
    arch: Any
    address: int


class TagType:
    def __init__(self, name: str, icon: str) -> None:
        self.name = name
        self.icon = icon


class Tag:
    _next = [1]

    def __init__(self, tag_type: TagType, data: str) -> None:
        self.type = tag_type
        self.data = data
        self.id = f"tag-{Tag._next[0]}"
        Tag._next[0] += 1

    def __repr__(self) -> str:
        return f"<tag {self.type.name}: {self.data!r}>"


class StringReference:
    _decodings = {StringType.AsciiString: "ascii", StringType.Utf8String: "utf-8", StringType.Utf16String: "utf-16",
                  StringType.Utf32String: "utf-32"}

    def __init__(self, bv: "BinaryView", string_type: StringType, start: int, length: int) -> None:
        self._type = string_type
        self._start = start
        self._length = length
        self._view = bv

    @property
    def value(self) -> str:
        return self._view.read(self._start, self._length).decode(self._decodings[self._type], errors="replace")

    @property
    def raw(self) -> bytes:
        return self._view.read(self._start, self._length)

    @property
    def type(self) -> StringType:
        return self._type

    @property
    def start(self) -> int:
        return self._start

    @property
    def length(self) -> int:
        return self._length

    def __len__(self) -> int:
        return self._length


@dataclass(frozen=True)
class AnalysisProgress:
    state: AnalysisState
    count: int = 0
    total: int = 0


class Function:
    """A function: its prototype, parameters, IL, calls, comments and address tags."""

    def __init__(self, view: "BinaryView", start: int, name: str = "", *, size: int = 0x100,
                 func_type: Optional[FunctionType] = None, is_thunk: bool = False) -> None:
        self._view = view
        self._start = start
        self._name = name or f"sub_{start:x}"
        self.size = size
        self._type = func_type if func_type is not None else FunctionType(None, [])
        self._is_thunk = is_thunk
        self._var_names: Dict[Tuple[int, int, int], str] = {}
        self._var_types: Dict[Tuple[int, int, int], Type] = {}
        self._params: List[Variable] = []
        self._mlil: Optional[MediumLevelILFunction] = None
        self._llil_function: Optional[LowLevelILFunction] = None
        self._llil: Dict[int, LowLevelILInstruction] = {}
        self._more_llil: Dict[int, List[LowLevelILInstruction]] = {}  # further LLIL instructions at an address
        self._parameter_values: Dict[Tuple[int, int], RegisterValue] = {}
        self._comments: Dict[int, str] = {}
        self._tags: List[Tuple[Any, int, Tag]] = []
        self.fail: Dict[str, BaseException] = {}

    def _check(self, name: str) -> None:
        failure = self.fail.get(name)
        if failure is not None:
            raise failure

    @property
    def view(self) -> "BinaryView":
        return self._view

    @property
    def start(self) -> int:
        return self._start

    @property
    def name(self) -> str:
        symbol = self._view.get_symbol_at(self._start)
        return symbol.name if symbol is not None else self._name

    @property
    def arch(self) -> Architecture:
        return self._view.arch

    @property
    def is_thunk(self) -> bool:
        self._check("is_thunk")
        return self._is_thunk

    @property
    def type(self) -> FunctionType:
        self._check("type")
        return self._type

    @property
    def parameter_vars(self) -> ParameterVariables:
        self._check("parameter_vars")
        return ParameterVariables(self._params, 255, self)

    @property
    def mlil(self) -> Optional[MediumLevelILFunction]:
        return self._mlil

    @property
    def llil_if_available(self) -> Optional[LowLevelILFunction]:
        self._check("llil_if_available")
        return self._llil_function

    def get_llil_at(self, addr: int, arch: Optional[Architecture] = None) -> Optional[LowLevelILInstruction]:
        """The first LLIL instruction at ``addr`` only (``get_instruction_start``), as in Binary Ninja."""
        self._check("get_llil_at")
        return self._llil.get(addr)

    def get_llils_at(self, addr: int, arch: Optional[Architecture] = None) -> List[LowLevelILInstruction]:
        self._check("get_llils_at")
        first = self._llil.get(addr)
        return ([first] if first is not None else []) + list(self._more_llil.get(addr, []))

    def get_parameter_at(self, addr: int, func_type: Optional[Type], i: int,
                         arch: Optional[Architecture] = None) -> RegisterValue:
        self._check("get_parameter_at")
        return self._parameter_values.get((addr, i), undetermined())

    # -- comments
    @property
    def comments(self) -> Dict[int, str]:
        return dict(self._comments)

    def get_comment_at(self, addr: int) -> str:
        return self._comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self._check("set_comment_at")
        if not isinstance(comment, str):
            raise TypeError("comments are strings")
        if comment:
            self._comments[addr] = comment
        else:
            self._comments.pop(addr, None)
        self._view.mutations.append(("comment", addr))

    # -- tags
    @property
    def tags(self) -> List[Tuple[Any, int, Tag]]:
        return list(self._tags)

    def get_tags_at(self, addr: int, arch: Optional[Architecture] = None, auto: Optional[bool] = None) -> List[Tag]:
        return [tag for _arch, address, tag in self._tags if address == addr]

    def add_tag(self, tag_type: str, data: str, addr: Optional[int] = None, auto: bool = False,
                arch: Optional[Architecture] = None) -> None:
        self._check("add_tag")
        found = self._view.get_tag_type(tag_type)
        if found is None:
            return  # as in Binary Ninja: an unknown tag type adds nothing
        if not isinstance(data, str):
            raise TypeError("tag data is a string")
        self._tags.append((arch or self.arch, addr if addr is not None else self._start, Tag(found, data)))
        self._view.mutations.append(("tag", addr))

    def remove_user_address_tag(self, addr: int, tag: Tag, arch: Optional[Architecture] = None) -> None:
        self._tags = [entry for entry in self._tags if not (entry[1] == addr and entry[2] is tag)]
        self._view.mutations.append(("untag", addr))

    def __repr__(self) -> str:
        return f"<func: {self._name} @ {self._start:#x}>"


class BinaryView:
    """Bytearray-backed view with the subset of ``BinaryView`` the plugin uses."""

    def __init__(self, data: bytes = b"", *, start: int = 0, arch: Optional[Architecture] = None,
                 segments: Optional[Sequence[Segment]] = None, filename: str = "sample.bin") -> None:
        self._data = bytearray(data)
        self._start = start
        self.arch = arch if arch is not None else Architecture()
        self.file = FileMetadata(filename)
        self._segments = list(segments) if segments is not None else [Segment(start, len(data))]
        self._functions: Dict[int, Function] = {}
        self._symbols: Dict[int, CoreSymbol] = {}
        self._data_vars: Dict[int, DataVariable] = {}
        self._strings: Dict[int, Tuple[StringType, int]] = {}
        self._tag_types: Dict[str, TagType] = {}
        self._types: Dict[str, Type] = {}
        self._calls: List[Tuple[Function, int, int]] = []  # (caller, call address, callee address)
        self.analysis_state = AnalysisState.IdleState
        self.undo_groups = 0
        self.reverted = 0
        self.mutations: List[tuple] = []
        self.reads: List[tuple] = []
        self._snapshots: List[tuple] = []
        self.fail: Dict[str, BaseException] = {}

    def _check(self, name: str) -> None:
        failure = self.fail.get(name)
        if failure is not None:
            raise failure

    # -- test setup helpers (not part of the real API)
    def add_function(self, start: int, name: str = "", **kwargs: Any) -> Function:
        func = Function(self, start, name, **kwargs)
        self._functions[start] = func
        return func

    def add_symbol(self, sym_type: SymbolType, addr: int, name: str) -> CoreSymbol:
        symbol = CoreSymbol(sym_type, addr, name, auto=True)
        self._symbols[addr] = symbol
        return symbol

    def add_data_var(self, addr: int, type_obj: Type) -> DataVariable:
        self._data_vars[addr] = DataVariable(addr, type_obj)
        return self._data_vars[addr]

    def add_string(self, addr: int, string_type: StringType, length: int) -> None:
        self._strings[addr] = (string_type, length)

    def add_call(self, caller: Function, address: int, callee: int) -> None:
        self._calls.append((caller, address, callee))

    def define_type(self, name: str, type_obj: Type) -> None:
        self._types[name] = type_obj

    def write_bytes(self, addr: int, data: bytes) -> None:
        offset = addr - self._start
        self._data[offset:offset + len(data)] = data

    # -- geometry / bytes
    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    @property
    def address_size(self) -> int:
        return self.arch.address_size

    @property
    def endianness(self) -> Endianness:
        return self.arch.endianness

    @property
    def analysis_progress(self) -> AnalysisProgress:
        return AnalysisProgress(self.analysis_state)

    def read(self, addr: int, length: int) -> bytes:
        self._check("read")
        self.reads.append((addr, length))
        if addr < 0 or length < 0:  # as in Binary Ninja 6.0
            raise ValueError("length and address must both be positive")
        if addr < self._start:
            return b""
        lo = addr - self._start
        return bytes(self._data[lo:lo + length])

    def is_valid_offset(self, addr: int) -> bool:
        addr = _u64(addr)
        return any(s.start <= addr < s.end for s in self._segments)

    def get_segment_at(self, addr: int) -> Optional[Segment]:
        addr = _u64(addr)
        return next((s for s in self._segments if s.start <= addr < s.end), None)

    # -- functions and calls
    @property
    def functions(self) -> List[Function]:
        return [self._functions[a] for a in sorted(self._functions)]

    def get_function_at(self, addr: int, plat: Any = None) -> Optional[Function]:
        return self._functions.get(_u64(addr))

    def get_functions_containing(self, addr: int, plat: Any = None) -> List[Function]:
        self._check("get_functions_containing")
        addr = _u64(addr)
        return [f for start, f in sorted(self._functions.items()) if start <= addr < start + f.size]

    def get_callers(self, addr: int) -> Iterator[ReferenceSource]:
        self._check("get_callers")
        addr = _u64(addr)
        for caller, address, callee in self._calls:
            if callee == addr:
                yield ReferenceSource(caller, self.arch, address)

    def get_callees(self, addr: int, func: Optional[Function] = None, arch: Optional[Architecture] = None) -> List[int]:
        addr = _u64(addr)
        return [callee for caller, address, callee in self._calls
                if address == addr and (func is None or caller is func)]

    # -- symbols, data, strings, types
    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        return self._symbols.get(_u64(addr))

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self._data_vars.get(_u64(addr))

    def get_string_at(self, addr: int, partial: bool = False) -> Optional[StringReference]:
        for start, (kind, length) in self._strings.items():
            if start <= addr < start + max(length, 1):
                return StringReference(self, kind, start, length)
        return None

    def get_type_by_name(self, name: Any) -> Optional[Type]:
        return self._types.get(str(name))

    # -- tags
    def get_tag_type(self, name: str) -> Optional[TagType]:
        return self._tag_types.get(name)

    def create_tag_type(self, name: str, icon: str) -> TagType:
        self._check("create_tag_type")
        if not isinstance(icon, str) or not icon:
            raise TypeError("a tag type needs an icon")
        self._tag_types[name] = TagType(name, icon)
        return self._tag_types[name]

    # -- undo (an exception inside a transaction reverts it, as in Binary Ninja)
    def _snapshot(self) -> tuple:
        return ({a: dict(f._comments) for a, f in self._functions.items()},
                {a: list(f._tags) for a, f in self._functions.items()}, dict(self._tag_types))

    def _restore(self, snap: tuple) -> None:
        comments, tags, tag_types = snap
        for addr, func in self._functions.items():
            func._comments = dict(comments.get(addr, {}))
            func._tags = list(tags.get(addr, []))
        self._tag_types = dict(tag_types)
        self.reverted += 1

    @contextmanager
    def undoable_transaction(self) -> Iterator[None]:
        snap = self._snapshot()
        try:
            yield
        except Exception:
            self._restore(snap)
            raise
        self.undo_groups += 1

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        self._snapshots.append(self._snapshot())
        return f"undo-{len(self._snapshots)}"

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self.undo_groups += 1
        if self._snapshots:
            self._snapshots.pop()

    def revert_undo_actions(self, id: Optional[str] = None) -> None:
        if self._snapshots:
            self._restore(self._snapshots.pop())

    # -- reports
    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        REPORTS.append((self, title, contents, plaintext))


class BinaryViewWithoutTransactions(BinaryView):
    """A view whose API has only begin/commit/revert (older builds); used to test the fallback."""

    undoable_transaction = None  # type: ignore[assignment]
