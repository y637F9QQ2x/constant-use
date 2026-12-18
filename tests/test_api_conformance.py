"""Keep the fake Binary Ninja API honest: compare it, and the plugin's calls, with the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The module is skipped when no installation is
found; set ``BN_PYTHON_API`` to the directory that contains ``binaryninja/``
to check a specific installation.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
from pathlib import Path

import binaryninja as fake
import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "constant_use"
SOURCES = (PACKAGE / "bn_adapter.py", PACKAGE / "plugin.py")


def _candidates():
    if os.environ.get("BN_PYTHON_API"):
        yield Path(os.environ["BN_PYTHON_API"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")

MODULE_FUNCTIONS = {
    "log.py": ["log_debug", "log_info", "log_warn", "log_error"],
    "interaction.py": ["get_form_input", "get_choice_input", "show_message_box", "show_markdown_report"],
    "__init__.py": ["core_ui_enabled"],
}
CLASS_METHODS = {
    ("plugin.py", "PluginCommand"): ["register", "register_for_address", "register_for_function",
                                     "register_for_high_level_il_instruction"],
    ("settings.py", "Settings"): ["__init__", "register_group", "register_setting", "contains", "get_bool",
                                  "get_integer", "set_bool", "set_integer"],
    ("plugin.py", "BackgroundTask"): ["__init__", "finish", "cancel"],
    ("plugin.py", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("binaryview.py", "BinaryView"): ["read", "is_valid_offset", "get_segment_at", "get_function_at",
                                      "get_functions_containing", "get_callers", "get_callees", "get_symbol_at",
                                      "get_data_var_at", "get_string_at", "get_tag_type", "create_tag_type",
                                      "get_type_by_name", "undoable_transaction", "begin_undo_actions",
                                      "commit_undo_actions", "revert_undo_actions", "show_markdown_report"],
    ("function.py", "Function"): ["get_parameter_at", "get_llil_at", "get_llils_at", "add_tag", "get_tags_at",
                                  "remove_user_address_tag", "get_comment_at", "set_comment_at"],
    ("mediumlevelil.py", "MediumLevelILFunction"): ["get_ssa_var_definition", "get_ssa_var_value"],
    ("interaction.py", "ChoiceField"): ["__init__"],
    ("interaction.py", "IntegerField"): ["__init__"],
    ("interaction.py", "CheckboxField"): ["__init__"],
    ("interaction.py", "SaveFileNameField"): ["__init__"],
    ("types.py", "NamedTypeReferenceType"): ["target"],
    ("variable.py", "PossibleValueSet"): ["constant", "constant_ptr", "stack_frame_offset", "signed_range_value",
                                          "unsigned_range_value", "in_set_of_values", "not_in_set_of_values",
                                          "lookup_table_value"],
    ("variable.py", "Variable"): ["__init__"],
    ("variable.py", "ParameterVariables"): ["__init__", "__iter__", "__len__", "__getitem__"],
    ("binaryview.py", "StringReference"): ["__init__"],
}
CLASS_ATTRIBUTES = {
    ("binaryview.py", "BinaryView"): ["functions", "address_size", "endianness", "file", "analysis_progress"],
    ("binaryview.py", "Segment"): ["readable", "writable"],
    ("binaryview.py", "ReferenceSource"): ["function", "arch", "address"],
    ("binaryview.py", "StringReference"): ["start", "value", "type", "length"],
    ("binaryview.py", "Tag"): ["type", "data"],
    ("binaryview.py", "TagType"): ["name", "icon"],
    ("binaryview.py", "AnalysisProgress"): ["state"],
    ("binaryview.py", "CoreDataVariable"): ["type"],
    ("filemetadata.py", "FileMetadata"): ["filename", "session_id"],
    ("function.py", "Function"): ["start", "name", "arch", "is_thunk", "type", "parameter_vars", "mlil", "comments",
                                  "tags", "llil_if_available"],
    ("mediumlevelil.py", "MediumLevelILInstruction"): ["function", "expr_index", "operation", "ssa_form", "value",
                                                       "possible_values", "size", "address", "vars_read",
                                                       "operands"],
    ("mediumlevelil.py", "MediumLevelILFunction"): ["source_function", "ssa_form", "il_form"],
    ("mediumlevelil.py", "MediumLevelILSeparateParamList"): ["params"],
    ("mediumlevelil.py", "MediumLevelILSharedParamSlot"): ["params"],
    ("mediumlevelil.py", "MediumLevelILCallSsa"): ["params", "dest", "output"],
    ("mediumlevelil.py", "MediumLevelILCallUntypedSsa"): ["params", "dest", "output"],
    ("mediumlevelil.py", "MediumLevelILTailcallSsa"): ["params", "dest", "output"],
    ("mediumlevelil.py", "MediumLevelILTailcallUntypedSsa"): ["params", "dest", "output"],
    ("mediumlevelil.py", "MediumLevelILVarPhi"): ["dest", "src"],
    ("mediumlevelil.py", "MediumLevelILSetVarSsa"): ["dest", "src"],
    ("mediumlevelil.py", "MediumLevelILVarSsa"): ["src"],
    ("mediumlevelil.py", "MediumLevelILVarSsaField"): ["src", "offset"],
    ("mediumlevelil.py", "MediumLevelILVarAliased"): ["src"],
    ("mediumlevelil.py", "MediumLevelILLoadSsa"): ["src"],
    ("mediumlevelil.py", "MediumLevelILLoad"): ["src"],
    ("mediumlevelil.py", "MediumLevelILAddressOf"): ["src"],
    ("mediumlevelil.py", "MediumLevelILAddressOfField"): ["src", "offset"],
    ("mediumlevelil.py", "MediumLevelILConst"): ["constant"],
    ("mediumlevelil.py", "MediumLevelILConstPtr"): ["constant"],
    ("mediumlevelil.py", "MediumLevelILImport"): ["constant"],
    ("mediumlevelil.py", "MediumLevelILExternPtr"): ["constant", "offset"],
    ("mediumlevelil.py", "MediumLevelILConstData"): ["constant"],
    ("mediumlevelil.py", "MediumLevelILFloatConst"): ["constant"],
    ("mediumlevelil.py", "MediumLevelILUnaryBase"): ["src"],
    ("mediumlevelil.py", "SSAVariable"): ["var", "version", "name"],
    ("lowlevelil.py", "LowLevelILInstruction"): ["mlil", "mlils", "operation", "address"],
    ("lowlevelil.py", "LowLevelILFunction"): ["basic_blocks"],
    ("highlevelil.py", "HighLevelILInstruction"): ["function", "address", "vars_read", "mlil", "mlils"],
    ("highlevelil.py", "HighLevelILFunction"): ["source_function"],
    ("variable.py", "PossibleValueSet"): ["type", "value", "values", "ranges", "offset", "mapping", "count"],
    ("variable.py", "ValueRange"): ["start", "end", "step"],
    ("variable.py", "RegisterValue"): ["value", "offset", "type", "size"],
    ("variable.py", "CoreVariable"): ["index", "storage", "source_type"],
    ("variable.py", "Variable"): ["name", "function", "type"],
    ("variable.py", "ParameterVariables"): ["vars"],
    ("types.py", "Type"): ["type_class", "width"],
    ("types.py", "IntegerType"): ["signed"],
    ("types.py", "PointerType"): ["target"],
    ("types.py", "FunctionType"): ["parameters", "has_variable_arguments"],
    ("types.py", "FunctionParameter"): ["type", "name"],
    ("types.py", "EnumerationType"): ["members"],
    ("types.py", "EnumerationMember"): ["name", "value"],
    ("types.py", "CoreSymbol"): ["type", "name", "address"],
    ("types.py", "BoolWithConfidence"): ["value"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled"],
    ("interaction.py", "ChoiceField"): ["result"],
    ("interaction.py", "IntegerField"): ["result"],
    ("interaction.py", "CheckboxField"): ["result"],
    ("interaction.py", "SaveFileNameField"): ["result"],
}
ENUMS = ["Endianness", "MessageBoxButtonResult", "MessageBoxButtonSet", "MessageBoxIcon", "SegmentFlag", "SymbolType",
         "SettingsScope", "RegisterValueType", "MediumLevelILOperation", "VariableSourceType", "TypeClass",
         "StringType", "AnalysisState", "FunctionGraphType", "LowLevelILOperation"]


@functools.lru_cache(maxsize=None)
def _tree(name):
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _real_params(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [a.arg for a in args.kwonlyargs]


def _fake_params(func):
    params = list(inspect.signature(func).parameters.values())
    return [p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def _members(module, cls):
    """Names a real class defines: methods, properties and annotated fields."""
    real = _class(_tree(module), cls)
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    annotated = {n.target.id for n in real.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    return defined | annotated


@pytest.mark.parametrize("module, name", [(m, n) for m, names in MODULE_FUNCTIONS.items() for n in names])
def test_module_functions(module, name):
    real = next(n for n in _tree(module).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert _fake_params(getattr(fake, name)) == _real_params(real)


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, name):
    real = next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)
    method = inspect.getattr_static(getattr(fake, cls), name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    params = _fake_params(method)
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    real_params = [p for p in _real_params(real) if p != "handle"]
    assert params[:len(real_params)] == real_params


@pytest.mark.parametrize("module, cls, name",
                         [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_used_by_the_plugin_exist(module, cls, name):
    assert name in _members(module, cls), f"{cls}.{name} is not defined by the real API"


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    real = _class(_tree("enums.py"), name)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body
              if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= values.items()


def _enum_member_names(name):
    real = _class(_tree("enums.py"), name)
    return {t.targets[0].id for t in real.body if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}


def test_every_enum_member_name_the_adapter_compares_with_exists():
    """The adapter compares enum values by member name; each name it spells must exist in the real enums."""
    source = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.add(node.value)
    real = set()
    for enum_name in ("MediumLevelILOperation", "RegisterValueType", "SymbolType", "TypeClass", "StringType",
                      "VariableSourceType", "AnalysisState", "Endianness", "FunctionGraphType", "LowLevelILOperation"):
        real |= _enum_member_names(enum_name)
    suffixes = ("Value", "Values", "Symbol", "Class", "SourceType", "String", "Offset", "State", "Endian", "Graph")
    spelled = {name for name in names if (name.startswith(("MLIL_", "LLIL_")) or name.endswith(suffixes))
               and name.replace("_", "").isalnum()}
    assert {"InSetOfValues", "NamedTypeReferenceClass", "BigEndian", "MLIL_VAR_PHI", "LLIL_TAILCALL",
            "MLIL_SEPARATE_PARAM_LIST", "MediumLevelILFunctionGraph"} <= spelled
    spelled.discard("UndeterminedValue")
    assert spelled, "no enum member names found in the adapter"
    assert spelled <= real, sorted(spelled - real)


def _star_exports(module):
    tree = _tree(f"{module}.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")}


def _exported_names():
    names = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                names |= _star_exports(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def test_every_binaryninja_name_the_plugin_uses_is_exported():
    used = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn":
                used.add(node.attr)
    assert used >= {"PluginCommand", "Settings", "BackgroundTaskThread", "get_form_input", "ChoiceField",
                    "IntegerField", "CheckboxField", "SaveFileNameField", "get_choice_input", "log_info"}
    assert used <= _exported_names(), used - _exported_names()
    assert used <= set(dir(fake))


def test_bv_methods_the_plugin_calls_exist_in_the_real_api():
    """Every ``bv.<method>(...)`` (also through ``getattr(bv, "...")``) is a real BinaryView member."""
    defined = _members("binaryview.py", "BinaryView")
    called = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "bv":
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "bv":
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and \
                    len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and \
                    ((isinstance(node.args[0], ast.Name) and node.args[0].id == "bv") or
                     (isinstance(node.args[0], ast.Attribute) and node.args[0].attr == "bv")):
                called.add(node.args[1].value)
    assert {"get_callers", "get_string_at", "create_tag_type", "undoable_transaction"} <= called
    assert called <= defined, called - defined


def test_function_methods_the_adapter_calls_exist_in_the_real_api():
    """Every ``func.<method>(...)`` / ``caller.<method>(...)`` the adapter calls is a real Function member."""
    defined = _members("function.py", "Function")
    called = set()
    for node in ast.walk(ast.parse((PACKAGE / "bn_adapter.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                isinstance(node.func.value, ast.Name) and node.func.value.id in ("func", "caller"):
            called.add(node.func.attr)
    assert {"get_llil_at", "get_parameter_at", "add_tag", "remove_user_address_tag", "set_comment_at"} <= called
    assert called <= defined, called - defined


def test_plugin_call_sites_fit_the_real_signatures():
    """Positional and keyword arguments of ``bn.<function>(...)`` calls fit the real parameter lists."""
    targets = {
        "log_debug": ("log.py", None, "log_debug"), "log_info": ("log.py", None, "log_info"),
        "log_warn": ("log.py", None, "log_warn"), "log_error": ("log.py", None, "log_error"),
        "show_message_box": ("interaction.py", None, "show_message_box"),
        "show_markdown_report": ("interaction.py", None, "show_markdown_report"),
        "get_form_input": ("interaction.py", None, "get_form_input"),
        "get_choice_input": ("interaction.py", None, "get_choice_input"),
        "ChoiceField": ("interaction.py", "ChoiceField", "__init__"),
        "IntegerField": ("interaction.py", "IntegerField", "__init__"),
        "CheckboxField": ("interaction.py", "CheckboxField", "__init__"),
        "SaveFileNameField": ("interaction.py", "SaveFileNameField", "__init__"),
        "Settings": ("settings.py", "Settings", "__init__"),
    }
    seen = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "bn"):
                continue
            name = node.func.attr
            if name not in targets:
                continue
            seen.add(name)
            module, cls, function = targets[name]
            body = _class(_tree(module), cls).body if cls else _tree(module).body
            real = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == function)
            params = [p for p in _real_params(real) if p != "handle"]
            required = len(params) - len(real.args.defaults)
            assert required <= len(node.args) + len(node.keywords) or node.keywords, (name, params)
            assert len(node.args) <= len(params), (name, params)
            assert all(k.arg in params for k in node.keywords), (name, params)
    assert {"show_message_box", "get_form_input", "get_choice_input", "ChoiceField", "IntegerField", "CheckboxField",
            "SaveFileNameField", "Settings"} <= seen


def test_function_add_tag_takes_a_tag_type_name():
    """``Function.add_tag(tag_type: str, data, addr)``: the adapter passes the tag type's name."""
    real = next(n for n in _class(_tree("function.py"), "Function").body
                if isinstance(n, ast.FunctionDef) and n.name == "add_tag")
    assert _real_params(real)[:3] == ["tag_type", "data", "addr"]
    assert "func.add_tag(TAG_TYPE, " in (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")


def test_get_parameter_at_takes_a_function_type_and_index():
    real = next(n for n in _class(_tree("function.py"), "Function").body
                if isinstance(n, ast.FunctionDef) and n.name == "get_parameter_at")
    assert _real_params(real) == ["addr", "func_type", "i", "arch"]
    assert "caller.get_parameter_at(address, None, index, arch)" in \
        (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")


def _property_body(module, cls, name):
    return next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)


def _created_in(function_node):
    """The first argument of every ``MediumLevelILInstruction.create(...)`` call in a function, as source text."""
    found = []
    for node in ast.walk(function_node):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "create"
                and node.args):
            found.append(ast.unparse(node.args[0]))
    return found


def test_hlil_maps_to_mlil_ssa_and_llil_to_mlil():
    """hlil_start uses HLIL ``mlil``/``mlils`` as MLIL SSA as they are; ``argument`` asks ``ssa_form`` of
    LLIL ``mlils``.  Pins the Binary Ninja 6.0 behaviour both depend on (and the fake models).
    """
    for name in ("medium_level_il", "mlils"):
        body = _property_body("highlevelil.py", "HighLevelILInstruction", name)
        assert _created_in(body) == ["ssa_func"], name
        assert any(isinstance(n, ast.Attribute) and n.attr == "ssa_form" for n in ast.walk(body)), name
    for name in ("medium_level_il", "mlils"):
        assert _created_in(_property_body("lowlevelil.py", "LowLevelILInstruction", name)) in (
            ["mlil_func"], ["self.function.medium_level_il"]), name
    ssa_form = _property_body("mediumlevelil.py", "MediumLevelILInstruction", "ssa_form")
    assert "BNGetMediumLevelILSSAExprIndex" in ast.unparse(ssa_form)


def test_signed_constants_and_reads_the_adapter_masks_for():
    """Binary Ninja 6.0 reads MLIL constants signed and ``BinaryView.read`` rejects a negative address: the
    adapter masks every address taken from IL to the address size (the fake models both)."""
    get_int = ast.unparse(_property_body("mediumlevelil.py", "MediumLevelILInstruction", "_get_int"))
    assert "1 << 63" in get_int and " - " in get_int
    for cls in ("MediumLevelILConst", "MediumLevelILConstPtr", "MediumLevelILImport", "MediumLevelILExternPtr"):
        assert "_get_int(0)" in ast.unparse(_property_body("mediumlevelil.py", cls, "constant")), cls
    read = ast.unparse(_property_body("binaryview.py", "BinaryView", "read"))
    assert "addr < 0" in read and "ValueError" in read


def test_a_thunk_is_one_llil_block_ending_in_a_tail_call():
    """``Function.is_thunk`` is ``llil_if_available.is_thunk``: one basic block whose last instruction is a tail
    call, which ``_tail_target`` reads when the thunk does not start with it."""
    assert "llil_if_available" in ast.unparse(_property_body("function.py", "Function", "is_thunk"))
    is_thunk = ast.unparse(_property_body("lowlevelil.py", "LowLevelILFunction", "is_thunk"))
    assert "basic_blocks[0][-1]" in is_thunk and "Tailcall" in is_thunk
