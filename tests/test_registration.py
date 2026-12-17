"""Load the repository's entry point the way Binary Ninja does: as a package with an arbitrary name."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path

import binaryninja as bn
import pytest

ROOT = Path(__file__).resolve().parent.parent
MENU = "Constant Use"
EXPECTED_COMMANDS = {
    f"{MENU}\\Values Passed to This Function...": "function",
    f"{MENU}\\Values Passed at Call or Import...": "address",
    f"{MENU}\\Values of Variable at This Line...": "hlil_instruction",
    f"{MENU}\\Remove Tags and Comments": "view",
}


def load_entry_point(name=None):
    name = name or f"installed_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return name


@pytest.fixture
def unload():
    names = []
    yield names
    for name in names:
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]


def test_commands_registered_under_a_random_package_name(unload):
    name = load_entry_point()
    unload.append(name)
    registered = {c["name"]: c["kind"] for c in bn.PluginCommand.registered}
    assert registered == EXPECTED_COMMANDS
    assert all(callable(c["action"]) and callable(c["is_valid"]) and c["description"]
               for c in bn.PluginCommand.registered)
    plugin = sys.modules[f"{name}.constant_use.plugin"]
    assert sys.modules[f"{name}.constant_use.bn_adapter"] is plugin.adapter
    assert f"{name}.constant_use.core.trace" in sys.modules  # relative imports resolved inside the package
    for key in ("maxDepth", "maxCallSites", "maxSetValues", "followThunks", "tagCallSites", "commentCallSites"):
        assert bn.Settings().contains(f"constant_use.{key}"), key


def test_second_register_call_is_a_no_op(unload):
    name = load_entry_point()
    unload.append(name)
    plugin = sys.modules[f"{name}.constant_use.plugin"]
    before = list(bn.PluginCommand.registered)
    plugin.register()
    plugin.register()
    assert bn.PluginCommand.registered == before and len(before) == len(EXPECTED_COMMANDS)


def test_entry_point_is_silent_without_binary_ninja(unload, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninja", None)  # "import binaryninja" now raises ImportError
    name = load_entry_point()
    unload.append(name)
    assert bn.PluginCommand.registered == []
    assert f"{name}.constant_use.plugin" not in sys.modules


def test_import_errors_inside_the_plugin_are_not_hidden(unload, monkeypatch):
    # Inside Binary Ninja a broken plugin module must show up in the log, not silently drop the commands.
    name = f"installed_{uuid.uuid4().hex}"
    unload.append(name)
    monkeypatch.setitem(sys.modules, f"{name}.constant_use.core.report", None)
    with pytest.raises(ImportError, match="core.report"):
        load_entry_point(name)
    assert bn.PluginCommand.registered == []


def test_entry_point_imported_as_a_plain_module_is_silent():
    # pytest (--import-mode=importlib) may import the repository's __init__.py as a top-level module
    # without a parent package, so the relative import cannot work there.
    spec = importlib.util.spec_from_file_location("__init__", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    assert not module.__package__
    spec.loader.exec_module(module)
    assert bn.PluginCommand.registered == []


def test_a_settings_failure_keeps_the_commands(unload, monkeypatch):
    monkeypatch.setattr(bn.Settings, "register_group", lambda self, group, title: 1 / 0)
    name = load_entry_point()
    unload.append(name)
    assert len(bn.PluginCommand.registered) == len(EXPECTED_COMMANDS)
    assert any("the settings could not be registered" in text for text in bn.logs("warn"))


def test_registered_actions_work_through_the_wrappers(unload):
    name = load_entry_point()
    unload.append(name)
    commands = {c["name"]: c for c in bn.PluginCommand.registered}
    bv = bn.BinaryView(b"\x90" * 64, start=0x1000)
    remove = commands[f"{MENU}\\Remove Tags and Comments"]
    assert remove["is_valid"](bv) is True and remove["is_valid"](None) is False
    task = remove["action"](bv)
    assert task.completed and "No Constant Use tags" in bn.logs("info")[-1]
    function = commands[f"{MENU}\\Values Passed to This Function..."]
    assert function["is_valid"](bv, None) is False and function["is_valid"](bv, object()) is True
    assert function["action"](None, None) is None  # a failing action is logged, not raised
    assert any("values_for_function failed" in text for text in bn.logs("error"))
    address = commands[f"{MENU}\\Values Passed at Call or Import..."]
    assert address["is_valid"](bv, 0x1000) is True and address["is_valid"](None, 0x1000) is False
    line = commands[f"{MENU}\\Values of Variable at This Line..."]
    assert line["is_valid"](bv, None) is False and line["action"](bv, object()) is None
    assert "run_query" in bn.logs("info")[-1]
