"""plugin.json must satisfy the Binary Ninja extension-repository rules; the repository files must be complete."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
VALID_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)(\.(0|[1-9]\d*))?$")
#: Claims of superiority that the README and the long description must not make.
BOASTS = re.compile(r"\b(?:the first|the only|best|better than|faster|superior|state[- ]of[- ]the[- ]art)\b", re.I)
#: The em-dash and en-dash, spelled as escapes so that this file contains neither.
DASHES = ("\u2014", "\u2013")
MIT_TEXT = """MIT License

Copyright (c) 2026 Kazuma Matsumoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def _no_duplicates(pairs):
    keys = [k for k, _v in pairs]
    assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
    return dict(pairs)


@pytest.fixture(scope="module")
def manifest():
    return json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)


def test_required_keys_and_types(manifest):
    for key, kind in REQUIRED.items():
        assert key in manifest, key
        assert isinstance(manifest[key], kind) and not isinstance(manifest[key], bool), key


def test_metadata_values(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]
    assert manifest["type"] == ["helper"] and set(manifest["type"]) <= VALID_TYPES
    assert manifest["platforms"] == ["Darwin", "Linux", "Windows"]
    assert set(manifest["installinstructions"]) == set(manifest["platforms"])
    assert all(v == "Install via the Extension Manager (Plugins > Manage Extensions)."
               for v in manifest["installinstructions"].values())
    assert manifest["dependencies"] == {}
    long = manifest["longdescription"]
    assert "## Features" in long and "## Usage" in long and "Plugins > Constant Use" in long
    assert "Settings > Constant Use" in long and len(long) < 4000
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert manifest["author"] == "Kazuma Matsumoto"


def test_name_and_description(manifest):
    name = manifest["name"]
    assert name == "Constant Use" and 1 <= len(name) <= 64
    assert not [word for word in FORBIDDEN_NAME_WORDS if word in name.lower()]
    assert manifest["description"] == "List the values passed to a function parameter"
    assert 0 < len(manifest["description"]) <= 50 and "\n" not in manifest["description"]


def test_version(manifest):
    version = manifest["version"]
    assert VERSION_RE.match(version) and version == "1.0.3"
    from constant_use import __version__

    assert __version__ == version


def test_license(manifest):
    license_file = (ROOT / "LICENSE").read_bytes()
    assert b"\r" not in license_file and license_file.decode("utf-8") == MIT_TEXT
    assert manifest["license"] == {"name": "MIT", "text": MIT_TEXT}
    assert b"\r" not in (ROOT / "plugin.json").read_bytes()


def test_manifest_formatting(manifest):
    """UTF-8 without BOM, 2-space indent, non-ASCII kept, one trailing newline: exactly what the writer produces."""
    expected = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    assert (ROOT / "plugin.json").read_bytes() == expected


def test_longdescription_names_every_command(manifest):
    from constant_use import plugin

    for _method, name, *_rest in plugin.COMMANDS:
        assert name in manifest["longdescription"], name


def test_repository_files_exist():
    for name in ("README.md", "LICENSE", "plugin.json", "__init__.py", ".gitignore", ".gitattributes",
                 "pyproject.toml", ".github/workflows/ci.yml", ".github/workflows/release.yml",
                 ".github/PROVENANCE.md", "tests/fake_binaryninja/PROVENANCE.md"):
        assert (ROOT / name).is_file(), name
    assert (ROOT / ".gitattributes").read_bytes() == b"* text=auto eol=lf\n"
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage",
            "htmlcov/"} <= set(gitignore)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert pyproject.splitlines()[0] == ("# Constant Use is a Binary Ninja plugin, not an installable Python "
                                         "distribution.")
    assert 'testpaths = ["tests"]' in pyproject and 'addopts = "--import-mode=importlib -q"' in pyproject
    for line in ("fail_under = 90", "branch = true", 'include = ["constant_use/core/*"]',
                 'source = ["constant_use/core"]', "show_missing = true"):
        assert line in pyproject, line
    assert (ROOT / "constant_use" / "__init__.py").is_file()
    assert (ROOT / "constant_use" / "core" / "__init__.py").is_file()


def test_readme_documents_commands_settings_and_test_variables():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    from constant_use import plugin

    assert len(plugin.COMMANDS) == 4
    for _method, name, *_rest in plugin.COMMANDS:
        assert f"Plugins > {plugin.MENU} > {name}" in readme, name
    for key, properties in plugin.SETTINGS:
        assert f"`constant_use.{key}`" in readme and f"| {properties['title']} |" in readme, key
        assert f"| {str(properties['default']).lower()} |" in readme, key
    variables = set()
    for path in sorted((ROOT / "tests").glob("*.py")):
        variables |= set(re.findall(r"""os\.environ(?:\.get\(|\[)\s*["']([A-Z][A-Z0-9_]*)["']""",
                                    path.read_text(encoding="utf-8")))
    variables.discard("LOCALAPPDATA")  # where Binary Ninja is looked for, not a switch
    variables.discard("ProgramFiles")
    assert variables == {"BN_PYTHON_API", "CONSTANT_USE_PERF"}
    for variable in sorted(variables):
        assert f"| `{variable}` |" in readme, variable
    for heading in ("## Features", "## Installation", "## Usage", "## Settings", "## Output", "## Limitations",
                    "## Prior art", "## Development", "## License"):
        assert f"\n{heading}\n" in readme, heading


def test_readme_documents_the_output_formats():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    from constant_use.core.annotate import PREFIX
    from constant_use.core.export import CSV_COLUMNS, JSON_FORMAT, JSON_VERSION

    assert ", ".join(f"`{column}`" for column in CSV_COLUMNS) in readme.replace("\n  ", " ")
    assert f'`"format": "{JSON_FORMAT}"`, `"version": {JSON_VERSION}`' in readme
    assert f"`{PREFIX} <target> arg<N>: <value>" in readme and "`<target> arg<N>: <values>`" in readme
    assert "run_query(bv, address, parameter_index" in readme


def test_prior_art_is_credited_humbly(manifest):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    prior = readme.split("\n## Prior art\n", 1)[1].split("\n## ", 1)[0]
    for text in ("ShowConstantUse", "NationalSecurityAgency", "Apache-2.0", "IDAnalysister", "l0yuee", "argtracker",
                 "Mandiant", "FIDL", "MIPS Call Analyzer", "funcap", "SearchFunctionCallPattern.py", "Mole",
                 "cyber-defence-campus", "Annotate Functions", "logrn", "arborist", "Format String Analysis",
                 "String Decoder", "MIT license", "No code from these projects is used",
                 "not affiliated with or endorsed by", "thanks"):
        assert text in prior, text
    for text in (readme, manifest["longdescription"]):
        assert not BOASTS.search(text), BOASTS.search(text)
    assert readme.endswith("\nMIT, see [LICENSE](LICENSE).\n")


def test_no_dashes_or_byline_in_published_text(manifest):
    published = [(ROOT / "README.md").read_text(encoding="utf-8"), (ROOT / "plugin.json").read_text(encoding="utf-8"),
                 (ROOT / ".github" / "PROVENANCE.md").read_text(encoding="utf-8"),
                 (ROOT / "tests" / "fake_binaryninja" / "PROVENANCE.md").read_text(encoding="utf-8")]
    for text in published:
        assert not [dash for dash in DASHES if dash in text]
    readme = published[0]
    assert "Kazuma Matsumoto" not in readme and "Matsumoto" not in readme
    for pattern in (r"\bby Kazuma\b", r"\bAuthor:", r"\bCreated by\b"):
        assert not re.search(pattern, readme), pattern


def test_no_machine_paths_in_shipped_files():
    """No file of the repository names a home directory or a path of the development machine."""
    patterns = [p.lower() for p in ("C:" + "/Users", "C:" + "\\Users", "C:" + "\\\\Users", "C:" + "/Tools",
                                    "C:" + "\\Tools", "/" + "home/", "/" + "Users/", "$" + "HOME", "~" + "/")]
    skipped = {".git", "__pycache__", ".pytest_cache", "htmlcov"}
    checked = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or skipped & set(path.relative_to(ROOT).parts) or path.suffix in (".gz", ".pyc") \
                or path.name == ".coverage":
            continue
        text = path.read_bytes().decode("utf-8", "replace").lower()
        assert not [p for p in patterns if p in text], path
        checked += 1
    assert checked >= 40


def test_no_test_data_directory_and_no_large_files():
    """Every fixture is built by the tests: no tests/data directory, no file over 64 KiB."""
    assert not (ROOT / "tests" / "data").exists()
    skipped = {".git", "__pycache__", ".pytest_cache", "htmlcov"}
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and not skipped & set(path.relative_to(ROOT).parts) and path.name != ".coverage":
            assert path.stat().st_size <= 64 * 1024, path


def test_workflows():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "python -m coverage run -m pytest tests/" in ci and "python -m coverage report" in ci
    for version in ("3.10", "3.11", "3.12", "3.13"):
        assert f'"{version}"' in ci, version
    assert "os: [ubuntu-latest, windows-latest]" in ci and "fail-fast: false" in ci
    assert "macos" not in ci
    assert "Core coverage (at least 90%)" in ci and 'pip install pytest "coverage[toml]"' in ci
    assert "push:" in ci and "pull_request:" in ci and "contents: read" in ci
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "uses: Vector35/plugin_actions@v1" in release and "workflow_dispatch:" in release
