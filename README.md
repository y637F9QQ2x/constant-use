# Constant Use

Constant Use lists the values that reach a parameter of a function or an
import at each call site Binary Ninja lists for it: registry keys, access
masks, IOCTL codes, allocation sizes, flags, decryption keys. Pick a parameter
(or a variable read at a High Level IL line) and get a Markdown report with the
distinct values and their callers, a table of every call site, a reason for
every value that could not be traced, an optional CSV or JSON export and
optional tags and comments at the call sites.

All commands are in the `Plugins > Constant Use` menu; the settings are under
`Settings > Constant Use` (keys `constant_use.*`); log messages come from the
`Constant Use` logger.

## Features

### Targets

The target can be a function, a thunk, a PE import (its IAT entry) or an ELF
extern symbol, and any of its parameters can be traced. The prototype comes
from the function type or from the import's data variable type. Without a
prototype, or for the variable arguments of a varargs function, the parameter
is given by number. A third command starts from a variable read at a High
Level IL line.

### Tracing through MLIL SSA

At each call the argument expression is read from the call's MLIL SSA form and
followed backwards through SSA copies, phi joins (one row per source) and zero
extension, sign extension and truncation, which are applied to the value
exactly. Constants Binary Ninja already knows for an expression or an SSA
variable are used directly.

At a variable use, Binary Ninja's possible values at that point come first;
they take the branches before the use into account. A constant or a finite set
at the use is the answer. Excluded values and ranges at the use remove the
constants they rule out, also among the values that callers pass, and the
other rows get a note. The report counts the values left out that way.

### Wrapper functions

When the value is the calling function's own parameter (an SSA variable of
version 0 that is in its parameter list), the callers of that function are
traced in turn, as many levels up as Wrapper Levels allows (3 by default, at
most 16). Each row keeps the path of wrapper calls it went through. A
self-recursive or mutually recursive wrapper is cut, and the row says so. A
wrapper that is expanded twice (a diamond in the call graph) is traced once,
and the rows never depend on the order in which the call sites are listed.

### Thunks

Calls of a thunk (`j_X` jumping to `X`) are listed at the thunk's callers, up
to 4 thunks deep; a call reached through two thunks is listed once. When the
target itself is a thunk, the calls of its destination are listed as well, and
the report says so.

### Value sets and ranges

Binary Ninja's possible values of an expression that is not a plain copy are
reported as they are: a set of values (`{0x0, 0x1}`), a set of excluded values
(`not {0x0}`), signed and unsigned ranges (`0x0 to 0xff step 0x1`, never
expanded) and lookup tables. A row keeps the smallest members of a large set
(Values Shown per Set) and the count of all of them (`and 9936 more`).

### Untraced values

Each value that could not be traced carries one of these reasons:

- wrapper level limit
- no direct callers (exported, callback or indirect call)
- callers that cannot be read
- recursion
- too few arguments at the call
- a jump rather than a call
- return value of another call (with its name)
- aliased variable
- load from writable memory (with the initial value from the file)
- entry value of a register that is not a parameter (fix the prototype and
  re-run)
- composite parameter
- floating-point constant
- values ruled out at the use
- an SSA loop without a definition
- unknown expression
- IL node budget
- analysis error

### Rendering

Each value is shown in hex, and in signed decimal when its top bit is set. A 1-
or 2-byte value also shows its character. A value of an enumeration parameter
is shown as its member or flag combination; a value of a parameter typed
exactly `HKEY` as the Windows predefined registry key (`HKEY_CLASSES_ROOT` to
`HKEY_CURRENT_USER_LOCAL_SETTINGS`), and a value of one typed exactly `HANDLE`
as the pseudo handle (`-1`, `-2`, `-4`, `-5`, `-6`).

For a value Binary Ninja knows as a pointer, or any value of a pointer
parameter, the string at that address is shown: Binary Ninja's string that
starts there, else ASCII, UTF-8 or UTF-16LE decoded from at most 512 bytes. Any
value that is a valid address in the view also shows the symbol at that
address. Loads from read-only data are shown as constants with their address; a
value read from the import table is shown as the address of that import.

### Distinct values

The report lists each value with the number of call sites that pass exactly
it, the number of other call sites that pass it as one of several values (a
set, or the branches of a phi join), and the calling functions. A call site
reached through several wrapper paths counts once.

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`) once it
is listed there, or copy (or clone) this repository into the Binary Ninja user
plugin directory (`Plugins > Open Plugin Folder...`) and restart Binary Ninja.
It needs Binary Ninja build 10601 or later with Python 3 and no other packages.

## Usage

| Command | What it does |
|---|---|
| Plugins > Constant Use > Values Passed to This Function... | (function context menu) Asks for a parameter of the current function and lists the values its callers pass. |
| Plugins > Constant Use > Values Passed at Call or Import... | (address context menu) The target is the function called by the call at the address; else the import, extern symbol or IAT entry at the address; else the function that starts there. |
| Plugins > Constant Use > Values of Variable at This Line... | (High Level IL) Asks for a variable read at the line and lists its values there; when the value is the function's parameter, the callers are traced as for a parameter. |
| Plugins > Constant Use > Remove Tags and Comments | Removes every "Constant Use" tag and every `[constant-use]` comment line (asks first; other tags and comment text stay; one undo step). |

The three tracing commands show one form: the parameter (a list from the
prototype, or a number counted from 1), the wrapper levels, whether to tag and
comment the call sites, and an optional file name (`.json` writes JSON, any
other name CSV). The trace runs as a background task with Cancel; one task
runs per view at a time. A cancelled trace shows the rows found so far and
writes no tags, comments or file. The value lookups, the counts and the export
can be cancelled as well, and nothing is written when they are.

Without the UI (headless Binary Ninja), the commands log how to call the
scripting entry instead of asking:

```python
# the module is the plugin's "plugin" module; the logged message prints its full name
result, markdown = plugin.run_query(bv, address, parameter_index, depth=3, tag=False, comment=False,
                                    save_to="values.csv")
for row in result.rows:
    print(hex(row.address), row.function_name, row.fact.kind, row.fact.value, row.fact.reason)
```

`address` is resolved like the address command; `parameter_index` counts
from 0; `depth` defaults to the Wrapper Levels setting.

## Settings

| Setting | Title | Default | Meaning |
|---|---|---|---|
| `constant_use.maxDepth` | Wrapper Levels | 3 | How many levels of wrapper functions are followed (0 to 16; 0 lists the direct call sites only). |
| `constant_use.maxCallSites` | Call Site Limit | 20000 | Most call sites traced in one run, over all levels (1 to 200000). |
| `constant_use.maxSetValues` | Values Shown per Set | 64 | Most members of one value set kept, shown, counted and exported (1 to 4096); the rest are counted. |
| `constant_use.followThunks` | Follow Thunks | true | List the callers of thunks instead of the thunks. |
| `constant_use.tagCallSites` | Tag Call Sites | false | Preselects tagging in the form. |
| `constant_use.commentCallSites` | Comment Call Sites | false | Preselects commenting in the form. |

Out-of-range values are clamped. No per-view metadata is stored.

## Output

Constant Use has no Qt UI. Names and strings from the binary are escaped
before they reach the report, the files, the tags and the comments.

- **Report** (Markdown, with a plain-text version): a header (target,
  parameter with its name and type, wrapper levels, call sites visited, rows,
  distinct values, resolved share, and notes when the trace was cancelled or
  truncated, values were ruled out at the use, the target is a thunk or
  analysis is still running), then `Values` (value, rendering,
  count, count in a set, callers), `Call sites` sorted by address (address,
  caller, value, details, wrapper path, thunks), `Not traced` (reason, rows,
  first call sites) and `Annotations` when tags or comments were written. At
  most 5000 rows are shown; the export has all of them.
- **CSV** columns: `call_site`, `caller`, `depth`, `path`, `via`, `kind`,
  `value_hex`, `value_signed`, `values`, `ranges`, `size`, `rendered`,
  `string`, `symbol`, `enum`, `reason`. The `values` cell lists as many
  members as fit in one cell, then `+N more`. Text cells that start with `=`,
  `+`, `-`, `@`, a tab or a carriage return get a leading `'`.
- **JSON** (`"format": "constant-use"`, `"version": 1`, sorted keys): `target`,
  `parameter`, `limits`, `summary` (row and kind counts, untraced reasons,
  warnings, notes, values not counted), `values` (distinct values with counts
  and callers) and `rows` (one object per row with the value as a number and
  a hex string, the members of a set in `values` with `values_more` counting
  the rest, the path, the rendering and the reason).
- **Tags** of type "Constant Use" at each call site, with the text
  `<target> arg<N>: <values>` (at most 200 characters). For a variable at a
  line, `<target> arg<N>` is `<function>@<address> <variable>`.
- **Comments** at each call site, one line per value:
  `[constant-use] <target> arg<N>: <value> (<details>) via <wrappers>`, at most
  8 lines and an `and N more values` line. The rest of the comment is kept.

Binary Ninja's Tags sidebar lists the tags, sortable, and a click on one
navigates to its call site. Tags and comments of one run are one undo step, a
re-run replaces only its own tags and lines, and the Remove Tags and Comments
command removes them all.

Row kinds: `constant`, `set`, `not-in-set`, `range`, `stack-address` (the
address of a local variable), `global` (a load from writable data, or the
address of an import read from the import table), `call-result` and
`untraced`.

## Limitations

- Call sites are what Binary Ninja lists as callers. Calls through function
  pointers, vtables and callbacks are not found, so a wrapper reached only
  that way stops with "no direct callers". For an import or extern symbol,
  the calls are the ones Binary Ninja lists as callers of the import table
  entry or the symbol; where it lists only a stub (an ELF PLT entry, for
  example), pick that stub's function instead.
- Arithmetic, memory (address-taken locals, loads through pointers) and other
  expressions are not walked: they use Binary Ninja's possible values of that
  expression, or are reported with a reason. A branch condition before a use
  counts only as far as Binary Ninja's possible values at that use express it.
- A range under a conversion other than zero extension of non-negative
  bounds is shown as it was before the conversion, with a note that names it
  (`range before truncation`, `range before sign extension` or `range before
  zero extension`). Sets are converted member by member. Excluded values
  survive zero and sign extension; after a truncation nothing is excluded any
  more, so such a row says "any value".
- Parameters are matched by their position in the prototype. A wrong
  prototype gives wrong rows; a register that is read on entry but is not a
  parameter is reported as such.
- Floating-point arguments and structures passed by value are not traced.
- Without an MLIL call at a call site (analysis skipped or not finished),
  `Function.get_parameter_at` is asked when the instruction there is a call,
  and such rows are marked as coming from it. Binary Ninja also lists jumps to
  a function among its callers; those rows say "not a call instruction".

The work is capped:

| Cap | Limit |
|---|---|
| Call sites traced in one run | the Call Site Limit setting |
| Rows | 50000 (a row found through wrappers counts once per level) |
| IL nodes per argument | 4096 |
| IL nodes in all | 2,000,000 (filtering a large set by the possible values at a use counts one node per chunk of members) |
| Members of a set a row keeps | the Values Shown per Set setting |
| Set members kept over all rows | 4,000,000 |
| Distinct values counted under Values | 65536 |
| Set members counted under Values | 1,000,000 |
| Set members per row written to an export | 4096 |
| Set members written to an export in all | 262,144 |
| Distinct values whose symbols, strings and enumeration members are looked up | 4096 (those at the lowest call site addresses) |

The report says when a cap was reached, and its call site, row and distinct
value counts then read "at least N"; the log has a warning for each cap. When
values are left out of the lookups, the report notes and logs how many were
not rendered.

## Prior art

Constant Use follows the idea of Ghidra's bundled `ShowConstantUse.java` script ([NationalSecurityAgency/ghidra](https://github.com/NationalSecurityAgency/ghidra), Apache-2.0). That script lists the constants passed to a parameter in a "Constant Values" table with the value, an address preview, the function name and a note, and backtracks through parameters and globals. With thanks to the people who built and shared these related tools:

- [IDAnalysister](https://github.com/l0yuee/IDAnalysister) (l0yuee, MIT license): an IDA Pro framework that finds every call site of a function and extracts the values passed as arguments, with a reason for each value it cannot resolve.
- [argtracker](https://github.com/mandiant/flare-ida) (Jay Smith, Mandiant FLARE, Apache-2.0; the repository is archived): tracks the argument values of function calls in IDA Pro with vivisect.
- [FIDL](https://github.com/mandiant/FIDL) (Carlos Garcia Prado, Mandiant FLARE, MIT license; archived): Hex-Rays helpers such as `find_all_calls_to` that list calls and their arguments.
- [MIPS Call Analyzer](https://github.com/imnotcha0s/mips_call_analyzer) (imnotcha0s; the repository has no license file): an IDA 9 table of the reconstructed arguments of MIPS calls.
- [funcap](https://github.com/deresz/funcap) (deresz; the repository has no license file): records argument values at run time with the IDA debugger.
- [SearchFunctionCallPattern.py](https://github.com/kohnakagawa/ghidra_scripts) (Ko Nakagawa, MIT license): a Ghidra script modelled on ShowConstantUse.
- [Mole](https://github.com/cyber-defence-campus/mole) (Damian Pfammatter and Sergio Paganoni, cyber-defence-campus, Apache-2.0): a Binary Ninja plugin that slices MLIL SSA backwards across functions from the parameters of sink calls and reports source-to-sink paths.
- Binary Ninja plugins that read call-site arguments of chosen functions:
  - [Annotate Functions](https://github.com/bkerler/annotate) (bkerler, with code from John Levy and @carstein, MIT license) annotates them from prototypes.
  - [logrn](https://github.com/sum-catnip/logrn) (catnip, MIT license), [arborist](https://github.com/9hozt/arborist) (ghozt, MIT license) and [Format String Analysis](https://github.com/nshp/binaryninja-printf) (Nick Shipp, MIT license) read one argument (a logger name, a file name, a format string) at every call.
- The Binary Ninja developer cookbook recipe "Querying possible values of a function parameter" and the `Function.get_parameter_at` API (Vector 35).
- String Decoder from this suite, which resolves the pointer and length arguments of string decryptor calls in a similar way.

What Constant Use adds in Binary Ninja:
- Any parameter of any function or import, and a variable read at a High Level IL line.
- Value sets and ranges kept as sets and ranges.
- Copies and phi joins in MLIL SSA followed to the caller's own parameter, and from there a chosen number of wrapper levels up.
- A reason for every value it could not trace.
- Distinct-value counts.
- CSV and JSON export.
- Optional tags and comments at the call sites.

No code from these projects is used; this implementation follows the public Binary Ninja Python API documentation. Constant Use is not affiliated with or endorsed by Vector 35, the National Security Agency, Mandiant, or any of the authors named above.

## Development

The core in `constant_use/core/` uses only the Python standard library and
works on a small oracle interface, so it is tested without Binary Ninja. The
tests replace Binary Ninja with a stand-in of its Python API
(`tests/fake_binaryninja`); `tests/ilgraph.py` builds MLIL SSA functions on it
(including a synthetic copy of the `CreateFileInternal` / `CreateFileW` wrapper
shape of kernelbase.dll), `tests/oracles.py` the dictionary oracles and the
random graphs of the fuzz tests, and `tests/reference.py` a brute-force tracer
without a memo that the property tests compare the tracer with. Every fixture
is built by the tests; the repository holds no binaries. Run what CI runs:

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

The coverage report fails below 90% line and branch coverage of the core.

| Variable | Effect |
|---|---|
| `BN_PYTHON_API` | Binary Ninja's `python` directory: the API conformance test compares the stand-in with its sources (the usual install locations are tried without it; the test is skipped when none is found). |
| `CONSTANT_USE_PERF` | Set to `1` to also assert the CPU-time bounds (30 s) of the scale, fuzz and deduplication tests; without it they run all their work and correctness checks but do not time it. |

## License

Third-party material and credits, with thanks:

- `.github/workflows/release.yml` is the release workflow of
  [Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT license), copied
  unmodified as its header invites; its notice is in `.github/PROVENANCE.md`.
- The stand-in in `tests/fake_binaryninja/` was written for these tests and contains no code
  of Binary Ninja, but it repeats names, signatures and enumeration values of the Binary
  Ninja Python API ([Vector35/binaryninja-api](https://github.com/Vector35/binaryninja-api),
  MIT license, Copyright (c) 2015-2026 Vector 35 Inc); its notice is in
  `tests/fake_binaryninja/PROVENANCE.md`.

MIT, see [LICENSE](LICENSE).
