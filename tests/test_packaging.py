"""The sdist and the wheel ship a fixed list of files, wherever they are built.

The sdist used to take every file that .gitignore did not name. Built from
a working copy, that let in local tool folders, and nothing kept out agent
notes, release records or scratch files. .gitignore is a weak guard anyway.
hatchling ignores it when the checkout sits inside a folder that .gitignore
names, such as outputs or build.

So pyproject.toml lists the files each archive takes. The package modules,
the data and the documents are listed by name, and the Python files of the
tests, the examples and the analysis by folder. The first tests read that
list. It has to name every file a user needs, no entry may take an agent
note, a release record or a scratch file, and no other option may add files
the list does not name. They need tomllib, which came in Python 3.11, and
skip before it.

The last two tests ask hatchling to build both archives, once from a
checkout made here that holds the needed files and a spread of files that
must stay out, and once from this checkout. They skip when hatchling is not
installed. The dev extra does not install it, so install it to run them
before a release.
"""

import ast
import fnmatch
import importlib.util
import pathlib
import tarfile
import zipfile

import pytest

try:
    import tomllib
except ImportError:  # Python 3.9 and 3.10
    tomllib = None


ROOT = pathlib.Path(__file__).resolve().parent.parent

needs_tomllib = pytest.mark.skipif(
    tomllib is None, reason="reading pyproject.toml needs tomllib, from Python 3.11"
)
needs_hatchling = pytest.mark.skipif(
    importlib.util.find_spec("hatchling") is None,
    reason="hatchling is not installed",
)

# The package, module by module.
MODULES = (
    "evalaudit/__init__.py",
    "evalaudit/_types.py",
    "evalaudit/agreement.py",
    "evalaudit/audit.py",
    "evalaudit/compare.py",
    "evalaudit/judge.py",
    "evalaudit/pairwise.py",
    "evalaudit/power.py",
    "evalaudit/scores.py",
)

# What else a user of the sdist needs. The tests read the data, the README,
# the CHANGELOG and the example studies, and the README links to the
# analysis.
NEEDED = MODULES + (
    "README.md",
    "CHANGELOG.md",
    "LICENSE",
    "pyproject.toml",
    "tests/__init__.py",
    "tests/test_packaging.py",
    "tests/data/README.md",
    "tests/data/make_mt_bench_csv.py",
    "tests/data/mt_bench_gpt4_pair.csv",
    "tests/data/mt_bench_human.csv",
    "examples/coverage_validation_study.py",
    "analysis/README.md",
    "analysis/mt-bench.md",
    "analysis/output/q1_comparisons_ratings.csv",
    "analysis/q1_check_v021.py",
    "analysis/q1_leaderboard.py",
    "analysis/q2_human_agreement.py",
    "analysis/q3_alignment.py",
    "analysis/q5_judge_against_human_baseline.py",
)

# The folders whose Python files ship by folder.
PYTHON_FOLDERS = ("tests", "examples", "analysis")

# Files that must stay out of both archives. Agent notes, release records,
# scratch files and local tool and build folders, at the root and inside
# each folder the sdist takes. The last three are repository files a user
# of the sdist has no use for.
STAY_OUT = (
    "AGENTS.md",
    "CLAUDE.md",
    "SKILL.md",
    "AUDIT.md",
    "LEDGER.md",
    "notes.tmp",
    "run.jsonl",
    ".env",
    ".coverage",
    "scratch.py",
    "outputs/release/LEDGER.md",
    "outputs/release/work/probe.py",
    ".claude/settings.local.json",
    ".claude/worktrees/w1/evalaudit/__init__.py",
    "dist/evalaudit-0.6.0.tar.gz",
    "build/lib/evalaudit/__init__.py",
    "evalaudit.egg-info/PKG-INFO",
    "htmlcov/index.html",
    ".ipynb_checkpoints/notes.ipynb",
    "venv/Lib/site.py",
    "evalaudit/AGENTS.md",
    "evalaudit/notes.md",
    "evalaudit/scratch.tmp",
    "evalaudit/run.jsonl",
    "evalaudit/.env",
    "evalaudit/scratch.py",
    "evalaudit/.claude/notes.md",
    "evalaudit/__pycache__/judge.cpython-313.pyc",
    "tests/CLAUDE.md",
    "tests/run.jsonl",
    "tests/.claude/notes.md",
    "tests/outputs/probe.py",
    "tests/data/scratch.tmp",
    "tests/data/results.csv",
    "examples/AGENTS.md",
    "examples/out.jsonl",
    "examples/notes.tmp",
    "analysis/SKILL.md",
    "analysis/scratch.tmp",
    "analysis/output/run.jsonl",
    "analysis/output/scratch.csv",
    ".gitattributes",
    ".github/workflows/tests.yml",
    "examples/.gitkeep",
)


def _build_config():
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f).get("tool", {}).get("hatch", {}).get("build", {})


def _include(target):
    patterns = _build_config().get("targets", {}).get(target, {}).get("include")
    if not patterns:
        pytest.fail(
            f"pyproject.toml gives the {target} no include list, so nothing "
            f"limits it to the files a user needs"
        )
    return patterns


def _takes(pattern, path):
    """Whether an include entry takes a file, as hatchling reads it.

    The entries are gitignore patterns anchored at the root, with no ** and
    no negation, as a test below checks. Such a pattern takes a path when
    its parts match the leading parts of the path one for one, so an entry
    that matches a folder takes everything in it.
    """
    parts = pattern.lstrip("/").split("/")
    names = path.split("/")
    return len(names) >= len(parts) and all(
        fnmatch.fnmatchcase(name, part) for name, part in zip(names, parts)
    )


def _taken(patterns, paths):
    return sorted(p for p in paths if any(_takes(x, p) for x in patterns))


def _imported_modules():
    """The package's modules that __init__.py imports, directly or in turn."""
    folder = pathlib.Path(importlib.util.find_spec("evalaudit").origin).parent
    seen, todo = set(), ["__init__"]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        tree = ast.parse((folder / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                if node.module:
                    todo.append(node.module.split(".")[0])
                else:
                    todo.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                if node.level == 0 and parts[0] == "evalaudit" and len(parts) > 1:
                    todo.append(parts[1])
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if parts[0] == "evalaudit" and len(parts) > 1:
                        todo.append(parts[1])
    return sorted(f"evalaudit/{name}.py" for name in seen)


def _checkout_python_files():
    """The Python files this checkout holds in the folders that ship by folder."""
    return {
        path.relative_to(ROOT).as_posix()
        for folder in PYTHON_FOLDERS
        for path in (ROOT / folder).glob("*.py")
    }


# --------------------------------------------------------------------------
# The include lists in pyproject.toml
# --------------------------------------------------------------------------


@needs_tomllib
@pytest.mark.parametrize("target", ["wheel", "sdist"])
def test_nothing_in_the_build_config_adds_files_the_list_does_not_name(target):
    """hatchling takes every file in a folder that packages or only-include
    names, whatever the include list says. force-include, artifacts and
    build hooks add files of their own."""
    _include(target)
    build = _build_config()
    tables = {
        f"tool.hatch.build.targets.{target}": build.get("targets", {}).get(target, {}),
        "tool.hatch.build": build,
    }
    for where, table in tables.items():
        for key in ("packages", "only-include", "force-include", "artifacts", "hooks"):
            assert key not in table, (
                f"{where} sets {key}, which lets in files the include list "
                f"does not name"
            )


@needs_tomllib
@pytest.mark.parametrize("target", ["wheel", "sdist"])
def test_every_entry_names_files_from_the_root(target):
    """Each entry starts at the root and names one file, or the Python files
    of one folder. An entry with ** or a wildcard folder could take a file
    at any depth. A negated entry or one that ends in / names no file."""
    for pattern in _include(target):
        assert pattern.startswith("/"), pattern
        assert "**" not in pattern and not pattern.endswith("/"), pattern
        folders, name = pattern.rsplit("/", 1)
        assert not set(folders) & set("*?[]!"), pattern
        assert name == "*.py" or not set(name) & set("*?[]!"), pattern


@needs_tomllib
def test_the_sdist_list_takes_every_file_a_user_needs():
    needed = set(NEEDED) | set(_imported_modules()) | _checkout_python_files()
    patterns = _include("sdist")
    missing = sorted(needed - set(_taken(patterns, needed)))
    assert not missing, f"the sdist leaves out {missing}"


@needs_tomllib
def test_the_wheel_list_takes_every_module_and_nothing_else():
    patterns = _include("wheel")
    modules = set(MODULES) | set(_imported_modules())
    missing = sorted(modules - set(_taken(patterns, modules)))
    assert not missing, f"the wheel leaves out {missing}"
    others = [p for p in NEEDED if p not in modules]
    assert not _taken(patterns, others)


@needs_tomllib
@pytest.mark.parametrize("target", ["wheel", "sdist"])
def test_no_entry_takes_a_note_a_record_or_a_scratch_file(target):
    taken = _taken(_include(target), STAY_OUT)
    assert not taken, f"the {target} would take {taken}"


# --------------------------------------------------------------------------
# What hatchling builds
# --------------------------------------------------------------------------


def _build(root, out):
    """Build both archives from a checkout and list the files in each.

    The sdist loses its top folder and PKG-INFO, and the wheel its
    dist-info folder, since hatchling writes those itself.
    """
    from hatchling.builders.sdist import SdistBuilder
    from hatchling.builders.wheel import WheelBuilder

    (sdist_path,) = SdistBuilder(str(root)).build(directory=str(out))
    (wheel_path,) = WheelBuilder(str(root)).build(directory=str(out))
    with tarfile.open(sdist_path) as tar:
        sdist = {m.name.split("/", 1)[1] for m in tar.getmembers() if m.isfile()}
    with zipfile.ZipFile(wheel_path) as whl:
        wheel = {name for name in whl.namelist() if ".dist-info/" not in name}
    return sdist - {"PKG-INFO"}, wheel


@needs_hatchling
def test_hatchling_builds_the_listed_files_wherever_the_checkout_sits(tmp_path):
    """A checkout inside a folder that .gitignore names gets no help from
    .gitignore, and neither does one whose .gitignore names nothing. Each
    one has to build the same two archives."""
    new_python = ("tests/test_new.py", "examples/new_study.py", "analysis/q9_new.py")
    ignores = {"empty": ""}
    if (ROOT / ".gitignore").is_file():
        ignores["as in this checkout"] = (ROOT / ".gitignore").read_text(encoding="utf-8")
    wrong = []
    for n, (folder, ignore) in enumerate(
        (folder, ignore) for folder in ("checkout", "outputs", "build") for ignore in ignores
    ):
        root = tmp_path / str(n) / folder / "evalaudit"
        for path in NEEDED + new_python + STAY_OUT:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(f"{path}\n", encoding="utf-8")
        (root / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
        (root / ".gitignore").write_text(ignores[ignore], encoding="utf-8")
        sdist, wheel = _build(root, tmp_path / str(n) / "dist")
        expected_sdist = set(NEEDED) | set(new_python) | {".gitignore"}
        if sdist != expected_sdist or wheel != set(MODULES):
            wrong.append(
                f"inside {folder}/ with a .gitignore {ignore}: the sdist adds "
                f"{sorted(sdist - expected_sdist)} and drops "
                f"{sorted(expected_sdist - sdist)}, the wheel adds "
                f"{sorted(wheel - set(MODULES))} and drops "
                f"{sorted(set(MODULES) - wheel)}"
            )
    assert not wrong, "\n".join(wrong)


@needs_hatchling
def test_hatchling_builds_only_the_listed_files_from_this_checkout(tmp_path):
    """Whatever else this checkout holds, the sdist has the files a user
    needs and the Python files of the tests, examples and analysis, and
    the wheel has the modules the package imports."""
    sdist, wheel = _build(ROOT, tmp_path)
    modules = set(_imported_modules())
    present = {p for p in NEEDED if (ROOT / p).is_file()}
    expected_sdist = present | modules | _checkout_python_files()
    expected_sdist |= sdist & {".gitignore"}
    assert sorted(sdist - expected_sdist) == [], "the sdist takes more"
    assert sorted(expected_sdist - sdist) == [], "the sdist leaves out"
    assert wheel == modules


# --------------------------------------------------------------------------
# The license files
# --------------------------------------------------------------------------

# Root files that hatchling's default license globs, LICEN[CS]E*, COPYING*,
# NOTICE* and AUTHORS*, take into both archives whatever the include lists
# say. It copies them into the sdist and into the wheel's dist-info folder,
# and names each in the metadata.
LICENSE_LOOKALIKES = (
    "LICENSE.tmp",
    "LICENSE-draft.md",
    "LICENCE",
    "COPYING.txt",
    "NOTICE",
    "AUTHORS.md",
)


@needs_tomllib
def test_the_license_file_is_named_in_pyproject():
    """With no license-files, hatchling falls back on its default globs."""
    with open(ROOT / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)["project"]
    assert "license-files" in project, (
        "pyproject.toml names no license-files, so hatchling ships every "
        "root file its default globs match"
    )
    files = project["license-files"]
    if isinstance(files, dict):
        files = files.get("globs", files.get("paths"))
    assert files == ["LICENSE"]


@needs_hatchling
def test_only_the_license_ships_as_a_license_file(tmp_path):
    root = tmp_path / "checkout" / "evalaudit"
    for path in NEEDED + LICENSE_LOOKALIKES:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(f"{path}\n", encoding="utf-8")
    (root / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
    out = tmp_path / "dist"
    sdist, wheel = _build(root, out)
    assert sorted(sdist & set(LICENSE_LOOKALIKES)) == []
    assert "LICENSE" in sdist
    (sdist_path,) = out.glob("*.tar.gz")
    with tarfile.open(sdist_path) as tar:
        (info,) = [m for m in tar.getmembers()
                   if m.name.split("/", 1)[1] == "PKG-INFO"]
        sdist_meta = tar.extractfile(info).read().decode("utf-8")
    (wheel_path,) = out.glob("*.whl")
    with zipfile.ZipFile(wheel_path) as whl:
        names = whl.namelist()
        licenses = sorted(
            name.split(".dist-info/", 1)[1] for name in names
            if ".dist-info/licenses/" in name
        )
        (meta,) = [name for name in names if name.endswith(".dist-info/METADATA")]
        wheel_meta = whl.read(meta).decode("utf-8")
    assert licenses == ["licenses/LICENSE"]
    for text in (sdist_meta, wheel_meta):
        named = [line for line in text.splitlines()
                 if line.startswith("License-File:")]
        # The field came with core metadata 2.4. hatchling 1.26, the oldest
        # the build accepts, writes 2.3 and ships the file without it.
        (version,) = [line.split(":")[1] for line in text.splitlines()
                      if line.startswith("Metadata-Version:")]
        has_the_field = tuple(map(int, version.split("."))) >= (2, 4)
        assert named == (["License-File: LICENSE"] if has_the_field else [])


@needs_tomllib
def test_license_files_is_the_list_pep_639_asks_for():
    """A table under license-files is the form hatchling read before it took
    up PEP 639. The standard form is a list of globs."""
    with open(ROOT / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)["project"]
    assert project["license-files"] == ["LICENSE"]


@needs_tomllib
def test_the_build_asks_for_a_hatchling_that_reads_the_list():
    """hatchling 1.25.0 stops on the list with "Field
    `project.license-files` must be a table". 1.26.0 is the first release
    that builds with it. Both were tried with python -m build."""
    requirements = pytest.importorskip("packaging.requirements")
    with open(ROOT / "pyproject.toml", "rb") as f:
        (line,) = tomllib.load(f)["build-system"]["requires"]
    wanted = requirements.Requirement(line)
    assert wanted.name == "hatchling"
    assert not wanted.specifier.contains("1.25.0")
    assert wanted.specifier.contains("1.26.0")
    assert wanted.specifier.contains("1.33.0")
