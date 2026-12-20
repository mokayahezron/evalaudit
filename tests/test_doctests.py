"""The Examples blocks in the docstrings have to run.

pytest collects only the tests directory, so a docstring example was never
executed and one of them printed a value the code did not return. This runs
doctest over every module in the package with ELLIPSIS, so an example can
trim a long float or a long summary and still be checked.

Modules are found by walking the package, so a new module with an Examples
block is checked without anyone adding it here.
"""

import doctest
import importlib
import pathlib
import pkgutil
import re

import pytest

import evalaudit

_MODULES = sorted(
    info.name
    for info in pkgutil.iter_modules(evalaudit.__path__, prefix="evalaudit.")
)

# Modules whose docstrings carry runnable examples today. If one loses its
# examples, or they all get skipped, the count check below fails rather than
# the file quietly checking nothing.
_MUST_RUN = {"evalaudit.scores", "evalaudit.compare", "evalaudit.power"}


def _run(name):
    module = importlib.import_module(name)
    return doctest.testmod(
        module, optionflags=doctest.ELLIPSIS, verbose=False, report=True
    )


def test_the_package_walk_finds_the_modules():
    assert _MUST_RUN <= set(_MODULES)


@pytest.mark.parametrize("name", _MODULES)
def test_docstring_examples_run(name):
    result = _run(name)
    assert result.failed == 0, f"{result.failed} example(s) failed in {name}"
    if name in _MUST_RUN:
        assert result.attempted > 0, f"{name} has no examples left to run"


# --------------------------------------------------------------------------
# No release-policy ids in shipped text or in the tests
#
# The 0.7.0 work was decided against numbered policies, a capital P and a
# number up to 18. Revisions add a letter, such as a b, c or d, or a prime
# after the letter. They are kept in a release ledger that never enters the
# repository. Docstrings, comments and messages cited them, and a reader of
# help(audit) cannot look them up. Each rule is now stated in words where
# it applies. The pattern and the examples below are assembled from parts
# so this file does not match itself.
# --------------------------------------------------------------------------

_POLICY_ID = re.compile(
    r"\b" + "P" + r"[0-9]{1,2}(?:[a-z]?['’]|[a-z]?\b)"
)
_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SOURCES = sorted(
    list((_ROOT / "evalaudit").glob("*.py"))
    + list((_ROOT / "tests").glob("*.py"))
)


def test_the_policy_pattern_finds_policy_ids_and_nothing_else():
    p = "P"
    hits = (f"policy {p}13", f"({p}6b, EA-006)", f"{p}9 revised", f"{p}15b.",
            f"{p}1 to {p}18")
    for text in hits:
        assert _POLICY_ID.search(text), text
    misses = ("p-value", "EA-003", "E2E-04", "NEW-20", "pair_id P", "AP1",
              "P100", "P6bx", "M10", "X7")
    for text in misses:
        assert not _POLICY_ID.search(text), text


def test_the_sources_are_found():
    names = {path.name for path in _SOURCES}
    expected = {"audit.py", "_types.py", "test_audit.py", "test_doctests.py"}
    assert expected <= names


@pytest.mark.parametrize("path", _SOURCES, ids=lambda path: path.name)
def test_no_source_file_cites_a_policy_id(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    cited = [
        f"line {number}: {line.strip()}"
        for number, line in enumerate(lines, start=1)
        if _POLICY_ID.search(line)
    ]
    assert not cited, (
        f"{path.name} cites a release-policy id, which readers cannot look "
        f"up. State the rule in words.\n" + "\n".join(cited)
    )


# --------------------------------------------------------------------------
# No release-ledger ids in the package sources
#
# The same ledger numbered review findings with a prefix and a number, such
# as the review prefix followed by -006, and mutants with an M or an X and a
# number. Comments and docstrings in the package cited them in parentheses,
# and a reader of the source cannot look them up either. Each is now a
# short reason, or nothing where the reason is plain. This scans the
# package only, since the tests keep the ids as cross-references to the
# release record. The examples are assembled from parts, as above.
# --------------------------------------------------------------------------

_LEDGER_PREFIXES = ("E" + "A", "E2" + "E", "NE" + "W", "AU" + "D", "R" + "R",
                    "IN" + "P", "STAT" + "S", "AP" + "I", "DOC" + "S")
# A mutant id is an M or an X, a number and an optional letter. The ledger
# writes it alone in parentheses, after "mutant", first in a parenthesised
# note, or two to a pair of parentheses, so any mutant id inside
# parentheses counts, and so does one after the word mutant. A wave and
# agent id such as W1 with A2 joined by a hyphen, and a could-not-check
# item such as CC with a number, come from the same ledger.
_MUTANT = r"\b[" + "M" + "X" + r"][0-9]+[a-z]?\b"


def _balanced(depth):
    """A pair of parentheses with up to ``depth`` more pairs nested in it,
    such as a function call named inside a note."""
    group = r"\([^()]*\)"
    for _ in range(depth):
        group = r"\((?:[^()]|" + group + r")*\)"
    return group


# The text of a note may hold calls, nested up to three deep, on either
# side of the id. An id nested deeper sits inside a pair of its own.
_NOTE_TEXT = r"(?:[^()]|" + _balanced(2) + r")"
_LEDGER_ID = re.compile(
    r"\b(?:" + "|".join(_LEDGER_PREFIXES) + r")-[A-Z]*-?[0-9]"
    + r"|\(" + _NOTE_TEXT + r"*?" + _MUTANT + _NOTE_TEXT + r"*\)"
    + r"|\bmutants?\s+" + _MUTANT
    + r"|\b" + "W" + r"[0-9]+-[A-Z]+[0-9]"
    + r"|\b" + "C" + "C" + r"[0-9]+\b"
)
_PACKAGE_SOURCES = sorted((_ROOT / "evalaudit").glob("*.py"))


def test_the_ledger_pattern_finds_ledger_ids_and_nothing_else():
    ea, e2e, new, aud, rr = _LEDGER_PREFIXES[:5]
    hits = (f"labels ({ea}-013).", f"run ({e2e}-12 l)", f"({new}-17)",
            f"{aud}-C7 persists", f"{rr}-AUDIT-4", f"{rr}-STATS-3",
            f"({'M'}17c)", f"({'X'}6a)", f"{_LEDGER_PREFIXES[5]}-10")
    for text in hits:
        assert _LEDGER_ID.search(text), text
    misses = ("p-value", "1e-300", "two-sided", "(M)", "(X, Y)", "M10 mutants",
              "the E2E scripts", "AREA-1", "(MX1)", "NEW-style", "2 ** (1 - n)")
    for text in misses:
        assert not _LEDGER_ID.search(text), text


def test_the_package_sources_are_found():
    names = {path.name for path in _PACKAGE_SOURCES}
    assert {"audit.py", "_types.py", "agreement.py", "judge.py"} <= names


@pytest.mark.parametrize("path", _PACKAGE_SOURCES, ids=lambda path: path.name)
def test_no_package_file_cites_a_ledger_id(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    cited = [
        f"line {number}: {line.strip()}"
        for number, line in enumerate(lines, start=1)
        if _LEDGER_ID.search(line)
    ]
    assert not cited, (
        f"{path.name} cites a release-ledger id, which readers cannot look "
        f"up. Give the reason in words, or drop it.\n" + "\n".join(cited)
    )


def test_the_policy_pattern_finds_revised_policy_ids():
    p = "P"
    hits = (f"{p}6c", f"under {p}13c", f"({p}13d)", f"{p}6b' strict",
            f"{p}6b’ strict", f"{p}15c:", f"{p}16b.", f"see {p}13d,")
    for text in hits:
        assert _POLICY_ID.search(text), text
    misses = ("P6bx", "P100", "P13cd", "AP13c", "p13c", "(P)", "MP3",
              "the P value", "'P'")
    for text in misses:
        assert not _POLICY_ID.search(text), text


def test_the_ledger_pattern_finds_mutant_ids_in_the_forms_the_ledger_uses():
    m, x = "M", "X"
    hits = (f"(mutant {m}14a)", f"({m}20b, sign rule for u in the Mee cubic)",
            f"({m}12, {m}13)", f"(wave 3b, {m}1)", f"(see {x}6a)",
            f"({m}17c)", f"({x}6a)", f"killed mutant {m}14a here",
            f"two mutants {m}12 and {m}13", f"(W{1}-A2)", f"C{'C'}3",
            f"({m}20b, sign rule for\n    u in the Mee cubic)")
    for text in hits:
        assert _LEDGER_ID.search(text), text
    misses = ("(M)", "(X, Y)", "M10 mutants", "(MX1)", "(m2)", "(x2 faster)",
              "(Mann-Whitney U)", "(max 10)", "(n_boot=40)", "(2 ** (1 - n))",
              "(MXN)", "mutant draws", "CCC", "W-1", "(a, b) and M1 later")
    for text in misses:
        assert not _LEDGER_ID.search(text), text


def _cited_across_lines(pattern, text):
    """Each match with the line it starts on, so a parenthesised note that
    wraps onto the next line is found too."""
    return [
        f"line {text.count(chr(10), 0, hit.start()) + 1}: "
        f"{' '.join(hit.group().split())}"
        for hit in pattern.finditer(text)
    ]


@pytest.mark.parametrize("path", _PACKAGE_SOURCES, ids=lambda path: path.name)
def test_no_package_file_cites_a_ledger_or_policy_id_across_lines(path):
    text = path.read_text(encoding="utf-8")
    cited = (_cited_across_lines(_LEDGER_ID, text)
             + _cited_across_lines(_POLICY_ID, text))
    assert not cited, (
        f"{path.name} cites a release id, which readers cannot look up. Give "
        f"the reason in words, or drop it.\n" + "\n".join(cited)
    )


def test_the_ledger_pattern_finds_a_mutant_id_beside_a_call_in_its_note():
    """A parenthesised note often names a function call, and the call
    brings its own pair of parentheses. The id is still inside the note."""
    m = "M"
    hits = (f"({m}14a; read via _complement(confidence))",
            f"({m}20b, see _mee_root(u) for the cubic)",
            f"(see {m}14a (killed))",
            f"(see f(x) and {m}14a and g(y))",
            f"(as _a(_b(c)) showed, {m}14a)",
            f"(see\n    _mee_root(u), {m}20b)")
    for text in hits:
        assert _LEDGER_ID.search(text), text
    misses = ("(see _mee_root(u) for the cubic)", "(Mann-Whitney U (exact))",
              f"(f(x) and g(y)) then {m}14", "(2 ** (1 - n))",
              f"(a, b) and {m}1 later", "_complement(confidence)",
              "(x (M) y)", "(f(g(h(x))))")
    for text in misses:
        assert not _LEDGER_ID.search(text), text
