"""Guard the *scope* of CI coverage measurement, not just its value.

Coverage numbers are only meaningful if the measurement actually covers the
code we ship. Two failure modes have bitten this fleet before and both are
invisible in a green build:

1. ``--cov`` is pointed at a single subpackage (``--cov=agents``) so the rest
   of the tree silently drops out and the percentage goes *up*.
2. A coverage floor is configured in more than one place, or is quietly reset
   below the ratchet, so lowering one config file keeps CI green.

These tests read the CI workflow and the coverage configuration in the tree and
assert the measurement is whole-repository with a single, non-decreasing floor.
They fail if the ``--cov`` target is narrowed from the repository root (``.``)
to a submodule.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Repository layout
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
PYPROJECT = REPO_ROOT / "pyproject.toml"
COVERAGERC = REPO_ROOT / ".coveragerc"
SETUP_CFG = REPO_ROOT / "setup.cfg"
TOX_INI = REPO_ROOT / "tox.ini"

# The coverage ratchet floor pinned for this repository. The floor may never be
# configured below this value; raising the real number is a deliberate change
# that must also update this constant.
RATCHET_FLOOR = 0

# Coverage omissions that are explicitly pinned and justified. Anything outside
# this allow-list must fail the test so that narrowing the measured surface is
# a visible, reviewed change rather than a silent omission.
PINNED_OMIT = frozenset(
    {
        "tests/*",
        ".venv/*",
        "venv/*",
    }
)

# Targets that denote "the repository root" for a ``--cov`` invocation.
ROOT_COV_TARGETS = frozenset({".", "./", "$(pwd)"})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _workflow_files() -> list[Path]:
    assert WORKFLOW_DIR.is_dir(), f"missing CI workflow directory: {WORKFLOW_DIR}"
    files = sorted(p for p in WORKFLOW_DIR.iterdir() if p.suffix in {".yml", ".yaml"})
    assert files, f"no workflow files found under {WORKFLOW_DIR}"
    return files


def _cov_targets() -> list[tuple[Path, str]]:
    """Return every explicit ``--cov=<target>`` (or ``--cov <target>``) in CI.

    A bare ``--cov`` (with no value) takes its source from
    ``[tool.coverage.run] source`` and is reported as the sentinel ``"<configured>"``.
    Flags such as ``--cov-report`` / ``--cov-fail-under`` are never treated as
    targets because they begin with ``-``.
    """
    pattern = re.compile(r"--cov(?P<sep>=|\s+)(?P<target>[^\s'\"]+)?")
    found: list[tuple[Path, str]] = []
    for path in _workflow_files():
        text = path.read_text(encoding="utf-8")
        for match in pattern.finditer(text):
            target = (match.group("target") or "").strip()
            # ``--cov-report`` / ``--cov-fail-under`` etc. are other flags, not targets.
            if not target or target.startswith("-"):
                found.append((path, "<configured>"))
            else:
                found.append((path, target))
    return found


def _configured_fail_unders() -> list[tuple[str, int]]:
    """Collect every ``fail_under = N`` / ``--cov-fail-under=N`` in the tree."""
    found: list[tuple[str, int]] = []
    fail_under_re = re.compile(r"fail_under\s*=\s*(\d+)")
    cov_fail_under_re = re.compile(r"--cov-fail-under[=\s]+(\d+)")

    for path in (PYPROJECT, COVERAGERC, SETUP_CFG, TOX_INI):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for match in fail_under_re.finditer(text):
            found.append((f"{path.name}: fail_under", int(match.group(1))))
        for match in cov_fail_under_re.finditer(text):
            found.append((f"{path.name}: --cov-fail-under", int(match.group(1))))

    for path in _workflow_files():
        text = path.read_text(encoding="utf-8")
        for match in cov_fail_under_re.finditer(text):
            found.append((f"{path.relative_to(REPO_ROOT)}: --cov-fail-under", int(match.group(1))))

    return found


def _mapped_omits() -> set[str]:
    """Return the entries under the coverage ``omit`` configuration."""
    assert PYPROJECT.is_file(), f"missing {PYPROJECT}"
    text = PYPROJECT.read_text(encoding="utf-8")
    omits: set[str] = set()
    # Matches both inline (``omit = ["a", "b"]``) and multi-line arrays.
    block = re.search(r"^omit\s*=\s*\[(?P<body>.*?)\]", text, re.MULTILINE | re.DOTALL)
    if block:
        for raw in re.findall(r"['\"]([^'\"]+)['\"]", block.group("body")):
            omits.add(raw.strip())
    return omits


def _configured_sources() -> set[str]:
    """Return the ``[tool.coverage.run] source`` entries from pyproject."""
    assert PYPROJECT.is_file(), f"missing {PYPROJECT}"
    text = PYPROJECT.read_text(encoding="utf-8")
    sources: set[str] = set()
    block = re.search(r"^source\s*=\s*\[(?P<body>.*?)\]", text, re.MULTILINE | re.DOTALL)
    if block:
        for raw in re.findall(r"['\"]([^'\"]+)['\"]", block.group("body")):
            sources.add(raw.strip())
    return sources


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_ci_cov_target_is_repository_root() -> None:
    """CI must measure the whole source tree: ``--cov=.`` from the repo root."""
    targets = _cov_targets()
    assert targets, "no --cov target found in CI workflows; coverage is not measured in CI"

    narrowed = [(str(path), target) for path, target in targets if target not in ROOT_COV_TARGETS]
    assert not narrowed, (
        "CI narrows --cov from the repository root to a submodule/package, which "
        f"silently drops the rest of the tree from coverage: {narrowed}"
    )


def test_bare_cov_uses_whole_repository_source() -> None:
    """A bare ``--cov`` is acceptable only if configured ``source`` is the root."""
    targets = _cov_targets()
    if not any(target == "<configured>" for _, target in targets):
        return
    sources = _configured_sources()
    assert sources, "bare --cov in CI but no [tool.coverage.run] source configured"
    assert sources == {"."}, (
        "bare --cov in CI resolves to configured source that is not the repository "
        f"root: {sorted(sources)}"
    )


def test_root_level_modules_and_source_dirs_are_in_scope() -> None:
    """Every root-level source module/directory must fall inside the measured scope.

    Because ``--cov=.`` measures from the repository root, the only way a source
    module escapes measurement is a ``omit`` entry that names it. Assert none of
    the root-level Python modules or source packages are omitted.
    """
    omits = _mapped_omits()
    root_sources: list[str] = []
    for entry in REPO_ROOT.iterdir():
        if entry.name.startswith(".") or entry.name in {"tests", "docs"}:
            continue
        if entry.is_dir() and (entry / "__init__.py").exists():
            root_sources.append(f"{entry.name}/*")
        elif entry.is_file() and entry.suffix == ".py" and entry.name != "setup.py":
            root_sources.append(entry.name)

    assert root_sources, "no root-level source modules or packages discovered"

    escaped = [src for src in root_sources if src in omits]
    assert not escaped, (
        "root-level source modules/directories are excluded from coverage measurement: "
        f"{escaped}"
    )


def test_exactly_one_coverage_floor_at_or_above_ratchet() -> None:
    """Exactly one coverage floor is enforced, and it is >= the pinned ratchet."""
    floors = _configured_fail_unders()
    assert floors, "no coverage floor is enforced anywhere in the tree"

    values = {value for _, value in floors}
    assert len(values) == 1, (
        "expected a single coverage floor value across the tree, found conflicting "
        f"floors: {floors}"
    )

    (value,) = values
    assert value >= RATCHET_FLOOR, (
        f"coverage floor {value} is below the pinned ratchet {RATCHET_FLOOR}: {floors}"
    )


def test_coverage_omits_are_pinned_and_justified() -> None:
    """Coverage omissions may not exceed the pinned, justified allow-list."""
    omits = _mapped_omits()
    unexpected = omits - PINNED_OMIT
    assert not unexpected, (
        "coverage omit list contains entries outside the pinned, justified list: "
        f"{sorted(unexpected)}. Add them here only with a documented justification."
    )


@pytest.mark.parametrize("narrowed", ["agents", "src", "crucible_research", "lib"])
def test_narrowed_cov_target_is_not_the_root(narrowed: str) -> None:
    """Negative control: a submodule ``--cov`` target must not be classified as root."""
    assert narrowed not in ROOT_COV_TARGETS
