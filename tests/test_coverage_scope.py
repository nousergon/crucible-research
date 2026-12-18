"""Guard: CI coverage must measure the whole repository source tree."""

from __future__ import annotations

import fnmatch
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CI = ROOT / ".github" / "workflows" / "ci.yml"

# Existing ratchet: the floor may only go up from here.
RATCHET_FLOOR = 0

# Pinned, justified omissions. Each pattern excludes non-source code only.
PINNED_OMIT = {
    "tests/*",  # test code is not production source
    ".venv/*",  # local virtualenv
    "venv/*",  # local virtualenv
}

_SKIP_DIRS = {"tests", ".venv", "venv", ".git", "node_modules", "__pycache__"}


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def _source_modules() -> list[str]:
    mods = []
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT)
        if rel.parts[0] in _SKIP_DIRS or any(
            part.startswith(".") or part == "__pycache__" for part in rel.parts
        ):
            continue
        mods.append(rel.as_posix())
    return sorted(mods)


def _ci_cov_targets() -> list[str]:
    text = CI.read_text()
    return re.findall(r"--cov(?:=|\s+)(\S+)", text)


def test_ci_measures_repository_root():
    targets = _ci_cov_targets()
    assert targets, "ci.yml has no --cov target"
    cov_targets = [t for t in targets if not t.startswith("-")]
    assert cov_targets and all(t.strip("'\"") == "." for t in cov_targets), (
        f"CI --cov must be the repository root '.', got {cov_targets}"
    )


def test_coverage_source_is_repository_root():
    run = _pyproject()["tool"]["coverage"]["run"]
    assert run["source"] == ["."], "coverage source must be the repo root"


def test_root_modules_and_source_dirs_in_scope():
    mods = _source_modules()
    assert mods, "no source modules found"
    root_level = [m for m in mods if "/" not in m]
    source_dirs = {m.split("/")[0] for m in mods if "/" in m}
    assert root_level, "expected root-level modules"
    assert source_dirs, "expected source directories"
    omit = _pyproject()["tool"]["coverage"]["run"].get("omit", [])
    outside = [m for m in mods if any(fnmatch.fnmatch(m, pat) for pat in omit)]
    assert not outside, f"source modules outside measured scope: {outside}"


def test_exactly_one_floor_at_or_above_ratchet():
    cfg = _pyproject()
    floors = []
    report = cfg["tool"]["coverage"].get("report", {})
    if "fail_under" in report:
        floors.append(report["fail_under"])
    ci_text = CI.read_text()
    floors += [int(x) for x in re.findall(r"--cov-fail-under[=\s]+(\d+)", ci_text)]
    pytest_opts = cfg["tool"].get("pytest", {}).get("ini_options", {}).get("addopts", "")
    pytest_opts = " ".join(pytest_opts) if isinstance(pytest_opts, list) else pytest_opts
    floors += [int(x) for x in re.findall(r"--cov-fail-under[=\s]+(\d+)", pytest_opts)]
    assert len(floors) == 1, f"expected exactly one coverage floor, found {floors}"
    assert floors[0] >= RATCHET_FLOOR


def test_omissions_within_pinned_list():
    omit = set(_pyproject()["tool"]["coverage"]["run"].get("omit", []))
    extra = omit - PINNED_OMIT
    assert not extra, f"unjustified coverage omissions: {sorted(extra)}"
