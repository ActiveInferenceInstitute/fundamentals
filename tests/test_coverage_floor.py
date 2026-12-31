"""The full gate's exact coverage-floor check must bite below the declared value."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_coverage_floor.py"


def declared_floor() -> float:
    """Return the floor declared in ``pyproject.toml``."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return float(data["tool"]["coverage"]["report"]["fail_under"])


def run_checker(tmp_path: Path, percent: float) -> subprocess.CompletedProcess[str]:
    """Run the checker against a synthetic coverage report."""
    report = tmp_path / "coverage.json"
    report.write_text(json.dumps({"totals": {"percent_covered": percent}}), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(CHECKER), str(report)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_below_floor_fails(tmp_path: Path) -> None:
    """A total below the declared value fails even if it rounds to the same percent."""
    floor = declared_floor()
    result = run_checker(tmp_path, floor - 0.01)
    assert result.returncode == 1
    assert "below the declared floor" in result.stderr


def test_above_floor_passes(tmp_path: Path) -> None:
    """A total above the declared value passes."""
    floor = declared_floor()
    result = run_checker(tmp_path, floor + 0.01)
    assert result.returncode == 0
    assert "meets the declared floor" in result.stdout


def test_exact_floor_passes(tmp_path: Path) -> None:
    """The declared value itself is acceptable (the check fails only below it)."""
    result = run_checker(tmp_path, declared_floor())
    assert result.returncode == 0


def test_guide_references_the_configured_floor_without_copying_a_measurement() -> None:
    """Keep the coverage policy in one place as measured totals change."""
    guide = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    testing = guide.split("## Testing", 1)[1].split("\n## ", 1)[0]
    assert "`[tool.coverage.report] fail_under`" in testing
    assert "[pyproject.toml](pyproject.toml)" in testing
    assert "totals.percent_covered" in testing
    assert not re.search(r"\d+(?:\.\d+)?\s*%", testing)

    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "[tool.coverage.report] fail_under" in workflow
    assert str(declared_floor()) not in workflow


def test_full_arm_invokes_the_checker() -> None:
    """The full arm wires the checker, so the floor cannot silently stop applying."""
    text = (ROOT / "gate.sh").read_text(encoding="utf-8")
    assert "scripts/check_coverage_floor.py" in text
    assert "--cov-report=json:.coverage.json" in text
