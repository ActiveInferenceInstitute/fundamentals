#!/usr/bin/env python3
"""Enforce the declared coverage floor at full precision.

``pytest-cov`` compares its total to ``[tool.coverage.report] fail_under`` at
the configured ``precision`` (whole percent by default), so a floor such as
``90.69901236935469`` can never fail there: any total that rounds up to the
same whole percent passes. The ``full`` gate therefore asks for a JSON
coverage report and runs this script, which compares ``totals.percent_covered``
to ``fail_under`` as floats and exits non-zero below the declared value.

Usage:
    python scripts/check_coverage_floor.py .coverage.json [--pyproject PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def declared_floor(pyproject: Path) -> float:
    """Return ``[tool.coverage.report] fail_under`` from ``pyproject``."""
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    return float(data["tool"]["coverage"]["report"]["fail_under"])


def measured_percent(coverage_json: Path) -> float:
    """Return ``totals.percent_covered`` from a coverage JSON report."""
    data = json.loads(coverage_json.read_text(encoding="utf-8"))
    return float(data["totals"]["percent_covered"])


def main(argv: list[str] | None = None) -> int:
    """Compare the measured total to the declared floor; print the outcome."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage_json", type=Path, help="coverage JSON report")
    parser.add_argument(
        "--pyproject",
        type=Path,
        default=REPO_ROOT / "pyproject.toml",
        help="pyproject declaring the floor (default: this repository's)",
    )
    args = parser.parse_args(argv)
    floor = declared_floor(args.pyproject)
    total = measured_percent(args.coverage_json)
    if total < floor:
        print(
            f"coverage {total:.14f}% is below the declared floor {floor:.14f}%",
            file=sys.stderr,
        )
        return 1
    print(f"coverage {total:.14f}% meets the declared floor {floor:.14f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
