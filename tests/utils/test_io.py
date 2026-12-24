"""Tests for ``utils.io`` — path conventions and directory management."""

from __future__ import annotations

from pathlib import Path

import pytest


from active_inference.utils.io import (
    default_data_dir,
    default_demo_figure_dir,
    default_figure_dir,
    ensure_dir,
)


class TestPaths:
    def test_default_figure_dir_under_repo_root(self) -> None:
        fig = default_figure_dir()
        assert fig.name == "figures"
        assert fig.parent.name == "output"

    def test_default_data_dir_under_repo_root(self) -> None:
        data = default_data_dir()
        assert data.name == "data"
        assert data.parent.name == "output"

    def test_default_dirs_share_parent(self) -> None:
        assert default_data_dir().parent == default_figure_dir().parent

    def test_output_root_override(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ACTIVE_INFERENCE_OUTPUT_ROOT", str(tmp_path / "out"))
        assert default_figure_dir() == tmp_path / "out" / "figures"
        assert default_data_dir() == tmp_path / "out" / "data"

    def test_specific_output_overrides(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ACTIVE_INFERENCE_FIGURE_DIR", str(tmp_path / "figs"))
        monkeypatch.setenv("ACTIVE_INFERENCE_DATA_DIR", str(tmp_path / "raw"))
        assert default_figure_dir() == tmp_path / "figs"
        assert default_data_dir() == tmp_path / "raw"


class TestDemoFigureDir:
    def test_places_slug_under_demo(self) -> None:
        out = default_demo_figure_dir("eye_saccades")
        assert out == default_figure_dir() / "demo" / "eye_saccades"

    def test_honors_figure_dir_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ACTIVE_INFERENCE_FIGURE_DIR", str(tmp_path / "figs"))
        assert default_demo_figure_dir("bicycle") == tmp_path / "figs" / "demo" / "bicycle"

    def test_strips_whitespace_and_replaces_separators(self) -> None:
        out = default_demo_figure_dir("  drone/flight  ")
        assert out.name == "drone_flight"
        assert out.parent.name == "demo"

    def test_rejects_empty_slug(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            default_demo_figure_dir("   ")


class TestEnsureDir:
    def test_creates_missing_dir(self, tmp_path: Path) -> None:
        target = tmp_path / "a" / "b" / "c"
        assert not target.exists()
        out = ensure_dir(target)
        assert out == target
        assert out.is_dir()

    def test_idempotent_on_existing_dir(self, tmp_path: Path) -> None:
        ensure_dir(tmp_path / "x")
        # Calling again on the same path must not raise.
        out = ensure_dir(tmp_path / "x")
        assert out.is_dir()

    def test_accepts_string_path(self, tmp_path: Path) -> None:
        out = ensure_dir(str(tmp_path / "y"))
        assert out.is_dir()
