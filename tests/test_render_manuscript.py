"""Real source fixtures for required manuscript-tool admission."""

from __future__ import annotations

import importlib.util
import json
import shlex
import sys
from pathlib import Path

import pytest


@pytest.fixture
def manuscript(tmp_path, monkeypatch):
    """Relocate the real renderer to a complete, isolated manuscript fixture."""
    source = Path(__file__).resolve().parents[1] / "scripts/render_manuscript.py"
    spec = importlib.util.spec_from_file_location("manuscript_admission_test", source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    root = tmp_path / "repo"
    manuscript_dir = root / "docs" / "manuscript"
    manuscript_dir.mkdir(parents=True)
    for name in ("chapters", "extras", "specs", "output/figures"):
        (root / name).mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname="fixture"\nversion="1"\n'
        '[project.urls]\nHomepage="https://github.com/example/fixture"\n'
    )
    (root / "specs/gnn-pin.json").write_text(json.dumps({
        "schema": "fixture", "tag": "v1", "commit": "a" * 40,
        "language_version": "GNN v1.1",
    }))
    (manuscript_dir / "config.yaml").write_text(
        "paper:\n  title: Fixture\nrender:\n  formats:\n    html: true\n"
    )
    (manuscript_dir / "variables.yaml").write_text(
        "schema: manuscript-variables/v1\nvariables:\n  PACKAGE_NAME:\n"
        "    value: fixture\n    source: pyproject.toml\n"
    )
    (manuscript_dir / "01_intro.md").write_text(
        "# Introduction {#sec:intro}\n\n{{PACKAGE_NAME}} refers to @sec:intro.\n"
    )
    (manuscript_dir / "references.bib").write_text("")
    registry = root / "output/figures/figure_registry.json"
    registry.write_text("{}")
    build = root / "docs/_build/manuscript"
    build.mkdir(parents=True)
    for name, value in {
        "REPO_ROOT": root, "MANUSCRIPT_DIR": manuscript_dir,
        "CONFIG_PATH": manuscript_dir / "config.yaml",
        "VARIABLES_PATH": manuscript_dir / "variables.yaml",
        "REGISTRY_PATH": registry, "BUILD_DIR": build,
    }.items():
        monkeypatch.setattr(module, name, value)
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    marker = tmp_path / "pandoc-invoked"
    pandoc = binary_dir / "pandoc"
    pandoc.write_text(f"#!/bin/sh\nprintf invoked > {shlex.quote(str(marker))}\nexit 99\n")
    pandoc.chmod(0o700)
    monkeypatch.setenv("PATH", str(binary_dir))
    return module, build, marker


class TestRequiredCrossReferenceResolver:
    def test_missing_crossref_preserves_outputs_and_never_invokes_pandoc(
        self, manuscript, capsys,
    ):
        renderer, build, marker = manuscript
        output = build / "fixture.html"
        receipt = build / "render-receipt.json"
        output.write_bytes(b"previous qualified output")
        receipt.write_bytes(b"previous qualified receipt")
        assert renderer.main(["--receipt", str(receipt)]) == 3
        assert "pandoc-crossref" in capsys.readouterr().err
        assert output.read_bytes() == b"previous qualified output"
        assert receipt.read_bytes() == b"previous qualified receipt"
        assert not marker.exists()

    def test_source_check_does_not_claim_a_render(self, manuscript):
        renderer, build, marker = manuscript
        receipt = renderer.build(check=True)
        assert receipt["checked_only"] is True
        assert receipt["outputs"] == []
        assert not (build / "fixture.html").exists()
        assert not marker.exists()


class TestManuscriptOpening:
    def test_two_formats_use_one_citation_filter(self, manuscript, tmp_path):
        renderer, _, _ = manuscript
        for fmt in ("html","pdf"):
            command = renderer._pandoc_command(
                combined=tmp_path/"source.md",output=tmp_path/f"result.{fmt}",
                fmt=fmt,config={"paper":{"title":"Study"}},header=tmp_path/"header.tex",
            )
            assert command.index("pandoc-crossref") < command.index("--citeproc")
            assert "--natbib" not in command
            assert ("--include-in-header" in command) == (fmt=="pdf")

    def test_misordered_page_or_image_fails(self, manuscript):
        renderer, _, _ = manuscript
        names=list(renderer.PAGES)
        sections=[
            renderer.Source(
                path=Path(f"{name}.md"), label=name, heading=name,
                text=f"![](../../output/figures/manuscript/{name}.png)",
            )
            for name in names
        ]
        config={"paper":{"frontmatter":[s.path.name for s in sections[1:]],"cover":{"image":"manuscript/weather.png"}}}
        assert renderer.opening_pages(config,sections)==renderer.PAGES
        with pytest.raises(renderer.ContractError,match="order"):
            renderer.opening_pages(config,sections[::-1])
        sections[-1] = renderer.Source(path=sections[-1].path,label=names[-1],heading="Future",text=sections[0].text)
        with pytest.raises(renderer.ContractError,match="matching figure"):
            renderer.opening_pages(config,sections)


class TestManuscriptEquations:
    def test_forward_reference_and_reordering(self, manuscript):
        renderer, _, marker = manuscript
        folder = renderer.MANUSCRIPT_DIR
        chapter = folder / "02_methods.md"
        (folder / "01_intro.md").write_text(
            "# Introduction {#sec:intro}\n\n{{PACKAGE_NAME}} uses [@eq:forecast]. "
            "Literal `[@eq:code]`.\n\n```\n$$\nexample\n$$\n```\n"
        )
        heading = "# Methods {#sec:methods}\n\n"
        forecast = "$$\nG(d)\n$$ {#eq:forecast}\n"
        chapter.write_text(heading + forecast)
        assert renderer.build(check=True)["equations"] == ["eq:forecast"]
        chapter.write_text(heading + "$$\nF(q)\n$$ {#eq:observed}\n\n" + forecast)
        assert renderer.build(check=True)["equations"] == ["eq:observed", "eq:forecast"]
        assert not marker.exists()

    @pytest.mark.parametrize(
        ("text", "error"),
        [
            ("See [@eq:gone].", "eq:gone"),
            ("$$\nx\n$$", "label"),
            ("$$\nx\n$$ {#eq:same}\n\n$$\ny\n$$ {#eq:same}", "duplicate"),
            ("$$\nx\n", "unclosed"),
            ("$$\nx\\tag{2}\n$$ {#eq:x}", "manual"),
            ("$$a$$", "own line"),
        ],
    )
    def test_refusal_before_pandoc(self, manuscript, text, error):
        renderer, _, marker = manuscript
        path = renderer.MANUSCRIPT_DIR / "02_methods.md"
        path.write_text("# Methods {#sec:methods}\n\n" + text + "\n")
        with pytest.raises(renderer.ContractError, match=error):
            renderer.build(check=True)
        assert not marker.exists()
