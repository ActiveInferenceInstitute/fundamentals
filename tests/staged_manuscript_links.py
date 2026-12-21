"""Explicit post-render checks. Never rebuild a missing target during verification."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from scripts import render_manuscript as renderer


class _ManuscriptHTML(HTMLParser):
    """Retain section identity and reading order for each figure and link."""

    def __init__(self):
        super().__init__()
        self.section = self.label = None
        self.sections = []
        self.figures = []
        self.panels = {}
        self.links = []
        self.in_contents = False
        self.contents = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            self.ids.add(attributes["id"])
        if tag == "h1" and attributes.get("id", "").startswith("sec:"):
            self.section = attributes["id"].removeprefix("sec:")
            self.sections.append(self.section)
        elif tag == "figure":
            assert attributes.get("id"), f"unlabelled figure in {self.section}"
            self.label = attributes["id"]
            self.figures.append((self.section, self.label))
        elif tag == "nav" and attributes.get("id") == "TOC":
            self.in_contents = True
        elif tag == "a" and "href" in attributes:
            href = attributes["href"]
            assert href.startswith("#") or urlsplit(href).scheme, f"unresolved local link: {href}"
            if self.in_contents:
                self.contents.append(href)
            else:
                self.links.append((self.section, href))
        elif tag == "img" and self.label:
            assert self.label not in self.panels, f"duplicate image for {self.label}"
            prefix, _, data = attributes["src"].partition(",")
            assert prefix == "data:image/png;base64" and data, self.label
            self.panels[self.label] = base64.b64decode(data, validate=True)

    def handle_endtag(self, tag):
        if tag == "figure":
            self.label = None
        elif tag == "nav":
            self.in_contents = False


def _check_html_links(html, sources, registry):
    """Check Pandoc references and the renderer's standalone repository URLs."""
    assert html.sections == [s.label for s in sources]
    assert html.contents == [f"#sec:{s.label}" for s in sources if s.label not in renderer.PAGES]
    assert html.figures == [
        (s.label, f"fig:{block['label']}")
        for s in sources for block in renderer.FIGURE_BLOCK_RE.finditer(s.text)
    ]
    assert html.panels.keys() == registry.keys()
    assert {href[1:] for _, href in html.links if href.startswith("#")} <= html.ids
    references = [
        (section, href[1:]) for section, href in html.links
        if href.startswith(("#fig:", "#eq:", "#sec:"))
    ]
    assert references == [
        (s.label, key) for s in sources
        for key in renderer.CITATION_RE.findall(renderer.FENCE_RE.sub("", s.text))
        if key.startswith(("fig:", "eq:", "sec:"))
    ]
    assert {key for _, key in references if key.startswith("fig:")} == registry.keys()
    # These opening-to-methods routes are promised in the manuscript reading guide.
    assert {
        ("observed", "eq:observed_vfe"),
        ("future", "eq:predictive_efe"),
        ("future", "eq:generalized_future"),
    } <= set(references)

    prefix = renderer._pyproject()["project"]["urls"]["Homepage"].rstrip("/") + "/blob/main/"
    expected = []
    for source in sources:
        prose = renderer.FENCE_RE.sub("", source.text)
        for href in re.findall(r"(?<!!)\[[^\]]*\]\((\.\.?/[^)\s]+)\)", prose):
            url = urlsplit(href)
            target = (source.path.parent / unquote(url.path)).resolve()
            assert target.is_file()
            path = target.relative_to(renderer.REPO_ROOT).as_posix()
            expected.append((source.label, prefix + url._replace(path=path).geturl()))
    actual = [(s, href) for s, href in html.links if href.startswith(prefix)]
    assert actual == expected
    assert ("symbols_glossary", prefix + "src/active_inference/core/generative_model.py") in actual
    assert ("symbols_glossary", prefix + "docs/topics/generative_models.md") in actual


class TestStagedManuscript:
    def test_full_render_binds_authored_panels_to_embedded_images(self):
        root = Path(__file__).resolve().parents[1]
        assert renderer.REPO_ROOT == root
        receipt_path = renderer.BUILD_DIR / "render-receipt.json"
        for path in (renderer.CONFIG_PATH, renderer.REGISTRY_PATH, receipt_path):
            assert path.resolve() == path and path.is_file(), path
        config = renderer._load_yaml(renderer.CONFIG_PATH)
        sources = renderer.load_sections(renderer.admitted_sources())
        pages = renderer.opening_pages(config, sources)
        registry = renderer.validate_figures(sources)
        receipt = json.loads(receipt_path.read_bytes())
        assert receipt["ok"] and receipt["checked_only"] is False
        assert receipt["figures"] == sorted(registry)
        assert pages and set(receipt["opening_sha256"]) == set(pages)
        assert receipt["sections"] == [
            {
                "path": source.path.relative_to(root).as_posix(),
                "label": f"sec:{source.label}",
                "heading": source.heading,
            }
            for source in sources
        ]

        formats = renderer._format_settings(config)
        assert receipt["formats"] == [item["format"] for item in receipt["outputs"]] == formats
        html = _ManuscriptHTML()
        for item in receipt["outputs"]:
            fmt = item["format"]
            output = renderer.BUILD_DIR / (renderer._slug(config) + renderer.FORMAT_SUFFIX[fmt])
            assert item["path"] == output.relative_to(root).as_posix()
            assert output.is_file() and output.resolve() == output
            data = output.read_bytes()
            assert data and len(data) == item["bytes"]
            assert hashlib.sha256(data).hexdigest() == item["sha256"]
            if fmt == "html":
                html.feed(data.decode("utf-8"))
                html.close()
                _check_html_links(html, sources, registry)

        for label, entry in registry.items():
            name = Path(entry["filename"])
            image = renderer.REGISTRY_PATH.parent / name
            assert name == Path("manuscript") / f"{name.stem}.png"
            assert image.is_file() and image.resolve() == image
            payload = image.read_bytes()
            assert payload
            assert hashlib.sha256(payload).hexdigest() == receipt["opening_sha256"][name.stem]
            if "html" in formats:
                assert html.panels[label] == payload, label

    def test_withdrawing_each_staged_panel_breaks_its_authored_link(self, tmp_path, monkeypatch):
        sources = renderer.load_sections(renderer.admitted_sources())
        registry = renderer.validate_figures(sources)
        copy = tmp_path / renderer.REGISTRY_PATH.name
        shutil.copyfile(renderer.REGISTRY_PATH, copy)
        for entry in registry.values():
            name = Path(entry["filename"])
            assert name.parent == Path("manuscript")
            (tmp_path / name.parent).mkdir(exist_ok=True)
            shutil.copyfile(renderer.REGISTRY_PATH.parent / name, tmp_path / name)
        monkeypatch.setattr(renderer, "REGISTRY_PATH", copy)
        assert registry and renderer.validate_figures(sources) == registry
        for label, entry in registry.items():
            target = tmp_path / entry["filename"]
            held = target.rename(tmp_path / target.name)
            message = f"{label}: generated file output/figures/{entry['filename']} is missing"
            with pytest.raises(renderer.ContractError) as failure:
                renderer.validate_figures(sources)
            assert message in str(failure.value)
            held.rename(target)
            assert renderer.validate_figures(sources) == registry
