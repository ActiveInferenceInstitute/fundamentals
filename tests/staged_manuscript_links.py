"""Explicit post-render checks. Never rebuild a missing target during verification."""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import pytest

from scripts import render_manuscript as renderer


class _EmbeddedPanels(HTMLParser):
    """Read Pandoc's labelled figures independently of line breaks and attribute order."""

    def __init__(self):
        super().__init__()
        self.label = None
        self.panels = {}
        self.references = Counter()

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "figure":
            self.label = attributes.get("id")
        elif tag == "a" and attributes.get("href", "").startswith("#fig:"):
            self.references[attributes["href"][1:]] += 1
        elif tag == "img" and self.label:
            assert self.label not in self.panels, f"duplicate image for {self.label}"
            prefix, _, data = attributes["src"].partition(",")
            assert prefix == "data:image/png;base64" and data, self.label
            self.panels[self.label] = base64.b64decode(data, validate=True)

    def handle_endtag(self, tag):
        if tag == "figure":
            self.label = None


class TestStagedManuscript:
    def test_full_render_binds_authored_panels_to_embedded_images(self):
        root = Path(__file__).resolve().parents[1]
        assert renderer.REPO_ROOT == root
        config = renderer._load_yaml(renderer.CONFIG_PATH)
        sources = renderer.load_sections(renderer.admitted_sources())
        pages = renderer.opening_pages(config, sources)
        registry = renderer.validate_figures(sources)
        receipt = json.loads((renderer.BUILD_DIR / "render-receipt.json").read_bytes())
        assert receipt["ok"] and receipt["checked_only"] is False
        assert receipt["figures"] == sorted(registry)
        assert pages and set(receipt["opening_sha256"]) == set(pages)
        assert [item["path"] for item in receipt["sections"]] == [
            source.path.relative_to(root).as_posix() for source in sources
        ]

        formats = renderer._format_settings(config)
        assert receipt["formats"] == [item["format"] for item in receipt["outputs"]] == formats
        html = _EmbeddedPanels()
        for item in receipt["outputs"]:
            fmt = item["format"]
            output = renderer.BUILD_DIR / (renderer._slug(config) + renderer.FORMAT_SUFFIX[fmt])
            assert item["path"] == output.relative_to(root).as_posix()
            assert output.is_file() and not output.is_symlink()
            data = output.read_bytes()
            assert data and len(data) == item["bytes"]
            assert hashlib.sha256(data).hexdigest() == item["sha256"]
            if fmt == "html":
                html.feed(data.decode("utf-8"))
                html.close()

        if "html" in formats:
            assert html.panels.keys() == registry.keys()
            assert html.references == Counter(
                key for source in sources
                for key in renderer.CITATION_RE.findall(renderer.FENCE_RE.sub("", source.text))
                if key.startswith("fig:")
            )
            assert html.references.keys() <= html.panels.keys()
        for label, entry in registry.items():
            name = Path(entry["filename"])
            image = renderer.REGISTRY_PATH.parent / name
            assert name == Path("manuscript") / f"{name.stem}.png"
            assert image.is_file() and not image.is_symlink()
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
