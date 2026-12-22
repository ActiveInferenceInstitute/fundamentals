"""Smoke tests for the local web UI.

The server is started in-process on an ephemeral port so the tests do not
collide with any developer-launched instance. Requests go through
``urllib.request`` to avoid pulling in `requests` as a test dep.
"""

from __future__ import annotations

import json
import os
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from active_inference.web import server as web_server
from active_inference.web.templates import CSS, JS, render_index_html
from active_inference.demo_topics import demo_topic_slugs
from active_inference.extra_topics import extra_topic_slugs


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    output_root = tmp_path_factory.mktemp("web-output") / "output"
    old_output_root = os.environ.get("ACTIVE_INFERENCE_OUTPUT_ROOT")
    os.environ["ACTIVE_INFERENCE_OUTPUT_ROOT"] = str(output_root)
    srv = web_server.run_server(
        host="127.0.0.1", port=0, open_browser=False, block=False,
    )
    srv.test_output_root = output_root
    # Wait briefly for the thread to start accepting.
    time.sleep(0.2)
    try:
        yield srv
    finally:
        srv.shutdown()
        if srv.serve_thread is not None:
            srv.serve_thread.join(timeout=2)
        srv.server_close()
        if old_output_root is None:
            os.environ.pop("ACTIVE_INFERENCE_OUTPUT_ROOT", None)
        else:
            os.environ["ACTIVE_INFERENCE_OUTPUT_ROOT"] = old_output_root


def _url(server, path: str) -> str:
    host, port = server.server_address
    return f"http://{host}:{port}{path}"


def _get(server, path: str):
    with urlopen(_url(server, path), timeout=5) as resp:
        return resp.status, resp.headers.get("Content-Type"), resp.read()


def _post(server, path: str, payload: dict):
    body = json.dumps(payload).encode("utf-8")
    req = Request(_url(server, path), data=body,
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _close_http_error(exc_info) -> HTTPError:
    err = exc_info.value
    err.close()
    return err


class TestRoutes:
    def test_index_html(self, server):
        status, mime, body = _get(server, "/")
        assert status == 200
        assert "text/html" in mime
        text = body.decode("utf-8")
        assert "Active Inference Fundamentals" in text
        assert "/static/app.js" in text

    def test_static_css(self, server):
        status, mime, body = _get(server, "/static/app.css")
        assert status == 200
        assert "text/css" in mime
        assert b":root" in body

    def test_static_js(self, server):
        status, mime, body = _get(server, "/static/app.js")
        assert status == 200
        assert "javascript" in mime
        assert b"renderChapter" in body

    def test_index_api_lists_chapters(self, server):
        status, _, body = _get(server, "/api/index")
        assert status == 200
        data = json.loads(body)
        numbers = sorted(c["number"] for c in data["chapters"])
        assert numbers[:3] == [1, 2, 3]
        extra_slugs = {e["slug"] for e in data["extras"]}
        assert "entropy" in extra_slugs
        assert "variational_free_energy" in extra_slugs
        assert set(extra_topic_slugs()).issubset(extra_slugs)
        demo_slugs = {d["slug"] for d in data["demos"]}
        assert set(demo_topic_slugs()).issubset(demo_slugs)
        # Doc pages should at least include the architecture / cookbook entries.
        titles = {d["title"] for d in data["docs"]}
        assert "Architecture" in titles
        assert "Cookbook" in titles

    def test_chapter_payload_shape(self, server):
        status, _, body = _get(server, "/api/chapter/1")
        assert status == 200
        data = json.loads(body)
        assert data["number"] == 1
        names = {s["name"] for s in data["scripts"]}
        assert "01_box_scenario.py" in names
        assert isinstance(data["figures"], list)
        assert isinstance(data["docs"], list)

    def test_extra_payload_shape(self, server):
        status, _, body = _get(server, "/api/extra/entropy")
        assert status == 200
        data = json.loads(body)
        assert data["slug"] == "entropy"
        assert data["family"] == "Information And Variational Inference"
        assert data["sections"]
        names = {s["name"] for s in data["scripts"]}
        assert "visualize_entropy.py" in names
        assert "simulate_entropy.py" in names
        assert "interactive_entropy.py" in names
        assert isinstance(data["figures"], list)
        assert data["readme_html"]

    def test_demo_payload_shape(self, server):
        status, _, body = _get(server, "/api/demo/eye_saccades")
        assert status == 200
        data = json.loads(body)
        assert data["slug"] == "eye_saccades"
        names = {s["name"] for s in data["scripts"]}
        assert "visualize_eye_saccades.py" in names
        assert isinstance(data["figures"], list)
        assert data["readme_html"]

    def test_unknown_chapter_returns_404(self, server):
        with pytest.raises(HTTPError) as exc:
            _get(server, "/api/chapter/99")
        err = _close_http_error(exc)
        assert err.code == 404

    def test_doc_api_renders_markdown(self, server):
        status, _, body = _get(server, "/api/doc/architecture.md")
        assert status == 200
        data = json.loads(body)
        assert data["title"]
        assert "<h1>" in data["html"]
        assert "</p>" in data["html"] or "<table>" in data["html"]

    def test_path_traversal_rejected(self, server):
        with pytest.raises(HTTPError) as exc:
            _get(server, "/docs-raw/..%2F..%2Fpyproject.toml")
        err = _close_http_error(exc)
        assert err.code == 404

    def test_figure_serves_when_present(self, server):
        # Chapter 1 has been rendered as part of the menu smoke run earlier;
        # if not, we just skip — the route logic is exercised by the 404 test.
        import urllib.error

        try:
            status, mime, body = _get(server, "/figures/01/01_box_scenario_stream.png")
        except urllib.error.HTTPError as exc:
            exc.close()
            pytest.skip("Chapter 1 figures not rendered yet")
        assert status == 200
        assert mime.startswith("image/")
        assert len(body) > 100


class TestMarkdownConverter:
    def test_headings(self):
        html = web_server._md_to_html("# Title\n\nSome **bold** text.\n")
        assert "<h1>Title</h1>" in html
        assert "<strong>bold</strong>" in html

    def test_code_block_preserves_indent(self):
        md = "```python\ndef f(x):\n    return x\n```\n"
        html = web_server._md_to_html(md)
        assert '<pre><code class="lang-python">' in html
        assert "def f(x):" in html
        assert "    return x" in html

    def test_table(self):
        md = "| a | b |\n|---|---|\n| 1 | 2 |\n"
        html = web_server._md_to_html(md)
        assert "<table>" in html
        assert "<th>a</th>" in html
        assert "<td>1</td>" in html

    def test_urls_cannot_break_out_of_an_attribute(self):
        html = web_server._md_to_html('![x](" onerror="alert(1))')
        assert '" onerror="' not in html
        assert 'src="&quot; onerror=&quot;alert(1"' in html

    def test_non_web_schemes_are_neutralized(self):
        html = web_server._md_to_html("[x](javascript:alert(1))")
        assert 'href="#"' in html
        assert "javascript:" not in html


class TestRunEndpoint:
    def test_run_invalid_script_returns_error(self, server):
        with pytest.raises(HTTPError) as exc:
            _post(server, "/api/run",
                  {"chapter": 1, "script": "nonexistent_script.py"})
        err = _close_http_error(exc)
        assert err.code == 404

    def test_run_rejects_interactive_scripts(self, server):
        # Chapter 2 has interactive_explorer.py
        with pytest.raises(HTTPError) as exc:
            _post(server, "/api/run",
                  {"chapter": 2, "script": "interactive_explorer.py"})
        err = _close_http_error(exc)
        assert err.code == 400

    def test_run_chapter_1_script(self, server):
        # 04_inverse_problem is cheap and exercises numpy + matplotlib end-to-end.
        status, data = _post(server, "/api/run",
                             {"chapter": 1, "script": "04_inverse_problem.py"})
        assert status == 200
        assert data["returncode"] == 0
        figure_dir = server.test_output_root / "figures" / "chapter_01"
        assert (figure_dir / "04_inverse_curve.png").exists()
        assert (figure_dir / "04_inverse_posterior.png").exists()

    def test_run_extra_script(self, server):
        status, data = _post(server, "/api/run",
                             {"topic": "entropy", "script": "visualize_entropy.py"})
        assert status == 200
        assert data["returncode"] == 0
        figure_dir = server.test_output_root / "figures" / "extras" / "entropy"
        assert (figure_dir / "visualize_entropy.png").exists()


class TestTemplates:
    def test_render_index_html_substitutes(self):
        html = render_index_html(host="127.0.0.1", port=1234, version="9.9.9")
        assert "127.0.0.1:1234" in html
        assert "v9.9.9" in html

    def test_index_html_has_required_elements(self):
        html = render_index_html(host="127.0.0.1", port=8765, version="0.1.0")
        # Theme + accessibility metadata
        assert 'name="theme-color" content="#000000"' in html
        assert 'rel="icon"' in html
        assert "/favicon.svg" in html
        # Core UI mounts
        assert 'id="tabs"' in html
        assert 'id="content"' in html
        assert 'id="dialog"' in html
        assert 'id="lightbox"' in html
        assert 'id="toast"' in html

    def test_footer_attribution(self):
        html = render_index_html(host="127.0.0.1", port=8765, version="0.1.0")
        assert "activeinference.institute" in html
        assert "textbook-group.activeinference.institute" in html
        assert "Active Inference Institute" in html

    def test_js_about_panel_mentions_textbook_group(self):
        # The About panel is rendered client-side from this JS string, so we
        # assert on the source rather than spinning a browser.
        assert "textbook-group.activeinference.institute" in JS
        assert "Active Inference Institute" in JS

    def test_css_and_js_non_empty(self):
        assert len(CSS) > 500
        assert len(JS) > 500

    def test_css_uses_monochrome_palette(self):
        # Black background, white-ish text, red accent — and *not* the old
        # navy / sky-blue palette.
        assert "--bg: #000000" in CSS
        assert "--accent: #ef4444" in CSS
        assert "#38bdf8" not in CSS  # sky blue removed
        assert "#0f172a" not in CSS  # slate navy removed
        assert "#a78bfa" not in CSS  # purple removed


class TestEnrichedMetadata:
    def test_index_includes_kind_counts_and_subtitle(self, server):
        status, _, body = _get(server, "/api/index")
        assert status == 200
        data = json.loads(body)
        ch1 = next(c for c in data["chapters"] if c["number"] == 1)
        assert ch1["subtitle"] == "The Hypothesis-Testing Brain"
        assert ch1["kind_counts"]["concept"] == 5
        assert ch1["figure_count"] >= 0
        assert "repo" in data
        entropy = next(e for e in data["extras"] if e["slug"] == "entropy")
        assert entropy["kind_counts"]["visualize"] == 1
        assert entropy["kind_counts"]["simulate"] == 1
        assert entropy["family"] == "Information And Variational Inference"
        assert entropy["figure_count"] >= 0

    def test_script_meta_keys(self, server):
        status, _, body = _get(server, "/api/chapter/2")
        data = json.loads(body)
        script = next(s for s in data["scripts"]
                      if s["name"] == "example_2_2_linear_probabilistic.py")
        assert script["docstring"]
        assert script["example_number"] == "2.2"
        assert "size_human" in script
        assert "mtime_human" in script

    def test_chapter_payload_has_readme(self, server):
        _, _, body = _get(server, "/api/chapter/1")
        data = json.loads(body)
        assert data["readme_html"]
        assert "<h1>" in data["readme_html"]
        assert data["readme_source"].endswith("README.md")

    def test_figure_meta_when_present(self, server):
        _, _, body = _get(server, "/api/chapter/1")
        data = json.loads(body)
        figures = [f for f in data["figures"] if f["extension"] == "png"]
        if not figures:
            pytest.skip("No figures rendered yet")
        f = figures[0]
        assert f["size"] > 0
        assert f["size_human"]
        assert f["mtime_human"]
        # PNG dimensions should parse from the file header.
        assert f["width"] is not None and f["width"] > 0


class TestFavicon:
    def test_favicon_svg(self, server):
        status, mime, body = _get(server, "/favicon.svg")
        assert status == 200
        assert "svg" in mime
        assert b"<svg" in body
        assert b"#ef4444" in body  # the red dot

    def test_favicon_ico_alias_returns_svg(self, server):
        status, mime, body = _get(server, "/favicon.ico")
        # Same bytes / mime as /favicon.svg — we don't actually ship an ICO.
        assert status == 200
        assert "svg" in mime
        assert b"<svg" in body


class TestImageHelpers:
    def test_human_bytes(self):
        from active_inference.web.server import _human_bytes
        assert _human_bytes(500) == "500 B"
        assert _human_bytes(2048) == "2.0 KB"
        assert _human_bytes(3 * 1024 * 1024) == "3.0 MB"

    def test_example_number_extraction(self):
        from active_inference.web.server import _extract_example_number
        assert _extract_example_number("example_2_5_nonlinear.py") == "2.5"
        assert _extract_example_number("example_3_10_big.py") == "3.10"
        assert _extract_example_number("01_box_scenario.py") == "01"
        assert _extract_example_number("animation_em_steps.py") is None

    def test_png_dimensions(self):
        # Use a known chapter-1 figure if it exists.
        from active_inference.web.server import _image_dimensions, OUTPUT_DIR
        figs = list((OUTPUT_DIR / "chapter_01").glob("*.png")) if OUTPUT_DIR.is_dir() else []
        if not figs:
            pytest.skip("No PNGs to test dimensions against")
        w, h = _image_dimensions(figs[0])
        assert isinstance(w, int) and isinstance(h, int)
        assert w > 0 and h > 0


@pytest.fixture
def synthetic_server(tmp_path, monkeypatch):
    from active_inference.menu import runner

    for relative in ("src", "docs", "chapters/chapter_01", "extras/toy", "demo/toy"):
        (tmp_path / relative).mkdir(parents=True)
    for relative in ("chapters/chapter_01", "extras/toy", "demo/toy"):
        directory = tmp_path / relative
        (directory / "README.md").write_text("# Synthetic resource\n")
        for name in ("visualize_probe.py", "interactive_probe.py"):
            (directory / name).write_text(
                '"""Synthetic owned dispatch receipt."""\n'
                "from pathlib import Path\n"
                "Path(__file__).with_suffix('.ran').write_text('dispatched')\n"
            )
    for attribute, value in {
        "REPO_ROOT": tmp_path, "CHAPTERS_ROOT": tmp_path / "chapters",
        "EXTRAS_ROOT": tmp_path / "extras", "DEMO_ROOT": tmp_path / "demo",
    }.items():
        monkeypatch.setattr(runner, attribute, value)
    for attribute, value in {
        "REPO_ROOT": tmp_path, "DOCS_DIR": tmp_path / "docs",
        "OUTPUT_DIR": tmp_path / "output/figures",
    }.items():
        monkeypatch.setattr(web_server, attribute, value)
    srv = web_server.run_server(host="127.0.0.1", port=0, open_browser=False, block=False)
    srv.test_root = tmp_path
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.serve_thread.join(timeout=5)
        srv.server_close()


def _raw_post(server, body, headers=None, path="/api/run"):
    request = Request(
        _url(server, path), data=body,
        headers={"Content-Type": "application/json", **(headers or {})}, method="POST",
    )
    try:
        response = urlopen(request, timeout=5)
    except HTTPError as error:
        response = error
    with response:
        return response.status, json.loads(response.read())


class TestExecutionAdmission:
    @pytest.mark.parametrize("owner,relative", [
        ({"chapter": 1}, "chapters/chapter_01"),
        ({"topic": "toy"}, "extras/toy"),
        ({"demo": "toy"}, "demo/toy"),
    ])
    def test_same_origin_json_executes_only_the_selected_owner(
        self, synthetic_server, owner, relative,
    ):
        srv = synthetic_server
        status, result = _raw_post(
            srv, json.dumps({**owner, "script": "visualize_probe.py"}).encode(),
            {"Origin": _url(srv, ""), "Sec-Fetch-Site": "same-origin"},
        )
        assert status == 200 and result["returncode"] == 0
        markers = list(srv.test_root.rglob("*.ran"))
        assert markers == [srv.test_root / relative / "visualize_probe.ran"]

    @pytest.mark.parametrize("path,script", [
        ("/api/run", "visualize_probe.py"),
        ("/api/launch-interactive", "interactive_probe.py"),
    ])
    @pytest.mark.parametrize("headers,status", [
        ({"Origin": "null"}, 403),
        ({"Origin": "http://foreign.invalid"}, 403),
        ({"Host": "foreign.invalid"}, 403),
        ({"Sec-Fetch-Site": "cross-site"}, 403),
        ({"Content-Type": "text/plain"}, 415),
        ({"Content-Type": "application/json; charset=latin-1"}, 415),
        ({"Content-Length": "-1"}, 400),
        ({"Content-Length": "1048577"}, 413),
        ({"Content-Length": "9" * 5000}, 413),
    ])
    def test_rejected_envelope_never_dispatches(
        self, synthetic_server, path, script, headers, status,
    ):
        body = json.dumps({"demo": "toy", "script": script}).encode()
        observed, _ = _raw_post(synthetic_server, body, headers, path)
        assert observed == status
        assert list(synthetic_server.test_root.rglob("*.ran")) == []

    @pytest.mark.parametrize("body,status", [
        (b"{", 400), (bytes([255]), 400), (b"[]", 400), (b"null", 400),
        (b'{"chapter":NaN,"script":"visualize_probe.py"}', 400),
        (b'{"chapter":true,"script":"visualize_probe.py"}', 400),
        (b'{"chapter":1,"demo":"toy","script":"visualize_probe.py"}', 400),
        (b'{"demo":"toy","script":"../visualize_probe.py"}', 400),
        (b'{"demo":"missing","script":"visualize_probe.py"}', 404),
        (b'{"demo":"toy","script":"missing.py"}', 404),
    ])
    def test_input_and_missing_resource_statuses(self, synthetic_server, body, status):
        assert _raw_post(synthetic_server, body)[0] == status
        assert list(synthetic_server.test_root.rglob("*.ran")) == []

    def test_new_demo_is_discovered_without_an_index_warmup(self, synthetic_server):
        srv = synthetic_server
        figures = srv.test_root / "output/figures/demo/toy"
        figures.mkdir(parents=True)
        for name in ("visualize_probe.svg", "visualize_probe_detail.svg", "unknown.svg"):
            (figures / name).write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
        status, _, body = _get(srv, "/api/demo/toy")
        assert status == 200
        detail = json.loads(body)
        assert detail["slug"] == "toy"
        assert {script["name"] for script in detail["scripts"]} == {
            "interactive_probe.py", "visualize_probe.py",
        }
        assert {figure["name"]: figure["generated_by"] for figure in detail["figures"]} == {
            "visualize_probe.svg": "visualize_probe.py",
            "visualize_probe_detail.svg": "visualize_probe.py",
            "unknown.svg": None,
        }
        _, _, body = _get(srv, "/api/index")
        assert [demo["slug"] for demo in json.loads(body)["demos"]] == ["toy"]

    def test_internal_failure_is_not_mislabeled_as_a_client_error(
        self, synthetic_server, monkeypatch,
    ):
        def fail(*args, **kwargs):
            raise ValueError("injected internal failure")

        monkeypatch.setattr(web_server, "run_script", fail)
        status, error = _raw_post(
            synthetic_server, b'{"demo":"toy","script":"visualize_probe.py"}',
        )
        assert status == 500
        assert "injected internal failure" in error["error"]
        assert list(synthetic_server.test_root.rglob("*.ran")) == []

    @pytest.mark.parametrize("path", [
        "/api/chapter/99", "/api/extra/missing", "/api/demo/missing", "/api/doc/missing",
    ])
    def test_missing_resources_return_not_found(self, synthetic_server, path):
        with pytest.raises(HTTPError) as raised:
            _get(synthetic_server, path)
        assert _close_http_error(raised).code == 404

    def test_script_symlink_cannot_escape_the_admitted_repository(self, synthetic_server, tmp_path):
        srv = synthetic_server
        outside = tmp_path.parent / (tmp_path.name + "-outside.py")
        marker = tmp_path / "escaped.ran"
        outside.write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).write_text('escaped')\n"
        )
        try:
            selected = srv.test_root / "demo/toy/visualize_probe.py"
            selected.unlink()
            selected.symlink_to(outside)
            status, _ = _raw_post(srv, b'{"demo":"toy","script":"visualize_probe.py"}')
            assert status == 404
            assert not marker.exists()
        finally:
            outside.unlink()

    def test_index_uses_one_operation_inventory(self, synthetic_server, monkeypatch):
        from active_inference.menu import runner

        calls = []
        original = runner._scan_scripts

        def observe(base, **kwargs):
            calls.append(base)
            return original(base, **kwargs)

        monkeypatch.setattr(runner, "_scan_scripts", observe)
        status, _, body = _get(synthetic_server, "/api/index")
        assert status == 200
        payload = json.loads(body)
        assert [entry["number"] for entry in payload["chapters"]] == [1]
        assert [entry["slug"] for entry in payload["extras"]] == ["toy"]
        assert [entry["slug"] for entry in payload["demos"]] == ["toy"]
        assert set(calls) == {
            synthetic_server.test_root / "chapters/chapter_01",
            synthetic_server.test_root / "extras/toy",
            synthetic_server.test_root / "demo/toy",
        }
        assert len(calls) == 3
