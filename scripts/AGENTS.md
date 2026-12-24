# `scripts/` — agent guide

Top-level batch entry points. These are *not* part of the importable
package; they are convenience wrappers around the chapter orchestrators
in `chapters/` and validation utilities for chapter/extras artifacts.

## What lives here

| File | Purpose |
|---|---|
| `run_all_figures.py` | Render every chapter or extras script that accepts `--save` to `output/figures/`. Supports `--chapters`, `--extras`, `--no-chapters`, `--clean`, `--keep-going`, `--no-animations`. |
| `export_notebooks.py` | Export chapter, extras, and demo orchestrators to `output/notebooks/`. Supports `--chapters`, `--extras`, `--demos`, `--no-*`, `--clean`, `--no-animations`. |
| `generate_extra_readme_sections.py` | Generate extras README mode and source-API sections from the topic registry; `--check` detects drift without writing. |
| `validate_notebook_exports.py` | Validate exported `.ipynb` files against `menu.runner` discovery inventory. |
| `validate_book_topic_coverage.py` | Validate `docs/reference/book_topic_matrix.md` against the live extras registry, topic folders, READMEs, declared scripts, and, with `--require-rendered`, expected extras PNG/GIF plus NPZ+JSON artifacts. |
| `validate_orchestrator_contracts.py` | Validate chapter/extras filename discovery, allowed imports, and non-interactive `--save` support; warn on duplicate stems and line-count drift. |
| `validate_orchestrator_provenance.py` | Validate that chapter/extras wrappers are thin, import `active_inference`, avoid sibling-wrapper imports, and match registry-declared extras scripts. |
| `validate_rendered_figures.py` | Validate generated PNG/GIF artifacts for corruption, blank output, tiny dimensions, and trivial GIFs. |
| `validate_raw_data_exports.py` | Validate generated NPZ+JSON raw-data sidecars for missing partners, invalid arrays, manifest drift, and required extras topics. |
| `validate_source_spine.py` | Validate the inspected PDF ledger: Chapters 1-14, Appendices A-D, and no Chapter 15. |
| `gnn_parser_probe.py` | Parse the committed GNN document with the installed upstream `gnn` package and emit JSON; the subprocess half of `validate_gnn_spec.py`. |
| `validate_gnn_spec.py` | Validate `specs/weather_pomdp.gnn.md` with the parser revision pinned in `specs/gnn-pin.json` and require the pinned parser to agree with `active_inference.gnn_spec`. Needs a pinned runtime (`--gnn-runtime`/`GNN_RUNTIME_PYTHON`) or checkout (`--gnn-root`/`GNN_ROOT`); exits 2 when neither is available, or when the pin's tag/revision binding cannot be verified (recorded as `provenance-unverified`, never a pass). |
| `render_manuscript.py` | The authoritative manuscript path: validate `docs/manuscript/variables.yaml` against its repository producers, bind `output/figures/figure_registry.json` to the `::: {#fig:...}` blocks, resolve `[@key]` citations, then render the formats enabled in `docs/manuscript/config.yaml`. `--check` stops after validation and needs no Pandoc. |
| `check_education_contract.py` | Validate the Education pointer and bundle using the unchanged checker under `vendor/education_contract/`. |
| `check_coverage_floor.py` | Compare the `full` arm's JSON coverage total against `[tool.coverage.report] fail_under` as floats; the gate runs it because pytest-cov rounds the threshold to whole percent. |
| `run_all_chapter_01.sh` | Bash wrapper invoking `run_all_figures.py --chapters 1`. |
| `run_all_chapter_02.sh` | Same for Chapter 2. |
| `run_all_chapter_03.sh` | Same for Chapter 3. |

## Conventions

- Every render script must run with `MPLBACKEND=Agg` and `PYTHONWARNINGS=error`
  so it works in CI / headless containers and fails on warning regressions.
- Bash wrappers are 3 lines: `cd` to repo root, then exec the Python
  driver with `--chapters <N> "$@"` so callers can pass extra flags
  through (e.g., `--clean`, `--no-animations`).
- New batch tasks should land here only if they orchestrate work across
  multiple chapter or extras folders. Chapter-specific helpers belong inside
  `chapters/chapter_<N>/`; topic-specific helpers belong inside
  `extras/<topic>/`.

## Adding a new wrapper

1. Drop a new file in this folder.
2. `chmod +x` if it's a shell script.
3. Add a one-line description to `scripts/README.md`.
4. Hook it into CI by mentioning it in the root `README.md` "Running
   everything" section.
