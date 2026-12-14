# Manuscript - fundamentals

This directory holds the manuscript for:

**Fundamentals of Active Inference: Python Companion**

An open-source Python companion to Fundamentals of Active Inference,
implementing algorithms, figures, raw-data sidecars, and validators aligned to
the inspected source spine.

The directory previously rendered only through a sibling template checkout. It
now carries its own render path, its own declared variables, and its own figure
registry, so it builds from this checkout alone.

## Read the five opening pages

| Page | Question |
| --- | --- |
| [Weather](00_00_weather.md) | Which state best explains a hot observation? |
| [Linear sensor](00_01_linear.md) | How does precision change the compromise between prior and likelihood? |
| [Quadratic sensor](00_02_inverse.md) | When does a posterior mean hide the supported states? |
| [Observed cost](00_03_observed.md) | What does retaining the prior cost in nats? |
| [Future term](00_04_future.md) | When does a generalized future contribution equal predictive expected free energy? |

The [methods](03_methods.md) derive each calculation. The [source map](S01_source_surface.md) points to its executable evidence. The source build generates print graphics under `output/figures/manuscript/` without changing historical chapter images. Use `uv run python scripts/run_all_figures.py --manuscript-only` to refresh the panels without rendering the paper.

## Follow a calculation into the methods

The observed-cost panel links to the variational bound for a fixed reading.
The future panel links to two different calculations, one evaluated at the
forecast and one at a candidate belief. Compare their values when the two
distributions agree. This identity concerns a single conditional term.
The [equation convention](SYNTAX.md#equations) keeps those references valid
when another display is inserted.

## File Inventory

- `config.yaml` - title, authors, bibliography, and enabled render formats
- `variables.yaml` - declared `{{TOKEN}}` values, each with a repository producer
- `preamble.md` - fenced LaTeX passed to Pandoc as `--include-in-header`
- `references.bib` - bibliography used by the renderer
- `00_abstract.md` ... `06_limitations_and_next_steps.md` - main sections
- `S01_source_surface.md` - supplemental source-surface table
- `98_symbols_glossary.md`, `99_references.md` - back matter
- `SYNTAX.md` - the section, citation, figure, variable, and render contract
- `AGENTS.md` - agent guidance for this directory

Figures are registered in
[`../../output/figures/figure_registry.json`](../../output/figures/figure_registry.json).

## Source Surfaces

The canonical source-surfaces table lives in
[`S01_source_surface.md`](S01_source_surface.md); see there for the surfaces to
inspect before turning prose into claims.

## Verification and Render

```bash
# validate variables, figures, citations, and section labels (no Pandoc needed)
./gate.sh manuscript-check

# validate and render every format enabled in config.yaml
./gate.sh manuscript
```

The data for each panel are saved as paired NPZ and JSON files in `output/data/manuscript/`. Validate them with `uv run python scripts/validate_raw_data_exports.py --root output/data/manuscript --chapters 1 9`.

Both commands run `scripts/render_manuscript.py`; the second writes the HTML, the
PDF, and a render receipt under `docs/_build/manuscript/`. The repository gate is
documented in [`../gate.md`](../gate.md).
