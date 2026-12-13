# Reproducibility {#sec:reproducibility}

## Local Commands

The manuscript renders from this checkout; no sibling repository is required.

```bash
# validate every manuscript surface without needing a TeX installation
./gate.sh manuscript-check

# render every format enabled in docs/manuscript/config.yaml
./gate.sh manuscript
```

The renderer writes `docs/_build/manuscript/<slug>.html`, the matching PDF when
`render.formats.pdf` is enabled, and a receipt at
`docs/_build/manuscript/render-receipt.json` recording the checked sections,
resolved variables, figures, citations, pandoc version, and each output's SHA-256.

## Figures

The manuscript check regenerates the opening graphics from the weather specification and the two grid studies. To inspect them and compare the original chapter runs, use the following commands.

```bash
uv run python scripts/run_all_figures.py --manuscript-only
uv run python scripts/validate_raw_data_exports.py --root output/data/manuscript --chapters 1 9
uv run python chapters/chapter_01/03_bayes_intuition.py --save
uv run python chapters/chapter_01/04_inverse_problem.py --save
uv run python scripts/validate_rendered_figures.py --root output/figures
```

## Checking a numerical claim

The manuscript build writes each numerical array and its JSON manifest under `output/data/manuscript/`. Use the `chapter_01` files to integrate the posterior curves. Use `chapter_09/weather.npz` to sum the joint hot-cue masses. In `chapter_09/future.npz`, add `state_kl`, `risk` and `ambiguity` pointwise and compare the sum with `future`. The observed curve uses the same state path.

The methods in [@sec:methods] specify the laws and their supports. The repository-wide gate adds the pinned parser check, chapter smoke tests and teaching-contract validation.
