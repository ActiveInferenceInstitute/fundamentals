# Artifacts and Evidence {#sec:artifacts_evidence}

## Evidence Inventory

Start with the source inventory in [@sec:source_surface]. Each opening plate is registered in `output/figures/figure_registry.json`. The renderer regenerates the print images independently of the archived chapter illustrations and records their SHA-256 digests. A matching digest identifies an image. Numerical tests address the accompanying claims.

## Reconstruct the panels

The likelihood and prior for [@fig:hot_update] come from `specs/weather_pomdp.gnn.md`. The weather model has no control sequence in this exercise. Treating its prior as a one-step state forecast and assigning uniform outcome preferences are explicit choices for [@fig:future_term]. Neither assumption is a new claim about the declared GNN model.

For [@fig:bayes_three_panel] and [@fig:inverse_posterior], compare the model inputs to `chapters/chapter_01/03_bayes_intuition.py` and `chapters/chapter_01/04_inverse_problem.py`. Both studies use the library's grid integration with trapezoid weights. The likelihood display is relative to its maximum. Normalization of the posterior uses the unscaled log likelihood.

The two weather curves in [@fig:observed_gap] and [@fig:future_term] vary the same state distribution. Their different shapes come from what each objective holds fixed. The interpolation parameter is a coordinate along a line in the simplex. It represents neither elapsed time nor an optimization trace.

## Claim Discipline

A claim is manuscript-ready only when it has one of the following support types:

- A passing test or validator command.
- A generated output with a deterministic producer.
- A source ledger, manifest, or configuration file.
- A resolved entry in `references.bib` for external literature.
