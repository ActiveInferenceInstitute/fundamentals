# Work the Chapter 9 weather example

This is the static hidden-state inference exercise from Chapter 9.

## Calculate the posterior by hand

Open the [weather declaration](../../specs/weather_pomdp.gnn.md) and find the
`water` and `hot` rows of `A`. For each observation, multiply that row by
the uniform prior `D` element by element, then divide by the sum. Predict the
most likely hidden state before running the chapter's implementation.

## Compare with the executable example

From the repository root, run the example with a scratch output directory:

```bash
study_dir="$(mktemp -d)"
ACTIVE_INFERENCE_OUTPUT_ROOT="$study_dir" MPLBACKEND=Agg \
  uv run --locked python chapters/chapter_09/example_9_1_state_inference.py --save
```

The terminal prints a posterior for each observation. Compare them with your
calculation and with `$study_dir/figures/chapter_09/example_9_1_state_inference.png`.
The `water` posterior peaks at `rainy`. The `hot` posterior peaks at `cloudy`,
with `sunny` close behind. The uniform prior gives each state the same
weight, so the largest likelihood in each observation row determines its peak.

## Verify the declared matrices

Run the focused comparison below to check that the chapter and the GNN
declaration use the same arrays and reproduce the expected posteriors:

```bash
uv run --locked pytest tests/test_gnn_spec.py \
  -k 'declared_arrays_equal_the_chapter_literals or infer_states_reproduces_the_book_posterior'
```

For pinned parser verification, follow the [GNN conformance reference](../gnn.md#commands).
The [Chapter 9 concept map](../chapters/chapter_09.md#exact-hidden-state-inference)
explains why multiplying by the prior and normalizing computes the posterior.
