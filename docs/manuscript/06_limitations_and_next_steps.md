# Limitations and Next Steps {#sec:limitations_next_steps}

## What the studies establish

All observations and latent states are synthetic. The Gaussian and quadratic sensors test how an observation model affects inference. The weather declaration supplies a likelihood and prior, with no actions or learned parameters. The prospective comparison fixes an illustrative forecast and uniform preferences. It cannot identify a preferred real-world action.

The path in [@fig:future_term] probes a single direction in the simplex. Its left endpoint matches expected free energy by substitution. That equality establishes neither global optimality nor equivalence of the complete objectives. The distinction also applies to the scalar teaching helpers, whose caller supplies the terms.

## Experiments to extend the comparison

1. Alter the noise variance and compare the linear posterior against its conjugate solution. Expand the integration range before interpreting a discrepancy near a boundary.
2. Break the sign symmetry with a skewed prior. Check the posterior probability on each half of the grid, then compare the mean with the modes.
3. Give the weather agent explicit action-dependent transitions and evaluate a common preference law under each forecast. A policy comparison requires this additional model structure.

The companion documents its own calculations. The separate textbook remains the source for its published exercises.
