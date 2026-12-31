# Chapter 11 — concept map

Chapter 11 extends the Chapter 9-10 POMDP spine with planning variants:
time-dependent preferences, sophisticated inference over future beliefs,
bounded policy-tree search, parameter forgetting, and lightweight structure
learning. The companion implements these as small helpers in
`core.pomdp_extensions` and deterministic demos in
`estimators.pomdp_extensions`.

> **Implemented:** PDF-grounded Chapter 11 companion coverage with
> source-backed planning helpers, four thin orchestrators, rendered PNG outputs,
> and NPZ/JSON raw-data sidecars. This is a conservative Part III increment,
> not a claim that every manuscript worked example has been transcribed.

## Script inventory

| File | Role |
|---|---|
| `example_11_1_free_energy_variants.py` | Compare synthetic risk and epistemic weight changes across policies, then vary the Renyi parameter. |
| `example_11_2_sophisticated_planning.py` | Run bounded tree search in a line-world POMDP and display preference schedules, forgetting, and structure-learning diagnostics. |
| `example_11_3_preference_habit_learning.py` | Track state/time preferences, learned preference counts, and habit priors. |
| `example_11_4_hybrid_tree_structure.py` | Combine hybrid model evidence, path-based policy scoring, and structure posterior diagnostics. |

## Library surface

Example 11.1 uses `free_energy_variant_table` to explore sensitivity to
arbitrary weights. The baseline is `risk + ambiguity - epistemic_value`.
The `risk_weighted_score` adds half the risk to the baseline. The
`epistemic_weighted_score` subtracts a quarter of the epistemic value from
the baseline. Neither weighted score represents the book's FEF or GFE.

The Python table still accepts the deprecated keys `free_energy_of_future`
and `generalized_free_energy` as aliases for those arrays, respectively.
New Chapter 11 figures and NPZ exports use only the descriptive scores.
When reading older exports, map the former column names to the new ones.

For a categorical model, `finite_expected_free_energy` already includes the
information contribution in outcome risk plus ambiguity. Subtracting it
again would double count it. See `finite_generalized_future` for an explicit
future term with a candidate state law and a predictive prior.

The core functions are `time_dependent_preferences`,
`forget_dirichlet_counts`, `structure_log_evidence`, `structure_posterior`,
`tree_policy_search`, `sophisticated_policy_trace`, `update_preference_counts`,
`habit_prior_from_counts`, and `path_based_policy_scores`. Their estimator-level
companions are `simulate_state_preference_schedule`,
`simulate_parameter_forgetting`, `simulate_structure_learning`,
`make_line_world`, `simulate_sophisticated_planning`,
`simulate_preference_habit_learning`, and `simulate_path_policy_computation`.

## Where the book takes this next

Chapter 12 moves from policy trees to graphical structure: factor graphs,
sum-product belief propagation, smoothing, variational message passing, and
hybrid discrete/continuous bridges.
