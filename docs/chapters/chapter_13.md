# Chapter 13 — concept map

Chapter 13 shifts from abstract algorithms to application demonstrations. The
companion starts this spine with deterministic robotics navigation and social
inference examples that are simple enough to test exactly while preserving the
active-inference pattern of preferences, beliefs, and action-oriented traces.

> **Implemented:** PDF-grounded Chapter 13 companion coverage with
> application-level estimator helpers, four thin orchestrators, rendered PNG
> outputs, and raw NPZ/JSON sidecars.

## Script inventory

| File | Role |
|---|---|
| `example_13_1_robotics_navigation.py` | A 2-D robot trajectory approaches a goal while the preference trace increases. |
| `example_13_2_fault_tolerant_control.py` | A drop in actuator efficacy causes a tracking error that drives gain adaptation. |
| `example_13_3_social_robotics.py` | Binary intention inference from communicative observations in a social-robotics toy example. |
| `example_13_4_robotics_theory.py` | Fixed active-inference and control weights across four themes. |

## Library surface

`simulate_robot_navigation` returns a `NavigationResult` with path, goal,
distance, and preference traces. `simulate_fault_tolerant_control` returns a
`FaultTolerantControlResult` with normalized time, desired and actual
output, efficacy, and tracking error. At each sample the controller
multiplies the reference by its current gain. It then adds the reference
times the measured error to the gain for the next sample. This delay
makes the effect of the fault visible before compensation begins. `simulate_social_inference` returns a
`SocialInferenceResult` with observations, belief history, and final inferred
intention. `robotics_theory_landscape()` returns a `RoboticsTheoryResult`
with fixed weights for themes 0 through 3.

## Where the book takes this next

Chapter 14 returns to foundations: ergodic density, entropy bounds,
thermodynamic/FEP bridges, Bayesian mechanics, and Markov blankets.
