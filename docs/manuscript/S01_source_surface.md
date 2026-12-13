# Supplemental Source Surface {#sec:source_surface}

| Question | Verifiable inputs |
|---|---|
| Which probability generated the cue? | `specs/weather_pomdp.gnn.md` declares the weather likelihood and state prior. `tests/test_gnn_spec.py` compares these with the chapter code. |
| Why can the posterior have two modes? | `chapters/chapter_01/04_inverse_problem.py` specifies the quadratic response. `src/active_inference/core/inference.py` normalizes the density on a grid. |
| Which energy was computed? | `src/active_inference/core/free_energy_forms.py` exposes the three finite calculations. `tests/core/test_free_energy_forms.py` checks their identities and support. |
| Where are the graphics drawn? | `src/active_inference/visualizations/manuscript.py` calls the model primitives. The figure registry supplies the alternative text and captions. |
| Which claims are bound to this build? | The render receipt records the admitted sections, resolved variables, figure hashes, bibliography keys, and final document checksums. |

Start from a claim, reproduce its numeric check, then inspect the graphic at manuscript scale. The two checks answer different questions.
