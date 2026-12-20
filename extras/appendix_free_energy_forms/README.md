# Appendix Free-Energy Forms

Book sections: Appendix D.1-D.4.

Run:

```bash
uv run python extras/appendix_free_energy_forms/visualize_appendix_free_energy_forms.py --save
```

Saved artifacts are written to `output/figures/extras/appendix_free_energy_forms/`
and `output/data/extras/appendix_free_energy_forms/`.

## Worked example: three forms of observed variational free energy (D.1)

This original binary example uses states `s = 0, 1` and outcomes `o = 0, 1`.
All logs are natural (`ln`), so the free energies and their terms are in nats.
The prior and likelihood are:

| Probability | State `s = 0` | State `s = 1` |
| --- | ---: | ---: |
| Prior `p(s)` | 1/4 | 3/4 |
| Likelihood of `o = 0` given `s` | 1/4 | 1/2 |
| Likelihood of `o = 1` given `s` | 3/4 | 1/2 |

Multiplying each likelihood column by its prior mass gives the normalized
joint `p(o, s)`:

| Outcome | State `s = 0` | State `s = 1` | Row sum `p(o)` |
| --- | ---: | ---: | ---: |
| `o = 0` | 1/16 | 6/16 | 7/16 |
| `o = 1` | 3/16 | 6/16 | 9/16 |
| Total | 1/4 | 3/4 | 1 |

Observe `o = 1`. Its evidence is `p(o = 1) = 9/16 > 0`. Dividing each joint
mass in that row by `9/16` gives the exact posterior `(1/3, 2/3)`, in state
order. Take the trial belief `q = (3/4, 1/4)` in the same order. Both states
have positive joint mass for the observed outcome, so both trial weights
are supported.

In the formulas below, `sum_s` sums over both states, `|` means “given,”
and `KL(q, r)` is the Kullback–Leibler divergence from `q` to `r`.

1. **Direct joint sum.**

   ```text
   sum_s q(s) * ln(q(s) / p(o = 1, s))
     = (3/4) * ln(4) + (1/4) * ln(2/3)
     ≈ 0.938354
   ```

2. **Complexity minus accuracy.** Complexity compares the trial belief to
   the **prior**.

   ```text
   Complexity = KL(q, p(s))
              = (3/4) * ln(3) + (1/4) * ln(1/3)
              = (1/2) * ln(3) ≈ 0.549306

   Accuracy   = sum_s q(s) * ln(p(o = 1 | s))
              = (3/4) * ln(3/4) + (1/4) * ln(1/2) ≈ -0.389048

   Complexity - accuracy ≈ 0.549306 + 0.389048 ≈ 0.938354
   ```

3. **Posterior divergence minus log evidence.** This KL compares the trial
   belief to the **exact posterior**.

   ```text
   KL(q, p(s | o = 1))
     = (3/4) * ln(9/4) + (1/4) * ln(3/8) ≈ 0.362990

   -ln(p(o = 1)) = -ln(9/16) ≈ 0.575364

   KL(q, p(s | o = 1)) - ln(p(o = 1))
     ≈ 0.362990 + 0.575364 ≈ 0.938354
   ```

At the exact posterior, the KL in form 3 is zero, so the minimum free
energy is `-ln(9/16) ≈ 0.575364` nats. The trial's excess is its KL to that
posterior, about `0.362990` nats. The two KL references are not
interchangeable: using the prior in form 3 gives
`(1/2) * ln(3) - ln(9/16) ≈ 1.124670`, not `0.938354`.

These are three expressions for VFE at a **fixed observation**, not an
equivalence involving expected free energy (EFE) or generalized free energy
(GFE). To check the example against the categorical VFE implementation, run:

```bash
uv run pytest tests/core/test_free_energy_forms.py -k binary_worked_example
```
