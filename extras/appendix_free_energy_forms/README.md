# Appendix Free-Energy Forms

Book sections: Appendix D.1-D.4.

Run:

```bash
uv run python extras/appendix_free_energy_forms/visualize_appendix_free_energy_forms.py --save
```

Saved artifacts are written to `output/figures/extras/appendix_free_energy_forms/`
and `output/data/extras/appendix_free_energy_forms/`.

## Worked example: three forms of observed variational free energy (D.1)

This original binary example uses states $s=0,1$ and outcomes $o=0,1$.
All logs are natural, so the free energies and their terms are in nats.
Use the prior $p(s)=(1/4,3/4)$ and likelihood $p(o\mid s)$ with outcome rows
$(1/4,1/2)$ and $(3/4,1/2)$. Multiplying each likelihood column by its prior
mass gives the normalized joint:

| Outcome | $s=0$ | $s=1$ | Row sum $p(o)$ |
| --- | ---: | ---: | ---: |
| $o=0$ | $1/16$ | $6/16$ | $7/16$ |
| $o=1$ | $3/16$ | $6/16$ | $9/16$ |
| Total | $1/4$ | $3/4$ | $1$ |

Observe $o=1$. Its evidence is $p(o=1)=9/16>0$, and normalizing that
row gives the exact posterior $p(s\mid o=1)=(1/3,2/3)$. Take the trial belief
$q=(3/4,1/4)$; both states have positive joint mass for the observed outcome,
so both trial weights are supported.

1. **Direct joint sum.** $\sum_s q(s)\ln[q(s)/p(o=1,s)]$ is
   $\tfrac34\ln 4+\tfrac14\ln(2/3)\approx 0.938354$.
2. **Complexity minus accuracy.** The complexity $D_{\mathrm{KL}}(q\|p(s))$
   is $\tfrac34\ln 3+\tfrac14\ln(1/3)=\tfrac12\ln 3\approx 0.549306$.
   The accuracy $\sum_s q(s)\ln p(o=1\mid s)$ is
   $\tfrac34\ln(3/4)+\tfrac14\ln(1/2)\approx -0.389048$.
   Subtracting accuracy gives $0.549306+0.389048\approx 0.938354$.
3. **Posterior divergence minus log evidence.** The divergence
   $D_{\mathrm{KL}}(q\|p(s\mid o=1))$ is
   $\tfrac34\ln(9/4)+\tfrac14\ln(3/8)\approx 0.362990$.
   The negative log evidence is $-\ln(9/16)\approx 0.575364$, giving
   $0.362990+0.575364\approx 0.938354$.

At the exact posterior the last KL is zero, so the minimum free energy is
$-\ln(9/16)\approx 0.575364$. The trial's excess is its KL to that posterior,
about $0.362990$ nats. The two KL references are not interchangeable: using
the prior in form 3 gives $\tfrac12\ln 3-\ln(9/16)\approx 1.124670$, not
$0.938354$.

These are three expressions for VFE at a **fixed observation**, not an
equivalence involving expected free energy (EFE) or generalized free energy
(GFE). To check the example against the categorical VFE implementation, run:

```bash
uv run pytest tests/core/test_free_energy_forms.py -k binary_worked_example
```
