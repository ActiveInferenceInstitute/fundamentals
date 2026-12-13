# Methods {#sec:methods}

## From a likelihood to three distinct calculations

Let $A_{os}=P(o\mid s)$ denote a column-stochastic likelihood and $d$ a normalized prior. Write $h$ for the observed hot cue, $Z=\sum_s A_{hs}d_s$ for its probability and $p_h(s)=A_{hs}d_s/Z$ for the posterior. Along the plotted segment, $q_t=(1-t)d+t p_h$ with $0\leq t\leq1$. Natural logarithms give nats.

**Variational free energy.** Hold the outcome fixed. For $Z>0$ and a candidate supported by the joint law,

$$
 F(q;h)=D_{\mathrm{KL}}(q\Vert d)-\sum_s q_s\log A_{hs}
       =-\log Z + D_{\mathrm{KL}}(q\Vert p_h).
$$

Substitute $A_{hs}d_s=Zp_h(s)$ to verify the second equality. This also gives the direction of the divergence in [@fig:observed_gap]. Keeping the prior costs $D_{\mathrm{KL}}(d\Vert p_h)$ above the minimum. Complexity at the posterior is $D_{\mathrm{KL}}(p_h\Vert d)$. Exchanging the arguments changes the answer.

**Expected free energy.** Now let $d$ stand for a fixed policy's forecast and $c$ for normalized preferences over outcomes. Define $H_s=H(A_{\cdot s})$ and $r=Ad$. The risk and ambiguity convention gives

$$
 G(d)=D_{\mathrm{KL}}(r\Vert c)+\sum_s d_s H_s
     =-\sum_o r_o\log c_o - I_d(S;O).
$$

Here $I_d(S;O)=H(r)-\sum_s d_s H_s$ under $d_sA_{os}$. Subtracting information gain again from risk plus ambiguity would count it twice. With uniform preferences the expected preference cost is constant. In that special case, any difference between sensors at the same forecast reflects information gain.

**Generalized free energy.** When unobserved outcomes are latent variables, one conditional future term in the discrete formulation of Parr and Friston [@parr2019, eqs. 19–20] is

$$
 J(q;d)=D_{\mathrm{KL}}(q\Vert d)
      +D_{\mathrm{KL}}(Aq\Vert c)+\sum_s q_s H_s.
$$

At $q=d$ the state term vanishes and $J(d;d)=G(d)$. Changing $q$ changes the outcome law and the weighting of ambiguity. The dashed comparison in [@fig:future_term] stays fixed while the candidate varies. The full objective also averages conditional terms across policies and includes observed epochs and the divergence of the policy posterior from its prior. Generalized coordinates in filtering describe derivatives of a state, a different construction.

**Boundary cases.** A zero candidate mass contributes zero. Positive mass outside reference support would give an infinite divergence. The finite-valued helpers reject that case and distinguish it from an observation of zero evidence, for which no posterior is defined. Separate logarithms avoid forming ratios or joint products that can overflow or underflow.

## Manuscript Construction Method

The manuscript binds chapters, scripts, source-spine validators, rendered figures, and raw-data exports to conservative claims. Three mechanisms carry that binding:

1. **Declared variables.** `docs/manuscript/variables.yaml` declares every token the prose uses. `scripts/render_manuscript.py` recomputes each value from tracked state (package metadata, chapter and extras directories, the GNN pin) and refuses to render when a declared value has drifted.
2. **Figure registry.** `output/figures/figure_registry.json` records, for every figure the prose cites, the label, the generated file, the producing orchestrator, the caption, and the alternative text. The renderer binds the registry alternative to the rendered image and fails on a missing file, an unregistered reference, or a registered figure no section uses.
3. **Section labels.** Each section file has exactly one H1 carrying a `{#sec:...}` label, and labels are unique, so cross-references survive reordering.

## Numerical checks

For the linear sensor, the posterior precision is the prior precision plus the squared slope divided by the observation variance. The numerical posterior mean and variance agree with this conjugate calculation on the chosen grid. For the even sensor, compare the density vector with its reversal. The symmetry test detects a sign error that checking total mass alone would miss.

A second check holds outcome preferences and the forecast uniform over two categories. A noiseless identity channel yields zero risk and zero ambiguity. A channel whose columns both equal the outcome preference retains zero risk but has ambiguity $\log 2$. This isolates the information contribution even when the two channels predict the same outcome frequencies.


## Template Compliance

Each section has one labelled H1, no unresolved citations, and no undeclared token. The manuscript follows the shared template conventions for Pandoc citations, `pandoc-crossref` labels, and a thin `99_references.md`; the render path itself is this repository's own `scripts/render_manuscript.py`, invoked by the `manuscript` arm of `gate.sh`.
