# `docs/` — documentation hub

Documentation for the Active Inference Fundamentals Python companion. Start
with the study guides for a worked example or choose a chapter, concept, or
API reference below.

> Open-source companion maintained by the
> [Active Inference Institute](https://activeinference.institute/).
> Ongoing reading-group cohorts are open to anyone — register at
> [textbook-group.activeinference.institute](https://textbook-group.activeinference.institute/).

## Map

For a flat list of every documentation page, including folder and agent guides,
open the [documentation index](documentation-index.md).

```
docs/
├── architecture.md            ← cross-cutting · system design + layer diagram
├── notation.md                ← cross-cutting · symbol-to-identifier table
├── cookbook.md                ← copy-paste recipes for the 10 most-used workflows
├── reading_order.md           ← reader-path guide
├── learn_by_hand.md           ← by-hand learning loop (no LLM/generation stage)
├── uv.md                      ← quick reference for the uv workflow
├── web.md                     ← local browser UI launched by `run.sh --web`
├── gnn.md                     ← GNN declaration of the Chapter 9 model, its pin, and the adoption contract
├── gate.md                    ← the repository gate: each arm's command and measured wall time
├── guides/                    ← study paths and worked exercises
│   └── weather_pomdp.md       ← calculate and check the Chapter 9 posterior
├── chapters/                  ← per-book-chapter concept maps
│   ├── chapter_01.md
│   ├── chapter_02.md
│   ├── chapter_03.md
│   ├── chapter_04.md
│   ├── chapter_05.md
│   ├── chapter_06.md
│   ├── chapter_07.md
│   ├── chapter_08.md
│   ├── chapter_09.md
│   ├── chapter_10.md
│   ├── chapter_11.md
│   ├── chapter_12.md
│   ├── chapter_13.md
│   └── chapter_14.md
├── topics/                    ← cross-cutting concept walkthroughs
│   ├── active_inference.md
│   ├── bayesian_inference.md
│   ├── bayesian_mechanics.md
│   ├── free_energy_principle.md
│   ├── generative_models.md
│   ├── gradient_descent.md
│   ├── inverse_problem.md
│   ├── learning_and_inference.md
│   ├── multivariate_gaussians.md
│   ├── source_spine_and_appendices.md
│   └── thermodynamic_bridge.md
├── statistics/                ← statistical-tool reference
│   ├── calibration.md
│   ├── divergences.md
│   ├── effective_sample_size.md
│   ├── entropy.md
│   ├── posterior_predictive.md
│   └── scoring_rules.md
└── reference/                 ← per-subpackage API reference
    ├── book_topic_matrix.md   ← PDF-section to extras-topic coverage matrix
    ├── source_spine.md        ← inspected PDF ledger, including no Ch.15
    ├── orchestrator_provenance.md
    ├── demos.md
    ├── gnn_spec.md            ← GNN declaration reader (`active_inference.gnn_spec`)
    ├── core.md
    ├── estimators.md
    ├── utils.md
    └── visualizations.md
```

## Pick the right page

| You want to know… | Open |
|---|---|
| How to set up an environment | [`uv.md`](uv.md) |
| Browse figures + docs in a local web UI | [`web.md`](web.md) |
| Where to start studying | [Study guides](guides/README.md) · [Reading paths](reading_order.md) |
| How to practice deliberately with no LLM stage | [`learn_by_hand.md`](learn_by_hand.md) |
| A copy-paste-ready recipe for a common workflow | [`cookbook.md`](cookbook.md) |
| How the package is organized | [`architecture.md`](architecture.md) |
| Which Python identifier maps to a book symbol | [`notation.md`](notation.md) |
| Work the Chapter 9 weather posterior | [Weather exercise](guides/weather_pomdp.md) |
| Check the Chapter 9 GNN specification and parser | [GNN conformance reference](gnn.md) |
| Which command CI runs, and how to run one arm locally | [`gate.md`](gate.md) |
| What Chapter *N* of the book covers and which scripts mirror it | [`chapters/chapter_<N>.md`](chapters/) |
| How Bayesian inference / regression / EM / ... works in this codebase | [`topics/`](topics/) |
| Which book sections are covered by each extras topic | [`reference/book_topic_matrix.md`](reference/book_topic_matrix.md) |
| Which chapters/appendices exist in the inspected PDF | [`reference/source_spine.md`](reference/source_spine.md) |
| How chapter/extras wrappers prove they call tested source APIs | [`reference/orchestrator_provenance.md`](reference/orchestrator_provenance.md) |
| How a specific statistical tool is implemented | [`statistics/`](statistics/) |
| Every public symbol in a subpackage | [`reference/`](reference/) |

## Update policy

Each subfolder has its own `AGENTS.md` describing when and how to extend
it. The high-level rule is:

- `chapters/`: edit when a chapter script is added / removed / renamed.
- `topics/`: edit when a *concept* gains a new component — rare.
- `statistics/`: edit when `core.diagnostics` or `core.distributions`
  gains a new tool.
- `reference/`: edit whenever the public API of a subpackage changes
  (i.e., when `__all__` changes).
- `reference/book_topic_matrix.md`: edit or regenerate when the extras
  topic registry changes; validate with
  `uv run python scripts/validate_book_topic_coverage.py`. After rendering
  extras, run `uv run python scripts/validate_book_topic_coverage.py
  --require-rendered` to require the declared PNG/GIF and NPZ+JSON artifacts.
- `reference/source_spine.md`: edit when the inspected manuscript source
  changes; validate with
  `uv run python scripts/validate_source_spine.py --require-pdf`.
- `reference/orchestrator_provenance.md`: edit when the chapter/extras wrapper
  contract, source API metadata, or validation gates change; validate with
  `uv run python scripts/validate_orchestrator_provenance.py`.
- `gate.md`: edit when an arm, a CI job, or a measured arm time changes;
  validate with the arm itself and with `./gate.sh --list`.
- `gnn.md`: edit when the GNN declaration, the pin, or the conformance contract
  changes; validate with `uv run pytest tests/test_gnn_spec.py` and
  `uv run python scripts/validate_gnn_spec.py` (see the page for the pinned
  runtime arguments).

The two root files are cross-cutting and update with any structural change
to the codebase.

## Manuscript

- [Manuscript sources and rendering](manuscript/README.md)

## How does a hand calculation map onto the companion code?

Take a worked update from the [companion methods](manuscript/03_methods.md) and write
down the state and observation axes. Use the
[artifact guide](manuscript/04_artifacts_and_evidence.md) to locate the matching
example. Compare the normalization constant as well as the posterior so a shared
scaling error remains visible.
