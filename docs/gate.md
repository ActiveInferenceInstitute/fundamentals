# The repository gate

`./gate.sh` is the single entry point for this repository's checks. Each arm is
separately runnable, and each arm body is the command a CI job calls, so a job
never restates a command that runs elsewhere.

```bash
./gate.sh --list          # print the arms
./gate.sh fast            # what the CI test job runs
./gate.sh all             # every arm, in order
```

## Arms

| Arm | What it runs | CI job |
|---|---|---|
| `lint` | `uv run ruff check .` | `lint` |
| `fast` | `uv run python -m pytest -q tests/core tests/estimators tests/utils tests/visualizations tests/web tests/menu tests/chapters tests/demo tests/test_*.py` | `tests (py3.11)`, `tests (py3.12)`, `tests (py3.13)`, `tests (py3.14)` |
| `full` | `uv run python -m pytest -q --cov=active_inference --cov-report=term-missing --cov-report=json:.coverage.json` then `uv run python scripts/check_coverage_floor.py .coverage.json` | `full coverage` |
| `docs` | `uv run python -m pytest -q tests/test_documentation_contracts.py tests/test_method_documentation_contracts.py` | `repository validators` |
| `contract` | `uv run python scripts/check_education_contract.py` | `repository validators` |
| `validators` | the orchestrator-contract, provenance, book-topic, source-spine, and rendered-figure validators | `repository validators` |
| `manuscript-check` | `uv run python scripts/render_manuscript.py --check` | `repository validators` |
| `manuscript` | `uv run python scripts/render_manuscript.py` then `uv run python -m pytest -q tests/staged_manuscript_links.py` | `manuscript render` (installs pinned `pandoc`, `pandoc-crossref`, and TeX) |
| `gnn` | provision the pinned runtime, verify the release bootstrap and installed GNN, run `validate_gnn_spec.py`, then `tests/test_gnn_spec.py` with that runtime | `gnn conformance (pinned)` |
| `all` | every arm above, in that order | — |

There is no `types` arm: `pyproject.toml` configures no type checker, and adding
one is its own reviewed migration rather than a side effect of this gate.

`full` writes a JSON coverage report and then runs
`scripts/check_coverage_floor.py`, which compares the total to
`[tool.coverage.report] fail_under` as floats. pytest-cov's own check rounds to
the configured `precision` (whole percent by default), so a floor with decimals
could not fail there.

## Documentation links

`./gate.sh docs` checks local Markdown destinations against the Git index and
the checkout. A generated file on disk cannot satisfy a public link. Link to
the [renderer](../scripts/render_manuscript.py) from authoring guides and
write generated paths as inline code. The [manuscript guide](manuscript/README.md)
must link to the opening sections in reading order and to the tracked
[figure registry](../output/figures/figure_registry.json). Images and reference
definitions are checked as destinations. Only inline links count toward those routes.

Inside those sections, image paths refer to the renderer's staging area.
The docs tests check the authored paths and exercise the native reader with
the generated files absent. They need no prior build. `./gate.sh manuscript-check`
generates and validates the panels without Pandoc. For the full handoff, run
`./gate.sh manuscript`. Its post-render tests check the configured outputs
against the full receipt. They check the contents list separately, then compare
figure, equation and section links and rewritten source URLs in reading order
against the authored sections. Embedded HTML images must match the staged
PNGs. Removing each PNG from a temporary copy must break the corresponding
link. To check an existing build without
regenerating files, run `uv run python -m pytest -q tests/staged_manuscript_links.py`.

## CI shape

`.github/workflows/ci.yml` defines six jobs, all advisory and non-required
while the workflow is being re-enabled; none of them belongs in a ruleset yet.
Pull requests run the lean lane: `lint` (once, not once per interpreter),
`tests` on Python 3.14 only, and `gnn conformance (pinned)`. The heavy jobs —
`full coverage`, `repository validators` (which also runs `docs`, `contract`,
and `manuscript-check`), and `manuscript render` (which installs Pandoc 3.1.3,
matching pandoc-crossref 0.3.16.0a, and TeX before running `manuscript`) — run
on pushes to `main`, a nightly `schedule`, and `workflow_dispatch`, and are
skipped on pull requests. On pushes to `main`, the nightly schedule, and manual
dispatches, `tests` runs the full matrix on every declared Python version (3.11
through 3.14); the `full` and `manuscript` arms run once on one interpreter so
the slow suite and external render tools stay bounded. Job keys and display
names are the same on both lanes, so a heavy job can later become a required
check without a rename. Both manuscript formats disable syntax highlighting
with `--no-highlight` on Pandoc 3.1.3.

Every job installs `uv` and its interpreter through the shared composite step
`ActiveInferenceInstitute/.github/.github/actions/setup-python-uv@7159e67315330aac8e414aebae0ad1e999a41448`,
installs the locked environment once with `uv sync --locked`, and then calls the
arms listed above. The composite enables uv's dependency cache by default
(`enable-cache: true`, keyed on `**/uv.lock`), so the workflow adds no separate
cache step. The gate exports `MPLBACKEND=Agg`, so the workflow does not repeat
it. Hosted runs are advisory; the local `./gate.sh` arms remain the merge
evidence, including while the workflow is disabled.

The `gnn` arm caches the parser runtime under
`$GATE_CACHE/gnn-runtime-<commit>-<requirements-sha256>`, using the full commit
from `specs/gnn-pin.json` and the digest of `specs/gnn-runtime-requirements.txt`.
Changing either provisions a fresh environment without changing older cache
entries. The gate hashes and installs the same snapshot of the requirements
file, so editing the file after the snapshot is taken cannot put new helper
versions under the old cache key. Only one process provisions a cache key at a
time. A waiting run reuses the completed runtime, or fails without touching it
if the lock is still busy after five minutes. The gate installs the exact
helper versions with `--require-hashes` and the pinned parser with `--no-deps`
before writing the cache marker. It verifies the release bootstrap and source manifest before
admitting the installed Git origin and GNN package bytes. CI keeps the cache on the runner with
`GATE_CACHE=${{ runner.temp }}/gate-cache`. Set `GNN_RUNTIME_PYTHON` to use
an existing pinned interpreter. For offline runs, also supply the two [release
files](gnn.md#commands) and a local tag checkout.

## Education contract

The [Education workflow contract](https://github.com/ActiveInferenceInstitute/courses/blob/486b4dae7d0af33d5ec95b50faed7643173fc1f6/docs/workflows/education.md)
requires a chapter bundle and glossary transcription.
[`education-contract.json`](../education-contract.json) points to
[`specs/education/fundamentals.json`](../specs/education/fundamentals.json).
The bundle transcribes all fourteen chapter README titles and authored
`## Learning objective` statements verbatim (`chapters/chapter_01/README.md`
through `chapters/chapter_14/README.md`), records each source path, and uses
member-prefixed unit IDs (`fundamentals.chapter_01`–`fundamentals.chapter_14`)
to avoid cross-member collisions. The `generative-model` glossary term is
transcribed verbatim from
[`docs/manuscript/98_symbols_glossary.md`](manuscript/98_symbols_glossary.md#L3).

Prerequisites and edges remain empty because the only authored ordering,
[`docs/reading_order.md`](../docs/reading_order.md) "Path A — *I'm following the
book chapter by chapter*", is a reading path with no prerequisite statement to
quote as an edge rationale. Chapter numbering and coverage references are not
authored hard prerequisites.

The schema and `vendor/education_contract/{schema,rules,registry}.py`
are byte-identical copies from `ActiveInferenceInstitute/courses` commit
`486b4dae7d0af33d5ec95b50faed7643173fc1f6`. The adapter passes the actual checkout and schema paths to the vendored
`check_member`, so the gate also works from a named linked worktree.
The local arm checks the pointer digest, schema, and declared bundles. Only a
comparison with the lead can establish that the vendored schema is still current.
These unchanged modules are by the Active Inference Institute, licensed under
CC BY 4.0; the upstream notice is retained at
[`vendor/education_contract/LICENSE`](../vendor/education_contract/LICENSE).
Upstream modules live outside the local library/chapter/script trees; their
source and documentation remain unchanged rather than adopting local style rules.

```bash
./gate.sh contract
# From this checkout, read the sibling lead without writing bytecode there:
python -B ../courses/software/scripts/check_education_contract.py \
  --schema ../courses/specs/education/schema.json specs/education/fundamentals.json
./gate.sh docs
./gate.sh fast
./gate.sh full
```

Local contract verification: `./gate.sh contract` reports
`fundamentals: adopted -- adopted 1 bundle(s)` with zero schema or semantic
violations across all fourteen chapter units and the `generative-model` glossary
entry.

## Measured wall time

One run per arm on the development host (macOS, arm64), before and after this
gate landed. "Before" is the command as CI ran it, invoked directly; "after" is
the same command invoked through the arm. Warm `uv`, Ruff, and matplotlib caches
in both columns except where noted, and the runs were sequential — no two arms
overlapped. An arm that needs more than about ten minutes is not measured to
completion here; the `full` row records its one completed run of the raw command
and states plainly that the arm wrapper was only exercised with a narrowed
selection.

| Arm | Before | After | Note |
|---|---|---|---|
| `lint` | 0.05 s | 0.12 s | Ruff cache warm in both; the arm adds a shell wrapper |
| `fast` | 41.0 s | 41.0 s | 66.6 s on the first run, which builds the matplotlib font cache |
| `docs` | 1.02 s | 0.93 s | 25 tests |
| `validators` | 2.91 s | 2.81 s | 52 tracked artifacts |
| `manuscript-check` | — | 0.08 s | new arm; did not exist before |
| `manuscript` | — | 4.13 s | new arm; HTML and PDF in one run |
| `gnn` | 5.9 s | 2.3 s | 5.9 s was the validator (3.4 s) plus the pinned test (2.4 s) measured separately with a cold `gnn` import; provisioning adds 1.6 s on a cache miss |
| `full` | 650.0 s | not run | the raw command completed once (exit 0) and exceeds the ten-minute local arm bound; the wrapper was exercised with `PYTEST_ADDOPTS="-q tests/core/test_pomdp.py" ./gate.sh full` → `gate: full ok (1.262s)`; CI's `full coverage` job has a 120-minute timeout |

A repeat pass on the same host, taken immediately after a full-suite run,
measured `docs` 2.06 s, `validators` 5.75 s, `gnn` 4.44 s, `manuscript` 7.88 s,
and `fast` 110.3 s. The host is shared, so treat each value as roughly ±2× and
read the table as a record of what an arm costs, not as a speed comparison.

What these numbers support, and what they do not:

- Every arm runs the command that ran before, so no arm is faster because of the
  gate. The differences that appear are cache warmth plus the wrapper; the
  table is a record of what the gate costs, not a speedup claim.
- The work this change actually removes is at job level: lint runs once instead of
  in both matrix legs, each job's setup is one composite step instead of
  `setup-uv` plus `uv python install`, and the GNN provisioning exists once
  instead of in an inline workflow copy.
- GitHub Actions wall time for those jobs cannot be measured from here: the
  organization's Actions billing is locked, so CI has not run. This page does not
  claim a CI speedup it did not observe; the local arms are the gate.
- `docs` is a strict subset of `fast`. It exists so a documentation edit can be
  checked in about a second; the repository validators job also invokes it as a
  named arm, while `fast` runs it on the Python matrix.

## Adding an arm

1. Add a function to `gate.sh` whose body is the literal command, and add the
   name to `ARMS`.
2. Point the CI job at `./gate.sh <arm>` instead of writing the command in the
   workflow.
3. Measure it, then add a row to the arm table and the measured-time table above.
4. Run the arm itself and `./gate.sh --list`; both must be green.
