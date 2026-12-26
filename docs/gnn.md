# Generalized Notation Notation (GNN) adoption

[Generalized Notation Notation](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation)
(GNN) is a plain-text format for declaring Active Inference generative models:
variables and dimensions, connections, parameters, and equations in named
sections a program can read.

The Chapter 9 §9.1 weather model — the discrete perception example this
repository implements in
[`chapters/chapter_09/example_9_1_state_inference.py`](../chapters/chapter_09/example_9_1_state_inference.py)
and tests in [`tests/core/test_pomdp.py`](../tests/core/test_pomdp.py) — is
declared as a GNN document under `specs/`. This page describes the adoption, the
commands, and exactly what each check proves.

## Files

| Path | Role |
|---|---|
| [`specs/weather_pomdp.gnn.md`](../specs/weather_pomdp.gnn.md) | The GNN declaration: `A` (3×4 likelihood), `D` (uniform prior), the four declared variables, the equations, and the ontology annotations. Hand-authored; it is the canonical statement of the model's structure and parameters. |
| [`specs/gnn-pin.json`](../specs/gnn-pin.json) | The pin record: upstream repository, tag `v6.0.0`, commit `fe5f9cc0d717e71e3855e0029843da4cc98ef3d4`, declared language version, recording date, and SHA-256 digests of the parser files the document was reviewed against. |
| [`specs/gnn-runtime-requirements.txt`](../specs/gnn-runtime-requirements.txt) | Exact versions and SHA-256 hashes of the helper dependencies installed beside the pinned parser into the gate runtime. |
| [`src/active_inference/gnn_spec.py`](../src/active_inference/gnn_spec.py) | NumPy-backed reader independent of the upstream parser: sections, declared variables, `A`/`D` reshaped to the declared dimensions, `ModelParameters` scalars, and the pin. Not part of the package `__all__`. |
| [`scripts/gnn_parser_probe.py`](../scripts/gnn_parser_probe.py) | The only module that imports the upstream `gnn` package; runs as a subprocess under the pinned revision. |
| [`scripts/validate_gnn_spec.py`](../scripts/validate_gnn_spec.py) | The pinned-parser validator: materializes the pinned commit, verifies parser digests, and requires the pinned parser and the local reader to agree. |
| [`tests/test_gnn_spec.py`](../tests/test_gnn_spec.py) | The drift guard: binds the declared `A`/`D` to the chapter script's own literals and to the runtime posterior, and runs the validator against the pinned revision. |

## Where the pin and the check live

| Surface | Value |
|---|---|
| Pin file | [`specs/gnn-pin.json`](../specs/gnn-pin.json) |
| Pin schema | `gnn-importer-pin/v1` |
| Pointer that records what the job parses | [`.github/GNN.md`](../.github/GNN.md) |
| Workflow job key | `gnn-conformance` in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) |
| Job display name | `gnn conformance (pinned)` |
| Local arm that runs the same commands | `./gate.sh gnn` (see [`docs/gate.md`](gate.md)) |
| Shared setup step used by the job | `ActiveInferenceInstitute/.github/.github/actions/setup-python-uv@7159e67315330aac8e414aebae0ad1e999a41448` |

The pin file controls the exact revision used by the gate. The repository
pointer and this reference describe the pin for readers.

## What the declaration is bound to

The tests compare two authored descriptions of the same model.

1. **Declaration** — `specs/weather_pomdp.gnn.md` (`A`, `D`, variables,
   equations).
2. **Implementation** — the module-level `A` and `D` literals in
   `chapters/chapter_09/example_9_1_state_inference.py`, which the chapter's
   `POMDPModel(A=A, D=D)` consumes.

`tests/test_gnn_spec.py` reads the chapter script's assignments from its source
and asserts they equal the declared arrays element by element, then runs the
declared arrays through `infer_states` and asserts the book's Eq. 15 posterior
`[0.18, 0.40, 0.36, 0.06]` for the observation "hot" (and the exact
`[0.1807, 0.3976, 0.3614, 0.0602]` values). Editing either side alone fails the
suite. The model itself comes from the book; nothing here is estimated or
fabricated.

## Commands

```bash
# The gate arm: provisions the pinned runtime, runs the validator, then the
# drift guard and pinned-parser test with that runtime
./gate.sh gnn

# Offline gate with the installed pinned runtime and verified release files
GNN_RUNTIME_PYTHON=/path/to/parser-runtime/bin/python \
GNN_TAG_CHECKOUT=/path/to/Generalized_Notation_Notation \
GNN_BOOTSTRAP=/path/to/gnn_bootstrap.py \
GNN_SOURCE_MANIFEST=/path/to/v6.0.0-source-manifest.json \
  ./gate.sh gnn

# Validate with the pinned upstream parser from a GNN checkout
GNN_ROOT=/path/to/Generalized_Notation_Notation \
GNN_PYTHON=/path/to/parser-runtime/bin/python \
uv run python scripts/validate_gnn_spec.py --json

# Installed pinned runtime (what CI uses); --verify-tag-remote resolves the
# pin's tag upstream with `git ls-remote` and needs network access
uv run python scripts/validate_gnn_spec.py \
  --gnn-runtime /path/to/venv/bin/python --verify-tag-remote --json

# The drift guard and the runtime posterior
uv run pytest tests/test_gnn_spec.py -v
```

`GNN_ROOT` is a `Generalized_Notation_Notation` checkout: the validator resolves
the pinned commit with `git archive`, verifies every recorded parser digest, and
runs the parser from that materialized tree, so a live working copy under
development is never imported. `GNN_PYTHON` (or `--python`) selects the
interpreter for the archive-based check. The GNN checkout's own `.venv` works
if it has the parser dependencies.

The gate installs the pinned parser with `--no-deps` and provisions its helper
dependencies from [`specs/gnn-runtime-requirements.txt`](../specs/gnn-runtime-requirements.txt)
under `--require-hashes`. The cache entry is keyed by the full pinned commit
and the requirements file's SHA-256 digest. Changing only the hashes still
provisions a fresh environment; older cache entries are left in place. For
the offline gate, prepare the installed runtime, the two files from the
[GNN v6.0.0 release](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v6.0.0),
and the local GNN checkout in advance. The gate checks both release files
against recorded SHA-256 digests. The runtime needs the pinned install's Git
origin metadata, and the checkout must contain the release tag at the pinned
commit. `GNN_TAG_CHECKOUT` selects that local tag store. For a direct validator call with an installed
runtime, the equivalent flag is `--gnn-tag-checkout`. Use `GNN_ROOT` for the
separate archive-based check.

Exit codes are `0` pass with the tag and revision verified, `1` conformance
failure, and `2` pinned runtime or checkout unavailable or the tag/revision
binding unverified. An unavailable run is reported as *not run*, and an
unresolved binding as *not verified*; neither is a pass, and the receipt records
`"ok": false` with the named `provenance-unverified` entries. The same applies to
the pytest module, which prints an explicit skip when no pinned parser is
available.

The receipt is written to `docs/_build/gnn/validation-receipt.json`
(`--receipt` overrides it); `docs/_build/` is generated and gitignored.

`--spec PATH` selects the document for both upstream parsing and local
comparison. The validator captures its raw bytes once and records their
SHA-256 as `spec_sha256`; replacing the original file during parsing does not
change the admitted document. The receipt's `spec` identifies the selected
source path.

Document binding does not relax parser provenance. Missing or unresolved
pinned-runtime/tag evidence remains unavailable or unverified, never a pass.

## Work the weather example

Use the [worked Chapter 9 guide](guides/weather_pomdp.md) to compute the
posterior by hand, run the example, and compare the declared matrices.

## What each check proves

| Check | Proves |
|---|---|
| `test_declared_arrays_equal_the_chapter_literals` | The GNN declaration and the implementation's literals are the same model, field by field. |
| `test_infer_states_reproduces_the_book_posterior` | The declared model, run through this repository's inference, reproduces the book's Eq. 15 numbers. |
| `validate_gnn_spec.py` (pinned parser) | The document is well-formed GNN under the pinned revision, and the pinned parser and the local reader agree on sections, variables, model name, and `A`/`D`. The parser files are digest-verified before the document is parsed, and the pin's `tag` is resolved to its `commit` in the GNN object store (a `--gnn-root` checkout, a `--gnn-tag-checkout` tag store, or an upstream lookup with `--verify-tag-remote`). A tag that resolves elsewhere fails as `tag-commit-mismatch`. For an installed runtime the installer's recorded VCS commit is compared with the pin; an install without that metadata is reported as `unresolvable-offline` and leaves the run *not verified* (exit 2), never a pass. A `--gnn-root` directory with no git metadata is digest-verified only: its parser files must match the pin, but its revision is attested as unverified, not as the pinned Git revision. With no local tag store, an unavailable upstream lookup ends the run as *not run* (exit 2). |

Nothing above proves the model is scientifically adequate, that the book's
numbers are correct beyond the asserted Eq. 15 posterior, or that a future
runtime will read the same document — the pin names the reviewed revision, not
what a consumer executes.

## Adoption context

The patterns and pin discipline this adoption follows are documented upstream in
the [GNN downstream adoption guide](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/docs/gnn/integration/downstream_adoption.md)
(main branch; the link follows `main`, not the pinned `v6.0.0` revision, so it is
not part of the pin). This repository uses **pattern D, structure-only declaration**, with
the book's authored `A` and `D` declared alongside the structure: the document
declares the model. The chapter executable consumes its own arrays, and the
local reader reads the document for conformance tests that compare the two. What that proves: the declared model is reviewable in one place
and cannot drift from the implementation. Two sibling repositories show the other
directions:

- [ActInf_RxInfer](https://github.com/ActiveInferenceInstitute/ActInf_RxInfer) —
  a conjugate Beta-Bernoulli model read by a dependency-free Julia reader;
- [ActiveBlockference](https://github.com/ActiveInferenceInstitute/ActiveBlockference) —
  a discrete grid-world POMDP whose document is generated from the implementation.

The language itself is specified in the
[GNN syntax reference](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/docs/gnn/gnn_syntax.md)
and the exemplar corpus under `input/gnn_files/` in the GNN repository; the
courses' [GNN syntax track](https://github.com/ActiveInferenceInstitute/courses)
reads the same corpus at the same pin.
