# GNN conformance

`gnn conformance (pinned)` is the display name of the `gnn-conformance` job in
`.github/workflows/ci.yml`. It reads `specs/gnn-pin.json` — the canonical pin
file, schema `gnn-importer-pin/v1` — which pins
`ActiveInferenceInstitute/Generalized_Notation_Notation` at `v5.4.1`
(`1b21e17a2f0b70857d8dfbdd65ee5fe7f015ae91`). The job installs that commit
into a Python 3.12 virtual environment with the parser dependencies.

The job and the local arm are the same commands: the job installs the locked
environment, then runs `./gate.sh gnn`, which provisions that pinned runtime
under `$GATE_CACHE/gnn-runtime-<commit>` and verifies the published bootstrap
and release source manifest by SHA-256. The standalone reader verifies the
installed Git origin and package bytes before checking the recorded pin, job,
and pointer. The gate runs
`uv run python scripts/validate_gnn_spec.py --gnn-runtime <runtime> --verify-tag-remote --json`,
and re-runs `tests/test_gnn_spec.py` with `GNN_RUNTIME_PYTHON` set to the same
interpreter. Setup in every job goes through
`ActiveInferenceInstitute/.github/.github/actions/setup-python-uv@7159e67315330aac8e414aebae0ad1e999a41448`,
which installs the pinned `uv` and the requested CPython.

The validator digest-verifies the installed parser files against the pin and
parses `specs/weather_pomdp.gnn.md` through `scripts/gnn_parser_probe.py`. The
pinned `MarkdownGNNParser`, `SemanticValidator`, B-orientation check, and
consistency checker must agree with the dependency-free reader in
`active_inference.gnn_spec` on the sections, model name, variables, and
`A`/`D` matrices. Re-running the test module under the same runtime means the
pinned-parser case executes instead of skipping, and the declared matrices must
still match `chapters/chapter_09/example_9_1_state_inference.py`. Neither the
job nor the validator scans the rest of the repository for `*.gnn.md`.

The adoption context, commands, and the limits of what each check proves are in
[`docs/gnn.md`](../docs/gnn.md).
