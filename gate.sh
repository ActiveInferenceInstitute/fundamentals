#!/usr/bin/env bash
# The repository gate.
#
# One entry point; every arm is separately runnable and calls the same command
# that CI calls. CI jobs do not repeat any command the gate already defines:
# a job installs the locked environment and then invokes `./gate.sh <arm>`.
#
#   ./gate.sh lint             ruff over the whole tree
#   ./gate.sh fast             unit, contract, docs, menu, and chapter/demo smoke suites (CI default)
#   ./gate.sh full             the entire pytest suite, including extras smoke tests and coverage floor
#   ./gate.sh docs             documentation and Markdown-link contracts only
#   ./gate.sh contract         Education pointer, schema, and bundle coherence
#   ./gate.sh validators       the repository validators (artifacts, coverage, spine)
#   ./gate.sh manuscript-check manuscript surfaces without Pandoc or TeX
#   ./gate.sh manuscript       render every format enabled in docs/manuscript/config.yaml
#   ./gate.sh gnn              pinned GNN conformance plus the drift guard
#   ./gate.sh all              every arm above, in that order
#   ./gate.sh --list           print the arms
#
# There is no `types` arm: this repository configures no type checker, and
# adding one is its own reviewed migration.
#
# Environment knobs:
#   GATE_CACHE              cache directory for the pinned GNN runtime
#                           (default: ${XDG_CACHE_HOME:-$HOME/.cache}/fundamentals-gate)
#   GNN_RUNTIME_PYTHON      interpreter with the pinned GNN distribution installed;
#                           when unset the gate provisions the pin into GATE_CACHE
#   GNN_TAG_CHECKOUT       Git checkout with the verified upstream tag for offline use
#   GNN_BOOTSTRAP          pre-fetched release bootstrap for offline use
#   GNN_SOURCE_MANIFEST    pre-fetched release source manifest for offline use
#
# Every arm prints `gate: <arm> ok (S.mmms)`; those numbers are the ones recorded
# in docs/gate.md. An arm that needs more than about ten minutes is not measured
# to completion on a development host.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

export MPLBACKEND="${MPLBACKEND:-Agg}"
GATE_CACHE="${GATE_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/fundamentals-gate}"
GNN_PIN="specs/gnn-pin.json"
GNN_REQUIREMENTS="specs/gnn-runtime-requirements.txt"

# --- The commands -----------------------------------------------------------
# Each arm body is the command CI runs; keep them literal so a reader can copy
# one out of this file and reproduce the job by hand.

arm_lint() {
    uv run ruff check .
}

arm_fast() {
    uv run python -m pytest -q \
        tests/core tests/estimators tests/utils tests/visualizations tests/web \
        tests/menu tests/chapters tests/demo \
        tests/test_*.py
}

arm_full() {
    # --cov makes coverage apply to the full suite. pytest-cov's own fail_under
    # rounds to whole percent, so the declared floor is enforced at full
    # precision by check_coverage_floor.py against the JSON total.
    uv run python -m pytest -q --cov=active_inference \
        --cov-report=term-missing --cov-report=json:.coverage.json
    uv run python scripts/check_coverage_floor.py .coverage.json
}

arm_docs() {
    uv run python -m pytest -q \
        tests/test_documentation_contracts.py tests/test_method_documentation_contracts.py
}

arm_contract() {
    uv run python scripts/check_education_contract.py
}

arm_validators() {
    uv run python scripts/validate_orchestrator_contracts.py
    uv run python scripts/validate_orchestrator_provenance.py
    uv run python scripts/validate_book_topic_coverage.py
    uv run python scripts/validate_source_spine.py
    uv run python scripts/validate_rendered_figures.py --root output/figures
}

arm_manuscript_check() {
    uv run python scripts/render_manuscript.py --check
}

arm_manuscript() {
    uv run python scripts/render_manuscript.py
    uv run python -m pytest -q tests/staged_manuscript_links.py
}

# Return an interpreter with the pinned GNN distribution installed, provisioning
# it once per pinned commit and helper requirements digest.
provision_gnn_runtime() (
    if [[ -n "${GNN_RUNTIME_PYTHON:-}" ]]; then
        printf '%s\n' "$GNN_RUNTIME_PYTHON"
        return 0
    fi

    # Hash and install the same private copy even if the checkout changes.
    snapshot_dir=$(mktemp -d "${TMPDIR:-/tmp}/fundamentals-gnn.XXXXXXXX") || return
    requirements_snapshot="$snapshot_dir/gnn-runtime-requirements.txt"
    trap 'rm -f -- "$requirements_snapshot"; rmdir -- "$snapshot_dir"' EXIT
    cp -- "$GNN_REQUIREMENTS" "$requirements_snapshot" || return

    uv run python - "$GNN_PIN" "$requirements_snapshot" "$GATE_CACHE" <<'PYTHON'
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

pin_path, requirements, cache = map(Path, sys.argv[1:])
pin = json.loads(pin_path.read_text(encoding="utf-8"))
commit = pin["commit"]
digest = hashlib.sha256(requirements.read_bytes()).hexdigest()
fingerprint = f"{commit}:{digest}".encode("ascii")
runtime = cache / f"gnn-runtime-{commit}-{digest}"
python = runtime / "bin/python"
ready = runtime / ".fundamentals-gnn-ready"
cache.mkdir(parents=True, exist_ok=True)

# Keep the lock file beside the runtime so uv cannot replace it. Never unlink
# it: concurrent callers must lock the same inode, even between installs.
lock_path = cache / f"{runtime.name}.lock"
with lock_path.open("a") as lock:
    deadline = time.monotonic() + 300
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SystemExit(f"gnn: timed out waiting for runtime lock: {lock_path}")
            time.sleep(min(0.1, remaining))

    # A previous installer may have finished while this run was waiting.
    if not (os.access(python, os.X_OK) and ready.is_file()
            and ready.read_bytes().rstrip(b"\n") == fingerprint):
        def uv(*args):
            # Keep the lock held until uv exits even if this process is killed.
            try:
                subprocess.run(
                    ["uv", *args], stdout=subprocess.DEVNULL,
                    pass_fds=(lock.fileno(),), check=True,
                )
            except subprocess.CalledProcessError as exc:
                raise SystemExit(exc.returncode) from exc

        # Hash checking applies to installed artifacts, not retained packages.
        uv("venv", "--python", "3.12", runtime)
        # Copy the physical package files so the validator can verify them.
        uv("pip", "install", "--python", python, "--link-mode=copy",
           "--require-hashes", "-r", requirements)
        uv("pip", "install", "--python", python, "--link-mode=copy", "--no-deps",
           f"generalized-notation-notation @ git+{pin['repository']}@{commit}")
        ready.write_bytes(fingerprint + b"\n")

print(python)
PYTHON
)

check_gnn_importer() {
    local runtime=$1 assets trusted bootstrap manifest
    assets=https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/e9fc507386259a6d04f45ae0e1e5991d0b0cec28
    trusted=$GATE_CACHE/gnn-release-v6.0.0
    bootstrap=${GNN_BOOTSTRAP:-$trusted/gnn_bootstrap.py}
    manifest=${GNN_SOURCE_MANIFEST:-$trusted/v6.0.0-source-manifest.json}
    mkdir -p "$trusted"
    if [[ -z "${GNN_BOOTSTRAP:-}" ]]; then
        curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
            "$assets/gnn_bootstrap.py" --output "$bootstrap"
    fi
    if [[ -z "${GNN_SOURCE_MANIFEST:-}" ]]; then
        curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
            "https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/56024aa2ba7a07864eb9c985df2d23dc1914392d/interop/v6.0.0-fe5f9cc0-source-manifest.json" --output "$manifest"
    fi

    # Verify the standalone reader before executing it or importing GNN.
    "$runtime" -I - "$bootstrap" "$manifest" <<'PYTHON'
import hashlib
import sys
from pathlib import Path
from types import ModuleType

bootstrap, manifest = (Path(arg).resolve() for arg in sys.argv[1:])
code = bootstrap.read_bytes()
if hashlib.sha256(code).hexdigest() != "e04e9114c860a622f26ee8d323ac44b77c6484f5a29bdc7654fb298a9b58c3b2":
    raise SystemExit("gnn: bootstrap SHA-256 does not match the reviewed v6.0.0 release")
reader = ModuleType("_fundamentals_gnn_bootstrap")
reader.__file__ = str(bootstrap)
sys.modules[reader.__name__] = reader
exec(compile(code, str(bootstrap), "exec"), reader.__dict__)
raise SystemExit(reader.main([
    "check", "--repo", ".", "--require-pointer",
    "--workflow", ".github/workflows/ci.yml", "--job", "gnn-conformance",
    "--expected-tag", "v6.0.0", "--expected-commit", "fe5f9cc0d717e71e3855e0029843da4cc98ef3d4",
    "--source-manifest", str(manifest),
    "--source-manifest-sha256", "1b11d90e06f1580e8a99b276fd5861ddb5b3c73d80bdd4352d2f3543ec5335b7",
]))
PYTHON
}

arm_gnn() {
    local runtime
    runtime="$(provision_gnn_runtime)"
    check_gnn_importer "$runtime"
    uv run python scripts/validate_gnn_spec.py --gnn-runtime "$runtime" --verify-tag-remote --json
    # Without this the pinned-parser test skips instead of parsing.
    GNN_RUNTIME_PYTHON="$runtime" uv run pytest -q tests/test_gnn_spec.py
}

arm_all() {
    run_arm lint arm_lint
    run_arm fast arm_fast
    run_arm docs arm_docs
    run_arm contract arm_contract
    run_arm validators arm_validators
    run_arm manuscript-check arm_manuscript_check
    run_arm manuscript arm_manuscript
    run_arm gnn arm_gnn
    run_arm full arm_full
}

now_micros() {
    # Bash 5 exposes EPOCHREALTIME; bash 3.2 (macOS default) only has SECONDS.
    if [[ -n "${EPOCHREALTIME:-}" ]]; then
        printf '%s' "${EPOCHREALTIME//[.,]/}"
    else
        printf '%s000000' "$SECONDS"
    fi
}

run_arm() {
    local name="$1"
    shift
    local start elapsed
    start="$(now_micros)"
    "$@"
    elapsed=$(( $(now_micros) - start ))
    printf 'gate: %s ok (%d.%03ds)\n' "$name" "$((elapsed / 1000000))" "$((elapsed / 1000 % 1000))"
}

ARMS="lint fast full docs contract validators manuscript-check manuscript gnn all"

usage() {
    printf 'usage: ./gate.sh <%s>\n' "${ARMS// /|}"
    printf '       ./gate.sh --list\n'
}

if (($# != 1)); then
    usage >&2
    exit 2
fi

case "$1" in
    lint) run_arm lint arm_lint ;;
    fast) run_arm fast arm_fast ;;
    full) run_arm full arm_full ;;
    docs) run_arm docs arm_docs ;;
    contract) run_arm contract arm_contract ;;
    validators) run_arm validators arm_validators ;;
    manuscript-check) run_arm manuscript-check arm_manuscript_check ;;
    manuscript) run_arm manuscript arm_manuscript ;;
    gnn) run_arm gnn arm_gnn ;;
    all) arm_all ;;
    --list | -l) printf '%s\n' $ARMS ;;
    --help | -h) usage ;;
    *)
        echo "gate: unknown arm '$1'" >&2
        usage >&2
        exit 2
        ;;
esac
