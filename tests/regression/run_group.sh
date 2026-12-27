#!/usr/bin/env bash
# Run several regression backends one after the other with the same build.
#
#   tests/regression/run_group.sh moonshine-tiny canary-1b-v2 ...
#
# Every backend runs in its own process and its own download directory, which is
# removed before the next one starts, also after an earlier one failed. The exit
# status is 1 if any of them failed. Honours the variables of run_one.py, except
# WORK_DIR and REGRESSION_DIAGNOSTICS_DIR, which it sets for each backend below
# RUNNER_TEMP. RUN_ONE replaces the command for a single backend (tests).
# REGRESSION_KEEP_MODELS=0 removes the Parakeet models as well, which a later step
# of the nightly needs. REGRESSION_LIMIT=40m stops a backend that takes longer, so
# that the others still get their turn.
set -uo pipefail

if [ $# -eq 0 ]; then
    echo "usage: $0 <backend> [<backend> ...]" >&2
    exit 2
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_one="${RUN_ONE:-$here/run_one.py}"
base="${RUNNER_TEMP:-$(mktemp -d)}"

passed=()
failed=()
for backend in "$@"; do
    echo "::group::$backend"
    start=$SECONDS
    diagnostics="$base/regression-diagnostics/$backend"
    vars=(WORK_DIR="$base/regression-$backend" REGRESSION_DIAGNOSTICS_DIR="$diagnostics")
    mkdir -p "$base/regression-$backend"
    case "$backend" in
        # Capture the real sampled path whenever CSM fails on a runner whose ISA
        # cannot be requested in advance. Each trace is bounded to 2048 records.
        csm-1b)
            mkdir -p "$diagnostics"
            vars+=(CRISPASR_CSM_TRACE_PREFIX="$diagnostics/sampled")
            ;;
        # The parity step after this one needs the model.
        parakeet*) [ "${REGRESSION_KEEP_MODELS:-1}" = 0 ] || vars+=(KEEP_WORK=1) ;;
    esac
    limit=()
    [ -z "${REGRESSION_LIMIT:-}" ] || limit=(timeout -k 30 "$REGRESSION_LIMIT")
    if env "${vars[@]}" ${limit[@]+"${limit[@]}"} "$run_one" "$backend"; then
        passed+=("$backend ($((SECONDS - start)) s)")
        echo "::endgroup::"
    else
        failed+=("$backend")
        # A backend that was stopped has not cleaned up after itself.
        [ "${vars[*]: -1}" = KEEP_WORK=1 ] || rm -rf "$base/regression-$backend"
        echo "::endgroup::"
        echo "::error::regression failed: $backend"
    fi
done

echo "passed ${#passed[@]} of $#:"
[ ${#passed[@]} -eq 0 ] || printf '  %s\n' "${passed[@]}"
if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED:"
    printf '  %s\n' "${failed[@]}"
    exit 1
fi
