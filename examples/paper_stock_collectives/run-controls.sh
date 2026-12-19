#!/usr/bin/env bash
# Invoked once by the batch shell, not once per MPI rank.
set -euo pipefail
backend=$1; job=$2; shift 2
: "${AICOMM_ENV:?set the absolute path to an installed site-compatible wheel environment}"
: "${AICOMM_OUTPUT:?set an absolute shared output directory outside the checkout}"
[[ $AICOMM_ENV = /* && $AICOMM_OUTPUT = /* && -x $AICOMM_ENV/bin/aicomm_benchmark ]]
example=$(cd "$(dirname "$0")" && pwd -P)
mkdir -p "$AICOMM_OUTPUT"
run=$AICOMM_OUTPUT/$job
mkdir "$run"  # refuse to reuse results, including partial failed jobs
export OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 HYDRA_FULL_ERROR=1
for case in basic dispatch; do
    export RUN_LOG_DIR="$run/$case"
    mkdir "$RUN_LOG_DIR"; cd "$RUN_LOG_DIR"
    cp "$example/configs/$case.yaml" .
    "$@" "$AICOMM_ENV/bin/aicomm_benchmark" --config-path="$PWD" --config-name="$case" \
        "ccl_backend=$backend" hydra.run.dir=. hydra.output_subdir=null \
        hydra/job_logging=disabled > terminal.log 2>&1
    "$AICOMM_ENV/bin/python" "$example/check-result.py" "$case" results.json
done
