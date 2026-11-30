#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_VERSION=3.11
export SCRATCH_ROOT="/scratch/$(id -un)"
export TEST_CONDA_ROOT="$SCRATCH_ROOT/minor_condor_test/conda"
export TEST_ENV_NAME="minor_condor_test_py$PYTHON_VERSION"
export TEST_CONFIG_FILE="$PWD/example.ini"
export TEST_WORK_DIR="$SCRATCH_ROOT/minor_condor_test/runs/$(date -u +%Y%m%dT%H%M%SZ)"
ENV_PREFIX="$TEST_CONDA_ROOT/envs/$TEST_ENV_NAME"

bash test_create_condor_env.sh "$PYTHON_VERSION"
bash test_run_workflow.sh --token-only
# Complete any browser login while this terminal waits.
bash test_run_workflow.sh --env-prefix "$ENV_PREFIX" --reuse-token
