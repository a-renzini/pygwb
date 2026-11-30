#!/usr/bin/env bash
# Scratch test launcher; installation starts only when you execute this file.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_version=3.12
if [[ $# -gt 0 && $1 != -* ]]; then python_version=$1; shift; fi
show_config=false
skip_test=false
wheel_override=
wheel_sha_override=
wheel_manifest=
source_ref=HEAD
source_ref_given=false
usage() {
    printf '%s\n' \
        'Usage: bash test_create_condor_env.sh [3.11|3.12] [options]' \
        '  --show-config  Print selected paths without installing or building anything' \
        '  --skip-test    Skip optional import/backend checks after installation' \
        '  --source-ref REF      Commit/tag to build automatically (default: HEAD)' \
        '  --wheel FILE         Reuse a wheel instead of building one' \
        '  --wheel-manifest FILE  Reuse a single/batch build manifest; select this Python' \
        '  --wheel-sha256 HASH  Required SHA256 when --wheel is supplied' \
        'Defaults: Python 3.12; /scratch/<user>/pygwb_posto4_test/conda/envs/condor_fix_test_py312' \
        'Default flow: locked Conda environment -> build wheel with its Python -> install wheel.' \
        'Overrides: SCRATCH_ROOT, TEST_CONDA_ROOT, TEST_ENV_NAME' \
        'No credential acquisition, workflow generation, or Condor submission.'
}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --show-config) show_config=true ;;
        --skip-test) skip_test=true ;;
        --source-ref) [[ $# -ge 2 && -n $2 ]] || exit 2; source_ref=$2; source_ref_given=true; shift ;;
        --wheel-manifest) [[ $# -ge 2 && -n $2 ]] || exit 2; wheel_manifest=$2; shift ;;
        --wheel) [[ $# -ge 2 && -n $2 ]] || exit 2; wheel_override=$2; shift ;;
        --wheel-sha256) [[ $# -ge 2 && -n $2 ]] || exit 2; wheel_sha_override=$2; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
case "$python_version" in 3.11|3.12) ;; *) usage >&2; exit 2 ;; esac
if [[ -n $wheel_override || -n $wheel_sha_override ]]; then
    [[ -n $wheel_override && $wheel_sha_override =~ ^[0-9A-Fa-f]{64}$ ]] || {
        echo 'Supply --wheel and a 64-character --wheel-sha256 together.' >&2; exit 2;
    }
    [[ $source_ref_given == false ]] || { echo 'Choose --source-ref or --wheel, not both.' >&2; exit 2; }
fi
if [[ -n $wheel_manifest && ( -n $wheel_override || -n $wheel_sha_override || $source_ref_given == true ) ]]; then
    echo 'Choose --wheel-manifest, --wheel/--wheel-sha256, or --source-ref.' >&2; exit 2
fi
scratch_root=$(realpath -m -- "${SCRATCH_ROOT:-/scratch/$(id -un)}")
conda_root=$(realpath -m -- "${TEST_CONDA_ROOT:-$scratch_root/pygwb_posto4_test/conda}")
env_name=${TEST_ENV_NAME:-condor_fix_test_py${python_version/./}}
case "$scratch_root" in /scratch/*) ;; *) echo 'SCRATCH_ROOT must be below /scratch.' >&2; exit 2 ;; esac
case "$conda_root" in /scratch/*) ;; *) echo 'TEST_CONDA_ROOT must be below /scratch for this worker test.' >&2; exit 2 ;; esac
[[ $env_name =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo 'Invalid TEST_ENV_NAME.' >&2; exit 2; }
printf 'Python: %s\nConda root: %s\nEnvironment: %s/envs/%s\n' "$python_version" "$conda_root" "$conda_root" "$env_name"
if [[ -n $wheel_override ]]; then
    printf 'Wheel: %s\nSHA256: %s\n' "$wheel_override" "$wheel_sha_override"
elif [[ -n $wheel_manifest ]]; then
    printf 'Wheel manifest: %s (reuse for Python %s).\n' "$wheel_manifest" "$python_version"
else
    printf 'Wheel: build automatically from %s after environment creation.\n' "$source_ref"
fi
if [[ $show_config == true ]]; then
    echo 'Configuration only: nothing installed, built, or changed.'
    exit 0
fi
for file in create_condor_env.sh check_environment.py "locks/py${python_version/./}/conda-explicit-linux-64.txt"; do
    [[ -r $script_dir/$file ]] || { printf 'Missing companion file: %s\n' "$file" >&2; exit 1; }
done
if [[ -n $wheel_override ]]; then
    [[ -r $wheel_override ]] || { echo 'Selected wheel is not readable.' >&2; exit 1; }
elif [[ -n $wheel_manifest ]]; then
    [[ -r $wheel_manifest && -r $script_dir/build_pygwb_wheel.py ]] || { echo 'Missing manifest or wheel helper.' >&2; exit 1; }
else
    [[ -r $script_dir/build_pygwb_wheel.py ]] || { echo 'Missing build_pygwb_wheel.py.' >&2; exit 1; }
fi
# A non-interactive child shell may not inherit a conda shell function.
if [[ -z ${CONDOR_ENV_MANAGER:-} && -n ${CONDA_EXE:-} && -x $CONDA_EXE ]]; then
    export CONDOR_ENV_MANAGER="$CONDA_EXE"
fi
args=("$python_version" --root "$conda_root" --name "$env_name")
if [[ $skip_test == true ]]; then args+=(--skip-test); fi
if [[ -n $wheel_override ]]; then
    args+=(--wheel "$wheel_override" --wheel-sha256 "$wheel_sha_override")
elif [[ -n $wheel_manifest ]]; then
    args+=(--wheel-manifest "$wheel_manifest")
elif [[ $source_ref_given == true ]]; then
    args+=(--source-ref "$source_ref")
fi
exec /bin/bash "$script_dir/create_condor_env.sh" "${args[@]}"
